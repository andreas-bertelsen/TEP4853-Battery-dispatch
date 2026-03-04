from datetime import datetime
from pathlib import Path
from dataclasses import replace

import pandas as pd

from .config import (
    BATTERY_CONFIG,
    FORECAST_CONFIG,
    PIPELINE_SETTINGS,
    WEATHER_CONFIG,
    PipelineSettings,
    get_zone_weather_coords,
)
from .dispatch import optimize_battery_dispatch
from .price_fetch_client import fetch_day_ahead_prices
from .forecast import forecast_horizon
from .fcr_prices import load_fcr_prices_csv
from .plots import plot_prices_actions, plot_revenue, plot_forecast_performance
from .weather_metno import WeatherError, fetch_weather_features


def run_pipeline(settings: PipelineSettings) -> Path:
    target_date = datetime.strptime(settings.target_date, "%Y-%m-%d")
    target_ts = pd.Timestamp(target_date)
    if target_ts.tzinfo is None:
        target_ts = target_ts.tz_localize("Europe/Oslo")
    else:
        target_ts = target_ts.tz_convert("Europe/Oslo")

    lookback_days = settings.lookback_days
    horizon_days = settings.horizon_days
    horizon_hours = horizon_days * 24
    val_days = settings.val_days

    if settings.backtest:
        now_ts = pd.Timestamp.now(tz="Europe/Oslo").normalize()
        if target_ts > now_ts - pd.Timedelta(days=horizon_days):
            raise ValueError(
                f"For backtesting, target_date must be at least {horizon_days} days in the past. "
                f"Got {target_date.date()}, today is {now_ts.date()}"
            )
    
    # Anti-leakage: training/validation data ends BEFORE the forecast window
    # Forecast window: [target_ts ... target_ts + horizon_days]
    # Validation window: [target_ts - val_days ... target_ts - 1 day]
    # Training window: [target_ts - lookback_days ... target_ts - val_days - 1 day]
    
    val_start = target_ts - pd.Timedelta(days=val_days)
    train_end = val_start - pd.Timedelta(days=1)
    history_start = (target_ts - pd.Timedelta(days=lookback_days + 2)).date()
    train_end_date = train_end.date()
    forecast_start_date = target_ts.date()

    # Fetch all historical data including validation period (for feature engineering)
    # `fetch_day_ahead_prices` expects an exclusive `end_date` (it builds
    # a date_range with `inclusive='left'`). To include the last historical
    # day (the day before `target_ts`) we pass `history_end + 1 day` as the
    # exclusive upper bound.
    history_end = (target_ts - pd.Timedelta(days=1)).date()  # last desired historical day
    fetch_end_exclusive = history_end + pd.Timedelta(days=1)
    prices = fetch_day_ahead_prices(
        zone=settings.zone,
        start_date=datetime.combine(history_start, datetime.min.time()),
        end_date=datetime.combine(fetch_end_exclusive, datetime.min.time()),
    )

    if settings.backtest:
        print(
            f"[backtest] Training: {history_start} to {train_end_date} "
            f"| Validation: {val_start.date()} to {(target_ts - pd.Timedelta(days=1)).date()} "
            f"| Forecast: {forecast_start_date} to {(target_ts + pd.Timedelta(days=horizon_days - 1)).date()}"
        )

    # Create forecast config with validation window
    forecast_config = replace(FORECAST_CONFIG, val_window_hours=val_days * 24)

    # Explicit intervals to avoid ambiguity and prevent data leakage. We pass
    # the history/train/validation bounds into `forecast_horizon` so it's
    # deterministic and visible from the pipeline.
    history_start_ts = target_ts - pd.Timedelta(days=lookback_days)
    history_end_ts = target_ts - pd.Timedelta(hours=1)
    train_end_ts = val_start - pd.Timedelta(days=1) + pd.Timedelta(days=0)  # same as before
    # Leave `train_start_ts` unspecified so the forecast function can derive it
    # from `window_hours` (or you can set it explicitly here if desired).
    val_start_ts = val_start
    val_end_ts = target_ts - pd.Timedelta(days=1)

    weather_df = None
    try:
        zone_lat, zone_lon = get_zone_weather_coords(settings.zone)
        weather_config = replace(
            WEATHER_CONFIG,
            latitude=zone_lat,
            longitude=zone_lon,
        )
        weather_df = fetch_weather_features(
            history_start_ts=history_start_ts,
            history_end_ts=history_end_ts,
            future_start_ts=target_ts,
            future_end_ts=target_ts + pd.Timedelta(hours=horizon_hours),
            config=weather_config,
        )
        if settings.forecast_debug and weather_df is not None and not weather_df.empty:
            print(
                f"[weather] loaded rows={len(weather_df)} "
                f"from {weather_df.index.min()} to {weather_df.index.max()}"
            )
    except WeatherError as exc:
        weather_df = None
        print(f"[weather] disabled due to error: {exc}")

    forecast = forecast_horizon(
        prices,
        target_ts,
        horizon_hours=horizon_hours,
        lookback_days=lookback_days,
        window_hours=settings.window_hours,
        debug=settings.forecast_debug,
        config=forecast_config,
        history_start_ts=history_start_ts,
        history_end_ts=history_end_ts,
        train_end_ts=train_end_ts,
        val_start_ts=val_start_ts,
        val_end_ts=val_end_ts,
        weather_df=weather_df,
    )
    
    # For backtesting, fetch actual prices during forecast period
    actual_prices = None
    if settings.backtest:
        actual_start = target_date
        actual_end = target_date + pd.Timedelta(days=horizon_days)
        try:
            actual_prices = fetch_day_ahead_prices(
                zone=settings.zone,
                start_date=actual_start,
                end_date=actual_end,
            )
        except Exception as e:
            print(f"[Warning] Could not fetch actual prices for backtesting: {e}")
    
    config = BATTERY_CONFIG
    fcr_price = None
    fcr_csv_path = Path(config.fcr_prices_csv_path)
    if fcr_csv_path.exists():
        fcr_price = load_fcr_prices_csv(
            fcr_csv_path,
            settings.zone,
            forecast.index,
            debug=True,
        )
    elif config.fcr_capacity_price_eur_per_mw_h > 0:
        fcr_price = pd.Series(
            config.fcr_capacity_price_eur_per_mw_h,
            index=forecast.index,
            name="fcr_price",
        )
    dispatch = optimize_battery_dispatch(forecast, config, fcr_price=fcr_price)

    # Backtest settlement: optimize actions on forecast, but settle revenue on realized price.
    if settings.backtest and actual_prices is not None:
        settled_prices = actual_prices.reindex(dispatch.index)
        missing_settlement = settled_prices.isna().sum()
        if missing_settlement > 0:
            settled_prices = settled_prices.interpolate(method="time").ffill().bfill()
            print(
                f"[backtest] settlement price had {missing_settlement} missing rows; "
                "filled by time interpolation"
            )
        dispatch["price_forecast"] = dispatch["price"]
        dispatch["price"] = settled_prices

    out_dir = Path(settings.output_root) / target_date.strftime("%Y%m%d")
    out_dir.mkdir(parents=True, exist_ok=True)

    forecast.to_csv(out_dir / "prices_forecast.csv", header=True)
    dispatch.to_csv(out_dir / "dispatch.csv", header=True)

    plot_prices_actions(prices, forecast, dispatch, out_dir / "fig_prices_actions")
    plot_revenue(dispatch, out_dir / "fig_revenue")
    
    if settings.backtest and actual_prices is not None:
        plot_forecast_performance(forecast, actual_prices, out_dir / "fig_forecast_performance")

    return out_dir


def main() -> None:
    out_dir = run_pipeline(PIPELINE_SETTINGS)
    print(f"Outputs written to: {out_dir}")


if __name__ == "__main__":
    main()
