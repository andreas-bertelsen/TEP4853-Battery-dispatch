import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import BatteryConfig
from .dispatch import optimize_battery_dispatch
from .price_fetch_client import fetch_day_ahead_prices
from .forecast import forecast_horizon
from .fcr_prices import load_fcr_prices_csv
from .plots import plot_prices_actions, plot_revenue, plot_soc


def run_pipeline(zone: str, target_date: datetime) -> Path:
    target_ts = pd.Timestamp(target_date)
    if target_ts.tzinfo is None:
        target_ts = target_ts.tz_localize("Europe/Oslo")
    else:
        target_ts = target_ts.tz_convert("Europe/Oslo")
    lookback_days = 180
    horizon_days = 7
    horizon_hours = horizon_days * 24
    history_start = (target_ts - pd.Timedelta(days=lookback_days + 2)).date()
    history_end = target_date.date()

    prices = fetch_day_ahead_prices(
        zone=zone,
        start_date=datetime.combine(history_start, datetime.min.time()),
        end_date=datetime.combine(history_end, datetime.min.time()),
    )

    forecast = forecast_horizon(
        prices,
        target_ts,
        horizon_hours=horizon_hours,
        lookback_days=lookback_days,
        window_hours=720,
        debug=True,
    )
    config = BatteryConfig()
    fcr_price = None
    fcr_csv_path = Path(config.fcr_prices_csv_path)
    if fcr_csv_path.exists():
        fcr_price = load_fcr_prices_csv(
            fcr_csv_path,
            zone,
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

    out_dir = Path("outputs") / target_date.strftime("%Y%m%d")
    out_dir.mkdir(parents=True, exist_ok=True)

    forecast.to_csv(out_dir / "prices_forecast.csv", header=True)
    dispatch.to_csv(out_dir / "dispatch.csv", header=True)

    plot_prices_actions(prices, forecast, dispatch, out_dir / "fig_prices_actions")
    plot_soc(dispatch, out_dir / "fig_soc")
    plot_revenue(dispatch, out_dir / "fig_revenue")

    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Battery dispatch pipeline")
    parser.add_argument("--zone", default="NO1")
    parser.add_argument("--target-date", required=True, help="YYYY-MM-DD")
    args = parser.parse_args()

    target_date = datetime.strptime(args.target_date, "%Y-%m-%d")
    out_dir = run_pipeline(args.zone, target_date)
    print(f"Outputs written to: {out_dir}")


if __name__ == "__main__":
    main()
