from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import mean_absolute_error, mean_squared_error


def _write_figure(fig: go.Figure, path_base: Path) -> None:
    html_path = path_base.with_suffix(".html")
    fig.write_html(str(html_path), include_plotlyjs="cdn")
    try:
        png_path = path_base.with_suffix(".png")
        fig.write_image(str(png_path), scale=2)
    except Exception:
        pass


def plot_prices_actions(
    prices: pd.Series,
    forecast: Optional[pd.Series],
    dispatch: pd.DataFrame,
    out_path: Path,
) -> None:
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # Filter historical prices to some days before forecast
    if forecast is not None:
        forecast_start = forecast.index[0]
        lookback_start = forecast_start - pd.Timedelta(days=7)
        prices_filtered = prices[prices.index >= lookback_start]
    else:
        prices_filtered = prices

    fig.add_trace(
        go.Scatter(x=prices_filtered.index, y=prices_filtered.values, name="Price", line=dict(width=2)),
        secondary_y=False,
    )
    if forecast is not None:
        fig.add_trace(
            go.Scatter(
                x=forecast.index,
                y=forecast.values,
                name="Forecast",
                line=dict(width=2, dash="dash"),
            ),
            secondary_y=False,
        )

    fig.add_trace(
        go.Bar(x=dispatch.index, y=dispatch["charge_mw"], name="Charge"),
        secondary_y=True,
    )
    fig.add_trace(
        go.Bar(x=dispatch.index, y=-dispatch["discharge_mw"], name="Discharge"),
        secondary_y=True,
    )
    if "reserve_mw" in dispatch.columns:
        fig.add_trace(
            go.Bar(x=dispatch.index, y=dispatch["reserve_mw"], name="FCR-N"),
            secondary_y=True,
        )

    fig.add_trace(
        go.Scatter(
            x=dispatch.index,
            y=dispatch["soc_mwh"],
            name="State of Charge (MWh)",
            line=dict(color="purple", width=3),
            yaxis="y2",
        ),
        secondary_y=True,
    )

    fig.update_layout(
        title="Prices and Battery Actions",
        barmode="relative",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="Price (EUR/MWh)", secondary_y=False)
    fig.update_yaxes(title_text="Power (MW) / Energy (MWh)", secondary_y=True)

    _write_figure(fig, out_path)


def plot_revenue(dispatch: pd.DataFrame, out_path: Path) -> None:
    revenue = (dispatch["price"] * dispatch["discharge_mw"]) - (
        dispatch["price"] * dispatch["charge_mw"]
    )
    if "reserve_mw" in dispatch.columns and "fcr_price" in dispatch.columns:
        revenue = revenue + (dispatch["reserve_mw"] * dispatch["fcr_price"])
    cumulative = revenue.cumsum()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=dispatch.index, y=cumulative, name="Cumulative revenue")
    )
    fig.update_layout(title="Cumulative Revenue", yaxis_title="EUR")
    _write_figure(fig, out_path)


def plot_forecast_performance(
    forecast: pd.Series,
    actual: pd.Series,
    out_path: Path,
) -> None:
    """Backtesting performance: forecast vs actual prices."""
    # Align forecast and actual on common index
    common_index = forecast.index.intersection(actual.index)
    forecast_aligned = forecast.loc[common_index]
    actual_aligned = actual.loc[common_index]

    mae = mean_absolute_error(actual_aligned, forecast_aligned)
    rmse = np.sqrt(mean_squared_error(actual_aligned, forecast_aligned))
    mape = np.mean(np.abs((actual_aligned - forecast_aligned) / actual_aligned)) * 100

    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=(
            f"Forecast vs Actual (MAE={mae:.2f}, RMSE={rmse:.2f}, MAPE={mape:.1f}%)",
            "Forecast Error",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=actual_aligned.index,
            y=actual_aligned.values,
            name="Actual",
            line=dict(width=2),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_aligned.index,
            y=forecast_aligned.values,
            name="Forecast",
            line=dict(width=2, dash="dash"),
        ),
        row=1,
        col=1,
    )

    error = forecast_aligned.values - actual_aligned.values
    fig.add_trace(
        go.Scatter(
            x=actual_aligned.index,
            y=error,
            name="Error (Forecast - Actual)",
            line=dict(color="red", width=2),
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray", row=2, col=1)

    fig.update_yaxes(title_text="Price (EUR/MWh)", row=1, col=1)
    fig.update_yaxes(title_text="Error (EUR/MWh)", row=2, col=1)
    fig.update_xaxes(title_text="Timestamp", row=2, col=1)

    _write_figure(fig, out_path)
