from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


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

    fig.add_trace(
        go.Scatter(x=prices.index, y=prices.values, name="Price", line=dict(width=2)),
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
            go.Bar(x=dispatch.index, y=dispatch["reserve_mw"], name="FCR Reserve"),
            secondary_y=True,
        )

    fig.update_layout(
        title="Prices and Battery Actions",
        barmode="relative",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="Price (EUR/MWh)", secondary_y=False)
    fig.update_yaxes(title_text="Power (MW)", secondary_y=True)

    _write_figure(fig, out_path)


def plot_soc(dispatch: pd.DataFrame, out_path: Path) -> None:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dispatch.index,
            y=dispatch["soc_mwh"],
            name="SoC",
            line=dict(width=2),
        )
    )
    fig.update_layout(title="State of Charge", yaxis_title="MWh")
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
