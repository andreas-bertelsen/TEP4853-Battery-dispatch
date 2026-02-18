# Battery Dispatch + Forecast (Norway day-ahead)

Small, code-focused project that:
- fetches day-ahead prices for Norwegian bidding zones (NO1-NO5) from hvakosterstrommen.no
- forecasts next-week prices
- runs a deterministic battery dispatch LP
- produces publication-quality diagrams with Plotly

## Setup

1) Create a virtual environment and install dependencies:

```
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

2) No API token is required for hvakosterstrommen.no.

## Run

Example for target day `2026-02-12` in NO1:

```
python -m src.pipeline --zone NO1 --target-date 2026-02-12
```

Outputs are written to `outputs/YYYYMMDD/`:
- `prices_forecast.csv`
- `dispatch.csv`
- `fig_prices_actions.html` (+ `.png` if kaleido is available)
- `fig_soc.html` (+ `.png` if kaleido is available)
- `fig_revenue.html` (+ `.png` if kaleido is available)

## Notes

- Time zone is Europe/Oslo; price data is normalized to local time.
- Prices are converted from EUR/kWh to EUR/MWh.
- The LP is deterministic and uses a hard SoC floor (preparedness).

## FCR prices (CSV)

If [data/fcr_prices.csv](data/fcr_prices.csv) exists, it is used instead of the
constant FCR price. The file expects columns:

```
Area,Month,0,1,2,...,23
```

`Month` is `YYYY-MM`, and each hour column is the EUR/MW/h capacity price for
that month and hour. If the target year is not present, the loader falls back to
the latest available year for the same month.
