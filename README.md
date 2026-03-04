# Battery Dispatch + Forecast (Norway day-ahead)

Small project that:
- fetches day-ahead prices for Norwegian bidding zones (NO1-NO5)
- forecasts short-horizon prices
- optimizes battery dispatch with symmetric FCR-N reserve
- supports optional weather features from api.met.no
- writes plots and CSV outputs

## Setup

1) Create environment and install dependencies:

```
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

2) Configure Frost secrets for historical weather (optional but required for historical weather features):

Create/edit `.env` in repo root:

```
MET_FROST_CLIENT_ID=your_client_id
MET_FROST_CLIENT_SECRET=your_client_secret
```

Load it into shell before running:

```
set -a; source .env; set +a
```

## Configuration (single source)

All runtime configuration is in [src/config.py](src/config.py):
- `PipelineSettings`: zone, target date, horizon, backtest, window sizes, output path
- `ForecastConfig`: feature and training hyperparameters
- `BatteryConfig`: battery and FCR dispatch parameters
- `WeatherConfig`: weather API settings (location, Frost credentials/source, weather elements)

## Run pipeline

Run with current settings from [src/config.py](src/config.py):

```
python -m src.pipeline
```

Outputs are written to `outputs/YYYYMMDD/`:
- `prices_forecast.csv`
- `dispatch.csv`
- `fig_prices_actions.html` (+ `.png` if kaleido is available)
- `fig_revenue.html` (+ `.png` if kaleido is available)
- `fig_forecast_performance.html` (+ `.png`) when backtest mode is enabled and actual prices are available

## Weather integration (api.met.no)

Weather support is implemented in [src/weather_metno.py](src/weather_metno.py):
- historical weather: Frost API (`frost.met.no`) for past intervals
- forecast weather: Locationforecast API for future intervals

Pipeline behavior:
- training/history features use historical weather
- if prediction period is in the future, future weather uses forecast API
- if prediction period is in the past (backtest), future window uses historical observations

Test weather module directly:

```
python -m src.weather_metno
```

## FCR prices (CSV)

If [data/fcr_prices.csv](data/fcr_prices.csv) exists, it is used instead of
constant FCR price. Expected columns:

```
Area,Month,0,1,2,...,23
```

`Month` is `YYYY-MM`; each hour column is EUR/MW/h capacity price.
If target year is missing, loader falls back to latest available year for the same month.

## Notes

- Time zone: Europe/Oslo.
- Day-ahead prices are converted from EUR/kWh to EUR/MWh.
- Dispatch LP enforces SoC floor/ceiling and symmetric FCR-N headroom constraints.
