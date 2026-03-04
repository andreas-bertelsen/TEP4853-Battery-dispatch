from dataclasses import dataclass
from typing import Dict, Set, Tuple


VALID_ZONES: Set[str] = {"NO1", "NO2", "NO3", "NO4", "NO5"}

# Approximate representative coordinates (lat, lon) for each NO price zone.
# Used to anchor weather features to the selected bidding zone.
ZONE_WEATHER_COORDS: Dict[str, Tuple[float, float]] = {
    "NO1": (59.9139, 10.7522),  # Oslo region
    "NO2": (58.1467, 7.9956),   # Kristiansand region
    "NO3": (63.4305, 10.3951),  # Trondheim region
    "NO4": (69.6492, 18.9553),  # Tromsø region
    "NO5": (60.39299, 5.32415), # Bergen region
}


def get_zone_weather_coords(zone: str) -> Tuple[float, float]:
    zone_key = zone.upper()
    if zone_key in ZONE_WEATHER_COORDS:
        return ZONE_WEATHER_COORDS[zone_key]
    return 63.4305, 10.3951


# ============================================================================
# BatteryConfig: Storage and reserve settings for dispatch optimization
# ============================================================================
# capacity_mwh:
#   Total battery energy capacity (MWh).
# max_charge_mw:
#   Max charging power (MW).
# max_discharge_mw:
#   Max discharging power (MW).
# eta_charge:
#   Charging efficiency (0-1).
# eta_discharge:
#   Discharging efficiency (0-1).
# min_soc_mwh:
#   Minimum allowed SoC floor (MWh).
# initial_soc_mwh:
#   SoC at the first optimization hour (MWh).
# fcr_capacity_price_eur_per_mw_h:
#   Fallback fixed FCR-N price if no CSV is provided (EUR/MW/h).
# fcr_reserve_duration_hours:
#   Energy headroom requirement per MW reserved for symmetric FCR-N (hours).
# fcr_prices_csv_path:
#   Path to hourly FCR-N price table.
# ============================================================================


@dataclass(frozen=True)
class BatteryConfig:
    capacity_mwh: float = 1.8
    max_charge_mw: float = 0.6
    max_discharge_mw: float = 1.0
    eta_charge: float = 0.8
    eta_discharge: float = 0.85
    min_soc_mwh: float = 0.9
    initial_soc_mwh: float = 0.9
    fcr_capacity_price_eur_per_mw_h: float = 0.0
    fcr_reserve_duration_hours: float = 1.0
    fcr_prices_csv_path: str = "data/fcr_prices.csv"


# ============================================================================
# ForecastConfig: Feature engineering + model training hyperparameters
# ============================================================================
# lags_hours:
#   Price lag offsets (hours) used as predictors.
# windows:
#   Rolling window sizes (hours) for rolling statistics.
# spike_k:
#   Spike threshold multiplier for spike flag: mean_168 + k*std_168.
# max_missing_ratio:
#   Max allowed missing data ratio in history window before aborting.
# val_window_hours:
#   Validation window size (hours) used in split/evaluation.
# min_train_samples:
#   Minimum training rows required before strict training.
# ew_halflife_hours:
#   Half-life for EWM features.
# cv_splits:
#   Number of rolling-origin CV splits for diagnostics.
#
# LightGBM parameters:
# lgb_learning_rate, lgb_num_leaves, lgb_min_child_samples,
# lgb_colsample_bytree, lgb_subsample, lgb_subsample_freq,
# lgb_n_estimators, lgb_early_stopping_rounds, lgb_verbosity.
#
# HistGradientBoosting fallback parameters:
# hgb_learning_rate, hgb_max_depth, hgb_max_iter, hgb_min_samples_leaf.
# ============================================================================


@dataclass(frozen=True)
class ForecastConfig:
    lags_hours: Tuple[int, ...] = (1, 2, 3, 6, 12, 24, 36, 48, 72, 168, 336)
    windows: Tuple[int, ...] = (24, 48, 168)
    spike_k: float = 3.0
    max_missing_ratio: float = 0.1
    val_window_hours: int = 24 * 14
    min_train_samples: int = 24 * 60
    ew_halflife_hours: float = 24.0
    cv_splits: int = 5

    lgb_learning_rate: float = 0.03
    lgb_num_leaves: int = 31
    lgb_min_child_samples: int = 50
    lgb_colsample_bytree: float = 0.8
    lgb_subsample: float = 0.8
    lgb_subsample_freq: int = 1
    lgb_n_estimators: int = 3000
    lgb_early_stopping_rounds: int = 50
    lgb_verbosity: int = -1

    hgb_learning_rate: float = 0.03
    hgb_max_depth: int = 8
    hgb_max_iter: int = 400
    hgb_min_samples_leaf: int = 50


# ============================================================================
# PipelineSettings: End-to-end run controls (replaces CLI flags)
# ============================================================================
# zone:
#   Price zone for fetch and dispatch (NO1..NO5).
# target_date:
#   Forecast start date, format YYYY-MM-DD.
# backtest:
#   If True, compares forecasts against realized prices for the horizon.
# lookback_days:
#   Historical days fetched before target date.
# horizon_days:
#   Forecast horizon in days.
# val_days:
#   Days before target_date reserved for validation diagnostics.
# window_hours:
#   Max training window passed to forecaster.
# forecast_debug:
#   Enables verbose forecast logs and CV messages.
# output_root:
#   Root output directory for generated artifacts.
# ============================================================================


@dataclass(frozen=True)
class PipelineSettings:
    zone: str = "NO3"
    target_date: str = "2026-03-02"
    backtest: bool = True

    lookback_days: int = 1400
    horizon_days: int = 2
    val_days: int = 28
    window_hours: int = 8760

    forecast_debug: bool = True
    output_root: str = "outputs"


# ============================================================================
# WeatherConfig: api.met.no weather data settings
# ============================================================================
# enabled:
#   Enable/disable weather feature ingestion.
# latitude / longitude:
#   Coordinates for weather location.
# timezone:
#   Timezone used when aligning weather with price timestamps.
# user_agent:
#   Required descriptive User-Agent for api.met.no requests.
#
# Frost (historical observations) settings:
# frost_client_id:
#   MET Frost API client ID. Recommended via env var MET_FROST_CLIENT_ID.
# frost_client_secret:
#   MET Frost API client secret/password. Recommended via env var MET_FROST_CLIENT_SECRET.
# frost_source_id:
#   Optional weather station/source ID. If empty, nearest station is selected.
# frost_elements:
#   Weather variables to request from Frost.
#
# Locationforecast settings:
# forecast_elements:
#   Variables used from locationforecast responses.
# ============================================================================


@dataclass(frozen=True)
class WeatherConfig:
    enabled: bool = True
    latitude: float = 63.4305
    longitude: float = 10.3951
    timezone: str = "Europe/Oslo"
    user_agent: str = "tep4853-battery-optimizer/1.0 github-copilot"

    frost_client_id: str = ""
    frost_client_secret: str = ""
    frost_source_id: str = ""
    frost_elements: Tuple[str, ...] = (
        "air_temperature",
        "wind_speed",
        "cloud_area_fraction",
        "sum(precipitation_amount PT1H)",
    )

    forecast_elements: Tuple[str, ...] = (
        "air_temperature",
        "wind_speed",
        "cloud_area_fraction",
        "precipitation_amount",
    )


BATTERY_CONFIG = BatteryConfig()
FORECAST_CONFIG = ForecastConfig()
PIPELINE_SETTINGS = PipelineSettings()
WEATHER_CONFIG = WeatherConfig()
