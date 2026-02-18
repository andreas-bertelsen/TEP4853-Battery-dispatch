from dataclasses import dataclass
from typing import Set


VALID_ZONES: Set[str] = {"NO1", "NO2", "NO3", "NO4", "NO5"}


@dataclass
class BatteryConfig:
    capacity_mwh: float = 2.0
    max_charge_mw: float = 0.6
    max_discharge_mw: float = 1.0
    eta_charge: float = 0.8
    eta_discharge: float = 0.85
    min_soc_mwh: float = 1.0
    initial_soc_mwh: float = 1.0
    final_soc_mwh: float = 1.0
    fcr_capacity_price_eur_per_mw_h: float = 0.0
    fcr_reserve_duration_hours: float = 1.0
    fcr_activation_mwh_per_mw_h: float = 0.1
    fcr_prices_csv_path: str = "data/fcr_prices.csv"
