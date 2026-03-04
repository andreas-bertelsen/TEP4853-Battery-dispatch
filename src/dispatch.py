from typing import Optional

import pandas as pd
import pulp

from .config import BatteryConfig


def optimize_battery_dispatch(
    prices: pd.Series,
    config: BatteryConfig,
    fcr_price: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Deterministic LP for day-ahead arbitrage with a hard SoC floor."""
    horizon = list(range(len(prices)))
    dt_hours = 1.0

    model = pulp.LpProblem("battery_dispatch", pulp.LpMaximize)

    charge = pulp.LpVariable.dicts("charge", horizon, lowBound=0)
    discharge = pulp.LpVariable.dicts("discharge", horizon, lowBound=0)
    soc = pulp.LpVariable.dicts("soc", horizon, lowBound=0)

    reserve = None
    if fcr_price is not None:
        reserve = pulp.LpVariable.dicts("reserve", horizon, lowBound=0)

    # Objective
    revenue_terms = []
    for t in horizon:
        price = float(prices.iloc[t])
        revenue_terms.append(price * discharge[t] * dt_hours)
        revenue_terms.append(-price * charge[t] * dt_hours)
        if reserve is not None:
            # FCR-N symmetric reserve: single payment for bidirectional capacity
            revenue_terms.append(float(fcr_price.iloc[t]) * reserve[t] * dt_hours)
    model += pulp.lpSum(revenue_terms)

    # Constraints
    for t in horizon:
        model += charge[t] <= config.max_charge_mw
        model += discharge[t] <= config.max_discharge_mw
        model += soc[t] >= config.min_soc_mwh
        model += soc[t] <= config.capacity_mwh
        
        if reserve is not None:
            # FCR-N symmetric reserve: needs headroom in BOTH directions
            # Power headroom for discharge (up regulation)
            model += reserve[t] <= config.max_discharge_mw - discharge[t]
            # Power headroom for charge (down regulation)
            model += reserve[t] <= config.max_charge_mw - charge[t]
            
            # Energy buffer above minimum (for discharge)
            model += (
                soc[t] - config.min_soc_mwh
                >= reserve[t] * config.fcr_reserve_duration_hours
            )
            # Energy buffer below maximum (for charge)
            model += (
                config.capacity_mwh - soc[t]
                >= reserve[t] * config.fcr_reserve_duration_hours
            )

        if t == 0:
            prev_soc = config.initial_soc_mwh
        else:
            prev_soc = soc[t - 1]

        # Energy balance: FCR-N symmetric reserve has net-zero energy impact
        model += (
            soc[t]
            == prev_soc
            + config.eta_charge * charge[t] * dt_hours
            - discharge[t] * dt_hours / config.eta_discharge
        )

    model.solve(pulp.PULP_CBC_CMD(msg=False))

    data = {
        "timestamp": prices.index,
        "price": prices.values,
        "charge_mw": [pulp.value(charge[t]) for t in horizon],
        "discharge_mw": [pulp.value(discharge[t]) for t in horizon],
        "soc_mwh": [pulp.value(soc[t]) for t in horizon],
    }
    if reserve is not None:
        data["reserve_mw"] = [pulp.value(reserve[t]) for t in horizon]
        data["fcr_price"] = fcr_price.values

    df = pd.DataFrame(data).set_index("timestamp")
    return df
