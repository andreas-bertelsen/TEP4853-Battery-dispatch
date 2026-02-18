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
            revenue_terms.append(float(fcr_price.iloc[t]) * reserve[t] * dt_hours)
    model += pulp.lpSum(revenue_terms)

    # Constraints
    for t in horizon:
        model += charge[t] <= config.max_charge_mw
        model += discharge[t] <= config.max_discharge_mw
        model += soc[t] >= config.min_soc_mwh
        model += soc[t] <= config.capacity_mwh
        if reserve is not None:
            # Reserve uses discharge headroom
            model += reserve[t] <= config.max_discharge_mw - discharge[t]
            model += (
                soc[t] - config.min_soc_mwh
                >= reserve[t] * config.fcr_reserve_duration_hours
            )

        if t == 0:
            prev_soc = config.initial_soc_mwh
        else:
            prev_soc = soc[t - 1]

        fcr_drain = 0.0
        if reserve is not None and config.fcr_activation_mwh_per_mw_h > 0:
            fcr_drain = (
                reserve[t]
                * config.fcr_activation_mwh_per_mw_h
                * dt_hours
                / config.eta_discharge
            )

        model += (
            soc[t]
            == prev_soc
            + config.eta_charge * charge[t] * dt_hours
            - discharge[t] * dt_hours / config.eta_discharge
            - fcr_drain
        )

    model += soc[horizon[-1]] >= config.final_soc_mwh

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
