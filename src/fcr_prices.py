from pathlib import Path
from typing import Dict

import pandas as pd


def load_fcr_prices_csv(
    csv_path: Path,
    zone: str,
    index: pd.DatetimeIndex,
    debug: bool = False,
) -> pd.Series:
    df = pd.read_csv(csv_path)
    if "Area" not in df.columns or "Month" not in df.columns:
        raise ValueError("CSV must include Area and Month columns")

    df["Area"] = df["Area"].astype(str).str.upper()
    zone = zone.upper()
    df_zone = df[df["Area"] == zone].copy()
    if df_zone.empty:
        raise ValueError(f"No FCR prices for zone {zone}")

    df_zone["Month"] = df_zone["Month"].astype(str)
    month_dt = pd.to_datetime(df_zone["Month"] + "-01", errors="coerce")
    if month_dt.isna().any():
        raise ValueError("Month values must be in YYYY-MM format")

    df_zone["year"] = month_dt.dt.year
    df_zone["month_num"] = month_dt.dt.month
    df_zone = df_zone.sort_values(["year", "month_num"])

    month_map = df_zone.set_index("Month")
    month_num_map = (
        df_zone.groupby("month_num", as_index=True).tail(1).set_index("month_num")
    )

    values = []
    fallback_months: Dict[str, str] = {}
    for ts in index:
        month_key = ts.strftime("%Y-%m")
        if month_key in month_map.index:
            row = month_map.loc[month_key]
        elif ts.month in month_num_map.index:
            row = month_num_map.loc[ts.month]
            if debug:
                fallback_months[month_key] = str(row["Month"])
        else:
            raise ValueError(f"Missing FCR data for month {month_key}")

        hour_col = str(ts.hour)
        if hour_col not in row.index:
            raise ValueError(f"Missing hour column {hour_col} in FCR CSV")

        value = row[hour_col]
        if pd.isna(value):
            raise ValueError(f"Missing FCR value for {month_key} hour {hour_col}")

        values.append(float(value))

    if debug and fallback_months:
        print(f"[fcr] month fallback map: {fallback_months}")

    return pd.Series(values, index=index, name="fcr_price")
