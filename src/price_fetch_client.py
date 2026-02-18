from datetime import datetime

import pandas as pd
import requests

from .config import VALID_ZONES

HKS_BASE_URL = "https://www.hvakosterstrommen.no/api/v1/prices"


class EntsoeError(RuntimeError):
    pass

def _fetch_day_prices(zone: str, day: pd.Timestamp) -> pd.Series:
    url = (
        f"{HKS_BASE_URL}/{day.year}/{day.month:02d}-{day.day:02d}_{zone}.json"
    )
    response = requests.get(url, timeout=30)
    if response.status_code != 200:
        raise EntsoeError(
            f"Price API error {response.status_code} for {day.date()}: {response.text[:200]}"
        )

    items = response.json()
    if not items:
        raise EntsoeError(f"No price records found for {day.date()}")

    records = []
    for item in items:
        time_start = item.get("time_start")
        eur_per_kwh = item.get("EUR_per_kWh")
        if time_start is None or eur_per_kwh is None:
            continue
        ts = pd.Timestamp(time_start)
        if ts.tzinfo is None:
            ts = ts.tz_localize("Europe/Oslo")
        else:
            ts = ts.tz_convert("Europe/Oslo")
        records.append((ts, float(eur_per_kwh) * 1000.0))

    series = pd.Series({t: p for t, p in records}).sort_index()
    return series


def fetch_day_ahead_prices(
    zone: str,
    start_date: datetime,
    end_date: datetime,
) -> pd.Series:
    """Fetch day-ahead prices for a zone over [start_date, end_date)."""
    zone = zone.upper()
    if zone not in VALID_ZONES:
        raise EntsoeError(f"Unsupported zone: {zone}")

    start_local = pd.Timestamp(start_date).tz_localize("Europe/Oslo").normalize()
    end_local = pd.Timestamp(end_date).tz_localize("Europe/Oslo").normalize()
    if end_local <= start_local:
        raise EntsoeError("end_date must be after start_date")

    days = pd.date_range(start_local, end_local, freq="D", inclusive="left")
    series_list = [_fetch_day_prices(zone, day) for day in days]
    series = pd.concat(series_list).sort_index()
    series.name = f"price_{zone}"
    return series
