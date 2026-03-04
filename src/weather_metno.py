from __future__ import annotations

import os
from typing import Dict, List, Optional

import pandas as pd
import requests

from .config import WEATHER_CONFIG, WeatherConfig

LOCATIONFORECAST_URL = "https://api.met.no/weatherapi/locationforecast/2.0/compact"
FROST_OBS_URL = "https://frost.met.no/observations/v0.jsonld"
FROST_SOURCES_URL = "https://frost.met.no/sources/v0.jsonld"


class WeatherError(RuntimeError):
    pass


def _frost_auth(config: WeatherConfig) -> tuple[str, str]:
    client_id = config.frost_client_id or os.getenv("MET_FROST_CLIENT_ID", "")
    client_secret = config.frost_client_secret or os.getenv("MET_FROST_CLIENT_SECRET", "")

    if not client_id:
        raise WeatherError(
            "Historical weather requires Frost client id. Set WeatherConfig.frost_client_id "
            "or MET_FROST_CLIENT_ID env variable."
        )
    if not client_secret:
        raise WeatherError(
            "Historical weather requires Frost client secret. Set WeatherConfig.frost_client_secret "
            "or MET_FROST_CLIENT_SECRET env variable."
        )

    return client_id, client_secret


def _to_tz(ts: pd.Timestamp, timezone: str) -> pd.Timestamp:
    if ts.tzinfo is None:
        return ts.tz_localize(timezone)
    return ts.tz_convert(timezone)


def _find_nearest_frost_source(
    latitude: float,
    longitude: float,
    auth: tuple[str, str],
    elements: List[str],
) -> str:
    element_list = ",".join(elements)
    params = {
        "geometry": f"nearest(POINT({longitude} {latitude}))",
        "types": "SensorSystem",
        "validtime": "now",
        "elements": element_list,
    }
    response = requests.get(
        FROST_SOURCES_URL,
        params=params,
        auth=auth,
        timeout=30,
    )
    if response.status_code != 200:
        raise WeatherError(
            f"Frost source lookup failed ({response.status_code}): {response.text[:800]}"
        )

    data = response.json().get("data", [])
    if not data:
        raise WeatherError("No Frost source found near configured coordinates")

    source_id = data[0].get("id")
    if not source_id:
        raise WeatherError("Nearest Frost source missing id")
    return str(source_id)


def fetch_historical_weather(
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    config: WeatherConfig,
) -> pd.DataFrame:
    auth = _frost_auth(config)

    start_local = _to_tz(start_ts, config.timezone)
    end_local = _to_tz(end_ts, config.timezone)

    source_id = config.frost_source_id
    frost_elements = list(config.frost_elements)
    if not source_id:
        source_id = _find_nearest_frost_source(
            config.latitude,
            config.longitude,
            auth,
            frost_elements,
        )

    rows: List[Dict[str, object]] = []
    element_list = ",".join(frost_elements)

    # Frost rejects very large estimated result sets; query in chunks.
    chunk_days = 60
    chunk_start = start_local
    while chunk_start < end_local:
        chunk_end = min(chunk_start + pd.Timedelta(days=chunk_days), end_local)
        params = {
            "sources": source_id,
            "elements": element_list,
            "referencetime": f"{chunk_start.isoformat()}/{chunk_end.isoformat()}",
        }

        response = requests.get(
            FROST_OBS_URL,
            params=params,
            auth=auth,
            timeout=60,
        )
        if response.status_code != 200:
            raise WeatherError(
                f"Frost observations request failed ({response.status_code}) for source={source_id}, "
                f"elements={element_list}, referencetime={params['referencetime']}. "
                f"Response: {response.text[:1200]}"
            )

        payload = response.json()
        for block in payload.get("data", []):
            ts = pd.Timestamp(block.get("referenceTime"))
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            ts = ts.tz_convert(config.timezone)

            record: Dict[str, object] = {"ts": ts}
            for obs in block.get("observations", []):
                element_id = str(obs.get("elementId", ""))
                value = obs.get("value")
                if value is None:
                    continue
                key = element_id.replace("(", "_").replace(")", "").replace(" ", "_").replace("/", "_")
                record[key] = float(value)
            rows.append(record)

        chunk_start = chunk_end

    if not rows:
        raise WeatherError("No historical weather observations returned from Frost")

    df = pd.DataFrame(rows).drop_duplicates(subset=["ts"], keep="last").set_index("ts").sort_index()
    return df


def fetch_forecast_weather(
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    config: WeatherConfig,
) -> pd.DataFrame:
    params = {
        "lat": config.latitude,
        "lon": config.longitude,
    }
    headers = {"User-Agent": config.user_agent}
    response = requests.get(LOCATIONFORECAST_URL, params=params, headers=headers, timeout=30)
    if response.status_code != 200:
        raise WeatherError(
            f"Locationforecast request failed ({response.status_code}): {response.text[:200]}"
        )

    timeseries = response.json().get("properties", {}).get("timeseries", [])
    rows: List[Dict[str, float]] = []
    for item in timeseries:
        ts = pd.Timestamp(item.get("time"))
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        ts = ts.tz_convert(config.timezone)
        if ts < _to_tz(start_ts, config.timezone) or ts >= _to_tz(end_ts, config.timezone):
            continue

        details = item.get("data", {}).get("instant", {}).get("details", {})
        next_1h = item.get("data", {}).get("next_1_hours", {}).get("details", {})
        row = {
            "ts": ts,
            "air_temperature": details.get("air_temperature"),
            "wind_speed": details.get("wind_speed"),
            "cloud_area_fraction": details.get("cloud_area_fraction"),
            "precipitation_amount": next_1h.get("precipitation_amount"),
        }
        rows.append(row)

    if not rows:
        raise WeatherError("No forecast weather rows in requested range")

    df = pd.DataFrame(rows).set_index("ts").sort_index()
    return df


def fetch_weather_features(
    history_start_ts: pd.Timestamp,
    history_end_ts: pd.Timestamp,
    future_start_ts: pd.Timestamp,
    future_end_ts: pd.Timestamp,
    config: WeatherConfig,
) -> pd.DataFrame:
    if not config.enabled:
        return pd.DataFrame()

    now_ts = pd.Timestamp.now(tz=config.timezone)
    frames: List[pd.DataFrame] = []

    # Historical segment for training/features in the past
    if history_end_ts > history_start_ts:
        hist = fetch_historical_weather(history_start_ts, history_end_ts, config)
        frames.append(hist)

    # Future segment:
    # - fully past window -> historical observations
    # - fully future window -> forecast
    # - mixed window crossing "now" -> historical up to now, forecast after now
    if future_end_ts > future_start_ts:
        if future_end_ts <= now_ts:
            fut_hist = fetch_historical_weather(future_start_ts, future_end_ts, config)
            frames.append(fut_hist)
        elif future_start_ts >= now_ts:
            fut_forecast = fetch_forecast_weather(future_start_ts, future_end_ts, config)
            frames.append(fut_forecast)
        else:
            fut_hist = fetch_historical_weather(future_start_ts, now_ts, config)
            fut_forecast = fetch_forecast_weather(now_ts, future_end_ts, config)
            frames.append(fut_hist)
            frames.append(fut_forecast)

    if not frames:
        return pd.DataFrame()

    weather = pd.concat(frames).sort_index()
    weather = weather[~weather.index.duplicated(keep="last")]

    # Align to strict hourly index expected by the forecaster.
    full_index = pd.date_range(
        start=weather.index.min().floor("h"),
        end=weather.index.max().ceil("h"),
        freq="h",
        tz=weather.index.tz,
    )
    weather = weather.reindex(full_index).interpolate(method="time").ffill().bfill()

    return weather


def main() -> None:
    config = WEATHER_CONFIG
    now_ts = pd.Timestamp.now(tz=config.timezone).floor("h")

    hist_start = now_ts - pd.Timedelta(days=2)
    hist_end = now_ts - pd.Timedelta(hours=1)
    fut_start = now_ts
    fut_end = now_ts + pd.Timedelta(hours=48)

    print("[weather-test] Running api.met.no weather test")
    print(
        f"[weather-test] history={hist_start} -> {hist_end}, "
        f"future={fut_start} -> {fut_end}"
    )

    try:
        forecast_df = fetch_forecast_weather(fut_start, fut_end, config)
        print(
            f"[weather-test] forecast rows={len(forecast_df)}, "
            f"cols={list(forecast_df.columns)}"
        )
    except WeatherError as exc:
        print(f"[weather-test] forecast fetch failed: {exc}")

    try:
        hist_df = fetch_historical_weather(hist_start, hist_end, config)
        print(
            f"[weather-test] historical rows={len(hist_df)}, "
            f"cols={list(hist_df.columns)}"
        )
    except WeatherError as exc:
        print(f"[weather-test] historical fetch failed: {exc}")
        print(
            "[weather-test] set MET_FROST_CLIENT_ID and MET_FROST_CLIENT_SECRET "
            "(or configure frost_client_id/frost_client_secret)"
        )

    try:
        combined_df = fetch_weather_features(hist_start, hist_end, fut_start, fut_end, config)
        print(
            f"[weather-test] combined rows={len(combined_df)}, "
            f"range={combined_df.index.min()} -> {combined_df.index.max()}"
        )
        print(combined_df.head(3))
        print(combined_df.tail(3))
    except WeatherError as exc:
        print(f"[weather-test] combined fetch failed: {exc}")


if __name__ == "__main__":
    main()
