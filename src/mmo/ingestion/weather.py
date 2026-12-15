from __future__ import annotations

import logging
import time

import pandas as pd
import requests

from mmo.ingestion._dates import as_timestamp

log = logging.getLogger(__name__)

BASE_URL = "https://archive-api.open-meteo.com/v1/archive"
LATITUDE, LONGITUDE = 13.75, 100.50
START_DATE = "2015-01-01"
TIMEZONE = "Asia/Bangkok"
DAILY_VARS = [
    "sunrise",
    "sunset",
    "daylight_duration",
    "sunshine_duration",
    "temperature_2m_mean",
    "temperature_2m_max",
    "apparent_temperature_mean",
    "temperature_2m_min",
    "precipitation_sum",
    "rain_sum",
    "precipitation_hours",
]
HOURLY_VARS = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m", "apparent_temperature",
    "precipitation", "rain",
    "soil_temperature_0_to_7cm", "soil_temperature_7_to_28cm",
    "soil_temperature_28_to_100cm", "soil_temperature_100_to_255cm",
    "soil_moisture_0_to_7cm", "soil_moisture_7_to_28cm",
    "soil_moisture_28_to_100cm", "soil_moisture_100_to_255cm",
]  # fmt: skip
SLEEP_BETWEEN_YEARS = 8
MAX_RETRIES = 5


def year_chunks(start, end) -> list[tuple[str, str]]:
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    chunks = []
    for y in range(start.year, end.year + 1):
        s = max(start, pd.Timestamp(f"{y}-01-01"))
        e = min(end, pd.Timestamp(f"{y}-12-31"))
        chunks.append((s.strftime("%Y-%m-%d"), e.strftime("%Y-%m-%d")))
    return chunks


def call_archive(start: str, end: str, session=None, sleep=time.sleep) -> dict:
    s = session or requests
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start,
        "end_date": end,
        "daily": ",".join(DAILY_VARS),
        "hourly": ",".join(HOURLY_VARS),
        "timezone": TIMEZONE,
    }
    for attempt in range(1, MAX_RETRIES + 1):
        r = s.get(BASE_URL, params=params, timeout=120)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429 or r.status_code >= 500:
            wait = 60 * attempt
            log.warning("HTTP %s for %s..%s, retry %d/%d in %ss", r.status_code, start, end, attempt, MAX_RETRIES, wait)
            sleep(wait)
            continue
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
    raise RuntimeError(f"Open-Meteo {start}..{end} failed after {MAX_RETRIES} retries")


def fetch_all(start=START_DATE, end=None, session=None, sleep=time.sleep, delay: float = SLEEP_BETWEEN_YEARS):
    daily_parts, hourly_parts, meta = [], [], None
    chunks = year_chunks(start, as_timestamp(end))
    for i, (s, e) in enumerate(chunks, 1):
        log.info("[%d/%d] Open-Meteo %s..%s", i, len(chunks), s, e)
        js = call_archive(s, e, session=session, sleep=sleep)
        if meta is None:
            meta = {k: v for k, v in js.items() if k not in ("daily", "hourly")}
        daily_parts.append(pd.DataFrame(js["daily"]))
        hourly_parts.append(pd.DataFrame(js["hourly"]))
        if i < len(chunks) and delay > 0:
            sleep(delay)
    return pd.concat(daily_parts, ignore_index=True), pd.concat(hourly_parts, ignore_index=True), meta


def to_typed(df: pd.DataFrame, time_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in time_cols:
        out[c] = pd.to_datetime(out[c], errors="coerce")
    return out


def build(start=START_DATE, end=None, session=None, sleep=time.sleep, delay: float = SLEEP_BETWEEN_YEARS) -> dict:
    daily_raw, hourly_raw, meta = fetch_all(start, end, session=session, sleep=sleep, delay=delay)
    return {
        "daily_raw": daily_raw,
        "hourly_raw": hourly_raw,
        "meta": meta,
        "daily": to_typed(daily_raw, ["time", "sunrise", "sunset"]),
        "hourly": to_typed(hourly_raw, ["time"]),
    }
