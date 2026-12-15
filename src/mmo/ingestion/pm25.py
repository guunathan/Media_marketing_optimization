from __future__ import annotations

import datetime as dt
import hashlib
import io
import logging
import time
from importlib import resources

import numpy as np
import pandas as pd

from mmo.ingestion._http import get, pause

log = logging.getLogger(__name__)

START, END = "2015-01-01", "2025-12-31"
PCD_BASE = "https://pcd.gdcatalog.go.th/dataset/78495048-ce78-4b53-b6b9-63610fc9e841/resource/"
PCD_FILES = {
    2015: "ab49f737-e0b3-4a38-9353-c665f22f3d8a/download/aqpm2.5bangkokmetropolitanregion2558.csv",
    2016: "b2f28cbc-39f6-4109-987c-32c8deb7f2b5/download/aqpm2.5bangkokmetropolitanregion2559.csv",
    2017: "86f496d1-c1d7-414e-a3ab-77012ead0609/download/aqpm2.5bangkokmetropolitanregion2560.csv",
    2018: "f90c1537-8945-4550-a03e-d9707ad204c5/download/aqpm2.5bangkokmetropolitanregion2561.csv",
    2019: "34bf6524-f421-4f19-b771-9ea6f2c09155/download/aqpm2.5bangkokmetropolitanregion2562.csv",
    2020: "891ffa28-4fbb-460f-98f5-fbe53f4f6878/download/aqpm2.5bangkokmetropolitanregion2563.csv",
    2021: "db3b9fb8-9942-41e5-b2de-bc8921b77ecb/download/pm2.52021.csv",
    2022: "abef7c27-0493-4926-a751-549a19d55159/download/pm2.52022.csv",
    2023: "c0953258-884e-4ac0-837f-60efcfbe8bd4/download/pm2.52023.csv",
    2024: "0ffc0ce3-bad5-4daf-9223-8212b165ac15/download/pm2.52024.csv"
}  # fmt: skip
PCD_DAY_FIRST = {2024}
PCD_CRAWL_DELAY = 10.5
BMR_STATIONS = ["02T", "03T", "05T", "08T", "10T", "11T", "12T", "13T", "14T", "16T", "17T", "18T", "19T", "20T",
                "22T", "27T", "50T", "52T", "53T", "54T", "59T", "61T", "81T"]  # fmt: skip
CORE4 = ["59T", "61T", "54T", "27T"]
OM_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
OM_LAT, OM_LON = 13.75, 100.50
OM_START = "2022-07-01"
OM_MIN_HOURS = 18
STD_CHANGE = "2023-06-01"
SNAPSHOT_MODE = "snapshot_2026-12-12"
SNAPSHOT_RANGES = [("2015-01-01", "2023-06-30"), ("2024-01-01", "2024-12-31")]
SNAPSHOT_SHA256 = "6d60e4759d125f8c8d190b4026eab16244f482c654dfd29040579069cee0c252"
SOURCE = "PCD data.go.th (23 BMR stations) | Open-Meteo Air Quality (CAMS, 13.75,100.50)"


def _decode(raw: bytes) -> str:
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp874")


def parse_pcd_csv(text: str, year: int) -> pd.DataFrame:
    lines = text.splitlines()
    hdr = [h.strip() for h in lines[0].split(",")]
    rows = []
    for ln in lines[1:]:
        p = ln.split(",")
        if not p or not p[0].strip()[:1].isdigit():
            continue
        a, b, y = (int(x) for x in p[0].strip().split("/"))
        m, d = (b, a) if year in PCD_DAY_FIRST else (a, b)
        rows.append((pd.Timestamp(y, m, d), p))
    for i in range(len(rows) - 1):
        if rows[i][0] == rows[i + 1][0]:
            prev = pd.Timestamp(rows[i][0].to_pydatetime() - dt.timedelta(days=1))
            if prev not in {r[0] for r in rows}:
                rows[i] = (prev, rows[i][1])
    out = []
    for day, p in rows:
        per = {}
        for i in range(1, min(len(p), len(hdr))):
            t = p[i].strip()
            if t and hdr[i] in BMR_STATIONS:
                per[hdr[i]] = float(t)
        v = np.array(list(per.values()), dtype=float)
        core = [per[c] for c in CORE4 if c in per]
        out.append(
            {
                "date": day,
                "pm25_pcd_bmr_mean": round(v.mean(), 1) if len(v) else np.nan,
                "pm25_pcd_bmr_median": round(float(np.median(v)), 1) if len(v) else np.nan,
                "pm25_pcd_n_stations": len(v),
                "pm25_pcd_core4_mean": round(float(np.mean(core)), 1) if core else np.nan,
            }
        )
    return pd.DataFrame(out)


def pcd_snapshot() -> pd.DataFrame:
    txt = resources.files("mmo.ingestion").joinpath("snapshots", "pm25_pcd_snapshot.csv").read_text("ascii")
    if hashlib.sha256(txt.encode()).hexdigest() != SNAPSHOT_SHA256:
        raise ValueError("PCD PM2.5 snapshot checksum mismatch")
    df = pd.read_csv(io.StringIO(txt), header=None, names=["m10", "md10", "n", "c10"])
    dates = pd.DatetimeIndex([])
    for a, b in SNAPSHOT_RANGES:
        dates = dates.append(pd.date_range(a, b, freq="D"))
    if len(dates) != len(df):
        raise ValueError(f"PCD snapshot has {len(df)} rows, expected {len(dates)}")
    return pd.DataFrame(
        {
            "date": dates,
            "pm25_pcd_bmr_mean": df["m10"] / 10,
            "pm25_pcd_bmr_median": df["md10"] / 10,
            "pm25_pcd_n_stations": df["n"].astype(int),
            "pm25_pcd_core4_mean": df["c10"] / 10,
        }
    )


def fetch_pcd(session=None, sleep=time.sleep, delay: float = PCD_CRAWL_DELAY) -> pd.DataFrame:
    parts = []
    for n, (year, path) in enumerate(PCD_FILES.items()):
        if n:
            pause(delay, sleep)
        r = get(PCD_BASE + path, session=session, timeout=8 if n == 0 else 60)
        parts.append(parse_pcd_csv(_decode(r.content), year))
    return pd.concat(parts, ignore_index=True)


def load_pcd(live: bool = True, session=None, sleep=time.sleep, delay: float = PCD_CRAWL_DELAY):
    if live:
        try:
            return fetch_pcd(session, sleep, delay).sort_values("date").reset_index(drop=True), "live"
        except Exception as e:
            log.warning("PCD live download failed (%s), using bundled snapshot", type(e).__name__)
    return pcd_snapshot().sort_values("date").reset_index(drop=True), SNAPSHOT_MODE


def openmeteo_daily(hourly_json: dict) -> pd.DataFrame:
    h = pd.DataFrame(
        {
            "time": pd.to_datetime(hourly_json["hourly"]["time"]),
            "pm2_5": pd.to_numeric(pd.Series(hourly_json["hourly"]["pm2_5"]), errors="coerce"),
        }
    )
    h["date"] = h["time"].dt.normalize()
    daily = (
        h.groupby("date")["pm2_5"]
        .agg(pm25_openmeteo_mean="mean", pm25_openmeteo_max="max", pm25_openmeteo_hours="count")
        .reset_index()
    )
    cols = ["pm25_openmeteo_mean", "pm25_openmeteo_max"]
    daily.loc[daily["pm25_openmeteo_hours"] < OM_MIN_HOURS, cols] = np.nan
    daily[cols] = daily[cols].round(1)
    return daily


def fetch_openmeteo(end=END, session=None) -> dict:
    params = {
        "latitude": OM_LAT,
        "longitude": OM_LON,
        "hourly": "pm2_5",
        "timezone": "Asia/Bangkok",
        "start_date": OM_START,
        "end_date": end,
    }
    return get(OM_URL, session=session, timeout=90, params=params).json()


def combine(pcd: pd.DataFrame, om: pd.DataFrame, pcd_mode: str, start=START, end=END) -> pd.DataFrame:
    df = pd.DataFrame({"date": pd.date_range(start, end, freq="D")})
    df = df.merge(pcd, on="date", how="left").merge(om, on="date", how="left")
    df["pm25_pcd_n_stations"] = df["pm25_pcd_n_stations"].fillna(0).astype(int)
    df["pm25_openmeteo_hours"] = df["pm25_openmeteo_hours"].fillna(0).astype(int)
    df["has_pcd"] = df["pm25_pcd_bmr_mean"].notna().astype(int)
    df["has_openmeteo"] = df["pm25_openmeteo_mean"].notna().astype(int)
    df["th_std_24h"] = np.where(df["date"] >= STD_CHANGE, 37.5, 50.0)
    df["pcd_exceeds_std"] = np.where(
        df["has_pcd"] == 1, (df["pm25_pcd_bmr_mean"] > df["th_std_24h"]).astype(float), np.nan
    )
    df["pcd_load_mode"] = pcd_mode
    df["source"] = SOURCE
    df["is_imputed"] = 0
    return df


def build(live: bool = True, session=None, sleep=time.sleep, delay: float = PCD_CRAWL_DELAY, start=START, end=END):
    pcd, mode = load_pcd(live, session, sleep, delay)
    om = openmeteo_daily(fetch_openmeteo(end, session))
    return {
        "pm25_pcd_snapshot_df": pcd,
        "pm25_openmeteo_daily_df": om,
        "pm25_daily_df": combine(pcd, om, mode, start, end),
    }
