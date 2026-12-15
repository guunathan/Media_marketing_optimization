from __future__ import annotations

import numpy as np
import pandas as pd

RF_CHANNELS = {"Facebook": "FB", "Instagram": "IG", "TikTok": "TT", "YouTube": "YT"}

RF_NBD_K = None

_RF_URL = "https://datareportal.com/reports/digital-{}-thailand"


def _rf_reach(imp, aud, k=None):
    imp = np.asarray(imp, dtype=float)
    aud = np.asarray(aud, dtype=float)
    r = aud * (1.0 - np.exp(-imp / aud)) if k is None else aud * (1.0 - (1.0 + imp / (k * aud)) ** (-k))
    return np.minimum(np.round(r), imp)


def _rf_ns(s):
    return pd.to_datetime(s).astype("datetime64[ns]").astype("int64").to_numpy(dtype=float)


def _rf_period(df, key):
    g = df.groupby([key, "channel", "channel_code"], as_index=False).agg(
        n_days=("date", "size"), impressions=("impressions", "sum"), ad_audience=("ad_audience", "mean")
    )
    g["ad_audience"] = g["ad_audience"].round()
    g["reach"] = _rf_reach(g["impressions"], g["ad_audience"], RF_NBD_K)
    g["frequency"] = (g["impressions"] / g["reach"].where(g["reach"] > 0)).round(4)
    g["reach_pct_of_audience"] = (g["reach"] / g["ad_audience"] * 100).round(2)
    g["is_imputed"] = 1
    return g


def build(ns: dict) -> dict:
    result = ns.get("result")
    _rf_rows = [
        ("Facebook", "2022-01-01", 50.05, 2022),
        ("YouTube", "2022-01-01", 42.8, 2022),
        ("Instagram", "2022-01-01", 18.5, 2022),
        ("TikTok", "2022-01-01", 35.8, 2022),
        ("Facebook", "2023-01-01", 48.1, 2023),
        ("YouTube", "2023-01-01", 43.9, 2023),
        ("Instagram", "2023-01-01", 17.35, 2023),
        ("TikTok", "2023-01-01", 40.28, 2023),
        ("Facebook", "2024-01-01", 49.1, 2024),
        ("YouTube", "2024-01-01", 44.2, 2024),
        ("Instagram", "2024-01-01", 18.75, 2024),
        ("TikTok", "2024-01-01", 44.38, 2024),
        ("Facebook", "2025-01-01", 51.0, 2025),
        ("YouTube", "2025-01-01", 47.6, 2025),
        ("Instagram", "2025-01-01", 18.5, 2025),
        ("TikTok", "2025-01-01", 34.0, 2025),
        ("Facebook", "2025-10-01", 51.5, 2026),
        ("YouTube", "2025-10-01", 47.2, 2026),
        ("Instagram", "2025-10-01", 20.6, 2026),
        ("TikTok", "2025-10-01", 56.6, 2026),
    ]
    thai_ad_audience_df = pd.DataFrame(_rf_rows, columns=["channel", "data_date", "ad_audience_m", "report"])
    thai_ad_audience_df["data_date"] = pd.to_datetime(thai_ad_audience_df["data_date"])
    thai_ad_audience_df["base"] = np.where(
        thai_ad_audience_df["channel"] == "TikTok", "ADULTS_18_PLUS", "ALL_AD_AUDIENCE"
    )
    thai_ad_audience_df["source_url"] = thai_ad_audience_df["report"].map(lambda y: _RF_URL.format(y))
    thai_ad_audience_df["note"] = np.where(
        thai_ad_audience_df["report"] == 2026, "ข้อมูล ต.ค. 2025, ค่าปัดจากหน้าเว็บ (about)", ""
    )
    thai_ad_audience_df = thai_ad_audience_df.sort_values(["channel", "data_date"]).reset_index(drop=True)
    _rf_src = result.df.reset_index() if result.df.index.name in ("date", "week_start") else result.df.copy()
    _rf_src["date"] = pd.to_datetime(_rf_src["date"])
    _rf_list = []
    for _c, _code in RF_CHANNELS.items():
        _a = thai_ad_audience_df[thai_ad_audience_df["channel"] == _c]
        _p = pd.DataFrame(
            {
                "date": _rf_src["date"],
                "channel": _c,
                "channel_code": _code,
                "impressions": _rf_src[f"{_c}_impressions"].astype(float),
            }
        ).dropna(subset=["impressions"])
        _x = _rf_ns(_p["date"])
        _p["ad_audience"] = np.round(np.interp(_x, _rf_ns(_a["data_date"]), _a["ad_audience_m"].to_numpy() * 1000000.0))
        _p["audience_source"] = np.select(
            [_p["date"] < _a["data_date"].min(), _p["date"] > _a["data_date"].max()],
            ["BACKFILL_2022", "HOLD_LAST"],
            "DATAREPORTAL_INTERP",
        )
        _rf_list.append(_p)
    _rf = pd.concat(_rf_list, ignore_index=True)
    _rf["reach"] = _rf_reach(_rf["impressions"], _rf["ad_audience"], RF_NBD_K)
    _rf["frequency"] = (_rf["impressions"] / _rf["reach"].where(_rf["reach"] > 0)).round(4)
    _rf["reach_pct_of_audience"] = (_rf["reach"] / _rf["ad_audience"] * 100).round(2)
    _rf["rf_model"] = "POISSON" if RF_NBD_K is None else f"NBD_k{RF_NBD_K}"
    _rf["is_imputed"] = 1
    reach_frequency_daily_df = _rf.sort_values(["date", "channel"]).reset_index(drop=True)
    _rf_d = reach_frequency_daily_df
    reach_frequency_weekly_df = _rf_period(
        _rf_d.assign(week_start=_rf_d["date"] - pd.to_timedelta(_rf_d["date"].dt.day_of_week, unit="D")), "week_start"
    )
    reach_frequency_monthly_df = _rf_period(
        _rf_d.assign(month=_rf_d["date"].dt.to_period("M").dt.to_timestamp()), "month"
    )
    reach_frequency_monthly_df.insert(
        0,
        "campaign_id",
        "CMP_"
        + reach_frequency_monthly_df["channel_code"]
        + "_"
        + reach_frequency_monthly_df["month"].dt.strftime("%Y%m"),
    )
    return {
        "RF_CHANNELS": RF_CHANNELS,
        "RF_NBD_K": RF_NBD_K,
        "thai_ad_audience_df": thai_ad_audience_df,
        "reach_frequency_daily_df": reach_frequency_daily_df,
        "reach_frequency_weekly_df": reach_frequency_weekly_df,
        "reach_frequency_monthly_df": reach_frequency_monthly_df,
    }
