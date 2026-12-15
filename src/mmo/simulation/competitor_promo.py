from __future__ import annotations

import numpy as np
import pandas as pd

SV_PROMO_START_YEAR = {
    "12.12": 2015,
    "11.11": 2015,
    "9.9": 2018,
    "10.10": 2018,
    "MONTHLY_DOUBLE_DATE": 2019,
    "PAYDAY_SALE": 2019,
}

SV_DISCOUNT = {"MEGA_DOUBLE_DATE": 0.18, "MONTHLY_DOUBLE_DATE": 0.18, "PAYDAY_SALE": 0.1}

SV_SRC = "DAAT x Kantar, compiled by Relevant Audience (relevantaudience.com/digital-marketing-en/thailand-digital-ad-spend-by-year/, seen 2026-12-12)"

SV_MARKET_TOTAL = {
    2015: 8084,
    2016: 9479,
    2017: 12402,
    2018: 16928,
    2019: 19555,
    2020: 21058,
    2021: 24766,
    2022: 25729,
    2023: 29283,
    2024: 31544,
    2025: 33105,
}

SV_MARKET_CHANNEL = {
    "Meta": {2022: 8748, 2023: 8656, 2024: 8731, 2025: 8451},
    "TikTok": {2022: 1048, 2023: 2130, 2024: 4167, 2025: 6776},
    "YouTube": {2022: 3546, 2023: 4273, 2024: 4346, 2025: 4397},
    "Search": {2022: 1650, 2023: 2063, 2024: 1918, 2025: 1941},
}

SV_SIM_GROUP = {
    "Total digital": ["Facebook", "Instagram", "TikTok", "YouTube", "Google_Search"],
    "Meta": ["Facebook", "Instagram"],
    "TikTok": ["TikTok"],
    "YouTube": ["YouTube"],
    "Search": ["Google_Search"],
}


def build(ns: dict) -> dict:
    result = ns.get("result")
    SV_START, SV_END = ("2015-01-01", "2025-12-31")
    daat_digital_spend_df = pd.DataFrame(
        [(y, "Total digital", v) for y, v in SV_MARKET_TOTAL.items()]
        + [(y, g, v) for g, d in SV_MARKET_CHANNEL.items() for y, v in d.items()],
        columns=["year", "channel_group", "market_spend_mthb"],
    )
    daat_digital_spend_df["status"] = np.where(
        daat_digital_spend_df["year"] == 2025, "H1 actual + H2 forecast", "actual"
    )
    daat_digital_spend_df["source"] = SV_SRC
    _sv_sim = result.df.copy()
    if _sv_sim.index.name in ("date", "week_start"):
        _sv_sim = _sv_sim.reset_index()
    _sv_sim = _sv_sim.rename(columns={_sv_sim.columns[0]: "date"})
    _sv_sim["date"] = pd.to_datetime(_sv_sim["date"])
    _sv_rows = []
    for _g, _chs in SV_SIM_GROUP.items():
        _s = _sv_sim[["date"] + [f"{c}_spend" for c in _chs]].dropna()
        _s = _s.assign(spend=_s[[f"{c}_spend" for c in _chs]].sum(axis=1), year=_s["date"].dt.year)
        _a = _s.groupby("year").agg(sim_spend_thb=("spend", "sum"), sim_days=("date", "nunique")).reset_index()
        _a["channel_group"] = _g
        _sv_rows.append(_a)
    share_of_voice_yearly_df = pd.concat(_sv_rows, ignore_index=True)
    share_of_voice_yearly_df["days_in_year"] = share_of_voice_yearly_df["year"].apply(
        lambda y: 366 if pd.Timestamp(int(y), 1, 1).is_leap_year else 365
    )
    share_of_voice_yearly_df["sim_spend_annualized_thb"] = (
        share_of_voice_yearly_df["sim_spend_thb"]
        / share_of_voice_yearly_df["sim_days"]
        * share_of_voice_yearly_df["days_in_year"]
    )
    share_of_voice_yearly_df = share_of_voice_yearly_df.merge(
        daat_digital_spend_df[["year", "channel_group", "market_spend_mthb", "status"]],
        on=["year", "channel_group"],
        how="left",
    )
    share_of_voice_yearly_df["market_spend_thb"] = share_of_voice_yearly_df["market_spend_mthb"] * 1000000.0
    share_of_voice_yearly_df["share_of_voice"] = (
        share_of_voice_yearly_df["sim_spend_annualized_thb"] / share_of_voice_yearly_df["market_spend_thb"]
    )
    share_of_voice_yearly_df = (
        share_of_voice_yearly_df[
            [
                "year",
                "channel_group",
                "sim_spend_thb",
                "sim_days",
                "days_in_year",
                "sim_spend_annualized_thb",
                "market_spend_mthb",
                "market_spend_thb",
                "share_of_voice",
                "status",
            ]
        ]
        .sort_values(["channel_group", "year"])
        .reset_index(drop=True)
    )
    _sv = pd.DataFrame({"date": pd.date_range(SV_START, SV_END, freq="D")})
    _svy, _svm, _svd = (_sv["date"].dt.year, _sv["date"].dt.month, _sv["date"].dt.day)
    _sv_mega = pd.Series(False, index=_sv.index)
    for _k in ["9.9", "10.10", "11.11", "12.12"]:
        _mm = int(_k.split(".")[0])
        _sv_mega |= (_svm == _mm) & (_svd == _mm) & (_svy >= SV_PROMO_START_YEAR[_k])
    _sv_monthly = (_svm <= 8) & (_svd == _svm) & (_svy >= SV_PROMO_START_YEAR["MONTHLY_DOUBLE_DATE"])
    _sv_payday = (_svd == 25) & (_svy >= SV_PROMO_START_YEAR["PAYDAY_SALE"])
    _sv["competitor_promo_type"] = np.select(
        [_sv_mega, _sv_monthly, _sv_payday], ["MEGA_DOUBLE_DATE", "MONTHLY_DOUBLE_DATE", "PAYDAY_SALE"], default="NONE"
    )
    _sv["competitor_promo_flag"] = (_sv["competitor_promo_type"] != "NONE").astype(int)
    _sv["competitor_discount_pct"] = _sv["competitor_promo_type"].map(SV_DISCOUNT).fillna(0.0)
    _sv["competitor_price_index"] = (1 - _sv["competitor_discount_pct"]).round(4)
    _sv["year"] = _svy
    _sv_wide = share_of_voice_yearly_df.pivot_table(index="year", columns="channel_group", values="share_of_voice")
    _sv_wide = _sv_wide.reindex(columns=list(SV_SIM_GROUP)).rename(
        columns={
            "Total digital": "sov_total_digital",
            "Meta": "sov_meta",
            "TikTok": "sov_tiktok",
            "YouTube": "sov_youtube",
            "Search": "sov_search",
        }
    )
    _sv = _sv.merge(_sv_wide.reset_index(), on="year", how="left").drop(columns="year")
    _sv["sov_note"] = np.where(_sv["date"].dt.year < 2022, "channel split not published before 2022", "")
    _sv["is_imputed"] = 1
    competitor_promo_sov_daily_df = _sv
    share_of_voice_yearly_df.pivot_table(index="year", columns="channel_group", values="share_of_voice").round(4)
    return {
        "SV_PROMO_START_YEAR": SV_PROMO_START_YEAR,
        "SV_DISCOUNT": SV_DISCOUNT,
        "SV_SRC": SV_SRC,
        "SV_MARKET_TOTAL": SV_MARKET_TOTAL,
        "SV_MARKET_CHANNEL": SV_MARKET_CHANNEL,
        "SV_SIM_GROUP": SV_SIM_GROUP,
        "SV_START": SV_START,
        "SV_END": SV_END,
        "daat_digital_spend_df": daat_digital_spend_df,
        "share_of_voice_yearly_df": share_of_voice_yearly_df,
        "competitor_promo_sov_daily_df": competitor_promo_sov_daily_df,
    }
