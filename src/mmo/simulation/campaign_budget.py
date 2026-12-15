from __future__ import annotations

import datetime

import numpy as np
import pandas as pd

BG_START_MONTH = "2015-01"


BG_CODE = {"Facebook": "FB", "Instagram": "IG", "Google_Search": "GS", "YouTube": "YT", "TikTok": "TT"}

BG_ATTRIBUTION = "7D_CLICK_1D_VIEW"


def build(ns: dict) -> dict:
    BG_TODAY = pd.Timestamp(datetime.date.today())
    BG_END_MONTH = BG_TODAY.strftime("%Y-%m")
    result = ns.get("result")
    BG_CURRENCY, BG_TIMEZONE = ("THB", "Asia/Bangkok")
    _bg_sim = result.df.copy()
    if _bg_sim.index.name in ("date", "week_start"):
        _bg_sim = _bg_sim.reset_index()
    _bg_sim = _bg_sim.rename(columns={_bg_sim.columns[0]: "date"})
    _bg_sim["date"] = pd.to_datetime(_bg_sim["date"])
    _bg_spend = _bg_sim.melt(
        id_vars="date", value_vars=[f"{ch}_spend" for ch in BG_CODE], var_name="channel", value_name="spend"
    ).dropna(subset=["spend"])
    _bg_spend["channel"] = _bg_spend["channel"].str.replace("_spend", "", regex=False)
    _bg_spend["month"] = _bg_spend["date"].dt.to_period("M").astype(str)
    _bg_months = pd.period_range(BG_START_MONTH, BG_END_MONTH, freq="M")
    _bg = pd.MultiIndex.from_product([list(BG_CODE), _bg_months], names=["channel", "month"]).to_frame(index=False)
    _bg["campaign_id"] = "CMP_" + _bg["channel"].map(BG_CODE) + "_" + _bg["month"].dt.strftime("%Y%m")
    _bg["launch_date"] = _bg["month"].dt.start_time
    _bg["end_date"] = _bg["month"].dt.end_time.dt.normalize()
    _bg["campaign_length_days"] = (_bg["end_date"] - _bg["launch_date"]).dt.days + 1
    _bg["month"] = _bg["month"].astype(str)
    _bg_m = (
        _bg_spend.groupby(["channel", "month"])
        .agg(lifetime_budget=("spend", "sum"), n_sim_days=("spend", "size"), max_daily_spend=("spend", "max"))
        .reset_index()
    )
    _bg = _bg.merge(_bg_m, on=["channel", "month"], how="left")
    _bg["n_sim_days"] = _bg["n_sim_days"].fillna(0).astype(int)
    _bg["sim_coverage"] = (_bg["n_sim_days"] / _bg["campaign_length_days"]).round(4)
    _bg["daily_budget"] = (_bg["lifetime_budget"] / _bg["n_sim_days"].replace(0, np.nan)).round(2)
    _bg["lifetime_budget"] = _bg["lifetime_budget"].round(2)
    _bg["budget_source"] = np.where(_bg["n_sim_days"] > 0, "PYSIMMMULATOR_SPEND", "NO_SIM_DATA")
    _bg["budget_level"] = "CAMPAIGN"
    _bg["budget_type"] = "LIFETIME"
    _bg["status"] = np.where(_bg["end_date"] < BG_TODAY.normalize(), "COMPLETED", "ACTIVE")
    _bg["attribution_setting"] = BG_ATTRIBUTION
    _bg["currency"] = BG_CURRENCY
    _bg["timezone"] = BG_TIMEZONE
    _bg["is_test_campaign"] = 0
    _bg["is_imputed"] = 1
    campaign_budget_df = _bg[
        [
            "campaign_id",
            "channel",
            "month",
            "launch_date",
            "end_date",
            "campaign_length_days",
            "budget_level",
            "budget_type",
            "lifetime_budget",
            "daily_budget",
            "max_daily_spend",
            "n_sim_days",
            "sim_coverage",
            "budget_source",
            "status",
            "attribution_setting",
            "currency",
            "timezone",
            "is_test_campaign",
            "is_imputed",
        ]
    ]
    campaign_budget_daily_df = (
        _bg_spend.merge(
            campaign_budget_df[["channel", "month", "campaign_id", "lifetime_budget", "daily_budget"]],
            on=["channel", "month"],
            how="left",
        )
        .sort_values(["channel", "date"])
        .reset_index(drop=True)
    )
    campaign_budget_daily_df["spend_to_date"] = campaign_budget_daily_df.groupby("campaign_id")["spend"].cumsum()
    campaign_budget_daily_df["budget_pacing"] = (
        campaign_budget_daily_df["spend_to_date"] / campaign_budget_daily_df["lifetime_budget"]
    ).round(4)
    campaign_budget_daily_df["spend_vs_daily_budget"] = (
        campaign_budget_daily_df["spend"] / campaign_budget_daily_df["daily_budget"]
    ).round(4)
    campaign_budget_daily_df["is_imputed"] = 1
    campaign_budget_daily_df = campaign_budget_daily_df[
        [
            "date",
            "channel",
            "campaign_id",
            "spend",
            "daily_budget",
            "lifetime_budget",
            "spend_to_date",
            "budget_pacing",
            "spend_vs_daily_budget",
            "is_imputed",
        ]
    ]
    campaign_budget_df.head(10)
    return {
        "BG_START_MONTH": BG_START_MONTH,
        "BG_TODAY": BG_TODAY,
        "BG_END_MONTH": BG_END_MONTH,
        "BG_CODE": BG_CODE,
        "BG_ATTRIBUTION": BG_ATTRIBUTION,
        "BG_CURRENCY": BG_CURRENCY,
        "BG_TIMEZONE": BG_TIMEZONE,
        "campaign_budget_df": campaign_budget_df,
        "campaign_budget_daily_df": campaign_budget_daily_df,
    }
