from __future__ import annotations

import datetime

import numpy as np
import pandas as pd

PB_START_MONTH = "2015-01"


PB_CODE = {"Facebook": "FB", "Instagram": "IG", "Google_Search": "GS", "YouTube": "YT", "TikTok": "TT"}

PB_TOLERANCE = 0.05


def build(ns: dict) -> dict:
    PB_END_MONTH = pd.Timestamp(datetime.date.today()).strftime("%Y-%m")
    result = ns.get("result")
    _pb_sim = result.df.copy()
    if _pb_sim.index.name in ("date", "week_start"):
        _pb_sim = _pb_sim.reset_index()
    _pb_sim = _pb_sim.rename(columns={_pb_sim.columns[0]: "date"})
    _pb_sim["date"] = pd.to_datetime(_pb_sim["date"])
    _pb_spend = _pb_sim.melt(
        id_vars="date", value_vars=[f"{ch}_spend" for ch in PB_CODE], var_name="channel", value_name="spend"
    ).dropna(subset=["spend"])
    _pb_spend["channel"] = _pb_spend["channel"].str.replace("_spend", "", regex=False)
    _pb_spend["month"] = _pb_spend["date"].dt.to_period("M").astype(str)
    _pb_spend["year"] = _pb_spend["date"].dt.year
    _pb_year = (
        _pb_spend.groupby(["channel", "year"])
        .agg(year_spend=("spend", "sum"), year_sim_days=("spend", "size"))
        .reset_index()
    )
    _pb_months = pd.period_range(PB_START_MONTH, PB_END_MONTH, freq="M")
    _pb = pd.MultiIndex.from_product([list(PB_CODE), _pb_months], names=["channel", "month"]).to_frame(index=False)
    _pb["campaign_id"] = "CMP_" + _pb["channel"].map(PB_CODE) + "_" + _pb["month"].dt.strftime("%Y%m")
    _pb["year"] = _pb["month"].dt.year
    _pb["days_in_month"] = _pb["month"].dt.days_in_month
    _pb["month"] = _pb["month"].astype(str)
    _pb = _pb.merge(_pb_year, on=["channel", "year"], how="left")
    _pb = _pb.merge(
        _pb_spend.groupby(["channel", "month"])
        .agg(actual_spend=("spend", "sum"), sim_days=("spend", "size"))
        .reset_index(),
        on=["channel", "month"],
        how="left",
    )
    _pb["sim_days"] = _pb["sim_days"].fillna(0).astype(int)
    _pb["planned_budget"] = (_pb["year_spend"] / 12).round(2)
    _pb["budget_utilization"] = (_pb["actual_spend"] / _pb["planned_budget"]).round(4)
    _pb["budget_variance"] = (_pb["actual_spend"] - _pb["planned_budget"]).round(2)
    _pb["plan_status"] = np.select(
        [
            _pb["budget_utilization"].isna(),
            _pb["budget_utilization"] > 1 + PB_TOLERANCE,
            _pb["budget_utilization"] < 1 - PB_TOLERANCE,
        ],
        ["NO_SIM_DATA", "OVER", "UNDER"],
        default="ON_PLAN",
    )
    _pb["is_partial_year"] = (
        _pb["year_sim_days"].fillna(0) < pd.to_datetime(_pb["year"].astype(str) + "-12-31").dt.day_of_year
    ).astype(int)
    _pb["actual_spend"] = _pb["actual_spend"].round(2)
    _pb["is_imputed"] = 1
    planned_budget_monthly_df = _pb[
        [
            "campaign_id",
            "channel",
            "month",
            "year",
            "days_in_month",
            "sim_days",
            "planned_budget",
            "actual_spend",
            "budget_utilization",
            "budget_variance",
            "plan_status",
            "is_partial_year",
            "is_imputed",
        ]
    ]
    _pbd = (
        _pb_spend.merge(
            planned_budget_monthly_df[["channel", "month", "campaign_id", "planned_budget", "days_in_month"]],
            on=["channel", "month"],
            how="left",
        )
        .sort_values(["channel", "date"])
        .reset_index(drop=True)
    )
    _pbd["planned_daily"] = (_pbd["planned_budget"] / _pbd["days_in_month"]).round(2)
    _pbd["spend_to_date"] = _pbd.groupby("campaign_id")["spend"].cumsum()
    _pbd["plan_to_date"] = _pbd["planned_daily"] * _pbd["date"].dt.day
    _pbd["pacing_vs_plan"] = (_pbd["spend_to_date"] / _pbd["plan_to_date"]).round(4)
    _pbd["is_imputed"] = 1
    planned_budget_daily_df = _pbd[
        [
            "date",
            "channel",
            "campaign_id",
            "spend",
            "planned_daily",
            "spend_to_date",
            "plan_to_date",
            "pacing_vs_plan",
            "is_imputed",
        ]
    ]
    planned_budget_monthly_df.head(12)
    return {
        "PB_START_MONTH": PB_START_MONTH,
        "PB_END_MONTH": PB_END_MONTH,
        "PB_CODE": PB_CODE,
        "PB_TOLERANCE": PB_TOLERANCE,
        "planned_budget_monthly_df": planned_budget_monthly_df,
        "planned_budget_daily_df": planned_budget_daily_df,
    }
