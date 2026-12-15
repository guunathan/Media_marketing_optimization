from __future__ import annotations

import datetime

import pandas as pd

CL_START = pd.Timestamp("2015-01-01")


def build(ns: dict) -> dict:
    CL_END = pd.Timestamp(datetime.date.today())
    _cl_days = pd.DataFrame({"date": pd.date_range(CL_START, CL_END, freq="D")})
    _cl_month = _cl_days["date"].dt.to_period("M")
    campaign_launch_daily_df = _cl_days.assign(
        campaign_id=_cl_month.dt.strftime("M%Y-%m").values,
        launch_date=_cl_month.dt.start_time.values,
        end_date=_cl_month.dt.end_time.dt.normalize().values,
    )
    _cl = campaign_launch_daily_df
    _cl["campaign_length_days"] = (_cl["end_date"] - _cl["launch_date"]).dt.days + 1
    _cl["days_since_launch"] = (_cl["date"] - _cl["launch_date"]).dt.days
    _cl["campaign_day"] = _cl["days_since_launch"] + 1
    _cl["days_to_campaign_end"] = (_cl["end_date"] - _cl["date"]).dt.days
    _cl["campaign_progress"] = (_cl["days_since_launch"] / (_cl["campaign_length_days"] - 1)).round(4)
    _cl["is_launch_day"] = (_cl["days_since_launch"] == 0).astype(int)
    _cl["is_first_week"] = (_cl["days_since_launch"] <= 6).astype(int)
    _cl["is_last_week"] = (_cl["days_to_campaign_end"] <= 6).astype(int)
    _cl["is_imputed"] = 1
    campaign_launch_events_df = _cl.groupby("campaign_id", as_index=False).agg(
        launch_date=("launch_date", "first"),
        end_date=("end_date", "first"),
        campaign_length_days=("campaign_length_days", "first"),
        days_observed=("date", "size"),
    )
    campaign_launch_events_df["is_complete"] = (
        campaign_launch_events_df["days_observed"] == campaign_launch_events_df["campaign_length_days"]
    ).astype(int)
    _cl_w = _cl.assign(week_start=_cl["date"] - pd.to_timedelta(_cl["date"].dt.day_of_week, unit="D"))
    campaign_launch_weekly_df = _cl_w.groupby("week_start", as_index=False).agg(
        n_days=("date", "size"),
        n_launches=("is_launch_day", "sum"),
        n_campaigns_in_week=("campaign_id", "nunique"),
        min_days_since_launch=("days_since_launch", "min"),
        max_days_since_launch=("days_since_launch", "max"),
        mean_days_since_launch=("days_since_launch", "mean"),
        first_week_days=("is_first_week", "sum"),
        last_week_days=("is_last_week", "sum"),
    )
    campaign_launch_weekly_df["mean_days_since_launch"] = campaign_launch_weekly_df["mean_days_since_launch"].round(2)
    campaign_launch_weekly_df["has_launch"] = (campaign_launch_weekly_df["n_launches"] > 0).astype(int)
    campaign_launch_weekly_df["is_imputed"] = 1
    campaign_launch_daily_df.head(10)
    return {
        "CL_START": CL_START,
        "CL_END": CL_END,
        "campaign_launch_daily_df": campaign_launch_daily_df,
        "campaign_launch_events_df": campaign_launch_events_df,
        "campaign_launch_weekly_df": campaign_launch_weekly_df,
    }
