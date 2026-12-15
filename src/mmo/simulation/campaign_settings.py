from __future__ import annotations

import datetime

import numpy as np
import pandas as pd

CS_START_MONTH = "2015-01"


CS_CODE = {"Facebook": "FB", "Instagram": "IG", "Google_Search": "GS", "YouTube": "YT", "TikTok": "TT"}

CS_FIXED = {"YouTube": "AWARENESS", "Google_Search": "CONVERSIONS"}

CS_CYCLE = ["AWARENESS", "CONSIDERATION", "CONVERSIONS"]

CS_CYCLE_OFFSET = {"Facebook": 0, "Instagram": 1, "TikTok": 2}

CS_OBJECTIVE_MAP = {
    "AWARENESS": ("TOFU", "REACH"),
    "CONSIDERATION": ("MOFU", "LINK_CLICKS"),
    "CONVERSIONS": ("BOFU", "CONVERSIONS"),
}


def build(ns: dict) -> dict:
    CS_END_MONTH = pd.Timestamp(datetime.date.today()).strftime("%Y-%m")
    _cs_months = pd.period_range(CS_START_MONTH, CS_END_MONTH, freq="M")
    _cs = pd.MultiIndex.from_product([list(CS_CODE), _cs_months], names=["channel", "month"]).to_frame(index=False)
    _cs_mi = (_cs["month"].dt.year - 2015) * 12 + _cs["month"].dt.month - 1
    _cs["campaign_id"] = "CMP_" + _cs["channel"].map(CS_CODE) + "_" + _cs["month"].dt.strftime("%Y%m")
    _cs["campaign_objective"] = [
        CS_FIXED[ch] if ch in CS_FIXED else CS_CYCLE[(m + CS_CYCLE_OFFSET[ch]) % len(CS_CYCLE)]
        for ch, m in zip(_cs["channel"], _cs_mi, strict=False)
    ]
    _cs["funnel_stage"] = _cs["campaign_objective"].map(lambda o: CS_OBJECTIVE_MAP[o][0])
    _cs["optimization_goal"] = _cs["campaign_objective"].map(lambda o: CS_OBJECTIVE_MAP[o][1])
    _cs["buying_type"] = "AUCTION"
    _cs["bid_strategy"] = "AUTO_LOWEST_COST"
    _cs["bid_amount"] = np.nan
    _cs["launch_date"] = _cs["month"].dt.start_time
    _cs["end_date"] = _cs["month"].dt.end_time.dt.normalize()
    _cs["is_imputed"] = 1
    campaign_setting_df = _cs.assign(month=_cs["month"].astype(str))[
        [
            "campaign_id",
            "channel",
            "month",
            "launch_date",
            "end_date",
            "campaign_objective",
            "funnel_stage",
            "optimization_goal",
            "buying_type",
            "bid_strategy",
            "bid_amount",
            "is_imputed",
        ]
    ]
    _cs_days = pd.DataFrame(
        {"date": pd.date_range(CS_START_MONTH + "-01", pd.Timestamp(datetime.date.today()), freq="D")}
    )
    _cs_days["month"] = _cs_days["date"].dt.to_period("M").astype(str)
    campaign_setting_daily_df = (
        _cs_days.merge(
            campaign_setting_df[
                [
                    "campaign_id",
                    "channel",
                    "month",
                    "campaign_objective",
                    "funnel_stage",
                    "optimization_goal",
                    "bid_strategy",
                ]
            ],
            on="month",
            how="left",
        )
        .drop(columns="month")
        .sort_values(["date", "channel"])
        .reset_index(drop=True)
    )
    campaign_setting_daily_df["is_imputed"] = 1
    campaign_setting_df.head(10)
    return {
        "CS_START_MONTH": CS_START_MONTH,
        "CS_END_MONTH": CS_END_MONTH,
        "CS_CODE": CS_CODE,
        "CS_FIXED": CS_FIXED,
        "CS_CYCLE": CS_CYCLE,
        "CS_CYCLE_OFFSET": CS_CYCLE_OFFSET,
        "CS_OBJECTIVE_MAP": CS_OBJECTIVE_MAP,
        "campaign_setting_df": campaign_setting_df,
        "campaign_setting_daily_df": campaign_setting_daily_df,
    }
