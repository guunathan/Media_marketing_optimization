from __future__ import annotations

import numpy as np
import pandas as pd

LC_META = ["Facebook", "Instagram"]


def build(ns: dict) -> dict:
    channel_clicks_daily_df = ns["channel_clicks_daily_df"]
    click_ratio_benchmark_df = pd.DataFrame(
        [
            (
                "Databox",
                "Meta",
                "ctr_all_pct",
                1.899,
                "monthly update, seen 2026-12-11",
                "ค่ากลาง 2,800+ บริษัท",
                "https://databox.com/benchmarks/facebook-benchmarks",
            ),
            (
                "Databox",
                "Meta",
                "ctr_link_pct",
                1.17685,
                "monthly update, seen 2026-12-11",
                "ค่ากลาง 2,800+ บริษัท",
                "https://databox.com/benchmarks/facebook-benchmarks",
            ),
            (
                "Databox",
                "Meta",
                "clicks_all_median",
                6685,
                "monthly update, seen 2026-12-11",
                "ค่ากลางต่อบัญชี (all/link = 1.52)",
                "https://databox.com/benchmarks/facebook-benchmarks",
            ),
            (
                "Databox",
                "Meta",
                "link_clicks_median",
                4395.5,
                "monthly update, seen 2026-12-11",
                "ค่ากลางต่อบัญชี",
                "https://databox.com/benchmarks/facebook-benchmarks",
            ),
            (
                "Coupler.io",
                "Meta",
                "ctr_all_pct",
                1.9,
                "2026",
                "ไม่ระบุที่มา ใช้เทียบเท่านั้น",
                "https://blog.coupler.io/facebook-ads-statistics/",
            ),
            (
                "Coupler.io",
                "Meta",
                "ctr_link_pct",
                1.18,
                "2026",
                "ไม่ระบุที่มา ใช้เทียบเท่านั้น",
                "https://blog.coupler.io/facebook-ads-statistics/",
            ),
            (
                "MHI Growth Engine",
                "Meta",
                "lpv_rate_median_pct",
                84.5,
                "2026-01-08..2026-09-07",
                "60 แบรนด์ DTC, IQR 75.2-90.3",
                "https://mhigrowthengine.com/blog/meta-ads-funnel-benchmarks-2026/",
            ),
            (
                "MHI Growth Engine",
                "Meta",
                "lpv_rate_pooled_pct",
                76.6,
                "2026-01-08..2026-09-07",
                "pooled (ถ่วงตาม clicks) ใช้เทียบ",
                "https://mhigrowthengine.com/blog/meta-ads-funnel-benchmarks-2026/",
            ),
        ],
        columns=["source", "platform", "metric", "value", "period", "note", "source_url"],
    )
    _lc_b = click_ratio_benchmark_df.set_index(["source", "metric"])["value"]
    LC_ALL_PER_LINK = round(_lc_b["Databox", "ctr_all_pct"] / _lc_b["Databox", "ctr_link_pct"], 4)
    LC_LPV_RATE = _lc_b["MHI Growth Engine", "lpv_rate_median_pct"] / 100
    _lc = (
        channel_clicks_daily_df[["date", "channel", "impressions", "clicks"]]
        .rename(columns={"clicks": "link_clicks"})
        .copy()
    )
    _lc["link_clicks"] = _lc["link_clicks"].astype(float)
    _lc_meta = _lc["channel"].isin(LC_META)
    _lc["clicks_all_per_link"] = np.where(_lc_meta, LC_ALL_PER_LINK, np.nan)
    _lc["clicks_all"] = np.round(_lc["link_clicks"] * _lc["clicks_all_per_link"])
    _lc["lpv_rate"] = np.where(_lc_meta, LC_LPV_RATE, np.nan)
    _lc["landing_page_views"] = np.round(_lc["link_clicks"] * _lc["lpv_rate"])
    _lc["ctr_link"] = (_lc["link_clicks"] / _lc["impressions"]).round(6)
    _lc["ctr_all"] = (_lc["clicks_all"] / _lc["impressions"]).round(6)
    _lc["link_clicks_source"] = "WORDSTREAM_CTR (channel_clicks_daily_df)"
    _lc["ratio_note"] = np.where(_lc_meta, "DATABOX_ALL_PER_LINK + MHI_LPV_MEDIAN", "NO_PUBLIC_RATIO")
    _lc["is_imputed"] = 1
    click_types_daily_df = _lc.sort_values(["date", "channel"]).reset_index(drop=True)
    return {
        "LC_META": LC_META,
        "click_ratio_benchmark_df": click_ratio_benchmark_df,
        "LC_ALL_PER_LINK": LC_ALL_PER_LINK,
        "LC_LPV_RATE": LC_LPV_RATE,
        "click_types_daily_df": click_types_daily_df,
    }
