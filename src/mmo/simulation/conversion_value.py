from __future__ import annotations

import numpy as np
import pandas as pd

CV_VIEW_SHARE = {"Facebook": 0.34, "Instagram": 0.34}


def build(ns: dict) -> dict:
    CONFIG = ns["CONFIG"]
    cost_metrics_daily_df = ns.get("cost_metrics_daily_df")
    attribution_benchmark_df = pd.DataFrame(
        [
            (
                "Thesis via BMG360",
                "Meta",
                "view_through_share_pct",
                34.0,
                "30 วัน (re-run ของงาน มี.ค. 2021)",
                "70 บัญชี ecommerce สหรัฐฯ, ~$12M, 7-day click + 1-day view",
                "https://www.bmg360.com/blog/post/a-new-look-at-incrementality-on-facebook-and-instagram-benchmarking-view-through-conversions-as",
            ),
            (
                "Jon Loomer",
                "Meta",
                "one_day_click_share_of_7day_click_pct",
                round(3890 / 3947 * 100, 1),
                "ตัวอย่างบัญชีเดียว (โพสต์ 2023-10-02)",
                "ไม่ใช่ตัวแทน ใช้ดูเท่านั้น ไม่ได้ใช้สร้าง lag",
                "https://www.jonloomer.com/compare-attribution-settings-get-the-most-of-meta-conversion-data/",
            ),
        ],
        columns=["source", "platform", "metric", "value", "period", "note", "source_url"],
    )
    CV_REVENUE_PER_CONV = float(CONFIG["basic_params"]["revenue_per_conv"])
    if "cost_metrics_daily_df" not in ns:
        raise NameError("run the cost_metrics step first")
    _cv = cost_metrics_daily_df[["date", "channel", "spend", "conversions"]].copy()
    _cv["revenue_per_conv"] = CV_REVENUE_PER_CONV
    _cv["conversion_value"] = (_cv["conversions"] * CV_REVENUE_PER_CONV).round(2)
    _cv["platform_roas"] = (_cv["conversion_value"] / _cv["spend"].where(_cv["spend"] > 0)).round(4)
    _cv["view_through_share"] = _cv["channel"].map(CV_VIEW_SHARE)
    _cv["view_through_conversions"] = (_cv["conversions"] * _cv["view_through_share"]).round(4)
    _cv["click_through_conversions"] = (_cv["conversions"] - _cv["view_through_conversions"]).round(4)
    for _k in ["conversion_lag_days", "offline_conversions", "assisted_conversions"]:
        _cv[_k] = np.nan
    _cv["split_source"] = np.where(_cv["view_through_share"].notna(), "THESIS_META_1DV_34PCT", "NO_PUBLIC_SPLIT")
    _cv["missing_note"] = "conversion_lag_days: NO_REPRESENTATIVE_PUBLIC_DATA; offline/assisted: NEEDS_REAL_BACKEND"
    _cv["is_imputed"] = 1
    conversion_value_daily_df = _cv.sort_values(["date", "channel"]).reset_index(drop=True)
    return {
        "CV_VIEW_SHARE": CV_VIEW_SHARE,
        "attribution_benchmark_df": attribution_benchmark_df,
        "CV_REVENUE_PER_CONV": CV_REVENUE_PER_CONV,
        "conversion_value_daily_df": conversion_value_daily_df,
    }
