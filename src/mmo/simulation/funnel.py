from __future__ import annotations

import numpy as np
import pandas as pd

_FN_URL = "https://mhigrowthengine.com/blog/meta-ads-funnel-benchmarks-2026/"

FN_MISSING = ["view_content", "add_payment_info", "registrations", "app_installs"]


def build(ns: dict) -> dict:
    click_types_daily_df = ns.get("click_types_daily_df")
    funnel_benchmark_df = pd.DataFrame(
        [
            ("landing_page_view_rate", "link_clicks", 60, 75.2, 84.5, 90.3, 76.6),
            ("add_to_cart_rate", "landing_page_views", 60, 8.0, 15.2, 23.6, 18.9),
            ("checkout_rate", "add_to_cart", 59, 25.6, 42.2, 70.5, 54.2),
            ("purchase_rate", "initiate_checkout", 60, 37.0, 46.8, 61.9, 30.3),
            ("purchases_per_lpv", "landing_page_views", 60, 2.24, 3.03, 3.94, 3.1),
            ("purchases_per_link_click", "link_clicks", 60, 1.42, 2.44, 3.15, 2.38),
        ],
        columns=["metric", "denominator", "n_brands", "p25_pct", "median_pct", "p75_pct", "pooled_pct"],
    )
    funnel_benchmark_df["period"] = "2026-01-08..2026-09-07"
    funnel_benchmark_df["source_url"] = _FN_URL
    _fn_m = funnel_benchmark_df.set_index("metric")["median_pct"] / 100
    FN_ATC_RATE, FN_CHECKOUT_RATE, FN_PURCHASE_RATE = (
        _fn_m["add_to_cart_rate"],
        _fn_m["checkout_rate"],
        _fn_m["purchase_rate"],
    )
    if "click_types_daily_df" not in ns:
        raise NameError("run the click_types step first")
    _fn = click_types_daily_df[["date", "channel", "link_clicks", "landing_page_views"]].copy()
    _fn["add_to_cart"] = np.round(_fn["landing_page_views"] * FN_ATC_RATE)
    _fn["initiate_checkout"] = np.round(_fn["add_to_cart"] * FN_CHECKOUT_RATE)
    _fn["funnel_purchases"] = np.round(_fn["initiate_checkout"] * FN_PURCHASE_RATE)
    _fn["atc_per_lpv"] = (_fn["add_to_cart"] / _fn["landing_page_views"]).round(4)
    _fn["purchases_per_lpv"] = (_fn["funnel_purchases"] / _fn["landing_page_views"]).round(5)
    for _k in FN_MISSING:
        _fn[_k] = np.nan
    _fn["rate_source"] = np.where(_fn["landing_page_views"].notna(), "MHI_META_DTC_2026_MEDIAN", "NO_LPV")
    _fn["missing_note"] = np.where(
        _fn["landing_page_views"].notna(),
        "view_content/add_payment_info/registrations: NO_PUBLIC_RATE; app_installs: NO_APP_IN_SCOPE",
        "NO_LPV: no public LPV ratio for this channel",
    )
    _fn["is_imputed"] = 1
    funnel_events_daily_df = _fn.sort_values(["date", "channel"]).reset_index(drop=True)
    return {
        "FN_MISSING": FN_MISSING,
        "funnel_benchmark_df": funnel_benchmark_df,
        "FN_ATC_RATE": FN_ATC_RATE,
        "FN_CHECKOUT_RATE": FN_CHECKOUT_RATE,
        "FN_PURCHASE_RATE": FN_PURCHASE_RATE,
        "funnel_events_daily_df": funnel_events_daily_df,
    }
