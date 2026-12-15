from __future__ import annotations

import numpy as np
import pandas as pd

EN_RATE = {"Facebook": 0.0215, "Instagram": 0.0215, "TikTok": 0.0199}

EN_MISSING = ["saves", "follows", "profile_visits", "line_friends_added", "messages_started", "negative_feedback"]


def build(ns: dict) -> dict:
    reach_frequency_daily_df = ns.get("reach_frequency_daily_df")
    engagement_benchmark_df = pd.DataFrame(
        [
            (
                "Metricool",
                "Meta",
                "paid_engagement_rate_reach_pct",
                2.15,
                "2026-01..2026-06",
                "objective Engagement, 628,969 แคมเปญ, 44,355 ผู้ลงโฆษณา",
                "https://metricool.com/social-ads-benchmarks/",
            ),
            (
                "Metricool",
                "TikTok",
                "paid_engagement_rate_reach_pct",
                1.99,
                "2026-01..2026-06",
                "objective Engagement",
                "https://metricool.com/social-ads-benchmarks/",
            ),
            (
                "Socialinsider",
                "Facebook",
                "likes_per_post",
                255,
                "2025",
                "organic, 1K-1M followers",
                "https://www.socialinsider.io/social-media-benchmarks",
            ),
            (
                "Socialinsider",
                "Facebook",
                "comments_per_post",
                22,
                "2025",
                "organic",
                "https://www.socialinsider.io/social-media-benchmarks",
            ),
            (
                "Socialinsider",
                "Facebook",
                "shares_per_post",
                17,
                "2025",
                "organic",
                "https://www.socialinsider.io/social-media-benchmarks",
            ),
            (
                "Socialinsider",
                "Instagram",
                "likes_per_post",
                335,
                "2025",
                "organic",
                "https://www.socialinsider.io/social-media-benchmarks",
            ),
            (
                "Socialinsider",
                "Instagram",
                "comments_per_post",
                20,
                "2025",
                "organic",
                "https://www.socialinsider.io/social-media-benchmarks",
            ),
            (
                "Socialinsider",
                "Instagram",
                "shares_per_post",
                45,
                "2025",
                "organic",
                "https://www.socialinsider.io/social-media-benchmarks",
            ),
            (
                "Socialinsider",
                "TikTok",
                "likes_per_post",
                3492,
                "2025",
                "organic",
                "https://www.socialinsider.io/social-media-benchmarks",
            ),
            (
                "Socialinsider",
                "TikTok",
                "comments_per_post",
                50,
                "2025",
                "organic",
                "https://www.socialinsider.io/social-media-benchmarks",
            ),
            (
                "Socialinsider",
                "TikTok",
                "shares_per_post",
                248,
                "2025",
                "organic",
                "https://www.socialinsider.io/social-media-benchmarks",
            ),
        ],
        columns=["source", "platform", "metric", "value", "period", "note", "source_url"],
    )
    _en_si = engagement_benchmark_df[engagement_benchmark_df["source"] == "Socialinsider"].pivot_table(
        index="platform", columns="metric", values="value"
    )
    _en_si = _en_si.div(_en_si.sum(axis=1), axis=0)
    EN_MIX = {
        p: {
            "likes": _en_si.loc[p, "likes_per_post"],
            "comments": _en_si.loc[p, "comments_per_post"],
            "shares": _en_si.loc[p, "shares_per_post"],
        }
        for p in _en_si.index
    }
    if "reach_frequency_daily_df" not in ns:
        raise NameError("run the reach_frequency step first")
    _en = reach_frequency_daily_df[["date", "channel", "impressions", "reach"]].copy()
    _en["engagement_rate_source"] = _en["channel"].map(
        lambda c: "METRICOOL_PAID_2026H1" if c in EN_RATE else "NO_PUBLIC_RATE"
    )
    _en["paid_engagement_rate"] = _en["channel"].map(EN_RATE)
    _en_tot = _en["reach"] * _en["paid_engagement_rate"]
    for _k in ["likes", "comments", "shares"]:
        _en[_k] = np.round(_en_tot * _en["channel"].map(lambda c: EN_MIX.get(c, {}).get(_k, np.nan)))  # noqa: B023
    _en["engagements"] = _en[["likes", "comments", "shares"]].sum(axis=1, min_count=3)
    _en["engagement_rate_reach"] = (_en["engagements"] / _en["reach"]).round(6)
    _en["engagement_rate_impr"] = (_en["engagements"] / _en["impressions"]).round(6)
    for _k in EN_MISSING:
        _en[_k] = np.nan
    _en["missing_note"] = np.where(
        _en["channel"].isin(list(EN_RATE)),
        "NO_PUBLIC_RATE: " + ", ".join(EN_MISSING),
        "NO_PUBLIC_RATE: all engagement (YouTube)",
    )
    _en["is_imputed"] = 1
    engagement_daily_df = _en.sort_values(["date", "channel"]).reset_index(drop=True)
    return {
        "EN_RATE": EN_RATE,
        "EN_MISSING": EN_MISSING,
        "engagement_benchmark_df": engagement_benchmark_df,
        "EN_MIX": EN_MIX,
        "engagement_daily_df": engagement_daily_df,
    }
