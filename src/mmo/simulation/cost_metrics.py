from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

CM_CHANNELS = ["Facebook", "Instagram", "Google_Search", "YouTube", "TikTok"]

CM_VIDEO_CHANNELS = ["YouTube", "TikTok"]

_CM_FB = "https://www.wordstream.com/blog/facebook-ads-benchmarks-{}"


def _cm_div(a, b):
    return (a / b.where(b > 0)).round(4)


def build(ns: dict) -> dict:
    SEED = ns["SEED"]
    channel_clicks_daily_df = ns["channel_clicks_daily_df"]
    result = ns.get("result")
    CM_VIEWABILITY, CM_COMPLETION = (0.71, 0.67)
    cost_benchmark_df = pd.DataFrame(
        [
            (
                "Facebook",
                "2023",
                "lead_cvr_pct",
                8.25,
                "2022-09-15",
                "Could not find it",
                _CM_FB.format(2024),
                "ค่าปีก่อนที่อ้างในรายงาน 2024, anchor สมมติ",
            ),
            (
                "Facebook",
                "2024",
                "lead_cvr_pct",
                8.78,
                "2023-09-15",
                "2023-02-01..2024-04-30",
                _CM_FB.format(2024),
                "รายงาน 2025 อ้างค่าปีก่อนเป็น 8.67% (ไม่ตรงกัน) ใช้ค่าในรายงาน 2024 เอง",
            ),
            ("Facebook", "2025", "lead_cvr_pct", 7.72, "2024-11-15", "2024-04-01..2025-06-30", _CM_FB.format(2025), ""),
            ("Facebook", "2026", "lead_cvr_pct", 8.54, "2025-11-15", "2025-04-01..2026-06-30", _CM_FB.format(2026), ""),
            (
                "Google",
                "2026",
                "lead_cvr_pct",
                8.18,
                "2025-09-15",
                "2025-04..2026-03",
                "https://www.wordstream.com/blog/2026-google-ads-benchmarks",
                "conversion rate เฉลี่ย Google Ads search",
            ),
            (
                "Video",
                "2026",
                "viewability_pct",
                71.0,
                None,
                "2025-04..2026-06",
                "https://www.wordstream.com/blog/display-video-ads-benchmarks",
                "video ads บน USA TODAY Network",
            ),
            (
                "Video",
                "2026",
                "completion_pct",
                67.0,
                None,
                "2025-04..2026-06",
                "https://www.wordstream.com/blog/display-video-ads-benchmarks",
                "video ads บน USA TODAY Network",
            ),
        ],
        columns=["platform", "report", "metric", "value", "anchor_date", "data_window", "source_url", "note"],
    )
    cost_benchmark_df["anchor_date"] = pd.to_datetime(cost_benchmark_df["anchor_date"])

    def _cm_sim_conversions(seed):
        _sim = ns["Simulate"](random_seed=seed)
        _keep = {}
        _orig = _sim.calculate_channel_roi

        def _wrap(mmm_df):
            _keep["mmm"] = mmm_df.copy()
            return _orig(mmm_df=mmm_df)

        _sim.calculate_channel_roi = _wrap
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _res = _sim.run_with_config(config=ns["CONFIG"])
        return (_res, _keep["mmm"])

    _cm_res, _cm_mmm = _cm_sim_conversions(SEED)
    _cm_mmm = _cm_mmm.copy()
    _cm_mmm["date"] = pd.to_datetime(_cm_mmm["date"])
    _cm_ref = result.df.reset_index() if result.df.index.name in ("date", "week_start") else result.df.copy()
    _cm_same = all(
        np.allclose(
            _cm_mmm[f"{c}_spend"].to_numpy(dtype=float), _cm_ref[f"{c}_spend"].to_numpy(dtype=float), equal_nan=True
        )
        for c in CM_CHANNELS
    )
    _cm_long = []
    for _c in CM_CHANNELS:
        _imp = f"{_c}_impressions" if f"{_c}_impressions" in _cm_mmm else None
        _p = pd.DataFrame(
            {
                "date": _cm_mmm["date"],
                "channel": _c,
                "spend": _cm_mmm[f"{_c}_spend"],
                "conversions": _cm_mmm[f"{_c}_conversions"],
                "impressions": _cm_mmm[_imp] if _imp else np.nan,
            }
        )
        _cm_long.append(_p)
    _cm = pd.concat(_cm_long, ignore_index=True).dropna(subset=["spend"])
    _cm = _cm[_cm["spend"].notna() & _cm["conversions"].notna()]
    _cm_gs = (
        _cm_mmm[["date", "Google_Search_clicks"]]
        .rename(columns={"Google_Search_clicks": "clicks"})
        .assign(channel="Google_Search")
    )
    _cm_ck = channel_clicks_daily_df[["date", "channel", "clicks"]]
    _cm = _cm.merge(pd.concat([_cm_gs, _cm_ck], ignore_index=True), on=["date", "channel"], how="left")
    _cm["clicks_source"] = np.where(
        _cm["channel"].eq("Google_Search"), "PYSIMMMULATOR", "WORDSTREAM_CTR (channel_clicks_daily_df)"
    )
    _cm_fbl = cost_benchmark_df.query("platform == 'Facebook' and metric == 'lead_cvr_pct'").sort_values("anchor_date")
    _cm_fb_line = np.interp(
        _cm["date"].astype("datetime64[ns]").astype("int64").to_numpy(),
        _cm_fbl["anchor_date"].astype("datetime64[ns]").astype("int64").to_numpy(),
        _cm_fbl["value"].to_numpy(),
    )
    _cm_google = float(cost_benchmark_df.query("platform == 'Google'")["value"].iloc[0])
    _cm["lead_cvr_pct"] = np.where(_cm["channel"].isin(["Google_Search", "YouTube"]), _cm_google, _cm_fb_line)
    _cm["lead_cvr_source"] = np.where(
        _cm["channel"].isin(["Google_Search", "YouTube"]), "WS_GOOGLE_ADS_2026", "WS_FB_LEADS_INTERP"
    )
    _cm["leads"] = np.round(_cm["clicks"] * _cm["lead_cvr_pct"] / 100)
    _cm["video_view_rate"] = np.where(_cm["channel"].isin(CM_VIDEO_CHANNELS), CM_VIEWABILITY * CM_COMPLETION, np.nan)
    _cm["video_views"] = np.round(_cm["impressions"] * _cm["video_view_rate"])
    _cm["cpa"] = _cm_div(_cm["spend"], _cm["conversions"])
    _cm["cost_per_lead"] = _cm_div(_cm["spend"], _cm["leads"])
    _cm["cpv"] = _cm_div(_cm["spend"], _cm["video_views"])
    _cm["cost_per_install"] = np.nan
    _cm["install_note"] = "NO_APP_IN_SCOPE"
    _cm["is_imputed"] = 1
    cost_metrics_daily_df = (
        _cm[
            [
                "date",
                "channel",
                "spend",
                "impressions",
                "clicks",
                "clicks_source",
                "conversions",
                "cpa",
                "lead_cvr_pct",
                "lead_cvr_source",
                "leads",
                "cost_per_lead",
                "video_view_rate",
                "video_views",
                "cpv",
                "cost_per_install",
                "install_note",
                "is_imputed",
            ]
        ]
        .sort_values(["channel", "date"])
        .reset_index(drop=True)
    )
    return {
        "CM_CHANNELS": CM_CHANNELS,
        "CM_VIDEO_CHANNELS": CM_VIDEO_CHANNELS,
        "CM_VIEWABILITY": CM_VIEWABILITY,
        "CM_COMPLETION": CM_COMPLETION,
        "cost_benchmark_df": cost_benchmark_df,
        "cost_metrics_daily_df": cost_metrics_daily_df,
    }
