from __future__ import annotations

import numpy as np
import pandas as pd

CK_SEED = 20261212

CK_CHANNELS = ["Facebook", "Instagram", "TikTok", "YouTube"]

_CK_FB_URL = "https://www.wordstream.com/blog/facebook-ads-benchmarks-{}"

_CK_FB_IND_2026 = [
    1.85,
    1.51,
    2.71,
    1.77,
    1.47,
    1.51,
    2.73,
    1.64,
    1.55,
    1.5,
    1.46,
    1.9,
    1.86,
    1.76,
    2.06,
    1.93,
    1.9,
    2.37,
    2.68,
    1.88,
    1.77,
    2.28,
]

CK_NOISE_SIGMA = float(np.std(np.log(_CK_FB_IND_2026), ddof=1))


def build(ns: dict) -> dict:
    result = ns.get("result")
    wordstream_ctr_benchmark_df = pd.DataFrame(
        [
            (
                "Facebook",
                "2017",
                "ctr_all_objectives",
                0.9,
                "2017-02-28",
                "Could not find it",
                "https://www.wordstream.com/blog/ws/2017/02/28/facebook-advertising-benchmarks",
                "anchor = วันเผยแพร่",
            ),
            (
                "Facebook",
                "2019",
                "ctr_all_objectives",
                0.89,
                "2019-11-12",
                "Could not find it",
                "https://www.wordstream.com/blog/ws/2019/11/12/facebook-ad-benchmarks",
                "anchor = วันเผยแพร่",
            ),
            (
                "Facebook",
                "2023",
                "ctr_traffic_median",
                1.51,
                "2022-09-15",
                "Could not find it",
                _CK_FB_URL.format(2024),
                "ค่าปีก่อนที่อ้างในรายงาน 2024, anchor = จุดกลาง 2024 - 1 ปี (สมมติ)",
            ),
            (
                "Facebook",
                "2024",
                "ctr_traffic_median",
                1.57,
                "2023-09-15",
                "2023-02-01..2024-04-30",
                _CK_FB_URL.format(2024),
                "anchor = จุดกลางช่วงข้อมูล",
            ),
            (
                "Facebook",
                "2025",
                "ctr_traffic_median",
                1.71,
                "2024-11-15",
                "2024-04-01..2025-06-30",
                _CK_FB_URL.format(2025),
                "anchor = จุดกลางช่วงข้อมูล",
            ),
            (
                "Facebook",
                "2026",
                "ctr_traffic_median",
                1.93,
                "2025-11-15",
                "2025-04-01..2026-06-30",
                _CK_FB_URL.format(2026),
                "anchor = จุดกลางช่วงข้อมูล",
            ),
            (
                "Instagram",
                "2026",
                "ctr_healthy_target",
                2.0,
                None,
                "Could not find it",
                "https://www.wordstream.com/blog/instagram-ads-cost",
                "เป็นเป้า ไม่ใช่ค่าเฉลี่ย -> ไม่ใช้ ใช้เส้น Facebook แทน",
            ),
            (
                "TikTok",
                "2026",
                "ctr_implied_cpm_over_cpc",
                round(6.0 / (1000 * 0.9) * 100, 4),
                None,
                "Could not find it",
                "https://www.wordstream.com/blog/tiktok-ads-cost",
                "In-Feed CPM $4-8 (กลาง 6), CPC $0.30-1.50 (กลาง 0.90)",
            ),
            (
                "YouTube",
                "2026",
                "ctr_video_ads_usatoday",
                0.09,
                None,
                "2025-04..2026-06",
                "https://www.wordstream.com/blog/display-video-ads-benchmarks",
                "video ads บน USA TODAY Network ไม่ใช่ YouTube",
            ),
        ],
        columns=["platform", "report", "metric", "value_pct", "anchor_date", "data_window", "source_url", "note"],
    )
    wordstream_ctr_benchmark_df["anchor_date"] = pd.to_datetime(wordstream_ctr_benchmark_df["anchor_date"])
    _ck_sim = result.df.copy()
    if _ck_sim.index.name in ("date", "week_start"):
        _ck_sim = _ck_sim.reset_index()
    _ck_sim = _ck_sim.rename(columns={_ck_sim.columns[0]: "date"})
    _ck_sim["date"] = pd.to_datetime(_ck_sim["date"])
    _ck_parts = []
    for _ch in CK_CHANNELS:
        _p = _ck_sim[["date", f"{_ch}_impressions", f"{_ch}_spend"]].copy()
        _p.columns = ["date", "impressions", "spend"]
        _p.insert(1, "channel", _ch)
        _ck_parts.append(_p)
    _ck = pd.concat(_ck_parts, ignore_index=True).dropna(subset=["impressions", "spend"])
    _ck_fb = wordstream_ctr_benchmark_df.query("platform == 'Facebook'").sort_values("anchor_date")
    _ck_x = _ck["date"].astype("datetime64[ns]").astype("int64").to_numpy()
    _ck_fb_line = np.interp(
        _ck_x, _ck_fb["anchor_date"].astype("datetime64[ns]").astype("int64").to_numpy(), _ck_fb["value_pct"].to_numpy()
    )
    _ck_const = {
        "TikTok": wordstream_ctr_benchmark_df.query("platform == 'TikTok'")["value_pct"].iloc[0],
        "YouTube": wordstream_ctr_benchmark_df.query("platform == 'YouTube'")["value_pct"].iloc[0],
    }
    _ck["ctr_benchmark_pct"] = np.where(
        _ck["channel"].isin(["Facebook", "Instagram"]), _ck_fb_line, _ck["channel"].map(_ck_const).astype(float)
    )
    _ck["ctr_source"] = _ck["channel"].map(
        {
            "Facebook": "WS_FB_TRAFFIC_INTERP",
            "Instagram": "WS_FB_TRAFFIC_INTERP (proxy)",
            "TikTok": "WS_TIKTOK_IMPLIED_CPM_CPC",
            "YouTube": "WS_VIDEO_ADS_USATODAY (proxy)",
        }
    )
    _ck_rng = np.random.default_rng(CK_SEED)
    _ck_noise = np.exp(_ck_rng.normal(-0.5 * CK_NOISE_SIGMA**2, CK_NOISE_SIGMA, len(_ck)))
    _ck["ctr"] = (_ck["ctr_benchmark_pct"] / 100 * _ck_noise).clip(upper=1.0)
    _ck["clicks"] = np.round(_ck["impressions"] * _ck["ctr"]).astype("int64")
    _ck["cpc"] = (_ck["spend"] / _ck["clicks"].replace(0, np.nan)).round(4)
    _ck["cpm"] = (_ck["spend"] / _ck["impressions"].replace(0, np.nan) * 1000).round(4)
    _ck["is_imputed"] = 1
    channel_clicks_daily_df = (
        _ck[
            [
                "date",
                "channel",
                "impressions",
                "spend",
                "ctr_benchmark_pct",
                "ctr",
                "clicks",
                "cpc",
                "cpm",
                "ctr_source",
                "is_imputed",
            ]
        ]
        .sort_values(["channel", "date"])
        .reset_index(drop=True)
    )
    return {
        "CK_SEED": CK_SEED,
        "CK_CHANNELS": CK_CHANNELS,
        "CK_NOISE_SIGMA": CK_NOISE_SIGMA,
        "wordstream_ctr_benchmark_df": wordstream_ctr_benchmark_df,
        "channel_clicks_daily_df": channel_clicks_daily_df,
    }
