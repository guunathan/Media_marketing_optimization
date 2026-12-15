from __future__ import annotations

import copy

import pandas as pd

TH_USD_THB = 33.0
TH_AOV_THB = 500
FB_CPM_THB = round((1.20 + 3.20) / 2 * TH_USD_THB, 1)

CONFIG = {
    "basic_params": {
        "years": 11,
        "channels_impressions": ["Facebook", "Instagram", "TikTok", "YouTube"],
        "channels_clicks": ["Google_Search"],
        "frequency_of_campaigns": 1,
        "start_date": "2015/1/1",
        "true_cvr": {
            "Facebook": 0.0003682,
            "Instagram": 0.0004832,
            "TikTok": 0.0001692,
            "YouTube": 0.001626,
            "Google_Search": 0.0818,
        },
        "revenue_per_conv": TH_AOV_THB,
    },
    "baseline_params": {
        "base_p": 100000,
        "trend_p": 100000,
        "temp_var": 8,
        "temp_coef_mean": 20,
        "temp_coef_sd": 3,
        "error_std": 90,
    },
    "ad_spend_params": {
        "campaign_spend_mean": 329000,
        "campaign_spend_std": 100000,
        "max_min_proportion_on_each_channel": {
            "Facebook": {"min": 0.10, "max": 0.35},
            "Instagram": {"min": 0.05, "max": 0.25},
            "TikTok": {"min": 0.05, "max": 0.20},
            "YouTube": {"min": 0.01, "max": 0.10},
        },
    },
    "media_params": {
        "true_cpm": {
            "Facebook": FB_CPM_THB,
            "Instagram": round(FB_CPM_THB * 5.00 / 3.50, 1),
            "TikTok": round(FB_CPM_THB * 6.0 / 13.65, 1),
            "YouTube": round(FB_CPM_THB * 12.50 / 3.50, 1),
        },
        "true_cpc": {"Google_Search": 6.7},
        "noisy_cpm_cpc": {
            "Facebook": {"loc": 0.0, "scale": round(FB_CPM_THB * 0.25 / 3.50, 3)},
            "Instagram": {"loc": 0.0, "scale": round(FB_CPM_THB * 5.00 / 3.50 * 0.5 / 5.00, 3)},
            "TikTok": {"loc": 0.0, "scale": round(FB_CPM_THB * 6.0 / 13.65 * 1.0 / 6.50, 3)},
            "YouTube": {"loc": 0.0, "scale": round(FB_CPM_THB * 12.50 / 3.50 * 1.0 / 12.50, 3)},
            "Google_Search": {"loc": 0.0, "scale": round(6.7 * 0.25 / 2.60, 3)},
        },
    },
    "cvr_params": {
        "noisy_cvr": {
            "Facebook": {"loc": 0.0, "scale": 0.01},
            "Instagram": {"loc": 0.0, "scale": 0.01},
            "TikTok": {"loc": 0.0, "scale": 0.005},
            "YouTube": {"loc": 0.0, "scale": 0.0025},
            "Google_Search": {"loc": 0.0, "scale": 0.01},
        },
    },
    "adstock_params": {
        "adstock": {
            "Facebook": {"type": "geometric", "params": {"lambda": 0.10}},
            "Instagram": {"type": "geometric", "params": {"lambda": 0.12}},
            "TikTok": {"type": "geometric", "params": {"lambda": 0.15}},
            "YouTube": {"type": "geometric", "params": {"lambda": 0.20}},
            "Google_Search": {"type": "geometric", "params": {"lambda": 0.08}},
        },
        "saturation": {
            "Facebook": {"type": "scurve", "params": {"alpha": 4.0, "gamma": 0.20}},
            "Instagram": {"type": "scurve", "params": {"alpha": 3.0, "gamma": 0.25}},
            "TikTok": {"type": "scurve", "params": {"alpha": 2.0, "gamma": 0.40}},
            "YouTube": {"type": "scurve", "params": {"alpha": 3.0, "gamma": 0.30}},
            "Google_Search": {"type": "scurve", "params": {"alpha": 1.0, "gamma": 0.50}},
        },
    },
    "output_params": {"aggregation_level": "daily"},
}

CFG_TARGET_CVR = {
    "Facebook": 0.845 * 0.152 * 0.422 * 0.468,
    "Instagram": 0.845 * 0.152 * 0.422 * 0.468,
    "TikTok": 0.845 * 0.152 * 0.422 * 0.468,
    "Google_Search": 0.0818,
}
CFG_TARGET_ROAS = {"Facebook": 1.88, "Instagram": 1.52, "TikTok": 1.47, "YouTube": 2.04, "Google_Search": 3.18}
media = CONFIG["media_params"]
param_source_df = pd.DataFrame(
    [
        (
            "Facebook",
            "CPM",
            media["true_cpm"]["Facebook"],
            "Stackmatix FB CPM by country 2026: ไทย $1.20-3.20 x 33",
            "https://stackmatix.com/blog/facebook-ads-cpm-by-country-2026",
        ),
        ("Instagram", "CPM", media["true_cpm"]["Instagram"], "FB x 1.43 (ไม่พบค่าไทย)", ""),
        (
            "TikTok",
            "CPM",
            media["true_cpm"]["TikTok"],
            "FB ไทย x WordStream TikTok $6 / Stackmatix FB สหรัฐฯ $13.65",
            "https://www.wordstream.com/blog/tiktok-ads-cost",
        ),
        ("YouTube", "CPM", media["true_cpm"]["YouTube"], "FB x 3.57 (ไม่พบค่าไทย)", ""),
        (
            "Google_Search",
            "CPC",
            media["true_cpc"]["Google_Search"],
            "Relevant Audience ค่ามัธยฐาน CPC ไทย",
            "https://www.relevantaudience.com",
        ),
        (
            "all",
            "AOV",
            TH_AOV_THB,
            "ค่าสมมติ (ไม่พบ AOV ไทยทางการ); สนค. ส่วนใหญ่ < 1,000 บาท/ครั้ง",
            "https://www.thairath.co.th/money/economics/thailand_econ/2767158",
        ),
        (
            "Facebook/Instagram/TikTok",
            "CVR click->purchase",
            CFG_TARGET_CVR["Facebook"],
            "MHI Meta funnel 2026 (LPV x ATC x checkout x purchase)",
            "",
        ),
        (
            "Google_Search",
            "CVR click->conv",
            0.0818,
            "WordStream Google Ads benchmarks 2026",
            "https://www.wordstream.com",
        ),
        ("YouTube", "ROAS target", 2.04, "Common Thread Q1 2026 iROAS (ข้อยกเว้น: ปรับ true_cvr ให้ตรง)", ""),
    ],
    columns=["channel", "parameter", "value", "source", "url"],
)


def default_config() -> dict:
    return copy.deepcopy(CONFIG)
