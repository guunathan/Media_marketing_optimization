from __future__ import annotations

import numpy as np
import pandas as pd

VF_CHANNELS = {"Facebook": "FB", "Instagram": "IG", "Google_Search": "GS", "YouTube": "YT", "TikTok": "TT"}

VF_PLATFORM = {
    "Facebook": "Meta",
    "Instagram": "Meta",
    "Google_Search": "Google",
    "YouTube": "Google",
    "TikTok": "TikTok",
}

VF_VAT_RATE = 0.07

VF_VAT_START = pd.Timestamp("2021-09-01")

VF_CREATIVE_PCT = 0.25


def build(ns: dict) -> dict:
    result = ns.get("result")
    vat_creative_benchmark_df = pd.DataFrame(
        [
            (
                "vat",
                "vat_rate",
                0.07,
                "1999..2027-09-30",
                "อัตราลดจาก 10% ต่ออายุด้วยพระราชกฤษฎีกามาตลอด ล่าสุดถึง 2027-09-30",
                "https://kpmg.com/us/en/taxnewsflash/news/2026/09/thailand-reduced-7-percent-vat-rate-extended-through-september-2027.html",
            ),
            (
                "vat",
                "eservice_vat_start",
                None,
                "2021-09-01",
                "แพลตฟอร์มต่างประเทศเก็บ VAT จากผู้ซื้อไทยที่ไม่ได้จด VAT",
                "https://www.ey.com/en_gl/tax-alerts/thailand-s-application-of-vat-on-digital-services-e-services-provided-by-foreign-operators-will-apply-as-of-1-september-2021",
            ),
            (
                "vat",
                "tiktok_ads_vat_note",
                None,
                "2021-09-01..",
                "หน้า help ของ TikTok Ads เรื่อง VAT ไทย",
                "https://ads.tiktok.com/help/article/thailand-vat?lang=en",
            ),
            (
                "creative",
                "pct_of_media_traditional",
                0.25,
                "2014",
                "production 20% : media 80% (แบบดั้งเดิม) -> 20/80 = 0.25 ใช้เป็นค่าเริ่ม",
                "https://viget.com/articles/the-production-vs.-media-split-in-the-digital-age",
            ),
            (
                "creative",
                "pct_of_media_tv_low",
                round(10 / 90, 4),
                "2014",
                "TV: media 90% : production 10% -> 0.111 (ขอบล่าง)",
                "https://viget.com/articles/the-production-vs.-media-split-in-the-digital-age",
            ),
            (
                "creative",
                "pct_of_media_performance_high",
                round(25 / 55, 4),
                "2026-05-27",
                "performance: creative 15-25% : media 55-70% (ความเห็นผู้เขียน) -> สูงสุด 0.455",
                "https://creativepool.com/bhiorns/articles/marketing-budget-breakdown-what-brands-actually-spend-on-creative-media-and-content.34706",
            ),
        ],
        columns=["topic", "metric", "value", "period", "note", "source_url"],
    )
    _vf_src = result.df.reset_index() if result.df.index.name in ("date", "week_start") else result.df.copy()
    _vf_src["date"] = pd.to_datetime(_vf_src["date"])
    _vf_rows = []
    for _c, _code in VF_CHANNELS.items():
        _vf_rows.append(
            pd.DataFrame(
                {
                    "date": _vf_src["date"],
                    "channel": _c,
                    "channel_code": _code,
                    "platform": VF_PLATFORM[_c],
                    "spend": _vf_src[f"{_c}_spend"].astype(float),
                }
            )
        )
    _vf = pd.concat(_vf_rows, ignore_index=True).dropna(subset=["spend"])
    _vf_on = _vf["date"] >= VF_VAT_START
    _vf["vat_rate_law"] = VF_VAT_RATE
    _vf["vat_charged"] = _vf_on.astype(int)
    _vf["vat_rule"] = np.where(_vf_on, "ESERVICE_VAT_7PCT", "PRE_ESERVICE_NO_VAT")
    _vf["vat_and_fees"] = (_vf["spend"] * VF_VAT_RATE * _vf["vat_charged"]).round(2)
    _vf["creative_pct_of_spend"] = VF_CREATIVE_PCT
    _vf["creative_production_cost"] = (_vf["spend"] * VF_CREATIVE_PCT).round(2)
    _vf["influencer_fee"] = np.nan
    _vf["influencer_note"] = "NO_INFLUENCER_CHANNEL_IN_SIM"
    _vf["total_cost"] = (_vf["spend"] + _vf["vat_and_fees"] + _vf["creative_production_cost"]).round(2)
    _vf["is_imputed"] = 1
    vat_fees_daily_df = _vf.sort_values(["date", "channel"]).reset_index(drop=True)
    _vf_m = vat_fees_daily_df.assign(month=vat_fees_daily_df["date"].dt.to_period("M").dt.to_timestamp())
    vat_fees_monthly_df = _vf_m.groupby(["month", "channel", "channel_code"], as_index=False).agg(
        n_days=("date", "size"),
        spend=("spend", "sum"),
        vat_and_fees=("vat_and_fees", "sum"),
        creative_production_cost=("creative_production_cost", "sum"),
        total_cost=("total_cost", "sum"),
        vat_charged_days=("vat_charged", "sum"),
    )
    vat_fees_monthly_df.insert(
        0,
        "campaign_id",
        "CMP_" + vat_fees_monthly_df["channel_code"] + "_" + vat_fees_monthly_df["month"].dt.strftime("%Y%m"),
    )
    vat_fees_monthly_df["influencer_fee"] = np.nan
    vat_fees_monthly_df["is_imputed"] = 1
    return {
        "VF_CHANNELS": VF_CHANNELS,
        "VF_PLATFORM": VF_PLATFORM,
        "VF_VAT_RATE": VF_VAT_RATE,
        "VF_VAT_START": VF_VAT_START,
        "VF_CREATIVE_PCT": VF_CREATIVE_PCT,
        "vat_creative_benchmark_df": vat_creative_benchmark_df,
        "vat_fees_daily_df": vat_fees_daily_df,
        "vat_fees_monthly_df": vat_fees_monthly_df,
    }
