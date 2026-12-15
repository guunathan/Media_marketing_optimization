import numpy as _vfnp
import pandas as _vfpd

VF_CHANNELS = {"Facebook": "FB", "Instagram": "IG", "Google_Search": "GS", "YouTube": "YT", "TikTok": "TT"}
VF_PLATFORM = {"Facebook": "Meta", "Instagram": "Meta", "Google_Search": "Google", "YouTube": "Google", "TikTok": "TikTok"}
VF_VAT_RATE = 0.07
VF_VAT_START = _vfpd.Timestamp("2021-09-01")
VF_CREATIVE_PCT = 0.25

vat_creative_benchmark_df = _vfpd.DataFrame([
    ("vat", "vat_rate", 0.07, "1999..2027-09-30", "อัตราลดจาก 10% ต่ออายุด้วยพระราชกฤษฎีกามาตลอด ล่าสุดถึง 2027-09-30",
     "https://kpmg.com/us/en/taxnewsflash/news/2026/09/thailand-reduced-7-percent-vat-rate-extended-through-september-2027.html"),
    ("vat", "eservice_vat_start", None, "2021-09-01", "แพลตฟอร์มต่างประเทศเก็บ VAT จากผู้ซื้อไทยที่ไม่ได้จด VAT",
     "https://www.ey.com/en_gl/tax-alerts/thailand-s-application-of-vat-on-digital-services-e-services-provided-by-foreign-operators-will-apply-as-of-1-september-2021"),
    ("vat", "tiktok_ads_vat_note", None, "2021-09-01..", "หน้า help ของ TikTok Ads เรื่อง VAT ไทย",
     "https://ads.tiktok.com/help/article/thailand-vat?lang=en"),
    ("creative", "pct_of_media_traditional", 0.25, "2014", "production 20% : media 80% (แบบดั้งเดิม) -> 20/80 = 0.25 ใช้เป็นค่าเริ่ม",
     "https://viget.com/articles/the-production-vs.-media-split-in-the-digital-age"),
    ("creative", "pct_of_media_tv_low", round(10 / 90, 4), "2014", "TV: media 90% : production 10% -> 0.111 (ขอบล่าง)",
     "https://viget.com/articles/the-production-vs.-media-split-in-the-digital-age"),
    ("creative", "pct_of_media_performance_high", round(25 / 55, 4), "2026-05-27", "performance: creative 15-25% : media 55-70% (ความเห็นผู้เขียน) -> สูงสุด 0.455",
     "https://creativepool.com/bhiorns/articles/marketing-budget-breakdown-what-brands-actually-spend-on-creative-media-and-content.34706"),
], columns=["topic", "metric", "value", "period", "note", "source_url"])

_vf_src = result.df.reset_index() if result.df.index.name in ("date", "week_start") else result.df.copy()
_vf_src["date"] = _vfpd.to_datetime(_vf_src["date"])
_vf_rows = []
for _c, _code in VF_CHANNELS.items():
    _vf_rows.append(_vfpd.DataFrame({"date": _vf_src["date"], "channel": _c, "channel_code": _code,
                                     "platform": VF_PLATFORM[_c], "spend": _vf_src[f"{_c}_spend"].astype(float)}))
_vf = _vfpd.concat(_vf_rows, ignore_index=True).dropna(subset=["spend"])

_vf_on = _vf["date"] >= VF_VAT_START
_vf["vat_rate_law"] = VF_VAT_RATE
_vf["vat_charged"] = _vf_on.astype(int)
_vf["vat_rule"] = _vfnp.where(_vf_on, "ESERVICE_VAT_7PCT", "PRE_ESERVICE_NO_VAT")
_vf["vat_and_fees"] = (_vf["spend"] * VF_VAT_RATE * _vf["vat_charged"]).round(2)
_vf["creative_pct_of_spend"] = VF_CREATIVE_PCT
_vf["creative_production_cost"] = (_vf["spend"] * VF_CREATIVE_PCT).round(2)
_vf["influencer_fee"] = _vfnp.nan
_vf["influencer_note"] = "NO_INFLUENCER_CHANNEL_IN_SIM"
_vf["total_cost"] = (_vf["spend"] + _vf["vat_and_fees"] + _vf["creative_production_cost"]).round(2)
_vf["is_imputed"] = 1
vat_fees_daily_df = _vf.sort_values(["date", "channel"]).reset_index(drop=True)

_vf_m = vat_fees_daily_df.assign(month=vat_fees_daily_df["date"].dt.to_period("M").dt.to_timestamp())
vat_fees_monthly_df = (_vf_m.groupby(["month", "channel", "channel_code"], as_index=False)
                       .agg(n_days=("date", "size"), spend=("spend", "sum"), vat_and_fees=("vat_and_fees", "sum"),
                            creative_production_cost=("creative_production_cost", "sum"), total_cost=("total_cost", "sum"),
                            vat_charged_days=("vat_charged", "sum")))
vat_fees_monthly_df.insert(0, "campaign_id", "CMP_" + vat_fees_monthly_df["channel_code"] + "_" + vat_fees_monthly_df["month"].dt.strftime("%Y%m"))
vat_fees_monthly_df["influencer_fee"] = _vfnp.nan
vat_fees_monthly_df["is_imputed"] = 1

print("vat_creative_benchmark_df:", vat_creative_benchmark_df.shape)
print("vat_fees_daily_df       :", vat_fees_daily_df.shape, vat_fees_daily_df["date"].min().date(), "->", vat_fees_daily_df["date"].max().date())
print("vat_fees_monthly_df     :", vat_fees_monthly_df.shape)
vat_fees_daily_df.to_csv("vat_fees_creative_daily.csv", index=False)
vat_creative_benchmark_df


import matplotlib.pyplot as plt
from IPython.display import display
def _vf_fields(df):
    return _vfpd.DataFrame({
        "field_name": df.columns, "dtype": df.dtypes.astype(str).values,
        "n_unique": df.nunique().values, "n_null": df.isna().sum().values,
        "min": [df[c].min() for c in df.columns], "max": [df[c].max() for c in df.columns],
        "example": [df[c].iloc[0] for c in df.columns]})

_d = vat_fees_daily_df
print(f"=== vat_fees_daily_df: {_d.shape[0]:,} rows x {_d.shape[1]} columns ===")
print(f"ช่วงวันที่ : {_d['date'].min().date()} -> {_d['date'].max().date()}")
print(f"แถวซ้ำทั้งแถว: {_d.duplicated().sum()} | key ซ้ำ (date + channel): {_d.duplicated(['date', 'channel']).sum()}")
print(f"null รวม  : {int(_d.isna().sum().sum())} (ทั้งหมดคือ influencer_fee ที่ตั้งใจเว้นว่าง: {int(_d['influencer_fee'].isna().sum())})")
display(_vf_fields(_d))

print("ตรวจ: VAT = 0 ก่อน 2021-09-01:", bool((_d.loc[_d["date"] < VF_VAT_START, "vat_and_fees"] == 0).all()))
print("ตรวจ: VAT/spend = 0.07 หลัง 2021-09-01:", bool(_vfnp.allclose(_d.loc[_d["date"] >= VF_VAT_START, "vat_and_fees"],
                                                              _d.loc[_d["date"] >= VF_VAT_START, "spend"] * 0.07, atol=0.01)))
print("ตรวจ: total = spend + vat + creative:", bool(_vfnp.allclose(_d["total_cost"], _d["spend"] + _d["vat_and_fees"] + _d["creative_production_cost"], atol=0.02)))
print("ตรวจ: ผลรวมรายเดือน = รายวัน:", bool(_vfnp.isclose(vat_fees_monthly_df["total_cost"].sum(), _d["total_cost"].sum())))
_m = vat_fees_monthly_df
print(f"\n=== vat_fees_monthly_df: {_m.shape[0]:,} rows | campaign_id ซ้ำ: {_m['campaign_id'].duplicated().sum()} | เดือน VAT บางส่วน: "
      f"{int(((_m['vat_charged_days'] > 0) & (_m['vat_charged_days'] < _m['n_days'])).sum())}")
if "ad_campaign_df" in globals() and "campaign_id" in ad_campaign_df:
    print("campaign_id อยู่ใน ad_campaign_df ทั้งหมด:", bool(_m["campaign_id"].isin(ad_campaign_df["campaign_id"]).all()))

print("\nต้นทุนรายปี (ผลรวม, หน่วยเงินตาม sim):")
_y = _d.assign(year=_d["date"].dt.year).groupby("year")[["spend", "vat_and_fees", "creative_production_cost", "total_cost"]].sum()
_y["vat_pct_of_spend"] = (_y["vat_and_fees"] / _y["spend"] * 100).round(2)
_y["total_over_spend"] = (_y["total_cost"] / _y["spend"]).round(4)
display(_y.round({"spend": 0, "vat_and_fees": 0, "creative_production_cost": 0, "total_cost": 0}))
print("ความไว: total_cost ทั้งหมด / spend เมื่อเปลี่ยนสัดส่วนครีเอทีฟ (VAT เท่าเดิม):")
_vat_share = _d["vat_and_fees"].sum() / _d["spend"].sum()
display(_vfpd.DataFrame({"creative_pct": [0.111, 0.25, 0.455]}).assign(
    total_over_spend=lambda x: (1 + _vat_share + x["creative_pct"]).round(4)))

_vffig, _vfax = plt.subplots(1, 2, figsize=(15, 3.6))
_mm = _d.assign(month=_d["date"].dt.to_period("M").dt.to_timestamp()).groupby("month")[["spend", "vat_and_fees", "creative_production_cost"]].sum()
_vfax[0].stackplot(_mm.index, _mm["spend"], _mm["vat_and_fees"], _mm["creative_production_cost"],
                   labels=["spend", "vat_and_fees", "creative_production_cost"], alpha=0.85)
_vfax[0].axvline(VF_VAT_START, color="black", lw=0.8, ls="--"); _vfax[0].legend(loc="upper left", fontsize=8, frameon=False)
_vfax[0].set_title("Monthly cost stack, all channels (dashed = VAT start 2021-09-01)", loc="left")
_vfax[1].plot(_mm.index, _mm["vat_and_fees"] / _mm["spend"] * 100, lw=1.2)
_vfax[1].set_title("VAT as % of spend (monthly)", loc="left")
for _ax in _vfax: _ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
