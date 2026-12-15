import numpy as _cvnp
import pandas as _cvpd

attribution_benchmark_df = _cvpd.DataFrame([
    ("Thesis via BMG360", "Meta", "view_through_share_pct", 34.0, "30 วัน (re-run ของงาน มี.ค. 2021)",
     "70 บัญชี ecommerce สหรัฐฯ, ~$12M, 7-day click + 1-day view",
     "https://www.bmg360.com/blog/post/a-new-look-at-incrementality-on-facebook-and-instagram-benchmarking-view-through-conversions-as"),
    ("Jon Loomer", "Meta", "one_day_click_share_of_7day_click_pct", round(3890 / 3947 * 100, 1), "ตัวอย่างบัญชีเดียว (โพสต์ 2023-10-02)",
     "ไม่ใช่ตัวแทน ใช้ดูเท่านั้น ไม่ได้ใช้สร้าง lag",
     "https://www.jonloomer.com/compare-attribution-settings-get-the-most-of-meta-conversion-data/"),
], columns=["source", "platform", "metric", "value", "period", "note", "source_url"])

CV_REVENUE_PER_CONV = float(CONFIG["basic_params"]["revenue_per_conv"])
CV_VIEW_SHARE = {"Facebook": 0.34, "Instagram": 0.34}

if "cost_metrics_daily_df" not in globals():
    raise NameError("ต้องรันหัวข้อ 'Cost metrics: cpa / cost_per_lead / cpv / cost_per_install' ก่อน")
_cv = cost_metrics_daily_df[["date", "channel", "spend", "conversions"]].copy()
_cv["revenue_per_conv"] = CV_REVENUE_PER_CONV
_cv["conversion_value"] = (_cv["conversions"] * CV_REVENUE_PER_CONV).round(2)
_cv["platform_roas"] = (_cv["conversion_value"] / _cv["spend"].where(_cv["spend"] > 0)).round(4)
_cv["view_through_share"] = _cv["channel"].map(CV_VIEW_SHARE)
_cv["view_through_conversions"] = (_cv["conversions"] * _cv["view_through_share"]).round(4)
_cv["click_through_conversions"] = (_cv["conversions"] - _cv["view_through_conversions"]).round(4)
for _k in ["conversion_lag_days", "offline_conversions", "assisted_conversions"]:
    _cv[_k] = _cvnp.nan
_cv["split_source"] = _cvnp.where(_cv["view_through_share"].notna(), "THESIS_META_1DV_34PCT", "NO_PUBLIC_SPLIT")
_cv["missing_note"] = "conversion_lag_days: NO_REPRESENTATIVE_PUBLIC_DATA; offline/assisted: NEEDS_REAL_BACKEND"
_cv["is_imputed"] = 1
conversion_value_daily_df = _cv.sort_values(["date", "channel"]).reset_index(drop=True)

print(f"revenue_per_conv = {CV_REVENUE_PER_CONV} | view-through share (FB/IG) = 0.34")
print("conversion_value_daily_df:", conversion_value_daily_df.shape, conversion_value_daily_df["date"].min().date(), "->", conversion_value_daily_df["date"].max().date())
conversion_value_daily_df.to_csv("conversion_value_roas_daily.csv", index=False)
attribution_benchmark_df


import matplotlib.pyplot as plt
from IPython.display import display
def _cv_fields(df):
    return _cvpd.DataFrame({
        "field_name": df.columns, "dtype": df.dtypes.astype(str).values,
        "n_unique": df.nunique().values, "n_null": df.isna().sum().values,
        "min": [df[c].min() for c in df.columns], "max": [df[c].max() for c in df.columns],
        "example": [df[c].iloc[0] for c in df.columns]})

_d = conversion_value_daily_df
print(f"=== conversion_value_daily_df: {_d.shape[0]:,} rows x {_d.shape[1]} columns ===")
print(f"ช่วงวันที่ : {_d['date'].min().date()} -> {_d['date'].max().date()}")
print(f"แถวซ้ำทั้งแถว: {_d.duplicated().sum()} | key ซ้ำ (date + channel): {_d.duplicated(['date', 'channel']).sum()}")
print(f"null รวม  : {int(_d.isna().sum().sum())}")
display(_cv_fields(_d))
print("ที่มาของ null (ตั้งใจ):")
display(_d.isna().groupby(_d["channel"]).sum().loc[:, lambda x: x.sum() > 0])

_m = _d[_d["view_through_share"].notna()]
print("ตรวจ: click + view = conversions (FB/IG):", bool(_cvnp.allclose(_m["click_through_conversions"] + _m["view_through_conversions"], _m["conversions"], atol=1e-3)))
_tot = _d.groupby("channel")[["spend", "conversion_value"]].sum()
_tot["roas_total"] = _tot["conversion_value"] / _tot["spend"]
_tot["roi_total"] = _tot["roas_total"] - 1
_tot["sim_channel_roi"] = _tot.index.map(lambda c: float(result.channel_roi[c]) if c in result.channel_roi else _cvnp.nan)
print("ตรวจ: ROAS รวม - 1 = result.channel_roi:", bool(_cvnp.allclose(_tot["roi_total"], _tot["sim_channel_roi"], rtol=1e-3)))
display(_tot.round(4))

print("platform_roas ค่ากลางรายปี:")
display(_d.assign(year=_d["date"].dt.year).pivot_table(index="year", columns="channel", values="platform_roas", aggfunc="median").round(2))

_cvfig, _cvax = plt.subplots(1, 2, figsize=(15, 3.6))
_d.boxplot(column="platform_roas", by="channel", ax=_cvax[0], showfliers=False); _cvax[0].set_title("platform_roas by channel (no outliers)", loc="left")
_cvax[0].set_yscale("log")
(_m.set_index("date").groupby("channel")[["click_through_conversions", "view_through_conversions"]].resample("YS").sum() / 1e6).unstack(0).plot(ax=_cvax[1], lw=1.2)
_cvax[1].set_title("Yearly click vs view-through conversions, FB/IG (million)", loc="left")
for _ax in _cvax:
    _ax.set_xlabel(""); _ax.spines[["top", "right"]].set_visible(False)
_cvax[1].legend(fontsize=7, frameon=False)
plt.suptitle(""); plt.tight_layout(); plt.show()
