import numpy as _lcnp
import pandas as _lcpd

click_ratio_benchmark_df = _lcpd.DataFrame([
    ("Databox", "Meta", "ctr_all_pct", 1.899, "monthly update, seen 2026-12-11", "ค่ากลาง 2,800+ บริษัท", "https://databox.com/benchmarks/facebook-benchmarks"),
    ("Databox", "Meta", "ctr_link_pct", 1.17685, "monthly update, seen 2026-12-11", "ค่ากลาง 2,800+ บริษัท", "https://databox.com/benchmarks/facebook-benchmarks"),
    ("Databox", "Meta", "clicks_all_median", 6685, "monthly update, seen 2026-12-11", "ค่ากลางต่อบัญชี (all/link = 1.52)", "https://databox.com/benchmarks/facebook-benchmarks"),
    ("Databox", "Meta", "link_clicks_median", 4395.5, "monthly update, seen 2026-12-11", "ค่ากลางต่อบัญชี", "https://databox.com/benchmarks/facebook-benchmarks"),
    ("Coupler.io", "Meta", "ctr_all_pct", 1.9, "2026", "ไม่ระบุที่มา ใช้เทียบเท่านั้น", "https://blog.coupler.io/facebook-ads-statistics/"),
    ("Coupler.io", "Meta", "ctr_link_pct", 1.18, "2026", "ไม่ระบุที่มา ใช้เทียบเท่านั้น", "https://blog.coupler.io/facebook-ads-statistics/"),
    ("MHI Growth Engine", "Meta", "lpv_rate_median_pct", 84.5, "2026-01-08..2026-09-07", "60 แบรนด์ DTC, IQR 75.2-90.3", "https://mhigrowthengine.com/blog/meta-ads-funnel-benchmarks-2026/"),
    ("MHI Growth Engine", "Meta", "lpv_rate_pooled_pct", 76.6, "2026-01-08..2026-09-07", "pooled (ถ่วงตาม clicks) ใช้เทียบ", "https://mhigrowthengine.com/blog/meta-ads-funnel-benchmarks-2026/"),
], columns=["source", "platform", "metric", "value", "period", "note", "source_url"])

_lc_b = click_ratio_benchmark_df.set_index(["source", "metric"])["value"]
LC_ALL_PER_LINK = round(_lc_b[("Databox", "ctr_all_pct")] / _lc_b[("Databox", "ctr_link_pct")], 4)
LC_LPV_RATE = _lc_b[("MHI Growth Engine", "lpv_rate_median_pct")] / 100
LC_META = ["Facebook", "Instagram"]

_lc = channel_clicks_daily_df[["date", "channel", "impressions", "clicks"]].rename(columns={"clicks": "link_clicks"}).copy()
_lc["link_clicks"] = _lc["link_clicks"].astype(float)
_lc_meta = _lc["channel"].isin(LC_META)
_lc["clicks_all_per_link"] = _lcnp.where(_lc_meta, LC_ALL_PER_LINK, _lcnp.nan)
_lc["clicks_all"] = _lcnp.round(_lc["link_clicks"] * _lc["clicks_all_per_link"])
_lc["lpv_rate"] = _lcnp.where(_lc_meta, LC_LPV_RATE, _lcnp.nan)
_lc["landing_page_views"] = _lcnp.round(_lc["link_clicks"] * _lc["lpv_rate"])
_lc["ctr_link"] = (_lc["link_clicks"] / _lc["impressions"]).round(6)
_lc["ctr_all"] = (_lc["clicks_all"] / _lc["impressions"]).round(6)
_lc["link_clicks_source"] = "WORDSTREAM_CTR (channel_clicks_daily_df)"
_lc["ratio_note"] = _lcnp.where(_lc_meta, "DATABOX_ALL_PER_LINK + MHI_LPV_MEDIAN", "NO_PUBLIC_RATIO")
_lc["is_imputed"] = 1
click_types_daily_df = _lc.sort_values(["date", "channel"]).reset_index(drop=True)

print(f"clicks_all / link_clicks = {LC_ALL_PER_LINK} | landing page view rate = {LC_LPV_RATE}")
print("click_types_daily_df:", click_types_daily_df.shape, click_types_daily_df["date"].min().date(), "->", click_types_daily_df["date"].max().date())
click_types_daily_df.to_csv("click_types_daily.csv", index=False)
click_ratio_benchmark_df


import matplotlib.pyplot as plt
from IPython.display import display
def _lc_fields(df):
    return _lcpd.DataFrame({
        "field_name": df.columns, "dtype": df.dtypes.astype(str).values,
        "n_unique": df.nunique().values, "n_null": df.isna().sum().values,
        "min": [df[c].min() for c in df.columns], "max": [df[c].max() for c in df.columns],
        "example": [df[c].iloc[0] for c in df.columns]})

_d = click_types_daily_df
print(f"=== click_types_daily_df: {_d.shape[0]:,} rows x {_d.shape[1]} columns ===")
print(f"ช่วงวันที่ : {_d['date'].min().date()} -> {_d['date'].max().date()}")
print(f"แถวซ้ำทั้งแถว: {_d.duplicated().sum()} | key ซ้ำ (date + channel): {_d.duplicated(['date', 'channel']).sum()}")
print(f"null รวม  : {int(_d.isna().sum().sum())}")
display(_lc_fields(_d))
print("ที่มาของ null (ตั้งใจ: TikTok/YouTube ไม่มีสัดส่วนสาธารณะ):")
display(_d.isna().groupby(_d["channel"]).sum().loc[:, lambda x: x.sum() > 0])

_m = _d[_d["channel"].isin(LC_META)]
print("ตรวจ: landing_page_views <= link_clicks <= clicks_all (FB/IG):",
      bool(((_m["landing_page_views"] <= _m["link_clicks"]) & (_m["link_clicks"] <= _m["clicks_all"])).all()))
print("ตรวจ: link_clicks ตรงกับ channel_clicks_daily_df:",
      bool(_lcnp.array_equal(_d.sort_values(["date", "channel"])["link_clicks"].to_numpy(),
                             channel_clicks_daily_df.sort_values(["date", "channel"])["clicks"].astype(float).to_numpy())))

print("\nค่ากลาง (median) รายช่องทาง:")
display(_d.groupby("channel")[["link_clicks", "clicks_all", "landing_page_views", "ctr_link", "ctr_all"]].median().round(5))
print("ctr_link เฉลี่ยรายปี (%):")
display((_d.assign(year=_d["date"].dt.year).pivot_table(index="year", columns="channel", values="ctr_link", aggfunc="mean") * 100).round(3))
print(f"เทียบ: Databox ctr_all 1.899% / link 1.177% | MHI link CTR video 2.04% non-video 1.40% (2026)")

_lcfig, _lcax = plt.subplots(1, 2, figsize=(15, 3.6))
_fb = _d[_d["channel"] == "Facebook"].set_index("date")[["clicks_all", "link_clicks", "landing_page_views"]].resample("MS").sum() / 1e6
_fb.plot(ax=_lcax[0], lw=1.2); _lcax[0].set_title("Facebook monthly clicks (million): all > link > LPV", loc="left")
_d.boxplot(column="ctr_link", by="channel", ax=_lcax[1], showfliers=False); _lcax[1].set_title("ctr_link by channel (no outliers)", loc="left")
for _ax in _lcax:
    _ax.set_xlabel(""); _ax.spines[["top", "right"]].set_visible(False)
plt.suptitle(""); plt.tight_layout(); plt.show()
