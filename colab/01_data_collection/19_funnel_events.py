import numpy as _fnnp
import pandas as _fnpd

_FN_URL = "https://mhigrowthengine.com/blog/meta-ads-funnel-benchmarks-2026/"
funnel_benchmark_df = _fnpd.DataFrame([
    ("landing_page_view_rate", "link_clicks", 60, 75.2, 84.5, 90.3, 76.6),
    ("add_to_cart_rate", "landing_page_views", 60, 8.0, 15.2, 23.6, 18.9),
    ("checkout_rate", "add_to_cart", 59, 25.6, 42.2, 70.5, 54.2),
    ("purchase_rate", "initiate_checkout", 60, 37.0, 46.8, 61.9, 30.3),
    ("purchases_per_lpv", "landing_page_views", 60, 2.24, 3.03, 3.94, 3.10),
    ("purchases_per_link_click", "link_clicks", 60, 1.42, 2.44, 3.15, 2.38),
], columns=["metric", "denominator", "n_brands", "p25_pct", "median_pct", "p75_pct", "pooled_pct"])
funnel_benchmark_df["period"] = "2026-01-08..2026-09-07"
funnel_benchmark_df["source_url"] = _FN_URL

_fn_m = funnel_benchmark_df.set_index("metric")["median_pct"] / 100
FN_ATC_RATE, FN_CHECKOUT_RATE, FN_PURCHASE_RATE = _fn_m["add_to_cart_rate"], _fn_m["checkout_rate"], _fn_m["purchase_rate"]
FN_MISSING = ["view_content", "add_payment_info", "registrations", "app_installs"]

if "click_types_daily_df" not in globals():
    raise NameError("ต้องรันหัวข้อ 'Link clicks, all clicks & landing page views' ก่อน")
_fn = click_types_daily_df[["date", "channel", "link_clicks", "landing_page_views"]].copy()
_fn["add_to_cart"] = _fnnp.round(_fn["landing_page_views"] * FN_ATC_RATE)
_fn["initiate_checkout"] = _fnnp.round(_fn["add_to_cart"] * FN_CHECKOUT_RATE)
_fn["funnel_purchases"] = _fnnp.round(_fn["initiate_checkout"] * FN_PURCHASE_RATE)
_fn["atc_per_lpv"] = (_fn["add_to_cart"] / _fn["landing_page_views"]).round(4)
_fn["purchases_per_lpv"] = (_fn["funnel_purchases"] / _fn["landing_page_views"]).round(5)
for _k in FN_MISSING:
    _fn[_k] = _fnnp.nan
_fn["rate_source"] = _fnnp.where(_fn["landing_page_views"].notna(), "MHI_META_DTC_2026_MEDIAN", "NO_LPV")
_fn["missing_note"] = _fnnp.where(_fn["landing_page_views"].notna(),
                                  "view_content/add_payment_info/registrations: NO_PUBLIC_RATE; app_installs: NO_APP_IN_SCOPE",
                                  "NO_LPV: no public LPV ratio for this channel")
_fn["is_imputed"] = 1
funnel_events_daily_df = _fn.sort_values(["date", "channel"]).reset_index(drop=True)

print(f"ATC/LPV {FN_ATC_RATE:.3f} x checkout/ATC {FN_CHECKOUT_RATE:.3f} x purchase/checkout {FN_PURCHASE_RATE:.3f} "
      f"= purchases/LPV {FN_ATC_RATE * FN_CHECKOUT_RATE * FN_PURCHASE_RATE:.4f} (MHI median 0.0303)")
print("funnel_events_daily_df:", funnel_events_daily_df.shape, funnel_events_daily_df["date"].min().date(), "->", funnel_events_daily_df["date"].max().date())
funnel_events_daily_df.to_csv("funnel_events_daily.csv", index=False)
funnel_benchmark_df


import matplotlib.pyplot as plt
from IPython.display import display
def _fn_fields(df):
    return _fnpd.DataFrame({
        "field_name": df.columns, "dtype": df.dtypes.astype(str).values,
        "n_unique": df.nunique().values, "n_null": df.isna().sum().values,
        "min": [df[c].min() for c in df.columns], "max": [df[c].max() for c in df.columns],
        "example": [df[c].iloc[0] for c in df.columns]})

_d = funnel_events_daily_df
print(f"=== funnel_events_daily_df: {_d.shape[0]:,} rows x {_d.shape[1]} columns ===")
print(f"ช่วงวันที่ : {_d['date'].min().date()} -> {_d['date'].max().date()}")
print(f"แถวซ้ำทั้งแถว: {_d.duplicated().sum()} | key ซ้ำ (date + channel): {_d.duplicated(['date', 'channel']).sum()}")
print(f"null รวม  : {int(_d.isna().sum().sum())}")
display(_fn_fields(_d))
print("ที่มาของ null (ตั้งใจ):")
display(_d.isna().groupby(_d["channel"]).sum().loc[:, lambda x: x.sum() > 0])

_k = _d[_d["landing_page_views"].notna()]
print("ตรวจ: funnel ลดลงทุกขั้น (LPV >= ATC >= checkout >= purchases):",
      bool(((_k["landing_page_views"] >= _k["add_to_cart"]) & (_k["add_to_cart"] >= _k["initiate_checkout"])
            & (_k["initiate_checkout"] >= _k["funnel_purchases"])).all()))

print("\nยอดรวมทั้งช่วง (ล้าน) และอัตราต่อขั้น:")
_t = _k.groupby("channel")[["link_clicks", "landing_page_views", "add_to_cart", "initiate_checkout", "funnel_purchases"]].sum()
display((_t / 1e6).round(3))
display(_fnpd.DataFrame({"lpv/link": _t["landing_page_views"] / _t["link_clicks"], "atc/lpv": _t["add_to_cart"] / _t["landing_page_views"],
                         "checkout/atc": _t["initiate_checkout"] / _t["add_to_cart"], "purchase/checkout": _t["funnel_purchases"] / _t["initiate_checkout"],
                         "purchase/link": _t["funnel_purchases"] / _t["link_clicks"]}).round(4))
print("เทียบ MHI: purchases/link clicks ค่ากลาง 2.44% (IQR 1.42-3.15%)")
if "cost_metrics_daily_df" in globals():
    _c = cost_metrics_daily_df[cost_metrics_daily_df["channel"].isin(_t.index)].groupby("channel")["conversions"].sum()
    print("เทียบ (ไม่ได้รวมตาราง): conversions ของ sim / funnel_purchases ต่อช่องทาง:")
    display((_c / _t["funnel_purchases"]).round(2).rename("sim_conv_over_funnel").to_frame())

_fnfig, _fnax = plt.subplots(1, 2, figsize=(15, 3.6))
_steps = ["link_clicks", "landing_page_views", "add_to_cart", "initiate_checkout", "funnel_purchases"]
(_t.loc["Facebook", _steps] / 1e6).plot(kind="bar", ax=_fnax[0]); _fnax[0].set_title("Facebook funnel, whole period (million)", loc="left")
_fnax[0].tick_params(axis="x", rotation=20)
(_k.set_index("date").groupby("channel")["funnel_purchases"].resample("MS").sum().unstack(0) / 1e3).plot(ax=_fnax[1], lw=1.2)
_fnax[1].set_title("Monthly funnel_purchases (thousand)", loc="left")
for _ax in _fnax:
    _ax.set_xlabel(""); _ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
