import numpy as _ronp
import pandas as _ropd

orders_benchmark_df = _ropd.DataFrame([
    ("Salesfire Trends", "items_per_order", 3.81, "ย้อนหลัง 12 เดือน (ม.ค.-ธ.ค. 2026)",
     "ร้านค้าออนไลน์ที่ใช้ Salesfire (สหราชอาณาจักร), ไม่ระบุจำนวนร้าน",
     "https://trends.salesfire.co.uk/insights/average-order-items"),
    ("Top Growth Marketing", "returning_revenue_share_pct", 38.5, "12 เดือน 2025-2026",
     "ค่ากลาง 33 ร้าน DTC, 24.7M sessions, 325,177 transactions, GA4 newVsReturning (IQR 31.3-45.7)",
     "https://topgrowthmarketing.com/dtc-ecommerce-benchmarks/returning-vs-new-customers/"),
    ("Metorik", "aov_new_usd_store_median", 99.0, "2025",
     "65M+ orders, 6,000+ ร้าน WooCommerce, ค่ากลางรายร้าน",
     "https://metorik.com/blog/returning-vs-new-customer-value-benchmarks"),
    ("Metorik", "aov_returning_usd_store_median", 108.0, "2025",
     "65M+ orders, 6,000+ ร้าน WooCommerce, ค่ากลางรายร้าน (ถ่วงน้ำหนักแล้วกลับด้าน: new 117 / returning 94)",
     "https://metorik.com/blog/returning-vs-new-customer-value-benchmarks"),
    ("KPMG", "thai_vat_rate_pct", 7.0, "ใช้ตลอด 2015-2025, ต่ออายุถึง 2027-09-30",
     "อัตราลดจาก 10%",
     "https://kpmg.com/us/en/taxnewsflash/news/2026/09/thailand-reduced-7-percent-vat-rate-extended-through-september-2027.html"),
], columns=["source", "metric", "value", "period", "note", "source_url"])

_rob = orders_benchmark_df.set_index("metric")["value"]
RO_VAT_RATE = _rob["thai_vat_rate_pct"] / 100
RO_UNITS_PER_ORDER = float(_rob["items_per_order"])
RO_RET_REV_SHARE = _rob["returning_revenue_share_pct"] / 100
RO_AOV_RATIO = _rob["aov_returning_usd_store_median"] / _rob["aov_new_usd_store_median"]
RO_RET_ORDER_SHARE = float((RO_RET_REV_SHARE / RO_AOV_RATIO) / (RO_RET_REV_SHARE / RO_AOV_RATIO + (1 - RO_RET_REV_SHARE)))

if "conversion_value_daily_df" not in globals():
    raise NameError("ต้องรันหัวข้อ 'Conversion value, ROAS & click/view-through split' ก่อน")
_ro = conversion_value_daily_df[["date", "channel", "conversions", "conversion_value"]].rename(
    columns={"conversions": "orders", "conversion_value": "revenue"}).copy()
_ro["aov"] = (_ro["revenue"] / _ro["orders"].where(_ro["orders"] > 0)).round(4)
_ro["revenue_net"] = (_ro["revenue"] / (1 + RO_VAT_RATE)).round(2)
_ro["vat_on_sales"] = (_ro["revenue"] - _ro["revenue_net"]).round(2)
_ro["units_per_order"] = RO_UNITS_PER_ORDER
_ro["units_sold"] = (_ro["orders"] * RO_UNITS_PER_ORDER).round(4)
_ro["returning_customer_orders"] = (_ro["orders"] * RO_RET_ORDER_SHARE).round(4)
_ro["new_customer_orders"] = (_ro["orders"] - _ro["returning_customer_orders"]).round(4)
_den = (1 - RO_RET_ORDER_SHARE) + RO_RET_ORDER_SHARE * RO_AOV_RATIO
_ro["aov_new"] = (_ro["aov"] / _den).round(4)
_ro["aov_returning"] = (_ro["aov"] * RO_AOV_RATIO / _den).round(4)
_ro["revenue_returning"] = (_ro["revenue"] * RO_RET_REV_SHARE).round(2)
_ro["revenue_new"] = (_ro["revenue"] - _ro["revenue_returning"]).round(2)
_ro["source_note"] = "orders=sim conversions; units=Salesfire 3.81; returning=TopGrowth 38.5% rev + Metorik AOV 108/99; VAT 7% incl."
_ro["is_imputed"] = 1
orders_revenue_daily_df = _ro.sort_values(["date", "channel"]).reset_index(drop=True)

print(f"VAT {RO_VAT_RATE:.0%} | units/order {RO_UNITS_PER_ORDER} | returning revenue share {RO_RET_REV_SHARE:.1%} | "
      f"AOV ratio {RO_AOV_RATIO:.4f} -> returning order share {RO_RET_ORDER_SHARE:.2%}")
print("orders_revenue_daily_df:", orders_revenue_daily_df.shape, orders_revenue_daily_df["date"].min().date(), "->", orders_revenue_daily_df["date"].max().date())
orders_revenue_daily_df.to_csv("orders_revenue_daily.csv", index=False)
orders_benchmark_df


import matplotlib.pyplot as plt
from IPython.display import display
def _ro_fields(df):
    return _ropd.DataFrame({
        "field_name": df.columns, "dtype": df.dtypes.astype(str).values,
        "n_unique": df.nunique().values, "n_null": df.isna().sum().values,
        "min": [df[c].min() for c in df.columns], "max": [df[c].max() for c in df.columns],
        "example": [df[c].iloc[0] for c in df.columns]})

_d = orders_revenue_daily_df
print(f"=== orders_revenue_daily_df: {_d.shape[0]:,} rows x {_d.shape[1]} columns ===")
print(f"ช่วงวันที่ : {_d['date'].min().date()} -> {_d['date'].max().date()}")
print(f"แถวซ้ำทั้งแถว: {_d.duplicated().sum()} | key ซ้ำ (date + channel): {_d.duplicated(['date', 'channel']).sum()}")
print(f"null รวม  : {int(_d.isna().sum().sum())}")
display(_ro_fields(_d))

_ok = _d["orders"] > 0
print("ตรวจ: new + returning orders = orders:", bool(_ronp.allclose(_d["new_customer_orders"] + _d["returning_customer_orders"], _d["orders"], atol=1e-3)))
print("ตรวจ: revenue_new + revenue_returning = revenue:", bool(_ronp.allclose(_d["revenue_new"] + _d["revenue_returning"], _d["revenue"], atol=0.02)))
print("ตรวจ: aov_new x new + aov_ret x ret = revenue:", bool(_ronp.allclose(
    (_d["aov_new"] * _d["new_customer_orders"] + _d["aov_returning"] * _d["returning_customer_orders"])[_ok], _d["revenue"][_ok], rtol=1e-3)))
print("ตรวจ: revenue_net + vat_on_sales = revenue:", bool(_ronp.allclose(_d["revenue_net"] + _d["vat_on_sales"], _d["revenue"], atol=0.02)))

print("ผลรวมรายช่องทาง (ทั้งช่วง):")
_t = _d.groupby("channel")[["orders", "units_sold", "revenue", "revenue_net", "new_customer_orders", "returning_customer_orders"]].sum()
_t["aov"] = _t["revenue"] / _t["orders"]
display(_t.round(1))
print("ค่าสถิติรายวัน:")
display(_d[["orders", "units_sold", "aov", "aov_new", "aov_returning", "revenue", "revenue_net"]].describe().T.round(2))

_rofig, _roax = plt.subplots(1, 2, figsize=(15, 3.6))
(_d.set_index("date").groupby("channel")["orders"].resample("MS").sum() / 1e3).unstack(0).plot(ax=_roax[0], lw=1)
_roax[0].set_title("Monthly orders by channel (thousand)", loc="left"); _roax[0].legend(fontsize=7, frameon=False)
_y = _d.assign(year=_d["date"].dt.year).groupby("year")[["new_customer_orders", "returning_customer_orders"]].sum() / 1e6
_y.plot(kind="bar", stacked=True, ax=_roax[1], color=["#4C72B0", "#DD8452"], width=0.8)
_roax[1].set_title("Yearly orders: new vs returning (million)", loc="left"); _roax[1].legend(fontsize=7, frameon=False)
for _ax in _roax:
    _ax.set_xlabel(""); _ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
