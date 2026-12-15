import numpy as _pfnp
import pandas as _pfpd

profit_benchmark_df = _pfpd.DataFrame([
    ("NRF + Happy Returns", "online_return_rate_pct", 19.3, "2025 (เผยแพร่ 2025-10-15)",
     "ผู้บริโภค 2,006 คน + ผู้บริหาร ecommerce 358 คน, สหรัฐฯ; อัตรารวมทุกช่องทาง 15.8%",
     "https://nrf.com/media-center/press-releases/consumers-expected-to-return-nearly-850-billion-in-merchandise-in-2025"),
    ("Damodaran (NYU Stern)", "gross_margin_pct", 33.18, "ม.ค. 2026",
     "Retail (General) 23 บริษัท สหรัฐฯ; ช่วงของกลุ่ม retail อื่น 21.96 (Automotive) - 35.30 (Special Lines)",
     "https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/margin.html"),
    ("Shippo", "shipping_pct_of_order_value", 10.0, "ช่วง holiday 2017 (บทความ 2018-10-15)",
     "ค่าที่เลือกอยู่ระหว่างขอบ top 1/5 (< 7%) และ bottom 1/5 (>= 14%) ของลูกค้า Shippo",
     "https://goshippo.com/blog/e-tailers-spend-7-percent-of-sales-on-shipping"),
    ("Beauchamp Sullivan & Co. via Shopify", "repeat_purchase_rate_pct", 18.8, "ไม่ระบุปี",
     "ลูกค้า DTC 156,000+ คน; consumables 22-44%, fashion 10-17%",
     "https://www.shopify.com/enterprise/blog/ecommerce-customer-retention"),
    ("Top Growth Marketing", "new_customer_12m_spend_multiple", 1.21, "12 เดือน 2025-2026",
     "ค่ากลาง 5 แบรนด์: ลูกค้าใหม่ใช้จ่าย 1.21 เท่าของ order แรกใน 12 เดือน (ใช้ตรวจเทียบเท่านั้น)",
     "https://topgrowthmarketing.com/dtc-ecommerce-benchmarks/returning-vs-new-customers/"),
], columns=["source", "metric", "value", "period", "note", "source_url"])

_pfb = profit_benchmark_df.set_index("metric")["value"]
PF_RETURN_RATE = float(_pfb["online_return_rate_pct"]) / 100
PF_GROSS_MARGIN = float(_pfb["gross_margin_pct"]) / 100
PF_SHIPPING_PCT = float(_pfb["shipping_pct_of_order_value"]) / 100
PF_REPEAT_RATE = float(_pfb["repeat_purchase_rate_pct"]) / 100
PF_EXPECTED_ORDERS = 1 / (1 - PF_REPEAT_RATE)

for _need in ["orders_revenue_daily_df", "vat_fees_daily_df"]:
    if _need not in globals():
        raise NameError(f"ต้องรันหัวข้อที่สร้าง {_need} ก่อน (Orders/AOV และ VAT & fees)")
_pf = orders_revenue_daily_df[["date", "channel", "orders", "revenue", "revenue_net"]].merge(
    vat_fees_daily_df[["date", "channel", "spend", "total_cost"]].rename(columns={"total_cost": "ad_total_cost"}),
    on=["date", "channel"], how="left", validate="one_to_one")
_pf["returns_value"] = (_pf["revenue_net"] * PF_RETURN_RATE).round(2)
_pf["returned_orders"] = (_pf["orders"] * PF_RETURN_RATE).round(4)
_pf["net_sales"] = (_pf["revenue_net"] - _pf["returns_value"]).round(2)
_pf["cogs"] = (_pf["net_sales"] * (1 - PF_GROSS_MARGIN)).round(2)
_pf["gross_margin"] = (_pf["net_sales"] - _pf["cogs"]).round(2)
_pf["gross_margin_pct"] = PF_GROSS_MARGIN
_pf["shipping_cost"] = (_pf["revenue_net"] * PF_SHIPPING_PCT).round(2)
_pf["profit_before_ads"] = (_pf["gross_margin"] - _pf["shipping_cost"]).round(2)
_pf["profit"] = (_pf["profit_before_ads"] - _pf["ad_total_cost"]).round(2)
_pf["profit_margin_pct"] = (_pf["profit"] / _pf["revenue_net"].where(_pf["revenue_net"] > 0)).round(4)
_pf["profit_per_order_before_ads"] = (_pf["profit_before_ads"] / _pf["orders"].where(_pf["orders"] > 0)).round(4)
_pf["expected_orders_per_customer"] = round(PF_EXPECTED_ORDERS, 4)
_pf["clv"] = (_pf["profit_per_order_before_ads"] * PF_EXPECTED_ORDERS).round(4)
_pf["source_note"] = "returns NRF 19.3%; GM Damodaran Retail(General) 33.18%; shipping Shippo 10%; repeat 18.8% BS&Co"
_pf["is_imputed"] = 1
profit_daily_df = _pf.sort_values(["date", "channel"]).reset_index(drop=True)

print(f"return {PF_RETURN_RATE:.1%} | gross margin {PF_GROSS_MARGIN:.2%} | shipping {PF_SHIPPING_PCT:.0%} | "
      f"repeat {PF_REPEAT_RATE:.1%} -> expected orders/customer {PF_EXPECTED_ORDERS:.4f}")
print("ad_total_cost ว่าง:", int(profit_daily_df["ad_total_cost"].isna().sum()), "แถว")
print("profit_daily_df:", profit_daily_df.shape, profit_daily_df["date"].min().date(), "->", profit_daily_df["date"].max().date())
profit_daily_df.to_csv("profit_clv_daily.csv", index=False)
profit_benchmark_df


import matplotlib.pyplot as plt
from IPython.display import display
def _pf_fields(df):
    return _pfpd.DataFrame({
        "field_name": df.columns, "dtype": df.dtypes.astype(str).values,
        "n_unique": df.nunique().values, "n_null": df.isna().sum().values,
        "min": [df[c].min() for c in df.columns], "max": [df[c].max() for c in df.columns],
        "example": [df[c].iloc[0] for c in df.columns]})

_d = profit_daily_df
print(f"=== profit_daily_df: {_d.shape[0]:,} rows x {_d.shape[1]} columns ===")
print(f"ช่วงวันที่ : {_d['date'].min().date()} -> {_d['date'].max().date()}")
print(f"แถวซ้ำทั้งแถว: {_d.duplicated().sum()} | key ซ้ำ (date + channel): {_d.duplicated(['date', 'channel']).sum()}")
print(f"null รวม  : {int(_d.isna().sum().sum())}")
display(_pf_fields(_d))

print("ตรวจ: net_sales = cogs + gross_margin:", bool(_pfnp.allclose(_d["cogs"] + _d["gross_margin"], _d["net_sales"], atol=0.02)))
print("ตรวจ: profit = gross_margin - shipping - ad_total_cost:", bool(_pfnp.allclose(
    _d["gross_margin"] - _d["shipping_cost"] - _d["ad_total_cost"], _d["profit"], atol=0.05)))
print(f"สัดส่วนวันที่ profit < 0: {(_d['profit'] < 0).mean():.1%}")

print("ผลรวมรายช่องทาง (ทั้งช่วง):")
_t = _d.groupby("channel")[["revenue_net", "returns_value", "cogs", "gross_margin", "shipping_cost", "ad_total_cost", "profit"]].sum()
_t["profit_margin_pct"] = _t["profit"] / _t["revenue_net"]
_t["profit_per_ad_cost"] = _t["profit"] / _t["ad_total_cost"]
display(_t.round(3))
print("profit รายปีต่อช่องทาง (ล้าน):")
display((_d.assign(year=_d["date"].dt.year).pivot_table(index="year", columns="channel", values="profit", aggfunc="sum") / 1e6).round(2))
print("clv (ค่าเดียวทุกแถวที่มี orders):", _d["clv"].dropna().round(4).unique()[:5])

_pffig, _pfax = plt.subplots(1, 2, figsize=(15, 3.6))
(_d.set_index("date").groupby("channel")["profit"].resample("MS").sum() / 1e6).unstack(0).plot(ax=_pfax[0], lw=1)
_pfax[0].axhline(0, color="grey", lw=0.6); _pfax[0].set_title("Monthly profit by channel (million)", loc="left"); _pfax[0].legend(fontsize=7, frameon=False)
_w = _t[["cogs", "returns_value", "shipping_cost", "ad_total_cost", "profit"]].div(_t["revenue_net"], axis=0)
_w.plot(kind="barh", stacked=True, ax=_pfax[1], width=0.7)
_pfax[1].set_title("Share of revenue_net (all years)", loc="left"); _pfax[1].legend(fontsize=7, frameon=False, ncol=3)
for _ax in _pfax:
    _ax.set_xlabel(""); _ax.set_ylabel(""); _ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
