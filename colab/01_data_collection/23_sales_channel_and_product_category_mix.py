import numpy as _pcnp
import pandas as _pcpd

PC_TOTAL_2025_USD_M = 32476.0
_pc_url = "https://ecdb.com/resources/sample-data/market/th/"
thai_ecom_category_df = _pcpd.DataFrame([
    ("Electronics", 7835.0, "electronics", "Consumer Electronics 69%"),
    ("Fashion", 6309.0, "fashion", "Apparel 53%; รวม Footwear 1,637 + Bags & Accessories 1,332"),
    ("Furniture", 2484.0, "furniture", "Home & Living 59%"),
    ("DIY", 2448.0, "diy", "Vehicle Parts 42% (= 1,026); ถือว่ารวม Garden 499"),
    ("Care Products", 2406.0, "care-products", "Personal Care 1,426 + Health Care 722 + Household Care 259"),
    ("Food", 2262.0, "food", "Fresh Food 51%"),
    ("Media", 2051.0, "media", "Books, eBooks & Audiobooks 81%"),
    ("Sports Equipment", 1000.0, "sports-equipment", "Individual Sports 60%"),
    ("Stationery, Crafts & Art Supplies", 838.0, "stationery-crafts-art-supplies", ""),
    ("Beverages", 819.0, "beverages", "Non-Alcoholic Beverages 100%"),
    ("Toys", 643.0, "toys", ""),
    ("Pet Supplies", 630.0, "pet-supplies", "Cat Supplies 46%"),
    ("Flowers & Gifts", 203.0, "flowers-gifts", ""),
], columns=["product_category", "revenue_2025_usd_m", "slug", "note"])
thai_ecom_category_df["source_url"] = _pc_url + thai_ecom_category_df.pop("slug")
_pc_other = PC_TOTAL_2025_USD_M - thai_ecom_category_df["revenue_2025_usd_m"].sum()
thai_ecom_category_df = _pcpd.concat([thai_ecom_category_df, _pcpd.DataFrame([{
    "product_category": "Other (unlisted)", "revenue_2025_usd_m": round(_pc_other, 1),
    "note": f"ตลาดรวม {PC_TOTAL_2025_USD_M:,.0f} - ผลรวม 13 หมวดที่เปิดดูได้", "source_url": _pc_url + "all"}])], ignore_index=True)
thai_ecom_category_df["revenue_share"] = (thai_ecom_category_df["revenue_2025_usd_m"] / PC_TOTAL_2025_USD_M).round(6)
thai_ecom_category_df["year"] = 2025
print(f"ตลาดรวม ECDB 2025: US${PC_TOTAL_2025_USD_M:,.0f}m | 13 หมวด = {PC_TOTAL_2025_USD_M - _pc_other:,.0f} | Other = {_pc_other:,.0f} ({_pc_other / PC_TOTAL_2025_USD_M:.1%})")
print("ตรวจ Electronics 24% ตามหน้า All:", round(7835 / PC_TOTAL_2025_USD_M * 100, 1), "%")

if "orders_revenue_daily_df" not in globals():
    raise NameError("ต้องรันหัวข้อ 'Orders, units, AOV, revenue_net & new vs returning customers' ก่อน")
_pcb = orders_revenue_daily_df[["date", "channel", "orders", "revenue"]]
_pcm = thai_ecom_category_df[["product_category", "revenue_share"]]
_pc = _pcb.merge(_pcm, how="cross")
_pc["orders"] = (_pc["orders"] * _pc["revenue_share"]).round(4)
_pc["revenue"] = (_pc["revenue"] * _pc["revenue_share"]).round(2)
_pc["sales_channel"] = "online_store"
_pc["sku"] = _pcnp.nan
_pc["stock_level"] = _pcnp.nan
_pc["missing_note"] = "sku/stock_level: NEEDS_REAL_BACKEND"
_pc["share_source"] = "ECDB_TH_2025_STATIC"
_pc["is_imputed"] = 1
product_category_daily_df = _pc.sort_values(["date", "channel", "product_category"]).reset_index(drop=True)
print("product_category_daily_df:", product_category_daily_df.shape, product_category_daily_df["date"].min().date(), "->", product_category_daily_df["date"].max().date())
product_category_daily_df.to_csv("product_category_daily.csv", index=False)
thai_ecom_category_df


import matplotlib.pyplot as plt
from IPython.display import display
def _pc_fields(df):
    return _pcpd.DataFrame({
        "field_name": df.columns, "dtype": df.dtypes.astype(str).values,
        "n_unique": df.nunique().values, "n_null": df.isna().sum().values,
        "min": [df[c].min() for c in df.columns], "max": [df[c].max() for c in df.columns],
        "example": [df[c].iloc[0] for c in df.columns]})

_d = product_category_daily_df
print(f"=== product_category_daily_df: {_d.shape[0]:,} rows x {_d.shape[1]} columns ===")
print(f"ช่วงวันที่ : {_d['date'].min().date()} -> {_d['date'].max().date()}")
print(f"แถวซ้ำทั้งแถว: {_d.duplicated().sum()} | key ซ้ำ (date + channel + product_category): {_d.duplicated(['date', 'channel', 'product_category']).sum()}")
print(f"null รวม  : {int(_d.isna().sum().sum())} (sku + stock_level ว่างตั้งใจ)")
display(_pc_fields(_d))

print("ตรวจ: สัดส่วนหมวดรวม = 1:", bool(_pcnp.isclose(thai_ecom_category_df["revenue_share"].sum(), 1, atol=1e-5)))
_chk = _d.groupby(["date", "channel"])[["orders", "revenue"]].sum().reset_index().merge(
    orders_revenue_daily_df[["date", "channel", "orders", "revenue"]], on=["date", "channel"], suffixes=("_cat", "_all"))
print("ตรวจ: ผลรวมทุกหมวด = orders/revenue เดิม:", bool(_pcnp.allclose(_chk["orders_cat"], _chk["orders_all"], rtol=1e-4, atol=0.01)),
      bool(_pcnp.allclose(_chk["revenue_cat"], _chk["revenue_all"], rtol=1e-4, atol=0.2)))

print("revenue รวมทั้งช่วงแยกหมวด (ล้าน) และสัดส่วน:")
_t = _d.groupby("product_category")["revenue"].sum().sort_values(ascending=False)
display(_pcpd.DataFrame({"revenue_m": (_t / 1e6).round(2), "share": (_t / _t.sum()).round(4)}))

_pcfig, _pcax = plt.subplots(1, 2, figsize=(15, 4))
thai_ecom_category_df.sort_values("revenue_2025_usd_m").plot.barh(x="product_category", y="revenue_2025_usd_m", ax=_pcax[0], legend=False, color="#4C72B0")
_pcax[0].set_title("ECDB Thailand e-commerce revenue 2025 (US$m)", loc="left")
(_d.set_index("date").groupby("product_category")["orders"].resample("YS").sum() / 1e6).unstack(0).plot.area(ax=_pcax[1], lw=0, legend=False)
_pcax[1].set_title("Yearly orders by category, all channels (million)", loc="left")
for _ax in _pcax:
    _ax.set_xlabel(""); _ax.set_ylabel(""); _ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
