import numpy as _prnp
import pandas as _prpd

PR_START, PR_END = "2015-01-01", "2025-12-31"
PR_START_YEAR = {"12.12": 2015, "11.11": 2015, "9.9": 2018, "10.10": 2018, "MONTHLY_DOUBLE_DATE": 2019,
                 "PAYDAY_SALE": 2019, "BLACK_FRIDAY": 2019}
PR_DISCOUNT = {"MEGA_DOUBLE_DATE": 0.18, "MONTHLY_DOUBLE_DATE": 0.18, "PAYDAY_SALE": 0.10, "BLACK_FRIDAY": 0.10}
PR_PRIORITY = ["MEGA_DOUBLE_DATE", "MONTHLY_DOUBLE_DATE", "BLACK_FRIDAY", "PAYDAY_SALE"]

promo_benchmark_df = _prpd.DataFrame([
    ("12.12 start year", 2015, "Lazada 'The Online Revolution' เริ่ม 2012 (Janio)", 1,
     "https://www.janio.asia/resources/articles/major-e-commerce-shopping-events-thailand"),
    ("11.11 start year", 2015, "Janio เอ่ยถึง Lazada gala ในไทยปี 2018 เท่านั้น; 2015 เป็นสมมติฐาน", 0,
     "https://www.janio.asia/resources/articles/major-e-commerce-shopping-events-thailand"),
    ("9.9 / 10.10 start year", 2018, "สมมติฐาน (Janio ไม่ระบุปีเริ่ม)", 0,
     "https://www.janio.asia/resources/articles/major-e-commerce-shopping-events-thailand"),
    ("monthly double date start year", 2019, "สมมติฐาน (ไม่พบแหล่งระบุปีเริ่ม)", 0, ""),
    ("payday sale (25th) start year", 2019, "สมมติฐาน (ไม่พบแหล่งระบุปีเริ่ม)", 0, ""),
    ("Black Friday start year", 2019, "Amazon เปิดสำนักงานไทย 2019 (Janio)", 1,
     "https://www.janio.asia/resources/articles/major-e-commerce-shopping-events-thailand"),
    ("double date discount", 0.18, "DataWeave: Lazada 11.11 ปี 2017 ส่วนลดเฉลี่ยแฟชั่น ~18% (ID), อิเล็กทรอนิกส์ 4.1%", 1,
     "https://blog.dataweave.com/under-the-microscope-lazadas-11-11-online-revolution-sale-8e2313d8cbae"),
    ("payday / Black Friday discount", 0.10, "สมมติฐาน (ไม่พบตัวเลข)", 0, ""),
], columns=["parameter", "value", "note", "verified", "source_url"])

_pr = _prpd.DataFrame({"date": _prpd.date_range(PR_START, PR_END, freq="D")})
_y, _m, _dd = _pr["date"].dt.year, _pr["date"].dt.month, _pr["date"].dt.day
_mega = _prpd.Series(False, index=_pr.index)
for _k in ["9.9", "10.10", "11.11", "12.12"]:
    _mm = int(_k.split(".")[0])
    _mega |= (_m == _mm) & (_dd == _mm) & (_y >= PR_START_YEAR[_k])
_monthly = (_m <= 8) & (_dd == _m) & (_y >= PR_START_YEAR["MONTHLY_DOUBLE_DATE"])
_payday = (_dd == 25) & (_y >= PR_START_YEAR["PAYDAY_SALE"])
def _pr_black_friday(y):
    _n1 = _prpd.Timestamp(y, 11, 1)
    return _n1 + _prpd.Timedelta(days=int((3 - _n1.weekday()) % 7 + 22))
_bf = _pr["date"].isin([_pr_black_friday(y) for y in range(2015, 2026)]) & (_y >= PR_START_YEAR["BLACK_FRIDAY"])
_flags = {"MEGA_DOUBLE_DATE": _mega, "MONTHLY_DOUBLE_DATE": _monthly, "BLACK_FRIDAY": _bf, "PAYDAY_SALE": _payday}
for _k, _v in _flags.items():
    _pr["is_" + _k.lower()] = _v.astype(int)
_pr["promo_type"] = _prnp.select([_flags[k] for k in PR_PRIORITY], PR_PRIORITY, default="NONE")
_pr["promo_flag"] = (_pr["promo_type"] != "NONE").astype(int)
_pr["n_promo_types"] = _pr[["is_" + k.lower() for k in PR_PRIORITY]].sum(axis=1)
_pr["marketplace_campaign"] = _prnp.where(_mega | _monthly, _m.astype(str) + "." + _m.astype(str),
                                         _prnp.where(_pr["promo_type"] == "NONE", "", _pr["promo_type"]))
_pr["discount_pct"] = _pr["promo_type"].map(PR_DISCOUNT).fillna(0.0)
_pr["effective_price_index"] = (1 - _pr["discount_pct"]).round(4)
_pr["free_shipping_flag"] = (_mega | _monthly).astype(int)
_pr["coupon_flag"] = (_mega | _monthly).astype(int)
_pr["new_product_flag"] = _prnp.nan
_pr["assumption_note"] = "start years partly assumed; payday/BF discount assumed; free shipping/coupon assumed on double dates"
_pr["is_imputed"] = 1
promo_calendar_daily_df = _pr

print("promo_calendar_daily_df:", promo_calendar_daily_df.shape, promo_calendar_daily_df["date"].min().date(), "->", promo_calendar_daily_df["date"].max().date())
print("จำนวนวันโปรตามประเภท:", promo_calendar_daily_df["promo_type"].value_counts().to_dict())
promo_calendar_daily_df.to_csv("promo_calendar_daily_2015_2025.csv", index=False)
promo_benchmark_df


import matplotlib.pyplot as plt
from IPython.display import display
def _pr_fields(df):
    return _prpd.DataFrame({
        "field_name": df.columns, "dtype": df.dtypes.astype(str).values,
        "n_unique": df.nunique().values, "n_null": df.isna().sum().values,
        "min": [df[c].min() for c in df.columns], "max": [df[c].max() for c in df.columns],
        "example": [df[c].iloc[0] for c in df.columns]})

_d = promo_calendar_daily_df
print(f"=== promo_calendar_daily_df: {_d.shape[0]:,} rows x {_d.shape[1]} columns ===")
print(f"ช่วงวันที่ : {_d['date'].min().date()} -> {_d['date'].max().date()} | วันหาย: {len(_prpd.date_range(_d['date'].min(), _d['date'].max())) - _d['date'].nunique()}")
print(f"แถวซ้ำทั้งแถว: {_d.duplicated().sum()} | date ซ้ำ: {_d['date'].duplicated().sum()}")
print(f"null รวม  : {int(_d.isna().sum().sum())} (new_product_flag ว่างตั้งใจ)")
display(_pr_fields(_d))

print("ตรวจ: วันที่มีโปรมากกว่า 1 แบบ (ใช้ลำดับความสำคัญ):", int((_d["n_promo_types"] > 1).sum()), "วัน")
print(_d.loc[_d["n_promo_types"] > 1, ["date", "promo_type", "is_mega_double_date", "is_monthly_double_date", "is_black_friday", "is_payday_sale"]].head(10).to_string(index=False))
print("จำนวนวันโปรรายปีแยกประเภท:")
_yr = _d.assign(year=_d["date"].dt.year).pivot_table(index="year", columns="promo_type", values="date", aggfunc="count", fill_value=0)
display(_yr)
print("Black Friday ที่ใช้:", _d.loc[_d["is_black_friday"] == 1, "date"].dt.date.astype(str).tolist())
print("สัดส่วนวันที่มีโปร:", round(_d["promo_flag"].mean(), 4), "| ส่วนลดเฉลี่ยในวันโปร:", round(_d.loc[_d["promo_flag"] == 1, "discount_pct"].mean(), 4))

_prfig, _prax = plt.subplots(1, 2, figsize=(15, 3.6))
_yr.drop(columns="NONE", errors="ignore").plot(kind="bar", stacked=True, ax=_prax[0], width=0.8)
_prax[0].set_title("Promo days per year by type", loc="left"); _prax[0].legend(fontsize=7, frameon=False)
_d.assign(month=_d["date"].dt.month).groupby("month")["promo_flag"].mean().plot(kind="bar", ax=_prax[1], color="#4C72B0")
_prax[1].set_title("Share of promo days by calendar month (2015-2025)", loc="left")
for _ax in _prax:
    _ax.set_xlabel(""); _ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
