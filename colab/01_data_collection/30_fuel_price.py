import io as _fpio
import re as _fpre
import numpy as _fpnp
import pandas as _fppd
import requests as _fpreq

FP_URL = "https://www.eppo.go.th/wp-content/uploads/2026/04/P09.xls"
FP_UA = "ads-survey-colab/1.0 (personal research notebook; python-requests)"
FP_START, FP_END = "2015-01-01", "2025-12-31"
FP_COLS = {1: "gasoline_ulg95", 2: "gasoline_ugr91", 3: "gasohol95_e10", 4: "gasohol95_e20", 5: "gasohol95_e85",
           6: "gasohol91", 7: "kerosene", 8: "diesel_hsd_b7", 9: "diesel_hsd_b10", 10: "diesel_hsd_b20",
           11: "diesel_premium", 12: "diesel_b5", 13: "diesel_lsd", 14: "fuel_oil_600", 15: "fuel_oil_1500",
           16: "lpg_low_income_household_kg", 17: "lpg_cooking_kg", 18: "lpg_industry_kg", 19: "lpg_auto_kg", 20: "lpg_auto_litre"}
FP_DAILY_FUELS = ["gasohol95_e10", "gasohol91", "gasohol95_e20", "diesel_hsd_b7", "lpg_cooking_kg"]
FP_MONTHS = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}

_fp_resp = _fpreq.get(FP_URL, headers={"User-Agent": FP_UA}, timeout=90)
_fp_resp.raise_for_status()
_fp_raw = _fppd.read_excel(_fpio.BytesIO(_fp_resp.content), header=None)
print("ดาวน์โหลด P09.xls:", f"{len(_fp_resp.content):,} bytes", "| raw shape:", _fp_raw.shape,
      "| title:", str(_fp_raw.iloc[1, 0]).strip())

_fp_rows, _fp_year, _fp_month = [], None, None
for _i in range(len(_fp_raw)):
    _lab = _fpre.sub(r"\s+", " ", str(_fp_raw.iat[_i, 0])).strip()
    _my = _fpre.match(r"^(\d{4}) \((MIN|WT\.AVG|MAX)\)$", _lab)
    _mm = _fpre.match(r"^-([A-Za-z]{3}) \((MIN|WT\.AVG|MAX)\)$", _lab)
    _ms = _fpre.match(r"^\((MIN|WT\.AVG|MAX)\)$", _lab)
    if _my:
        _fp_year, _fp_month, _stat = int(_my.group(1)), None, _my.group(2)
    elif _mm:
        _fp_month, _stat = FP_MONTHS[_mm.group(1).upper()], _mm.group(2)
    elif _ms and _fp_year is not None:
        _stat = _ms.group(1)
    else:
        continue
    if _fp_month is None:
        continue
    _vals = _fppd.to_numeric(_fp_raw.iloc[_i, list(FP_COLS)], errors="coerce").to_numpy()
    _fp_rows.append([_fp_year, _fp_month, _stat.replace("WT.AVG", "wt_avg").lower()] + list(_vals))

_fp_long = (_fppd.DataFrame(_fp_rows, columns=["year", "month", "stat"] + list(FP_COLS.values()))
            .melt(id_vars=["year", "month", "stat"], var_name="fuel", value_name="price"))
fuel_price_monthly_df = (_fp_long.pivot_table(index=["year", "month", "fuel"], columns="stat", values="price", aggfunc="first")
                         .reindex(columns=["min", "wt_avg", "max"]).reset_index())
fuel_price_monthly_df.columns.name = None
fuel_price_monthly_df.insert(0, "month_start", _fppd.to_datetime(dict(year=fuel_price_monthly_df["year"],
                                                                     month=fuel_price_monthly_df["month"], day=1)))
fuel_price_monthly_df["unit"] = _fpnp.where(fuel_price_monthly_df["fuel"].str.endswith("_kg"), "THB/kg", "THB/litre")
fuel_price_monthly_df["source"] = "EPPO Table 9 (P09.xls)"
fuel_price_monthly_df = fuel_price_monthly_df.dropna(subset=["min", "wt_avg", "max"], how="all").reset_index(drop=True)

_fp_days = _fppd.DataFrame({"date": _fppd.date_range(FP_START, FP_END, freq="D")})
_fp_days["month_start"] = _fp_days["date"].dt.to_period("M").dt.to_timestamp()
_fp_w = (fuel_price_monthly_df[fuel_price_monthly_df["fuel"].isin(FP_DAILY_FUELS)]
         .pivot_table(index="month_start", columns="fuel", values="wt_avg").reindex(columns=FP_DAILY_FUELS))
fuel_price_daily_df = _fp_days.merge(_fp_w.reset_index(), on="month_start", how="left")
for _c in FP_DAILY_FUELS:
    _b = fuel_price_daily_df.loc[fuel_price_daily_df["date"].dt.year == 2019, _c].mean()
    fuel_price_daily_df[_c + "_idx2019"] = (fuel_price_daily_df[_c] / _b * 100).round(2)
fuel_price_daily_df["daily_method"] = "monthly WT.AVG repeated each day (step)"
fuel_price_daily_df["consumer_confidence"] = _fpnp.nan
fuel_price_daily_df["tourist_arrivals"] = _fpnp.nan
fuel_price_daily_df["is_imputed"] = 1

print("fuel_price_monthly_df:", fuel_price_monthly_df.shape, fuel_price_monthly_df["month_start"].min().date(), "->",
      fuel_price_monthly_df["month_start"].max().date(), "| fuels:", fuel_price_monthly_df["fuel"].nunique())
print("fuel_price_daily_df:", fuel_price_daily_df.shape, fuel_price_daily_df["date"].min().date(), "->", fuel_price_daily_df["date"].max().date())
fuel_price_daily_df.to_csv("fuel_price_bangkok_daily_2015_2025.csv", index=False)
fuel_price_monthly_df[fuel_price_monthly_df["year"] >= 2015].pivot_table(index="year", columns="fuel", values="wt_avg")[FP_DAILY_FUELS].round(2)


import matplotlib.pyplot as plt
from IPython.display import display
def _fp_fields(df):
    return _fppd.DataFrame({
        "field_name": df.columns, "dtype": df.dtypes.astype(str).values,
        "n_unique": df.nunique().values, "n_null": df.isna().sum().values,
        "min": [df[c].min() if df[c].notna().any() else None for c in df.columns],
        "max": [df[c].max() if df[c].notna().any() else None for c in df.columns]})

_fm = fuel_price_monthly_df
print(f"=== fuel_price_monthly_df: {_fm.shape[0]:,} rows x {_fm.shape[1]} columns ===")
print(f"ช่วงเดือน: {_fm['month_start'].min().date()} -> {_fm['month_start'].max().date()} | (month, fuel) ซ้ำ: {_fm.duplicated(['month_start', 'fuel']).sum()}")
_fm_months = _fppd.period_range(_fm["month_start"].min(), _fm["month_start"].max(), freq="M")
print("เดือนที่หายไป:", len(_fm_months) - _fm["month_start"].nunique())
_fm_full = _fm.dropna(subset=["min", "wt_avg", "max"])
_fm_bad = _fm_full[~((_fm_full["min"] <= _fm_full["wt_avg"] + 1e-6) & (_fm_full["wt_avg"] <= _fm_full["max"] + 1e-6))]
print(f"ตรวจ min <= wt_avg <= max: ไม่ผ่าน {len(_fm_bad)} จาก {len(_fm_full):,} แถว (ค่าในไฟล์ต้นทางเอง เช่นปัดเศษ/พิมพ์สลับ; ไม่ได้แก้)")
print(_fm_bad["fuel"].value_counts().to_dict())
print("ช่วงเดือนที่มีข้อมูลต่อชนิดน้ำมัน:")
display(_fm.dropna(subset=["wt_avg"]).groupby(["fuel", "unit"]).agg(first=("month_start", "min"), last=("month_start", "max"),
        months=("month_start", "nunique"), wt_avg_min=("wt_avg", "min"), wt_avg_max=("wt_avg", "max")).round({"wt_avg_min": 2, "wt_avg_max": 2}))

_fd = fuel_price_daily_df
print(f"=== fuel_price_daily_df: {_fd.shape[0]:,} rows x {_fd.shape[1]} columns ===")
print(f"ช่วงวันที่ : {_fd['date'].min().date()} -> {_fd['date'].max().date()} | วันหาย: {len(_fppd.date_range(_fd['date'].min(), _fd['date'].max())) - _fd['date'].nunique()} | date ซ้ำ: {_fd['date'].duplicated().sum()}")
print("null ต่อคอลัมน์:", {k: int(v) for k, v in _fd.isna().sum().items() if v})
display(_fp_fields(_fd))
print("ค่าเฉลี่ยรายปี (บาท):")
display(_fd.assign(year=_fd["date"].dt.year).groupby("year")[FP_DAILY_FUELS].mean().round(2))

_fpfig, _fpax = plt.subplots(1, 2, figsize=(15, 3.6))
_fm[_fm["fuel"].isin(FP_DAILY_FUELS)].pivot_table(index="month_start", columns="fuel", values="wt_avg").plot(ax=_fpax[0])
_fpax[0].set_title("Bangkok retail fuel price, monthly WT.AVG (EPPO)", loc="left"); _fpax[0].legend(fontsize=7, frameon=False)
_fd.set_index("date")[[c + "_idx2019" for c in FP_DAILY_FUELS]].plot(ax=_fpax[1], linewidth=0.8)
_fpax[1].axhline(100, color="grey", linewidth=0.6)
_fpax[1].set_title("Daily (step) index, 2019 = 100", loc="left"); _fpax[1].legend(fontsize=7, frameon=False)
for _ax in _fpax:
    _ax.set_xlabel(""); _ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
