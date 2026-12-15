import datetime as _paydt
import numpy as _paynp
import pandas as _paypd
import holidays as _payhol

PAY_START = _paypd.Timestamp("2015-01-01")
PAY_END = _paypd.Timestamp(_paydt.date.today())

_pay_months = _paypd.period_range(PAY_START - _paypd.offsets.MonthBegin(1), PAY_END + _paypd.offsets.MonthEnd(1), freq="M")
_pay_th = _payhol.country_holidays("TH", years=range(_pay_months[0].year, _pay_months[-1].year + 1))

def _pay_prev_bday(ts):
    while ts.weekday() >= 5 or ts.date() in _pay_th:
        ts -= _paypd.Timedelta(days=1)
    return ts

_pay_rows = []
for _p in _pay_months:
    _nom25 = _paypd.Timestamp(_p.year, _p.month, 25)
    _nomend = _p.to_timestamp(how="end").normalize()
    _pay_rows.append({"month": str(_p), "kind": "25", "nominal": _nom25, "pay_date": _pay_prev_bday(_nom25)})
    _pay_rows.append({"month": str(_p), "kind": "month_end", "nominal": _nomend, "pay_date": _pay_prev_bday(_nomend)})
payday_events_df = _paypd.DataFrame(_pay_rows)
payday_events_df["shift_days"] = (payday_events_df["nominal"] - payday_events_df["pay_date"]).dt.days
payday_events_df["is_shifted"] = (payday_events_df["shift_days"] > 0).astype(int)

def _pay_days_to(dates, events):
    ev = _paynp.sort(_paynp.unique(events.values.astype("datetime64[D]")))
    d = dates.values.astype("datetime64[D]")
    i = _paynp.searchsorted(ev, d, side="left")
    return (ev[i] - d).astype(int)

def _pay_days_since(dates, events):
    ev = _paynp.sort(_paynp.unique(events.values.astype("datetime64[D]")))
    d = dates.values.astype("datetime64[D]")
    i = _paynp.searchsorted(ev, d, side="right") - 1
    return (d - ev[i]).astype(int)

payday_daily_df = _paypd.DataFrame({"date": _paypd.date_range(PAY_START, PAY_END, freq="D")})
_pd25 = payday_events_df.loc[payday_events_df["kind"] == "25", "pay_date"]
_pdend = payday_events_df.loc[payday_events_df["kind"] == "month_end", "pay_date"]
_pdall = payday_events_df["pay_date"]
_dd = payday_daily_df["date"]
payday_daily_df["payday_25"] = _dd.isin(set(_pd25)).astype(int)
payday_daily_df["payday_month_end"] = _dd.isin(set(_pdend)).astype(int)
payday_daily_df["is_payday"] = (payday_daily_df["payday_25"] | payday_daily_df["payday_month_end"]).astype(int)
payday_daily_df["days_to_payday"] = _pay_days_to(_dd, _pdall)
payday_daily_df["days_since_payday"] = _pay_days_since(_dd, _pdall)
payday_daily_df["days_to_payday_25"] = _pay_days_to(_dd, _pd25)
payday_daily_df["days_to_payday_month_end"] = _pay_days_to(_dd, _pdend)
payday_daily_df["days_since_payday_month_end"] = _pay_days_since(_dd, _pdend)
payday_daily_df["is_payday_week"] = (payday_daily_df["days_since_payday"] <= 6).astype(int)
payday_daily_df["is_pre_payday_3d"] = payday_daily_df["days_to_payday"].between(1, 3).astype(int)
payday_daily_df["is_imputed"] = 1

payday_daily_df["week_start"] = _dd - _paypd.to_timedelta(_dd.dt.weekday, unit="D")
payday_weekly_df = (payday_daily_df.groupby("week_start")
                    .agg(n_days=("date", "size"),
                         payday_25=("payday_25", "sum"),
                         payday_month_end=("payday_month_end", "sum"),
                         payday_days=("is_payday", "sum"),
                         payday_week_days=("is_payday_week", "sum"),
                         min_days_to_payday=("days_to_payday", "min"),
                         min_days_since_payday=("days_since_payday", "min"))
                    .reset_index())
payday_weekly_df["has_payday"] = (payday_weekly_df["payday_days"] > 0).astype(int)
payday_daily_df = payday_daily_df.drop(columns="week_start")
payday_events_df = payday_events_df[payday_events_df["pay_date"].between(PAY_START, PAY_END)].reset_index(drop=True)

payday_daily_df.to_csv("thai_payday_daily_2015_today.csv", index=False)
payday_weekly_df.to_csv("thai_payday_weekly_2015_today.csv", index=False)
print("payday_events_df :", payday_events_df.shape)
print("payday_daily_df  :", payday_daily_df.shape, payday_daily_df["date"].min().date(), "->", payday_daily_df["date"].max().date())
print("payday_weekly_df :", payday_weekly_df.shape, payday_weekly_df["week_start"].min().date(), "->", payday_weekly_df["week_start"].max().date())
payday_daily_df.head(10)


import matplotlib.pyplot as plt
from IPython.display import display
def _pay_fields(df):
    return _paypd.DataFrame({
        "field_name": df.columns,
        "dtype": df.dtypes.astype(str).values,
        "n_unique": df.nunique().values,
        "n_null": df.isna().sum().values,
        "min": [df[c].min() for c in df.columns],
        "max": [df[c].max() for c in df.columns],
        "example": [df[c].iloc[0] for c in df.columns],
    })

for _name, _df, _key in [("payday_events_df", payday_events_df, "pay_date"),
                         ("payday_daily_df", payday_daily_df, "date"),
                         ("payday_weekly_df", payday_weekly_df, "week_start")]:
    print(f"\n=== {_name}: {_df.shape[0]:,} rows x {_df.shape[1]} columns ===")
    print(f"ช่วงวันที่ : {_df[_key].min().date()} -> {_df[_key].max().date()}")
    print(f"แถวซ้ำทั้งแถว: {_df.duplicated().sum()} | key ซ้ำ ({_key}): {_df.duplicated(_key).sum()}"
          if _name != "payday_events_df" else
          f"แถวซ้ำทั้งแถว: {_df.duplicated().sum()} | วันจ่ายซ้ำ (25 กับสิ้นเดือนเลื่อนมาชนกัน): {_df.duplicated('pay_date').sum()}")
    print(f"null รวม  : {int(_df.isna().sum().sum())}")
    display(_pay_fields(_df))

print("\nจำนวนครั้งที่ถูกเลื่อน แยกตามประเภท:")
display(payday_events_df.groupby("kind")[["is_shifted"]].agg(["sum", "count"]))
print("ระยะที่เลื่อน (วัน):")
display(payday_events_df["shift_days"].value_counts().sort_index().rename("n_events").to_frame())

_pay_year = payday_daily_df.groupby(payday_daily_df["date"].dt.year)[["payday_25", "payday_month_end", "is_payday"]].sum()
print("วันเงินออกต่อปี (ปีล่าสุดนับถึงวันที่รัน):")
display(_pay_year)

_payfig, _payax = plt.subplots(1, 3, figsize=(16, 3.6))
payday_daily_df["days_to_payday"].value_counts().sort_index().plot.bar(ax=_payax[0], color="#257de0", width=0.8)
_payax[0].set_title("days_to_payday (count of days)", loc="left"); _payax[0].set_xlabel("days")
payday_events_df.assign(dom=payday_events_df["pay_date"].dt.day)["dom"].value_counts().sort_index().plot.bar(ax=_payax[1], color="#f47230", width=0.8)
_payax[1].set_title("Pay date: day of month", loc="left"); _payax[1].set_xlabel("day of month")
payday_events_df.assign(dow=payday_events_df["pay_date"].dt.day_name().str[:3])["dow"].value_counts().reindex(["Mon","Tue","Wed","Thu","Fri"]).plot.bar(ax=_payax[2], color="#00b894", width=0.6)
_payax[2].set_title("Pay date: weekday", loc="left")
for _a in _payax:
    _a.spines[["top", "right"]].set_visible(False); _a.grid(axis="y", color="#e5e5e5"); _a.set_axisbelow(True)
plt.tight_layout(); plt.show()

if "festival_weekly_df" in globals():
    _chk = festival_weekly_df[["week_start", "payday_any"]].merge(payday_weekly_df[["week_start", "payday_days"]], on="week_start", how="inner")
    print("ตรงกับ festival_weekly_df.payday_any ทุกสัปดาห์:", bool((_chk["payday_any"] == _chk["payday_days"]).all()), f"({len(_chk)} สัปดาห์)")
