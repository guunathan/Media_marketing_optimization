import datetime as _fdt
import pandas as _fpd
import holidays as _fhol

FEST_START = _fpd.Timestamp("2015-01-01")
FEST_END = _fpd.Timestamp(_fdt.date.today())

FEST_CNY = ["2015-02-19","2016-02-08","2017-01-28","2018-02-16","2019-02-05","2020-01-25",
            "2021-02-12","2022-02-01","2023-01-22","2024-02-10","2025-01-29","2026-02-17"]
FEST_LOY = ["2015-11-25","2016-11-14","2017-11-03","2018-11-22","2019-11-11","2020-10-31",
            "2021-11-19","2022-11-08","2023-11-27","2024-11-15","2025-11-05","2026-11-24"]

fest_daily = _fpd.DataFrame({"date": _fpd.date_range(FEST_START, FEST_END, freq="D")})
_d = fest_daily["date"]
_years = range(FEST_START.year, FEST_END.year + 1)

_fest_th_pub = _fhol.country_holidays("TH", years=_years)
_is_bday = lambda ts: ts.weekday() < 5 and ts.date() not in _fest_th_pub
def _prev_bday(ts):
    while not _is_bday(ts):
        ts -= _fpd.Timedelta(days=1)
    return ts

_months = _fpd.period_range(FEST_START, FEST_END, freq="M")
_pay25 = {_prev_bday(_fpd.Timestamp(p.year, p.month, 25)) for p in _months}
_payend = {_prev_bday(p.to_timestamp(how="end").normalize()) for p in _months}
fest_daily["payday_25"] = _d.isin(_pay25).astype(int)
fest_daily["payday_month_end"] = _d.isin(_payend).astype(int)
fest_daily["payday_any"] = (fest_daily["payday_25"] | fest_daily["payday_month_end"]).astype(int)

for _m in (9, 10, 11, 12):
    fest_daily[f"dd_{_m}_{_m}"] = ((_d.dt.month == _m) & (_d.dt.day == _m)).astype(int)
fest_daily["dd_any"] = fest_daily[[f"dd_{m}_{m}" for m in (9, 10, 11, 12)]].max(axis=1)

def _black_friday(y):
    nov1 = _fpd.Timestamp(y, 11, 1)
    first_thu = nov1 + _fpd.Timedelta(days=(3 - nov1.weekday()) % 7)
    return first_thu + _fpd.Timedelta(days=21 + 1)
fest_daily["black_friday"] = _d.isin({_black_friday(y) for y in _years}).astype(int)

_md = _d.dt.month * 100 + _d.dt.day
fest_daily["season"] = "winter"
fest_daily.loc[(_md >= 216) & (_md < 516), "season"] = "summer"
fest_daily.loc[(_md >= 516) & (_md < 1016), "season"] = "rainy"
for _s in ("summer", "rainy", "winter"):
    fest_daily[f"season_{_s}"] = (fest_daily["season"] == _s).astype(int)

_cny = _fpd.to_datetime(FEST_CNY)
fest_daily["cny_jai"] = _d.isin(_cny - _fpd.Timedelta(days=2)).astype(int)
fest_daily["cny_wai"] = _d.isin(_cny - _fpd.Timedelta(days=1)).astype(int)
fest_daily["cny_tiew"] = _d.isin(_cny).astype(int)
fest_daily["cny_any"] = fest_daily[["cny_jai", "cny_wai", "cny_tiew"]].max(axis=1)

fest_daily["loy_krathong"] = _d.isin(_fpd.to_datetime(FEST_LOY)).astype(int)

fest_daily["week_start"] = _d - _fpd.to_timedelta(_d.dt.weekday, unit="D")
_flag_cols = [c for c in fest_daily.columns if c not in ("date", "season", "week_start")]
festival_weekly_df = (fest_daily.groupby("week_start")
                      .agg(n_days=("date", "size"), **{c: (c, "sum") for c in _flag_cols})
                      .reset_index())
festival_weekly_df["season_main"] = (festival_weekly_df[["season_summer", "season_rainy", "season_winter"]]
                                     .idxmax(axis=1).str.replace("season_", "", regex=False))
festival_weekly_df["week_end"] = festival_weekly_df["week_start"] + _fpd.Timedelta(days=6)
_fiso = festival_weekly_df["week_start"].dt.isocalendar()
festival_weekly_df["iso_year"] = _fiso["year"].astype(int)
festival_weekly_df["iso_week"] = _fiso["week"].astype(int)
festival_weekly_df = festival_weekly_df[["week_start", "week_end", "iso_year", "iso_week", "n_days"] + _flag_cols + ["season_main"]]

festival_weekly_df.to_csv("thai_festival_weekly_2015_today.csv", index=False)
print(festival_weekly_df.shape, festival_weekly_df["week_start"].min().date(), "->", festival_weekly_df["week_start"].max().date())
print(festival_weekly_df[_flag_cols].sum().to_string())
festival_weekly_df.tail(5)
