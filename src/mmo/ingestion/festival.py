from __future__ import annotations

import holidays
import pandas as pd

from mmo.ingestion._dates import as_timestamp, week_start

CHINESE_NEW_YEAR = [
    "2015-02-19", "2016-02-08", "2017-01-28", "2018-02-16", "2019-02-05", "2020-01-25",
    "2021-02-12", "2022-02-01", "2023-01-22", "2024-02-10", "2025-01-29", "2026-02-17",
]  # fmt: skip
LOY_KRATHONG = [
    "2015-11-25", "2016-11-14", "2017-11-03", "2018-11-22", "2019-11-11", "2020-10-31",
    "2021-11-19", "2022-11-08", "2023-11-27", "2024-11-15", "2025-11-05", "2026-11-24",
]  # fmt: skip


def _black_friday(year: int) -> pd.Timestamp:
    nov1 = pd.Timestamp(year, 11, 1)
    first_thu = nov1 + pd.Timedelta(days=(3 - nov1.weekday()) % 7)
    return first_thu + pd.Timedelta(days=22)


def festival_daily(start="2015-01-01", end=None) -> pd.DataFrame:
    start, end = as_timestamp(start), as_timestamp(end)
    fest = pd.DataFrame({"date": pd.date_range(start, end, freq="D")})
    d = fest["date"]
    years = range(start.year, end.year + 1)
    th_pub = holidays.country_holidays("TH", years=years)

    def prev_business_day(ts):
        while ts.weekday() >= 5 or ts.date() in th_pub:
            ts -= pd.Timedelta(days=1)
        return ts

    months = pd.period_range(start, end, freq="M")
    pay25 = {prev_business_day(pd.Timestamp(p.year, p.month, 25)) for p in months}
    payend = {prev_business_day(p.to_timestamp(how="end").normalize()) for p in months}
    fest["payday_25"] = d.isin(pay25).astype(int)
    fest["payday_month_end"] = d.isin(payend).astype(int)
    fest["payday_any"] = (fest["payday_25"] | fest["payday_month_end"]).astype(int)

    for m in (9, 10, 11, 12):
        fest[f"dd_{m}_{m}"] = ((d.dt.month == m) & (d.dt.day == m)).astype(int)
    fest["dd_any"] = fest[[f"dd_{m}_{m}" for m in (9, 10, 11, 12)]].max(axis=1)
    fest["black_friday"] = d.isin({_black_friday(y) for y in years}).astype(int)

    md = d.dt.month * 100 + d.dt.day
    fest["season"] = "winter"
    fest.loc[(md >= 216) & (md < 516), "season"] = "summer"
    fest.loc[(md >= 516) & (md < 1016), "season"] = "rainy"
    for s in ("summer", "rainy", "winter"):
        fest[f"season_{s}"] = (fest["season"] == s).astype(int)

    cny = pd.to_datetime(CHINESE_NEW_YEAR)
    fest["cny_jai"] = d.isin(cny - pd.Timedelta(days=2)).astype(int)
    fest["cny_wai"] = d.isin(cny - pd.Timedelta(days=1)).astype(int)
    fest["cny_tiew"] = d.isin(cny).astype(int)
    fest["cny_any"] = fest[["cny_jai", "cny_wai", "cny_tiew"]].max(axis=1)
    fest["loy_krathong"] = d.isin(pd.to_datetime(LOY_KRATHONG)).astype(int)
    return fest


def build(start="2015-01-01", end=None) -> dict[str, pd.DataFrame]:
    fest = festival_daily(start, end)
    fest["week_start"] = week_start(fest["date"])
    flags = [c for c in fest.columns if c not in ("date", "season", "week_start")]
    weekly = fest.groupby("week_start").agg(n_days=("date", "size"), **{c: (c, "sum") for c in flags}).reset_index()
    weekly["season_main"] = (
        weekly[["season_summer", "season_rainy", "season_winter"]]
        .idxmax(axis=1)
        .str.replace("season_", "", regex=False)
    )
    weekly["week_end"] = weekly["week_start"] + pd.Timedelta(days=6)
    iso = weekly["week_start"].dt.isocalendar()
    weekly["iso_year"] = iso["year"].astype(int)
    weekly["iso_week"] = iso["week"].astype(int)
    weekly = weekly[["week_start", "week_end", "iso_year", "iso_week", "n_days", *flags, "season_main"]]
    return {"festival_weekly_df": weekly}
