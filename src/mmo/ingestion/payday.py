from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

from mmo.ingestion._dates import as_timestamp, week_start


def _days_to(dates: pd.Series, events: pd.Series) -> np.ndarray:
    ev = np.sort(np.unique(events.values.astype("datetime64[D]")))
    d = dates.values.astype("datetime64[D]")
    i = np.searchsorted(ev, d, side="left")
    return (ev[i] - d).astype(int)


def _days_since(dates: pd.Series, events: pd.Series) -> np.ndarray:
    ev = np.sort(np.unique(events.values.astype("datetime64[D]")))
    d = dates.values.astype("datetime64[D]")
    i = np.searchsorted(ev, d, side="right") - 1
    return (d - ev[i]).astype(int)


def payday_events(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    months = pd.period_range(start - pd.offsets.MonthBegin(1), end + pd.offsets.MonthEnd(1), freq="M")
    th = holidays.country_holidays("TH", years=range(months[0].year, months[-1].year + 1))

    def prev_business_day(ts):
        while ts.weekday() >= 5 or ts.date() in th:
            ts -= pd.Timedelta(days=1)
        return ts

    rows = []
    for p in months:
        nom25 = pd.Timestamp(p.year, p.month, 25)
        nomend = p.to_timestamp(how="end").normalize()
        rows.append({"month": str(p), "kind": "25", "nominal": nom25, "pay_date": prev_business_day(nom25)})
        rows.append({"month": str(p), "kind": "month_end", "nominal": nomend, "pay_date": prev_business_day(nomend)})
    ev = pd.DataFrame(rows)
    ev["shift_days"] = (ev["nominal"] - ev["pay_date"]).dt.days
    ev["is_shifted"] = (ev["shift_days"] > 0).astype(int)
    return ev


def build(start="2015-01-01", end=None) -> dict[str, pd.DataFrame]:
    start, end = as_timestamp(start), as_timestamp(end)
    events = payday_events(start, end)
    daily = pd.DataFrame({"date": pd.date_range(start, end, freq="D")})
    pd25 = events.loc[events["kind"] == "25", "pay_date"]
    pdend = events.loc[events["kind"] == "month_end", "pay_date"]
    pdall = events["pay_date"]
    dd = daily["date"]
    daily["payday_25"] = dd.isin(set(pd25)).astype(int)
    daily["payday_month_end"] = dd.isin(set(pdend)).astype(int)
    daily["is_payday"] = (daily["payday_25"] | daily["payday_month_end"]).astype(int)
    daily["days_to_payday"] = _days_to(dd, pdall)
    daily["days_since_payday"] = _days_since(dd, pdall)
    daily["days_to_payday_25"] = _days_to(dd, pd25)
    daily["days_to_payday_month_end"] = _days_to(dd, pdend)
    daily["days_since_payday_month_end"] = _days_since(dd, pdend)
    daily["is_payday_week"] = (daily["days_since_payday"] <= 6).astype(int)
    daily["is_pre_payday_3d"] = daily["days_to_payday"].between(1, 3).astype(int)
    daily["is_imputed"] = 1
    daily["week_start"] = week_start(dd)
    weekly = (
        daily.groupby("week_start")
        .agg(
            n_days=("date", "size"),
            payday_25=("payday_25", "sum"),
            payday_month_end=("payday_month_end", "sum"),
            payday_days=("is_payday", "sum"),
            payday_week_days=("is_payday_week", "sum"),
            min_days_to_payday=("days_to_payday", "min"),
            min_days_since_payday=("days_since_payday", "min"),
        )
        .reset_index()
    )
    weekly["has_payday"] = (weekly["payday_days"] > 0).astype(int)
    daily = daily.drop(columns="week_start")
    events = events[events["pay_date"].between(start, end)].reset_index(drop=True)
    return {"payday_events_df": events, "payday_daily_df": daily, "payday_weekly_df": weekly}
