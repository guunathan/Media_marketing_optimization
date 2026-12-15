from __future__ import annotations

import datetime as dt

import pandas as pd


def as_timestamp(value: str | dt.date | pd.Timestamp | None) -> pd.Timestamp:
    if value is None:
        return pd.Timestamp(dt.date.today())
    return pd.Timestamp(value).normalize()


def week_start(dates: pd.Series) -> pd.Series:
    return dates - pd.to_timedelta(dates.dt.day_of_week, unit="D")
