from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd

from mmo.ingestion._http import get

URL = "https://www.eppo.go.th/wp-content/uploads/2026/04/P09.xls"
START, END = "2015-01-01", "2025-12-31"
COLS = {
    1: "gasoline_ulg95", 2: "gasoline_ugr91", 3: "gasohol95_e10", 4: "gasohol95_e20", 5: "gasohol95_e85",
    6: "gasohol91", 7: "kerosene", 8: "diesel_hsd_b7", 9: "diesel_hsd_b10", 10: "diesel_hsd_b20",
    11: "diesel_premium", 12: "diesel_b5", 13: "diesel_lsd", 14: "fuel_oil_600", 15: "fuel_oil_1500",
    16: "lpg_low_income_household_kg", 17: "lpg_cooking_kg", 18: "lpg_industry_kg", 19: "lpg_auto_kg",
    20: "lpg_auto_litre",
}  # fmt: skip
DAILY_FUELS = ["gasohol95_e10", "gasohol91", "gasohol95_e20", "diesel_hsd_b7", "lpg_cooking_kg"]
MONTHS = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
                                      "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}  # fmt: skip


def download(url: str = URL, session=None) -> pd.DataFrame:
    r = get(url, session=session, timeout=90)
    return pd.read_excel(io.BytesIO(r.content), header=None)


def parse_monthly(raw: pd.DataFrame) -> pd.DataFrame:
    rows, year, month = [], None, None
    for i in range(len(raw)):
        lab = re.sub(r"\s+", " ", str(raw.iat[i, 0])).strip()
        my = re.match(r"^(\d{4}) \((MIN|WT\.AVG|MAX)\)$", lab)
        mm = re.match(r"^-([A-Za-z]{3}) \((MIN|WT\.AVG|MAX)\)$", lab)
        ms = re.match(r"^\((MIN|WT\.AVG|MAX)\)$", lab)
        if my:
            year, month, stat = int(my.group(1)), None, my.group(2)
        elif mm:
            month, stat = MONTHS[mm.group(1).upper()], mm.group(2)
        elif ms and year is not None:
            stat = ms.group(1)
        else:
            continue
        if month is None:
            continue
        vals = pd.to_numeric(raw.iloc[i, list(COLS)], errors="coerce").to_numpy()
        rows.append([year, month, stat.replace("WT.AVG", "wt_avg").lower()] + list(vals))

    long = pd.DataFrame(rows, columns=["year", "month", "stat"] + list(COLS.values())).melt(
        id_vars=["year", "month", "stat"], var_name="fuel", value_name="price"
    )
    out = (
        long.pivot_table(index=["year", "month", "fuel"], columns="stat", values="price", aggfunc="first")
        .reindex(columns=["min", "wt_avg", "max"])
        .reset_index()
    )
    out.columns.name = None
    out.insert(0, "month_start", pd.to_datetime(dict(year=out["year"], month=out["month"], day=1)))
    out["unit"] = np.where(out["fuel"].str.endswith("_kg"), "THB/kg", "THB/litre")
    out["source"] = "EPPO Table 9 (P09.xls)"
    return out.dropna(subset=["min", "wt_avg", "max"], how="all").reset_index(drop=True)


def to_daily(monthly: pd.DataFrame, start=START, end=END) -> pd.DataFrame:
    days = pd.DataFrame({"date": pd.date_range(start, end, freq="D")})
    days["month_start"] = days["date"].dt.to_period("M").dt.to_timestamp()
    wide = (
        monthly[monthly["fuel"].isin(DAILY_FUELS)]
        .pivot_table(index="month_start", columns="fuel", values="wt_avg")
        .reindex(columns=DAILY_FUELS)
    )
    daily = days.merge(wide.reset_index(), on="month_start", how="left")
    for c in DAILY_FUELS:
        base = daily.loc[daily["date"].dt.year == 2019, c].mean()
        daily[c + "_idx2019"] = (daily[c] / base * 100).round(2)
    daily["daily_method"] = "monthly WT.AVG repeated each day (step)"
    daily["consumer_confidence"] = np.nan
    daily["tourist_arrivals"] = np.nan
    daily["is_imputed"] = 1
    return daily


def build(raw: pd.DataFrame | None = None, session=None, start=START, end=END) -> dict[str, pd.DataFrame]:
    if raw is None:
        raw = download(session=session)
    monthly = parse_monthly(raw)
    return {"fuel_price_monthly_df": monthly, "fuel_price_daily_df": to_daily(monthly, start, end)}
