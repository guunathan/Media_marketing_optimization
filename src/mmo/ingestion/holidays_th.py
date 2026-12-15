from __future__ import annotations

import holidays
import pandas as pd

OBSERVED_PREFIX = "ชดเชย"


def _to_english(name_th: str, en) -> str:
    if name_th.startswith(OBSERVED_PREFIX):
        return en.tr("ชดเชย%s") % en.tr(name_th[len(OBSERVED_PREFIX) :])
    return en.tr(name_th)


def holiday_table(years: range = range(2015, 2026), country: str = "TH") -> pd.DataFrame:
    cls = getattr(holidays, country)
    rows = []
    for cat in cls.supported_categories:
        th_obj = holidays.country_holidays(country, years=years, categories=cat)
        en_obj = holidays.country_holidays(country, years=years, categories=cat, language="en_US")
        for d in sorted(th_obj):
            for name_th in th_obj.get_list(d):
                rows.append(
                    {
                        "date": pd.Timestamp(d),
                        "name_th": name_th,
                        "name_en": _to_english(name_th, en_obj),
                        "category": cat,
                        "is_observed": name_th.startswith(OBSERVED_PREFIX),
                        "is_day_off": cat != "workday",
                    }
                )
    hol = pd.DataFrame(rows)
    hol["year"] = hol["date"].dt.year
    hol["month"] = hol["date"].dt.month
    hol["day_of_week"] = hol["date"].dt.day_name()
    hol["is_weekend"] = hol["date"].dt.day_of_week >= 5
    return hol.sort_values(["date", "category", "name_th"]).reset_index(drop=True)


def daily_flags(hol: pd.DataFrame, years: range) -> pd.DataFrame:
    daily = pd.DataFrame({"date": pd.date_range(f"{min(years)}-01-01", f"{max(years)}-12-31", freq="D")})
    pub_dates = set(hol.loc[hol["category"] == "public", "date"])
    off_dates = set(hol.loc[hol["is_day_off"], "date"])
    daily["is_weekend"] = daily["date"].dt.day_of_week >= 5
    daily["is_public_holiday"] = daily["date"].isin(pub_dates)
    daily["is_any_day_off_category"] = daily["date"].isin(off_dates)
    daily["is_off"] = daily["is_weekend"] | daily["is_public_holiday"]
    grp = (daily["is_off"] != daily["is_off"].shift()).cumsum()
    daily["off_streak_len"] = daily.groupby(grp)["is_off"].transform("size").where(daily["is_off"], 0)
    daily["is_long_weekend"] = daily["off_streak_len"] >= 3
    return daily


def build(years: range = range(2015, 2026)) -> dict[str, pd.DataFrame]:
    hol = holiday_table(years)
    return {"hol_df": hol, "hol_daily": daily_flags(hol, years)}
