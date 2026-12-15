from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

from mmo.ingestion._dates import as_timestamp, week_start

SOURCES = {
    "sanook62": "https://www.sanook.com/campus/1399711/",
    "matichon63": "https://www.matichon.co.th/education/news_2177565",
    "thaipbs64": "https://www.thaipbs.or.th/news/content/304448",
    "thaipublica64": "https://thaipublica.org/2021/11/257404/",
    "matichon65": "https://www.matichon.co.th/local/education/news_3322800",
    "prachachat65": "https://www.prachachat.net/education/news-1104066",
    "thansettakij66": "https://www.thansettakij.com/news/general-news/563847",
    "khaosod68": "https://www.khaosod.co.th/around-thailand/news_9786840",
    "bkkbiz69": "https://www.bangkokbiznews.com/sustainability/education/1231724",
    "regulation": "https://www.thairath.co.th/lifestyle/life/2845511",
}

VERIFIED = {
    (2562, 2): {"close": ("2020-03-17", "sanook62", "COVID: all schools closed from 18 Mar 2020")},
    (2563, 1): {
        "open": ("2020-07-01", "matichon63", "COVID: opening moved from 16 May to 1 Jul"),
        "close": ("2020-11-13", "matichon63", ""),
    },
    (2563, 2): {
        "open": ("2020-12-01", "matichon63", "COVID shortened calendar"),
        "close": ("2021-04-09", "matichon63", ""),
    },
    (2564, 1): {
        "open": ("2021-06-14", "thaipbs64", "COVID: moved from 1 Jun to 14 Jun"),
        "close": ("2021-10-15", "thaipbs64", ""),
    },
    (2564, 2): {"open": ("2021-11-01", "thaipublica64", "on-site from 1 Nov")},
    (2565, 1): {"open": ("2022-05-17", "matichon65", "16 May 2022 was a substitute holiday")},
    (2565, 2): {"open": ("2022-11-01", "prachachat65", "OBEC opening event")},
    (2566, 1): {"open": ("2023-05-15", "thansettakij66", "")},
    (2568, 1): {
        "open": ("2025-05-16", "khaosod68", ""),
        "close": ("2025-10-10", "khaosod68", "break starts 11 Oct; 30 Sep proposal not used"),
    },
    (2569, 1): {"open": ("2026-05-18", "bkkbiz69", "most schools; some opened 14-15 May")},
}


def term_table(first_year_be: int = 2557, last_year_be: int = 2569) -> pd.DataFrame:
    th_pub = holidays.country_holidays("TH", years=range(first_year_be - 543, last_year_be - 541))

    def next_business_day(d):
        d = pd.Timestamp(d)
        while d.weekday() >= 5 or d.date() in th_pub:
            d += pd.Timedelta(days=1)
        return d

    rows = []
    for y in range(first_year_be, last_year_be + 1):
        ce = y - 543
        for term in (1, 2):
            if term == 1:
                o, c = next_business_day(f"{ce}-05-16"), pd.Timestamp(f"{ce}-10-10")
            else:
                o, c = next_business_day(f"{ce}-11-01"), pd.Timestamp(f"{ce + 1}-03-31")
            rec = {
                "academic_year_be": y,
                "term": term,
                "term_open": o,
                "term_last_day": c,
                "open_imputed": 1,
                "close_imputed": 1,
                "open_src": "regulation",
                "close_src": "regulation",
                "note": [],
            }
            for k, (d, src, note) in VERIFIED.get((y, term), {}).items():
                rec[f"term_{'open' if k == 'open' else 'last_day'}"] = pd.Timestamp(d)
                rec[f"{k}_imputed"] = 0
                rec[f"{k}_src"] = src
                if note:
                    rec["note"].append(note)
            rec["note"] = "; ".join(rec["note"])
            rows.append(rec)
    terms = pd.DataFrame(rows)
    t1 = terms[terms.term == 1].set_index("academic_year_be")["term_open"]
    terms["coverage_end"] = terms["academic_year_be"].map(
        lambda y: t1.get(y + 1, pd.Timestamp(f"{y - 542}-05-16")) - pd.Timedelta(days=1)
    )
    terms.loc[terms.term == 1, "coverage_end"] = pd.NaT
    terms["academic_year_ce"] = terms["academic_year_be"] - 543
    terms["open_source_url"] = terms["open_src"].map(SOURCES)
    terms["close_source_url"] = terms["close_src"].map(SOURCES)
    terms = terms.drop(columns=["open_src", "close_src"])
    check_terms(terms)
    return terms


def check_terms(terms: pd.DataFrame) -> None:
    if not (terms["term_open"] < terms["term_last_day"]).all():
        raise ValueError("a term opens after it closes")
    for y, g in terms.groupby("academic_year_be"):
        g = g.sort_values("term")
        if not g.iloc[0]["term_last_day"] < g.iloc[1]["term_open"]:
            raise ValueError(f"{y}: term 1 overlaps term 2")
    years = sorted(terms["academic_year_be"].unique())
    for a, b in zip(years, years[1:], strict=False):
        if b != a + 1:
            continue
        end_a = terms[(terms.academic_year_be == a) & (terms.term == 2)]["term_last_day"].iloc[0]
        open_b = terms[(terms.academic_year_be == b) & (terms.term == 1)]["term_open"].iloc[0]
        if not end_a < open_b:
            raise ValueError(f"{a}->{b} overlap")


def weekly(terms: pd.DataFrame, end=None) -> pd.DataFrame:
    days = pd.DataFrame({"date": pd.date_range("2014-12-29", as_timestamp(end))})
    days["weekday"] = days["date"].dt.day_of_week < 5
    days["in_term"] = 0
    days["covered"] = 0
    days["imputed"] = 0
    days["term_imp"] = 0
    days["academic_year_be"] = np.nan
    days["term"] = np.nan
    for _, r in terms.iterrows():
        m = (days.date >= r.term_open) & (days.date <= r.term_last_day)
        days.loc[m, "in_term"] = 1
        days.loc[m, "academic_year_be"] = r.academic_year_be
        days.loc[m, "term"] = r.term
        if r.open_imputed or r.close_imputed:
            days.loc[m, "term_imp"] = 1
        if r.open_imputed:
            days.loc[days.date == r.term_open, "imputed"] = 1
        if r.close_imputed:
            days.loc[days.date == r.term_last_day, "imputed"] = 1
    for _, g in terms.groupby("academic_year_be"):
        cov_end = g["coverage_end"].dropna().iloc[0]
        days.loc[(days.date >= g["term_open"].min()) & (days.date <= cov_end), "covered"] = 1
    days["school_day"] = (days["in_term"] & days["weekday"]).astype(int)
    days["week_start"] = week_start(days["date"])
    opens = set(week_start(terms["term_open"]))
    closes = set(week_start(terms["term_last_day"]))
    w = (
        days.groupby("week_start")
        .agg(
            n_days=("date", "size"),
            school_days=("school_day", "sum"),
            covered_days=("covered", "sum"),
            imputed_days=("imputed", "max"),
            term_imp=("term_imp", "max"),
            academic_year_be=("academic_year_be", "max"),
            term=("term", "max"),
        )
        .reset_index()
    )
    w["in_term_share"] = w["school_days"] / 5
    w["is_term_open_week"] = w["week_start"].isin(opens).astype(int)
    w["is_term_close_week"] = w["week_start"].isin(closes).astype(int)
    w["is_imputed"] = w["imputed_days"].astype(int)
    w["term_has_imputed"] = w["term_imp"].astype(int)
    w["is_unknown"] = (w["covered_days"] == 0).astype(int)
    open_weeks = np.array(sorted(opens), dtype="datetime64[ns]")

    def weeks_to_open(ws):
        nxt = open_weeks[open_weeks >= np.datetime64(ws)]
        return int((nxt[0] - np.datetime64(ws)) / np.timedelta64(7, "D")) if len(nxt) else np.nan

    w["weeks_to_term_open"] = w["week_start"].map(weeks_to_open)
    w.loc[w["is_unknown"] == 1, ["school_days", "in_term_share"]] = np.nan
    return w.drop(columns=["covered_days", "imputed_days", "term_imp"])


def build(end=None) -> dict[str, pd.DataFrame]:
    terms = term_table()
    return {"school_terms_df": terms, "school_term_weekly_df": weekly(terms, end)}
