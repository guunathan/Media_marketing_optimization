from __future__ import annotations

import html
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

META_SEED_ROWS = [
    ("2015Q3", "Worldwide", -10, 61, "2015-11-04"),
    ("2016Q3", "Worldwide", 50, 6, "2016-11-02"),
    ("2026Q3", "Worldwide", 10, 14, "2026-10-21"),
    ("2025Q3", "Asia-Pacific", 23, 1, None),
    ("2025Q4", "Asia-Pacific", 24, -2, None),
    ("2026Q1", "Asia-Pacific", 23, 5, None),
    ("2026Q2", "Asia-Pacific", 17, 1, None),
    ("2026Q3", "Asia-Pacific", 14, 1, "2026-10-21"),
]
META_CIK = "0001326801"
_NUM = r"(increased|decreased|grew|declined|rose|fell)\s+(?:by\s+)?(?:approximately\s+)?(\d+(?:\.\d+)?)\s?%"
META_RX = {
    "impressions_yoy": re.compile(r"ad impressions[^.%]{0,160}?" + _NUM, re.I),
    "price_yoy": re.compile(r"(?:average )?price per ad[^.%]{0,160}?" + _NUM, re.I),
}


def meta_quarterly_from_sec(contact_email, cache_dir="sec_cache", start="2014-01-01", session=None, sleep=time.sleep):
    if not contact_email or "example.com" in contact_email or "@" not in contact_email:
        raise ValueError("contact_email must be a real address: SEC requires it in the User-Agent")
    headers = {"User-Agent": f"personal-mmm-research {contact_email}", "Accept-Encoding": "gzip, deflate"}
    cache = Path(cache_dir)
    cache.mkdir(exist_ok=True)

    def get(url):
        p = cache / re.sub(r"[^A-Za-z0-9._-]", "_", url)[-180:]
        if p.exists():
            return p.read_text(encoding="utf-8", errors="ignore")
        sleep(0.25)
        r = (session or requests).get(url, headers=headers, timeout=60)
        r.raise_for_status()
        p.write_bytes(r.content)
        return r.content.decode("utf-8", errors="ignore")

    def to_text(s):
        s = re.sub(r"(?is)<(script|style).*?</\1>", " ", s)
        return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s)).replace("\xa0", " "))

    def extract(text):
        out = {}
        for k, rx in META_RX.items():
            m = rx.search(text)
            out[k] = (
                ((-1.0 if m.group(1).lower() in ("decreased", "declined", "fell") else 1.0) * float(m.group(2)))
                if m
                else np.nan
            )
        return out

    def base(acc):
        return f"https://www.sec.gov/Archives/edgar/data/{int(META_CIK)}/{acc.replace('-', '')}/"

    sub = json.loads(get(f"https://data.sec.gov/submissions/CIK{META_CIK}.json"))
    parts = [pd.DataFrame(sub["filings"]["recent"])]
    parts += [
        pd.DataFrame(json.loads(get(f"https://data.sec.gov/submissions/{f['name']}")))
        for f in sub["filings"].get("files", [])
    ]
    fl = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    fl["filingDate"] = pd.to_datetime(fl["filingDate"])
    fl["reportDate"] = pd.to_datetime(fl["reportDate"], errors="coerce")
    fl = fl[fl["filingDate"] >= start]

    k8 = fl[(fl["form"] == "8-K") & fl["items"].fillna("").str.contains("2.02", regex=False)].copy()
    k8["quarter"] = k8["filingDate"].dt.to_period("Q") - 1
    release = k8.groupby("quarter")["filingDate"].min()

    rows = []
    for _, r in k8.iterrows():
        items = json.loads(get(base(r["accessionNumber"]) + "index.json"))["directory"]["item"]
        ex = sorted(
            i["name"]
            for i in items
            if re.search(r"ex-?99|exhibit99|ex991", i["name"], re.I) and i["name"].lower().endswith((".htm", ".html"))
        )
        if ex:
            rows.append(
                {
                    "quarter": r["quarter"],
                    "region": "Worldwide",
                    "prio": 1,
                    **extract(to_text(get(base(r["accessionNumber"]) + ex[0]))),
                }
            )
    for _, r in fl[(fl["form"] == "10-Q") & fl["reportDate"].notna()].iterrows():
        rows.append(
            {
                "quarter": r["reportDate"].to_period("Q"),
                "region": "Worldwide",
                "prio": 2,
                **extract(to_text(get(base(r["accessionNumber"]) + r["primaryDocument"]))),
            }
        )
    return pd.DataFrame(rows), release


def build_meta_market_cost_quarterly(contact_email, region="Asia-Pacific", use_sec=True, **sec_kwargs):
    seed = pd.DataFrame(
        list(META_SEED_ROWS), columns=["quarter", "region", "impressions_yoy", "price_yoy", "release_date"]
    )
    seed["quarter"] = pd.PeriodIndex(seed["quarter"], freq="Q")
    seed["release_date"] = pd.to_datetime(seed["release_date"])
    seed["prio"] = 0
    if use_sec:
        sec_rows, release = meta_quarterly_from_sec(contact_email, **sec_kwargs)
    else:
        sec_rows, release = pd.DataFrame(), pd.Series(dtype="datetime64[ns]")
    frames = [seed.drop(columns="release_date")] + ([sec_rows] if not sec_rows.empty else [])
    q = pd.concat(frames, ignore_index=True).dropna(subset=["price_yoy"])
    q = q.sort_values("prio").groupby(["region", "quarter"], as_index=False).first()

    qs = pd.period_range("2014Q1", q["quarter"].max(), freq="Q")
    ww = q[q["region"] == "Worldwide"].set_index("quarter").reindex(qs)
    rg = q[q["region"] == region].set_index("quarter").reindex(qs)
    f = pd.DataFrame(index=qs)
    f["is_proxy"] = (rg["price_yoy"].isna() & ww["price_yoy"].notna()).astype(bool)
    for c in ["price_yoy", "impressions_yoy"]:
        f[c] = rg[c].astype(float).fillna(ww[c].astype(float))

    def chain(g):
        idx = pd.Series(np.nan, index=qs)
        idx[qs.year == 2014] = 100.0
        for t in qs[4:]:
            idx[t] = idx[t - 4] * (1 + g[t] / 100)
        return idx

    for c, name in [("price_yoy", "price_index"), ("impressions_yoy", "impressions_index")]:
        f[name] = np.exp(np.log(chain(f[c])).rolling(4).mean())

    rel = pd.Series(pd.NaT, index=qs, dtype="datetime64[ns]")
    rel = rel.fillna(pd.Series(release, dtype="datetime64[ns]").reindex(qs))
    rel = rel.fillna(
        seed.dropna(subset=["release_date"])
        .groupby("quarter")["release_date"]
        .min()
        .astype("datetime64[ns]")
        .reindex(qs)
    )
    fallback = pd.Series(qs.end_time.normalize() + pd.Timedelta(days=35), index=qs).astype("datetime64[ns]")
    f["available_from"] = rel.fillna(fallback) + pd.Timedelta(days=1)
    f = f.reset_index(names="source_quarter")
    f["source_quarter"] = f["source_quarter"].astype(str)
    return f.sort_values("available_from").reset_index(drop=True)


def meta_daily_cpm_multiplier(contact_email, start, end, region="Asia-Pacific", use_sec=True, **sec_kwargs):
    f = build_meta_market_cost_quarterly(contact_email, region=region, use_sec=use_sec, **sec_kwargs)
    q = pd.PeriodIndex(f["source_quarter"], freq="Q")
    mid = pd.Series(f["price_index"].values, index=q.start_time + (q.end_time - q.start_time) / 2).dropna().sort_index()
    if len(mid) < 2:
        raise ValueError("price index needs at least 2 quarters")
    days = pd.date_range(start, end, freq="D")
    x = mid.index.values.astype("datetime64[D]").astype(np.int64)
    v = np.interp(days.values.astype("datetime64[D]").astype(np.int64), x, mid.values)
    m = pd.Series(v, index=days, name="cpm_multiplier")
    return m / m.mean()


GS_CPC_ROWS = [
    ("2015Q1", -13, "10-Q", "Google websites"),
    ("2015Q2", -16, "10-Q", "Google websites"),
    ("2015Q3", -16, "10-Q", "Google websites"),
    ("2015Q4", -16, "8-K", "Q4'15 press release"),
    ("2016Q1", -11, "10-Q", "recast in 2017 10-Q"),
    ("2016Q2", -8, "10-Q", "recast in 2017 10-Q"),
    ("2016Q3", -12, "10-Q", "recast in 2017 10-Q"),
    ("2016Q4", -18, "10-Q", "recast in 2017 10-Q"),
    ("2017Q1", -21, "10-Q", "Google properties"),
    ("2017Q2", -26, "10-Q", "Google properties"),
    ("2017Q3", -21, "10-Q", "Google properties"),
    ("2017Q4", -16, "8-K", "Q4'17 press release"),
    ("2018Q1", -19, "10-Q", "Google properties"),
    ("2018Q2", -22, "10-Q", "Google properties"),
    ("2018Q3", -28, "10-Q", "Google properties"),
    ("2018Q4", -29, "8-K", "Q4'18 press release"),
    ("2019Q1", -19, "10-Q", "Google properties"),
    ("2019Q2", -11, "10-Q", "Google properties"),
    ("2019Q3", -2, "10-Q", "Google properties"),
    ("2019Q4", 3, "derived", "FY -7, 9M -11"),
    ("2020Q1", -4, "10-Q", "Google properties"),
    ("2020Q2", -15, "10-Q", "Google properties"),
    ("2020Q3", -15, "10-Q", "Google properties"),
    ("2020Q4", -15, "derived", "FY -10 (ไม่รวม YouTube), 9M -8"),
    ("2021Q1", 3, "10-Q", "Search & other"),
    ("2021Q2", 31, "10-Q", "Search & other"),
    ("2021Q3", 18, "10-Q", "Search & other"),
    ("2021Q4", 10, "derived", "FY 15, 9M 17"),
    ("2022Q1", 8, "10-Q", "Search & other"),
    ("2022Q2", 0, "10-Q", "Search & other"),
    ("2022Q3", -5, "10-Q", "Search & other"),
    ("2022Q4", -6, "derived", "FY -1, 9M 1"),
    ("2023Q1", -7, "10-Q", "Search & other"),
    ("2023Q2", -3, "10-Q", "Search & other"),
    ("2023Q3", 4, "10-Q", "Search & other"),
    ("2023Q4", 9, "derived", "FY 1, 9M -2"),
    ("2024Q1", 8, "10-Q", "Search & other"),
    ("2024Q2", 7, "10-Q", "Search & other"),
    ("2024Q3", 8, "10-Q", "Search & other"),
    ("2024Q4", 4, "derived", "FY 7, 9M 8"),
    ("2025Q1", 7, "10-Q", "Search & other"),
    ("2025Q2", 8, "10-Q", "Search & other"),
    ("2025Q3", 7, "10-Q", "Search & other"),
    ("2025Q4", 7, "derived", "FY 7, 9M 7"),
    ("2026Q1", 5, "10-Q", "Search & other"),
    ("2026Q2", 3, "10-Q", "Search & other"),
    ("2026Q3", 4, "10-Q", "Search & other"),
]


def build_search_cpc_quarterly(mode="as_reported"):
    if mode not in ("as_reported", "post2020_only"):
        raise ValueError("mode must be 'as_reported' or 'post2020_only'")
    gs_q = pd.DataFrame(GS_CPC_ROWS, columns=["quarter", "cpc_yoy", "source_type", "note"])
    gs_q["quarter"] = pd.PeriodIndex(gs_q["quarter"], freq="Q")
    gs_q = gs_q.set_index("quarter")
    if mode == "post2020_only":
        gs_q.loc[gs_q.index < pd.Period("2020Q4", freq="Q"), "cpc_yoy"] = 0.0
    qs = pd.period_range("2014Q1", gs_q.index.max(), freq="Q")
    g = gs_q["cpc_yoy"].reindex(qs).astype(float)
    lvl = pd.Series(np.nan, index=qs)
    lvl[qs.year == 2014] = 100.0
    for t in qs[4:]:
        lvl[t] = lvl[t - 4] * (1 + g[t] / 100)
    out = gs_q.reindex(qs)
    out["cpc_level"] = lvl
    out["cpc_index"] = np.exp(np.log(lvl).rolling(4).mean())
    return out.reset_index(names="source_quarter")


def search_daily_cpc_multiplier(start, end, mode="as_reported"):
    gs_f = build_search_cpc_quarterly(mode).dropna(subset=["cpc_index"])
    q = pd.PeriodIndex(gs_f["source_quarter"], freq="Q")
    mid = pd.Series(gs_f["cpc_index"].values, index=q.start_time + (q.end_time - q.start_time) / 2).sort_index()
    days = pd.date_range(start, end, freq="D")
    x = mid.index.values.astype("datetime64[D]").astype(np.int64)
    v = np.interp(days.values.astype("datetime64[D]").astype(np.int64), x, mid.values)
    m = pd.Series(v, index=days, name="cpc_multiplier")
    return m / m.mean()
