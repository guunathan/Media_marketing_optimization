from __future__ import annotations

import logging
import time
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

from mmo.ingestion._http import USER_AGENT, pause

log = logging.getLogger(__name__)

API = "https://wikimedia.org/api/rest_v1/metrics"
ARTICLE_URL = API + "/pageviews/per-article/{p}/all-access/user/{a}/daily/{s}/{e}"
SOURCE = "Wikimedia REST API pageviews per-article (all-access, user)"
ARTICLE_START, ARTICLE_END = "20150701", "20251231"

BRANDS = {
    "Shopee": [("th.wikipedia", "ช้อปปี้"), ("th.wikipedia", "Shopee"), ("en.wikipedia", "Shopee")],
    "Lazada": [("th.wikipedia", "ลาซาด้า"), ("th.wikipedia", "Lazada"),
               ("en.wikipedia", "Lazada_Group"), ("en.wikipedia", "Lazada")],
}  # fmt: skip

ENTITIES = {
    "Shopee": ("competitor", BRANDS["Shopee"], None),
    "Lazada": ("competitor", BRANDS["Lazada"], None),
    "TikTok Shop": ("competitor", [("th.wikipedia", "ติ๊กต็อกช็อป"), ("en.wikipedia", "TikTok_Shop")], None),
    "JD Central": ("competitor", [("th.wikipedia", "เจดี_เซ็นทรัล")], None),
    "Temu": ("competitor", [("en.wikipedia", "Temu")], "2022-09-01"),
    "E-commerce": ("category", [("th.wikipedia", "การพาณิชย์อิเล็กทรอนิกส์"), ("th.wikipedia", "อีคอมเมิร์ซ"),
                                ("th.wikipedia", "พาณิชย์อิเล็กทรอนิกส์"), ("en.wikipedia", "E-commerce")], None),
    "Online shopping": ("category", [("th.wikipedia", "การซื้อของออนไลน์"), ("en.wikipedia", "Online_shopping")], None),
}  # fmt: skip

GI_START, GI_END = "2015-01-01", "2025-12-31"
GI_PROJECT = "th.wikipedia.org"
GI_ACCESS = {
    "all-access": "wiki_th_views",
    "desktop": "wiki_th_views_desktop",
    "mobile-web": "wiki_th_views_mobile_web",
    "mobile-app": "wiki_th_views_mobile_app",
}
GI_SOURCE = "Wikimedia REST API th.wikipedia.org (pageviews agent=user / unique-devices / legacy pagecounts)"


class Client:
    def __init__(self, session=None, sleep=time.sleep, delay: float = 0.2):
        self.session = session or requests
        self.sleep = sleep
        self.delay = delay

    def items(self, url: str, retry_server_errors: bool = False) -> list[dict] | None:
        r = None
        for attempt in range(4):
            r = self.session.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
            if r.status_code == 429 or (retry_server_errors and r.status_code >= 500):
                self.sleep(2**attempt)
                continue
            if r.status_code == 404:
                return []
            r.raise_for_status()
            return r.json().get("items", [])
        if retry_server_errors:
            r.raise_for_status()
            return []
        return None

    def article_views(self, project: str, article: str, start=ARTICLE_START, end=ARTICLE_END) -> pd.DataFrame:
        url = ARTICLE_URL.format(p=project, a=quote(article, safe=""), s=start, e=end)
        items = self.items(url)
        if items is None:
            raise RuntimeError(f"Wikimedia API rate-limited: {project} {article}")
        it = pd.DataFrame(items)
        if it.empty:
            return pd.DataFrame(columns=["date", "views"])
        return pd.DataFrame(
            {"date": pd.to_datetime(it["timestamp"].str[:8], format="%Y%m%d"), "views": it["views"].astype("int64")}
        )

    def wait(self) -> None:
        pause(self.delay, self.sleep)


def branded_search(client: Client | None = None, start=ARTICLE_START, end=ARTICLE_END) -> dict[str, pd.DataFrame]:
    client = client or Client()
    rows = []
    for brand, articles in BRANDS.items():
        for proj, art in articles:
            f = client.article_views(proj, art, start, end)
            f["brand"], f["project"], f["article"] = brand, proj, art
            if len(f):
                rows.append(f)
            log.info("%s %s %s days=%d", brand, proj, art, len(f))
            client.wait()
    raw = (
        pd.concat(rows, ignore_index=True)[["date", "brand", "project", "article", "views"]]
        .sort_values(["brand", "project", "article", "date"])
        .reset_index(drop=True)
    )
    raw["views"] = raw["views"].astype("int64")

    days = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D")
    out = []
    for brand in BRANDS:
        rb = raw[raw["brand"] == brand]
        pv = rb.pivot_table(index="date", columns="project", values="views", aggfunc="sum").reindex(days)
        pv = pv.reindex(columns=["th.wikipedia", "en.wikipedia"])
        b = pd.DataFrame({"date": days, "brand": brand})
        b["views_th"] = pv["th.wikipedia"].values
        b["views_en"] = pv["en.wikipedia"].values
        alive = (b["date"] >= rb["date"].min()).values
        for c in ["views_th", "views_en"]:
            b[c] = b[c].where(~alive | b[c].notna(), 0.0)
        b["views_total"] = b["views_th"] + b["views_en"]
        b["article_exists"] = alive.astype(int)
        b["views_total_7d"] = b["views_total"].rolling(7, min_periods=7).mean().round(2)
        base = b.loc[b["date"].dt.year == 2019, "views_total"].mean()
        b["index_2019_100"] = (b["views_total"] / base * 100).round(2)
        out.append(b)
    daily = pd.concat(out, ignore_index=True)
    daily["is_proxy"] = 1
    daily["source"] = SOURCE
    return {"wiki_pageviews_raw_df": raw, "branded_search_proxy_daily_df": daily}


def competitor_interest(client: Client | None = None, start=ARTICLE_START, end=ARTICLE_END) -> dict[str, pd.DataFrame]:
    client = client or Client()
    rows = []
    for ent, (typ, articles, valid_from) in ENTITIES.items():
        for proj, art in articles:
            f = client.article_views(proj, art, start, end)
            if valid_from is not None:
                f = f[f["date"] >= pd.Timestamp(valid_from)]
            log.info("%s %s %s days=%d", ent, proj, art, len(f))
            if len(f):
                rows.append(f.assign(entity=ent, entity_type=typ, project=proj, article=art))
            client.wait()
    raw = (
        pd.concat(rows, ignore_index=True)[["date", "entity", "entity_type", "project", "article", "views"]]
        .sort_values(["entity", "project", "article", "date"])
        .reset_index(drop=True)
    )
    raw["views"] = raw["views"].astype("int64")

    days = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D")
    out = []
    for ent, (typ, _, _) in ENTITIES.items():
        re_ = raw[raw["entity"] == ent]
        pv = re_.pivot_table(index="date", columns="project", values="views", aggfunc="sum").reindex(
            index=days, columns=["th.wikipedia", "en.wikipedia"]
        )
        e = pd.DataFrame({"date": days, "entity": ent, "entity_type": typ})
        alive = (e["date"] >= re_["date"].min()).values
        for src, c in [("th.wikipedia", "views_th"), ("en.wikipedia", "views_en")]:
            has = src in set(re_["project"])
            e[c] = np.where(alive & has, pv[src].fillna(0).values, np.nan)
        e["views_total"] = e[["views_th", "views_en"]].sum(axis=1, min_count=1)
        e["article_exists"] = alive.astype(int)
        out.append(e)
    daily = pd.concat(out, ignore_index=True)
    is_comp = daily["entity_type"] == "competitor"
    for c, s in [("views_th", "share_th"), ("views_total", "share_total")]:
        den = daily[c].where(is_comp).groupby(daily["date"]).transform("sum")
        daily[s] = (daily[c] / den.replace(0, np.nan)).where(is_comp).round(4)
    daily["views_total_7d"] = (
        daily.groupby("entity")["views_total"].transform(lambda s: s.rolling(7, min_periods=7).mean()).round(2)
    )
    daily["is_proxy"] = 1
    daily["source"] = SOURCE
    return {"cc_pageviews_raw_df": raw, "competitor_category_interest_daily_df": daily}


def _series(items: list[dict], col: str, value_key: str) -> pd.DataFrame | None:
    d = pd.DataFrame(items)
    if not len(d):
        return None
    return pd.DataFrame(
        {"date": pd.to_datetime(d["timestamp"].str[:8], format="%Y%m%d"), col: d[value_key].astype("int64")}
    ).set_index("date")


def general_interest(client: Client | None = None, start=GI_START, end=GI_END) -> dict[str, pd.DataFrame]:
    client = client or Client()
    s, e = start.replace("-", ""), end.replace("-", "")
    parts = []
    for acc, col in GI_ACCESS.items():
        url = f"{API}/pageviews/aggregate/{GI_PROJECT}/{acc}/user/daily/2015070100/{e}00"
        parts.append(_series(client.items(url, retry_server_errors=True), col, "views"))
        client.wait()
    url = f"{API}/unique-devices/{GI_PROJECT}/all-sites/daily/{s}/{e}"
    parts.append(_series(client.items(url, retry_server_errors=True), "wiki_th_unique_devices", "devices"))
    client.wait()
    url = f"{API}/legacy/pagecounts/aggregate/{GI_PROJECT}/all-sites/daily/{s}00/2016080100"
    parts.append(_series(client.items(url, retry_server_errors=True), "wiki_th_legacy_pagecounts", "count"))

    df = pd.DataFrame(index=pd.date_range(start, end, freq="D", name="date"))
    for p in parts:
        if p is not None:
            df = df.join(p[~p.index.duplicated()], how="left")
    df = df.reindex(columns=list(GI_ACCESS.values()) + ["wiki_th_unique_devices", "wiki_th_legacy_pagecounts"])
    df = df.reset_index()
    v = df["wiki_th_views"]
    df["wiki_th_mobile_share"] = ((df["wiki_th_views_mobile_web"] + df["wiki_th_views_mobile_app"]) / v).round(4)
    df["wiki_th_views_7d"] = v.rolling(7, min_periods=7).mean().round(0)
    base = v[df["date"].dt.year == 2019].mean()
    df["wiki_th_views_idx2019"] = (v / base * 100).round(2)
    df["has_pageviews"] = v.notna().astype(int)
    df["source"] = GI_SOURCE
    df["is_imputed"] = 0
    return {"general_interest_daily_df": df}
