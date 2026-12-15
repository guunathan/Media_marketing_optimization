from __future__ import annotations

import io
import logging
from collections.abc import Iterable

import pandas as pd

from mmo.ingestion._http import get, pause, read_data_csv

log = logging.getLogger(__name__)

BASE_URL = "https://stat.bora.dopa.go.th/new_stat/file/{yy}/stat_c{yy}.txt"
YEARS_BE = range(2558, 2569)
RAW_COLS = [
    "yymm",
    "province_code",
    "province_name_th",
    "rcode",
    "rcode_desc",
    "tambon_code",
    "tambon_desc",
    "village_code",
    "village_desc",
    "male",
    "female",
    "total",
    "households",
    "_end",
]
KEEP = ["yymm", "province_code", "male", "female", "households"]
SNAPSHOT_MODE = "SNAPSHOT_2026-12-12"
SOURCE = "DOPA stat.bora.dopa.go.th (ทะเบียนราษฎร์)"
OUTPUT_COLS = [
    "year",
    "year_be",
    "as_of_date",
    "province_code",
    "province_name_th",
    "province_name_short_th",
    "is_national",
    "male",
    "female",
    "total",
    "households",
    "source",
    "source_url",
    "load_mode",
]


def province_names() -> dict[str, str]:
    df = read_data_csv("dopa_province_names.csv", dtype=str)
    return dict(zip(df["province_code"], df["province_name_th"], strict=True))


def fetch_live(years_be: Iterable[int] = YEARS_BE, session=None, delay: float = 1.0) -> pd.DataFrame:
    parts = []
    for be in years_be:
        yy = str(be)[-2:]
        url = BASE_URL.format(yy=yy)
        r = get(url, session=session, timeout=30)
        t = pd.read_csv(
            io.StringIO(r.content.decode("utf-8-sig")),
            sep="|",
            header=None,
            names=RAW_COLS,
            dtype=str,
            keep_default_na=False,
        )
        t = t[t["yymm"].str.strip() != ""][KEEP].copy()
        t["source_url"] = url
        parts.append(t)
        log.info("DOPA %s: %d rows", be, len(t))
        pause(delay)
    return pd.concat(parts, ignore_index=True)


def snapshot() -> pd.DataFrame:
    pp = read_data_csv("dopa_population_snapshot.csv", dtype=str, keep_default_na=False)
    yy = pp["yymm"].str[:2]
    pp["source_url"] = "https://stat.bora.dopa.go.th/new_stat/file/" + yy + "/stat_c" + yy + ".txt"
    return pp


def tidy(pp: pd.DataFrame, mode: str) -> pd.DataFrame:
    pp = pp.copy()
    for c in ["male", "female", "households"]:
        pp[c] = pd.to_numeric(pp[c].astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce").astype(
            "Int64"
        )
    pp["total"] = pp["male"] + pp["female"]
    pp["yymm"] = pp["yymm"].astype(str).str.strip()
    pp["year_be"] = 2500 + pp["yymm"].str[:2].astype(int)
    pp["year"] = pp["year_be"] - 543
    pp["month"] = pp["yymm"].str[2:4].astype(int)
    pp["as_of_date"] = pd.to_datetime(dict(year=pp["year"], month=pp["month"], day=1)) + pd.offsets.MonthEnd(0)
    pp["province_code"] = pp["province_code"].astype(str).str.strip().astype(int)
    pp["province_name_th"] = pp["province_code"].astype(str).map(province_names())
    pp["province_name_short_th"] = pp["province_name_th"].str.replace("^จังหวัด", "", regex=True)
    pp["is_national"] = (pp["province_code"] == 0).astype(int)
    pp["source"] = SOURCE
    pp["load_mode"] = mode
    out = pp[OUTPUT_COLS].sort_values(["year", "province_code"]).reset_index(drop=True)
    national = out[out["is_national"] == 1].set_index("year")["total"]
    out["share_of_national"] = (out["total"] / out["year"].map(national)).astype(float).round(6)
    return out


def build(live: bool = True, session=None, delay: float = 1.0) -> dict[str, pd.DataFrame]:
    mode = SNAPSHOT_MODE
    raw = None
    if live:
        try:
            raw = fetch_live(session=session, delay=delay)
            mode = "LIVE"
        except Exception as e:
            log.warning("DOPA live fetch failed, using snapshot: %s: %s", type(e).__name__, str(e)[:120])
    if raw is None:
        raw = snapshot()
    return {"province_population_df": tidy(raw, mode)}
