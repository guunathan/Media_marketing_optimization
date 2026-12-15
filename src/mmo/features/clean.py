from __future__ import annotations

import logging
import re
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from mmo.warehouse.common import query_df

log = logging.getLogger("mmo.features")

FX_THB_PER_USD = {
    2015: 34.2415,
    2016: 35.2635,
    2017: 33.9134,
    2018: 32.3035,
    2019: 31.0419,
    2020: 31.3070,
    2021: 32.0052,
    2022: 35.0500,
    2023: 34.7841,
    2024: 35.2845,
    2025: 32.8619,
}
RATIO_PCT_COLS = {"gross_margin_pct", "discount_pct", "competitor_discount_pct"}
SIGNED_RX = re.compile(
    r"(profit|margin|diff|delta|change|yoy|growth|_z$|zscore|anomaly|lift|roi|elastic|net_|trend|"
    r"weeks_to|days_to|offset|lag|lead)",
    re.I,
)
NONNEG_RX = re.compile(
    r"(spend|impression|click|conversion|order|revenue|sales|view|population|price|precip|rain|"
    r"pm2|pm10|_hours$|duration|count|^n_|_days$|units|leads|reach|budget|cost|vat|cogs|shipping|"
    r"pageview|views|visitors|devices|engagement|audience)",
    re.I,
)
SHARE_RX = re.compile(r"(_share$|_rate$|^ctr$|_ctr$|probability|in_term_share)", re.I)
PCT_RX = re.compile(r"(_pct$|_percent$)", re.I)
LEAK_RX = re.compile(
    r"(impression|click|conversion|order|revenue|profit|roas|roi|cpa|cpc|cpm|cpv|cost_per|ctr|lead|"
    r"view|engagement|reach|frequency|funnel|return|cogs|margin|shipping|clv|units|aov|vat|creative|"
    r"total_cost|budget|sov|share_of_voice|spend|lift|experiment|sales|mix_share)",
    re.I,
)
CONTROL_IN_SIM_RX = re.compile(r"(flag|promo|discount|price_index|is_|has_|launch|campaign_day|days_since)", re.I)
MEDIA_RX = re.compile(r"^(.*)_spend$", re.I)
SIM_METHODS = ("SIM_DERIVED", "SIMULATION")
REPORT_COLUMNS = ["table", "column", "check", "n_affected", "action", "detail"]

UNIT_RULES = [
    (r"__imputed$", "flag 0/1"),
    (r"_pct$|_percent$", "% (0-100)"),
    (r"_share$|_rate$|ctr", "ratio 0-1"),
    (r"temperature|temp_", "°C"),
    (r"precip|rain", "mm"),
    (r"pm2|pm10", "µg/m³"),
    (r"_hours$", "hours"),
    (r"humidity", "%"),
    (r"index|multiplier|scaler", "index (unitless)"),
    (r"__days$", "days (0-7)"),
    (r"^is_|__is_|has_|flag", "flag 0/1"),
    (r"spend|revenue|cost|price|budget|profit|cogs|clv|aov|cpm|cpc|cpa|cpv|vat|sales|thb|margin$|_value", "THB"),
    (r"population|pageview|views|impression|click|conversion|order|units|leads|reach", "count"),
]


@dataclass
class CleanOptions:
    target_candidates: list[tuple[str, str]] = field(
        default_factory=lambda: [
            ("wk_y_calibrated_weekly", "total_revenue_calibrated"),
            ("wk_y_calibrated_daily", "total_revenue_calibrated"),
            ("wk_pysimmmulator_daily", "total_revenue"),
        ]
    )
    media_table: str = "wk_pysimmmulator_daily"
    skip_tables: frozenset[str] = frozenset({"wk_y_calibrated_weekly", "wk_y_calibrated_daily"})
    ffill_limit: int = 13
    min_train_coverage: float = 0.5
    outlier_window: int = 13
    outlier_z: float = 5.0
    max_wide_cols_per_table: int = 400


@dataclass
class CleanResult:
    weekly: pd.DataFrame
    columns: pd.DataFrame
    report: pd.DataFrame
    outliers: pd.DataFrame
    target: tuple[str, str]


class _Report(list):
    def add(self, table, column, check, n, action, detail=""):
        self.append(
            {"table": table, "column": column, "check": check, "n_affected": int(n), "action": action, "detail": detail}
        )


def load_staging(conn) -> tuple[dict, dict[str, pd.DataFrame]]:
    meta = {
        "staging_table": query_df(
            conn, "select * from meta.staging_table where status = 'built' order by staging_table"
        ),
        "staging_column": query_df(
            conn, "select staging_table, column_name, source_column, agg, rule_reason from meta.staging_column"
        ),
        "source": query_df(conn, "select source_key, method, is_synthetic, grain from meta.source"),
        "split_config": query_df(
            conn, "select split_name, start_week, end_week from meta.split_config order by start_week"
        ),
    }
    stg = {}
    for t in meta["staging_table"]["staging_table"]:
        stg[t] = query_df(conn, f'select * from staging."{t}" order by week_start')
        log.info("loaded staging.%s %s", t, stg[t].shape)
    return meta, stg


def load_true_roi(conn) -> dict[str, float]:
    r = query_df(conn, "select channel, avg(true_roas_all_period) as roas from raw.experiment_results group by channel")
    return {
        re.sub(r"[^a-z0-9]+", "_", str(k).lower()).strip("_"): float(v) - 1
        for k, v in zip(r.channel, r.roas, strict=False)
    }


def safe_name(s, maxlen: int = 120) -> str:
    s = re.sub(r"[^0-9a-zA-Z_]+", "_", str(s)).strip("_").lower()
    return re.sub(r"_+", "_", s)[:maxlen] or "x"


def unit_of(col: str) -> str:
    c = col.lower()
    for rx, u in UNIT_RULES:
        if re.search(rx, c):
            return u
    return ""


def target_source(stg: dict, options: CleanOptions | None = None) -> tuple[str, str] | None:
    o = options or CleanOptions()
    return next(((t, c) for t, c in o.target_candidates if t in stg and c in stg[t].columns), None)


def _spine(meta, stg, o: CleanOptions, rep: _Report):
    tgt = target_source(stg, o)
    if tgt is None:
        raise RuntimeError(f"no target table found in staging: {o.target_candidates}")
    if tgt[0] == "wk_pysimmmulator_daily":
        log.warning("calibrated y not found in staging, falling back to the simulator's total_revenue")
    t = stg[tgt[0]].copy()
    t["week_start"] = pd.to_datetime(t["week_start"])
    full = t["days_in_week_observed"] == 7 if "days_in_week_observed" in t else pd.Series(True, index=t.index)
    rep.add(tgt[0], tgt[1], "partial_week", (~full).sum(), "drop_week", "first/last week where y has fewer than 7 days")
    t = t[full]
    spine = t[["week_start"]].copy()
    spine["y"] = pd.to_numeric(t[tgt[1]], errors="coerce").values
    m = stg[o.media_table].copy()
    m["week_start"] = pd.to_datetime(m["week_start"])
    media_cols = [c for c in m.columns if MEDIA_RX.match(c)]
    media = m[["week_start"] + media_cols].rename(
        columns={c: "spend_" + MEDIA_RX.match(c).group(1).lower() for c in media_cols}
    )
    spine = spine.merge(media, on="week_start", how="left")
    spine["split"] = None
    for r in meta["split_config"].itertuples():
        between = spine["week_start"].between(pd.Timestamp(r.start_week), pd.Timestamp(r.end_week))
        spine.loc[between, "split"] = r.split_name
    n_out = spine["split"].isna().sum()
    rep.add("spine", "split", "week_outside_split", n_out, "drop_week" if n_out else "ok")
    spine = spine[spine["split"].notna()].sort_values("week_start").reset_index(drop=True)
    log.info("target = staging.%s.%s, %d weeks", tgt[0], tgt[1], len(spine))
    return spine, tgt


def _sim_price_check(stg, o: CleanOptions, rep: _Report):
    m = stg.get(o.media_table)
    if m is None:
        return
    s = [c for c in m.columns if c.lower() == "facebook_spend"]
    i = [c for c in m.columns if c.lower() == "facebook_impressions"]
    if s and i and m[i[0]].sum() > 0:
        cpm = m[s[0]].sum() / m[i[0]].sum() * 1000
        if cpm < 30:
            log.warning("simulated Facebook CPM is %.2f THB (USD-sized prices)", cpm)
            rep.add(o.media_table, "facebook_cpm", "sim_prices_usd_sized", 1, "warn_only", f"cpm={cpm:.2f}")


def _impossible(c: str, s: pd.Series) -> pd.Series:
    bad = pd.Series(False, index=s.index)
    signed = SIGNED_RX.search(c)
    if NONNEG_RX.search(c) and not signed:
        bad |= s < 0
    if SHARE_RX.search(c) and not signed:
        bad |= (s < 0) | (s > 1 + 1e-9)
    if PCT_RX.search(c) and not signed:
        bad |= (s < 0) | (s > 100 + 1e-9)
    if re.search(r"temperature|temp_", c):
        bad |= (s < -10) | (s > 50)
    if re.search(r"humidity", c):
        bad |= (s < 0) | (s > 100)
    return bad


def clean_table(name, df, keys, spine_weeks, o: CleanOptions, rep: _Report):
    d = df.copy()
    d["week_start"] = pd.to_datetime(d["week_start"])
    keys = [k for k in (keys or []) if k in d.columns]
    n_dup = d.duplicated().sum()
    if n_dup:
        d = d.drop_duplicates()
        rep.add(name, "*", "duplicate_rows", n_dup, "drop")
    n_kdup = d.duplicated(["week_start"] + keys).sum()
    if n_kdup:
        d = d.drop_duplicates(["week_start"] + keys, keep="last")
        rep.add(name, "*", "duplicate_keys", n_kdup, "keep_last")
    d = d[d["week_start"].isin(spine_weeks)]
    num = [
        c
        for c in d.columns
        if c not in ["week_start", "days_in_week_observed"] + keys
        and (pd.api.types.is_numeric_dtype(d[c]) or pd.api.types.is_bool_dtype(d[c]))
    ]
    d = d[["week_start"] + keys + num].copy()
    for c in num:
        d[c] = pd.to_numeric(d[c].astype("float64") if pd.api.types.is_bool_dtype(d[c]) else d[c], errors="coerce")
    for c in list(num):
        if re.search(r"(daylight|sunshine)_duration$", c):
            new = c.replace("_duration", "_hours")
            d[new] = d.pop(c) / 3600
            num[num.index(c)] = new
            rep.add(name, c, "unit_seconds_to_hours", d[new].notna().sum(), "convert", f"-> {new}")
    gm_ratio = "gross_margin_pct" in d and d["gross_margin_pct"].abs().max() <= 1.0
    for c in num:
        if (c in RATIO_PCT_COLS and d[c].abs().quantile(0.99) <= 1.0) or (c == "profit_margin_pct" and gm_ratio):
            d[c] = d[c] * 100
            rep.add(name, c, "unit_ratio_to_pct", d[c].notna().sum(), "x100", "every *_pct column is 0-100")
    for c in list(num):
        if re.search(r"usd", c, re.I):
            fx = d["week_start"].dt.year.map(FX_THB_PER_USD)
            new = re.sub(r"usd", "thb", c, flags=re.I)
            d[new] = d.pop(c) * fx
            num[num.index(c)] = new
            rep.add(name, c, "unit_usd_to_thb", d[new].notna().sum(), "convert", "yearly FX, FRED AEXTHUS")
    for c in num:
        s = d[c]
        bad = _impossible(c, s)
        if bad.any():
            d.loc[bad, c] = np.nan
            rep.add(name, c, "impossible_value", bad.sum(), "set_nan", f"e.g. {s[bad].head(3).round(4).tolist()}")
    short = safe_name(name[3:] if name.startswith("wk_") else name, 40)
    if keys:
        d["_k"] = d[keys].astype(str).agg("_".join, axis=1).map(lambda v: safe_name(v, 40))
        w = d.pivot_table(index="week_start", columns="_k", values=num, aggfunc="first", dropna=False)
        w.columns = [f"{short}__{c}__{k}" for c, k in w.columns]
    else:
        w = d.set_index("week_start")[num]
        w.columns = [f"{short}__{c}" for c in num]
    if w.shape[1] > o.max_wide_cols_per_table:
        rep.add(name, "*", "too_many_wide_columns", w.shape[1], "kept", f"> {o.max_wide_cols_per_table}")
    src = {col: (name, col.split("__")[1]) for col in w.columns}
    return w, src


def missing_and_prune(wide, split, protect, o: CleanOptions, rep: _Report):
    train = (split == "train").values
    out, flags = wide.copy(), {}
    for c in [c for c in wide.columns if c not in protect]:
        s = out[c]
        tbl = c.split("__")[0]
        if s.notna().sum() == 0:
            out = out.drop(columns=c)
            rep.add(tbl, c, "all_null", len(s), "drop_column")
            continue
        cov = s[train].notna().mean() if train.any() else 0.0
        if cov < o.min_train_coverage:
            out = out.drop(columns=c)
            rep.add(
                tbl, c, "low_train_coverage", int((~s[train].notna()).sum()), "drop_column", f"train coverage {cov:.0%}"
            )
            continue
        first = s.first_valid_index()
        lead = s.loc[:first].isna().sum() - 1 if first is not None else 0
        filled = s.ffill(limit=o.ffill_limit)
        imp = s.isna() & filled.notna()
        if imp.any():
            out[c] = filled
            flags[f"{c}__imputed"] = imp.astype("int8")
            rep.add(tbl, c, "ffill_gap", imp.sum(), "ffill", f"limit {o.ffill_limit} weeks, no backfill")
        left = out[c].isna().sum()
        if lead > 0:
            rep.add(tbl, c, "leading_null", lead, "keep_nan", "before the source starts; handled in transform")
        if left - max(lead, 0) > 0:
            rep.add(tbl, c, "gap_longer_than_limit", left - max(lead, 0), "keep_nan")
        if out.loc[train, c].nunique(dropna=True) <= 1:
            out = out.drop(columns=c)
            flags.pop(f"{c}__imputed", None)
            rep.add(tbl, c, "constant_in_train", len(s), "drop_column")
    cand = [c for c in out.columns if c not in protect]
    seen = {}
    for c in protect + cand:
        if c not in out or not pd.api.types.is_numeric_dtype(out[c]):
            continue
        key = pd.util.hash_pandas_object(out[c].round(6), index=False).sum()
        if key in seen and out[c].round(6).equals(out[seen[key]].round(6)):
            if c not in protect:
                out = out.drop(columns=c)
                flags.pop(f"{c}__imputed", None)
                rep.add(c.split("__")[0], c, "duplicate_of_column", len(out), "drop_column", f"= {seen[key]}")
        else:
            seen.setdefault(key, c)
    if flags:
        out = pd.concat([out, pd.DataFrame(flags, index=out.index)], axis=1)
    return out


def find_outliers(wide, cols, window: int = 13, z_max: float = 5.0) -> pd.DataFrame:
    rows = []
    for c in cols:
        s = wide[c]
        if s.nunique(dropna=True) <= 2:
            continue
        past = s.shift(1).rolling(window, min_periods=6)
        med = past.median()
        mad = past.apply(lambda x: np.nanmedian(np.abs(x - np.nanmedian(x))), raw=True)
        mad = mad.where(mad > 1e-12, np.nan).fillna((med.abs() * 0.01).where(med.abs() > 0))
        z = 0.6745 * (s - med) / mad
        hit = z.abs() > z_max
        for ts in s.index[hit.fillna(False).values]:
            rows.append(
                {
                    "column": c,
                    "week_start": ts,
                    "value": s[ts],
                    "trailing_median": med[ts],
                    "robust_z": round(float(z[ts]), 2),
                }
            )
    return pd.DataFrame(rows, columns=["column", "week_start", "value", "trailing_median", "robust_z"])


def _role(c, col, method, protect):
    if c == "y":
        return "target"
    if c in protect and c.startswith("spend_"):
        return "media"
    if c == "split":
        return "split"
    if c.endswith("__imputed"):
        return "missing_flag"
    if method in SIM_METHODS and not CONTROL_IN_SIM_RX.search(col):
        return "leakage_sim_outcome"
    if LEAK_RX.search(col) and method in SIM_METHODS:
        return "leakage_sim_outcome"
    return "control"


def clean(meta: dict, stg: dict[str, pd.DataFrame], options: CleanOptions | None = None) -> CleanResult:
    o = options or CleanOptions()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
        return _clean(meta, stg, o)


def _clean(meta, stg, o: CleanOptions) -> CleanResult:
    rep = _Report()
    _sim_price_check(stg, o, rep)
    spine, tgt = _spine(meta, stg, o, rep)
    weeks = set(spine["week_start"])
    st = meta["staging_table"].set_index("staging_table")
    src_meta = meta["source"].set_index("source_key")
    parts, colsrc = [], {}
    for t, df in stg.items():
        if t in o.skip_tables:
            continue
        keys = st.loc[t, "category_keys"] if t in st.index else []
        keys = list(keys) if isinstance(keys, (list, tuple, np.ndarray)) else []
        w, src = clean_table(t, df, keys, weeks, o, rep)
        parts.append(w)
        colsrc.update(src)
    wide = spine.set_index("week_start")
    X = pd.concat(parts, axis=1).reindex(wide.index) if parts else pd.DataFrame(index=wide.index)
    media_short = safe_name(o.media_table[3:], 40)
    X = X.drop(
        columns=[
            c
            for c in X.columns
            if c.startswith(media_short + "__")
            and (MEDIA_RX.match(c.split("__")[1]) or c.split("__")[1] in ("total_revenue",))
        ]
    )
    wide = pd.concat([wide, X], axis=1)
    protect = ["y", "split"] + [c for c in wide.columns if c.startswith("spend_")]
    wide = missing_and_prune(wide, wide["split"], protect, o, rep)
    train = wide["split"] == "train"
    rows = []
    for c in wide.columns:
        base = c[: -len("__imputed")] if c.endswith("__imputed") else c
        t, col = colsrc.get(base, ("spine", base))
        method = ""
        sk = st.loc[t, "source_table"] if t in st.index else None
        if sk is not None and sk in src_meta.index:
            method = str(src_meta.loc[sk, "method"])
        role = _role(c, col, method, protect)
        s = wide[c]
        rows.append(
            {
                "column": c,
                "role": role,
                "unit": "flag 0/1" if role == "missing_flag" else unit_of(col),
                "staging_table": t,
                "source_column": col,
                "source_method": method,
                "n_null": int(s.isna().sum()),
                "train_min": pd.to_numeric(s[train], errors="coerce").min() if c != "split" else None,
                "train_max": pd.to_numeric(s[train], errors="coerce").max() if c != "split" else None,
            }
        )
    cols_df = pd.DataFrame(rows)
    num_cols = cols_df.loc[cols_df["role"].isin(["target", "media", "control"]), "column"].tolist()
    outliers = find_outliers(wide, num_cols, o.outlier_window, o.outlier_z)
    report = pd.DataFrame(rep, columns=REPORT_COLUMNS)
    weekly = wide.reset_index().rename(columns={"index": "week_start"})
    log.info("clean: %d weeks x %d columns", *weekly.shape)
    return CleanResult(weekly, cols_df, report, outliers, tgt)
