from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd
import psycopg
from psycopg import sql

from mmo.warehouse.common import ident, log, query_df

NOTE_RX = re.compile(
    r"(note|source|url|assumption|missing|load_mode|active_events|description|comment|status|unit$|label)",
    re.I,
)
ID_RX = re.compile(
    r"^(year|year_be|month|month_num|day|dow|weekday|week|week_of_year|iso_week|iso_year|doy|quarter|"
    r"days_in_month|days_in_year|n_days|sim_days|.*_code|.*_id|id|.*_num)$",
    re.I,
)
SUM_RX = re.compile(r"(_sum$|precipitation|rain|snowfall|_hours$|sunshine_duration|daylight_duration)", re.I)
MEAN_RX = re.compile(
    r"(rate|ratio|share|pct|percent|ctr|cpc|cpm|cpa|cpv|cpl|cpi|roas|roi|aov|price|index|frequency|"
    r"temperature|temp_|humidity|pm2|pm10|_mean|mean_|median|avg|_per_|^per_|utilization|prob|wind|"
    r"pressure|cloud|dew|apparent|population|audience|n_stations|streak|discount|level|_7d$|"
    r"multiplier|position|score|weight|reach|units_per|elasticity|sov|_z$)",
    re.I,
)
KEY_CODE_RX = re.compile(r"^(.*_code|.*_id)$", re.I)
ASOF_RX = re.compile(r"(as_of|data_date|snapshot|anchor)", re.I)
TIME_GRAINS = ("daily", "hourly", "weekly", "monthly", "quarterly", "yearly")

_Y_SUM = (
    "ads_revenue",
    "baseline_revenue_sim",
    "total_revenue_sim",
    "baseline_revenue_calibrated",
    "total_revenue_calibrated",
)
_Y_MEAN = (
    "sim_noise_rel",
    "log_trend",
    "log_seasonality",
    "log_promo",
    "log_covid",
    "log_noise",
    "baseline_multiplier",
)


@dataclass
class StagingOptions:
    build_mart: bool = False
    target: tuple[str, str] = ("pysimmmulator_daily", "total_revenue")
    media_rx: str = r"_(spend|impressions|clicks)$"
    skip: dict[str, str] = field(
        default_factory=lambda: {
            "experiment_unit_daily": "lift-test unit data, used for calibration not as a weekly feature",
            "weather_hourly": "weather_daily already covers it",
            "weather_hourly_api": "raw duplicate of weather_hourly",
            "weather_daily_api": "raw duplicate of weather_daily",
        }
    )
    date_overrides: dict[str, tuple[str, str, str]] = field(
        default_factory=lambda: {
            "planned_budget_monthly": ("month", "%Y-%m", "monthly"),
            "share_of_voice_yearly": ("year", "%Y", "yearly"),
        }
    )
    agg_overrides: dict[tuple[str, str], str] = field(
        default_factory=lambda: {
            **{("y_calibrated_daily", c): "sum" for c in _Y_SUM},
            **{("y_calibrated_daily", c): "mean" for c in _Y_MEAN},
        }
    )
    max_key_cardinality: int = 100
    wide_max_cols: int = 900
    mart_full_weeks_only: bool = True


def _pg_type(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s.dtype):
        return "boolean"
    if pd.api.types.is_integer_dtype(s.dtype):
        return "bigint"
    if pd.api.types.is_float_dtype(s.dtype):
        return "double precision"
    if pd.api.types.is_datetime64_any_dtype(s.dtype):
        return "date"
    return "text"


def write_table(conn, schema, table, df, pk=None, comment=None) -> None:
    d = df.copy()
    types = {c: _pg_type(d[c]) for c in d.columns}
    for c, t in types.items():
        if t == "date":
            d[c] = pd.to_datetime(d[c]).dt.strftime("%Y-%m-%d")
    defs = [sql.SQL("{} {}").format(sql.Identifier(c), sql.SQL(t)) for c, t in types.items()]
    if pk:
        defs.append(sql.SQL("primary key ({})").format(sql.SQL(", ").join(map(sql.Identifier, pk))))
    tid = sql.SQL("{}.{}").format(sql.Identifier(schema), sql.Identifier(table))
    with conn.cursor() as cur:
        cur.execute(sql.SQL("drop table if exists {} cascade").format(tid))
        cur.execute(sql.SQL("create table {} ({})").format(tid, sql.SQL(", ").join(defs)))
        cur.execute(sql.SQL("alter table {} enable row level security").format(tid))
        if comment:
            cur.execute(sql.SQL("comment on table {} is {}").format(tid, sql.Literal(comment)))
        stmt = sql.SQL("copy {} ({}) from stdin with (format csv, null '\\N')").format(
            tid, sql.SQL(", ").join(map(sql.Identifier, d.columns))
        )
        with cur.copy(stmt) as cp:
            for i in range(0, len(d), 50_000):
                cp.write(d.iloc[i : i + 50_000].to_csv(index=False, header=False, na_rep="\\N"))


def read_raw(conn, table: str, append_mode: bool) -> pd.DataFrame:
    query = sql.SQL("select * from raw.{}").format(sql.Identifier(table))
    if append_mode:
        query += sql.SQL(" where _load_id = (select max(_load_id) from raw.{})").format(sql.Identifier(table))
    df = query_df(conn, query + sql.SQL(" order by _row_num"))
    return df.drop(columns=[c for c in df.columns if c.startswith("_")])


def is_flag(s: pd.Series) -> bool:
    if pd.api.types.is_bool_dtype(s.dtype):
        return True
    v = pd.to_numeric(s, errors="coerce").dropna()
    return len(v) > 0 and set(np.unique(v)).issubset({0, 1})


def choose_keys(df: pd.DataFrame, date_col: str, max_cardinality: int = 100) -> list[str]:
    if not df.duplicated([date_col]).any():
        return []
    cands = []
    for c in df.columns:
        if c == date_col:
            continue
        s = df[c]
        nun = s.nunique(dropna=True)
        if nun <= 1 or nun > max_cardinality:
            continue
        is_text = not pd.api.types.is_numeric_dtype(s.dtype) and not pd.api.types.is_datetime64_any_dtype(s.dtype)
        if is_text and not NOTE_RX.search(c):
            cands.append((0, nun, c))
        elif pd.api.types.is_integer_dtype(s.dtype) and KEY_CODE_RX.match(c):
            cands.append((1, nun, c))
    names = [c for _, _, c in sorted(cands)][:12]
    for k in (1, 2, 3):
        for combo in combinations(names, k):
            if not df.duplicated([date_col, *combo]).any():
                return list(combo)
    return names[:3]


def column_rules(df, raw_table, date_col, keys, asof, weekly_src, agg_overrides) -> dict[str, tuple[str, str]]:
    rules = {}
    for c in df.columns:
        if c == date_col or c in keys:
            continue
        s = df[c]
        override = agg_overrides.get((raw_table, c))
        if override:
            rules[c] = (override, "agg_overrides")
        elif not (pd.api.types.is_numeric_dtype(s.dtype) or pd.api.types.is_bool_dtype(s.dtype)):
            rules[c] = ("drop", "text or note, not numeric")
        elif ID_RX.match(c):
            rules[c] = ("drop", "id or calendar column")
        elif s.notna().sum() == 0:
            rules[c] = ("drop", "all null")
        elif is_flag(s):
            if weekly_src:
                rules[c] = ("max", "0/1 flag: set if any day in the week")
            else:
                rules[c] = ("flag", "0/1 flag: max + number of days")
        elif asof:
            rules[c] = ("mean", "as-of level: latest known value")
        elif SUM_RX.search(c):
            rules[c] = ("sum", "accumulating quantity (column name)")
        elif MEAN_RX.search(c):
            rules[c] = ("mean", "rate, price or level (column name)")
        else:
            rules[c] = ("sum", "numeric default: accumulating quantity")
    return rules


def expand_to_daily(df, date_col, keys, rules) -> pd.DataFrame:
    out = []
    groups = df.groupby(keys, dropna=False, sort=False) if keys else [((), df)]
    for _, g in groups:
        g = g.sort_values(date_col).drop_duplicates(date_col, keep="last")
        dates = pd.to_datetime(g[date_col]).dt.normalize()
        step = dates.diff().dt.days.median() if len(dates) > 1 else 30
        last_len = pd.Timedelta(days=int(step if pd.notna(step) else 30))
        nxt = dates.shift(-1).fillna(dates.iloc[-1] + last_len)
        lens = (nxt - dates).dt.days.clip(lower=1).astype(int)
        rep = g.loc[g.index.repeat(lens.values)].copy()
        offs = np.concatenate([np.arange(n) for n in lens.values])
        rep[date_col] = np.repeat(dates.values, lens.values) + pd.to_timedelta(offs, unit="D")
        span = np.repeat(lens.values, lens.values)
        for c, (agg, _) in rules.items():
            if agg == "sum":
                rep[c] = pd.to_numeric(rep[c], errors="coerce") / span
        out.append(rep)
    return pd.concat(out, ignore_index=True)


def to_weekly(daily, date_col, keys, rules, weekly_src):
    d = daily.copy()
    d["_day"] = pd.to_datetime(d[date_col]).dt.normalize()
    d["week_start"] = d["_day"] - pd.to_timedelta(d["_day"].dt.day_of_week, unit="D")
    gb = d.groupby(["week_start", *keys], dropna=False, sort=True)
    parts = {"days_in_week_observed": gb["_day"].nunique() if not weekly_src else gb["_day"].size() * 0 + 7}
    meta = {}
    for c, (agg, why) in rules.items():
        if agg == "drop":
            continue
        col = d[c].astype("float64") if pd.api.types.is_bool_dtype(d[c].dtype) else d[c]
        v = pd.to_numeric(col, errors="coerce")
        g = v.groupby([d[k] for k in ["week_start", *keys]], dropna=False, sort=True)
        if agg == "flag":
            parts[c] = g.max()
            meta[c] = ("max", c, why)
            parts[f"{c}__days"] = g.sum(min_count=1)
            meta[f"{c}__days"] = ("days", c, why)
        elif agg == "sum":
            parts[c] = g.sum(min_count=1)
            meta[c] = ("sum", c, why)
        elif agg == "mean":
            parts[c] = g.mean()
            meta[c] = ("mean", c, why)
        elif agg == "max":
            parts[c] = g.max()
            meta[c] = ("max", c, why)
    w = pd.DataFrame(parts).reset_index()
    w.columns = [str(c) for c in w.columns]
    return w, meta


INSERT_STAGING_COLUMN = """
insert into meta.staging_column (staging_table, column_name, source_table, source_column, agg, rule_reason, build_id)
values (%s, %s, %s, %s, %s, %s, %s)
"""


def _stage_one(conn, source_key, stg, grain, date_orig, colmap, append_mode, build_id, options: StagingOptions):
    ovr = options.date_overrides.get(source_key)
    df = read_raw(conn, source_key, append_mode)
    dcol = colmap.get((source_key, date_orig), ident(date_orig))
    if ovr:
        df[dcol] = pd.to_datetime(df[dcol].astype(str), format=ovr[1], errors="coerce")
    df[dcol] = pd.to_datetime(df[dcol], errors="coerce")
    if getattr(df[dcol].dt, "tz", None) is not None:
        df[dcol] = df[dcol].dt.tz_convert("Asia/Bangkok").dt.tz_localize(None)
    df = df[df[dcol].notna()]
    if grain == "hourly":
        df[dcol] = df[dcol].dt.normalize()
        keys = choose_keys(df.drop_duplicates(), dcol, options.max_key_cardinality)
    else:
        keys = choose_keys(df, dcol, options.max_key_cardinality)
    weekly_src = grain == "weekly"
    asof = bool(ASOF_RX.search(date_orig))
    rules = column_rules(df, source_key, dcol, keys, asof, weekly_src, options.agg_overrides)
    if grain in ("monthly", "quarterly", "yearly"):
        df = expand_to_daily(df, dcol, keys, rules)
    w, cmeta = to_weekly(df, dcol, keys, rules, weekly_src)
    comment = f"weekly from raw.{source_key} (grain {grain}{', as-of' if asof else ''}); keys: {keys}"
    write_table(conn, "staging", stg, w, pk=["week_start", *keys], comment=comment)
    t = source_key
    rows = [(stg, k, t, k, "key", "category key", build_id) for k in keys]
    rows += [(stg, c, t, srcc, agg, why, build_id) for c, (agg, srcc, why) in cmeta.items()]
    rows += [(stg, f"(dropped) {c}", t, c, "drop", why, build_id) for c, (agg, why) in rules.items() if agg == "drop"]
    with conn.cursor() as cur:
        cur.executemany(INSERT_STAGING_COLUMN, rows)
    conn.commit()
    return w, keys


def build_staging(conn, build_id: int, append_mode: bool, options: StagingOptions) -> tuple[list[str], int]:
    src = query_df(
        conn, "select source_key, grain, date_col, is_synthetic, method from meta.source order by source_key"
    )
    rawcols = query_df(conn, "select source_key, column_name, original_name from meta.raw_column")
    colmap = {(r.source_key, r.original_name): r.column_name for r in rawcols.itertuples()}
    built, n_fail = [], 0
    with conn.cursor() as cur:
        cur.execute("delete from meta.staging_column")
        cur.execute("delete from meta.staging_table")
    conn.commit()
    for s in src.itertuples():
        t = s.source_key
        stg = ident(f"wk_{t}")
        grain = s.grain
        status, reason, keys, n_rows, wk = "skipped", None, [], None, (None, None)
        try:
            exists = query_df(conn, "select to_regclass(%s) is not null as ok", (f"raw.{t}",)).ok[0]
            if not exists:
                reason = "no table in raw"
            elif t in options.skip:
                reason = options.skip[t]
            else:
                date_orig = s.date_col
                ovr = options.date_overrides.get(t)
                if ovr:
                    date_orig, grain = ovr[0], ovr[2]
                if grain not in TIME_GRAINS or not date_orig:
                    reason = f"grain = {grain}: benchmark, undated or irregular table, not a weekly series"
                else:
                    w, keys = _stage_one(conn, t, stg, grain, date_orig, colmap, append_mode, build_id, options)
                    status, n_rows = "built", len(w)
                    wk = (w["week_start"].min().date(), w["week_start"].max().date())
                    built.append(stg)
        except Exception as e:
            conn.rollback()
            status, reason, n_fail = "failed", f"{type(e).__name__}: {e}"[:1000], n_fail + 1
        with conn.cursor() as cur:
            cur.execute(
                """insert into meta.staging_table (staging_table, source_table, source_grain, status, reason,
                       category_keys, n_rows, week_min, week_max, is_synthetic, build_id)
                   values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                (
                    stg,
                    t,
                    grain,
                    status,
                    reason,
                    keys,
                    n_rows,
                    wk[0],
                    wk[1],
                    None if pd.isna(s.is_synthetic) else bool(s.is_synthetic),
                    build_id,
                ),
            )
        conn.commit()
        log.info("%-7s staging.%s rows=%s keys=%s %s", status, stg, n_rows, keys, reason or "")
    return built, n_fail


def _week_split(conn, spine: pd.DatetimeIndex) -> pd.Series:
    splits = query_df(conn, "select split_name, start_week, end_week from meta.split_config")
    split = pd.Series(pd.NA, index=spine, dtype="object")
    for r in splits.itertuples():
        split[(spine >= pd.Timestamp(r.start_week)) & (spine <= pd.Timestamp(r.end_week))] = r.split_name
    return split


def _collect_features(conn, tables, cmeta, spine, tgt_stg, options: StagingOptions):
    feats, fmeta = {}, []
    for tb in tables.itertuples():
        keys = list(tb.category_keys or [])
        w = query_df(conn, sql.SQL("select * from staging.{}").format(sql.Identifier(tb.staging_table)))
        w["week_start"] = pd.to_datetime(w["week_start"])
        cm = cmeta[cmeta.staging_table == tb.staging_table].set_index("column_name")
        value_cols = [c for c in w.columns if c in cm.index]
        if keys:
            w["_cat"] = (
                w[keys]
                .astype(str)
                .agg(lambda r, keys=keys: ",".join(f"{k}={v}" for k, v in zip(keys, r, strict=True)), axis=1)
            )
            groups = w.groupby("_cat", sort=True)
        else:
            groups = [(None, w)]
        for cat, g in groups:
            g = g.set_index("week_start")
            for c in value_cols:
                name = f"{tb.staging_table}.{c}" + (f"[{cat}]" if cat else "")
                ser = pd.to_numeric(g[c], errors="coerce").astype("float64").reindex(spine)
                if tb.staging_table == tgt_stg and c == options.target[1] and not cat:
                    role = "target"
                elif tb.staging_table == tgt_stg and re.search(options.media_rx, c) and not cat:
                    role = "media"
                else:
                    role = "feature"
                feats[name] = ser
                fmeta.append(
                    {
                        "feature": name,
                        "staging_table": tb.staging_table,
                        "source_table": tb.source_table,
                        "source_column": cm.loc[c, "source_column"],
                        "agg": cm.loc[c, "agg"],
                        "category": cat,
                        "is_synthetic": None if pd.isna(tb.is_synthetic) else bool(tb.is_synthetic),
                        "method": tb.method,
                        "role": role,
                    }
                )
    fm = pd.DataFrame(fmeta)
    fm["feature_id"] = np.arange(1, len(fm) + 1)
    return pd.DataFrame(feats, index=spine), fm


def _wide_names(fm: pd.DataFrame, max_cols: int) -> tuple[dict[str, str], int]:
    order = {"target": 0, "media": 1, "feature": 2}
    fm["_o1"] = fm["role"].map(order)
    fm["_o2"] = fm["is_synthetic"].map({False: 0, True: 1}).fillna(2)
    pick = fm[fm["usable"]].sort_values(["_o1", "_o2", "feature"]).head(max_cols - 3)
    used, names = {"week_start", "split", "target_revenue"}, {}
    for f, role in zip(pick["feature"], pick["role"], strict=True):
        if role == "target":
            names[f] = "target_revenue"
            continue
        base = f.split(".", 1)[1] if role == "media" else f.replace("wk_", "", 1)
        n = ident(base)
        if n in used:
            n = ident(base + "_" + hashlib.md5(f.encode()).hexdigest()[:6])
        used.add(n)
        names[f] = n
    return names, int(fm["usable"].sum() - len(pick))


def build_mart(conn, build_id: int, options: StagingOptions) -> int:
    tgt_stg = ident(f"wk_{options.target[0]}")
    tables = query_df(
        conn,
        """select st.staging_table, st.source_table, st.category_keys, st.is_synthetic, s.method
           from meta.staging_table st left join meta.source s on s.source_key = st.source_table
           where st.status = 'built' order by st.staging_table""",
    )
    if tgt_stg not in set(tables.staging_table):
        raise RuntimeError(f"staging.{tgt_stg} (target) not found; check that raw.{options.target[0]} was loaded")
    cmeta = query_df(
        conn,
        "select staging_table, column_name, source_column, agg from meta.staging_column "
        "where agg not in ('key','drop')",
    )
    tgt = query_df(
        conn,
        sql.SQL("select week_start, days_in_week_observed as n_days, {} as y from staging.{}").format(
            sql.Identifier(options.target[1]), sql.Identifier(tgt_stg)
        ),
    )
    tgt["week_start"] = pd.to_datetime(tgt["week_start"])
    if options.mart_full_weeks_only:
        tgt = tgt[tgt["n_days"] == 7]
    spine = pd.DatetimeIndex(sorted(tgt["week_start"]))
    split = _week_split(conn, spine)
    is_train = (split == "train").to_numpy()

    X, fm = _collect_features(conn, tables, cmeta, spine, tgt_stg, options)

    long = X.rename_axis("week_start").reset_index().melt(id_vars="week_start", var_name="feature", value_name="value")
    long = long[long["value"].notna()]
    long["feature_id"] = long["feature"].map(dict(zip(fm["feature"], fm["feature_id"], strict=True)))
    long = long[["feature_id", "week_start", "value"]]
    with conn.cursor() as cur:
        cur.execute("truncate mart.feature_weekly")
        with cur.copy("copy mart.feature_weekly (feature_id, week_start, value) from stdin with (format csv)") as cp:
            for i in range(0, len(long), 100_000):
                part = long.iloc[i : i + 100_000].copy()
                part["week_start"] = part["week_start"].dt.strftime("%Y-%m-%d")
                cp.write(part.to_csv(index=False, header=False))
    conn.commit()

    Xtr = X[is_train]
    usable = Xtr.notna().any() & (Xtr.nunique(dropna=True) > 1)
    fm["usable"] = fm["feature"].map(usable).fillna(False) | fm["role"].isin(["target", "media"])
    wide_names, n_cut = _wide_names(fm, options.wide_max_cols)
    fm["wide_column"] = fm["feature"].map(wide_names)
    wide = pd.DataFrame({"week_start": spine, "split": split.values})
    for f, n in wide_names.items():
        wide[n] = X[f].values
    fixed = ("week_start", "split", "target_revenue")
    wide = wide[list(fixed) + [c for c in wide.columns if c not in fixed]]
    write_table(
        conn,
        "mart",
        "mmm_weekly",
        wide,
        pk=["week_start"],
        comment="MMM weekly dataset (target_revenue = weekly sum of pysimmmulator total_revenue). "
        "No scaling/imputation: fit transforms on split='train' only. Column origin: meta.mart_feature",
    )
    with conn.cursor() as cur:
        for nm in ("train", "valid", "test"):
            cur.execute(
                sql.SQL("create or replace view mart.{} as select * from mart.mmm_weekly where split = {}").format(
                    sql.Identifier(f"v_mmm_{nm}"), sql.Literal(nm)
                )
            )
        cur.execute("delete from meta.mart_feature")
        cur.executemany(
            """insert into meta.mart_feature (feature_id, feature, wide_column, staging_table, source_table,
                   source_column, agg, category, is_synthetic, method, role, build_id)
               values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            [
                (
                    int(r.feature_id),
                    r.feature,
                    r.wide_column if isinstance(r.wide_column, str) else None,
                    r.staging_table,
                    r.source_table,
                    r.source_column,
                    r.agg,
                    r.category,
                    None if pd.isna(r.is_synthetic) else bool(r.is_synthetic),
                    r.method if isinstance(r.method, str) else None,
                    r.role,
                    build_id,
                )
                for r in fm.itertuples()
            ],
        )
    conn.commit()
    log.info(
        "mart.feature_weekly: %d features, %d rows | mart.mmm_weekly: %d weeks x %d columns (%s .. %s)",
        len(fm),
        len(long),
        len(wide),
        wide.shape[1],
        spine.min().date(),
        spine.max().date(),
    )
    log.info(
        "not in wide table: %d constant/empty in train, %d over the %d-column cap",
        int((~fm["usable"]).sum()),
        max(n_cut, 0),
        options.wide_max_cols,
    )
    return len(wide)


def build(conn: psycopg.Connection, options: StagingOptions | None = None) -> dict[str, str]:
    options = options or StagingOptions()
    lr = query_df(
        conn,
        "select load_id, raw_mode from meta.load_run where status in ('success','partial') "
        "order by load_id desc limit 1",
    )
    if lr.empty:
        raise RuntimeError("no successful raw load yet: run load_raw first")
    load_id, append_mode = int(lr.load_id[0]), lr.raw_mode[0] == "append"
    layers = ("staging", "mart") if options.build_mart else ("staging",)
    result = {}
    for layer in layers:
        bid = conn.execute(
            "insert into meta.build_run (layer, source_load_id) values (%s, %s) returning build_id",
            (layer, load_id),
        ).fetchone()[0]
        conn.commit()
        log.info("=== %s (build_id=%s, from load_id=%s) ===", layer, bid, load_id)
        try:
            if layer == "staging":
                built, n_fail = build_staging(conn, bid, append_mode, options)
                status, n, note = ("success" if n_fail == 0 else "partial"), len(built), None
            else:
                n = build_mart(conn, bid, options)
                n_fail, status, note = 0, "success", f"weeks={n}"
        except Exception as e:
            conn.rollback()
            status, n, n_fail, note = "failed", 0, 1, f"{type(e).__name__}: {e}"[:1000]
            log.error("%s failed: %s", layer, note)
        conn.execute(
            """update meta.build_run set finished_at = now(), status = %s, n_tables = %s, n_failed = %s,
               notes = %s where build_id = %s""",
            (status, n, n_fail, note, bid),
        )
        conn.commit()
        result[layer] = status
        if status == "failed":
            break
    return result
