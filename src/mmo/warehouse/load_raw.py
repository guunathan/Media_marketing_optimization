from __future__ import annotations

import datetime as dt
import glob
import hashlib
import json
import mimetypes
import os
import platform
import re
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd
import psycopg
from psycopg import sql

from mmo.config import get_secret
from mmo.db import migrate
from mmo.warehouse.common import ident, log

RAW_TABLE_RENAME = {
    "df": "pysimmmulator_daily",
    "hol_df": "holidays_th",
    "hol_daily": "holidays_th_daily",
    "daily_raw": "weather_daily_api",
    "hourly_raw": "weather_hourly_api",
    "daily": "weather_daily",
    "hourly": "weather_hourly",
}
META_TABLES = {
    "data_catalog_df": "data_catalog_snapshot",
    "anomaly_flags_df": "anomaly_flag",
    "anomaly_summary_df": "anomaly_summary",
}
SYSTEM_COLS = ["_load_id", "_row_num", "_extracted_at", "_is_synthetic"]
KAGGLE_VAR = re.compile(r"(ds\d+)\[(.+)\]")
PG_TYPE_NAMES = {
    "double precision": "double precision",
    "bigint": "bigint",
    "numeric": "numeric",
    "boolean": "boolean",
    "date": "date",
    "timestamp": "timestamp without time zone",
    "timestamptz": "timestamp with time zone",
    "interval": "interval",
    "jsonb": "jsonb",
    "text": "text",
}


@dataclass
class LoadOptions:
    raw_mode: str = "replace"
    load_unregistered: bool = False
    skip_tables: set[str] = field(default_factory=set)
    only_tables: set[str] | None = None
    db_size_budget_mb: float = 450
    copy_chunk_rows: int = 50_000
    upload_files: bool = True
    storage_bucket: str = "raw-files"
    storage_max_mb: float = 50
    storage_patterns: list[str] = field(
        default_factory=lambda: [
            "/content/raw_files/**/*",
            "/content/sec_cache/**/*",
            "/content/**/*.xls",
            "/content/**/*.xlsx",
            "/content/**/*.pdf",
            os.path.expanduser("~/.cache/kagglehub/datasets/**/*"),
        ]
    )
    storage_source_hints: list[tuple[str, str]] = field(
        default_factory=lambda: [
            (r"P09\.xls", "fuel_price_monthly"),
            (r"sec_cache", "pysimmmulator_daily"),
            (r"(?i)daat|kantar", "daat_digital_spend"),
            (r"(?i)stat_c\d+", "province_population"),
            (r"kagglehub/datasets/([^/]+)/", r"kaggle_\1"),
        ]
    )

    def __post_init__(self) -> None:
        if self.raw_mode not in ("replace", "append"):
            raise ValueError("raw_mode must be 'replace' or 'append'")


def raw_table_name(var: str, data_source: Any = None) -> str:
    m = KAGGLE_VAR.fullmatch(var)
    if m:
        owner = None
        if isinstance(data_source, str):
            mm = re.search(r"Kaggle\s+([^/\s]+)/", data_source)
            owner = mm.group(1) if mm else None
        stem = os.path.splitext(os.path.basename(m.group(2)))[0]
        return ident(f"kaggle_{owner or m.group(1)}__{stem}")
    if var in RAW_TABLE_RENAME:
        return RAW_TABLE_RENAME[var]
    return ident(re.sub(r"_df$", "", var))


def lookup_frame(namespace: Mapping[str, Any], var: str) -> pd.DataFrame | None:
    m = KAGGLE_VAR.fullmatch(var)
    if m:
        d = namespace.get(m.group(1))
        return d.get(m.group(2)) if isinstance(d, dict) else None
    v = namespace.get(var)
    return v if isinstance(v, pd.DataFrame) else None


def _nz(v):
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, pd.Timestamp):
        return v.to_pydatetime()
    return v


def build_worklist(namespace: Mapping[str, Any], options: LoadOptions) -> list[dict]:
    cat = namespace.get("data_catalog_df")
    if not isinstance(cat, pd.DataFrame) or cat.empty:
        raise RuntimeError("data_catalog_df not found: run the data catalog step first")
    wanted = options.only_tables
    items = []
    for r in cat.to_dict("records"):
        var = r["table_name"]
        reg = bool(_nz(r.get("registered")) or 0)
        if var in META_TABLES or (not reg and not options.load_unregistered):
            continue
        if var in options.skip_tables or (wanted is not None and var not in wanted):
            continue
        syn = _nz(r.get("is_synthetic"))
        items.append(
            {
                "var": var,
                "schema": "raw",
                "table": raw_table_name(var, r.get("data_source")),
                "source": {
                    "notebook_var": var,
                    "notebook_section": _nz(r.get("notebook_section")),
                    "data_source": _nz(r.get("data_source")),
                    "source_url": _nz(r.get("source_url")),
                    "method": _nz(r.get("method")),
                    "api_version": _nz(r.get("api_version")),
                    "is_synthetic": None if syn is None else bool(syn),
                    "grain": _nz(r.get("grain")),
                    "date_col": _nz(r.get("date_col")),
                    "extracted_at": _nz(r.get("extracted_at")),
                    "extracted_at_basis": _nz(r.get("extracted_at_basis")),
                    "registered": reg,
                },
            }
        )
    for var, tname in META_TABLES.items():
        if (
            isinstance(namespace.get(var), pd.DataFrame)
            and var not in options.skip_tables
            and (wanted is None or var in wanted)
        ):
            items.append({"var": var, "schema": "meta", "table": tname, "source": None})
    seen: dict[tuple[str, str], str] = {}
    for it in items:
        key = (it["schema"], it["table"])
        if key in seen:
            raise RuntimeError(f"table name clash: {seen[key]} and {it['var']} -> {key}; add to RAW_TABLE_RENAME")
        seen[key] = it["var"]
    return items


def _is_midnight(s: pd.Series) -> bool:
    v = s.dropna()
    return len(v) > 0 and bool((v == v.dt.normalize()).all())


def _object_kind(s: pd.Series) -> str:
    v = s.dropna()
    if v.empty:
        return "text"
    sample = v.iloc[: min(len(v), 2000)]
    types = {type(x) for x in sample}
    if types <= {str}:
        return "text"
    if types <= {dict, list}:
        return "jsonb"
    if all(issubclass(t, pd.Timestamp) for t in types):
        return "timestamp"
    if all(t is dt.date for t in types):
        return "date"
    if all(issubclass(t, (bool, np.bool_)) for t in types):
        return "boolean"
    return "text"


def _text_or_none(x):
    if x is None or isinstance(x, str) or (isinstance(x, float) and np.isnan(x)):
        return x
    return str(x)


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, str, str]]]:
    d = df.copy()
    if not isinstance(d.index, pd.RangeIndex) or d.index.name is not None:
        d = d.reset_index()
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = ["__".join(map(str, c)) for c in d.columns]
    cols, used, out = [], set(SYSTEM_COLS), {}
    for i, orig in enumerate(d.columns):
        name = ident(orig)
        if name.startswith("_"):
            name = "src" + name
        base, k = name, 2
        while name in used:
            name = f"{base[:58]}_{k}"
            k += 1
        used.add(name)
        s = d.iloc[:, i]
        dtype = s.dtype
        if pd.api.types.is_bool_dtype(dtype):
            t = "boolean"
        elif pd.api.types.is_integer_dtype(dtype):
            t = "numeric" if str(dtype).lower().startswith("uint64") else "bigint"
        elif pd.api.types.is_float_dtype(dtype):
            t = "double precision"
        elif isinstance(dtype, pd.DatetimeTZDtype):
            t = "timestamptz"
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            t = "date" if _is_midnight(s) else "timestamp"
        elif pd.api.types.is_timedelta64_dtype(dtype):
            t = "interval"
        elif isinstance(dtype, (pd.CategoricalDtype, pd.PeriodDtype)):
            t = "text"
            s = s.astype("string")
        elif pd.api.types.is_string_dtype(dtype) and not pd.api.types.is_object_dtype(dtype):
            t = "text"
        else:
            t = _object_kind(s)
            if t == "jsonb":
                s = s.map(lambda x: None if x is None else json.dumps(x, ensure_ascii=False, default=str))
            elif t == "timestamp":
                s = pd.to_datetime(s)
                t = "date" if _is_midnight(s) else "timestamp"
            elif t == "text":
                s = s.map(_text_or_none)
        if t == "date":
            s = s.dt.strftime("%Y-%m-%d")
        elif t == "interval":
            s = s.map(lambda x: None if pd.isna(x) else f"{x.total_seconds()} seconds")
        out[name] = s
        cols.append((name, str(orig), t))
    return pd.DataFrame(out), cols


def fingerprint(frame: pd.DataFrame, cols: list[tuple[str, str, str]]) -> dict:
    fp = {}
    for name, _, t in cols:
        s = frame[name]
        e: dict[str, Any] = {"nulls": int(s.isna().sum())}
        if t in ("bigint", "double precision", "numeric"):
            v = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)
            has = v.notna().any()
            e.update(
                sum=float(v.sum()) if has else None,
                min=float(v.min()) if has else None,
                max=float(v.max()) if has else None,
            )
        elif t == "boolean":
            e["n_true"] = int(s.fillna(False).astype(bool).sum())
        elif t in ("date", "timestamp", "timestamptz"):
            v = s.dropna()
            e.update(min=str(v.min()) if len(v) else None, max=str(v.max()) if len(v) else None)
        fp[name] = e
    return fp


def _date_range(frame, cols, preferred):
    order = [c for c, o, t in cols if o == preferred] + [
        c for c, o, t in cols if t in ("date", "timestamp", "timestamptz")
    ]
    for c in order:
        v = pd.to_datetime(frame[c], errors="coerce", utc=False).dropna()
        if len(v):
            if getattr(v.dt, "tz", None) is not None:
                v = v.dt.tz_convert(None)
            return v.min().to_pydatetime(), v.max().to_pydatetime()
    return None, None


def est_mb(frame: pd.DataFrame) -> float:
    n = min(len(frame), 5000)
    if n == 0:
        return 0.0
    sample = frame.iloc[:n].to_csv(index=False, header=False).encode()
    per_row = len(sample) / n + 40
    return per_row * len(frame) * 1.15 / 2**20


def _schema_hash(cols) -> str:
    return hashlib.md5(json.dumps([(c, t) for c, _, t in cols]).encode()).hexdigest()


def _existing_cols(cur, schema, table):
    cur.execute(
        """select column_name, data_type from information_schema.columns
           where table_schema = %s and table_name = %s and column_name not like '\\_%%'
           order by ordinal_position""",
        (schema, table),
    )
    return cur.fetchall()


def _table_ident(schema: str, table: str) -> sql.Composed:
    return sql.SQL("{}.{}").format(sql.Identifier(schema), sql.Identifier(table))


def _create_table(cur, schema, table, cols, comment):
    defs = [
        sql.SQL("{} bigint not null").format(sql.Identifier("_load_id")),
        sql.SQL("{} int not null").format(sql.Identifier("_row_num")),
        sql.SQL("{} timestamptz").format(sql.Identifier("_extracted_at")),
        sql.SQL("{} boolean").format(sql.Identifier("_is_synthetic")),
    ]
    defs += [sql.SQL("{} {}").format(sql.Identifier(c), sql.SQL(t)) for c, _, t in cols]
    tid = _table_ident(schema, table)
    cur.execute(sql.SQL("create table {} ({})").format(tid, sql.SQL(", ").join(defs)))
    cur.execute(sql.SQL("alter table {} enable row level security").format(tid))
    cur.execute(sql.SQL("create index on {} ({})").format(tid, sql.Identifier("_load_id")))
    if comment:
        cur.execute(sql.SQL("comment on table {} is {}").format(tid, sql.Literal(comment)))


def _copy(cur, schema, table, frame, cols, load_id, extracted_at, is_syn, chunk_rows):
    names = SYSTEM_COLS + [c for c, _, _ in cols]
    stmt = sql.SQL("copy {} ({}) from stdin with (format csv, null '\\N')").format(
        _table_ident(schema, table), sql.SQL(", ").join(map(sql.Identifier, names))
    )
    ext = "" if extracted_at is None else pd.Timestamp(extracted_at).isoformat()
    syn = "" if is_syn is None else str(bool(is_syn)).lower()
    with cur.copy(stmt) as cp:
        for start in range(0, len(frame), chunk_rows):
            chunk = frame.iloc[start : start + chunk_rows].copy()
            sysdf = pd.DataFrame(
                {
                    "_load_id": load_id,
                    "_row_num": np.arange(start, start + len(chunk)),
                    "_extracted_at": ext or None,
                    "_is_synthetic": syn or None,
                },
                index=chunk.index,
            )
            buf = pd.concat([sysdf, chunk], axis=1).to_csv(
                index=False, header=False, na_rep="\\N", date_format="%Y-%m-%d %H:%M:%S.%f"
            )
            cp.write(buf)
    return len(frame)


UPSERT_SOURCE = """
insert into meta.source (source_key, notebook_var, notebook_section, data_source, source_url, method,
    api_version, is_synthetic, grain, date_col, extracted_at, extracted_at_basis, registered, updated_at)
values (%(k)s, %(notebook_var)s, %(notebook_section)s, %(data_source)s, %(source_url)s, %(method)s,
    %(api_version)s, %(is_synthetic)s, %(grain)s, %(date_col)s, %(extracted_at)s, %(extracted_at_basis)s,
    %(registered)s, now())
on conflict (source_key) do update set
    notebook_var = excluded.notebook_var, notebook_section = excluded.notebook_section,
    data_source = excluded.data_source, source_url = excluded.source_url, method = excluded.method,
    api_version = excluded.api_version, is_synthetic = excluded.is_synthetic, grain = excluded.grain,
    date_col = excluded.date_col, extracted_at = excluded.extracted_at,
    extracted_at_basis = excluded.extracted_at_basis, registered = excluded.registered, updated_at = now()
"""

UPSERT_RAW_COLUMN = """
insert into meta.raw_column (source_key, column_name, original_name, pg_type, ordinal, first_load_id, last_load_id)
values (%s, %s, %s, %s, %s, %s, %s)
on conflict (source_key, column_name) do update set original_name = excluded.original_name,
    pg_type = excluded.pg_type, ordinal = excluded.ordinal, last_load_id = excluded.last_load_id
"""


def load_one(conn, namespace, it, load_id, options: LoadOptions) -> dict:
    t0 = time.time()
    df = lookup_frame(namespace, it["var"])
    if df is None:
        return {"status": "skipped", "error": "DataFrame not found (its step has not run)"}
    frame, cols = prepare(df)
    src = it["source"] or {}
    dmin, dmax = _date_range(frame, cols, src.get("date_col"))
    res = {
        "rows_notebook": len(df),
        "n_cols": len(cols),
        "schema_hash": _schema_hash(cols),
        "fingerprint": fingerprint(frame, cols),
        "date_min": dmin,
        "date_max": dmax,
        "est_mb": round(est_mb(frame), 3),
    }
    schema, table = it["schema"], it["table"]
    comment = None
    if src:
        comment = (
            f"source: {src.get('data_source')} | url: {src.get('source_url')} | method: {src.get('method')} | "
            f"is_synthetic: {src.get('is_synthetic')} | notebook var: {it['var']}"
        )
    tid = _table_ident(schema, table)
    with conn.transaction(), conn.cursor() as cur:
        existing = _existing_cols(cur, schema, table)
        wanted = [(c, PG_TYPE_NAMES[t]) for c, _, t in cols]
        changed = bool(existing) and [tuple(e) for e in existing] != wanted
        if not existing:
            _create_table(cur, schema, table, cols, comment)
        elif changed and options.raw_mode == "append" and schema == "raw":
            raise RuntimeError("schema changed since the last load; append mode keeps old tables, use replace")
        elif changed:
            cur.execute(sql.SQL("drop table {}").format(tid))
            _create_table(cur, schema, table, cols, comment)
        elif options.raw_mode == "replace" or schema == "meta":
            cur.execute(sql.SQL("truncate table {}").format(tid))
            if comment:
                cur.execute(sql.SQL("comment on table {} is {}").format(tid, sql.Literal(comment)))
        n = _copy(
            cur,
            schema,
            table,
            frame,
            cols,
            load_id,
            src.get("extracted_at"),
            src.get("is_synthetic"),
            options.copy_chunk_rows,
        )
        if src:
            cur.execute(UPSERT_SOURCE, dict(src, k=table))
            if changed:
                cur.execute("delete from meta.raw_column where source_key = %s", (table,))
            for i, (c, o, t) in enumerate(cols):
                cur.execute(UPSERT_RAW_COLUMN, (table, c, o, t, i + 1, load_id, load_id))
    res.update(status="loaded", rows_loaded=n, schema_changed=changed, duration_s=round(time.time() - t0, 2))
    return res


def _record(conn, load_id, it, res):
    fp = res.get("fingerprint")
    with conn.cursor() as cur:
        cur.execute(
            """insert into meta.load_table (load_id, schema_name, table_name, source_key, status, rows_notebook,
                   rows_loaded, n_cols, schema_hash, schema_changed, fingerprint, date_min, date_max, est_mb,
                   duration_s, error)
               values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
               on conflict (load_id, schema_name, table_name) do update set status = excluded.status,
                   rows_loaded = excluded.rows_loaded, error = excluded.error""",
            (
                load_id,
                it["schema"],
                it["table"],
                it["table"] if it["source"] else None,
                res.get("status"),
                res.get("rows_notebook"),
                res.get("rows_loaded"),
                res.get("n_cols"),
                res.get("schema_hash"),
                res.get("schema_changed"),
                json.dumps(fp) if fp else None,
                res.get("date_min"),
                res.get("date_max"),
                res.get("est_mb"),
                res.get("duration_s"),
                (res.get("error") or "")[:2000] or None,
            ),
        )
    conn.commit()


def db_size_mb(conn) -> float:
    return float(conn.execute("select pg_database_size(current_database()) / 1048576.0").fetchone()[0])


def _current_raw_mb(conn, items) -> float:
    row = conn.execute(
        """select coalesce(sum(pg_total_relation_size(format('%%I.%%I', table_schema, table_name)::regclass)), 0)
                  / 1048576.0
           from information_schema.tables
           where (table_schema, table_name) in (select * from unnest(%s::text[], %s::text[]))""",
        ([i["schema"] for i in items], [i["table"] for i in items]),
    ).fetchone()
    return float(row[0])


def upload_raw_files(conn, load_id, options: LoadOptions) -> list[str]:
    import requests

    url = get_secret("SUPABASE_URL", default="")
    key = get_secret("SUPABASE_SECRET_KEY", default="")
    if not (options.upload_files and url and key):
        log.info("skip Storage upload (no SUPABASE_URL / SUPABASE_SECRET_KEY, or upload_files=False)")
        return []
    headers = {"apikey": key}
    if key.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {key}"
    files = sorted({p for pat in options.storage_patterns for p in glob.glob(pat, recursive=True) if os.path.isfile(p)})
    files = [p for p in files if "/sample_data/" not in p and "/.config/" not in p]
    done = []
    for p in files:
        size = os.path.getsize(p)
        if size > options.storage_max_mb * 2**20:
            log.info("skip %s: %.1f MB is over %s MB", p, size / 2**20, options.storage_max_mb)
            continue
        with open(p, "rb") as f:
            blob = f.read()
        sha = hashlib.sha256(blob).hexdigest()
        if conn.execute("select 1 from meta.raw_file where sha256 = %s", (sha,)).fetchone():
            continue
        source_key = None
        for rx, sk in options.storage_source_hints:
            m = re.search(rx, p)
            if m:
                source_key = ident(m.expand(sk))
                break
        name = os.path.basename(p)
        stem, ext = os.path.splitext(name)
        obj = f"{source_key or 'unassigned'}/{sha[:12]}_{ident(stem)}{ext.lower()}"
        ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
        r = requests.post(
            f"{url.rstrip('/')}/storage/v1/object/{options.storage_bucket}/{quote(obj)}",
            headers=dict(headers, **{"Content-Type": ctype, "x-upsert": "true"}),
            data=blob,
            timeout=120,
        )
        if r.status_code >= 300:
            log.warning("upload failed %s: HTTP %s %s", p, r.status_code, r.text[:200])
            continue
        conn.execute(
            """insert into meta.raw_file (bucket, object_path, source_key, original_name, sha256, bytes,
                   content_type, load_id) values (%s, %s, %s, %s, %s, %s, %s, %s)
               on conflict (sha256) do nothing""",
            (options.storage_bucket, obj, source_key, p, sha, size, ctype, load_id),
        )
        conn.commit()
        done.append(obj)
    log.info("uploaded %d new files to Storage (%d checked, duplicates by sha256 skipped)", len(done), len(files))
    return done


def load_raw(conn: psycopg.Connection, namespace: Mapping[str, Any], options: LoadOptions | None = None) -> int:
    options = options or LoadOptions()
    items = build_worklist(namespace, options)
    n_raw = sum(i["schema"] == "raw" for i in items)
    log.info("tables to load: %d (raw %d, meta %d)", len(items), n_raw, len(items) - n_raw)
    migrate(conn)
    est = {}
    for it in items:
        d = lookup_frame(namespace, it["var"])
        if d is not None:
            est[it["var"]] = est_mb(prepare(d)[0])
    now_mb = db_size_mb(conn)
    replaced_mb = _current_raw_mb(conn, items) if options.raw_mode == "replace" else 0.0
    after = now_mb - replaced_mb + sum(est.values())
    log.info("database %.1f MB now, ~%.1f MB after load (budget %s MB)", now_mb, after, options.db_size_budget_mb)
    if after > options.db_size_budget_mb:
        raise RuntimeError(f"load would exceed {options.db_size_budget_mb} MB: skip large tables or raise the budget")
    info = {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "psycopg": psycopg.__version__,
        "colab": "google.colab" in sys.modules,
    }
    load_id = conn.execute(
        "insert into meta.load_run (raw_mode, runtime_info, n_tables) values (%s, %s, %s) returning load_id",
        (options.raw_mode, json.dumps(info), len(items)),
    ).fetchone()[0]
    conn.commit()
    log.info("load_id = %s", load_id)
    n_ok = n_fail = 0
    for it in items:
        try:
            res = load_one(conn, namespace, it, load_id, options)
        except Exception as e:
            conn.rollback()
            res = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
        _record(conn, load_id, it, res)
        n_ok += res["status"] == "loaded"
        n_fail += res["status"] == "failed"
        log.info(
            "%-7s %s.%s rows=%s %s",
            res["status"],
            it["schema"],
            it["table"],
            res.get("rows_loaded", "-"),
            ("schema changed " if res.get("schema_changed") else "") + (res.get("error") or ""),
        )
    uploaded = upload_raw_files(conn, load_id, options)
    status = "success" if n_fail == 0 else ("partial" if n_ok else "failed")
    conn.execute(
        """update meta.load_run set finished_at = now(), status = %s, n_loaded = %s, n_failed = %s, notes = %s
           where load_id = %s""",
        (status, n_ok, n_fail, f"files uploaded: {len(uploaded)}", load_id),
    )
    conn.commit()
    log.info("done: load_id=%s status=%s loaded=%d failed=%d", load_id, status, n_ok, n_fail)
    return load_id
