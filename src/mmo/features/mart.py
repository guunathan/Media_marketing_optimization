from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import psycopg
from psycopg import sql

from mmo.db import migrate
from mmo.features.dataset import FinalDataset

log = logging.getLogger("mmo.features")

FEATURE_COLUMNS = [
    "column_name",
    "ordinal",
    "field_name",
    "role",
    "is_selected_feature",
    "dtype",
    "unit_before",
    "unit_model",
    "transform",
    "n_missing",
    "n_unique",
    "min_value",
    "max_value",
    "mean_train",
    "sd_train",
    "unit_check",
]


@dataclass
class PublishOptions:
    table: str = "mmm_model_weekly"
    view_prefix: str = "v_model_"
    note: str = ""
    target_source: str = "unknown"


def column_ident(name, used: set) -> str:
    s = re.sub(r"[^0-9a-zA-Z_]+", "_", str(name)).strip("_").lower() or "col"
    if s[0].isdigit():
        s = "c_" + s
    if len(s) > 63 or s in used:
        s = s[:56].rstrip("_") + "_" + hashlib.md5(str(name).encode()).hexdigest()[:6]
    used.add(s)
    return s


def to_json(o):
    if isinstance(o, dict):
        return {str(k): to_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [to_json(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if not math.isfinite(f) else f
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    if o is None or isinstance(o, (str, int, bool)):
        return o
    return str(o)


def _pg_type(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s.dtype):
        return "boolean"
    if pd.api.types.is_integer_dtype(s.dtype):
        return "smallint" if s.abs().max() < 32000 else "bigint"
    if pd.api.types.is_float_dtype(s.dtype):
        return "double precision"
    if pd.api.types.is_datetime64_any_dtype(s.dtype):
        return "date"
    return "text"


def _value(x):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return None
    try:
        if pd.isna(x):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(x, np.generic):
        return x.item()
    return x


def _prepare(ds: FinalDataset):
    d = ds.data.copy()
    d["week_start"] = pd.to_datetime(d["week_start"]).dt.normalize()
    d = d.sort_values("week_start").reset_index(drop=True)
    if d["week_start"].duplicated().any():
        raise ValueError("duplicate week_start in the model dataset")
    if (d["week_start"].dt.day_of_week != 0).any():
        raise ValueError("week_start must be a Monday")
    bad = d.select_dtypes("number").apply(lambda s: int((~np.isfinite(s.astype(float))).sum()))
    if bad.sum():
        raise ValueError(f"missing or infinite values before upload: {bad[bad > 0].to_dict()}")
    used: set = set()
    names = {c: column_ident(c, used) for c in d.columns}
    types = {names[c]: _pg_type(ds.data[c]) if c != "week_start" else "date" for c in names}
    feat = ds.fields.copy()
    feat["column_name"] = feat["field_name"].map(names)
    feat["ordinal"] = feat["field_name"].map({c: i + 1 for i, c in enumerate(names)})
    feat["is_selected_feature"] = feat["field_name"].isin(ds.features.features)
    for c in FEATURE_COLUMNS:
        if c not in feat.columns:
            feat[c] = None
    feat = feat[feat["column_name"].notna()].sort_values("ordinal")
    return d.rename(columns=names), names, types, feat


def _write(cur, d, names, types, feat, transform_log, params, ds, bid, o: PublishOptions):
    table = sql.SQL("mart.{}").format(sql.Identifier(o.table))
    defs = [sql.SQL("{} {}").format(sql.Identifier(c), sql.SQL(types[c])) for c in d.columns]
    defs.append(sql.SQL("primary key (week_start)"))
    cur.execute(sql.SQL("drop table if exists {} cascade").format(table))
    cur.execute(sql.SQL("create table {} ({})").format(table, sql.SQL(", ").join(defs)))
    cur.execute(sql.SQL("alter table {} enable row level security").format(table))
    comment = (
        f"MMM model dataset (after clean + transform + feature selection), build_id {bid}. "
        f"y_log = log(weekly revenue THB), y_thb = exp(y_log). Transforms fit on split='train' only. "
        f"Column details: meta.model_feature; params for inverse transform: meta.model_dataset.params"
    )
    cur.execute(sql.SQL("comment on table {} is {}").format(table, sql.Literal(comment)))
    for orig, col in names.items():
        if orig != col:
            cur.execute(sql.SQL("comment on column {}.{} is {}").format(table, sql.Identifier(col), sql.Literal(orig)))
    out = d.copy()
    out["week_start"] = out["week_start"].dt.strftime("%Y-%m-%d")
    stmt = sql.SQL("copy {} ({}) from stdin with (format csv, null '\\N')").format(
        table, sql.SQL(", ").join(map(sql.Identifier, out.columns))
    )
    with cur.copy(stmt) as cp:
        cp.write(out.to_csv(index=False, header=False, na_rep="\\N", float_format="%.17g"))
    for nm in ("train", "valid", "test"):
        cur.execute(
            sql.SQL("create or replace view mart.{} as select * from {} where split = {}").format(
                sql.Identifier(o.view_prefix + nm), table, sql.Literal(nm)
            )
        )
    cur.execute("delete from meta.model_feature")
    cols = ", ".join(FEATURE_COLUMNS)
    marks = ", ".join(["%s"] * (len(FEATURE_COLUMNS) + 1))
    cur.executemany(
        f"insert into meta.model_feature ({cols}, build_id) values ({marks})",
        [tuple(_value(r[c]) for c in FEATURE_COLUMNS) + (bid,) for _, r in feat.iterrows()],
    )
    cur.execute("delete from meta.model_transform_log")
    tlog = transform_log if transform_log is not None else pd.DataFrame(columns=["column", "step", "detail"])
    cur.executemany(
        "insert into meta.model_transform_log (row_id, column_name, step, detail, build_id) "
        "values (%s, %s, %s, %s, %s)",
        [
            (i + 1, _value(r.get("column")), _value(r.get("step")), _value(r.get("detail")), bid)
            for i, (_, r) in enumerate(tlog.iterrows())
        ],
    )
    split_weeks = d["split"].value_counts().to_dict()
    features = [{"field_name": f, "column_name": names.get(f)} for f in ds.features.features]
    cur.execute(
        """insert into meta.model_dataset (build_id, mart_table, n_weeks, n_columns, n_features, week_min, week_max,
                                           split_weeks, target_source, features, params, note)
           values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
        (
            bid,
            f"mart.{o.table}",
            len(d),
            d.shape[1],
            len(ds.features.features),
            d["week_start"].min().date(),
            d["week_start"].max().date(),
            json.dumps(to_json(split_weeks)),
            o.target_source,
            json.dumps(to_json(features), ensure_ascii=False),
            json.dumps(to_json(params), ensure_ascii=False),
            o.note,
        ),
    )


def publish(
    conn: psycopg.Connection,
    ds: FinalDataset,
    transform_log: pd.DataFrame | None = None,
    params: dict | None = None,
    options: PublishOptions | None = None,
) -> int:
    o = options or PublishOptions()
    migrate(conn)
    d, names, types, feat = _prepare(ds)
    cfg = {r[0]: (r[1], r[2]) for r in conn.execute("select split_name, start_week, end_week from meta.split_config")}
    for nm, (a, b) in cfg.items():
        wk = d.loc[d["split"] == nm, "week_start"]
        if len(wk) and (wk.min().date() < a or wk.max().date() > b):
            log.warning("split %s in the dataset does not match meta.split_config (%s..%s)", nm, a, b)
    bid = conn.execute(
        "insert into meta.build_run (layer, notes) values ('mart', %s) returning build_id",
        (f"publish {o.table} from mmo.features",),
    ).fetchone()[0]
    conn.commit()
    try:
        with conn.cursor() as cur:
            _write(cur, d, names, types, feat, transform_log, params or {}, ds, bid, o)
            cur.execute(
                """update meta.build_run set finished_at = now(), status = 'success', n_tables = 1, n_failed = 0,
                   notes = %s where build_id = %s""",
                (f"{o.table}: weeks={len(d)}, cols={d.shape[1]}", bid),
            )
        conn.commit()
    except Exception as e:
        conn.rollback()
        conn.execute(
            """update meta.build_run set finished_at = now(), status = 'failed', n_tables = 1, n_failed = 1,
               notes = %s where build_id = %s""",
            (f"{o.table}: {type(e).__name__}: {e}"[:1000], bid),
        )
        conn.commit()
        raise
    log.info("published mart.%s build_id=%s (%d weeks x %d columns)", o.table, bid, *d.shape)
    return bid
