from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import psycopg
from psycopg import sql

from mmo.warehouse.common import log, query_df, table_exists

NONNEG_RX = re.compile(
    r"(spend|impression|click|revenue|orders|units|conversion|reach|views|pageview|price|cost|"
    r"population|pm2|precipitation|rain|budget|engagement|likes|comments|shares)",
    re.I,
)
SIGNED_RX = re.compile(
    r"(variance|diff|delta|change|yoy|growth|profit|margin|_z$|zscore|return|net|anomaly|elastic|roi|lift)", re.I
)
RANGE_RULES = [
    (re.compile(r"temperature", re.I), 5, 45),
    (re.compile(r"pm2_?5", re.I), 0, 1000),
    (re.compile(r"margin.*(_pct|percent)$", re.I), -100, 100),
    (re.compile(r"(_pct|percent)$", re.I), 0, 100),
    (re.compile(r"(^|_)share$", re.I), 0, 1),
    (re.compile(r"humidity", re.I), 0, 100),
]
NUMERIC_TYPES = ("bigint", "double precision", "numeric")


@dataclass
class ValidationOptions:
    layers: tuple[str, ...] = ("raw", "staging", "mart")
    rel_tol: float = 1e-6
    db_warn_mb: float = 450
    db_error_mb: float = 490
    null_warn_pct: float = 50
    target: tuple[str, str] = ("pysimmmulator_daily", "total_revenue")


@dataclass
class Validator:
    conn: psycopg.Connection
    options: ValidationOptions = field(default_factory=ValidationOptions)
    results: list[dict] = field(default_factory=list)

    def check(self, layer, table, name, passed, severity="ERROR", observed=None, expected=None, details=None):
        self.results.append(
            {
                "layer": layer,
                "table_name": table,
                "check_name": name,
                "severity": severity,
                "passed": bool(passed),
                "observed": None if observed is None else str(observed)[:500],
                "expected": None if expected is None else str(expected)[:500],
                "details": details,
            }
        )

    def close(self, a, b) -> bool:
        def missing(x):
            return x is None or (isinstance(x, float) and np.isnan(x))

        if missing(a) or missing(b):
            return missing(a) == missing(b)
        return abs(float(a) - float(b)) <= self.options.rel_tol * max(1.0, abs(float(a)), abs(float(b)))

    def q(self, query, params=None) -> pd.DataFrame:
        return query_df(self.conn, query, params)

    def exists(self, schema, table) -> bool:
        return table_exists(self.conn, schema, table)

    def raw(self) -> None:
        run = self.q("select load_id, status, started_at from meta.load_run order by load_id desc limit 1")
        if run.empty:
            self.check("raw", "*", "load_run_exists", False, observed="no meta.load_run rows", expected=">= 1 load")
            return
        load_id = int(run.load_id[0])
        st = run.status[0]
        self.check(
            "raw",
            "*",
            "latest_load_status",
            st == "success",
            "ERROR" if st == "failed" else "WARN",
            observed=f"load_id={load_id} status={st}",
            expected="success",
        )
        lt = self.q("select * from meta.load_table where load_id = %s order by schema_name, table_name", (load_id,))
        for r in lt[lt.status != "loaded"].itertuples():
            self.check(
                "raw",
                r.table_name,
                "table_loaded",
                False,
                "ERROR" if r.status == "failed" else "WARN",
                observed=r.status,
                expected="loaded",
                details={"error": r.error},
            )
        src = self.q("select * from meta.source").set_index("source_key")
        if self.exists("meta", "data_catalog_snapshot"):
            cat = self.q("select table_name, registered from meta.data_catalog_snapshot")
            if not cat.empty:
                missing = sorted(set(cat.loc[cat.registered == 1, "table_name"]) - set(src["notebook_var"]))
                self.check(
                    "raw",
                    "*",
                    "catalog_tables_in_raw",
                    not missing,
                    "WARN",
                    observed=f"{len(missing)} missing",
                    expected="every data catalog table loaded",
                    details={"missing": missing},
                )
        rawcols = self.q("select source_key, column_name, original_name, pg_type from meta.raw_column")
        for r in lt[(lt.status == "loaded") & (lt.schema_name == "raw")].itertuples():
            self._raw_table(r, load_id, src, rawcols[rawcols.source_key == r.table_name])
        if self.exists("meta", "anomaly_flag"):
            af = self.q("select table_name, count(*) as n from meta.anomaly_flag group by 1 order by 2 desc")
            for a in af.itertuples():
                self.check("raw", a.table_name, "anomaly_flags (robust z > 5)", True, "INFO", observed=f"{a.n} rows")

    def _column_profile(self, t, load_id, cols) -> pd.Series:
        aggs = [
            sql.SQL("count(*) as n"),
            sql.SQL("count(*) filter (where _is_synthetic is null) as n_syn_null"),
            sql.SQL("count(*) filter (where _extracted_at is null) as n_ext_null"),
        ]
        for c in cols.itertuples():
            ci = sql.Identifier(c.column_name)
            aggs.append(sql.SQL("count(*) - count({}) as {}").format(ci, sql.Identifier(f"nulls__{c.column_name}")))
            if c.pg_type in NUMERIC_TYPES:
                clean = sql.SQL("nullif(nullif({c}::float8, 'Infinity'), '-Infinity')").format(c=ci)
                for fn in ("sum", "min", "max"):
                    aggs.append(
                        sql.SQL(fn + "({})::float8 as {}").format(clean, sql.Identifier(f"{fn}__{c.column_name}"))
                    )
            elif c.pg_type in ("date", "timestamp", "timestamptz"):
                for fn in ("min", "max"):
                    aggs.append(sql.SQL(fn + "({})::text as {}").format(ci, sql.Identifier(f"{fn}__{c.column_name}")))
        query = sql.SQL("select {} from raw.{} where _load_id = {}").format(
            sql.SQL(", ").join(aggs), sql.Identifier(t), sql.Literal(load_id)
        )
        return self.q(query).iloc[0]

    def _raw_table(self, r, load_id, src, cols) -> None:
        t = r.table_name
        if not self.exists("raw", t):
            self.check("raw", t, "table_exists", False, observed="missing", expected="present")
            return
        fp = r.fingerprint if isinstance(r.fingerprint, dict) else json.loads(r.fingerprint or "{}")
        db = self._column_profile(t, load_id, cols)
        n = int(db["n"])
        self.check("raw", t, "row_count_matches_notebook", n == r.rows_notebook, observed=n, expected=r.rows_notebook)
        bad = []
        for c in cols.itertuples():
            f = fp.get(c.column_name, {})
            nulls = int(db[f"nulls__{c.column_name}"])
            if f.get("nulls") is not None and nulls != f["nulls"]:
                bad.append(f"{c.column_name}: nulls {nulls} != {f['nulls']}")
            if c.pg_type in NUMERIC_TYPES and "sum" in f:
                v = db[f"sum__{c.column_name}"]
                if not self.close(None if v is None else float(v), f["sum"]):
                    bad.append(f"{c.column_name}: sum {v} != {f['sum']}")
        self.check(
            "raw",
            t,
            "values_match_notebook (sum/nulls per column)",
            not bad,
            observed=f"{len(bad)} columns differ",
            expected="all columns match",
            details={"mismatch": bad[:20]} if bad else None,
        )
        if r.schema_changed:
            self.check(
                "raw", t, "schema_drift", False, "WARN", observed="columns or types changed", expected="unchanged"
            )
        s = src.loc[t] if t in src.index else None
        if s is None or pd.isna(s["is_synthetic"]):
            self.check(
                "raw",
                t,
                "real_or_simulated_flag",
                False,
                "WARN",
                observed="unknown if real or simulated",
                expected="is_synthetic in meta.source",
            )
        else:
            self.check(
                "raw",
                t,
                "row_flag_is_synthetic",
                int(db["n_syn_null"]) == 0,
                observed=f"{int(db['n_syn_null'])} rows empty",
                expected="every row has _is_synthetic",
            )
            if not s["is_synthetic"] and int(db["n_ext_null"]) > 0:
                self.check(
                    "raw",
                    t,
                    "extracted_at_present",
                    False,
                    "WARN",
                    observed=f"{int(db['n_ext_null'])} rows without _extracted_at",
                    expected="real data carries its extraction time",
                )
        self._raw_value_checks(t, n, db, cols)
        self._raw_duplicates(t, load_id, cols)
        if s is not None and isinstance(s["date_col"], str):
            self._raw_dates(t, load_id, r, s, cols)

    def _raw_value_checks(self, t, n, db, cols) -> None:
        allnull, highnull, neg, outr = [], [], [], []
        limit = self.options.null_warn_pct
        for c in cols.itertuples():
            nn = int(db[f"nulls__{c.column_name}"])
            if n and nn == n:
                allnull.append(c.original_name)
            elif n and 100 * nn / n > limit:
                highnull.append(f"{c.original_name} {100 * nn / n:.0f}%")
            if c.pg_type not in NUMERIC_TYPES:
                continue
            mn, mx = db[f"min__{c.column_name}"], db[f"max__{c.column_name}"]
            name = c.column_name
            if mn is not None and NONNEG_RX.search(name) and not SIGNED_RX.search(name) and float(mn) < 0:
                neg.append(f"{c.original_name} min={float(mn):.4g}")
            for rx, lo, hi in RANGE_RULES:
                if SIGNED_RX.search(name) and not re.search("margin", name):
                    break
                if rx.search(name) and mn is not None and (float(mn) < lo or float(mx) > hi):
                    outr.append(f"{c.original_name} [{float(mn):.4g}, {float(mx):.4g}] outside [{lo}, {hi}]")
                    break
        if allnull:
            self.check(
                "raw", t, "column_all_null", False, "WARN", observed=", ".join(allnull)[:400], expected="some values"
            )
        if highnull:
            self.check("raw", t, f"column_null_over_{limit:g}pct", False, "INFO", observed=", ".join(highnull)[:400])
        self.check(
            "raw", t, "non_negative_values", not neg, "WARN", observed="; ".join(neg)[:400] or "ok", expected=">= 0"
        )
        if outr:
            self.check("raw", t, "value_range", False, "WARN", observed="; ".join(outr)[:400])

    def _raw_duplicates(self, t, load_id, cols) -> None:
        datacols = [sql.Identifier(c) for c in cols.column_name]
        if not datacols:
            return
        query = sql.SQL(
            "select coalesce(sum(k - 1), 0) as d from (select count(*) k from raw.{} where _load_id = {} "
            "group by {} having count(*) > 1) x"
        ).format(sql.Identifier(t), sql.Literal(load_id), sql.SQL(", ").join(datacols))
        dup = self.q(query).d[0]
        self.check("raw", t, "duplicate_rows", int(dup) == 0, "WARN", observed=int(dup), expected=0)

    def _raw_dates(self, t, load_id, r, s, cols) -> None:
        dc = cols.loc[cols.original_name == s["date_col"], "column_name"]
        if not len(dc):
            return
        if s["grain"] == "daily":
            query = sql.SQL(
                "select count(distinct {c}::date) as nd, max({c})::date - min({c})::date + 1 as span "
                "from raw.{t} where _load_id = {l}"
            ).format(c=sql.Identifier(dc.iloc[0]), t=sql.Identifier(t), l=sql.Literal(load_id))
            g = self.q(query).iloc[0]
            gaps = int(g.span or 0) - int(g.nd or 0)
            self.check("raw", t, "daily_date_gaps", gaps == 0, "WARN", observed=f"{gaps} days missing", expected="0")
        if not s["is_synthetic"] and str(s["method"]).startswith(("API", "FILE")) and r.date_max is not None:
            ext = s["extracted_at"] if pd.notna(s["extracted_at"]) else pd.Timestamp.now(tz="UTC")
            fut = pd.Timestamp(r.date_max) > pd.Timestamp(ext).tz_convert(None) + pd.Timedelta(days=1)
            self.check("raw", t, "no_future_dates", not fut, "WARN", observed=str(r.date_max), expected=f"<= {ext}")

    def staging(self) -> None:
        b = self.q(
            "select build_id, status, finished_at from meta.build_run where layer = 'staging' "
            "order by build_id desc limit 1"
        )
        if b.empty:
            self.check("staging", "*", "build_exists", False, observed="staging never built", expected="run mmo stage")
            return
        self.check("staging", "*", "latest_build_status", b.status[0] == "success", observed=b.status[0])
        stale = self.q(
            """select (select max(finished_at) from meta.load_run where status in ('success','partial'))
                      > (select max(finished_at) from meta.build_run where layer = 'staging') as s"""
        ).s[0]
        self.check(
            "staging",
            "*",
            "fresh_vs_raw",
            not bool(stale),
            "WARN",
            observed="raw reloaded after staging was built" if stale else "ok",
            expected="staging built after the latest raw load",
        )
        st = self.q("select * from meta.staging_table order by staging_table")
        for r in st[st.status == "failed"].itertuples():
            self.check("staging", r.staging_table, "table_built", False, observed=r.reason, expected="built")
        cm = self.q("select * from meta.staging_column")
        lr = self.q(
            "select raw_mode from meta.load_run where status in ('success','partial') order by load_id desc limit 1"
        )
        append_mode = not lr.empty and lr.raw_mode[0] == "append"
        for r in st[st.status == "built"].itertuples():
            self._staging_table(r, cm, append_mode)

    def _staging_table(self, r, cm, append_mode) -> None:
        t, src = r.staging_table, r.source_table
        if not self.exists("staging", t):
            self.check("staging", t, "table_exists", False)
            return
        nm = self.q(
            sql.SQL(
                "select count(*) filter (where extract(isodow from week_start) <> 1) as bad, count(*) as n "
                "from staging.{}"
            ).format(sql.Identifier(t))
        ).iloc[0]
        self.check("staging", t, "week_start_is_monday", int(nm.bad) == 0, observed=int(nm.bad), expected=0)
        kk = [sql.Identifier(k) for k in list(r.category_keys or [])]
        gap = self.q(
            sql.SQL(
                "select coalesce(sum(((mx - mn) / 7 + 1) - n), 0) as g from (select {g} max(week_start) mx, "
                "min(week_start) mn, count(*) n from staging.{t} {gb}) x"
            ).format(
                g=sql.SQL(", ").join(kk) + sql.SQL(", ") if kk else sql.SQL(""),
                t=sql.Identifier(t),
                gb=sql.SQL("group by ") + sql.SQL(", ").join(kk) if kk else sql.SQL(""),
            )
        ).g[0]
        self.check(
            "staging", t, "weekly_continuity", int(gap) == 0, "WARN", observed=f"{int(gap)} weeks missing", expected=0
        )
        aggs = ["sum", "days"] if r.source_grain == "daily" else ["sum"]
        sums = cm[(cm.staging_table == t) & cm["agg"].isin(aggs)]
        if len(sums) and self.exists("raw", src):
            self._reconcile(t, src, sums, append_mode)

    def _reconcile(self, t, src, sums, append_mode) -> None:
        where = sql.SQL("")
        if append_mode:
            where = sql.SQL(" where _load_id = (select max(_load_id) from raw.{})").format(sql.Identifier(src))
        raw_aggs, stg_aggs = [], []
        for i, c in enumerate(sums.itertuples()):
            rc = sql.Identifier(c.source_column)
            if c.agg == "days":
                expr = sql.SQL("count(*) filter (where {}::int = 1)").format(rc)
            else:
                expr = sql.SQL("sum({}::float8)").format(rc)
            raw_aggs.append(expr + sql.SQL(" as {}").format(sql.Identifier(f"a{i}")))
            stg_aggs.append(
                sql.SQL("sum({}::float8) as {}").format(sql.Identifier(c.column_name), sql.Identifier(f"a{i}"))
            )
        try:
            rv = self.q(
                sql.SQL("select {} from raw.{}").format(sql.SQL(", ").join(raw_aggs), sql.Identifier(src)) + where
            ).iloc[0]
            sv = self.q(
                sql.SQL("select {} from staging.{}").format(sql.SQL(", ").join(stg_aggs), sql.Identifier(t))
            ).iloc[0]
        except psycopg.Error as e:
            self.check("staging", t, "reconcile_sum_with_raw", False, "WARN", observed=f"could not check: {e}"[:300])
            return

        def num(v):
            return None if v is None else float(v)

        bad = [
            f"{c.column_name}: staging {sv[f'a{i}']} != raw {rv[f'a{i}']}"
            for i, c in enumerate(sums.itertuples())
            if not self.close(num(sv[f"a{i}"]), num(rv[f"a{i}"]))
        ]
        self.check(
            "staging",
            t,
            "reconcile_sum_with_raw",
            not bad,
            observed=f"{len(bad)} columns differ",
            expected="sums equal raw",
            details={"mismatch": bad[:20]} if bad else None,
        )

    def mart(self) -> None:
        built = self.q("select count(*) as n from meta.build_run where layer = 'mart' and status = 'success'").n[0]
        has_mart = self.exists("mart", "mmm_weekly")
        if not has_mart and int(built) == 0:
            self.check(
                "mart",
                "*",
                "mart_not_built_yet",
                True,
                "INFO",
                observed="mart not built yet (waiting for feature selection)",
                expected="optional",
            )
            return
        if not has_mart:
            self.check("mart", "mmm_weekly", "table_exists", False, observed="missing", expected="mmo stage --mart")
            return
        m = self.q("select * from mart.mmm_weekly order by week_start")
        m["week_start"] = pd.to_datetime(m["week_start"])
        self.check("mart", "mmm_weekly", "has_rows", len(m) > 0, observed=len(m), expected="> 0")
        if m.empty:
            return
        diffs = m["week_start"].diff().dropna().dt.days
        self.check(
            "mart",
            "mmm_weekly",
            "weeks_continuous",
            bool((diffs == 7).all()),
            observed=f"{int((diffs != 7).sum())} gaps",
            expected=0,
        )
        self.check("mart", "mmm_weekly", "week_start_is_monday", bool((m["week_start"].dt.day_of_week == 0).all()))
        y = pd.to_numeric(m["target_revenue"], errors="coerce")
        self.check(
            "mart",
            "mmm_weekly",
            "target_not_null_positive",
            bool(y.notna().all() and (y > 0).all()),
            observed=f"null {int(y.isna().sum())}, <=0 {int((y <= 0).sum())}",
            expected="0, 0",
        )
        fm = self.q("select feature, wide_column, role, is_synthetic, source_table from meta.mart_feature")
        media = fm[(fm.role == "media") & fm.wide_column.notna()].wide_column.tolist()
        for c in media:
            v = pd.to_numeric(m[c], errors="coerce")
            self.check(
                "mart",
                "mmm_weekly",
                f"media_complete:{c}",
                bool(v.notna().all() and (v >= 0).all()),
                observed=f"null {int(v.isna().sum())}, <0 {int((v < 0).sum())}",
                expected="0, 0",
            )
        known = set(fm.wide_column.dropna()) | {"week_start", "split", "target_revenue"}
        unknown = [c for c in m.columns if c not in known]
        self.check(
            "mart",
            "mmm_weekly",
            "columns_documented_in_meta",
            not unknown,
            observed=unknown[:20] or "ok",
            expected="every column has a source",
        )
        self._mart_target(m, y)
        self._mart_splits(m, fm, media)

    def _mart_target(self, m, y) -> None:
        table, col = self.options.target
        if not self.exists("raw", table):
            return
        lo, hi = m["week_start"].min(), m["week_start"].max() + pd.Timedelta(days=6)
        query = sql.SQL(
            "select sum({c})::float8 as s from raw.{t} where date::date between %s and %s "
            "and _load_id = (select max(_load_id) from raw.{t})"
        ).format(c=sql.Identifier(col), t=sql.Identifier(table))
        rv = self.q(query, (lo.date(), hi.date())).s[0]
        self.check(
            "mart",
            "mmm_weekly",
            "target_reconciles_with_raw",
            self.close(float(y.sum()), rv),
            observed=f"{y.sum():.2f}",
            expected=f"{rv:.2f}" if rv is not None else None,
        )

    def _mart_splits(self, m, fm, media) -> None:
        sp = self.q("select split_name, start_week, end_week from meta.split_config order by start_week")
        ov = any(sp.end_week.iloc[i] >= sp.start_week.iloc[i + 1] for i in range(len(sp) - 1))
        self.check("mart", "split_config", "splits_do_not_overlap", not ov, observed=sp.to_dict("records"))
        order_ok = list(sp.split_name) == [s for s in ("train", "valid", "test") if s in set(sp.split_name)]
        self.check(
            "mart",
            "split_config",
            "time_order_train_valid_test",
            order_ok,
            observed=list(sp.split_name),
            expected="train < valid < test (split by time, not random)",
        )
        self.check(
            "mart",
            "mmm_weekly",
            "every_week_has_split",
            bool(m["split"].notna().all()),
            "WARN",
            observed=f"{int(m['split'].isna().sum())} weeks without split",
        )
        tr, rest = m[m["split"] == "train"], m[m["split"].isin(["valid", "test"])]
        feats = [c for c in m.columns if c not in ("week_start", "split", "target_revenue") and c not in media]
        only_future = [c for c in feats if tr[c].isna().all() and rest[c].notna().any()]
        self.check(
            "mart",
            "mmm_weekly",
            "features_missing_in_train",
            not only_future,
            "WARN",
            observed=f"{len(only_future)} features only have values after the train period",
            details={"columns": only_future[:50]},
        )
        nullsh = (m[feats].isna().mean() * 100).sort_values(ascending=False)
        self.check(
            "mart",
            "mmm_weekly",
            "feature_null_share",
            True,
            "INFO",
            observed=f"features over 50% null: {int((nullsh > 50).sum())} of {len(feats)}",
            details={"top": nullsh.head(15).round(1).to_dict()},
        )
        w = fm[fm.wide_column.notna() & (fm.role == "feature")]
        syn = w.is_synthetic
        self.check(
            "mart",
            "mmm_weekly",
            "real_vs_simulated_features",
            True,
            "INFO",
            observed=f"real {int((syn == False).sum())}, simulated {int((syn == True).sum())}, "  # noqa: E712
            f"unknown {int(syn.isna().sum())}",
        )
        nlong = self.q("select count(*) as n, count(distinct feature_id) as f from mart.feature_weekly").iloc[0]
        self.check(
            "mart",
            "feature_weekly",
            "long_table_rows",
            int(nlong.n) > 0,
            observed=f"{int(nlong.n):,} rows {int(nlong.f)} features",
        )
        orphan = self.q(
            "select count(*) as n from mart.feature_weekly w left join meta.mart_feature f using (feature_id) "
            "where f.feature_id is null"
        ).n[0]
        self.check(
            "mart", "feature_weekly", "feature_ids_documented", int(orphan) == 0, observed=int(orphan), expected=0
        )

    def size(self) -> None:
        mb = float(self.q("select pg_database_size(current_database()) / 1048576.0 as mb").mb[0])
        largest = self.q("select schema_name || '.' || table_name as t, total_size from meta.v_table_size limit 8")
        self.check(
            "db",
            "*",
            "database_size_mb",
            mb <= self.options.db_warn_mb,
            "ERROR" if mb > self.options.db_error_mb else "WARN",
            observed=f"{mb:.1f} MB",
            expected=f"<= {self.options.db_warn_mb} MB (Free plan 500 MB)",
            details={"largest": largest.set_index("t").total_size.to_dict()},
        )


INSERT_RESULT = """
insert into meta.validation_result (validation_id, layer, table_name, check_name, severity, passed, observed,
    expected, details) values (%s, %s, %s, %s, %s, %s, %s, %s, %s)
"""


def validate(conn: psycopg.Connection, options: ValidationOptions | None = None) -> pd.DataFrame:
    options = options or ValidationOptions()
    conn.commit()
    previous = conn.autocommit
    conn.autocommit = True
    try:
        return _validate(conn, options)
    finally:
        conn.autocommit = previous


def _validate(conn: psycopg.Connection, options: ValidationOptions) -> pd.DataFrame:
    v = Validator(conn, options)
    vid = int(
        v.q(
            "insert into meta.validation_run (scope) values (%s) returning validation_id", (",".join(options.layers),)
        ).validation_id[0]
    )
    for layer in options.layers:
        try:
            getattr(v, layer)()
        except Exception as e:
            v.check(layer, "*", "validator_crashed", False, observed=f"{type(e).__name__}: {e}"[:500])
    v.size()
    with conn.cursor() as cur:
        cur.executemany(
            INSERT_RESULT,
            [
                (
                    vid,
                    r["layer"],
                    r["table_name"],
                    r["check_name"],
                    r["severity"],
                    r["passed"],
                    r["observed"],
                    r["expected"],
                    json.dumps(r["details"], ensure_ascii=False, default=str) if r["details"] else None,
                )
                for r in v.results
            ],
        )
    df = pd.DataFrame(v.results)
    fail = df[~df.passed]
    n_err, n_warn = int((fail.severity == "ERROR").sum()), int((fail.severity == "WARN").sum())
    status = "fail" if n_err else ("warn" if n_warn else "pass")
    conn.execute(
        """update meta.validation_run set finished_at = now(), n_checks = %s, n_error = %s, n_warn = %s,
           status = %s where validation_id = %s""",
        (len(df), n_err, n_warn, status, vid),
    )
    df.attrs.update(validation_id=vid, status=status, n_error=n_err, n_warn=n_warn)
    log.info("validation_id=%s: %d checks | ERROR %d | WARN %d | %s", vid, len(df), n_err, n_warn, status.upper())
    return df
