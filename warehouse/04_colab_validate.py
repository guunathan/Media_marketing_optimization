# =====================================================================
# 04_colab_validate.py  |  ตรวจข้อมูลใน Supabase ทุกชั้น (raw / staging / mart) แล้วบันทึกผลลง meta.validation_result
# รันใน Google Colab ได้ทุกเมื่อ: หลังโหลด raw (02) และหลังสร้าง staging/mart (03)
# Secrets: SUPABASE_DB_URL (Session pooler, port 5432)
# ผลลัพธ์: ตาราง validation_df ใน notebook + meta.validation_result + view meta.v_validation_latest
# ระดับ: ERROR = ข้อมูลผิด/โหลดไม่ครบ ต้องแก้ก่อนใช้ | WARN = ควรดู | INFO = ข้อมูลประกอบ
# =====================================================================
import os, re, sys, json, subprocess

try:
    import psycopg
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "psycopg[binary]>=3.1"])
    import psycopg
from psycopg import sql
import numpy as np
import pandas as pd

# ----------------------------- ตั้งค่า -----------------------------
LAYERS = ("raw", "staging", "mart")       # ตรวจชั้นไหนบ้าง
REL_TOL = 1e-6                            # ความคลาดเคลื่อนสัมพัทธ์ที่ยอมรับเมื่อเทียบผลรวม
DB_WARN_MB, DB_ERROR_MB = 450, 490        # Free plan 500 MB
NULL_WARN_PCT = 50
NONNEG_RX = re.compile(r"(spend|impression|click|revenue|orders|units|conversion|reach|views|pageview|price|cost|"
                       r"population|pm2|precipitation|rain|budget|engagement|likes|comments|shares)", re.I)
SIGNED_RX = re.compile(r"(variance|diff|delta|change|yoy|growth|profit|margin|_z$|zscore|return|net|anomaly|elastic|roi|lift)", re.I)
RANGE_RULES = [  # (regex ชื่อคอลัมน์, ต่ำสุด, สูงสุด)
    (re.compile(r"temperature", re.I), 5, 45),            # กรุงเทพฯ
    (re.compile(r"pm2_?5", re.I), 0, 1000),
    (re.compile(r"margin.*(_pct|percent)$", re.I), -100, 100),   # margin ติดลบได้ แต่ไม่ต่ำกว่า -100%
    (re.compile(r"(_pct|percent)$", re.I), 0, 100),
    (re.compile(r"(^|_)share$", re.I), 0, 1),
    (re.compile(r"humidity", re.I), 0, 100),
]
TARGET = ("pysimmmulator_daily", "total_revenue")

RESULTS = []


def _secret(name):
    val = None
    try:
        from google.colab import userdata
        try:
            val = userdata.get(name)
        except Exception:
            val = None
    except ImportError:
        pass
    val = val or os.environ.get(name)
    if not val:
        raise RuntimeError(f"ไม่พบ secret {name}: ตั้งใน Colab Secrets และเปิด Notebook access")
    return val


def connect():
    conn = psycopg.connect(_secret("SUPABASE_DB_URL"), connect_timeout=30, prepare_threshold=None,
                           application_name="mmm_colab_validate", autocommit=True)
    conn.execute("set statement_timeout = 0; set timezone = 'UTC'")
    return conn


def q(conn, query, params=None):
    if isinstance(query, sql.Composable):
        query = query.as_string(conn)
    with conn.cursor() as cur:
        cur.execute(query, params)
        cols = [d.name for d in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)


def check(layer, table, name, passed, severity="ERROR", observed=None, expected=None, details=None):
    RESULTS.append(dict(layer=layer, table_name=table, check_name=name, severity=severity, passed=bool(passed),
                        observed=None if observed is None else str(observed)[:500],
                        expected=None if expected is None else str(expected)[:500], details=details))


def _close(a, b):
    if a is None or b is None or (isinstance(a, float) and np.isnan(a)) or (isinstance(b, float) and np.isnan(b)):
        return (a is None or (isinstance(a, float) and np.isnan(a))) == (b is None or (isinstance(b, float) and np.isnan(b)))
    return abs(float(a) - float(b)) <= REL_TOL * max(1.0, abs(float(a)), abs(float(b)))


def _exists(conn, schema, table):
    return bool(q(conn, "select to_regclass(%s) is not null as ok", (f"{schema}.{table}",)).ok[0])


# ----------------------------- RAW -----------------------------
def validate_raw(conn):
    run = q(conn, "select load_id, status, started_at from meta.load_run order by load_id desc limit 1")
    if run.empty:
        check("raw", "*", "load_run_exists", False, observed="ไม่มี meta.load_run", expected=">= 1 รอบ"); return
    load_id = int(run.load_id[0])
    check("raw", "*", "latest_load_status", run.status[0] == "success", "ERROR" if run.status[0] == "failed" else "WARN",
          observed=f"load_id={load_id} status={run.status[0]}", expected="success")
    lt = q(conn, "select * from meta.load_table where load_id = %s order by schema_name, table_name", (load_id,))
    for r in lt[lt.status != "loaded"].itertuples():
        check("raw", r.table_name, "table_loaded", False, "ERROR" if r.status == "failed" else "WARN",
              observed=r.status, expected="loaded", details={"error": r.error})
    src = q(conn, "select * from meta.source").set_index("source_key")
    cat = q(conn, "select table_name, registered from meta.data_catalog_snapshot") if _exists(conn, "meta", "data_catalog_snapshot") else pd.DataFrame()
    # ตารางใน data catalog ที่ยังไม่มีใน raw (เช่นเซลล์ที่ต้องเข้าเน็ตแต่ยังไม่ได้รัน)
    if not cat.empty:
        loaded_vars = set(src["notebook_var"])
        missing = sorted(set(cat.loc[cat.registered == 1, "table_name"]) - loaded_vars)
        check("raw", "*", "catalog_tables_in_raw", not missing, "WARN", observed=f"ขาด {len(missing)} ตาราง",
              expected="ครบทุกตารางใน data catalog", details={"missing": missing})
    rawcols = q(conn, "select source_key, column_name, original_name, pg_type from meta.raw_column")
    for r in lt[(lt.status == "loaded") & (lt.schema_name == "raw")].itertuples():
        t = r.table_name
        if not _exists(conn, "raw", t):
            check("raw", t, "table_exists", False, observed="ไม่มีตาราง", expected="มี"); continue
        fp = r.fingerprint if isinstance(r.fingerprint, dict) else json.loads(r.fingerprint or "{}")
        cols = rawcols[rawcols.source_key == t]
        aggs = [sql.SQL("count(*) as n"), sql.SQL("count(*) filter (where _is_synthetic is null) as n_syn_null"),
                sql.SQL("count(*) filter (where _extracted_at is null) as n_ext_null")]
        for c in cols.itertuples():
            ci = sql.Identifier(c.column_name)
            aggs.append(sql.SQL("count(*) - count({}) as {}").format(ci, sql.Identifier(f"nulls__{c.column_name}")))
            if c.pg_type in ("bigint", "double precision", "numeric"):
                clean = sql.SQL("nullif(nullif({c}::float8, 'Infinity'), '-Infinity')").format(c=ci)
                aggs += [sql.SQL("sum({})::float8 as {}").format(clean, sql.Identifier(f"sum__{c.column_name}")),
                         sql.SQL("min({})::float8 as {}").format(clean, sql.Identifier(f"min__{c.column_name}")),
                         sql.SQL("max({})::float8 as {}").format(clean, sql.Identifier(f"max__{c.column_name}"))]
            elif c.pg_type in ("date", "timestamp", "timestamptz"):
                aggs += [sql.SQL("min({})::text as {}").format(ci, sql.Identifier(f"min__{c.column_name}")),
                         sql.SQL("max({})::text as {}").format(ci, sql.Identifier(f"max__{c.column_name}"))]
        db = q(conn, sql.SQL("select {} from raw.{} where _load_id = {}").format(
            sql.SQL(", ").join(aggs), sql.Identifier(t), sql.Literal(load_id))).iloc[0]
        n = int(db["n"])
        check("raw", t, "row_count_matches_notebook", n == r.rows_notebook, observed=n, expected=r.rows_notebook)
        bad = []
        for c in cols.itertuples():
            f = fp.get(c.column_name, {})
            if f.get("nulls") is not None and int(db[f"nulls__{c.column_name}"]) != f["nulls"]:
                bad.append(f"{c.column_name}: nulls {int(db[f'nulls__{c.column_name}'])} != {f['nulls']}")
            if c.pg_type in ("bigint", "double precision", "numeric") and "sum" in f:
                v = db[f"sum__{c.column_name}"]
                if not _close(None if v is None else float(v), f["sum"]):
                    bad.append(f"{c.column_name}: sum {v} != {f['sum']}")
        check("raw", t, "values_match_notebook (sum/null ต่อคอลัมน์)", not bad, observed=f"{len(bad)} คอลัมน์ไม่ตรง",
              expected="ตรงทุกคอลัมน์", details={"mismatch": bad[:20]} if bad else None)
        if r.schema_changed:
            check("raw", t, "schema_drift", False, "WARN", observed="คอลัมน์/ชนิดเปลี่ยนจากรอบก่อน", expected="เหมือนเดิม")
        s = src.loc[t] if t in src.index else None
        if s is None or pd.isna(s["is_synthetic"]):
            check("raw", t, "real_or_simulated_flag", False, "WARN", observed="ไม่รู้ว่าจริงหรือจำลอง",
                  expected="is_synthetic ใน meta.source")
        else:
            check("raw", t, "row_flag_is_synthetic", int(db["n_syn_null"]) == 0, observed=f"{int(db['n_syn_null'])} แถวว่าง",
                  expected="ทุกแถวมี _is_synthetic")
            if not s["is_synthetic"] and int(db["n_ext_null"]) > 0:
                check("raw", t, "extracted_at_present", False, "WARN", observed=f"{int(db['n_ext_null'])} แถวไม่มี _extracted_at",
                      expected="ข้อมูลจริงต้องมีเวลาที่ดึง")
        # null / ช่วงค่า / ค่าติดลบ
        allnull, highnull, neg, outr = [], [], [], []
        for c in cols.itertuples():
            nn = int(db[f"nulls__{c.column_name}"])
            if n and nn == n:
                allnull.append(c.original_name)
            elif n and 100 * nn / n > NULL_WARN_PCT:
                highnull.append(f"{c.original_name} {100 * nn / n:.0f}%")
            if c.pg_type in ("bigint", "double precision", "numeric"):
                mn, mx = db[f"min__{c.column_name}"], db[f"max__{c.column_name}"]
                if mn is not None and NONNEG_RX.search(c.column_name) and not SIGNED_RX.search(c.column_name) and float(mn) < 0:
                    neg.append(f"{c.original_name} min={float(mn):.4g}")
                for rx, lo, hi in RANGE_RULES:
                    if SIGNED_RX.search(c.column_name) and not re.search("margin", c.column_name):
                        break
                    if rx.search(c.column_name) and mn is not None and (float(mn) < lo or float(mx) > hi):
                        outr.append(f"{c.original_name} [{float(mn):.4g}, {float(mx):.4g}] นอก [{lo}, {hi}]")
                        break
        if allnull:
            check("raw", t, "column_all_null", False, "WARN", observed=", ".join(allnull)[:400], expected="มีค่าบ้าง")
        if highnull:
            check("raw", t, f"column_null_over_{NULL_WARN_PCT}pct", False, "INFO", observed=", ".join(highnull)[:400])
        check("raw", t, "non_negative_values", not neg, "WARN", observed="; ".join(neg)[:400] or "ok", expected=">= 0")
        if outr:
            check("raw", t, "value_range", False, "WARN", observed="; ".join(outr)[:400])
        # แถวซ้ำทั้งแถว
        datacols = [sql.Identifier(c) for c in cols.column_name]
        if datacols:
            dup = q(conn, sql.SQL("select coalesce(sum(k - 1), 0) as d from (select count(*) k from raw.{} where _load_id = {} "
                                  "group by {} having count(*) > 1) x").format(sql.Identifier(t), sql.Literal(load_id),
                                                                             sql.SQL(", ").join(datacols))).d[0]
            check("raw", t, "duplicate_rows", int(dup) == 0, "WARN", observed=int(dup), expected=0)
        # วันที่ขาดหาย (รายวัน) และวันที่อนาคต (ข้อมูลจริงที่ดึงจาก API/ไฟล์)
        if s is not None and isinstance(s["date_col"], str):
            dc = cols.loc[cols.original_name == s["date_col"], "column_name"]
            if len(dc) and s["grain"] == "daily":
                g = q(conn, sql.SQL("select count(distinct {c}::date) as nd, max({c})::date - min({c})::date + 1 as span "
                                    "from raw.{t} where _load_id = {l}").format(c=sql.Identifier(dc.iloc[0]), t=sql.Identifier(t),
                                                                               l=sql.Literal(load_id))).iloc[0]
                gaps = int(g.span or 0) - int(g.nd or 0)
                check("raw", t, "daily_date_gaps", gaps == 0, "WARN", observed=f"ขาด {gaps} วัน", expected="0 วัน")
            if len(dc) and not s["is_synthetic"] and str(s["method"]).startswith(("API", "FILE")) and r.date_max is not None:
                ext = s["extracted_at"] if pd.notna(s["extracted_at"]) else pd.Timestamp.now(tz="UTC")
                fut = pd.Timestamp(r.date_max) > pd.Timestamp(ext).tz_convert(None) + pd.Timedelta(days=1)
                check("raw", t, "no_future_dates", not fut, "WARN", observed=str(r.date_max), expected=f"<= {ext}")
    if _exists(conn, "meta", "anomaly_flag"):
        af = q(conn, "select table_name, count(*) as n from meta.anomaly_flag group by 1 order by 2 desc")
        for a in af.itertuples():
            check("raw", a.table_name, "anomaly_flags (robust z > 5 จาก notebook)", True, "INFO", observed=f"{a.n} แถว")


# ----------------------------- STAGING -----------------------------
def validate_staging(conn):
    b = q(conn, "select build_id, status, finished_at from meta.build_run where layer = 'staging' order by build_id desc limit 1")
    if b.empty:
        check("staging", "*", "build_exists", False, observed="ยังไม่เคยสร้าง staging", expected="รัน 03"); return
    check("staging", "*", "latest_build_status", b.status[0] == "success", observed=b.status[0], expected="success")
    stale = q(conn, """select (select max(finished_at) from meta.load_run where status in ('success','partial'))
                       > (select max(finished_at) from meta.build_run where layer = 'staging') as s""").s[0]
    check("staging", "*", "fresh_vs_raw", not bool(stale), "WARN", observed="โหลด raw ใหม่หลังสร้าง staging" if stale else "ok",
          expected="สร้าง staging หลังโหลด raw ล่าสุด")
    st = q(conn, "select * from meta.staging_table order by staging_table")
    for r in st[st.status == "failed"].itertuples():
        check("staging", r.staging_table, "table_built", False, observed=r.reason, expected="built")
    cm = q(conn, "select * from meta.staging_column")
    lr = q(conn, "select raw_mode from meta.load_run where status in ('success','partial') order by load_id desc limit 1")
    append_mode = not lr.empty and lr.raw_mode[0] == "append"
    for r in st[st.status == "built"].itertuples():
        t, src = r.staging_table, r.source_table
        if not _exists(conn, "staging", t):
            check("staging", t, "table_exists", False); continue
        nm = q(conn, sql.SQL("select count(*) filter (where extract(isodow from week_start) <> 1) as bad, count(*) as n "
                             "from staging.{}").format(sql.Identifier(t))).iloc[0]
        check("staging", t, "week_start_is_monday", int(nm.bad) == 0, observed=int(nm.bad), expected=0)
        keys = list(r.category_keys or [])
        kk = [sql.Identifier(k) for k in keys]
        gap = q(conn, sql.SQL("select coalesce(sum(((mx - mn) / 7 + 1) - n), 0) as g from (select {g} max(week_start) mx, "
                              "min(week_start) mn, count(*) n from staging.{t} {gb}) x").format(
            g=sql.SQL(", ").join(kk) + sql.SQL(", ") if kk else sql.SQL(""), t=sql.Identifier(t),
            gb=sql.SQL("group by ") + sql.SQL(", ").join(kk) if kk else sql.SQL(""))).g[0]
        check("staging", t, "weekly_continuity", int(gap) == 0, "WARN", observed=f"ขาด {int(gap)} สัปดาห์", expected=0)
        # กระทบยอด: ผลรวมของคอลัมน์ sum/days ใน staging ต้องเท่ากับ raw
        # คอลัมน์ __days เทียบได้เฉพาะต้นทางรายวัน (ต้นทางรายเดือน/ปีถูกแตกเป็นรายวัน จำนวนวันจึงไม่เท่าจำนวนแถว raw)
        sums = cm[(cm.staging_table == t) & cm["agg"].isin(["sum", "days"] if r.source_grain == "daily" else ["sum"])]
        if len(sums) and _exists(conn, "raw", src):
            where = sql.SQL(" where _load_id = (select max(_load_id) from raw.{})").format(sql.Identifier(src)) if append_mode else sql.SQL("")
            raw_aggs, stg_aggs = [], []
            for i, c in enumerate(sums.itertuples()):
                rc = sql.Identifier(c.source_column)
                expr = (sql.SQL("count(*) filter (where {}::int = 1)").format(rc) if c.agg == "days"
                        else sql.SQL("sum({}::float8)").format(rc))
                raw_aggs.append(expr + sql.SQL(" as {}").format(sql.Identifier(f"a{i}")))
                stg_aggs.append(sql.SQL("sum({}::float8) as {}").format(sql.Identifier(c.column_name), sql.Identifier(f"a{i}")))
            try:
                rv = q(conn, sql.SQL("select {} from raw.{}").format(sql.SQL(", ").join(raw_aggs), sql.Identifier(src)) + where).iloc[0]
                sv = q(conn, sql.SQL("select {} from staging.{}").format(sql.SQL(", ").join(stg_aggs), sql.Identifier(t))).iloc[0]
                bad = [f"{c.column_name}: staging {sv[f'a{i}']} != raw {rv[f'a{i}']}" for i, c in enumerate(sums.itertuples())
                       if not _close(None if sv[f"a{i}"] is None else float(sv[f"a{i}"]),
                                     None if rv[f"a{i}"] is None else float(rv[f"a{i}"]))]
                check("staging", t, "reconcile_sum_with_raw", not bad, observed=f"{len(bad)} คอลัมน์ไม่ตรง",
                      expected="ผลรวมเท่ากับ raw", details={"mismatch": bad[:20]} if bad else None)
            except psycopg.Error as e:
                check("staging", t, "reconcile_sum_with_raw", False, "WARN", observed=f"ตรวจไม่ได้: {e}"[:300])


# ----------------------------- MART -----------------------------
def validate_mart(conn):
    built = q(conn, "select count(*) as n from meta.build_run where layer = 'mart' and status = 'success'").n[0]
    if not _exists(conn, "mart", "mmm_weekly") and int(built) == 0:
        check("mart", "*", "mart_not_built_yet", True, "INFO",
              observed="mart ยังไม่ถูกสร้าง (BUILD_MART = False) รอ EDA / feature selection", expected="ไม่บังคับ")
        return
    if not _exists(conn, "mart", "mmm_weekly"):
        check("mart", "mmm_weekly", "table_exists", False, observed="ยังไม่มี", expected="รัน 03 ด้วย BUILD_MART = True"); return
    m = q(conn, "select * from mart.mmm_weekly order by week_start")
    m["week_start"] = pd.to_datetime(m["week_start"])
    check("mart", "mmm_weekly", "has_rows", len(m) > 0, observed=len(m), expected="> 0")
    if m.empty:
        return
    diffs = m["week_start"].diff().dropna().dt.days
    check("mart", "mmm_weekly", "weeks_continuous", bool((diffs == 7).all()), observed=f"ช่องว่าง {int((diffs != 7).sum())} จุด", expected=0)
    check("mart", "mmm_weekly", "week_start_is_monday", bool((m["week_start"].dt.weekday == 0).all()))
    y = pd.to_numeric(m["target_revenue"], errors="coerce")
    check("mart", "mmm_weekly", "target_not_null_positive", bool(y.notna().all() and (y > 0).all()),
          observed=f"null {int(y.isna().sum())}, <=0 {int((y <= 0).sum())}", expected="0, 0")
    fm = q(conn, "select feature, wide_column, role, is_synthetic, source_table from meta.mart_feature")
    media = fm[(fm.role == "media") & fm.wide_column.notna()].wide_column.tolist()
    for c in media:
        v = pd.to_numeric(m[c], errors="coerce")
        check("mart", "mmm_weekly", f"media_complete:{c}", bool(v.notna().all() and (v >= 0).all()),
              observed=f"null {int(v.isna().sum())}, <0 {int((v < 0).sum())}", expected="0, 0")
    known = set(fm.wide_column.dropna()) | {"week_start", "split", "target_revenue"}
    unknown = [c for c in m.columns if c not in known]
    check("mart", "mmm_weekly", "columns_documented_in_meta", not unknown, observed=unknown[:20] or "ok", expected="ทุกคอลัมน์มีที่มา")
    # ตรวจ target กับ raw: ผลรวมรายได้ของวันใน mart ต้องเท่ากับ raw
    if _exists(conn, "raw", TARGET[0]):
        lo, hi = m["week_start"].min(), m["week_start"].max() + pd.Timedelta(days=6)
        rv = q(conn, sql.SQL("select sum({c})::float8 as s from raw.{t} where date::date between %s and %s "
                             "and _load_id = (select max(_load_id) from raw.{t})").format(
            c=sql.Identifier(TARGET[1]), t=sql.Identifier(TARGET[0])), (lo.date(), hi.date())).s[0]
        check("mart", "mmm_weekly", "target_reconciles_with_raw", _close(float(y.sum()), rv), observed=f"{y.sum():.2f}",
              expected=f"{rv:.2f}" if rv is not None else None)
    # split / leakage
    sp = q(conn, "select split_name, start_week, end_week from meta.split_config order by start_week")
    ov = any(sp.end_week.iloc[i] >= sp.start_week.iloc[i + 1] for i in range(len(sp) - 1))
    check("mart", "split_config", "splits_do_not_overlap", not ov, observed=sp.to_dict("records"))
    order_ok = list(sp.split_name) == [s for s in ("train", "valid", "test") if s in set(sp.split_name)]
    check("mart", "split_config", "time_order_train_valid_test", order_ok, observed=list(sp.split_name),
          expected="train < valid < test (แบ่งตามเวลา ไม่สุ่ม)")
    check("mart", "mmm_weekly", "every_week_has_split", bool(m["split"].notna().all()), "WARN",
          observed=f"{int(m['split'].isna().sum())} สัปดาห์ไม่มี split")
    tr, rest = m[m["split"] == "train"], m[m["split"].isin(["valid", "test"])]
    feats = [c for c in m.columns if c not in ("week_start", "split", "target_revenue") and c not in media]
    only_future = [c for c in feats if tr[c].isna().all() and rest[c].notna().any()]
    check("mart", "mmm_weekly", "features_missing_in_train", not only_future, "WARN",
          observed=f"{len(only_future)} ฟีเจอร์มีค่าเฉพาะหลังช่วง train", details={"columns": only_future[:50]} or None)
    nullsh = (m[feats].isna().mean() * 100).sort_values(ascending=False)
    check("mart", "mmm_weekly", "feature_null_share", True, "INFO",
          observed=f"ฟีเจอร์ที่ว่าง > 50%: {int((nullsh > 50).sum())} จาก {len(feats)}",
          details={"top": nullsh.head(15).round(1).to_dict()})
    w = fm[fm.wide_column.notna() & (fm.role == "feature")]
    check("mart", "mmm_weekly", "real_vs_simulated_features", True, "INFO",
          observed=f"จริง {int((w.is_synthetic == False).sum())}, จำลอง {int((w.is_synthetic == True).sum())}, "
                   f"ไม่ทราบ {int(w.is_synthetic.isna().sum())}")
    nlong = q(conn, "select count(*) as n, count(distinct feature_id) as f from mart.feature_weekly").iloc[0]
    check("mart", "feature_weekly", "long_table_rows", int(nlong.n) > 0, observed=f"{int(nlong.n):,} แถว {int(nlong.f)} ฟีเจอร์")
    orphan = q(conn, "select count(*) as n from mart.feature_weekly w left join meta.mart_feature f using (feature_id) where f.feature_id is null").n[0]
    check("mart", "feature_weekly", "feature_ids_documented", int(orphan) == 0, observed=int(orphan), expected=0)


def validate_size(conn):
    mb = float(q(conn, "select pg_database_size(current_database()) / 1048576.0 as mb").mb[0])
    sev = "ERROR" if mb > DB_ERROR_MB else "WARN"
    check("db", "*", "database_size_mb", mb <= DB_WARN_MB, sev, observed=f"{mb:.1f} MB", expected=f"<= {DB_WARN_MB} MB (Free 500 MB)",
          details={"largest": q(conn, "select schema_name || '.' || table_name as t, total_size from meta.v_table_size limit 8")
                   .set_index("t").total_size.to_dict()})


def main():
    global validation_df
    RESULTS.clear()
    conn = connect()
    try:
        vid = int(q(conn, "insert into meta.validation_run (scope) values (%s) returning validation_id", (",".join(LAYERS),)).validation_id[0])
        fns = {"raw": validate_raw, "staging": validate_staging, "mart": validate_mart}
        for layer in LAYERS:
            try:
                fns[layer](conn)
            except Exception as e:
                check(layer, "*", "validator_crashed", False, observed=f"{type(e).__name__}: {e}"[:500])
        validate_size(conn)
        with conn.cursor() as cur:
            cur.executemany("""insert into meta.validation_result (validation_id, layer, table_name, check_name, severity,
                               passed, observed, expected, details) values (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                            [(vid, r["layer"], r["table_name"], r["check_name"], r["severity"], r["passed"], r["observed"],
                              r["expected"], json.dumps(r["details"], ensure_ascii=False, default=str) if r["details"] else None)
                             for r in RESULTS])
        validation_df = pd.DataFrame(RESULTS)
        fail = validation_df[~validation_df.passed]
        n_err, n_warn = int((fail.severity == "ERROR").sum()), int((fail.severity == "WARN").sum())
        status = "fail" if n_err else ("warn" if n_warn else "pass")
        conn.execute("""update meta.validation_run set finished_at = now(), n_checks = %s, n_error = %s, n_warn = %s, status = %s
                        where validation_id = %s""", (len(validation_df), n_err, n_warn, status, vid))
        print(f"validation_id={vid}: ตรวจ {len(validation_df)} รายการ | ERROR {n_err} | WARN {n_warn} | ผล = {status.upper()}")
        print(validation_df.groupby(["layer", "severity"])["passed"].agg(ผ่าน="sum", ทั้งหมด="count").to_string())
        show = fail[fail.severity.isin(["ERROR", "WARN"])].sort_values(["severity", "layer", "table_name"])
        if len(show):
            with pd.option_context("display.max_rows", 200, "display.max_colwidth", 90, "display.width", 200):
                print("\nรายการที่ไม่ผ่าน (ERROR ก่อน):")
                print(show[["severity", "layer", "table_name", "check_name", "observed", "expected"]].to_string(index=False))
        print("\nดูย้อนหลังใน Supabase: select * from meta.v_validation_latest;")
    finally:
        conn.close()


main()
