# =====================================================================
# 02_colab_load_raw.py  |  โหลดทุกตารางใน notebook เข้า Supabase schema raw (+ ไฟล์ต้นฉบับเข้า Storage)
# วิธีใช้ใน Google Colab (ไฟล์เดียว วางเป็นเซลล์สุดท้ายของ ads_survey.ipynb):
#   1) รันทุกเซลล์ของ notebook ให้จบ รวมเซลล์ "Data catalog & anomaly flags" (สร้าง data_catalog_df)
#   2) ตั้ง Colab Secrets (รูปกุญแจแถบซ้าย) แล้วเปิด Notebook access:
#        SUPABASE_DB_URL      = connection string แบบ "Session pooler" (port 5432) จากปุ่ม Connect ใน Supabase
#                               postgresql://postgres.<ref>:<password>@aws-<n>-<region>.pooler.supabase.com:5432/postgres
#                               (Colab ไม่มี IPv6 จึงใช้ Direct connection ไม่ได้ ต้องใช้ Session pooler)
#        SUPABASE_URL         = https://<ref>.supabase.co          (ใช้เฉพาะอัปโหลดไฟล์เข้า Storage)
#        SUPABASE_SECRET_KEY  = sb_secret_... หรือ service_role key (ใช้เฉพาะอัปโหลดไฟล์ ไม่ใส่ก็ได้)
#   3) รันเซลล์นี้ ถ้ายังไม่เคยสร้าง schema ให้รัน 01_schema.sql ใน SQL Editor ก่อน
#      หรืออัปโหลด 01_schema.sql ไว้ที่ /content แล้วเซลล์นี้จะรันให้เอง
# ห้ามพิมพ์รหัสผ่าน/คีย์ลงในโค้ด อ่านจาก Colab Secrets เท่านั้น
# =====================================================================
import os, re, io, sys, json, time, glob, hashlib, mimetypes, platform, subprocess
from urllib.parse import quote

try:
    import psycopg
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "psycopg[binary]>=3.1"])
    import psycopg
from psycopg import sql
import numpy as np
import pandas as pd
import requests

# ----------------------------- ตั้งค่า -----------------------------
RAW_MODE = "replace"              # replace = เก็บเฉพาะรอบล่าสุดใน raw (ประวัติอยู่ใน meta.load_table) | append = เก็บทุกรอบ แยกด้วย _load_id
LOAD_UNREGISTERED = False         # True = โหลดตัวแปร DataFrame ชั่วคราวที่ไม่อยู่ใน data catalog ด้วย
SKIP_TABLES = set()               # ชื่อตัวแปรใน notebook ที่ไม่ต้องการโหลด เช่น {"hourly_raw"}
ONLY_TABLES = None                # None = ทุกตาราง หรือ set ของชื่อตัวแปร เพื่อโหลดใหม่เฉพาะบางตาราง
DB_SIZE_BUDGET_MB = 450           # Free plan = 500 MB ต่อโปรเจกต์ หยุดก่อนถ้าคาดว่าจะเกิน
COPY_CHUNK_ROWS = 50_000          # แบ่ง COPY เป็นก้อน ลด WAL/หน่วยความจำ
SCHEMA_SQL_PATH = "/content/01_schema.sql"
UPLOAD_FILES = True               # อัปโหลดไฟล์ต้นฉบับเข้า Storage ถ้ามี SUPABASE_URL + SUPABASE_SECRET_KEY
STORAGE_BUCKET = "raw-files"
STORAGE_MAX_MB = 50               # Free plan จำกัดไฟล์ละ 50 MB
STORAGE_PATTERNS = [              # ไฟล์ที่ notebook ดาวน์โหลดไว้ + โฟลเดอร์ raw_files ที่ผู้ใช้วางไฟล์เอง (DAAT PDF ฯลฯ)
    "/content/raw_files/**/*", "/content/sec_cache/**/*", "/content/**/*.xls", "/content/**/*.xlsx",
    "/content/**/*.pdf", os.path.expanduser("~/.cache/kagglehub/datasets/**/*"),
]
STORAGE_SOURCE_HINTS = [          # (regex บน path, source_key) ใช้ผูกไฟล์กับตาราง raw
    (r"P09\.xls", "fuel_price_monthly"), (r"sec_cache", "pysimmmulator_daily"),
    (r"(?i)daat|kantar", "daat_digital_spend"), (r"(?i)stat_c\d+", "province_population"),
    (r"kagglehub/datasets/([^/]+)/", r"kaggle_\1"),
]

# ชื่อตาราง raw ที่อ่านง่ายกว่าชื่อตัวแปร (ตัวอื่นตัด _df ท้ายชื่อ)
RAW_TABLE_RENAME = {
    "df": "pysimmmulator_daily", "hol_df": "holidays_th", "hol_daily": "holidays_th_daily",
    "daily_raw": "weather_daily_api", "hourly_raw": "weather_hourly_api",
    "daily": "weather_daily", "hourly": "weather_hourly",
}
# ตารางของ data catalog เอง เข้า schema meta
META_TABLES = {"data_catalog_df": "data_catalog_snapshot", "anomaly_flags_df": "anomaly_flag",
               "anomaly_summary_df": "anomaly_summary"}
SYSTEM_COLS = ["_load_id", "_row_num", "_extracted_at", "_is_synthetic"]
_G = globals()


# ----------------------------- secrets / connection -----------------------------
def _secret(name, required=True):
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
    if required and not val:
        raise RuntimeError(f"ไม่พบ secret {name}: ตั้งใน Colab Secrets (รูปกุญแจ) และเปิด Notebook access")
    return val


def connect():
    url = _secret("SUPABASE_DB_URL")
    if "pooler.supabase.com" not in url and "supabase.co" in url:
        print("คำเตือน: ดูเหมือนเป็น Direct connection (IPv6) Colab อาจต่อไม่ได้ ให้ใช้ Session pooler port 5432")
    if ":6543" in url:
        print("คำเตือน: port 6543 = Transaction pooler ไม่รองรับ SET/temp table ให้ใช้ Session pooler port 5432")
    conn = psycopg.connect(url, connect_timeout=30, prepare_threshold=None,
                           application_name="mmm_colab_load_raw")
    with conn.cursor() as cur:
        cur.execute("set statement_timeout = 0; set lock_timeout = '60s'; set timezone = 'UTC'")
    conn.commit()
    return conn


def ensure_schema(conn):
    with conn.cursor() as cur:
        cur.execute("select to_regclass('meta.source') is not null and to_regclass('meta.load_table') is not null")
        ok = cur.fetchone()[0]
    if ok:
        return
    if not os.path.exists(SCHEMA_SQL_PATH):
        raise RuntimeError("ยังไม่มี schema meta/raw/staging/mart: รัน 01_schema.sql ใน Supabase SQL Editor "
                           f"หรืออัปโหลดไฟล์ไว้ที่ {SCHEMA_SQL_PATH} แล้วรันเซลล์นี้ใหม่")
    with open(SCHEMA_SQL_PATH, encoding="utf-8") as f, conn.cursor() as cur:
        cur.execute(f.read())
    conn.commit()
    print("สร้าง schema จาก", SCHEMA_SQL_PATH, "แล้ว")


# ----------------------------- รายการตารางจาก data catalog -----------------------------
def _ident(name, maxlen=63):
    s = re.sub(r"[^0-9a-zA-Z_]+", "_", str(name)).strip("_").lower()
    s = re.sub(r"_+", "_", s)
    if not s:
        s = "col"
    if s[0].isdigit():
        s = "c_" + s
    if len(s) > maxlen:
        h = hashlib.md5(str(name).encode()).hexdigest()[:6]
        s = s[: maxlen - 7].rstrip("_") + "_" + h
    return s


def raw_table_name(var, data_source=None):
    m = re.fullmatch(r"(ds\d+)\[(.+)\]", var)
    if m:
        owner = None
        if isinstance(data_source, str):
            mm = re.search(r"Kaggle\s+([^/\s]+)/", data_source)
            owner = mm.group(1) if mm else None
        stem = os.path.splitext(os.path.basename(m.group(2)))[0]
        return _ident(f"kaggle_{owner or m.group(1)}__{stem}")
    if var in RAW_TABLE_RENAME:
        return RAW_TABLE_RENAME[var]
    return _ident(re.sub(r"_df$", "", var))


def _lookup_df(var):
    m = re.fullmatch(r"(ds\d+)\[(.+)\]", var)
    if m:
        d = _G.get(m.group(1))
        return d.get(m.group(2)) if isinstance(d, dict) else None
    v = _G.get(var)
    return v if isinstance(v, pd.DataFrame) else None


def _nz(v):
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, pd.Timestamp):
        return v.to_pydatetime()
    return v


def build_worklist():
    cat = _G.get("data_catalog_df")
    if not isinstance(cat, pd.DataFrame) or cat.empty:
        raise RuntimeError("ไม่พบ data_catalog_df: รันเซลล์ 'Data catalog & anomaly flags' (กลุ่ม O) ก่อน")
    items = []
    for r in cat.to_dict("records"):
        var = r["table_name"]
        reg = bool(_nz(r.get("registered")) or 0)
        if var in META_TABLES or (not reg and not LOAD_UNREGISTERED):
            continue
        if var in SKIP_TABLES or (ONLY_TABLES is not None and var not in ONLY_TABLES):
            continue
        syn = _nz(r.get("is_synthetic"))
        items.append(dict(
            var=var, schema="raw", table=raw_table_name(var, r.get("data_source")),
            source=dict(notebook_var=var, notebook_section=_nz(r.get("notebook_section")),
                        data_source=_nz(r.get("data_source")), source_url=_nz(r.get("source_url")),
                        method=_nz(r.get("method")), api_version=_nz(r.get("api_version")),
                        is_synthetic=None if syn is None else bool(syn), grain=_nz(r.get("grain")),
                        date_col=_nz(r.get("date_col")), extracted_at=_nz(r.get("extracted_at")),
                        extracted_at_basis=_nz(r.get("extracted_at_basis")), registered=reg)))
    for var, tname in META_TABLES.items():
        if isinstance(_G.get(var), pd.DataFrame) and var not in SKIP_TABLES and (ONLY_TABLES is None or var in ONLY_TABLES):
            items.append(dict(var=var, schema="meta", table=tname, source=None))
    seen = {}
    for it in items:
        key = (it["schema"], it["table"])
        if key in seen:
            raise RuntimeError(f"ชื่อตารางชนกัน: {seen[key]} และ {it['var']} -> {key}; เพิ่มใน RAW_TABLE_RENAME")
        seen[key] = it["var"]
    return items


# ----------------------------- เตรียม DataFrame + ชนิดคอลัมน์ -----------------------------
def _is_midnight(s):
    v = s.dropna()
    return len(v) > 0 and bool((v == v.dt.normalize()).all())


def _object_kind(s):
    v = s.dropna()
    if v.empty:
        return "text"
    sample = v.iloc[: min(len(v), 2000)]
    types = set(type(x) for x in sample)
    if types <= {str}:
        return "text"
    if types <= {dict, list}:
        return "jsonb"
    if all(issubclass(t, (pd.Timestamp,)) for t in types):
        return "timestamp"
    import datetime as _dt
    if all(t is _dt.date for t in types):
        return "date"
    if all(issubclass(t, (bool, np.bool_)) for t in types):
        return "boolean"
    return "text"


def prepare(df):
    """คืน (frame ที่พร้อม COPY, รายการคอลัมน์ [(pg_name, original, pg_type)]) ไม่แก้ df เดิม"""
    d = df.copy()
    if not isinstance(d.index, pd.RangeIndex) or d.index.name is not None:
        d = d.reset_index()
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = ["__".join(map(str, c)) for c in d.columns]
    cols, used = [], set(SYSTEM_COLS)
    out = {}
    for i, orig in enumerate(d.columns):
        name = _ident(orig)
        if name.startswith("_"):
            name = "src" + name
        base, k = name, 2
        while name in used:
            name = f"{base[:58]}_{k}"; k += 1
        used.add(name)
        s = d.iloc[:, i]
        dt = s.dtype
        if pd.api.types.is_bool_dtype(dt):
            t = "boolean"
        elif pd.api.types.is_integer_dtype(dt):
            t = "numeric" if str(dt).lower().startswith("uint64") else "bigint"
        elif pd.api.types.is_float_dtype(dt):
            t = "double precision"
        elif isinstance(dt, pd.DatetimeTZDtype):
            t = "timestamptz"
        elif pd.api.types.is_datetime64_any_dtype(dt):
            t = "date" if _is_midnight(s) else "timestamp"
        elif pd.api.types.is_timedelta64_dtype(dt):
            t = "interval"
        elif isinstance(dt, pd.CategoricalDtype) or isinstance(dt, pd.PeriodDtype):
            t = "text"; s = s.astype("string")
        elif pd.api.types.is_string_dtype(dt) and not pd.api.types.is_object_dtype(dt):
            t = "text"
        else:
            t = _object_kind(s)
            if t == "jsonb":
                s = s.map(lambda x: None if x is None else json.dumps(x, ensure_ascii=False, default=str))
            elif t == "timestamp":
                s = pd.to_datetime(s)
                t = "date" if _is_midnight(s) else "timestamp"
            elif t == "text":
                s = s.map(lambda x: x if x is None or isinstance(x, str) or (isinstance(x, float) and np.isnan(x)) else str(x))
        if t == "date":
            s = s.dt.strftime("%Y-%m-%d")
        elif t == "interval":
            s = s.map(lambda x: None if pd.isna(x) else f"{x.total_seconds()} seconds")
        out[name] = s
        cols.append((name, str(orig), t))
    return pd.DataFrame(out), cols


def fingerprint(frame, cols):
    fp = {}
    for name, _, t in cols:
        s = frame[name]
        e = {"nulls": int(s.isna().sum())}
        if t in ("bigint", "double precision", "numeric"):
            v = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)
            e.update(sum=float(v.sum()) if v.notna().any() else None,
                     min=float(v.min()) if v.notna().any() else None,
                     max=float(v.max()) if v.notna().any() else None)
        elif t == "boolean":
            e["n_true"] = int(s.fillna(False).astype(bool).sum())
        elif t in ("date", "timestamp", "timestamptz"):
            v = s.dropna()
            e.update(min=str(v.min()) if len(v) else None, max=str(v.max()) if len(v) else None)
        fp[name] = e
    return fp


def _date_range(frame, cols, preferred):
    order = [c for c, o, t in cols if o == preferred] + [c for c, o, t in cols if t in ("date", "timestamp", "timestamptz")]
    for c in order:
        v = pd.to_datetime(frame[c], errors="coerce", utc=False).dropna()
        if len(v):
            if getattr(v.dt, "tz", None) is not None:
                v = v.dt.tz_convert(None)
            return v.min().to_pydatetime(), v.max().to_pydatetime()
    return None, None


def est_mb(frame):
    n = min(len(frame), 5000)
    if n == 0:
        return 0.0
    sample = frame.iloc[:n].to_csv(index=False, header=False).encode()
    per_row = len(sample) / n + 40          # + ส่วนหัวแถวของ Postgres + คอลัมน์ระบบ
    return per_row * len(frame) * 1.15 / 2 ** 20


# ----------------------------- เขียนลง Postgres -----------------------------
def _schema_hash(cols):
    return hashlib.md5(json.dumps([(c, t) for c, _, t in cols]).encode()).hexdigest()


def _existing_cols(cur, schema, table):
    cur.execute("""select column_name, data_type from information_schema.columns
                   where table_schema = %s and table_name = %s and column_name not like '\\_%%'
                   order by ordinal_position""", (schema, table))
    return cur.fetchall()


def _pg_type_name(t):
    return {"double precision": "double precision", "bigint": "bigint", "numeric": "numeric", "boolean": "boolean",
            "date": "date", "timestamp": "timestamp without time zone", "timestamptz": "timestamp with time zone",
            "interval": "interval", "jsonb": "jsonb", "text": "text"}[t]


def _create_table(cur, schema, table, cols, comment):
    defs = [sql.SQL("{} bigint not null").format(sql.Identifier("_load_id")),
            sql.SQL("{} int not null").format(sql.Identifier("_row_num")),
            sql.SQL("{} timestamptz").format(sql.Identifier("_extracted_at")),
            sql.SQL("{} boolean").format(sql.Identifier("_is_synthetic"))]
    defs += [sql.SQL("{} {}").format(sql.Identifier(c), sql.SQL(t)) for c, _, t in cols]
    cur.execute(sql.SQL("create table {}.{} ({})").format(sql.Identifier(schema), sql.Identifier(table),
                                                         sql.SQL(", ").join(defs)))
    cur.execute(sql.SQL("alter table {}.{} enable row level security").format(sql.Identifier(schema), sql.Identifier(table)))
    cur.execute(sql.SQL("create index on {}.{} ({})").format(sql.Identifier(schema), sql.Identifier(table),
                                                           sql.Identifier("_load_id")))
    if comment:
        cur.execute(sql.SQL("comment on table {}.{} is {}").format(sql.Identifier(schema), sql.Identifier(table),
                                                                 sql.Literal(comment)))


def _copy(cur, schema, table, frame, cols, load_id, extracted_at, is_syn):
    names = SYSTEM_COLS + [c for c, _, _ in cols]
    stmt = sql.SQL("copy {}.{} ({}) from stdin with (format csv, null '\\N')").format(
        sql.Identifier(schema), sql.Identifier(table), sql.SQL(", ").join(map(sql.Identifier, names)))
    ext = "" if extracted_at is None else pd.Timestamp(extracted_at).isoformat()
    syn = "" if is_syn is None else str(bool(is_syn)).lower()
    with cur.copy(stmt) as cp:
        for start in range(0, len(frame), COPY_CHUNK_ROWS):
            chunk = frame.iloc[start:start + COPY_CHUNK_ROWS].copy()
            sysdf = pd.DataFrame({"_load_id": load_id, "_row_num": np.arange(start, start + len(chunk)),
                                  "_extracted_at": ext or None, "_is_synthetic": syn or None}, index=chunk.index)
            buf = pd.concat([sysdf, chunk], axis=1).to_csv(index=False, header=False, na_rep="\\N",
                                                           date_format="%Y-%m-%d %H:%M:%S.%f")
            cp.write(buf)
    return len(frame)


def load_one(conn, it, load_id):
    t0 = time.time()
    df = _lookup_df(it["var"])
    if df is None:
        return dict(status="skipped", error="ไม่พบ DataFrame ใน notebook (ยังไม่ได้รันเซลล์นั้น)")
    frame, cols = prepare(df)
    src = it["source"] or {}
    shash = _schema_hash(cols)
    dmin, dmax = _date_range(frame, cols, src.get("date_col"))
    res = dict(rows_notebook=len(df), n_cols=len(cols), schema_hash=shash, fingerprint=fingerprint(frame, cols),
               date_min=dmin, date_max=dmax, est_mb=round(est_mb(frame), 3))
    schema, table = it["schema"], it["table"]
    comment = None
    if src:
        comment = (f"source: {src.get('data_source')} | url: {src.get('source_url')} | method: {src.get('method')} | "
                   f"is_synthetic: {src.get('is_synthetic')} | notebook var: {it['var']}")
    with conn.transaction():
        with conn.cursor() as cur:
            existing = _existing_cols(cur, schema, table)
            wanted = [(c, _pg_type_name(t)) for c, _, t in cols]
            changed = bool(existing) and [tuple(e) for e in existing] != wanted
            if not existing:
                _create_table(cur, schema, table, cols, comment)
            elif changed and RAW_MODE == "append" and schema == "raw":
                raise RuntimeError("schema เปลี่ยนจากรอบก่อน (append mode ไม่ลบตารางเดิม) "
                                   "ตั้ง RAW_MODE='replace' หรือเปลี่ยนชื่อตาราง")
            elif changed:
                cur.execute(sql.SQL("drop table {}.{}").format(sql.Identifier(schema), sql.Identifier(table)))
                _create_table(cur, schema, table, cols, comment)
            elif RAW_MODE == "replace" or schema == "meta":
                cur.execute(sql.SQL("truncate table {}.{}").format(sql.Identifier(schema), sql.Identifier(table)))
                if comment:
                    cur.execute(sql.SQL("comment on table {}.{} is {}").format(
                        sql.Identifier(schema), sql.Identifier(table), sql.Literal(comment)))
            n = _copy(cur, schema, table, frame, cols, load_id, src.get("extracted_at"), src.get("is_synthetic"))
            if src:
                cur.execute("""insert into meta.source (source_key, notebook_var, notebook_section, data_source, source_url,
                                   method, api_version, is_synthetic, grain, date_col, extracted_at, extracted_at_basis,
                                   registered, updated_at)
                               values (%(k)s, %(notebook_var)s, %(notebook_section)s, %(data_source)s, %(source_url)s,
                                   %(method)s, %(api_version)s, %(is_synthetic)s, %(grain)s, %(date_col)s,
                                   %(extracted_at)s, %(extracted_at_basis)s, %(registered)s, now())
                               on conflict (source_key) do update set
                                   notebook_var = excluded.notebook_var, notebook_section = excluded.notebook_section,
                                   data_source = excluded.data_source, source_url = excluded.source_url,
                                   method = excluded.method, api_version = excluded.api_version,
                                   is_synthetic = excluded.is_synthetic, grain = excluded.grain,
                                   date_col = excluded.date_col, extracted_at = excluded.extracted_at,
                                   extracted_at_basis = excluded.extracted_at_basis,
                                   registered = excluded.registered, updated_at = now()""",
                            dict(src, k=table))
                if changed:
                    cur.execute("delete from meta.raw_column where source_key = %s", (table,))
                for i, (c, o, t) in enumerate(cols):
                    cur.execute("""insert into meta.raw_column (source_key, column_name, original_name, pg_type, ordinal,
                                       first_load_id, last_load_id) values (%s, %s, %s, %s, %s, %s, %s)
                                   on conflict (source_key, column_name) do update set original_name = excluded.original_name,
                                       pg_type = excluded.pg_type, ordinal = excluded.ordinal, last_load_id = excluded.last_load_id""",
                                (table, c, o, t, i + 1, load_id, load_id))
    res.update(status="loaded", rows_loaded=n, schema_changed=changed, duration_s=round(time.time() - t0, 2))
    return res


def record(conn, load_id, it, res):
    with conn.cursor() as cur:
        cur.execute("""insert into meta.load_table (load_id, schema_name, table_name, source_key, status, rows_notebook,
                           rows_loaded, n_cols, schema_hash, schema_changed, fingerprint, date_min, date_max, est_mb,
                           duration_s, error)
                       values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                       on conflict (load_id, schema_name, table_name) do update set status = excluded.status,
                           rows_loaded = excluded.rows_loaded, error = excluded.error""",
                    (load_id, it["schema"], it["table"], it["table"] if it["source"] else None, res.get("status"),
                     res.get("rows_notebook"), res.get("rows_loaded"), res.get("n_cols"), res.get("schema_hash"),
                     res.get("schema_changed"), json.dumps(res.get("fingerprint")) if res.get("fingerprint") else None,
                     res.get("date_min"), res.get("date_max"), res.get("est_mb"), res.get("duration_s"),
                     (res.get("error") or "")[:2000] or None))
    conn.commit()


def db_size_mb(conn):
    with conn.cursor() as cur:
        cur.execute("select pg_database_size(current_database()) / 1048576.0")
        return float(cur.fetchone()[0])


def current_raw_mb(conn, items):
    with conn.cursor() as cur:
        cur.execute("""select coalesce(sum(pg_total_relation_size(format('%%I.%%I', table_schema, table_name)::regclass)), 0) / 1048576.0
                       from information_schema.tables where (table_schema, table_name) in
                       (select * from unnest(%s::text[], %s::text[]))""",
                    ([i["schema"] for i in items], [i["table"] for i in items]))
        return float(cur.fetchone()[0])


# ----------------------------- Storage -----------------------------
def upload_raw_files(conn, load_id):
    url, key = _secret("SUPABASE_URL", False), _secret("SUPABASE_SECRET_KEY", False)
    if not (UPLOAD_FILES and url and key):
        print("ข้ามการอัปโหลดไฟล์เข้า Storage (ไม่มี SUPABASE_URL / SUPABASE_SECRET_KEY หรือ UPLOAD_FILES=False)")
        return []
    headers = {"apikey": key}
    if key.startswith("eyJ"):                         # legacy service_role (JWT) ต้องส่ง Authorization ด้วย
        headers["Authorization"] = f"Bearer {key}"
    files = sorted({p for pat in STORAGE_PATTERNS for p in glob.glob(pat, recursive=True) if os.path.isfile(p)})
    files = [p for p in files if "/sample_data/" not in p and "/.config/" not in p]
    done = []
    for p in files:
        size = os.path.getsize(p)
        if size > STORAGE_MAX_MB * 2 ** 20:
            print(f"  ข้าม {p}: {size / 2 ** 20:.1f} MB เกิน {STORAGE_MAX_MB} MB"); continue
        with open(p, "rb") as f:
            blob = f.read()
        sha = hashlib.sha256(blob).hexdigest()
        with conn.cursor() as cur:
            cur.execute("select 1 from meta.raw_file where sha256 = %s", (sha,))
            if cur.fetchone():
                continue
        source_key = None
        for rx, sk in STORAGE_SOURCE_HINTS:
            m = re.search(rx, p)
            if m:
                source_key = _ident(m.expand(sk)); break
        name = os.path.basename(p)
        obj = f"{source_key or 'unassigned'}/{sha[:12]}_{_ident(os.path.splitext(name)[0])}{os.path.splitext(name)[1].lower()}"
        ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
        r = requests.post(f"{url.rstrip('/')}/storage/v1/object/{STORAGE_BUCKET}/{quote(obj)}",
                          headers=dict(headers, **{"Content-Type": ctype, "x-upsert": "true"}), data=blob, timeout=120)
        if r.status_code >= 300:
            print(f"  อัปโหลดไม่สำเร็จ {p}: HTTP {r.status_code} {r.text[:200]}"); continue
        with conn.cursor() as cur:
            cur.execute("""insert into meta.raw_file (bucket, object_path, source_key, original_name, sha256, bytes,
                               content_type, load_id) values (%s, %s, %s, %s, %s, %s, %s, %s)
                           on conflict (sha256) do nothing""",
                        (STORAGE_BUCKET, obj, source_key, p, sha, size, ctype, load_id))
        conn.commit()
        done.append(obj)
    print(f"อัปโหลดไฟล์ใหม่เข้า Storage: {len(done)} ไฟล์ (ตรวจแล้ว {len(files)} ไฟล์ ไฟล์ซ้ำ sha256 ข้าม)")
    return done


# ----------------------------- main -----------------------------
def main():
    items = build_worklist()
    print(f"ตารางที่จะโหลด: {len(items)} (raw {sum(i['schema'] == 'raw' for i in items)}, meta {sum(i['schema'] == 'meta' for i in items)})")
    conn = connect()
    try:
        ensure_schema(conn)
        # ประเมินขนาดก่อนเขียน
        est = {}
        for it in items:
            d = _lookup_df(it["var"])
            if d is not None:
                est[it["var"]] = est_mb(prepare(d)[0])
        now_mb, replaced_mb = db_size_mb(conn), (current_raw_mb(conn, items) if RAW_MODE == "replace" else 0.0)
        after = now_mb - replaced_mb + sum(est.values())
        top = sorted(est.items(), key=lambda kv: -kv[1])[:5]
        print(f"ขนาด DB ตอนนี้ {now_mb:.1f} MB | คาดหลังโหลด ~{after:.1f} MB (งบ {DB_SIZE_BUDGET_MB} MB) | "
              "ใหญ่สุด: " + ", ".join(f"{k} {v:.1f}MB" for k, v in top))
        if after > DB_SIZE_BUDGET_MB:
            raise RuntimeError(f"คาดว่าจะเกินงบ {DB_SIZE_BUDGET_MB} MB: ใส่ตารางใหญ่ใน SKIP_TABLES หรือเพิ่มงบ")
        info = dict(python=platform.python_version(), pandas=pd.__version__, psycopg=psycopg.__version__,
                    colab="google.colab" in sys.modules)
        with conn.cursor() as cur:
            cur.execute("insert into meta.load_run (raw_mode, runtime_info, n_tables) values (%s, %s, %s) returning load_id",
                        (RAW_MODE, json.dumps(info), len(items)))
            load_id = cur.fetchone()[0]
        conn.commit()
        print("load_id =", load_id)
        n_ok = n_fail = 0
        for it in items:
            try:
                res = load_one(conn, it, load_id)
            except Exception as e:
                conn.rollback()
                res = dict(status="failed", error=f"{type(e).__name__}: {e}")
            record(conn, load_id, it, res)
            n_ok += res["status"] == "loaded"; n_fail += res["status"] == "failed"
            flag = {"loaded": "OK  ", "skipped": "SKIP", "failed": "FAIL"}[res["status"]]
            print(f"  {flag} {it['schema']}.{it['table']:<42} rows={res.get('rows_loaded', '-')!s:<8} "
                  f"{'schema changed ' if res.get('schema_changed') else ''}{res.get('error') or ''}")
        uploaded = upload_raw_files(conn, load_id)
        status = "success" if n_fail == 0 else ("partial" if n_ok else "failed")
        with conn.cursor() as cur:
            cur.execute("""update meta.load_run set finished_at = now(), status = %s, n_loaded = %s, n_failed = %s,
                           notes = %s where load_id = %s""",
                        (status, n_ok, n_fail, f"files uploaded: {len(uploaded)}", load_id))
        conn.commit()
        print(f"\nเสร็จ: load_id={load_id} status={status} โหลด {n_ok} ตาราง ล้มเหลว {n_fail} | "
              f"ขนาด DB {db_size_mb(conn):.1f} MB")
        print("ขั้นต่อไป: รัน 04_colab_validate.py (ตรวจ raw) แล้ว 03_colab_build_staging_mart.py")
        return load_id
    finally:
        conn.close()


LOAD_ID = main()
