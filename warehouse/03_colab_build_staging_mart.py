# =====================================================================
# 03_colab_build_staging_mart.py  |  raw -> staging (รายสัปดาห์) และ (ทางเลือก, ปิดไว้) -> mart
# รันใน Google Colab หลัง 02_colab_load_raw.py (ไม่ต้องรัน notebook เดิมซ้ำ อ่านจาก Supabase อย่างเดียว)
# Secrets: SUPABASE_DB_URL (Session pooler, port 5432)
#
# ค่าเริ่มต้น BUILD_MART = False: สร้างเฉพาะ staging เท่านั้น mart ยังว่างจนกว่าจะทำ EDA / feature selection / feature engineering เสร็จ
#   เหตุผล: staging แค่จัดหน่วยเวลา (รวมเป็นรายสัปดาห์) ยังไม่ได้ clean (outlier/ค่าว่าง) ไม่ได้ transform และไม่ได้เลือกฟีเจอร์
#   โค้ด mart ด้านล่างเป็นเพียงการ "ต่อทุกคอลัมน์เข้าด้วยกัน" (ไม่ใช่ชุดข้อมูลที่เลือกแล้ว) ตั้ง BUILD_MART = True เฉพาะเมื่ออยากได้ตารางเตรียมสำหรับสำรวจ
#   เมื่อ EDA เสร็จ ให้แก้ build_mart() ให้ใส่เฉพาะฟีเจอร์ที่เลือกและ transform ที่ตัดสินใจแล้ว (fit ด้วย split = 'train' เท่านั้น)
#
# staging.wk_<ตาราง raw> : 1 แถว = 1 สัปดาห์ (เริ่มวันจันทร์) x หมวด (เช่น channel) ถ้าตารางเป็นแบบ long
#   - รายวัน/รายชั่วโมง -> รวมเป็นสัปดาห์ ตามกฎคอลัมน์ (sum / mean / max+days) บันทึกกฎทุกคอลัมน์ใน meta.staging_column
#   - รายเดือน/รายปี/เป็นช่วง -> แตกเป็นรายวันก่อน: ค่าสะสม (spend, orders) หารตามจำนวนวันของช่วง
#     ค่าระดับ (ราคา อัตรา ประชากร) ใช้ค่าเดิมตั้งแต่วันที่ของแถวไปจนถึงแถวถัดไป (ไม่ย้อนเวลา) แล้วรวมเป็นสัปดาห์
#   - ตาราง benchmark / ไม่มีวันที่ / irregular ไม่เข้า staging (เป็น prior ของ sim ไม่ใช่ time series)
# mart.feature_weekly  : ทุกฟีเจอร์แบบ long (feature_id, week_start, value) เก็บเฉพาะค่าที่ไม่ว่าง ดูชื่อใน mart.v_feature_weekly
# mart.mmm_weekly      : ตารางกว้าง 1 แถว = 1 สัปดาห์เต็ม target = รายได้รวมรายสัปดาห์ + spend/impressions/clicks + ฟีเจอร์
# mart.v_mmm_train / v_mmm_valid / v_mmm_test : แบ่งตาม meta.split_config
#
# กันข้อมูลรั่ว: ไม่ scale ไม่เติมค่าว่าง ไม่ใช้ค่าเฉลี่ยทั้งชุด ไม่ใช้หน้าต่างกึ่งกลาง ไม่ bfill
#   ฟีเจอร์ที่ "คงที่หรือว่างทั้งหมดในช่วง train" ถูกตัดจากตารางกว้าง (ตัดสินจาก train อย่างเดียว) แต่ยังอยู่ใน feature_weekly
# =====================================================================
import os, re, sys, json, time, hashlib, subprocess

try:
    import psycopg
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "psycopg[binary]>=3.1"])
    import psycopg
from psycopg import sql
import numpy as np
import pandas as pd

# ----------------------------- ตั้งค่า -----------------------------
BUILD_MART = False                                          # False = สร้างเฉพาะ staging (mart ว่างไว้รอ EDA/feature selection)
TARGET = ("pysimmmulator_daily", "total_revenue")          # (ตาราง raw, คอลัมน์) ของ target
MEDIA_RX = r"_(spend|impressions|clicks)$"                 # คอลัมน์ media จากตาราง target
STAGING_SKIP = {                                            # ตาราง raw ที่ไม่เข้า staging + เหตุผล
    "experiment_unit_daily": "ข้อมูล lift test ระดับหน่วยทดลอง ใช้ calibrate ไม่ใช่ฟีเจอร์รายสัปดาห์",
    "weather_hourly": "มี weather_daily แล้ว", "weather_hourly_api": "ข้อมูลดิบซ้ำกับ weather_hourly",
    "weather_daily_api": "ข้อมูลดิบซ้ำกับ weather_daily (ฉบับแปลงชนิดแล้ว)",
}
STAGING_DATE_OVERRIDES = {                                  # ตารางที่ไม่มีคอลัมน์ datetime: (คอลัมน์, รูปแบบ, grain)
    "planned_budget_monthly": ("month", "%Y-%m", "monthly"),
    "share_of_voice_yearly": ("year", "%Y", "yearly"),
}
AGG_OVERRIDES = {}                                          # {("ตาราง raw", "คอลัมน์"): "sum" | "mean" | "max" | "drop"}
MAX_KEY_CARDINALITY = 100
WIDE_MAX_COLS = 900                                         # 1 แถวของ Postgres ต้องไม่เกิน ~8 KB (double 8 ไบต์ x ~1,000 คอลัมน์)
MART_FULL_WEEKS_ONLY = True                                 # ตัดสัปดาห์แรก/สุดท้ายที่ target มีไม่ครบ 7 วัน

NOTE_RX = re.compile(r"(note|source|url|assumption|missing|load_mode|active_events|description|comment|status|unit$|label)", re.I)
ID_RX = re.compile(r"^(year|year_be|month|month_num|day|dow|weekday|week|week_of_year|iso_week|iso_year|doy|quarter|"
                   r"days_in_month|days_in_year|n_days|sim_days|.*_code|.*_id|id|.*_num)$", re.I)
SUM_RX = re.compile(r"(_sum$|precipitation|rain|snowfall|_hours$|sunshine_duration|daylight_duration)", re.I)
MEAN_RX = re.compile(r"(rate|ratio|share|pct|percent|ctr|cpc|cpm|cpa|cpv|cpl|cpi|roas|roi|aov|price|index|frequency|"
                     r"temperature|temp_|humidity|pm2|pm10|_mean|mean_|median|avg|_per_|^per_|utilization|prob|wind|"
                     r"pressure|cloud|dew|apparent|population|audience|n_stations|streak|discount|level|_7d$|"
                     r"multiplier|position|score|weight|reach|units_per|elasticity|sov|_z$)", re.I)
KEY_CODE_RX = re.compile(r"^(.*_code|.*_id)$", re.I)
ASOF_RX = re.compile(r"(as_of|data_date|snapshot|anchor)", re.I)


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
                           application_name="mmm_colab_build")
    with conn.cursor() as cur:
        cur.execute("set statement_timeout = 0; set timezone = 'UTC'")
    conn.commit()
    return conn


def q(conn, query, params=None):
    with conn.cursor() as cur:
        cur.execute(query, params)
        cols = [d.name for d in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)


def _ident(name, maxlen=63):
    s = re.sub(r"[^0-9a-zA-Z_]+", "_", str(name)).strip("_").lower()
    s = re.sub(r"_+", "_", s) or "col"
    if s[0].isdigit():
        s = "c_" + s
    if len(s) > maxlen:
        s = s[: maxlen - 7].rstrip("_") + "_" + hashlib.md5(str(name).encode()).hexdigest()[:6]
    return s


# ----------------------------- เขียน DataFrame -> ตาราง -----------------------------
def _pg_type(s):
    if pd.api.types.is_bool_dtype(s.dtype):
        return "boolean"
    if pd.api.types.is_integer_dtype(s.dtype):
        return "bigint"
    if pd.api.types.is_float_dtype(s.dtype):
        return "double precision"
    if pd.api.types.is_datetime64_any_dtype(s.dtype):
        return "date"
    return "text"


def write_table(conn, schema, table, df, pk=None, comment=None):
    """drop + create + COPY ใน transaction เดียว (staging/mart สร้างใหม่ได้เสมอจากชั้นก่อนหน้า)"""
    d = df.copy()
    types = {c: _pg_type(d[c]) for c in d.columns}
    for c, t in types.items():
        if t == "date":
            d[c] = pd.to_datetime(d[c]).dt.strftime("%Y-%m-%d")
    defs = [sql.SQL("{} {}").format(sql.Identifier(c), sql.SQL(t)) for c, t in types.items()]
    if pk:
        defs.append(sql.SQL("primary key ({})").format(sql.SQL(", ").join(map(sql.Identifier, pk))))
    ident = sql.SQL("{}.{}").format(sql.Identifier(schema), sql.Identifier(table))
    with conn.cursor() as cur:
        cur.execute(sql.SQL("drop table if exists {} cascade").format(ident))
        cur.execute(sql.SQL("create table {} ({})").format(ident, sql.SQL(", ").join(defs)))
        cur.execute(sql.SQL("alter table {} enable row level security").format(ident))
        if comment:
            cur.execute(sql.SQL("comment on table {} is {}").format(ident, sql.Literal(comment)))
        stmt = sql.SQL("copy {} ({}) from stdin with (format csv, null '\\N')").format(
            ident, sql.SQL(", ").join(map(sql.Identifier, d.columns)))
        with cur.copy(stmt) as cp:
            for i in range(0, len(d), 50_000):
                cp.write(d.iloc[i:i + 50_000].to_csv(index=False, header=False, na_rep="\\N"))


# ----------------------------- อ่าน raw -----------------------------
def read_raw(conn, table, append_mode):
    where = sql.SQL("")
    if append_mode:
        where = sql.SQL(" where _load_id = (select max(_load_id) from raw.{})").format(sql.Identifier(table))
    with conn.cursor() as cur:
        cur.execute(sql.SQL("select * from raw.{}").format(sql.Identifier(table)) + where +
                    sql.SQL(" order by _row_num"))
        cols = [d.name for d in cur.description]
        df = pd.DataFrame(cur.fetchall(), columns=cols)
    return df.drop(columns=[c for c in df.columns if c.startswith("_")])


def _is_flag(s):
    if pd.api.types.is_bool_dtype(s.dtype):
        return True
    v = pd.to_numeric(s, errors="coerce").dropna()
    return len(v) > 0 and set(np.unique(v)).issubset({0, 1})


def choose_keys(df, date_col):
    """หาชุดคอลัมน์หมวดที่เล็กที่สุดที่ทำให้ (วันที่ + หมวด) ไม่ซ้ำ (ลองทีละ 1, 2, 3 คอลัมน์ ข้อความก่อนรหัส)"""
    from itertools import combinations
    if not df.duplicated([date_col]).any():
        return []
    cands = []
    for c in df.columns:
        if c == date_col:
            continue
        s = df[c]
        nun = s.nunique(dropna=True)
        if nun <= 1 or nun > MAX_KEY_CARDINALITY:
            continue
        is_text = not pd.api.types.is_numeric_dtype(s.dtype) and not pd.api.types.is_datetime64_any_dtype(s.dtype)
        if is_text and not NOTE_RX.search(c):
            cands.append((0, nun, c))
        elif pd.api.types.is_integer_dtype(s.dtype) and KEY_CODE_RX.match(c):
            cands.append((1, nun, c))
    cands = [c for _, _, c in sorted(cands)][:12]
    for k in (1, 2, 3):
        for combo in combinations(cands, k):
            if not df.duplicated([date_col, *combo]).any():
                return list(combo)
    return cands[:3]          # ยังซ้ำ: รวมแถวซ้ำด้วยกฎคอลัมน์ (validate จะเตือน)


def column_rules(df, raw_table, date_col, keys, asof, weekly_src):
    rules = {}
    for c in df.columns:
        if c == date_col or c in keys:
            continue
        s = df[c]
        o = AGG_OVERRIDES.get((raw_table, c))
        if o:
            rules[c] = (o, "AGG_OVERRIDES")
        elif not (pd.api.types.is_numeric_dtype(s.dtype) or pd.api.types.is_bool_dtype(s.dtype)):
            rules[c] = ("drop", "ข้อความ/หมายเหตุ ไม่ใช่ตัวเลข")
        elif ID_RX.match(c):
            rules[c] = ("drop", "คอลัมน์รหัส/ปฏิทิน")
        elif s.notna().sum() == 0:
            rules[c] = ("drop", "ว่างทั้งคอลัมน์")
        elif _is_flag(s):
            rules[c] = ("max", "flag 0/1: มีอย่างน้อย 1 วันในสัปดาห์") if weekly_src else ("flag", "flag 0/1: max + จำนวนวัน")
        elif asof:
            rules[c] = ("mean", "ค่าระดับ ณ วันที่ (as-of) ใช้ค่าล่าสุดที่รู้แล้ว")
        elif SUM_RX.search(c):
            rules[c] = ("sum", "ปริมาณสะสม (ชื่อคอลัมน์)")
        elif MEAN_RX.search(c):
            rules[c] = ("mean", "อัตรา/ราคา/ค่าระดับ (ชื่อคอลัมน์)")
        else:
            rules[c] = ("sum", "ค่าเริ่มต้นของตัวเลข = ปริมาณสะสม")
    return rules


def expand_to_daily(df, date_col, keys, rules):
    """แถวรายเดือน/รายปี/ช่วง -> รายวัน จากวันที่ของแถวไปจนถึงวันก่อนแถวถัดไป (ไม่ย้อนเวลา)"""
    out = []
    groups = df.groupby(keys, dropna=False, sort=False) if keys else [((), df)]
    for _, g in groups:
        g = g.sort_values(date_col).drop_duplicates(date_col, keep="last")
        dates = pd.to_datetime(g[date_col]).dt.normalize()
        step = dates.diff().dt.days.median() if len(dates) > 1 else 30
        nxt = dates.shift(-1).fillna(dates.iloc[-1] + pd.Timedelta(days=int(step if pd.notna(step) else 30)))
        lens = (nxt - dates).dt.days.clip(lower=1).astype(int)
        rep = g.loc[g.index.repeat(lens.values)].copy()
        offs = np.concatenate([np.arange(n) for n in lens.values])
        rep[date_col] = np.repeat(dates.values, lens.values) + pd.to_timedelta(offs, unit="D")
        L = np.repeat(lens.values, lens.values)
        for c, (agg, _) in rules.items():
            if agg == "sum":
                rep[c] = pd.to_numeric(rep[c], errors="coerce") / L
        out.append(rep)
    return pd.concat(out, ignore_index=True)


def to_weekly(daily, date_col, keys, rules, weekly_src):
    d = daily.copy()
    d["_day"] = pd.to_datetime(d[date_col]).dt.normalize()
    d["week_start"] = d["_day"] - pd.to_timedelta(d["_day"].dt.weekday, unit="D")
    gb = d.groupby(["week_start"] + keys, dropna=False, sort=True)
    parts = {"days_in_week_observed": gb["_day"].nunique() if not weekly_src else gb["_day"].size() * 0 + 7}
    meta = {}
    for c, (agg, why) in rules.items():
        if agg == "drop":
            continue
        v = pd.to_numeric(d[c].astype("float64") if pd.api.types.is_bool_dtype(d[c].dtype) else d[c], errors="coerce")
        g = v.groupby([d[k] for k in ["week_start"] + keys], dropna=False, sort=True)
        if agg == "flag":
            parts[c] = g.max(); meta[c] = ("max", c, why)
            parts[f"{c}__days"] = g.sum(min_count=1); meta[f"{c}__days"] = ("days", c, why)
        elif agg == "sum":
            parts[c] = g.sum(min_count=1); meta[c] = ("sum", c, why)
        elif agg == "mean":
            parts[c] = g.mean(); meta[c] = ("mean", c, why)
        elif agg == "max":
            parts[c] = g.max(); meta[c] = ("max", c, why)
    w = pd.DataFrame(parts).reset_index()
    w.columns = [str(c) for c in w.columns]
    return w, meta


def build_staging(conn, build_id, append_mode):
    src = q(conn, "select source_key, grain, date_col, is_synthetic, method from meta.source order by source_key")
    rawcols = q(conn, "select source_key, column_name, original_name from meta.raw_column")
    colmap = {(r.source_key, r.original_name): r.column_name for r in rawcols.itertuples()}
    built, n_fail = [], 0
    with conn.cursor() as cur:
        cur.execute("delete from meta.staging_column"); cur.execute("delete from meta.staging_table")
    conn.commit()
    for s in src.itertuples():
        t = s.source_key
        stg = _ident(f"wk_{t}")
        grain, date_orig = s.grain, s.date_col
        status, reason, keys, n_rows, wk = "skipped", None, [], None, (None, None)
        try:
            exists = q(conn, "select to_regclass(%s) is not null as ok", (f"raw.{t}",)).ok[0]
            if not exists:
                reason = "ไม่มีตารางใน raw"
            elif t in STAGING_SKIP:
                reason = STAGING_SKIP[t]
            else:
                ovr = STAGING_DATE_OVERRIDES.get(t)
                if ovr:
                    date_orig, grain = ovr[0], ovr[2]
                if grain not in ("daily", "hourly", "weekly", "monthly", "quarterly", "yearly") or not date_orig:
                    reason = f"grain = {grain}: ตาราง benchmark/ไม่มีวันที่/irregular ไม่ใช่ time series รายสัปดาห์"
                else:
                    df = read_raw(conn, t, append_mode)
                    dcol = colmap.get((t, date_orig), _ident(date_orig))
                    if ovr:
                        df[dcol] = pd.to_datetime(df[dcol].astype(str), format=ovr[1], errors="coerce")
                    df[dcol] = pd.to_datetime(df[dcol], errors="coerce")
                    if getattr(df[dcol].dt, "tz", None) is not None:
                        df[dcol] = df[dcol].dt.tz_convert("Asia/Bangkok").dt.tz_localize(None)
                    df = df[df[dcol].notna()]
                    if grain == "hourly":
                        df[dcol] = df[dcol].dt.normalize()
                    keys = choose_keys(df, dcol) if grain != "hourly" else choose_keys(df.drop_duplicates(), dcol)
                    weekly_src = grain == "weekly"
                    asof = bool(ASOF_RX.search(date_orig))
                    rules = column_rules(df, t, dcol, keys, asof, weekly_src)
                    if grain in ("monthly", "quarterly", "yearly"):
                        df = expand_to_daily(df, dcol, keys, rules)
                    w, cmeta = to_weekly(df, dcol, keys, rules, weekly_src)
                    write_table(conn, "staging", stg, w, pk=["week_start"] + keys,
                                comment=f"weekly from raw.{t} (grain {grain}{', as-of' if asof else ''}); keys: {keys}")
                    with conn.cursor() as cur:
                        rows = [(stg, k, t, k, "key", "หมวด/คีย์", build_id) for k in keys]
                        rows += [(stg, c, t, srcc, agg, why, build_id) for c, (agg, srcc, why) in cmeta.items()]
                        rows += [(stg, f"(dropped) {c}", t, c, "drop", why, build_id)
                                 for c, (agg, why) in rules.items() if agg == "drop"]
                        cur.executemany("""insert into meta.staging_column (staging_table, column_name, source_table,
                                           source_column, agg, rule_reason, build_id) values (%s,%s,%s,%s,%s,%s,%s)""", rows)
                    conn.commit()
                    status, n_rows = "built", len(w)
                    wk = (w["week_start"].min().date(), w["week_start"].max().date())
                    built.append(stg)
        except Exception as e:
            conn.rollback()
            status, reason, n_fail = "failed", f"{type(e).__name__}: {e}"[:1000], n_fail + 1
        with conn.cursor() as cur:
            cur.execute("""insert into meta.staging_table (staging_table, source_table, source_grain, status, reason,
                               category_keys, n_rows, week_min, week_max, is_synthetic, build_id)
                           values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                        (stg, t, grain, status, reason, keys, n_rows, wk[0], wk[1],
                         None if pd.isna(s.is_synthetic) else bool(s.is_synthetic), build_id))
        conn.commit()
        print(f"  {status:<7} staging.{stg:<40} {'' if n_rows is None else f'rows={n_rows} '}{'keys=' + str(keys) if keys else ''} {reason or ''}")
    return built, n_fail


# ----------------------------- mart -----------------------------
def build_mart(conn, build_id):
    tgt_stg = _ident(f"wk_{TARGET[0]}")
    tables = q(conn, """select st.staging_table, st.source_table, st.category_keys, st.is_synthetic, s.method
                        from meta.staging_table st left join meta.source s on s.source_key = st.source_table
                        where st.status = 'built' order by st.staging_table""")
    if tgt_stg not in set(tables.staging_table):
        raise RuntimeError(f"ไม่พบ staging.{tgt_stg} (target) ตรวจว่าโหลด raw.{TARGET[0]} แล้ว")
    cmeta = q(conn, "select staging_table, column_name, source_column, agg from meta.staging_column where agg not in ('key','drop')")
    tgt = q(conn, sql.SQL("select week_start, days_in_week_observed as n_days, {} as y from staging.{}").format(
        sql.Identifier(TARGET[1]), sql.Identifier(tgt_stg)).as_string(conn))
    tgt["week_start"] = pd.to_datetime(tgt["week_start"])
    if MART_FULL_WEEKS_ONLY:
        tgt = tgt[tgt["n_days"] == 7]
    spine = pd.DatetimeIndex(sorted(tgt["week_start"]))
    splits = q(conn, "select split_name, start_week, end_week from meta.split_config")
    split = pd.Series(pd.NA, index=spine, dtype="object")
    for r in splits.itertuples():
        split[(spine >= pd.Timestamp(r.start_week)) & (spine <= pd.Timestamp(r.end_week))] = r.split_name
    is_train = (split == "train").to_numpy()

    feats, fmeta = {}, []
    for tb in tables.itertuples():
        keys = list(tb.category_keys or [])
        w = q(conn, sql.SQL("select * from staging.{}").format(sql.Identifier(tb.staging_table)).as_string(conn))
        w["week_start"] = pd.to_datetime(w["week_start"])
        cm = cmeta[cmeta.staging_table == tb.staging_table].set_index("column_name")
        value_cols = [c for c in w.columns if c in cm.index]
        if keys:
            w["_cat"] = w[keys].astype(str).agg(lambda r: ",".join(f"{k}={v}" for k, v in zip(keys, r)), axis=1)
            groups = w.groupby("_cat", sort=True)
        else:
            groups = [(None, w)]
        for cat, g in groups:
            g = g.set_index("week_start")
            for c in value_cols:
                name = f"{tb.staging_table}.{c}" + (f"[{cat}]" if cat else "")
                ser = pd.to_numeric(g[c], errors="coerce").astype("float64").reindex(spine)
                if tb.staging_table == tgt_stg and c == TARGET[1] and not cat:
                    role = "target"
                elif tb.staging_table == tgt_stg and re.search(MEDIA_RX, c) and not cat:
                    role = "media"
                else:
                    role = "feature"
                feats[name] = ser
                fmeta.append(dict(feature=name, staging_table=tb.staging_table, source_table=tb.source_table,
                                  source_column=cm.loc[c, "source_column"], agg=cm.loc[c, "agg"], category=cat,
                                  is_synthetic=None if pd.isna(tb.is_synthetic) else bool(tb.is_synthetic),
                                  method=tb.method, role=role))
    fm = pd.DataFrame(fmeta)
    fm["feature_id"] = np.arange(1, len(fm) + 1)
    X = pd.DataFrame(feats, index=spine)

    # long table: ทุกฟีเจอร์ ค่าที่ไม่ว่างเท่านั้น
    long = X.rename_axis("week_start").reset_index().melt(id_vars="week_start", var_name="feature", value_name="value")
    long = long[long["value"].notna()]
    long["feature_id"] = long["feature"].map(dict(zip(fm["feature"], fm["feature_id"])))
    long = long[["feature_id", "week_start", "value"]]
    with conn.cursor() as cur:
        cur.execute("truncate mart.feature_weekly")
        with cur.copy("copy mart.feature_weekly (feature_id, week_start, value) from stdin with (format csv)") as cp:
            for i in range(0, len(long), 100_000):
                part = long.iloc[i:i + 100_000].copy()
                part["week_start"] = part["week_start"].dt.strftime("%Y-%m-%d")
                cp.write(part.to_csv(index=False, header=False))
    conn.commit()

    # wide table: target + media + ฟีเจอร์ที่มีความแปรปรวนในช่วง train (ตัดสินจาก train เท่านั้น)
    Xtr = X[is_train]
    usable = Xtr.notna().any() & (Xtr.nunique(dropna=True) > 1)
    order = {"target": 0, "media": 1, "feature": 2}
    fm["_o1"] = fm["role"].map(order)
    fm["_o2"] = fm["is_synthetic"].map({False: 0, True: 1}).fillna(2)
    fm["usable"] = fm["feature"].map(usable).fillna(False) | fm["role"].isin(["target", "media"])
    pick = fm[fm["usable"]].sort_values(["_o1", "_o2", "feature"]).head(WIDE_MAX_COLS - 3)
    used, wide_names = {"week_start", "split", "target_revenue"}, {}
    for f, role in zip(pick["feature"], pick["role"]):
        if role == "target":
            wide_names[f] = "target_revenue"; continue
        base = f.split(".", 1)[1] if role == "media" else f.replace("wk_", "", 1)
        n = _ident(base)
        if n in used:
            n = _ident(base + "_" + hashlib.md5(f.encode()).hexdigest()[:6])
        used.add(n); wide_names[f] = n
    fm["wide_column"] = fm["feature"].map(wide_names)
    wide = pd.DataFrame({"week_start": spine, "split": split.values})
    for f, n in wide_names.items():
        wide[n] = X[f].values
    cols = ["week_start", "split", "target_revenue"] + [c for c in wide.columns if c not in ("week_start", "split", "target_revenue")]
    wide = wide[cols]
    write_table(conn, "mart", "mmm_weekly", wide, pk=["week_start"],
                comment="MMM weekly dataset (target_revenue = weekly sum of pysimmmulator total_revenue). "
                        "No scaling/imputation: fit transforms on split='train' only. Column origin: meta.mart_feature")
    with conn.cursor() as cur:
        for nm in ("train", "valid", "test"):
            cur.execute(sql.SQL("create or replace view mart.{} as select * from mart.mmm_weekly where split = {}").format(
                sql.Identifier(f"v_mmm_{nm}"), sql.Literal(nm)))
        cur.execute("delete from meta.mart_feature")
        cur.executemany("""insert into meta.mart_feature (feature_id, feature, wide_column, staging_table, source_table,
                           source_column, agg, category, is_synthetic, method, role, build_id)
                           values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                        [(int(r.feature_id), r.feature, r.wide_column if isinstance(r.wide_column, str) else None, r.staging_table,
                          r.source_table, r.source_column, r.agg, r.category,
                          None if pd.isna(r.is_synthetic) else bool(r.is_synthetic),
                          r.method if isinstance(r.method, str) else None, r.role, build_id)
                         for r in fm.itertuples()])
    conn.commit()
    n_cut = int(fm["usable"].sum() - len(pick))
    print(f"mart.feature_weekly: {len(fm)} ฟีเจอร์, {len(long):,} แถว | mart.mmm_weekly: {len(wide)} สัปดาห์ x {wide.shape[1]} คอลัมน์ "
          f"({spine.min().date()} .. {spine.max().date()})")
    print(f"  ไม่เข้าตารางกว้าง: คงที่/ว่างในช่วง train {int((~fm['usable']).sum())} ฟีเจอร์"
          + (f", เกินเพดาน {WIDE_MAX_COLS} คอลัมน์ {n_cut} ฟีเจอร์" if n_cut > 0 else "") + " (ยังอยู่ใน mart.feature_weekly)")
    print("  จำนวนสัปดาห์ต่อ split:", split.value_counts(dropna=False).to_dict())
    return len(wide)


def main():
    conn = connect()
    try:
        lr = q(conn, "select load_id, raw_mode from meta.load_run where status in ('success','partial') order by load_id desc limit 1")
        if lr.empty:
            raise RuntimeError("ยังไม่มีการโหลด raw ที่สำเร็จ: รัน 02_colab_load_raw.py ก่อน")
        load_id, append_mode = int(lr.load_id[0]), lr.raw_mode[0] == "append"
        res = {}
        layers = ("staging", "mart") if BUILD_MART else ("staging",)
        if not BUILD_MART:
            print("BUILD_MART = False: สร้างเฉพาะ staging (mart ยังไม่ถูกสร้าง รอ EDA / feature selection)")
        for layer in layers:
            with conn.cursor() as cur:
                cur.execute("insert into meta.build_run (layer, source_load_id) values (%s, %s) returning build_id",
                            (layer, load_id))
                bid = cur.fetchone()[0]
            conn.commit()
            print(f"\n=== {layer} (build_id={bid}, จาก load_id={load_id}) ===")
            try:
                if layer == "staging":
                    built, n_fail = build_staging(conn, bid, append_mode)
                    status, n, note = ("success" if n_fail == 0 else "partial"), len(built), None
                else:
                    n = build_mart(conn, bid); n_fail, status, note = 0, "success", f"weeks={n}"
            except Exception as e:
                conn.rollback()
                status, n, n_fail, note = "failed", 0, 1, f"{type(e).__name__}: {e}"[:1000]
                print("ล้มเหลว:", note)
            with conn.cursor() as cur:
                cur.execute("""update meta.build_run set finished_at = now(), status = %s, n_tables = %s, n_failed = %s,
                               notes = %s where build_id = %s""", (status, n, n_fail, note, bid))
            conn.commit()
            res[layer] = status
            if status == "failed":
                break
        print("\nผล:", res, "| ขั้นต่อไป: รัน 04_colab_validate.py แล้วทำ EDA จาก staging.wk_* ใน notebook")
    finally:
        conn.close()


main()
