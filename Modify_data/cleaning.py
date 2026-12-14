# Colab cell 0: !pip -q install "psycopg[binary]>=3.2" pyarrow

# %% Cell 1
import os as _clos
import re as _clre
import numpy as _clnp
import pandas as _clpd
import pandas as pd
from IPython.display import display, Markdown
import re
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import lsq_linear
import json
import os

# %% Cell 2
CL_TARGET_CANDIDATES = [                       # (ตาราง staging, คอลัมน์) เลือกตัวแรกที่มี
    ("wk_y_calibrated_weekly", "total_revenue_calibrated"),
    ("wk_y_calibrated_daily", "total_revenue_calibrated"),
    ("wk_pysimmmulator_daily", "total_revenue"),
]
CL_MEDIA_TABLE = "wk_pysimmmulator_daily"      # spend 5 ช่องทางมาจากตารางนี้
CL_MEDIA_RX = _clre.compile(r"^(.*)_spend$", _clre.I)
CL_SKIP_TABLES = {"wk_y_calibrated_weekly", "wk_y_calibrated_daily"}   # ตาราง y ไม่นำมาเป็น X
CL_FFILL_LIMIT = 13                            # เติมไปข้างหน้าได้ไม่เกิน 13 สัปดาห์ (~1 ไตรมาส)
CL_MIN_TRAIN_COVERAGE = 0.5                    # ช่วง train ต้องมีค่าอย่างน้อย 50% ของสัปดาห์
CL_OUTLIER_WINDOW, CL_OUTLIER_Z = 13, 5.0
CL_MAX_WIDE_COLS_PER_TABLE = 400               # กันตารางที่หมวดเยอะเกิน (รายงานถ้าเกิน)
CL_OUT_DIR = "/content/mmm_clean"

# FX บาทต่อดอลลาร์ ค่าเฉลี่ยรายปีของอัตรารายวัน: Federal Reserve G.5A via FRED AEXTHUS https://fred.stlouisfed.org/series/AEXTHUS
CL_FX_THB_PER_USD = {2015: 34.2415, 2016: 35.2635, 2017: 33.9134, 2018: 32.3035, 2019: 31.0419, 2020: 31.3070,
                     2021: 32.0052, 2022: 35.0500, 2023: 34.7841, 2024: 35.2845, 2025: 32.8619}
CL_RATIO_PCT_COLS = {"gross_margin_pct", "discount_pct", "competitor_discount_pct"}   # เวอร์ชันเก่าเก็บ 0-1
CL_SIGNED_RX = _clre.compile(r"(profit|margin|diff|delta|change|yoy|growth|_z$|zscore|anomaly|lift|roi|elastic|net_|trend|"
                             r"weeks_to|days_to|offset|lag|lead)", _clre.I)
CL_NONNEG_RX = _clre.compile(r"(spend|impression|click|conversion|order|revenue|sales|view|population|price|precip|rain|"
                             r"pm2|pm10|_hours$|duration|count|^n_|_days$|units|leads|reach|budget|cost|vat|cogs|shipping|"
                             r"pageview|views|visitors|devices|engagement|audience)", _clre.I)
CL_SHARE_RX = _clre.compile(r"(_share$|_rate$|^ctr$|_ctr$|probability|in_term_share)", _clre.I)
CL_PCT_RX = _clre.compile(r"(_pct$|_percent$)", _clre.I)
CL_LEAK_RX = _clre.compile(r"(impression|click|conversion|order|revenue|profit|roas|roi|cpa|cpc|cpm|cpv|cost_per|ctr|lead|"
                           r"view|engagement|reach|frequency|funnel|return|cogs|margin|shipping|clv|units|aov|vat|creative|"
                           r"total_cost|budget|sov|share_of_voice|spend|lift|experiment|sales|mix_share)", _clre.I)
CL_CONTROL_IN_SIM_RX = _clre.compile(r"(flag|promo|discount|price_index|is_|has_|launch|campaign_day|days_since)", _clre.I)

# %% Cell 3
def _cl_secret(name):
    val = None
    try:
        from google.colab import userdata
        try:
            val = userdata.get(name)
        except Exception:
            val = None
    except ImportError:
        pass
    val = val or _clos.environ.get(name)
    if not val:
        raise RuntimeError(f"ไม่พบ secret {name}: ตั้งใน Colab Secrets (ไอคอนกุญแจ) และเปิด Notebook access")
    return val

def cl_connect():
    import psycopg
    conn = psycopg.connect(_cl_secret("SUPABASE_DB_URL"), connect_timeout=30, prepare_threshold=None,
                           application_name="mmm_colab_clean")
    with conn.cursor() as cur:
        cur.execute("set statement_timeout = 0; set timezone = 'UTC'")
    conn.commit()
    return conn

def cl_q(conn, query, params=None):
    with conn.cursor() as cur:
        cur.execute(query, params)
        cols = [d.name for d in cur.description]
        return _clpd.DataFrame(cur.fetchall(), columns=cols)

def cl_load(conn):
    """คืน (meta dict, staging dict {ชื่อตาราง: DataFrame})"""
    meta = {
        "staging_table": cl_q(conn, "select * from meta.staging_table where status = 'built' order by staging_table"),
        "staging_column": cl_q(conn, "select staging_table, column_name, source_column, agg, rule_reason from meta.staging_column"),
        "source": cl_q(conn, "select source_key, method, is_synthetic, grain from meta.source"),
        "split_config": cl_q(conn, "select split_name, start_week, end_week from meta.split_config order by start_week"),
    }
    stg = {}
    for t in meta["staging_table"]["staging_table"]:
        stg[t] = cl_q(conn, f'select * from staging."{t}" order by week_start')
        print(f"  โหลด staging.{t:<45} {stg[t].shape}")
    return meta, stg

# ----------------------------- ฟังก์ชัน cleaning -----------------------------
_CL_REPORT = []

def _cl_rep(table, column, check, n, action, detail=""):
    _CL_REPORT.append({"table": table, "column": column, "check": check, "n_affected": int(n), "action": action, "detail": detail})

def _cl_name(s, maxlen=120):
    s = _clre.sub(r"[^0-9a-zA-Z_]+", "_", str(s)).strip("_").lower()
    return _clre.sub(r"_+", "_", s)[:maxlen] or "x"

def cl_spine(meta, stg):
    tgt = next(((t, c) for t, c in CL_TARGET_CANDIDATES if t in stg and c in stg[t].columns), None)
    if tgt is None:
        raise RuntimeError(f"ไม่พบตาราง target ใดเลยใน staging: {CL_TARGET_CANDIDATES}")
    if tgt[0] == "wk_pysimmmulator_daily":
        print("เตือน: ไม่พบ y ที่ปรับ baseline (แผน B) ใน staging -> ใช้ total_revenue เดิมของ sim "
              "(โหลด y_calibrated_weekly_df เข้า raw แล้ว build staging ใหม่ ถ้าต้องการแผน B)")
    t = stg[tgt[0]].copy()
    t["week_start"] = _clpd.to_datetime(t["week_start"])
    full = t["days_in_week_observed"] == 7 if "days_in_week_observed" in t else _clpd.Series(True, index=t.index)
    _cl_rep(tgt[0], tgt[1], "partial_week", (~full).sum(), "drop_week", "สัปดาห์แรก/สุดท้ายที่ y ไม่ครบ 7 วัน")
    t = t[full]
    spine = t[["week_start"]].copy()
    spine["y"] = _clpd.to_numeric(t[tgt[1]], errors="coerce").values
    m = stg[CL_MEDIA_TABLE].copy()
    m["week_start"] = _clpd.to_datetime(m["week_start"])
    media_cols = [c for c in m.columns if CL_MEDIA_RX.match(c)]
    media = m[["week_start"] + media_cols].rename(columns={c: "spend_" + CL_MEDIA_RX.match(c).group(1).lower() for c in media_cols})
    spine = spine.merge(media, on="week_start", how="left")
    sc = meta["split_config"]
    spine["split"] = None
    for r in sc.itertuples():
        spine.loc[spine["week_start"].between(_clpd.Timestamp(r.start_week), _clpd.Timestamp(r.end_week)), "split"] = r.split_name
    n_out = spine["split"].isna().sum()
    _cl_rep("spine", "split", "week_outside_split", n_out, "drop_week" if n_out else "ok")
    spine = spine[spine["split"].notna()].sort_values("week_start").reset_index(drop=True)
    print(f"target = staging.{tgt[0]}.{tgt[1]} | {len(spine)} สัปดาห์ {spine.week_start.min().date()} -> {spine.week_start.max().date()} | "
          + ", ".join(f"{k} {v}" for k, v in spine["split"].value_counts().items()))
    return spine, tgt

def cl_sim_price_check(stg):
    """เตือนถ้า sim ยังใช้ราคาขนาดดอลลาร์ (ยังไม่ได้รันเซลล์ sim_config_thb_cell.py)"""
    m = stg.get(CL_MEDIA_TABLE)
    if m is None:
        return
    s, i = [c for c in m.columns if c.lower() == "facebook_spend"], [c for c in m.columns if c.lower() == "facebook_impressions"]
    if s and i and m[i[0]].sum() > 0:
        cpm = m[s[0]].sum() / m[i[0]].sum() * 1000
        if cpm < 30:
            print(f"เตือน: CPM Facebook ของ sim = {cpm:.2f} บาท (ขนาดดอลลาร์) -> impressions/clicks/conversions สูงเกินจริง ~33 เท่า "
                  "แก้ที่ต้นทาง: รันเซลล์ sim_config_thb_cell.py ต่อจาก CONFIG แล้วรัน notebook + 02 -> 03 ใหม่ "
                  "(spend, y และ ROI ไม่เปลี่ยน คอลัมน์ที่กระทบเป็นกลุ่ม leakage ที่ไม่ใช้เป็น X อยู่แล้ว)")
            _cl_rep(CL_MEDIA_TABLE, "facebook_cpm", "sim_prices_usd_sized", 1, "warn_only", f"cpm={cpm:.2f}")

def cl_clean_table(name, df, keys, spine_weeks):
    d = df.copy()
    d["week_start"] = _clpd.to_datetime(d["week_start"])
    keys = [k for k in (keys or []) if k in d.columns]
    # 1) แถวซ้ำ / key ซ้ำ
    n_dup = d.duplicated().sum()
    if n_dup:
        d = d.drop_duplicates(); _cl_rep(name, "*", "duplicate_rows", n_dup, "drop")
    n_kdup = d.duplicated(["week_start"] + keys).sum()
    if n_kdup:
        d = d.drop_duplicates(["week_start"] + keys, keep="last"); _cl_rep(name, "*", "duplicate_keys", n_kdup, "keep_last")
    # 2) เหลือเฉพาะสัปดาห์ของ y + คอลัมน์ตัวเลข
    d = d[d["week_start"].isin(spine_weeks)]
    num = [c for c in d.columns if c not in ["week_start", "days_in_week_observed"] + keys
           and (_clpd.api.types.is_numeric_dtype(d[c]) or _clpd.api.types.is_bool_dtype(d[c]))]
    d = d[["week_start"] + keys + num].copy()
    for c in num:
        d[c] = _clpd.to_numeric(d[c].astype("float64") if _clpd.api.types.is_bool_dtype(d[c]) else d[c], errors="coerce")
    # 3) หน่วย
    for c in list(num):
        if _clre.search(r"(daylight|sunshine)_duration$", c):
            new = c.replace("_duration", "_hours")
            d[new] = d.pop(c) / 3600; num[num.index(c)] = new
            _cl_rep(name, c, "unit_seconds_to_hours", d[new].notna().sum(), "convert", f"-> {new}")
    gm_ratio = "gross_margin_pct" in d and d["gross_margin_pct"].abs().max() <= 1.0
    for c in num:
        if (c in CL_RATIO_PCT_COLS and d[c].abs().quantile(0.99) <= 1.0) or (c == "profit_margin_pct" and gm_ratio):
            d[c] = d[c] * 100; _cl_rep(name, c, "unit_ratio_to_pct", d[c].notna().sum(), "x100", "ให้ *_pct เป็น 0-100 ทุกตาราง")
    for c in list(num):
        if _clre.search(r"usd", c, _clre.I):
            fx = d["week_start"].dt.year.map(CL_FX_THB_PER_USD)
            new = _clre.sub(r"usd", "thb", c, flags=_clre.I)
            d[new] = d.pop(c) * fx; num[num.index(c)] = new
            _cl_rep(name, c, "unit_usd_to_thb", d[new].notna().sum(), "convert", "FX รายปี FRED AEXTHUS")
    # 4) ค่าที่เป็นไปไม่ได้ -> ว่าง
    for c in num:
        s = d[c]
        bad = _clpd.Series(False, index=d.index)
        if CL_NONNEG_RX.search(c) and not CL_SIGNED_RX.search(c):
            bad |= s < 0
        if CL_SHARE_RX.search(c) and not CL_SIGNED_RX.search(c):
            bad |= (s < 0) | (s > 1 + 1e-9)
        if CL_PCT_RX.search(c) and not CL_SIGNED_RX.search(c):
            bad |= (s < 0) | (s > 100 + 1e-9)
        if _clre.search(r"temperature|temp_", c):
            bad |= (s < -10) | (s > 50)
        if _clre.search(r"humidity", c):
            bad |= (s < 0) | (s > 100)
        if bad.any():
            d.loc[bad, c] = _clnp.nan
            _cl_rep(name, c, "impossible_value", bad.sum(), "set_nan", f"ตัวอย่าง {s[bad].head(3).round(4).tolist()}")
    # 5) กางหมวดเป็นคอลัมน์
    short = _cl_name(name[3:] if name.startswith("wk_") else name, 40)
    if keys:
        d["_k"] = d[keys].astype(str).agg("_".join, axis=1).map(lambda v: _cl_name(v, 40))
        w = d.pivot_table(index="week_start", columns="_k", values=num, aggfunc="first", dropna=False)
        w.columns = [f"{short}__{c}__{k}" for c, k in w.columns]
    else:
        w = d.set_index("week_start")[num]
        w.columns = [f"{short}__{c}" for c in num]
    if w.shape[1] > CL_MAX_WIDE_COLS_PER_TABLE:
        _cl_rep(name, "*", "too_many_wide_columns", w.shape[1], "kept", f"> {CL_MAX_WIDE_COLS_PER_TABLE} ลองยุบหมวดก่อน feature selection")
    src = {col: (name, col.split("__")[1]) for col in w.columns}
    return w, src

def cl_missing_and_prune(wide, split, protect):
    train = (split == "train").values
    out, flags = wide.copy(), {}
    for c in [c for c in wide.columns if c not in protect]:
        s = out[c]
        if s.notna().sum() == 0:
            out = out.drop(columns=c); _cl_rep(c.split("__")[0], c, "all_null", len(s), "drop_column"); continue
        cov = s[train].notna().mean() if train.any() else 0.0
        if cov < CL_MIN_TRAIN_COVERAGE:
            out = out.drop(columns=c); _cl_rep(c.split("__")[0], c, "low_train_coverage", int((~s[train].notna()).sum()),
                                               "drop_column", f"train coverage {cov:.0%}"); continue
        first = s.first_valid_index()
        lead = s.loc[:first].isna().sum() - 1 if first is not None else 0
        filled = s.ffill(limit=CL_FFILL_LIMIT)
        imp = s.isna() & filled.notna()
        if imp.any():
            out[c] = filled; flags[f"{c}__imputed"] = imp.astype("int8")
            _cl_rep(c.split("__")[0], c, "ffill_gap", imp.sum(), "ffill", f"limit {CL_FFILL_LIMIT} สัปดาห์ ไม่มี bfill")
        left = out[c].isna().sum()
        if lead > 0:
            _cl_rep(c.split("__")[0], c, "leading_null", lead, "keep_nan", "ก่อนแหล่งข้อมูลเริ่ม: ห้ามเติมย้อนหลัง จัดการตอน transform")
        if left - max(lead, 0) > 0:
            _cl_rep(c.split("__")[0], c, "gap_longer_than_limit", left - max(lead, 0), "keep_nan")
        if out.loc[train, c].nunique(dropna=True) <= 1:
            out = out.drop(columns=c); flags.pop(f"{c}__imputed", None)
            _cl_rep(c.split("__")[0], c, "constant_in_train", len(s), "drop_column")
    # คอลัมน์ซ้ำกันทุกค่า (เช่น spend ที่ถูกคัดลอกไปหลายตาราง)
    cand = [c for c in out.columns if c not in protect]
    h = {}
    for c in protect + cand:
        if c not in out or not _clpd.api.types.is_numeric_dtype(out[c]):
            continue
        key = _clpd.util.hash_pandas_object(out[c].round(6), index=False).sum()
        if key in h and out[c].round(6).equals(out[h[key]].round(6)):
            if c not in protect:
                out = out.drop(columns=c); flags.pop(f"{c}__imputed", None)
                _cl_rep(c.split("__")[0], c, "duplicate_of_column", len(out), "drop_column", f"= {h[key]}")
        else:
            h.setdefault(key, c)
    if flags:
        out = _clpd.concat([out, _clpd.DataFrame(flags, index=out.index)], axis=1)
    return out

def cl_outliers(wide, cols):
    rows = []
    for c in cols:
        s = wide[c]
        if s.nunique(dropna=True) <= 2:
            continue
        past = s.shift(1).rolling(CL_OUTLIER_WINDOW, min_periods=6)            # 13 สัปดาห์ก่อนหน้า ไม่รวมสัปดาห์นี้
        med = past.median()
        mad = past.apply(lambda x: _clnp.nanmedian(_clnp.abs(x - _clnp.nanmedian(x))), raw=True)
        mad = mad.where(mad > 1e-12, _clnp.nan).fillna((med.abs() * 0.01).where(med.abs() > 0))
        z = 0.6745 * (s - med) / mad
        hit = z.abs() > CL_OUTLIER_Z
        for ts in s.index[hit.fillna(False).values]:
            rows.append({"column": c, "week_start": ts, "value": s[ts], "trailing_median": med[ts], "robust_z": round(float(z[ts]), 2)})
    return _clpd.DataFrame(rows, columns=["column", "week_start", "value", "trailing_median", "robust_z"])

def _cl_unit(col):
    c = col.lower()
    rules = [(r"__imputed$", "flag 0/1"), (r"_pct$|_percent$", "% (0-100)"), (r"_share$|_rate$|ctr", "สัดส่วน 0-1"),
             (r"temperature|temp_", "°C"), (r"precip|rain", "mm"), (r"pm2|pm10", "µg/m³"), (r"_hours$", "ชั่วโมง"),
             (r"humidity", "%"), (r"index|multiplier|scaler", "ดัชนี (ไม่มีหน่วย)"), (r"__days$", "วัน (0-7)"),
             (r"^is_|__is_|has_|flag", "flag 0/1"),
             (r"spend|revenue|cost|price|budget|profit|cogs|clv|aov|cpm|cpc|cpa|cpv|vat|sales|thb|margin$|_value", "บาท"),
             (r"population|pageview|views|impression|click|conversion|order|units|leads|reach", "จำนวน")]
    for rx, u in rules:
        if _clre.search(rx, c):
            return u
    return ""

def cl_run():
    _CL_REPORT.clear()
    conn = cl_connect()
    try:
        meta, stg = cl_load(conn)
    finally:
        conn.close()
    globals()["cl_staging_raw"] = stg           # เก็บ staging ดิบไว้เทียบก่อน/หลัง clean
    return cl_build(meta, stg)

def cl_build(meta, stg):
    cl_sim_price_check(stg)
    spine, tgt = cl_spine(meta, stg)
    weeks = set(spine["week_start"])
    st = meta["staging_table"].set_index("staging_table")
    src_meta = meta["source"].set_index("source_key")
    parts, colsrc = [], {}
    for t, df in stg.items():
        if t in CL_SKIP_TABLES:
            continue
        keys = st.loc[t, "category_keys"] if t in st.index else []
        keys = list(keys) if isinstance(keys, (list, tuple, _clnp.ndarray)) else []
        w, src = cl_clean_table(t, df, keys, weeks)
        parts.append(w); colsrc.update(src)
    wide = spine.set_index("week_start")
    X = _clpd.concat(parts, axis=1).reindex(wide.index) if parts else _clpd.DataFrame(index=wide.index)
    # spend 5 ช่องทาง / y อยู่ใน spine แล้ว: ตัดสำเนาจากตาราง target ออก
    media_short = _cl_name(CL_MEDIA_TABLE[3:], 40)
    X = X.drop(columns=[c for c in X.columns if c.startswith(media_short + "__") and
                        (CL_MEDIA_RX.match(c.split("__")[1]) or c.split("__")[1] in ("total_revenue",))])
    wide = _clpd.concat([wide, X], axis=1)
    protect = ["y", "split"] + [c for c in wide.columns if c.startswith("spend_")]
    wide = cl_missing_and_prune(wide, wide["split"], protect)
    # บทบาท + หน่วย
    rows = []
    for c in wide.columns:
        base = c[:-len("__imputed")] if c.endswith("__imputed") else c
        t, col = colsrc.get(base, ("spine", base))
        method = ""
        sk = st.loc[t, "source_table"] if t in st.index else None
        if sk is not None and sk in src_meta.index:
            method = str(src_meta.loc[sk, "method"])
        if c == "y":
            role = "target"
        elif c in protect and c.startswith("spend_"):
            role = "media"
        elif c == "split":
            role = "split"
        elif c.endswith("__imputed"):
            role = "missing_flag"
        elif method in ("SIM_DERIVED", "SIMULATION") and not CL_CONTROL_IN_SIM_RX.search(col):
            role = "leakage_sim_outcome"
        elif CL_LEAK_RX.search(col) and method in ("SIM_DERIVED", "SIMULATION"):
            role = "leakage_sim_outcome"
        else:
            role = "control"
        s = wide[c]
        rows.append({"column": c, "role": role, "unit": "flag 0/1" if role == "missing_flag" else _cl_unit(col), "staging_table": t, "source_column": col,
                     "source_method": method, "n_null": int(s.isna().sum()),
                     "train_min": _clpd.to_numeric(s[wide["split"] == "train"], errors="coerce").min() if c != "split" else None,
                     "train_max": _clpd.to_numeric(s[wide["split"] == "train"], errors="coerce").max() if c != "split" else None})
    cols_df = _clpd.DataFrame(rows)
    num_cols = cols_df.loc[cols_df["role"].isin(["target", "media", "control"]), "column"].tolist()
    outl = cl_outliers(wide, num_cols)
    rep = _clpd.DataFrame(_CL_REPORT, columns=["table", "column", "check", "n_affected", "action", "detail"])
    clean = wide.reset_index().rename(columns={"index": "week_start"})
    return clean, cols_df, rep, outl

# %% Cell 4
if __name__ == "__main__" and not _clos.environ.get("CL_SKIP_RUN"):
    clean_weekly_df, clean_columns_df, clean_report_df, clean_outliers_df = cl_run()
    _clos.makedirs(CL_OUT_DIR, exist_ok=True)
    clean_weekly_df.to_parquet(f"{CL_OUT_DIR}/clean_weekly.parquet", index=False)
    clean_columns_df.to_csv(f"{CL_OUT_DIR}/clean_columns.csv", index=False)
    clean_report_df.to_csv(f"{CL_OUT_DIR}/clean_report.csv", index=False)
    clean_outliers_df.to_csv(f"{CL_OUT_DIR}/clean_outliers.csv", index=False)

    from IPython.display import display
    print(f"\nclean_weekly_df: {clean_weekly_df.shape[0]} สัปดาห์ x {clean_weekly_df.shape[1]} คอลัมน์ | ไฟล์อยู่ที่ {CL_OUT_DIR}")
    print("จำนวนคอลัมน์ตามบทบาท:"); display(clean_columns_df["role"].value_counts().to_frame("n_columns"))
    print("สรุปสิ่งที่ cleaning ทำ (จำนวนคอลัมน์/แถวที่โดน):")
    display(clean_report_df.groupby(["check", "action"]).agg(n_columns=("column", "nunique"), n_affected=("n_affected", "sum")).reset_index())
    print("คอลัมน์ที่ยังมีค่าว่าง (ส่วนใหญ่เป็นช่วงก่อนแหล่งข้อมูลเริ่ม):")
    display(clean_columns_df.loc[clean_columns_df["n_null"] > 0, ["column", "role", "n_null"]].sort_values("n_null", ascending=False).head(30))
    print(f"ค่าผิดปกติที่ติดธง (|robust z| > {CL_OUTLIER_Z}, ไม่ได้ลบ): {len(clean_outliers_df)} จุด")
    display(clean_outliers_df.groupby("column").size().sort_values(ascending=False).head(20).to_frame("n_weeks"))

# %% Cell 5
if "clean_weekly_df" not in globals():
    raise NameError("ยังไม่มี clean_weekly_df: รันเซลล์ cleaning ก่อน")
SHOW_ROWS, COLS_PER_BLOCK = 15, 25
_head = clean_weekly_df.head(SHOW_ROWS).copy()
_head["week_start"] = pd.to_datetime(_head["week_start"]).dt.strftime("%Y-%m-%d")
_head = _head.set_index("week_start")
_roles = clean_columns_df.set_index("column")["role"].to_dict() if "clean_columns_df" in globals() else {}
_units = clean_columns_df.set_index("column")["unit"].to_dict() if "clean_columns_df" in globals() else {}
_order = ["target", "media", "control", "missing_flag", "leakage_sim_outcome", "split"]
print(f"clean_weekly_df ทั้งหมด {clean_weekly_df.shape[0]} สัปดาห์ x {clean_weekly_df.shape[1]} คอลัมน์ | แสดง {SHOW_ROWS} แถวแรก ทุกคอลัมน์")
with pd.option_context("display.max_columns", None, "display.width", None, "display.max_colwidth", 40,
                       "display.float_format", "{:,.4f}".format):
    for _role in _order + sorted(set(_roles.values()) - set(_order)):
        _cols = [c for c in _head.columns if _roles.get(c, "other") == _role]
        if not _cols:
            continue
        display(Markdown(f"### {_role} ({len(_cols)} คอลัมน์)"))
        for _i in range(0, len(_cols), COLS_PER_BLOCK):
            _blk = _cols[_i:_i + COLS_PER_BLOCK]
            print(f"คอลัมน์ {_i + 1}-{_i + len(_blk)} | หน่วย: " + ", ".join(f"{c} [{_units.get(c, '') or '-'}]" for c in _blk))
            display(_head[_blk])
    _left = [c for c in _head.columns if c not in _roles]
    if _left:
        display(Markdown(f"### อื่นๆ ({len(_left)} คอลัมน์)"))
        display(_head[_left])

# %% Cell 6
N_ROWS, MAX_KEYS_SHOWN = 10, 6
for _need in ("clean_weekly_df", "clean_report_df", "cl_build"):
    if _need not in globals():
        raise NameError("รันเซลล์ clean_from_staging_colab.py ก่อน")
if "cl_staging_raw" not in globals():                 # เผื่อรันเซลล์ cleaning เวอร์ชันก่อน: โหลด staging ใหม่
    _c = cl_connect()
    try:
        _, cl_staging_raw = cl_load(_c)
    finally:
        _c.close()

_CHECK_TH = {
    "partial_week": "ตัดสัปดาห์ที่ y ไม่ครบ 7 วัน", "duplicate_rows": "ลบแถวซ้ำทั้งแถว", "duplicate_keys": "key ซ้ำ เก็บแถวล่าสุด",
    "unit_seconds_to_hours": "แปลงหน่วย วินาที -> ชั่วโมง", "unit_ratio_to_pct": "แปลงหน่วย สัดส่วน 0-1 -> % 0-100",
    "unit_usd_to_thb": "แปลงหน่วย USD -> บาท (FX รายปี)", "impossible_value": "ค่าที่เป็นไปไม่ได้ -> ว่าง",
    "ffill_gap": "เติมค่าว่างด้วยค่าก่อนหน้า (ffill)", "gap_longer_than_limit": "ช่องว่างยาวเกินเติม ปล่อยว่าง",
    "leading_null": "ว่างช่วงต้น (ก่อนแหล่งเริ่ม) ปล่อยว่าง", "all_null": "ว่างทั้งคอลัมน์ -> ตัดทิ้ง",
    "low_train_coverage": "ช่วง train มีข้อมูลน้อย -> ตัดทิ้ง", "constant_in_train": "ค่าคงที่ใน train -> ตัดทิ้ง",
    "duplicate_of_column": "ซ้ำกับคอลัมน์อื่นทุกค่า -> ตัดทิ้ง",
}
_ROW_LEVEL = {"impossible_value", "ffill_gap", "gap_longer_than_limit", "leading_null"}
_DROP = {"all_null", "low_train_coverage", "constant_in_train", "duplicate_of_column"}

_rep = clean_report_df[~clean_report_df["action"].isin(["ok", "warn_only"]) & (clean_report_df["n_affected"] > 0)].copy()
_weeks = pd.DatetimeIndex(pd.to_datetime(clean_weekly_df["week_start"]))
_clean = clean_weekly_df.assign(week_start=_weeks).set_index("week_start")
_short = lambda t: cl_name_short(t)

def cl_name_short(t):
    return _cl_name(t[3:] if t.startswith("wk_") else t, 40)

# ชื่อที่เปลี่ยนตอนแปลงหน่วย: (ตาราง short, ชื่อใหม่) -> ชื่อเดิม
_renamed = {}
for r in _rep[_rep["check"].isin(["unit_seconds_to_hours", "unit_usd_to_thb"])].itertuples():
    new = r.detail.split("-> ")[-1] if r.check == "unit_seconds_to_hours" else re.sub("usd", "thb", r.column, flags=re.I)
    _renamed[(_short(r.table), new)] = r.column

def raw_wide(table):
    """staging ดิบ -> กว้าง 1 แถว/สัปดาห์ ชื่อคอลัมน์แบบเดียวกับ clean (ยังไม่แก้อะไร)"""
    d = cl_staging_raw[table].copy()
    d["week_start"] = pd.to_datetime(d["week_start"])
    st = meta_keys.get(table, [])
    num = [c for c in d.columns if c not in ["week_start", "days_in_week_observed"] + st and pd.api.types.is_numeric_dtype(d[c])]
    s = _short(table)
    if st:
        d = d.drop_duplicates(["week_start"] + st, keep="last")
        d["_k"] = d[st].astype(str).agg("_".join, axis=1).map(lambda v: _cl_name(v, 40))
        w = d.pivot_table(index="week_start", columns="_k", values=num, aggfunc="first", dropna=False)
        w.columns = [f"{s}__{c}__{k}" for c, k in w.columns]
    else:
        w = d.drop_duplicates("week_start", keep="last").set_index("week_start")[num]
        w.columns = [f"{s}__{c}" for c in num]
    return w

def _table_of_short(s):
    return next((t for t in cl_staging_raw if _short(t) == s), None)

# key ของแต่ละตาราง: เดาจากคอลัมน์ข้อความ (ตรงกับที่ staging ใช้)
meta_keys = {t: [c for c in df.columns if c != "week_start" and not pd.api.types.is_numeric_dtype(df[c])
                 and not pd.api.types.is_datetime64_any_dtype(df[c])] for t, df in cl_staging_raw.items()}

def _pairs(r):
    """คืน [(ตาราง staging, ชื่อคอลัมน์ raw แบบกว้าง, ชื่อคอลัมน์ clean)] ของแถวรายงาน"""
    if r.table.startswith("wk_"):                     # ขั้นต่อตาราง: column = ชื่อเดิมใน staging
        t, s = r.table, _short(r.table)
        new = r.column
        if r.check == "unit_seconds_to_hours":
            new = r.detail.split("-> ")[-1]
        elif r.check == "unit_usd_to_thb":
            new = re.sub("usd", "thb", r.column, flags=re.I)
        rw = raw_wide(t)
        out = []
        for rc in [c for c in rw.columns if c == f"{s}__{r.column}" or c.startswith(f"{s}__{r.column}__")]:
            out.append((t, rc, rc.replace(f"{s}__{r.column}", f"{s}__{new}", 1)))
        return out
    s = r.table                                        # ขั้นหลังต่อตาราง: column = ชื่อแบบกว้างใน clean
    t = _table_of_short(s)
    if t is None:
        return []
    parts = r.column.split("__")
    base = _renamed.get((s, parts[1]), parts[1])
    return [(t, "__".join([s, base] + parts[2:]), r.column)]

def _show(rs, pairs):
    r = rs[0]
    name = pairs[0][2].split("__")[1] if pairs[0][2].count("__") else pairs[0][2]
    lines = "\n".join(f"- {_CHECK_TH.get(x.check, x.check)}: {x.n_affected:,} ค่า" + (f" ({x.detail})" if x.detail else "") for x in rs)
    display(Markdown(f"### {_table_of_short(pairs[0][2].split('__')[0]) or r.table} · `{name}`\n**โดน clean:**\n{lines}"))
    if len(pairs) > MAX_KEYS_SHOWN:
        print(f"(มี {len(pairs)} หมวด แสดง {MAX_KEYS_SHOWN} หมวดแรก)")
    frames = {}
    changed = pd.Series(False, index=_weeks)
    for t, rc, cc in pairs[:MAX_KEYS_SHOWN]:
        before = raw_wide(t).reindex(_weeks).get(rc, pd.Series(np.nan, index=_weeks))
        after = _clean[cc] if cc in _clean.columns else pd.Series("(ตัดทิ้ง)", index=_weeks)
        label = cc.split("__", 2)[-1] if cc.count("__") >= 2 else cc.split("__")[-1]
        frames[(label, "staging (ก่อน)")] = before
        frames[(label, "clean (หลัง)")] = after
        if cc in _clean.columns:
            a, b = pd.to_numeric(after, errors="coerce"), pd.to_numeric(before, errors="coerce")
            changed |= ~((a == b) | (a.isna() & b.isna()))
    f = pd.DataFrame(frames, index=_weeks)
    f.columns = pd.MultiIndex.from_tuples(f.columns)
    f.index = f.index.strftime("%Y-%m-%d")
    f.index.name = "week_start"
    if any(x.check in _ROW_LEVEL for x in rs) and changed.any():
        f = f[changed.values]
        print("แสดง 10 แถวแรกที่ถูกแก้")
    with pd.option_context("display.max_columns", None, "display.width", None, "display.float_format", "{:,.4f}".format):
        display(f.head(N_ROWS))

# ----- 1) ระดับแถว (สัปดาห์ไม่ครบ / แถวซ้ำ) -----
_rows = _rep[_rep["check"].isin(["partial_week", "duplicate_rows", "duplicate_keys"])]
_cols = _rep[~_rep.index.isin(_rows.index)]
print(f"ขั้นระดับแถว: {len(_rows)} รายการ")
print("ฟีเจอร์ที่ไม่ได้ถูก clean ไม่แสดง (ค่าเท่าเดิมกับ staging)")
for r in _rows.itertuples():
    display(Markdown(f"### {r.table} · {_CHECK_TH.get(r.check, r.check)} | {r.n_affected:,} แถว" + (f" | {r.detail}" if r.detail else "")))
    if r.check == "partial_week" and r.table in cl_staging_raw:
        d = cl_staging_raw[r.table].copy()
        d["week_start"] = pd.to_datetime(d["week_start"])
        d["อยู่ใน clean"] = np.where(d["week_start"].isin(_weeks), "เก็บ", "ตัดทิ้ง")
        _cut = d[d["อยู่ใน clean"] == "ตัดทิ้ง"]
        display(_cut[["week_start", "days_in_week_observed", "อยู่ใน clean"]].head(N_ROWS))
    elif r.table in cl_staging_raw:
        d = cl_staging_raw[r.table]
        k = ["week_start"] + meta_keys.get(r.table, [])
        dup = d[d.duplicated(keep=False)] if r.check == "duplicate_rows" else d[d.duplicated(k, keep=False)]
        display(dup.sort_values(k).head(N_ROWS))

# ----- 2) ระดับฟีเจอร์: รวมทุกขั้นที่โดนของฟีเจอร์เดียวกันไว้ในตารางเดียว -----
_order = ["unit_seconds_to_hours", "unit_ratio_to_pct", "unit_usd_to_thb", "impossible_value", "ffill_gap",
          "gap_longer_than_limit", "leading_null", "all_null", "low_train_coverage", "constant_in_train", "duplicate_of_column"]
_cols = _cols.assign(_o=_cols["check"].map({c: i for i, c in enumerate(_order)}).fillna(99)).sort_values(["_o", "table", "column"])
_feat = {}
for r in _cols.itertuples():
    p = _pairs(r)
    if not p:
        print(f"ข้าม {r.table}.{r.column}: หาคอลัมน์ใน staging ไม่เจอ")
        continue
    _k = (p[0][0], p[0][1].split("__")[1])                   # (ตาราง staging, ชื่อฟีเจอร์เดิม)
    if _k not in _feat:
        _feat[_k] = {"rows": [], "pairs": {}}
    _feat[_k]["rows"].append(r)
    for t, rc, cc in p:
        _feat[_k]["pairs"].setdefault(rc, (t, rc, cc))
print(f"แสดง {len(_feat)} ฟีเจอร์")
for (_t, _f), _v in _feat.items():
    _show(_v["rows"], list(_v["pairs"].values()))
