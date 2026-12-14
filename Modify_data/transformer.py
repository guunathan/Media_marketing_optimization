# %% Cell 7
import json as _tfjson
import os as _tfos
import re as _tfre
import numpy as _tfnp
import pandas as _tfpd

# %% Cell 8
TF_FOURIER_K = 2                      # จำนวนคู่ sin/cos รายปี
TF_PERIOD_DAYS = 365.25
TF_PM25_STD = 37.5                    # µg/m³ มาตรฐาน 24 ชม. ปัจจุบัน ใช้ค่าเดียวทั้งช่วง
TF_CORR_MAX, TF_VIF_MAX = 0.90, 10.0
TF_OUT_DIR = "/content/mmm_transform"
TF_PROMO_LEAD_RX = _tfre.compile(r"(11_11|12_12|mega_double|double_date|black_friday)", _tfre.I)
TF_WEATHER_RX = _tfre.compile(r"(temperature|temp_|precip|rain|humidity|sunshine|daylight|dew_point|apparent|cloud|wind)", _tfre.I)
TF_LOG1P_RX = _tfre.compile(r"(precip|rain|pm2|pm10|views|pageview|devices|visitors)", _tfre.I)
TF_NO_SCALE_RX = _tfre.compile(r"(multiplier|scaler|price_index)", _tfre.I)   # ข้อ 9: ดัชนีไม่มีหน่วย ใช้ตรงๆ
TF_PAGEVIEW_TABLES = ("competitor_category_interest", "general_interest", "cc_pageviews")
TF_BRANDED_TABLES = ("branded_search", "wiki_pageviews_raw")
TF_DROP_TABLES = {"province_population": "ข้อ 11: ประชากรเปลี่ยนปีละครั้ง ซ้ำกับ t"}

for _need in ("clean_weekly_df", "clean_columns_df"):
    if _need not in globals():
        raise NameError("รันเซลล์ clean_from_staging_colab.py ก่อน")

_tflog = []

def _tl(column, step, detail=""):
    _tflog.append({"column": column, "step": step, "detail": detail})

def geometric_adstock(x, lam, l_max=8, normalize=True):
    """ข้อ 2.1 ใช้ในโมเดล: x_t + lam x_(t-1) + lam^2 x_(t-2) ... (ให้โมเดลประมาณ lam เอง)"""
    x = _tfnp.asarray(x, dtype=float)
    w = lam ** _tfnp.arange(l_max)
    w = w / w.sum() if normalize else w
    return _tfnp.convolve(x, w)[: len(x)]

def hill_saturation(x, half, slope):
    """ข้อ 2.2 ใช้ในโมเดล: x^s / (x^s + half^s) ; x = spend ที่สเกลแล้ว (0-1 ช่วง train)"""
    x = _tfnp.asarray(x, dtype=float)
    return x ** slope / (x ** slope + half ** slope)

def _table(col):
    return col.split("__")[0]

def mmm_transform(clean, cols, staging_raw=None):
    _tflog.clear()
    d = clean.copy()
    d["week_start"] = _tfpd.to_datetime(d["week_start"])
    d = d.sort_values("week_start").set_index("week_start")
    train = (d["split"] == "train").values
    role = cols.set_index("column")["role"].to_dict()
    params = {"train_weeks": [str(d.index[train].min().date()), str(d.index[train].max().date())]}
    media = [c for c in d.columns if role.get(c) == "media"]

    # ---------- 1) ตัด leakage / ตัวกลาง / ตัวซ้ำกับ t (ข้อ 8, 11, 12) ----------
    drop = {}
    for c in d.columns:
        base = c[:-len("__imputed")] if c.endswith("__imputed") else c
        r = role.get(base, "control")
        if r == "leakage_sim_outcome":
            drop[c] = "ข้อ 12: leakage / ผลหลังจ่ายเงิน / คำนวณจาก y / ซ้ำกับ spend"
        elif _table(c).startswith(TF_BRANDED_TABLES):
            drop[c] = "ข้อ 8: branded search เป็นตัวกลางของโฆษณา (ดึงเครดิตไปจาก media)"
        elif _table(c) in TF_DROP_TABLES:
            drop[c] = TF_DROP_TABLES[_table(c)]
        elif _tfre.search(r"soil_", c):
            drop[c] = "ข้อ 5: ตัวแปรดินซ้ำกับฝน"
        elif _tfre.search(r"_idx2019$", c):
            drop[c] = "ข้อ 7: ดัชนีราคาน้ำมันซ้ำกับราคา (ใช้ YoY แทน)"
    for c, why in drop.items():
        _tl(c, "drop", why)
    d = d.drop(columns=list(drop))

    feats = [c for c in d.columns if c not in ["y", "split"] + media]
    out = _tfpd.DataFrame(index=d.index)

    # ---------- 2) ฟีเจอร์ใหม่ ----------
    # ข้อ 3: t + Fourier
    t = _tfnp.arange(len(d), dtype=float)
    t_max = float(t[train].max())
    out["t"] = t / t_max
    params["t_train_max"] = t_max
    _tl("t", "new", f"ลำดับสัปดาห์ / {t_max:.0f} (สัปดาห์สุดท้ายของ train = 1)")
    origin = _tfpd.Timestamp("2015-01-05")
    phase = ((d.index - origin).days.values / TF_PERIOD_DAYS) * 2 * _tfnp.pi
    for k in range(1, TF_FOURIER_K + 1):
        out[f"fourier_sin_{k}"] = _tfnp.sin(k * phase)
        out[f"fourier_cos_{k}"] = _tfnp.cos(k * phase)
        _tl(f"fourier_sin_{k} / fourier_cos_{k}", "new", f"คลื่นรายปี คาบ {TF_PERIOD_DAYS / 7:.2f} สัปดาห์ ความถี่ {k}")
    params["fourier"] = {"k": TF_FOURIER_K, "period_days": TF_PERIOD_DAYS, "origin": str(origin.date())}

    # ข้อ 4: days/7
    used = set()
    days_cols = [c for c in feats if "__days" in c]
    for dc in days_cols:
        base = dc.replace("__days", "", 1)
        name = base + "__intensity"
        out[name] = (d[dc] / 7.0).clip(0, 1)
        used.update({dc, base})
        _tl(name, "days/7", f"{dc} / 7 แทน flag 0/1 {base}")
    for c in feats:                                           # flag 0/1 ที่ไม่มี __days (เหตุการณ์ไม่ใช่รายวัน) ใช้ 0/1 ต่อ
        if c in used or c.endswith("__imputed"):
            continue
        v = d[c].dropna()
        if len(v) and set(_tfnp.unique(v)).issubset({0, 1}):
            out[c] = d[c]
            used.add(c)
            _tl(c, "flag_0_1", "เหตุการณ์ระดับสัปดาห์ ใช้ 0/1")
    # ข้อ 4.2: lead 1 สัปดาห์ ของ 11.11 / 12.12 / Black Friday (ปฏิทินรู้ล่วงหน้า ไม่รั่ว)
    for c in [c for c in out.columns if TF_PROMO_LEAD_RX.search(c)]:
        out[c + "__lead1"] = out[c].shift(-1).fillna(0)
        _tl(c + "__lead1", "lead1", "ค่าของสัปดาห์ถัดไป (สัปดาห์ก่อนโปร)")

    # ข้อ 7: น้ำมัน YoY % (คำนวณจาก staging ดิบที่ย้อนไปได้ไกลกว่า ถ้ามี)
    fuel_raw = None
    if staging_raw is not None:
        t_fuel = next((t for t in staging_raw if t.startswith("wk_fuel_price")), None)
        if t_fuel is not None:
            fr = staging_raw[t_fuel].copy()
            fr["week_start"] = _tfpd.to_datetime(fr["week_start"])
            fuel_raw = fr.drop_duplicates("week_start").set_index("week_start").sort_index()
    for c in [c for c in feats if _table(c).startswith("fuel_price") and c not in used and not c.endswith("__imputed")]:
        src = c.split("__", 1)[1]
        s = fuel_raw[src].astype(float) if fuel_raw is not None and src in fuel_raw else d[c]
        full = _tfpd.date_range(min(s.index.min(), d.index.min()), d.index.max(), freq="W-MON")
        s = s.reindex(full).ffill()
        yoy = (s / s.shift(52) - 1) * 100
        out[c + "__yoy_pct"] = yoy.reindex(d.index)
        used.add(c)
        _tl(c + "__yoy_pct", "yoy", "ราคาเทียบสัปดาห์เดียวกันปีก่อน (%)" + (" จาก staging ดิบ" if fuel_raw is not None else ""))

    # ข้อ 8: pageviews log1p + lag 1
    for c in [c for c in feats if _table(c).startswith(TF_PAGEVIEW_TABLES) and c not in used and not c.endswith("__imputed")]:
        s = d[c].astype(float)
        if TF_LOG1P_RX.search(c):
            s = _tfnp.log1p(s.clip(lower=0))
        out[c + "__lag1"] = s.shift(1)
        used.add(c)
        _tl(c + "__lag1", "log1p+lag1" if TF_LOG1P_RX.search(c) else "lag1", "ความสนใจสัปดาห์ก่อน")

    # ข้อ 6: PM2.5 flag เกินมาตรฐาน + log1p
    for c in [c for c in feats if _tfre.search(r"pm2", c) and c not in used and not c.endswith("__imputed")]:
        if _tfre.search(r"mean", c):
            out[c + "__over_std"] = (d[c] > TF_PM25_STD).astype(float).where(d[c].notna())
            _tl(c + "__over_std", "flag", f"ค่าเฉลี่ยสัปดาห์ > {TF_PM25_STD} µg/m³")

    # ข้อ 10: ส่วนลด % -> 0-1
    for c in [c for c in feats if _tfre.search(r"discount_pct", c) and c not in used]:
        out[c.replace("_pct", "_rate")] = d[c] / 100
        used.add(c)
        _tl(c.replace("_pct", "_rate"), "/100", "ส่วนลด 0-1")

    # ที่เหลือ (อากาศ, PM2.5, ดัชนีตลาด, อื่นๆ) ยกมาก่อน แล้ว log1p ตามชนิด
    for c in feats:
        if c in used or c.endswith("__imputed"):
            continue
        s = d[c].astype(float)
        if TF_LOG1P_RX.search(c):
            s = _tfnp.log1p(s.clip(lower=0))
            _tl(c, "log1p", "ข้อ 5/6: ค่าเบ้ขวา")
        out[c] = s

    # flag ว่าเดิมเคยถูกเติม (จาก cleaning) ของคอลัมน์ที่ยังอยู่
    for c in [c for c in feats if c.endswith("__imputed")]:
        base = c[:-len("__imputed")]
        if any(o == base or o.startswith(base + "__") for o in out.columns):
            out[c] = d[c]

    # ---------- 4) ค่าว่างช่วงต้น (ข้อ 13): median ของ train + flag ----------
    params["fill_median"] = {}
    for c in list(out.columns):
        if out[c].isna().any():
            med = float(out.loc[train, c].median()) if out.loc[train, c].notna().any() else 0.0
            miss = out[c].isna()
            out[c] = out[c].fillna(med)
            fl = c + "__filled"
            out[fl] = miss.astype("int8")
            params["fill_median"][c] = med
            _tl(c, "fill_train_median", f"{int(miss.sum())} สัปดาห์ = {med:.4g} + flag {fl}")

    # ---------- 5) สเกล ----------
    model = _tfpd.DataFrame(index=d.index)
    model["split"] = d["split"]
    if (d["y"] <= 0).any():
        raise ValueError("y มีค่า <= 0 ใช้ log ไม่ได้")
    model["y_log"] = _tfnp.log(d["y"].astype(float))
    params["y"] = {"method": "log", "inverse": "y = exp(y_log)"}
    _tl("y_log", "log", "ทางเลือก B")
    params["spend_train_max"] = {}
    for c in media:
        mx = float(d.loc[train, c].max())
        model[c + "_scaled"] = d[c].astype(float) / mx
        params["spend_train_max"][c] = mx
        _tl(c + "_scaled", "maxabs", f"spend / {mx:,.2f} (ค่าสูงสุดของ train) ; adstock + saturation ทำในโมเดล")
    params["zscore"] = {}
    for c in out.columns:
        s = out[c].astype(float)
        vals = s.dropna().unique()
        is_01 = set(_tfnp.unique(vals)).issubset({0, 1})
        if c in ("t",) or c.startswith("fourier_") or is_01 or c.endswith(("__intensity", "__lead1", "__filled", "__imputed"))\
                or "discount_rate" in c or TF_NO_SCALE_RX.search(c):
            model[c] = s
            continue
        mu, sd = float(s[train].mean()), float(s[train].std(ddof=0))
        if not sd or not _tfnp.isfinite(sd):
            _tl(c, "drop", "SD ของ train = 0")
            continue
        model[c] = (s - mu) / sd
        params["zscore"][c] = [mu, sd]
        _tl(c, "zscore", f"(x - {mu:.4g}) / {sd:.4g}")

    # ---------- 6) ตัวแปรซ้ำ (ข้อ 14) เฉพาะ control; t, Fourier, media ไม่ถูกตัด ----------
    protect = {"split", "y_log", "t"} | {c for c in model.columns if c.startswith("fourier_") or c.endswith("_scaled")}
    ctrl = [c for c in model.columns if c not in protect and not c.endswith(("__filled", "__imputed"))]
    Xtr = model.loc[train, ctrl].astype(float)
    Xtr = Xtr.loc[:, Xtr.std(ddof=0) > 0]
    for c in set(ctrl) - set(Xtr.columns):
        _tl(c, "drop", "ค่าคงที่ใน train หลังแปลง")
    keep = []
    corr = Xtr.corr().abs()
    for c in Xtr.columns:                                     # เก็บตัวที่มาก่อน ตัดตัวหลังที่ซ้ำ
        hit = [k for k in keep if corr.loc[c, k] > TF_CORR_MAX]
        if hit:
            _tl(c, "drop", f"|corr| = {corr.loc[c, hit[0]]:.3f} กับ {hit[0]} (> {TF_CORR_MAX})")
        else:
            keep.append(c)
    while len(keep) > 2:
        R = Xtr[keep].corr().values
        vif = _tfnp.diag(_tfnp.linalg.pinv(R))
        i = int(_tfnp.argmax(vif))
        if vif[i] <= TF_VIF_MAX:
            break
        _tl(keep[i], "drop", f"VIF = {vif[i]:.1f} (> {TF_VIF_MAX})")
        keep.pop(i)
    gone = set(ctrl) - set(keep)
    model = model.drop(columns=[c for c in gone if c in model.columns])
    _real = [o for o in model.columns if not o.endswith(("__filled", "__imputed"))]
    orphan = [c for c in model.columns if c.endswith(("__filled", "__imputed"))
              and not any(o.startswith(c.rsplit("__", 1)[0]) for o in _real)]
    model = model.drop(columns=orphan)
    for c in orphan:
        _tl(c, "drop", "flag ของคอลัมน์ที่ถูกตัด")
    # รายงาน spend vs Fourier/t (ตรวจ confounding ตามข้อ 3) ไม่ตัด
    chk = model.loc[train, [c for c in model.columns if c.endswith("_scaled") or c == "t" or c.startswith("fourier_")]].corr()
    params["media_season_corr_train"] = chk.round(3).to_dict()

    params["columns"] = list(model.columns)
    return model.reset_index(), _tfpd.DataFrame(_tflog), params

mmm_model_df, mmm_transform_log_df, mmm_transform_params = mmm_transform(
    clean_weekly_df, clean_columns_df, globals().get("cl_staging_raw"))

_tfos.makedirs(TF_OUT_DIR, exist_ok=True)
mmm_model_df.to_parquet(f"{TF_OUT_DIR}/mmm_model.parquet", index=False)
mmm_transform_log_df.to_csv(f"{TF_OUT_DIR}/transform_log.csv", index=False)
with open(f"{TF_OUT_DIR}/transform_params.json", "w", encoding="utf-8") as _f:
    _tfjson.dump(mmm_transform_params, _f, ensure_ascii=False, indent=1, default=str)

from IPython.display import display
print(f"mmm_model_df: {mmm_model_df.shape[0]} สัปดาห์ x {mmm_model_df.shape[1]} คอลัมน์ | ไฟล์อยู่ที่ {TF_OUT_DIR}")
print("แยกตาม split:", mmm_model_df["split"].value_counts().to_dict())
print("สรุปขั้นที่ทำ (จำนวนคอลัมน์):")
display(mmm_transform_log_df.groupby("step").size().to_frame("n_columns"))
print("คอลัมน์ที่ถูกตัด + เหตุผล:")
display(mmm_transform_log_df[mmm_transform_log_df["step"] == "drop"][["column", "detail"]])
print("ค่าสหสัมพันธ์ spend กับ t / Fourier ในช่วง train (ถ้าสูง ฤดูกาลกับโฆษณาแยกกันยาก):")
display(_tfpd.DataFrame(mmm_transform_params["media_season_corr_train"]).round(2))
