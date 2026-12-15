import os
import re
import sys
import json
import time
import warnings
import importlib
import subprocess

MM_MART_TABLE = "mart.mmm_model_weekly"
MM_ADDED_GROUPS = ["cc_pageviews_raw", "general_interest_daily"]
MM_FEATURE_SETS = ["fs40", "fs33"]
MM_RUN = {
    "seasonal_naive": True,
    "ridge_log_mmm": True,
    "hybrid_nls_mmm": True,
    "bayes_hybrid_mmm": True,
    "pymc_marketing_mmm": True,
    "sarimax": True,
    "hgb_mmm": True,
    "prophet": True,
    "chronos2": True,
    "chronos2_cov": True,
    "hybrid_nls_lift": True,
    "bayes_hybrid_lift": True,
    "pymc_marketing_lift": True,
}
MM_INSTALL = True
MM_REFIT_FOR_TEST = False
MM_TRUE_ROI = None
MM_LAMBDAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
MM_HALVES = [0.1, 0.25, 0.5, 1.0, 2.0]
MM_ALPHAS = [0.01, 0.1, 1.0, 3.0, 10.0]
MM_NLS_PENALTIES = [0.0, 0.3, 1.0, 3.0]
MM_PYMC = {"draws": 500, "tune": 700, "chains": 2, "target_accept": 0.9}
MM_FOCUS = ("pymc_marketing_lift", "fs33")
MM_PYMC_FOCUS = {"draws": 1000, "tune": 1500, "chains": 4, "target_accept": 0.95}
MM_RHAT_MAX = 1.05
MM_DIV_MAX_FRAC = 0.01
MM_CONTRIB_RANGE = (0.5, 2.0)
MM_LIFT_MIN_SE = 0.05
MM_PYMC_MAX_DRAWS_USED = 300
MM_CHRONOS_MODEL = "amazon/chronos-2"
MM_SEED = 42
MM_OUT = "/content/mmm_models"

if MM_FOCUS:
    MM_FEATURE_SETS = [MM_FOCUS[1]] if MM_FOCUS[1] != "-" else MM_FEATURE_SETS[:1]
    MM_RUN = {k: (k in ("seasonal_naive", MM_FOCUS[0])) for k in MM_RUN}
    MM_PYMC = dict(MM_PYMC_FOCUS)
    print(f"โหมดรันตัวเดียว: {MM_FOCUS} + seasonal_naive | PyMC {MM_PYMC} (ตั้ง MM_FOCUS = None เพื่อเทียบทุกโมเดล)")

def _mm_has(mod):
    try:
        importlib.import_module(mod)
        return True
    except Exception:
        return False

if MM_INSTALL:
    _mm_need = []
    if any(MM_RUN.get(k) for k in ("pymc_marketing_mmm", "bayes_hybrid_mmm", "pymc_marketing_lift", "bayes_hybrid_lift")) \
            and not _mm_has("pymc_marketing"):
        _mm_need.append("pymc-marketing>=0.17")
    if (MM_RUN.get("chronos2") or MM_RUN.get("chronos2_cov")) and not _mm_has("chronos"):
        _mm_need.append("chronos-forecasting>=2.0")
    if MM_RUN.get("prophet") and not _mm_has("prophet"):
        _mm_need.append("prophet")
    if not _mm_has("psycopg"):
        _mm_need.append("psycopg[binary]")
    if _mm_need:
        print("ติดตั้ง:", _mm_need)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *_mm_need], check=False)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import lsq_linear, least_squares
from scipy.stats import spearmanr
try:
    from IPython.display import display, Markdown
except ImportError:
    display = print
    Markdown = str

warnings.filterwarnings("ignore", category=FutureWarning)
os.makedirs(MM_OUT, exist_ok=True)
_mm_t0 = time.time()

def _mm_secret(name):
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

import psycopg

def _mm_q(conn, sql, params=None):
    with conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [d.name for d in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)

_mm_conn = psycopg.connect(_mm_secret("SUPABASE_DB_URL"), connect_timeout=30, prepare_threshold=None,
                           application_name="mmm_colab_model_compare")
try:
    mm_df = _mm_q(_mm_conn, f"select * from {MM_MART_TABLE} order by week_start")
    _mm_meta = _mm_q(_mm_conn, "select build_id, features, params from meta.model_dataset "
                               "where mart_table = %s order by build_id desc limit 1", (MM_MART_TABLE,))
    if not len(_mm_meta):
        raise RuntimeError(f"ไม่พบแถวของ {MM_MART_TABLE} ใน meta.model_dataset: รัน cell อัปโหลด mart ก่อน")
    mm_build_id = int(_mm_meta["build_id"].iloc[0])
    _mm_feat_meta = _mm_meta["features"].iloc[0]
    _mm_params = _mm_meta["params"].iloc[0]
    if isinstance(_mm_feat_meta, str):
        _mm_feat_meta = json.loads(_mm_feat_meta)
    if isinstance(_mm_params, str):
        _mm_params = json.loads(_mm_params)

    _mm_true_roi_db, _mm_ads_true = {}, None
    try:
        _r = _mm_q(_mm_conn, "select channel, avg(true_roas_all_period) as roas from raw.experiment_results group by channel")
        _mm_true_roi_db = {re.sub(r"[^a-z0-9]+", "_", str(k).lower()).strip("_"): float(v) - 1
                           for k, v in zip(_r["channel"], _r["roas"])}
    except Exception as e:
        _mm_conn.rollback()
        print("โหลด ROI จริงจาก raw.experiment_results ไม่ได้:", type(e).__name__, e)
    mm_exp_df = None
    try:
        mm_exp_df = _mm_q(_mm_conn, "select experiment_id, test_type, channel, test_start, test_end, incremental_roas, "
                                    "iroas_ci_low, iroas_ci_high from raw.experiment_results order by test_start")
    except Exception as e:
        _mm_conn.rollback()
        mm_exp_df = None
        print("โหลด lift test จาก raw.experiment_results ไม่ได้ (ข้ามโมเดล *_lift):", type(e).__name__, e)
    try:
        _mm_exp_truth = _mm_q(_mm_conn, "select experiment_id, true_incremental_roas, true_roas_all_period from raw.experiment_results")
    except Exception as e:
        _mm_conn.rollback()
        _mm_exp_truth = None
    try:
        _mm_ads_true = _mm_q(_mm_conn, "select week_start, ads_revenue from staging.wk_y_calibrated_daily")
        _mm_ads_true["week_start"] = pd.to_datetime(_mm_ads_true["week_start"])
        _mm_ads_true = _mm_ads_true.set_index("week_start")["ads_revenue"].astype(float)
    except Exception as e:
        _mm_conn.rollback()
        _mm_ads_true = None
        print("โหลดยอดจากโฆษณาจริง (staging.wk_y_calibrated_daily.ads_revenue) ไม่ได้:", type(e).__name__, e)
finally:
    _mm_conn.close()

mm_df["week_start"] = pd.to_datetime(mm_df["week_start"])
mm_df = mm_df.sort_values("week_start").set_index("week_start")
for _c in mm_df.columns:
    if _c != "split":
        mm_df[_c] = mm_df[_c].astype(float)
if "y_log" not in mm_df.columns:
    raise KeyError("ไม่พบคอลัมน์ y_log ใน mart")
if mm_df.isna().any().any():
    _bad = mm_df.isna().sum()
    raise ValueError(f"mart มีค่าว่าง: {_bad[_bad > 0].to_dict()}")

_mm_col2field = {}
if isinstance(_mm_feat_meta, list):
    for f in _mm_feat_meta:
        if isinstance(f, dict) and f.get("column_name"):
            _mm_col2field[f["column_name"]] = f.get("field_name") or f["column_name"]
_mm_nonfeat = {"split", "y_log", "y_thb"}
mm_feats40 = [c for c in _mm_col2field if c in mm_df.columns] or [c for c in mm_df.columns if c not in _mm_nonfeat]
for c in mm_feats40:
    _mm_col2field.setdefault(c, c)
_mm_added = ((_mm_params.get("selection") or {}).get("added_groups") or MM_ADDED_GROUPS) if isinstance(_mm_params, dict) else MM_ADDED_GROUPS
_mm_added_prefix = tuple(g + "__" for g in _mm_added)
mm_feats33 = [c for c in mm_feats40 if not (_mm_col2field[c].startswith(_mm_added_prefix) or c.startswith(_mm_added_prefix))]
mm_feature_sets = {"fs40": mm_feats40, "fs33": mm_feats33}
mm_feature_sets = {k: v for k, v in mm_feature_sets.items() if k in MM_FEATURE_SETS}

mm_media = [c for c in mm_feats40 if c.startswith("spend_") and c.endswith("_scaled")]
if not mm_media:
    raise ValueError("ไม่พบคอลัมน์ spend_*_scaled ใน mart")
mm_chan = [c[len("spend_"):-len("_scaled")] for c in mm_media]
_mm_smax = ((_mm_params.get("transform_params") or {}).get("spend_train_max") or {}) if isinstance(_mm_params, dict) else {}
mm_spend_thb = pd.DataFrame(index=mm_df.index)
for c, ch in zip(mm_media, mm_chan):
    key = next((k for k in (_mm_col2field[c][:-len("_scaled")], f"spend_{ch}") if k in _mm_smax), None)
    if key is None:
        raise KeyError(f"ไม่พบ spend_train_max ของ {c} ใน meta.model_dataset.params -> แปลง spend กลับเป็นบาทไม่ได้")
    mm_spend_thb[ch] = mm_df[c] * float(_mm_smax[key])

mm_y = mm_df["y_log"].values
mm_y_thb = np.exp(mm_y)
mm_split = mm_df["split"].values
mm_tr, mm_va, mm_te = (mm_split == "train"), (mm_split == "valid"), (mm_split == "test")
mm_n = len(mm_df)
_mm_idx = np.arange(mm_n)
if not (mm_tr.any() and mm_va.any() and mm_te.any()):
    raise ValueError(f"split ไม่ครบ: {pd.Series(mm_split).value_counts().to_dict()}")
if not (_mm_idx[mm_tr].max() < _mm_idx[mm_va].min() and _mm_idx[mm_va].max() < _mm_idx[mm_te].min()):
    raise ValueError("split ไม่เรียงตามเวลา train < valid < test")

_mm_norm = lambda s: re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")
_mm_true_src = MM_TRUE_ROI if MM_TRUE_ROI else _mm_true_roi_db
mm_true_roi = {}
for ch in mm_chan:
    hit = [v for k, v in (_mm_true_src or {}).items() if _mm_norm(k) == ch]
    hit = hit or [v for k, v in (_mm_true_src or {}).items() if _mm_norm(k) in ch or ch in _mm_norm(k)]
    if hit:
        mm_true_roi[ch] = float(hit[0])
if len(mm_true_roi) < len(mm_chan):
    print(f"เตือน: มี ROI จริงแค่ {sorted(mm_true_roi)} จาก {mm_chan} (ตั้ง MM_TRUE_ROI เองได้)")

mm_ads_true = _mm_ads_true.reindex(mm_df.index).values if _mm_ads_true is not None else None

def mm_true_total_roi(rows):
    if mm_ads_true is None or np.isnan(mm_ads_true[rows]).any():
        return np.nan
    return float(mm_ads_true[rows].sum() / mm_spend_thb.values[rows].sum() - 1)

mm_lift_all = []
if mm_exp_df is not None and len(mm_exp_df):
    _wk0 = mm_df.index
    for _, r in mm_exp_df.iterrows():
        ch = _mm_norm(r["channel"]) if "_mm_norm" in globals() else str(r["channel"]).lower()
        ch = next((c for c in mm_chan if c == ch), next((c for c in mm_chan if c in ch or ch in c), None))
        if ch is None or pd.isna(r["incremental_roas"]):
            continue
        ts, te = pd.Timestamp(r["test_start"]), pd.Timestamp(r["test_end"])
        _ws = _wk0.values.astype("datetime64[D]")
        ov = (np.minimum(_ws + np.timedelta64(6, "D"), np.datetime64(te.date(), "D")) - np.maximum(_ws, np.datetime64(ts.date(), "D"))).astype("timedelta64[D]").astype(int) + 1
        W = np.where(ov >= 4)[0]
        if not len(W):
            continue
        lo, hi = r.get("iroas_ci_low"), r.get("iroas_ci_high")
        se = (float(hi) - float(lo)) / 3.92 if pd.notna(lo) and pd.notna(hi) else abs(float(r["incremental_roas"])) * 0.3
        mm_lift_all.append({"experiment_id": r["experiment_id"], "channel": ch, "j": mm_chan.index(ch), "W": W,
                            "test_end": te, "iroas": float(r["incremental_roas"]), "se": max(se, MM_LIFT_MIN_SE),
                            "spend_thb": float(mm_spend_thb[ch].values[W].sum())})

def mm_lift_tests(rows):
    return [e for e in mm_lift_all if rows[e["W"]].all() and e["spend_thb"] > 0]

display(Markdown(f"## 1) ข้อมูล: {MM_MART_TABLE} build {mm_build_id} | {mm_n} สัปดาห์ "
                 f"({mm_df.index.min().date()} ถึง {mm_df.index.max().date()})"))
print("สัปดาห์ต่อ split:", pd.Series(mm_split).value_counts().reindex(["train", "valid", "test"]).to_dict())
print(f"ชุด fs40 = {len(mm_feats40)} ฟีเจอร์ | ชุด fs33 = {len(mm_feats33)} ฟีเจอร์ "
      f"(ตัดกลุ่ม {_mm_added}: {[c for c in mm_feats40 if c not in mm_feats33]})")
if len(mm_feats33) != 33 or len(mm_feats40) != 40:
    print("หมายเหตุ: จำนวนฟีเจอร์ไม่ใช่ 40/33 พอดี ตรวจรายชื่อด้านบน")
print("ช่องทาง:", mm_chan)
print(f"lift test ที่จับคู่กับสัปดาห์ได้ {len(mm_lift_all)} รายการ | อยู่ใน train {len(mm_lift_tests(mm_tr))} | "
      f"ต่อช่องทาง (train): {pd.Series([e['channel'] for e in mm_lift_tests(mm_tr)]).value_counts().to_dict()}")
print("ROI จริงของ sim:", {k: round(v, 3) for k, v in mm_true_roi.items()})
_mm_w_true = (sum(mm_true_roi[ch] * mm_spend_thb[ch][mm_tr].sum() for ch in mm_true_roi) /
              mm_spend_thb[list(mm_true_roi)][mm_tr].values.sum()) if mm_true_roi else np.nan
print(f"ROI รวม (ถ่วงด้วย spend ช่วง train) จาก ROI จริงรายช่องทาง = {_mm_w_true:.3f} | "
      f"จากยอดโฆษณาจริงใน y = {mm_true_total_roi(mm_tr):.3f} (ควรใกล้กัน ถ้าห่างมาก ROI จริงสองแหล่งไม่ตรงกัน)")

def mm_adstock(x, lam):
    out = np.empty_like(x, dtype=float)
    carry = 0.0
    for i, v in enumerate(x):
        carry = v + lam * carry
        out[i] = carry
    return out * (1 - lam)

def mm_media_block(params, zero=None):
    cols = []
    for j, m in enumerate(mm_media):
        lam, half = params[m]
        x = mm_df[m].values.astype(float)
        if zero is not None and j in (zero if isinstance(zero, (list, tuple, set)) else [zero]):
            x = np.zeros_like(x)
        a = mm_adstock(x, lam)
        cols.append(a / (a + half))
    return np.column_stack(cols)

def mm_metrics(rows, pred_log):
    yt, yp = mm_y_thb[rows], np.exp(pred_log)
    return {"MAPE_%": float(np.mean(np.abs(yp / yt - 1)) * 100),
            "WAPE_%": float(np.abs(yp - yt).sum() / yt.sum() * 100),
            "RMSE_log": float(np.sqrt(np.mean((pred_log - mm_y[rows]) ** 2))),
            "bias_%": float((yp.sum() / yt.sum() - 1) * 100)}

def mm_roi_from_contrib(contrib, rows):
    return {ch: float(contrib[ch] / mm_spend_thb[ch].values[rows].sum() - 1) for ch in contrib}

def mm_roi_scores(roi, contrib, rows):
    if not roi:
        return {}
    out = {}
    common = [ch for ch in mm_chan if ch in roi and ch in mm_true_roi and np.isfinite(roi[ch])]
    if common:
        m = np.array([roi[c] for c in common])
        t = np.array([mm_true_roi[c] for c in common])
        out["ROI_MAE"] = float(np.mean(np.abs(m - t)))
        out["ROI_x_true_median"] = float(np.median((m + 1) / (t + 1)))
        out["ROI_rank_corr"] = float(spearmanr(m, t).correlation) if len(common) > 2 else np.nan
    tot = mm_true_total_roi(rows)
    if contrib and np.isfinite(tot):
        sp = mm_spend_thb.values[rows].sum()
        out["total_ads_contrib_vs_true"] = float(sum(contrib.values()) / (sp * (1 + tot)))
    return out

def mm_logy_contrib(pred_fn, rows):
    full = np.exp(pred_fn(None))[rows]
    return {ch: float((full - np.exp(pred_fn(j))[rows]).sum()) for j, ch in enumerate(mm_chan)}

def mm_naive_index(rows):
    idx = _mm_idx[rows]
    origin = idx.min()
    src = idx - 52
    while (src >= origin).any():
        src = np.where(src >= origin, src - 52, src)
    return src

class SeasonalNaive:
    name, has_roi = "seasonal_naive", False

    def __init__(self, feats):
        self.feats = feats

    def tune(self, tr, va):
        return self

    def fit(self, rows):
        return self

    def predict(self, rows):
        return mm_y[mm_naive_index(rows)]

    def roi(self, rows):
        return None, None

class RidgeLogMMM:
    name, has_roi = "ridge_log_mmm", True

    def __init__(self, feats):
        self.other = [c for c in feats if c not in mm_media]
        self.Xo = mm_df[self.other].values.astype(float) if self.other else np.zeros((mm_n, 0))
        self.mp = {m: (0.3, 0.5) for m in mm_media}
        self.alpha = 1.0

    def _fit(self, Xm, rows, alpha):
        X = np.column_stack([np.ones(rows.sum()), Xm[rows], self.Xo[rows]])
        p = X.shape[1]
        A = np.vstack([X, np.sqrt(alpha) * np.eye(p)[1:]])
        b = np.concatenate([mm_y[rows], np.zeros(p - 1)])
        lo = np.r_[-np.inf, np.zeros(Xm.shape[1]), np.full(self.Xo.shape[1], -np.inf)]
        return lsq_linear(A, b, bounds=(lo, np.full(p, np.inf)), lsmr_tol="auto").x

    def _pred(self, beta, Xm):
        return np.column_stack([np.ones(mm_n), Xm, self.Xo]) @ beta

    def _score(self, mp, alpha, tr, va):
        Xm = mm_media_block(mp)
        b = self._fit(Xm, tr, alpha)
        return float(np.sqrt(np.mean((self._pred(b, Xm)[va] - mm_y[va]) ** 2)))

    def tune(self, tr, va):
        cache = {}
        blocks = {}

        def score(mp, alpha):
            key = (tuple(mp[m] for m in mm_media), alpha)
            if key not in cache:
                cache[key] = self._score(mp, alpha, tr, va)
            return cache[key]

        for _ in range(2):
            self.alpha = min(MM_ALPHAS, key=lambda a: score(self.mp, a))
            for m in mm_media:
                self.mp[m] = min(((l, h) for l in MM_LAMBDAS for h in MM_HALVES),
                                 key=lambda lh: score({**self.mp, m: lh}, self.alpha))
        return self.fit(tr)

    def fit(self, rows):
        self.Xm = mm_media_block(self.mp)
        self.beta = self._fit(self.Xm, rows, self.alpha)
        self.fit_rows = rows
        return self

    def predict(self, rows):
        return self._pred(self.beta, self.Xm)[rows]

    def pred_cf(self, zero):
        Xm = self.Xm if zero is None else mm_media_block(self.mp, zero=zero)
        return self._pred(self.beta, Xm)

    def roi(self, rows):
        contrib = mm_logy_contrib(self.pred_cf, rows)
        return mm_roi_from_contrib(contrib, rows), contrib

    def info(self):
        return {"alpha": self.alpha, "adstock_half": {m: list(v) for m, v in self.mp.items()}}

class HybridNLSMMM:
    name, has_roi = "hybrid_nls_mmm", True

    def __init__(self, feats, use_lift=False):
        self.use_lift = use_lift
        if use_lift:
            self.name = self.name.replace("_mmm", "_lift")
        self.other = [c for c in feats if c not in mm_media]
        self.Xo = mm_df[self.other].values.astype(float) if self.other else np.zeros((mm_n, 0))
        self.pen = 1.0
        self.nm, self.no = len(mm_media), self.Xo.shape[1]
        self.X_raw = mm_df[mm_media].values.astype(float)

    def _unpack(self, th):
        k = 0
        c0 = th[k]; k += 1
        g = th[k:k + self.no]; k += self.no
        B = th[k:k + self.nm]; k += self.nm
        lam = th[k:k + self.nm]; k += self.nm
        half = th[k:k + self.nm]
        return c0, g, B, lam, half

    def _media(self, lam, half, zero=None):
        cols = []
        for j in range(self.nm):
            x = self.X_raw[:, j] if zero is None or j != zero else np.zeros(mm_n)
            a = mm_adstock(x, lam[j])
            cols.append(a / (a + half[j]))
        return np.column_stack(cols)

    def _mu(self, th, zero=None):
        c0, g, B, lam, half = self._unpack(th)
        base = np.exp(c0 + self.Xo @ g)
        return base + self._media(lam, half, zero) @ B, base

    def _lift_pred(self, th, exps):
        _, _, B, lam, half = self._unpack(th)
        A = {j: mm_adstock(self.X_raw[:, j], lam[j]) for j in {e["j"] for e in exps}}
        out = []
        for e in exps:
            j, W = e["j"], e["W"]
            a = A[j]
            prev = a[W[0] - 1] if W[0] > 0 else 0.0
            ac = prev * lam[j] ** np.arange(1, len(W) + 1)
            out.append(B[j] * (a[W] / (a[W] + half[j]) - ac / (ac + half[j])).sum() * self.scale / e["spend_thb"])
        return np.array(out)

    def _fit(self, rows, pen, s_hat=None):
        ys = mm_y[rows]
        self.scale = float(np.exp(ys.mean()))
        ylog = mm_y - np.log(self.scale)
        exps = mm_lift_tests(rows) if self.use_lift else []
        if exps and s_hat is None:
            th_u = self._fit_core(rows, pen, ylog, [], None)
            s_hat = float(np.std(np.log(np.maximum(self._mu(th_u)[0][rows], 1e-9)) - ylog[rows]))
        return self._fit_core(rows, pen, ylog, exps, s_hat)

    def _fit_core(self, rows, pen, ylog, exps, s_hat):
        X1 = np.column_stack([np.ones(rows.sum()), self.Xo[rows]])
        g0 = np.linalg.lstsq(X1, ylog[rows], rcond=None)[0]
        best = None
        for share, lam0, h0 in [(0.15, 0.3, 0.5), (0.05, 0.1, 1.0), (0.3, 0.5, 0.25)]:
            th0 = np.r_[g0[0] + np.log(1 - share), g0[1:], np.full(self.nm, 2 * share / self.nm),
                        np.full(self.nm, lam0), np.full(self.nm, h0)]
            lo = np.r_[-np.inf, np.full(self.no, -np.inf), np.zeros(self.nm), np.zeros(self.nm), np.full(self.nm, 0.03)]
            hi = np.r_[np.inf, np.full(self.no, np.inf), np.full(self.nm, np.inf), np.full(self.nm, 0.9), np.full(self.nm, 5.0)]
            th0 = np.clip(th0, lo + 1e-9, hi - 1e-9)

            if exps:
                obs = np.array([e["iroas"] for e in exps])
                se = np.array([e["se"] for e in exps])

            def resid(th):
                mu, _ = self._mu(th)
                r = np.log(np.maximum(mu[rows], 1e-9)) - ylog[rows]
                if exps:
                    r = np.r_[r, (self._lift_pred(th, exps) - obs) / se * s_hat]
                return np.r_[r, np.sqrt(pen) * th[1:1 + self.no]] if pen > 0 else r

            sol = least_squares(resid, th0, bounds=(lo, hi), method="trf", x_scale="jac", max_nfev=400)
            if best is None or sol.cost < best.cost:
                best = sol
        return best.x

    def _pred(self, th, zero=None):
        mu, _ = self._mu(th, zero)
        return np.log(np.maximum(mu, 1e-12)) + np.log(self.scale)

    def tune(self, tr, va):
        scores = {}
        for pen in MM_NLS_PENALTIES:
            th = self._fit(tr, pen)
            scores[pen] = float(np.sqrt(np.mean((self._pred(th)[va] - mm_y[va]) ** 2)))
        self.pen = min(scores, key=scores.get)
        self.tune_scores = scores
        return self.fit(tr)

    def fit(self, rows):
        self.th = self._fit(rows, self.pen)
        return self

    def predict(self, rows):
        return self._pred(self.th)[rows]

    def roi(self, rows):
        _, _, B, lam, half = self._unpack(self.th)
        M = self._media(lam, half)
        contrib = {ch: float((M[rows, j] * B[j]).sum() * self.scale) for j, ch in enumerate(mm_chan)}
        return mm_roi_from_contrib(contrib, rows), contrib

    def info(self):
        _, _, B, lam, half = self._unpack(self.th)
        ex = mm_lift_tests(mm_tr) if self.use_lift else []
        lift_fit = {}
        if ex:
            pr = self._lift_pred(self.th, ex)
            lift_fit = {"n_lift": len(ex), "lift_z_mean_abs": round(float(np.mean(np.abs((pr - np.array([e['iroas'] for e in ex])) / np.array([e['se'] for e in ex])))), 2)}
        return {"penalty": self.pen, **lift_fit, "adstock": dict(zip(mm_chan, np.round(lam, 3).tolist())),
                "half": dict(zip(mm_chan, np.round(half, 3).tolist()))}

def _mm_ess_min(idata):
    try:
        import arviz as az
        post = idata.posterior
        post = post.to_dataset() if hasattr(post, "to_dataset") else post
        keep = [v for v in post.data_vars if int(np.prod([post[v].sizes[d] for d in post[v].dims if d not in ("chain", "draw")] or [1])) <= 100
                and not any(t in v for t in ("contribution", "lift_measurements", "mu"))]
        e = az.ess(post[keep], method="bulk")
        return float(min(float(e[v].min()) for v in e.data_vars))
    except Exception:
        return np.nan

def _mm_diag(idata):
    rh, dv = np.nan, -1
    try:
        dv = int(np.asarray(idata.sample_stats["diverging"]).sum())
    except Exception:
        pass
    try:
        post = idata.posterior
        vals = []
        for v in post.data_vars:
            x = np.asarray(post[v])
            if x.ndim < 2 or x.shape[0] < 2:
                continue
            x = x.reshape(x.shape[0], x.shape[1], -1)
            n = x.shape[1]
            m = x.mean(axis=1)
            W_ = x.var(axis=1, ddof=1).mean(axis=0)
            B_ = n * m.var(axis=0, ddof=1)
            ok = W_ > 0
            vals.append(np.sqrt(((n - 1) / n * W_[ok] + B_[ok] / n) / W_[ok]))
        if vals:
            rh = float(np.max(np.concatenate(vals)))
    except Exception:
        pass
    return rh, dv

class BayesHybridMMM(HybridNLSMMM):
    name, has_roi = "bayes_hybrid_mmm", True
    L = 13

    def tune(self, tr, va):
        return self.fit(tr)

    def _lagged(self):
        X = self.X_raw
        Lg = np.zeros((mm_n, self.nm, self.L))
        for l in range(self.L):
            Lg[l:, :, l] = X[:mm_n - l]
        return Lg

    def fit(self, rows):
        import pymc as pm
        import pytensor.tensor as pt
        ys = mm_y[rows]
        self.scale = float(np.exp(ys.mean()))
        ylog = mm_y[rows] - np.log(self.scale)
        Lg = self._lagged()[rows]
        sd_g = np.array([2.0 if c == "t" else 0.5 if c.startswith("fourier_") else 0.2 for c in self.other])
        with pm.Model():
            c0 = pm.Normal("c0", 0.0, 1.0)
            g = pm.Normal("g", 0.0, sd_g, shape=self.no) if self.no else pt.zeros(0)
            B = pm.HalfNormal("B", 0.2, shape=self.nm)
            lam = pm.Beta("lam", 2.0, 3.0, shape=self.nm)
            half = pm.Gamma("half", 2.0, 4.0, shape=self.nm)
            sigma = pm.HalfNormal("sigma", 0.2)
            w = lam[:, None] ** np.arange(self.L)[None, :]
            w = w / w.sum(axis=1, keepdims=True)
            a = (pt.as_tensor_variable(Lg) * w[None, :, :]).sum(axis=2)
            sat = a / (a + half[None, :])
            base = pt.exp(c0 + (pt.as_tensor_variable(self.Xo[rows]) @ g if self.no else 0.0))
            mu = base + sat @ B
            pm.Normal("obs", pt.log(mu), sigma, observed=ylog)
            exps = mm_lift_tests(rows) if self.use_lift else []
            self.n_lift = len(exps)
            if exps:
                Lfull = self._lagged()
                K = max(len(e["W"]) for e in exps)
                LE = np.zeros((len(exps), K, self.L)); LC = np.zeros_like(LE); MK = np.zeros((len(exps), K))
                for i, e in enumerate(exps):
                    j, W = e["j"], e["W"]
                    for k, t in enumerate(W):
                        LE[i, k] = Lfull[t, j]
                        lag_t = t - np.arange(self.L)
                        LC[i, k] = np.where(np.isin(lag_t, W), 0.0, Lfull[t, j])
                        MK[i, k] = 1.0
                ce = np.array([e["j"] for e in exps])
                wE = w[ce]
                aE = (pt.as_tensor_variable(LE) * wE[:, None, :]).sum(axis=2)
                aC = (pt.as_tensor_variable(LC) * wE[:, None, :]).sum(axis=2)
                hE = half[ce][:, None]
                diff = (aE / (aE + hE) - aC / (aC + hE)) * MK
                iroas = B[ce] * diff.sum(axis=1) * self.scale / np.array([e["spend_thb"] for e in exps])
                pm.Normal("lift_obs", iroas, np.array([e["se"] for e in exps]), observed=np.array([e["iroas"] for e in exps]))
            idata = pm.sample(draws=MM_PYMC["draws"], tune=MM_PYMC["tune"], chains=MM_PYMC["chains"],
                              target_accept=max(MM_PYMC["target_accept"], 0.95), random_seed=MM_SEED, progressbar=False)
        post = idata.posterior
        S = post.sizes["chain"] * post.sizes["draw"]
        take = np.linspace(0, S - 1, min(S, MM_PYMC_MAX_DRAWS_USED)).astype(int)
        flat = lambda v: post[v].values.reshape(S, *post[v].values.shape[2:])[take]
        self.draws = {"c0": flat("c0"), "g": flat("g") if self.no else np.zeros((len(take), 0)),
                      "B": flat("B"), "lam": flat("lam"), "half": flat("half")}
        self.rhat_max, self.divergences = _mm_diag(idata)
        self.ess_min = _mm_ess_min(idata)
        self.fit_rows = rows
        return self

    def _media_draw(self, lam, half, zero=None):
        Lg = self._lagged()
        if zero is not None:
            Lg[:, zero, :] = 0.0
        w = lam[:, None] ** np.arange(self.L)[None, :]
        w = w / w.sum(axis=1, keepdims=True)
        a = (Lg * w[None]).sum(axis=2)
        return a / (a + half[None, :])

    def predict(self, rows):
        d = self.draws
        preds = []
        for s in range(len(d["c0"])):
            mu = np.exp(d["c0"][s] + self.Xo @ d["g"][s]) + self._media_draw(d["lam"][s], d["half"][s]) @ d["B"][s]
            preds.append(np.log(mu))
        return np.mean(preds, axis=0)[rows] + np.log(self.scale)

    def roi(self, rows):
        d = self.draws
        sp = mm_spend_thb.values[rows].sum(axis=0)
        per = []
        for s in range(len(d["c0"])):
            M = self._media_draw(d["lam"][s], d["half"][s])
            per.append((M[rows] * d["B"][s]).sum(axis=0) * self.scale)
        per = np.array(per)
        self.roi_draws = per / sp[None, :] - 1
        contrib = dict(zip(mm_chan, per.mean(axis=0).tolist()))
        return mm_roi_from_contrib(contrib, rows), contrib

    def roi_interval(self):
        if not hasattr(self, "roi_draws"):
            return {}
        lo, hi = np.percentile(self.roi_draws, [5, 95], axis=0)
        return {ch: (float(a), float(b)) for ch, a, b in zip(mm_chan, lo, hi)}

    def info(self):
        return {"rhat_max": self.rhat_max, "divergences": self.divergences, "ess_bulk_min": self.ess_min, "n_lift": getattr(self, "n_lift", 0),
                "lam_mean": dict(zip(mm_chan, np.round(self.draws["lam"].mean(0), 3).tolist())),
                "half_mean": dict(zip(mm_chan, np.round(self.draws["half"].mean(0), 3).tolist()))}

class PyMCMarketingMMM:
    name, has_roi = "pymc_marketing_mmm", True

    def __init__(self, feats, use_lift=False):
        self.use_lift = use_lift
        if use_lift:
            self.name = "pymc_marketing_lift"
        self.other = [c for c in feats if c not in mm_media]
        X = mm_spend_thb.copy()
        X.columns = [f"ch_{c}" for c in mm_chan]
        self.channels = list(X.columns)
        for c in self.other:
            X[c] = mm_df[c].values
        X.insert(0, "date", mm_df.index)
        self.X = X.reset_index(drop=True)

    def tune(self, tr, va):
        return self.fit(tr)

    def fit(self, rows):
        from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation
        kw = dict(date_column="date", channel_columns=self.channels, adstock=GeometricAdstock(l_max=8),
                  saturation=LogisticSaturation(), control_columns=self.other or None)
        Xf = self.X[rows].reset_index(drop=True)
        yf = pd.Series(mm_y_thb[rows], name="y")
        self.n_lift = 0
        if self.use_lift:
            self.mmm = MMM(**kw, time_varying_intercept=True)
            self.link = "identity + time_varying_intercept"
            exps = mm_lift_tests(rows)
            if exps:
                lt = pd.DataFrame([{"channel": f"ch_{e['channel']}", "x": e["spend_thb"] / len(e["W"]),
                                    "delta_x": -e["spend_thb"] / len(e["W"]),
                                    "delta_y": -e["iroas"] * e["spend_thb"] / len(e["W"]),
                                    "sigma": e["se"] * e["spend_thb"] / len(e["W"])} for e in exps])
                self.mmm.build_model(Xf, yf)
                self.mmm.add_lift_test_measurements(lt)
                self.n_lift = len(lt)
                self.lift_exps, self.lift_df = exps, lt
        else:
            try:
                self.mmm = MMM(**kw, link="log")
                self.link = "log"
            except TypeError:
                self.mmm = MMM(**kw)
                self.link = "identity"
        self.mmm.fit(Xf, yf, chains=MM_PYMC["chains"], draws=MM_PYMC["draws"], tune=MM_PYMC["tune"],
                     target_accept=MM_PYMC["target_accept"], random_seed=MM_SEED, progressbar=False)
        self.fit_end = int(_mm_idx[rows].max())
        self.fit_rows = rows
        self.target_scale = 1.0
        try:
            self.target_scale = float(self.mmm.get_scales_as_xarray()["target_scale"])
        except Exception:
            pass
        chk = np.asarray(self.mmm.predict(Xf.iloc[:52], extend_idata=False, random_seed=MM_SEED), dtype=float).mean() * self.target_scale
        if not 0.2 < chk / mm_y_thb[_mm_idx[rows][:52]].mean() < 5:
            self.target_scale *= float(mm_y_thb[rows].max()) if self.target_scale == 1.0 else 1.0
        return self

    def _predict_upto(self, X, end):
        p = self.mmm.predict(X.iloc[:end + 1].reset_index(drop=True), extend_idata=False, random_seed=MM_SEED)
        p = np.asarray(p, dtype=float).reshape(-1) * self.target_scale
        out = np.full(mm_n, np.nan)
        out[:end + 1] = p
        return out

    def predict(self, rows):
        end = int(_mm_idx[rows].max())
        p = self._predict_upto(self.X, end)
        return np.log(np.maximum(p, 1e-9))[rows]

    def roi(self, rows):
        end = int(_mm_idx[rows].max())
        full = self._predict_upto(self.X, end)
        contrib = {}
        for ch, col in zip(mm_chan, self.channels):
            Xc = self.X.copy()
            Xc[col] = 0.0
            contrib[ch] = float((full - self._predict_upto(Xc, end))[rows].sum())
        return mm_roi_from_contrib(contrib, rows), contrib

    def _post(self):
        idata = getattr(self.mmm, "idata", None)
        return idata.posterior if idata is not None and hasattr(idata, "posterior") else None

    def roi_interval(self):
        post = self._post()
        if post is None or "channel_contribution" not in post or not self.link.startswith("identity"):
            return {}
        cc = post["channel_contribution"].sel(channel=self.channels).transpose("chain", "draw", "date", "channel").values
        per = cc.reshape(-1, cc.shape[2], cc.shape[3]).sum(axis=1) * self.target_scale
        sp = mm_spend_thb.values[self.fit_rows].sum(axis=0)
        self.roi_draws = per / sp[None, :] - 1
        lo, hi = np.percentile(self.roi_draws, [5, 95], axis=0)
        return {ch: (float(a), float(b)) for ch, a, b in zip(mm_chan, lo, hi)}

    def lift_implied(self):
        post = self._post()
        v = "lift_measurements_model_estimated_lift_original_scale"
        if post is None or v not in post or not getattr(self, "lift_exps", None):
            return pd.DataFrame()
        d = post[v].values.reshape(-1, post[v].shape[-1])
        x = self.lift_df["x"].values
        imp = -d / x[None, :]
        return pd.DataFrame({"experiment_id": [e["experiment_id"] for e in self.lift_exps],
                             "model_iroas": imp.mean(0), "model_iroas_p05": np.percentile(imp, 5, 0),
                             "model_iroas_p95": np.percentile(imp, 95, 0)})

    def info(self):
        if not hasattr(self, "_diag"):
            idata = getattr(self.mmm, "idata", None) or getattr(self.mmm, "fit_result", None)
            rh, dv = _mm_diag(idata) if idata is not None else (np.nan, -1)
            self._diag = {"rhat_max": rh, "divergences": dv, "ess_bulk_min": _mm_ess_min(idata) if idata is not None else np.nan}
        return {"link": self.link, "n_lift": self.n_lift, **self._diag}

class SarimaxMMM:
    name, has_roi = "sarimax", True

    def __init__(self, feats, media_params):
        self.other = [c for c in feats if c not in mm_media]
        self.mp = media_params
        self.orders = [(1, 0, 0), (1, 0, 1), (2, 0, 0)]

    def _exog(self, zero=None):
        return np.column_stack([mm_media_block(self.mp, zero=zero), mm_df[self.other].values.astype(float)])

    def _fit(self, rows, order):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        X = self._exog()
        self.ymean = float(mm_y[rows].mean())
        m = SARIMAX(mm_y[rows] - self.ymean, exog=X[rows], order=order, trend="c")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return m.fit(disp=False, maxiter=500)

    def tune(self, tr, va):
        scores = {}
        for od in self.orders:
            try:
                r = self._fit(tr, od)
                p = np.asarray(r.forecast(steps=int(va.sum()), exog=self._exog()[va])) + self.ymean
                scores[od] = float(np.sqrt(np.mean((np.asarray(p) - mm_y[va]) ** 2)))
            except Exception as e:
                print(f"    sarimax {od} ไม่ผ่าน: {type(e).__name__}: {str(e)[:150]}")
                continue
        if not scores:
            raise RuntimeError("SARIMAX fit ไม่ผ่านทุก order")
        self.order = min(scores, key=scores.get)
        return self.fit(tr)

    def fit(self, rows):
        self.res = self._fit(rows, self.order)
        self.fit_rows = rows
        self.fit_end = int(_mm_idx[rows].max())
        return self

    def predict(self, rows):
        X = self._exog()
        start = int(_mm_idx[rows].min())
        res = self.res
        if start > self.fit_end + 1:
            gap = np.arange(self.fit_end + 1, start)
            res = res.append(mm_y[gap] - self.ymean, exog=X[gap], refit=False)
        p = res.forecast(steps=int(rows.sum()), exog=X[rows])
        return np.asarray(p, dtype=float) + self.ymean

    def roi(self, rows):
        k = len(mm_media)
        params = pd.Series(np.asarray(self.res.params), index=self.res.model.param_names)
        bm = np.array([params[f"x{j + 1}"] for j in range(k)])
        Xm = mm_media_block(self.mp)
        contrib = {}
        for j, ch in enumerate(mm_chan):
            Xz = mm_media_block(self.mp, zero=j)
            diff = (Xm[:, j] - Xz[:, j]) * bm[j]
            contrib[ch] = float((mm_y_thb - np.exp(mm_y - diff))[rows].sum())
        self.media_coef = dict(zip(mm_chan, bm.round(4).tolist()))
        return mm_roi_from_contrib(contrib, rows), contrib

    def info(self):
        return {"order": self.order, "media_coef": getattr(self, "media_coef", None)}

class HGBMMM:
    name, has_roi = "hgb_mmm", True

    def __init__(self, feats, media_params):
        self.other = [c for c in feats if c not in mm_media]
        self.mp = media_params
        self.grid = [dict(max_depth=d, learning_rate=lr, max_iter=it, min_samples_leaf=msl)
                     for d in (2, 3) for lr in (0.03, 0.1) for it in (200, 500) for msl in (10, 20)]

    def _X(self, zero=None):
        A = []
        for j, m in enumerate(mm_media):
            x = mm_df[m].values.astype(float)
            if zero is not None and j == zero:
                x = np.zeros_like(x)
            A.append(mm_adstock(x, self.mp[m][0]))
        return np.column_stack(A + [mm_df[self.other].values.astype(float)])

    def _fit(self, rows, hp):
        from sklearn.ensemble import HistGradientBoostingRegressor
        t = mm_df["t"].values if "t" in mm_df.columns else _mm_idx / _mm_idx[rows].max()
        self.tcoef = np.polyfit(t[rows], mm_y[rows], 1)
        self.trend = np.polyval(self.tcoef, t)
        mono = [1] * len(mm_media) + [0] * len(self.other)
        m = HistGradientBoostingRegressor(random_state=MM_SEED, monotonic_cst=mono, l2_regularization=1.0, **hp)
        X = self._X()
        m.fit(X[rows], mm_y[rows] - self.trend[rows])
        return m

    def tune(self, tr, va):
        X = self._X()
        scores = []
        for hp in self.grid:
            m = self._fit(tr, hp)
            p = self.trend[va] + m.predict(X[va])
            scores.append(float(np.sqrt(np.mean((p - mm_y[va]) ** 2))))
        self.hp = self.grid[int(np.argmin(scores))]
        return self.fit(tr)

    def fit(self, rows):
        self.model = self._fit(rows, self.hp)
        return self

    def pred_cf(self, zero):
        return self.trend + self.model.predict(self._X(zero))

    def predict(self, rows):
        return self.pred_cf(None)[rows]

    def roi(self, rows):
        contrib = mm_logy_contrib(self.pred_cf, rows)
        return mm_roi_from_contrib(contrib, rows), contrib

    def info(self):
        return self.hp

class ProphetMMM:
    name, has_roi = "prophet", True

    def __init__(self, feats, media_params):
        self.other = [c for c in feats if c not in mm_media and c != "t"]
        self.mp = media_params

    def _frame(self, zero=None):
        Xm = mm_media_block(self.mp, zero=zero)
        d = pd.DataFrame({"ds": mm_df.index, "y": mm_y_thb})
        for j, ch in enumerate(mm_chan):
            d[f"m_{ch}"] = Xm[:, j]
        for c in self.other:
            d[c] = mm_df[c].values
        return d

    def tune(self, tr, va):
        scores = {}
        for cps in (0.01, 0.05, 0.2):
            self.cps = cps
            self.fit(tr)
            scores[cps] = float(np.sqrt(np.mean((self.predict(va) - mm_y[va]) ** 2)))
        self.cps = min(scores, key=scores.get)
        return self.fit(tr)

    def fit(self, rows):
        import logging
        from prophet import Prophet
        logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
        logging.getLogger("prophet").setLevel(logging.WARNING)
        m = Prophet(yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False,
                    seasonality_mode="multiplicative", changepoint_prior_scale=self.cps)
        for ch in mm_chan:
            m.add_regressor(f"m_{ch}", mode="multiplicative", prior_scale=1.0, standardize=False)
        for c in self.other:
            m.add_regressor(c, mode="multiplicative", prior_scale=0.5)
        m.fit(self._frame()[rows])
        self.m = m
        return self

    def pred_cf(self, zero):
        return np.log(np.maximum(self.m.predict(self._frame(zero).drop(columns="y"))["yhat"].values, 1e-9))

    def predict(self, rows):
        return self.pred_cf(None)[rows]

    def roi(self, rows):
        contrib = mm_logy_contrib(self.pred_cf, rows)
        return mm_roi_from_contrib(contrib, rows), contrib

    def info(self):
        return {"changepoint_prior_scale": self.cps}

_mm_chronos_pipe = None

def _mm_chronos():
    global _mm_chronos_pipe
    if _mm_chronos_pipe is None:
        import torch
        from chronos import BaseChronosPipeline
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _mm_chronos_pipe = BaseChronosPipeline.from_pretrained(MM_CHRONOS_MODEL, device_map=dev)
        print(f"โหลด {MM_CHRONOS_MODEL} บน {dev}")
    return _mm_chronos_pipe

class Chronos2:
    has_roi = False

    def __init__(self, feats, media_params=None, with_cov=False):
        self.with_cov = with_cov
        self.name = "chronos2_cov" if with_cov else "chronos2"
        self.has_roi = with_cov
        self.feats = list(feats) if with_cov else []
        self.mp = media_params
        self._cache = {}

    def tune(self, tr, va):
        return self

    def fit(self, rows):
        return self

    def _cov(self, zero=None):
        if not self.with_cov:
            return pd.DataFrame(index=mm_df.index)
        d = mm_df[[c for c in self.feats if c not in mm_media]].copy()
        if self.mp:
            Xm = mm_media_block(self.mp, zero=zero)
            for j, m in enumerate(mm_media):
                d[m] = Xm[:, j]
        else:
            for j, m in enumerate(mm_media):
                d[m] = 0.0 if zero == j else mm_df[m].values
        return d

    def _forecast(self, rows, zero=None):
        key = (int(_mm_idx[rows].min()), int(rows.sum()), zero)
        if key in self._cache:
            return self._cache[key]
        start = int(_mm_idx[rows].min())
        h = int(rows.sum())
        cov = self._cov(zero)
        ctx = pd.DataFrame({"item_id": "y", "timestamp": mm_df.index[:start], "target": mm_y[:start]})
        ctx = pd.concat([ctx, cov.iloc[:start].reset_index(drop=True)], axis=1)
        kw = dict(id_column="item_id", timestamp_column="timestamp", target="target",
                  prediction_length=h, quantile_levels=[0.1, 0.5, 0.9])
        if self.with_cov:
            fut = pd.concat([pd.DataFrame({"item_id": "y", "timestamp": mm_df.index[start:start + h]}),
                             cov.iloc[start:start + h].reset_index(drop=True)], axis=1)
            kw["future_df"] = fut
        out = _mm_chronos().predict_df(ctx, **kw)
        col = "predictions" if "predictions" in out.columns else "0.5"
        p = out[col].values.astype(float)[:h]
        self._cache[key] = p
        return p

    def predict(self, rows):
        return self._forecast(rows)

    def roi(self, rows):
        if not self.with_cov:
            return None, None
        full = np.exp(self._forecast(rows))
        contrib = {ch: float((full - np.exp(self._forecast(rows, zero=j))).sum()) for j, ch in enumerate(mm_chan)}
        return mm_roi_from_contrib(contrib, rows), contrib

display(Markdown("## 2) Train บน train -> จูน/วัดผลบน valid 2024 (ยังไม่แตะ test)"))
mm_models, mm_rows, mm_preds, mm_rois = {}, [], {}, []
_MM_BAYES = {"bayes_hybrid_mmm", "bayes_hybrid_lift", "pymc_marketing_mmm", "pymc_marketing_lift"}
mm_errors = {}

def _mm_run(key, build):
    t0 = time.time()
    try:
        model = build().tune(mm_tr, mm_va)
        pv = np.asarray(model.predict(mm_va), dtype=float)
        if not np.isfinite(pv).all():
            raise ValueError("ทำนาย valid ได้ค่า NaN/inf")
        roi_rows = mm_va if isinstance(model, Chronos2) else mm_tr
        roi, contrib = model.roi(roi_rows) if model.has_roi else (None, None)
        row = {"model": key[0], "feature_set": key[1], "n_features": len(mm_feature_sets.get(key[1], [])),
               **{f"valid_{k}": v for k, v in mm_metrics(mm_va, pv).items()},
               **mm_roi_scores(roi, contrib, roi_rows), "roi_window": "valid" if roi_rows is mm_va else "train",
               "fit_sec": round(time.time() - t0, 1)}
        if key[0] in _MM_BAYES:
            inf = model.info() if hasattr(model, "info") else {}
            rh, dv = float(inf.get("rhat_max", np.nan)), float(inf.get("divergences", np.nan))
            n_draw = MM_PYMC["chains"] * MM_PYMC["draws"]
            row.update({"rhat_max": rh, "divergences": dv, "ess_bulk_min": inf.get("ess_bulk_min", np.nan),
                        "converged": bool(np.isfinite(rh) and rh <= MM_RHAT_MAX and 0 <= dv <= MM_DIV_MAX_FRAC * n_draw)})
        else:
            row.update({"rhat_max": np.nan, "divergences": np.nan, "ess_bulk_min": np.nan, "converged": True})
        mm_models[key] = model
        mm_preds[key] = {"valid": pv}
        mm_rows.append(row)
        if roi:
            ivl = model.roi_interval() if hasattr(model, "roi_interval") else {}
            for ch in mm_chan:
                mm_rois.append({"model": key[0], "feature_set": key[1], "channel": ch, "model_roi": roi.get(ch),
                                "model_roi_p05": ivl.get(ch, (np.nan, np.nan))[0], "model_roi_p95": ivl.get(ch, (np.nan, np.nan))[1],
                                "true_roi": mm_true_roi.get(ch, np.nan), "contribution_thb": contrib.get(ch),
                                "spend_thb": float(mm_spend_thb[ch].values[roi_rows].sum()), "roi_window": row["roi_window"]})
        print(f"  ok  {key[0]:<20} {key[1]}  valid MAPE {row['valid_MAPE_%']:.2f}%"
              + (f" | ROI MAE {row['ROI_MAE']:.3f}" if "ROI_MAE" in row else "")
              + (f" | R-hat {row['rhat_max']:.3f}, divergence {row['divergences']:.0f}, ESS {row['ess_bulk_min']:.0f}"
                 + ("" if row["converged"] else " -> ยังไม่ลู่เข้า") if key[0] in _MM_BAYES else "") + f" | {row['fit_sec']} s")
    except Exception as e:
        mm_errors[key] = f"{type(e).__name__}: {e}"
        print(f"  ข้าม {key[0]:<20} {key[1]}  -> {type(e).__name__}: {str(e)[:300]}")

for fs, feats in mm_feature_sets.items():
    print(f"\nชุดฟีเจอร์ {fs} ({len(feats)} ตัว)")
    if MM_RUN.get("seasonal_naive") and fs == list(mm_feature_sets)[0]:
        _mm_run(("seasonal_naive", "-"), lambda: SeasonalNaive(feats))
    if MM_RUN.get("ridge_log_mmm"):
        _mm_run(("ridge_log_mmm", fs), lambda: RidgeLogMMM(feats))
    _mp = mm_models[("ridge_log_mmm", fs)].mp if ("ridge_log_mmm", fs) in mm_models else {m: (0.3, 0.5) for m in mm_media}
    if MM_RUN.get("hybrid_nls_mmm"):
        _mm_run(("hybrid_nls_mmm", fs), lambda: HybridNLSMMM(feats))
    if MM_RUN.get("sarimax"):
        _mm_run(("sarimax", fs), lambda: SarimaxMMM(feats, _mp))
    if MM_RUN.get("hgb_mmm"):
        _mm_run(("hgb_mmm", fs), lambda: HGBMMM(feats, _mp))
    if MM_RUN.get("prophet"):
        _mm_run(("prophet", fs), lambda: ProphetMMM(feats, _mp))
    if MM_RUN.get("bayes_hybrid_mmm"):
        _mm_run(("bayes_hybrid_mmm", fs), lambda: BayesHybridMMM(feats))
    if MM_RUN.get("pymc_marketing_mmm"):
        _mm_run(("pymc_marketing_mmm", fs), lambda: PyMCMarketingMMM(feats))
    if MM_RUN.get("hybrid_nls_lift") and mm_lift_all:
        _mm_run(("hybrid_nls_lift", fs), lambda: HybridNLSMMM(feats, use_lift=True))
    if MM_RUN.get("bayes_hybrid_lift") and mm_lift_all:
        _mm_run(("bayes_hybrid_lift", fs), lambda: BayesHybridMMM(feats, use_lift=True))
    if MM_RUN.get("pymc_marketing_lift") and mm_lift_all:
        _mm_run(("pymc_marketing_lift", fs), lambda: PyMCMarketingMMM(feats, use_lift=True))
    if MM_RUN.get("chronos2") and fs == list(mm_feature_sets)[0]:
        _mm_run(("chronos2", "-"), lambda: Chronos2(feats))
    if MM_RUN.get("chronos2_cov"):
        _mm_run(("chronos2_cov", fs), lambda: Chronos2(feats, _mp, with_cov=True))

if not mm_rows:
    raise RuntimeError("ไม่มีโมเดลไหนรันผ่าน: " + json.dumps(mm_errors, ensure_ascii=False))
mm_leaderboard_df = pd.DataFrame(mm_rows)

_lb = mm_leaderboard_df
_naive = _lb.loc[_lb["model"] == "seasonal_naive", "valid_MAPE_%"]
mm_naive_mape = float(_naive.iloc[0]) if len(_naive) else np.nan
_lb["beats_naive_valid"] = _lb["valid_MAPE_%"] < mm_naive_mape if np.isfinite(mm_naive_mape) else np.nan
mm_best_forecast = tuple(_lb.sort_values("valid_MAPE_%").iloc[0][["model", "feature_set"]])

_roi_models = {k[0] for k, m in mm_models.items() if m.has_roi}
for _c in ("ROI_MAE", "total_ads_contrib_vs_true"):
    if _c not in _lb.columns:
        _lb[_c] = np.nan
if "converged" not in _lb.columns:
    _lb["converged"] = True
_lo, _hi = MM_CONTRIB_RANGE
_lb["has_roi"] = _lb["model"].isin(_roi_models) & _lb["ROI_MAE"].notna()
_lb["contrib_ok"] = _lb["total_ads_contrib_vs_true"].between(_lo, _hi)
_lb["budget_eligible"] = _lb["has_roi"] & (_lb["beats_naive_valid"] == True) & _lb["contrib_ok"] & (_lb["converged"] == True)
_cand = _lb[_lb["budget_eligible"]].copy()
mm_best_budget = None
if len(_cand):
    _cand["score"] = _cand["valid_MAPE_%"].rank() + _cand["ROI_MAE"].rank()
    _cand = _cand.sort_values(["score", "valid_MAPE_%", "ROI_MAE"])
    mm_best_budget = tuple(_cand.iloc[0][["model", "feature_set"]])
    _lb["budget_score"] = _lb.index.map(_cand["score"].to_dict())
else:
    _why = _lb[_lb["has_roi"]][["model", "feature_set", "beats_naive_valid", "total_ads_contrib_vs_true", "converged", "rhat_max", "divergences"]]
    print(f"ไม่มีโมเดลไหนผ่านเกณฑ์จัดงบ (ชนะ naive + ยอดโฆษณารวม {_lo}-{_hi} เท่าของจริง + ลู่เข้า R-hat <= {MM_RHAT_MAX}) "
          f"-> ยังไม่ควรเอาไปทำ optimizer")
    display(_why.round(3))

display(Markdown("### ตารางผลบน valid 2024 (เรียงตาม MAPE)"))
display(_lb.sort_values("valid_MAPE_%").round(4))
print(f"\nseasonal naive valid MAPE = {mm_naive_mape:.2f}%")
print(f"ทำนายแม่นสุดบน valid: {mm_best_forecast}")
print(f"เลือกไว้จัดงบ (ผ่านเกณฑ์ แล้วแม่น + ROI ใกล้จริง): {mm_best_budget if mm_best_budget else 'ไม่มีตัวที่ผ่านเกณฑ์'}")
with open(f"{MM_OUT}/selection.json", "w", encoding="utf-8") as f:
    json.dump({"build_id": mm_build_id, "locked_before_test": True, "best_forecast": list(mm_best_forecast),
               "best_budget": list(mm_best_budget) if mm_best_budget else None, "contrib_range": list(MM_CONTRIB_RANGE),
               "rhat_max": MM_RHAT_MAX, "div_max_frac": MM_DIV_MAX_FRAC, "focus": list(MM_FOCUS) if MM_FOCUS else None, "pymc": MM_PYMC,
               "naive_valid_mape": mm_naive_mape,
               "refit_for_test": MM_REFIT_FOR_TEST, "errors": {f"{k[0]}|{k[1]}": v for k, v in mm_errors.items()}},
              f, ensure_ascii=False, indent=1)

display(Markdown("## 3) ผลบน test 2025 (ล็อกตัวที่เลือกจาก valid ไว้แล้ว)"))
_trva = mm_tr | mm_va
_test_rows = []
for key, model in mm_models.items():
    try:
        if MM_REFIT_FOR_TEST and not isinstance(model, (SeasonalNaive, Chronos2, SarimaxMMM)):
            model.fit(_trva)
        pt_ = np.asarray(model.predict(mm_te), dtype=float)
        mm_preds[key]["test"] = pt_
        _test_rows.append({"model": key[0], "feature_set": key[1], **{f"test_{k}": v for k, v in mm_metrics(mm_te, pt_).items()}})
    except Exception as e:
        print(f"  test ไม่ผ่าน {key}: {type(e).__name__}: {str(e)[:200]}")
mm_leaderboard_df = _lb.merge(pd.DataFrame(_test_rows), on=["model", "feature_set"], how="left")
_naive_test = mm_leaderboard_df.loc[mm_leaderboard_df["model"] == "seasonal_naive", "test_MAPE_%"]
mm_naive_test_mape = float(_naive_test.iloc[0]) if len(_naive_test) else np.nan
mm_leaderboard_df["beats_naive_test"] = mm_leaderboard_df["test_MAPE_%"] < mm_naive_test_mape
mm_leaderboard_df["selected"] = ""
for tag, key in (("แม่นสุด(valid)", mm_best_forecast), ("จัดงบ", mm_best_budget)):
    if key is None:
        continue
    sel = (mm_leaderboard_df["model"] == key[0]) & (mm_leaderboard_df["feature_set"] == key[1])
    mm_leaderboard_df.loc[sel, "selected"] = (mm_leaderboard_df.loc[sel, "selected"] + " " + tag).str.strip()
_show = ["model", "feature_set", "n_features", "selected", "valid_MAPE_%", "test_MAPE_%", "valid_WAPE_%", "test_WAPE_%",
         "valid_RMSE_log", "test_RMSE_log", "valid_bias_%", "test_bias_%", "beats_naive_valid", "beats_naive_test",
         "ROI_MAE", "ROI_x_true_median", "ROI_rank_corr", "total_ads_contrib_vs_true", "rhat_max", "divergences", "ess_bulk_min",
         "converged", "budget_eligible", "roi_window", "fit_sec"]
display(mm_leaderboard_df[[c for c in _show if c in mm_leaderboard_df.columns]].sort_values("valid_MAPE_%").round(4))

for tag, key in (("ตัวจัดงบ", mm_best_budget), ("ตัวแม่นสุด", mm_best_forecast)):
    if key is None:
        print("ตัวจัดงบ: ไม่มีโมเดลที่ผ่านเกณฑ์")
        continue
    r = mm_leaderboard_df[(mm_leaderboard_df["model"] == key[0]) & (mm_leaderboard_df["feature_set"] == key[1])].iloc[0]
    print(f"{tag} {key}: test MAPE {r['test_MAPE_%']:.2f}% vs seasonal naive {mm_naive_test_mape:.2f}% -> "
          + ("ชนะ baseline" if r["test_MAPE_%"] < mm_naive_test_mape else "แพ้ baseline"))

display(Markdown("## 4) ROI ที่โมเดลหาได้ เทียบ ROI จริงของ sim"))
mm_roi_df = pd.DataFrame(mm_rois)
if len(mm_roi_df):
    mm_roi_df["abs_err"] = (mm_roi_df["model_roi"] - mm_roi_df["true_roi"]).abs()
    mm_roi_df["roas_ratio"] = (mm_roi_df["model_roi"] + 1) / (mm_roi_df["true_roi"] + 1)
    _piv = mm_roi_df.pivot_table(index=["model", "feature_set"], columns="channel", values="model_roi")
    if mm_true_roi:
        _piv.loc[("TRUE (sim)", ""), :] = [mm_true_roi.get(c, np.nan) for c in _piv.columns]
    display(_piv.round(3))
    _bk = mm_best_budget or (tuple(MM_FOCUS) if MM_FOCUS and tuple(MM_FOCUS) in mm_models else None)
    _b = mm_roi_df[(mm_roi_df["model"] == _bk[0]) & (mm_roi_df["feature_set"] == _bk[1])].copy() if _bk else mm_roi_df.iloc[:0]
    if len(_b):
        _b["model_rank"] = _b["model_roi"].rank(ascending=False).astype(int)
        _b["true_rank"] = _b["true_roi"].rank(ascending=False)
        _b["true_in_p05_p95"] = ((_b["true_roi"] >= _b["model_roi_p05"]) & (_b["true_roi"] <= _b["model_roi_p95"])).where(_b["model_roi_p05"].notna())
        display(Markdown(f"**{'ตัวจัดงบ' if mm_best_budget else 'ตัวที่รัน (ยังไม่ผ่านเกณฑ์จัดงบ)'} {_bk}: ROI รายช่องทาง "
                         f"(p05/p95 = ช่วง 90% จาก posterior ; rank 1 = ROI สูงสุด)**"))
        display(_b[["channel", "model_roi", "model_roi_p05", "model_roi_p95", "true_roi", "true_in_p05_p95", "model_rank", "true_rank",
                    "abs_err", "spend_thb", "contribution_thb"]].sort_values("true_rank").round(3))

mm_pred_df = pd.DataFrame({"week_start": mm_df.index, "split": mm_split, "y_thb": mm_y_thb})
for key, p in mm_preds.items():
    col = np.full(mm_n, np.nan)
    col[mm_va] = p["valid"]
    if "test" in p:
        col[mm_te] = p["test"]
    mm_pred_df[f"{key[0]}|{key[1]}"] = np.exp(col)

fig, ax = plt.subplots(2, 1, figsize=(13, 8.5))
_win = mm_va | mm_te
_wk = mm_df.index[_win]
ax[0].plot(_wk, mm_y_thb[_win] / 1e6, color="black", lw=2, label="actual")
_keys = [k for k in [("seasonal_naive", "-"), mm_best_forecast, mm_best_budget] if k]
for key, colr in zip(dict.fromkeys(_keys), ["#9aa0a6", "#1a73e8", "#e8710a"]):
    if key in mm_preds:
        ax[0].plot(_wk, mm_pred_df[f"{key[0]}|{key[1]}"].values[_win] / 1e6, color=colr, lw=1.6, label=f"{key[0]} ({key[1]})")
ax[0].axvline(mm_df.index[mm_te][0], color="#5f6368", ls="--", lw=1)
ax[0].set_title("Weekly revenue: valid 2024 | test 2025 (M THB)", loc="left")
ax[0].legend(frameon=False, fontsize=8)
ax[0].spines[["top", "right"]].set_visible(False)
_roi_key = mm_best_budget
if _roi_key is None and len(mm_roi_df):
    _tmp = _lb[_lb["has_roi"] & _lb["total_ads_contrib_vs_true"].notna()]
    if len(_tmp):
        _r = _tmp.iloc[(np.log(_tmp["total_ads_contrib_vs_true"].clip(lower=1e-6))).abs().argsort().iloc[0]]
        _roi_key = (_r["model"], _r["feature_set"])
if len(mm_roi_df) and mm_true_roi and _roi_key:
    _bb = mm_roi_df[(mm_roi_df["model"] == _roi_key[0]) & (mm_roi_df["feature_set"] == _roi_key[1])].set_index("channel")
    xs = np.arange(len(mm_chan))
    ax[1].bar(xs - 0.2, [mm_true_roi.get(c, np.nan) for c in mm_chan], 0.4, color="#5f6368", label="true ROI (sim)")
    ax[1].bar(xs + 0.2, _bb.reindex(mm_chan)["model_roi"].values, 0.4, color="#e8710a", label=f"{_roi_key[0]} ({_roi_key[1]})" + ("" if mm_best_budget else " - not eligible"))
    ax[1].set_xticks(xs, mm_chan)
    ax[1].axhline(0, color="black", lw=0.8)
    ax[1].set_title("ROI by channel: model vs truth", loc="left")
    ax[1].legend(frameon=False, fontsize=8)
    ax[1].spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{MM_OUT}/compare.png", dpi=120)
plt.show()

display(Markdown("## 5) ตรวจ lift test รายช่องทาง: ค่าที่วัดได้ vs ค่าจริงของ sim vs ที่โมเดลคิด (หน่วย iROAS/ROAS = ROI + 1)"))
mm_lift_audit_df, mm_lift_channel_df = pd.DataFrame(), pd.DataFrame()
if mm_lift_all:
    _tr_ids = {e["experiment_id"] for e in mm_lift_tests(mm_tr)}
    _a = pd.DataFrame([{"experiment_id": e["experiment_id"], "channel": e["channel"], "test_end": e["test_end"],
                        "used_in_fit": e["experiment_id"] in _tr_ids, "measured_iroas": e["iroas"], "se": e["se"],
                        "spend_thb": e["spend_thb"]} for e in mm_lift_all])
    if mm_exp_df is not None and "test_type" in mm_exp_df.columns:
        _a = _a.merge(mm_exp_df[["experiment_id", "test_type"]], on="experiment_id", how="left")
    if _mm_exp_truth is not None:
        _a = _a.merge(_mm_exp_truth, on="experiment_id", how="left")
        _a["meas_minus_true"] = _a["measured_iroas"] - _a["true_incremental_roas"]
        _a["ci_covers_true"] = (_a["meas_minus_true"] / _a["se"]).abs() <= 1.96
    _cands = [tuple(MM_FOCUS)] if MM_FOCUS else []
    _cands += [mm_best_budget] if mm_best_budget else []
    _cands += [k for k in mm_models if k[0] == "pymc_marketing_lift"]
    _ak = next((k for k in _cands if k in mm_models and hasattr(mm_models[k], "lift_implied")), None)
    if _ak is not None:
        _imp = mm_models[_ak].lift_implied()
        if len(_imp):
            _a = _a.merge(_imp, on="experiment_id", how="left")
            _a["model_minus_meas"] = _a["model_iroas"] - _a["measured_iroas"]
    mm_lift_audit_df = _a
    _u = _a[_a["used_in_fit"]]
    if len(_u):
        _agg = {"n_tests": ("experiment_id", "count"), "measured_iroas": ("measured_iroas", "mean"),
                "se_of_mean": ("se", lambda x: float(np.sqrt((x ** 2).sum())) / len(x))}
        if "true_incremental_roas" in _u:
            _agg.update({"true_iroas": ("true_incremental_roas", "mean"), "ci_cover_rate": ("ci_covers_true", "mean"),
                         "true_roas_all_period": ("true_roas_all_period", "first")})
        if "model_iroas" in _u:
            _agg["model_iroas"] = ("model_iroas", "mean")
        _c = _u.groupby("channel").agg(**_agg)
        if _ak is not None and len(mm_roi_df):
            _r = mm_roi_df[(mm_roi_df["model"] == _ak[0]) & (mm_roi_df["feature_set"] == _ak[1])].set_index("channel")
            _c["model_roas_all_period"] = _r["model_roi"].reindex(_c.index) + 1
        if "true_iroas" in _c:
            _c["z_measured_vs_true"] = (_c["measured_iroas"] - _c["true_iroas"]) / _c["se_of_mean"]
        if "model_iroas" in _c:
            _c["z_model_vs_measured"] = (_c["model_iroas"] - _c["measured_iroas"]) / _c["se_of_mean"]

        def _mm_lift_why(r):
            if "z_measured_vs_true" in r and abs(r["z_measured_vs_true"]) > 2:
                return "lift test เองวัดคลาดจากค่าจริง -> โมเดลถูกดึงไปตามค่าที่ผิด"
            if "z_model_vs_measured" in r and abs(r["z_model_vs_measured"]) > 2:
                return "โมเดลไม่ตาม lift test (น้ำหนัก lift น้อยไป หรือขัดกับข้อมูลรายสัปดาห์)"
            if {"model_roas_all_period", "true_roas_all_period"} <= set(r.index) and np.isfinite(r["model_roas_all_period"]) \
                    and abs(np.log(max(r["model_roas_all_period"], 1e-6) / max(r["true_roas_all_period"], 1e-6))) > np.log(1.5):
                return "ช่วงทดลองตรงกันแล้ว แต่ ROAS ทั้งช่วงต่างจริงเกิน 1.5 เท่า -> เส้น saturation/adstock นอกช่วงทดลองผิด"
            return "สอดคล้อง"
        _c["diagnosis"] = _c.apply(_mm_lift_why, axis=1)
        mm_lift_channel_df = _c.reset_index()
        print(f"โมเดลที่ใช้เทียบ: {_ak} | นับเฉพาะ lift test ที่อยู่ในช่วง fit (train) | z > 2 = ต่างเกินความคลาดเคลื่อนของการวัด")
        display(mm_lift_channel_df.round(3))
        for _, r in mm_lift_channel_df.iterrows():
            print(f"  {r['channel']:<14} {r['diagnosis']}")
        if "test_type" in _u and "true_incremental_roas" in _u:
            display(Markdown("**แยกตามประเภทการทดลอง (geo_holdout / conversion_lift)**"))
            _cols = ["measured_iroas", "true_incremental_roas"] + (["model_iroas"] if "model_iroas" in _u else [])
            display(_u.groupby(["channel", "test_type"])[_cols].agg(["mean", "count"]).round(3))
    mm_lift_audit_df.to_csv(f"{MM_OUT}/lift_audit.csv", index=False)
    mm_lift_channel_df.to_csv(f"{MM_OUT}/lift_audit_channel.csv", index=False)
else:
    print("ไม่มี lift test ที่จับคู่กับสัปดาห์ได้")

mm_leaderboard_df.to_csv(f"{MM_OUT}/leaderboard.csv", index=False)
mm_roi_df.to_csv(f"{MM_OUT}/roi_compare.csv", index=False)
mm_pred_df.to_csv(f"{MM_OUT}/predictions.csv", index=False)
for key, m in mm_models.items():
    if hasattr(m, "info"):
        try:
            print(f"{key}: {m.info()}")
        except Exception:
            pass
if mm_errors:
    print("\nโมเดลที่รันไม่ผ่าน:", json.dumps({f"{k[0]}|{k[1]}": v[:200] for k, v in mm_errors.items()}, ensure_ascii=False, indent=1))
print(f"\nเสร็จใน {(time.time() - _mm_t0) / 60:.1f} นาที | ไฟล์ใน {MM_OUT} | ตัวแปร: mm_leaderboard_df, mm_roi_df, mm_pred_df, "
      f"mm_best_forecast, mm_best_budget, mm_models, mm_lift_audit_df, mm_lift_channel_df")
