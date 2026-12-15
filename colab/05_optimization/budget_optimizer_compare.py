import os, sys, re, json, time, copy, warnings, importlib, subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize, differential_evolution
from scipy.signal import lfilter
try:
    from IPython.display import display, Markdown
except ImportError:
    display, Markdown = print, str

BO_MODEL_KEY = ("pymc_marketing_lift", "fs33")
BO_SELECT_WINDOW = "valid"
BO_REPORT_WINDOW = "test"
BO_PLAN_WINDOW = "test"
BO_BUDGET_THB = None
BO_BOUNDS_MULT = (0.0, 3.0)
BO_DRAWS = 300
BO_RISK_LAMBDA = 1.0
BO_CVAR_Q = 0.10
BO_BAG_DRAWS = 60
BO_GREEDY_STEPS = 400
BO_DE = {"maxiter": 150, "popsize": 20, "tol": 1e-8, "seed": 42}
BO_TAIL_WEEKS = 8
BO_TIE_TOL = 0.001
BO_SIMPLICITY_ORDER = ["current_split", "equal_split", "roas_weighted", "greedy_marginal", "slsqp_mean", "mean_minus_sd",
                       "posterior_bagging", "pymc_marketing_opt", "de_mean", "cvar10"]
BO_TRUTH_SPEND_TOL = 0.005
BO_TRUTH_REV_TOL = 0.02
BO_SIM_SEED = 42
BO_SIM_FIX_CLICK_BUG = True
BO_SIM_CONFIG = {
    "basic_params": {
        "years": 11,
        "channels_impressions": ["Facebook", "Instagram", "TikTok", "YouTube"],
        "channels_clicks": ["Google_Search"],
        "frequency_of_campaigns": 1,
        "start_date": "2015/1/1",
        "true_cvr": {"Facebook": 0.0000750, "Instagram": 0.0001133, "TikTok": 0.0002324,
                     "YouTube": 0.0003918, "Google_Search": 0.1678},
        "revenue_per_conv": 100,
    },
    "baseline_params": {"base_p": 100000, "trend_p": 100000, "temp_var": 8, "temp_coef_mean": 20, "temp_coef_sd": 3, "error_std": 90},
    "ad_spend_params": {
        "campaign_spend_mean": 329000, "campaign_spend_std": 100000,
        "max_min_proportion_on_each_channel": {
            "Facebook": {"min": 0.10, "max": 0.35}, "Instagram": {"min": 0.05, "max": 0.25},
            "TikTok": {"min": 0.05, "max": 0.20}, "YouTube": {"min": 0.01, "max": 0.10}},
    },
    "media_params": {
        "true_cpm": {"Facebook": 3.50, "Instagram": 5.00, "TikTok": 6.50, "YouTube": 12.50},
        "true_cpc": {"Google_Search": 2.60},
        "noisy_cpm_cpc": {"Facebook": {"loc": 0.0, "scale": 0.25}, "Instagram": {"loc": 0.0, "scale": 0.5},
                          "TikTok": {"loc": 0.0, "scale": 1.0}, "YouTube": {"loc": 0.0, "scale": 1.0},
                          "Google_Search": {"loc": 0.0, "scale": 0.25}},
    },
    "cvr_params": {"noisy_cvr": {"Facebook": {"loc": 0.0, "scale": 0.01}, "Instagram": {"loc": 0.0, "scale": 0.01},
                                 "TikTok": {"loc": 0.0, "scale": 0.005}, "YouTube": {"loc": 0.0, "scale": 0.0025},
                                 "Google_Search": {"loc": 0.0, "scale": 0.01}}},
    "adstock_params": {
        "adstock": {"Facebook": {"type": "geometric", "params": {"lambda": 0.10}},
                    "Instagram": {"type": "geometric", "params": {"lambda": 0.12}},
                    "TikTok": {"type": "geometric", "params": {"lambda": 0.15}},
                    "YouTube": {"type": "geometric", "params": {"lambda": 0.20}},
                    "Google_Search": {"type": "geometric", "params": {"lambda": 0.08}}},
        "saturation": {"Facebook": {"type": "scurve", "params": {"alpha": 4.0, "gamma": 0.20}},
                       "Instagram": {"type": "scurve", "params": {"alpha": 3.0, "gamma": 0.25}},
                       "TikTok": {"type": "scurve", "params": {"alpha": 2.0, "gamma": 0.40}},
                       "YouTube": {"type": "scurve", "params": {"alpha": 3.0, "gamma": 0.30}},
                       "Google_Search": {"type": "scurve", "params": {"alpha": 1.0, "gamma": 0.50}}},
    },
    "output_params": {"aggregation_level": "daily"},
}
BO_OUT = "/content/budget_opt"

os.makedirs(BO_OUT, exist_ok=True)
warnings.filterwarnings("ignore", category=FutureWarning)
_bo_t0 = time.time()

for _v in ("mm_models", "mm_df", "mm_spend_thb", "mm_chan"):
    if _v not in globals():
        raise RuntimeError(f"ไม่พบตัวแปร {_v}: รัน cell 3 (เทียบโมเดล MMM) ใน runtime นี้ก่อน")
_bo_key = BO_MODEL_KEY if BO_MODEL_KEY in mm_models else (globals().get("mm_best_budget") if globals().get("mm_best_budget") in mm_models else None)
if _bo_key is None:
    raise RuntimeError(f"ไม่พบโมเดล {BO_MODEL_KEY} ใน mm_models (มี {list(mm_models)}): ตั้ง MM_FOCUS ใน cell 3 ให้รันโมเดลนี้")
_bo_mdl = mm_models[_bo_key]
if not hasattr(_bo_mdl, "mmm"):
    raise RuntimeError(f"{_bo_key} ไม่ใช่โมเดล PyMC-Marketing (ไม่มี .mmm)")
_bo_mmm = _bo_mdl.mmm
BO_CH = list(mm_chan)
_bo_C = len(BO_CH)
_bo_weeks = mm_df.index
_bo_split = mm_df["split"].values
_bo_S = mm_spend_thb[BO_CH].to_numpy(dtype=float)
display(Markdown(f"## Budget optimizer | โมเดล `{_bo_key}` | ช่องทาง {BO_CH}"))
print("กฎเลือก champion (ล็อกก่อนดูผล): รายได้จริงจาก sim สูงสุดในช่วง", BO_SELECT_WINDOW,
      f"| เสมอ (ต่าง <= {BO_TIE_TOL:.1%}) -> วิธีที่ง่ายกว่าตาม {BO_SIMPLICITY_ORDER} | oracle_truth ไม่มีสิทธิ์")

def _bo_rows(win):
    r = _bo_split == win
    if not r.any():
        raise ValueError(f"ไม่มีสัปดาห์ split = {win}")
    return np.where(r)[0]

def _bo_secret(name):
    if "_mm_secret" in globals():
        return _mm_secret(name)
    try:
        from google.colab import userdata
        return userdata.get(name)
    except Exception:
        return os.environ[name]

import psycopg
_bo_conn = psycopg.connect(_bo_secret("SUPABASE_DB_URL"), connect_timeout=30, prepare_threshold=None, application_name="mmm_budget_opt")
try:
    with _bo_conn.cursor() as _cur:
        _cur.execute("select * from raw.pysimmmulator_daily")
        bo_raw_daily = pd.DataFrame(_cur.fetchall(), columns=[d.name for d in _cur.description])
        _cur.execute("select week_start, ads_revenue from staging.wk_y_calibrated_daily")
        _bo_ads_wk = pd.DataFrame(_cur.fetchall(), columns=["week_start", "ads_revenue"])
finally:
    _bo_conn.close()
_bo_ads_wk["week_start"] = pd.to_datetime(_bo_ads_wk["week_start"])
_bo_ads_wk = _bo_ads_wk.set_index("week_start")["ads_revenue"].astype(float)
print(f"raw.pysimmmulator_daily {bo_raw_daily.shape} | staging ads_revenue {len(_bo_ads_wk)} สัปดาห์")

bo_truth_check = {"ok": False, "reason": ""}
_bo_norm = lambda s: re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")

def _bo_build_truth():
    if not importlib.util.find_spec("pysimmmulator"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pysimmmulator==0.6.2"], check=False)
    from pysimmmulator import Simulate

    class _BoSim(Simulate):
        def simulate_media(self, spend_df, params):
            spend_df = super().simulate_media(spend_df=spend_df, params=params)
            if BO_SIM_FIX_CLICK_BUG:
                m = spend_df["channel"].isin(self.basic_params.channels_clicks)
                spend_df.loc[m, "lifetime_clicks"] = np.round(spend_df.loc[m, "spend_channel"] / spend_df.loc[m, "noisy_cpc"], 0)
                spend_df.loc[m, "daily_clicks"] = np.round(spend_df.loc[m, "lifetime_clicks"] / self.basic_params.frequency_of_campaigns, 0)
            return spend_df

        def calculate_conversions(self, mmm_df):
            out = super().calculate_conversions(mmm_df=mmm_df)
            self._bo_keep = out.copy()
            return out

    cfg = copy.deepcopy(BO_SIM_CONFIG)
    sim = _BoSim(random_seed=BO_SIM_SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim.run_with_config(config=cfg)
    simdf = sim._bo_keep.copy()
    simdf["date"] = pd.to_datetime(simdf["date"])
    simdf = simdf.set_index("date")

    raw = bo_raw_daily.copy()
    raw.columns = [_bo_norm(c) for c in raw.columns]
    dcol = next(c for c in raw.columns if c in ("date", "day", "ds"))
    raw[dcol] = pd.to_datetime(raw[dcol])
    raw = raw.set_index(dcol).sort_index()
    sim_names = cfg["basic_params"]["channels_impressions"] + cfg["basic_params"]["channels_clicks"]
    ch2sim = {}
    for ch in BO_CH:
        hit = [s for s in sim_names if _bo_norm(s) == ch] or [s for s in sim_names if _bo_norm(s) in ch or ch in _bo_norm(s)]
        if not hit:
            raise KeyError(f"จับคู่ช่องทาง {ch} กับ sim ไม่ได้ ({sim_names})")
        ch2sim[ch] = hit[0]
    days = raw.index[raw.index.isin(simdf.index)]
    days = days[np.isfinite(raw.loc[days, [f"{_bo_norm(ch2sim[c])}_spend" for c in BO_CH]].to_numpy(dtype=float)).all(axis=1)]
    out = {"days": days, "ch2sim": ch2sim, "lam": {}, "alpha": {}, "k": {}, "ratio": {}, "cvr": {}, "spend": {}}
    for ch in BO_CH:
        s = ch2sim[ch]
        metric = "impressions" if s in cfg["basic_params"]["channels_impressions"] else "clicks"
        sp_raw = raw.loc[days, f"{_bo_norm(s)}_spend"].to_numpy(dtype=float)
        sp_sim = simdf.loc[days, f"{s}_spend"].to_numpy(dtype=float)
        d = abs(sp_sim.sum() / sp_raw.sum() - 1)
        if d > BO_TRUTH_SPEND_TOL or np.corrcoef(sp_raw, sp_sim)[0, 1] < 0.999:
            return None, f"spend ของ sim ที่รันซ้ำไม่ตรงกับ raw ({s}: ต่าง {d:.2%}) -> CONFIG/seed ไม่ตรงกับ notebook สำรวจ"
        media = raw.loc[days, f"{_bo_norm(s)}_{metric}"].to_numpy(dtype=float)
        ratio = pd.Series(np.where(sp_raw > 0, media / np.where(sp_raw > 0, sp_raw, 1), np.nan)).ffill().bfill().to_numpy()
        ad = cfg["adstock_params"]["adstock"][s]
        sat = cfg["adstock_params"]["saturation"][s]
        if ad["type"] != "geometric" or sat["type"] not in ("scurve", "hill"):
            return None, f"รองรับเฉพาะ geometric adstock + scurve/hill ({s})"
        lam = float(ad["params"].get("lambda", ad["params"].get("lambda_")))
        A = lfilter([1.0], [1.0, -lam], media)
        g, a = float(sat["params"]["gamma"]), float(sat["params"]["alpha"])
        if sat["type"] == "scurve":
            k = float(np.quantile(np.linspace(np.min(A), np.max(A), num=100), g))
        else:
            k = g * float(np.max(A)) if g <= 1.0 else g
        out["lam"][ch], out["alpha"][ch], out["k"][ch], out["sat"] = lam, a, k, sat["type"]
        out["ratio"][ch], out["spend"][ch] = ratio, sp_raw
        out["cvr"][ch] = simdf.loc[days, f"{s}_cvr"].to_numpy(dtype=float)
    conv = sum(_bo_sat(lfilter([1.0], [1.0, -out["lam"][c]], out["ratio"][c] * out["spend"][c]), out["alpha"][c], out["k"][c]) * out["cvr"][c]
               for c in BO_CH)
    wk = pd.Series(conv, index=days).groupby(days - pd.to_timedelta(days.weekday, unit="D")).agg(["sum", "size"])
    wk = wk[wk["size"] == 7]
    both = wk.index.intersection(_bo_ads_wk.index)
    if len(both) < 52:
        return None, "สัปดาห์ที่ตรงกันกับ staging.wk_y_calibrated_daily น้อยเกินไป"
    rpc = float(_bo_ads_wk.loc[both].sum() / wk.loc[both, "sum"].sum())
    pred = wk.loc[both, "sum"] * rpc
    mape = float((pred / _bo_ads_wk.loc[both] - 1).abs().mean())
    out["rpc"], out["check_mape"] = rpc, mape
    if mape > BO_TRUTH_REV_TOL:
        return None, f"ยอดจากโฆษณาที่คำนวณจาก sim ต่างจาก staging เฉลี่ย {mape:.2%} ต่อสัปดาห์ (เกิน {BO_TRUTH_REV_TOL:.0%})"
    out["roi_all"] = {}
    for c in BO_CH:
        conv_c = _bo_sat(lfilter([1.0], [1.0, -out["lam"][c]], out["ratio"][c] * out["spend"][c]), out["alpha"][c], out["k"][c]) * out["cvr"][c]
        out["roi_all"][c] = float(conv_c.sum() * rpc / out["spend"][c].sum() - 1)
    return out, ""

def _bo_sat(x, a, k):
    x = np.maximum(x, 0.0)
    return x ** a / (x ** a + k ** a) * x

try:
    bo_truth, _why = _bo_build_truth()
except Exception as e:
    bo_truth, _why = None, f"{type(e).__name__}: {e}"
if bo_truth is None:
    bo_truth_check = {"ok": False, "reason": _why}
    print("ใช้เส้นตอบสนองจริงไม่ได้:", _why, "\n-> เลือก champion ด้วยกฎสำรอง (รายได้ตามโมเดล percentile 10 สูงสุด)")
else:
    bo_truth_check = {"ok": True, "rev_per_conv": bo_truth["rpc"], "weekly_MAPE_vs_staging": bo_truth["check_mape"],
                      "true_roi_all_period": bo_truth["roi_all"]}
    print(f"เส้นตอบสนองจริง: ผ่าน | ยอดโฆษณาคำนวณ vs staging ต่างเฉลี่ย {bo_truth['check_mape']:.3%}/สัปดาห์ | "
          f"รายได้ต่อ conversion {bo_truth['rpc']:,.2f}")
    _tr = globals().get("mm_true_roi", {})
    print("ROI จริงทั้งช่วงที่คำนวณได้ vs raw.experiment_results:",
          {c: (round(bo_truth["roi_all"][c], 3), round(_tr.get(c, np.nan), 3)) for c in BO_CH})

def _bo_truth_window(rows):
    T = bo_truth
    days = T["days"]
    w0, w1 = _bo_weeks[rows[0]], _bo_weeks[rows[-1]] + pd.Timedelta(days=6)
    tail = BO_TAIL_WEEKS * 7
    last = days[-1]
    ext = pd.date_range(days[0], max(last, w1 + pd.Timedelta(days=tail)), freq="D")
    inwin = (ext >= w0) & (ext <= w1)
    R = (ext >= w0) & (ext <= w1 + pd.Timedelta(days=tail))
    out = {"Aw": [], "Ar": [], "cvr": [], "spend_win": np.zeros(_bo_C)}
    pos = ext.get_indexer(days)
    for j, c in enumerate(BO_CH):
        sp = np.zeros(len(ext)); rt = np.zeros(len(ext)); cv = np.zeros(len(ext))
        sp[pos], rt[pos], cv[pos] = T["spend"][c], T["ratio"][c], T["cvr"][c]
        after = ext > last
        if after.any():
            cv[after] = T["cvr"][c][-28:].mean()
        media = rt * sp
        out["Aw"].append(lfilter([1.0], [1.0, -T["lam"][c]], np.where(inwin, media, 0.0))[R])
        out["Ar"].append(lfilter([1.0], [1.0, -T["lam"][c]], np.where(inwin, 0.0, media))[R])
        out["cvr"].append(cv[R])
        out["spend_win"][j] = sp[inwin].sum()
    return out

def bo_true_revenue(budget, tw):
    m = np.asarray(budget, float) / np.maximum(tw["spend_win"], 1e-9)
    tot = 0.0
    for j, c in enumerate(BO_CH):
        tot += (_bo_sat(tw["Ar"][j] + m[j] * tw["Aw"][j], bo_truth["alpha"][c], bo_truth["k"][c]) * tw["cvr"][j]).sum()
    return float(tot * bo_truth["rpc"])

_bo_post = _bo_mmm.idata.posterior

def _bo_var(*keys):
    for v in _bo_post.data_vars:
        if all(k in v for k in keys):
            return v
    raise KeyError(f"ไม่พบตัวแปร posterior ที่มี {keys} (มี {list(_bo_post.data_vars)})")

_bo_chcols = list(_bo_mdl.channels)
_bo_stack = lambda v: _bo_post[v].stack(sample=("chain", "draw")).transpose("sample", ...)
_bo_alpha_all = _bo_stack(_bo_var("adstock", "alpha")).sel(channel=_bo_chcols).values
_bo_lam_all = _bo_stack(_bo_var("saturation", "lam")).sel(channel=_bo_chcols).values
_bo_beta_all = _bo_stack(_bo_var("saturation", "beta")).sel(channel=_bo_chcols).values
_bo_rng = np.random.default_rng(42)
_bo_pick = np.sort(_bo_rng.choice(_bo_alpha_all.shape[0], size=min(BO_DRAWS, _bo_alpha_all.shape[0]), replace=False))
BO_A, BO_L, BO_B = _bo_alpha_all[_bo_pick], _bo_lam_all[_bo_pick], _bo_beta_all[_bo_pick]
_bo_cs = np.asarray(_bo_mmm.get_scales_as_xarray()["channel_scale"].sel(channel=_bo_chcols).values, float).reshape(-1)
_bo_ts = float(_bo_mdl.target_scale)
_bo_lmax = int(getattr(_bo_mmm.adstock, "l_max", 8))
_bo_norm_ad = bool(getattr(_bo_mmm.adstock, "normalize", True))

def _bo_adstock_w(alpha, normalize):
    w = alpha[..., None] ** np.arange(_bo_lmax)
    return w / w.sum(-1, keepdims=True) if normalize else w

def _bo_adstock(X, W):
    T = X.shape[0]
    out = np.zeros((W.shape[0], T, X.shape[1]))
    for i in range(_bo_lmax):
        if i >= T:
            break
        out[:, i:, :] += W[:, None, :, i] * X[None, :T - i, :]
    return out

def _bo_contrib(A, L, Bt):
    return Bt[:, None, :] * np.tanh(L[:, None, :] * A / 2.0)

_bo_fit = np.where(getattr(_bo_mdl, "fit_rows", _bo_split == "train"))[0]
_cc_name = "channel_contribution"
if _cc_name in _bo_post:
    _cc = _bo_stack(_cc_name).sel(channel=_bo_chcols).values[_bo_pick]
    _best = None
    for _nz in ([_bo_norm_ad, not _bo_norm_ad]):
        _A = _bo_adstock(_bo_S[_bo_fit] / _bo_cs, _bo_adstock_w(BO_A, _nz))
        _mine = _bo_contrib(_A, BO_L, BO_B)
        _err = float(np.abs(_mine.sum(1) - _cc.sum(1)).sum() / np.abs(_cc.sum(1)).sum())
        if _best is None or _err < _best[1]:
            _best = (_nz, _err)
    _bo_norm_ad, _bo_fp_err = _best
    print(f"ตรวจ forward pass ของโมเดล vs posterior channel_contribution: ต่าง {_bo_fp_err:.3%} (normalize={_bo_norm_ad})")
    if _bo_fp_err > 0.02:
        raise RuntimeError("คำนวณเส้นตอบสนองของโมเดลไม่ตรงกับไลบรารี (>2%) -> หยุด เพื่อไม่ให้ optimizer ใช้เส้นผิด")
else:
    print("ไม่มี channel_contribution ใน posterior -> ข้ามการตรวจ forward pass")
_bo_W = _bo_adstock_w(BO_A, _bo_norm_ad)
_A_fit = _bo_adstock(_bo_S[: _bo_fit[-1] + 1] / _bo_cs, _bo_W)[:, _bo_fit, :]
bo_model_roi_train = dict(zip(BO_CH, (_bo_contrib(_A_fit, BO_L, BO_B).sum(1).mean(0) * _bo_ts / _bo_S[_bo_fit].sum(0) - 1).round(4).tolist()))
print("ROI ตามโมเดล (ช่วง fit):", bo_model_roi_train)

def _bo_model_window(rows):
    t1 = rows[-1] + BO_TAIL_WEEKS
    n = max(t1 + 1, len(_bo_S))
    X = np.zeros((n, _bo_C)); X[: len(_bo_S)] = _bo_S
    win = np.zeros(n, bool); win[rows] = True
    R = np.arange(rows[0], t1 + 1)
    Aw = _bo_adstock(np.where(win[:, None], X, 0.0) / _bo_cs, _bo_W)[:, R, :]
    Ar = _bo_adstock(np.where(win[:, None], 0.0, X) / _bo_cs, _bo_W)[:, R, :]
    return {"Aw": Aw, "Ar": Ar, "spend_win": X[rows].sum(0), "rows": rows}

def bo_model_draws(budget, mw, idx=None):
    m = np.asarray(budget, float) / np.maximum(mw["spend_win"], 1e-9)
    sl = slice(None) if idx is None else idx
    A = mw["Ar"][sl] + m[None, None, :] * mw["Aw"][sl]
    return _bo_contrib(A, BO_L[sl], BO_B[sl]).sum(axis=(1, 2)) * _bo_ts

def bo_model_grad(budget, mw, idx=None):
    m = np.asarray(budget, float) / np.maximum(mw["spend_win"], 1e-9)
    sl = slice(None) if idx is None else idx
    L = BO_L[sl][:, None, :]
    z = np.tanh(L * (mw["Ar"][sl] + m[None, None, :] * mw["Aw"][sl]) / 2.0)
    d = BO_B[sl][:, None, :] * (1 - z ** 2) * 0.5 * L * mw["Aw"][sl]
    return d.sum(1).mean(0) * _bo_ts / np.maximum(mw["spend_win"], 1e-9)

def _bo_bounds(base, B):
    if BO_BOUNDS_MULT is None:
        lo, hi = np.zeros(_bo_C), np.full(_bo_C, B)
    else:
        lo, hi = BO_BOUNDS_MULT[0] * base, np.minimum(BO_BOUNDS_MULT[1] * base, B)
    if lo.sum() > B or hi.sum() < B:
        print("เตือน: กรอบงบต่อช่องทางกับงบรวมขัดกัน -> ขยายกรอบเป็น 0 ถึงงบทั้งหมด")
        lo, hi = np.zeros(_bo_C), np.full(_bo_C, B)
    return lo, hi

def _bo_project(b, lo, hi, B):
    b = np.clip(np.asarray(b, float), lo, hi)
    for _ in range(100):
        gap = B - b.sum()
        if abs(gap) < 1e-6 * B:
            break
        free = (b < hi - 1e-9) if gap > 0 else (b > lo + 1e-9)
        if not free.any():
            break
        w = (hi - b) if gap > 0 else (b - lo)
        w = np.where(free, w, 0)
        b = np.clip(b + gap * w / w.sum(), lo, hi)
    return b

def _bo_slsqp(f, g, x0s, lo, hi, B):
    best = None
    cons = [{"type": "eq", "fun": lambda x: x.sum() - 1.0, "jac": lambda x: np.ones_like(x)}]
    for x0 in x0s:
        x0 = _bo_project(x0, lo, hi, B)
        sc = max(abs(f(x0)), 1e-9)
        r = minimize(lambda x: -f(x * B) / sc, x0 / B,
                     jac=(lambda x: -g(x * B) * B / sc) if g else None, method="SLSQP",
                     bounds=list(zip(lo / B, hi / B)), constraints=cons, options={"maxiter": 500, "ftol": 1e-10})
        x = _bo_project(r.x * B, lo, hi, B)
        v = f(x)
        if best is None or v > best[1]:
            best = (x, v)
    return best[0]

def _bo_de(f, lo, hi, B):
    span = np.maximum(hi - lo, 1e-9)
    def obj(z):
        return -f(_bo_project(lo + z * span, lo, hi, B))
    r = differential_evolution(obj, [(0.0, 1.0)] * _bo_C, polish=False, maxiter=BO_DE["maxiter"], popsize=BO_DE["popsize"],
                               tol=BO_DE["tol"], seed=BO_DE["seed"], init="sobol")
    x = _bo_project(lo + r.x * span, lo, hi, B)
    return _bo_slsqp(f, None, [x], lo, hi, B)

def _bo_starts(base, lo, hi, B, n=6):
    rng = np.random.default_rng(7)
    xs = [base * B / base.sum(), np.full(_bo_C, B / _bo_C)]
    xs += [rng.dirichlet(np.ones(_bo_C)) * B for _ in range(n)]
    return [_bo_project(x, lo, hi, B) for x in xs]

def _bo_pymc_opt(rows, B, lo, hi):
    n = len(rows)
    start, end = _bo_weeks[rows[0]], _bo_weeks[rows[-1]]
    if hasattr(_bo_mmm, "budget_optimizer"):
        opt = _bo_mmm.budget_optimizer(start_date=start, end_date=end)
        res = opt.allocate_budget(total_budget=B / n, budget_bounds={c: (l / n, h / n) for c, l, h in zip(_bo_chcols, lo, hi)})
    else:
        from pymc_marketing.mmm.multidimensional import MultiDimensionalBudgetOptimizerWrapper as _W
        res = _W(model=_bo_mmm, start_date=str(start.date()), end_date=str(end.date())).optimize_budget(
            budget=B / n, budget_bounds=None)
    bud = res[0] if isinstance(res, tuple) else getattr(res, "budgets", res)
    other = [d for d in bud.dims if d != "channel"]
    bud = (bud.sum(other) if other else bud).sel(channel=_bo_chcols).values.astype(float)
    return bud / bud.sum() * B

def bo_run_methods(rows, B=None, methods=None, verbose=True):
    mw = _bo_model_window(rows)
    base = mw["spend_win"].copy()
    B = float(base.sum() if B is None else B)
    lo, hi = _bo_bounds(base, B)
    mean_f = lambda b: float(bo_model_draws(b, mw).mean())
    mean_g = lambda b: bo_model_grad(b, mw)
    plans, secs, errs = {}, {}, {}
    q = max(1, int(round(BO_CVAR_Q * len(_bo_pick))))

    def mean_sd(b):
        r = bo_model_draws(b, mw)
        return float(r.mean() - BO_RISK_LAMBDA * r.std())

    def cvar(b):
        return float(np.sort(bo_model_draws(b, mw))[:q].mean())

    def greedy():
        b = lo.copy()
        step = (B - lo.sum()) / BO_GREEDY_STEPS
        for _ in range(BO_GREEDY_STEPS):
            g = mean_g(b)
            g = np.where(b + step <= hi + 1e-6, g, -np.inf)
            b[int(np.argmax(g))] += step
        return b

    def roas_weighted():
        roas = np.maximum(np.array([bo_model_roi_train[c] for c in BO_CH]) + 1, 0)
        return base * roas if (base * roas).sum() > 0 else base

    def bagging():
        rng = np.random.default_rng(11)
        idx = rng.choice(len(_bo_pick), size=min(BO_BAG_DRAWS, len(_bo_pick)), replace=False)
        out = []
        for i in idx:
            f1 = lambda b, i=i: float(bo_model_draws(b, mw, idx=[i])[0])
            g1 = lambda b, i=i: bo_model_grad(b, mw, idx=[i])
            out.append(_bo_slsqp(f1, g1, _bo_starts(base, lo, hi, B, n=1), lo, hi, B))
        return np.mean(out, axis=0)

    def oracle():
        tw = _bo_truth_window(rows)
        ft = lambda b: bo_true_revenue(b, tw)
        corners = [_bo_project(np.eye(_bo_C)[j] * B, lo, hi, B) for j in range(_bo_C)]
        cands = [_bo_slsqp(ft, None, _bo_starts(base, lo, hi, B) + corners + list(plans.values()), lo, hi, B), _bo_de(ft, lo, hi, B)]
        return max(cands, key=ft)

    todo = {
        "current_split": lambda: base * B / base.sum(),
        "equal_split": lambda: np.full(_bo_C, B / _bo_C),
        "roas_weighted": roas_weighted,
        "greedy_marginal": greedy,
        "slsqp_mean": lambda: _bo_slsqp(mean_f, mean_g, _bo_starts(base, lo, hi, B), lo, hi, B),
        "de_mean": lambda: _bo_de(mean_f, lo, hi, B),
        "mean_minus_sd": lambda: _bo_slsqp(mean_sd, None, _bo_starts(base, lo, hi, B), lo, hi, B),
        "cvar10": lambda: _bo_de(cvar, lo, hi, B),
        "posterior_bagging": bagging,
        "pymc_marketing_opt": lambda: _bo_pymc_opt(rows, B, lo, hi),
    }
    if bo_truth is not None:
        todo["oracle_truth"] = oracle
    for name, fn in todo.items():
        if methods and name not in methods:
            continue
        t0 = time.time()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                plans[name] = _bo_project(fn(), lo, hi, B)
        except Exception as e:
            errs[name] = f"{type(e).__name__}: {str(e)[:200]}"
            if verbose:
                print(f"  ข้าม {name}: {errs[name]}")
        secs[name] = round(time.time() - t0, 1)
    return {"plans": plans, "secs": secs, "errs": errs, "mw": mw, "base": base, "B": B, "lo": lo, "hi": hi}

def bo_score(run, window):
    mw, base, B = run["mw"], run["base"], run["B"]
    cur = base * B / base.sum()
    r_cur = bo_model_draws(cur, mw)
    tw = _bo_truth_window(mw["rows"]) if bo_truth is not None else None
    t_cur = bo_true_revenue(cur, tw) if tw else np.nan
    t_or = bo_true_revenue(run["plans"]["oracle_truth"], tw) if tw and "oracle_truth" in run["plans"] else np.nan
    rows = []
    for name, b in run["plans"].items():
        r = bo_model_draws(b, mw)
        t = bo_true_revenue(b, tw) if tw else np.nan
        rows.append({"window": window, "method": name, "budget_thb": B,
                     **{f"share_{c}": b[j] / B for j, c in enumerate(BO_CH)},
                     "model_rev_mean": r.mean(), "model_rev_p10": np.percentile(r, 10), "model_rev_p90": np.percentile(r, 90),
                     "model_lift_thb": r.mean() - r_cur.mean(), "model_lift_%": (r.mean() / r_cur.mean() - 1) * 100,
                     "model_prob_beats_current": float((r > r_cur).mean()),
                     "true_rev": t, "true_lift_thb": t - t_cur, "true_lift_%": (t / t_cur - 1) * 100 if tw else np.nan,
                     "true_roi": t / B - 1 if tw else np.nan,
                     "pct_of_oracle_gain": ((t - t_cur) / (t_or - t_cur) * 100) if tw and np.isfinite(t_or) and t_or - t_cur > 1e-6 else np.nan,
                     "eligible": name != "oracle_truth", "sec": run["secs"].get(name)})
    return pd.DataFrame(rows)

def bo_pick_champion(df):
    d = df[df["eligible"]].copy()
    if bo_truth is not None and d["true_rev"].notna().all():
        col = "true_rev"
    else:
        col = "model_rev_p10"
    top = d[col].max()
    tie = d[d[col] >= top - BO_TIE_TOL * abs(top)].copy()
    tie["order"] = tie["method"].map({m: i for i, m in enumerate(BO_SIMPLICITY_ORDER)}).fillna(99)
    return tie.sort_values(["order", col], ascending=[True, False]).iloc[0]["method"], col

_bo_show = ["method", "true_lift_%", "true_lift_thb", "true_roi", "pct_of_oracle_gain", "model_lift_%", "model_prob_beats_current",
            "model_rev_p10"] + [f"share_{c}" for c in BO_CH] + ["sec"]
bo_runs, _bo_tabs = {}, []
for _w in dict.fromkeys([BO_SELECT_WINDOW, BO_REPORT_WINDOW]):
    _rows = _bo_rows(_w)
    print(f"\nจัดงบช่วง {_w}: {_bo_weeks[_rows[0]].date()} ถึง {_bo_weeks[_rows[-1]].date()} ({len(_rows)} สัปดาห์) ...")
    bo_runs[_w] = bo_run_methods(_rows)
    _bo_tabs.append(bo_score(bo_runs[_w], _w))
bo_results_df = pd.concat(_bo_tabs, ignore_index=True)
_sel = bo_results_df[bo_results_df["window"] == BO_SELECT_WINDOW]
bo_champion, _bo_rule_col = bo_pick_champion(_sel)

display(Markdown(f"### ผลช่วงเลือก ({BO_SELECT_WINDOW}) งบ {bo_runs[BO_SELECT_WINDOW]['B']:,.0f} บาท -> champion = **{bo_champion}** "
                 f"(เกณฑ์: {_bo_rule_col})"))
display(_sel.sort_values("true_rev" if bo_truth is not None else "model_rev_p10", ascending=False)[_bo_show].round(4))
if BO_REPORT_WINDOW != BO_SELECT_WINDOW:
    _rep = bo_results_df[bo_results_df["window"] == BO_REPORT_WINDOW]
    display(Markdown(f"### ผลยืนยันช่วง {BO_REPORT_WINDOW} (ไม่ใช้เลือก) งบ {bo_runs[BO_REPORT_WINDOW]['B']:,.0f} บาท"))
    display(_rep.sort_values("true_rev" if bo_truth is not None else "model_rev_p10", ascending=False)[_bo_show].round(4))
    _c = _rep[_rep["method"] == bo_champion]
    if len(_c) and bo_truth is not None:
        _c = _c.iloc[0]
        print(f"champion {bo_champion} บนช่วง {BO_REPORT_WINDOW}: รายได้จริงเปลี่ยน {_c['true_lift_%']:+.2f}% ({_c['true_lift_thb']:+,.0f} บาท) "
              f"เทียบงบเดิม | โมเดลคาด {_c['model_lift_%']:+.2f}% | ได้ {_c['pct_of_oracle_gain']:.0f}% ของส่วนเพิ่มสูงสุดที่ทำได้ (oracle)")
for _w, _r in bo_runs.items():
    if _r["errs"]:
        print(f"วิธีที่รันไม่ผ่าน ({_w}):", _r["errs"])

_rows = _bo_rows(BO_PLAN_WINDOW)
if BO_PLAN_WINDOW in bo_runs and BO_BUDGET_THB is None:
    _fin = bo_runs[BO_PLAN_WINDOW]
else:
    _fin = bo_run_methods(_rows, B=BO_BUDGET_THB, methods={bo_champion, "current_split", "oracle_truth"}, verbose=False)
_b = _fin["plans"][bo_champion].copy()
_B = int(round(_fin["B"]))
_b[_b < 1e-6 * _B] = 0.0
_thb = np.floor(_b).astype(np.int64)
_rem = _B - _thb.sum()
_thb[np.argsort(-(_b - np.floor(_b)))[: max(0, int(_rem))]] += 1
_cur = _fin["base"] * _fin["B"] / _fin["base"].sum()
_mw = _fin["mw"]
_tw = _bo_truth_window(_rows) if bo_truth is not None else None

def _bo_ch_roi(b, f):
    tot = f(b)
    out = []
    for j in range(_bo_C):
        z = b.copy(); z[j] = 0.0
        out.append((tot - f(z)) / b[j] - 1 if b[j] > 0 else np.nan)
    return out

bo_final_plan_df = pd.DataFrame({
    "channel": BO_CH, "budget_thb": _thb, "share_%": _thb / _B * 100,
    "current_thb": np.round(_cur).astype(np.int64), "change_%": (_thb / np.maximum(_cur, 1e-9) - 1) * 100,
    "model_roi_at_plan": _bo_ch_roi(_thb.astype(float), lambda b: float(bo_model_draws(b, _mw).mean())),
    "true_roi_at_plan": _bo_ch_roi(_thb.astype(float), lambda b: bo_true_revenue(b, _tw)) if _tw else np.nan,
})
_tot = {"channel": "TOTAL", "budget_thb": int(_thb.sum()), "share_%": 100.0, "current_thb": int(np.round(_cur).sum()), "change_%": 0.0}
bo_final_plan_df = pd.concat([bo_final_plan_df, pd.DataFrame([_tot])], ignore_index=True)
display(Markdown(f"### แผนสุดท้าย: **{bo_champion}** | ช่วง {BO_PLAN_WINDOW} ({_bo_weeks[_rows[0]].date()} ถึง {_bo_weeks[_rows[-1]].date()}) "
                 f"งบรวม {_B:,} บาท"))
display(bo_final_plan_df.round(3))
_rm = bo_model_draws(_thb.astype(float), _mw)
_rc = bo_model_draws(_cur, _mw)
print(f"รายได้จากโฆษณาตามโมเดล: แผนนี้ {_rm.mean():,.0f} (p10 {np.percentile(_rm, 10):,.0f} - p90 {np.percentile(_rm, 90):,.0f}) "
      f"vs งบเดิม {_rc.mean():,.0f} บาท | โอกาสชนะงบเดิม {np.mean(_rm > _rc):.0%}")
if _tw:
    _tp, _tc = bo_true_revenue(_thb.astype(float), _tw), bo_true_revenue(_cur, _tw)
    print(f"รายได้จากโฆษณาจริง (sim): แผนนี้ {_tp:,.0f} vs งบเดิม {_tc:,.0f} บาท ({(_tp / _tc - 1) * 100:+.2f}%)")
print("หมายเหตุ: ข้อมูลทั้งหมดเป็นข้อมูลจำลอง ; แผนคงรูปแบบการใช้เงินรายสัปดาห์ของแต่ละช่องทางตามช่วงนั้น")

if bo_truth is not None:
    _p = bo_results_df.pivot(index="method", columns="window", values="true_lift_%")
    _p = _p.loc[_p.mean(axis=1).sort_values().index]
    ax = _p.plot.barh(figsize=(9, 0.45 * len(_p) + 1.5), color=["#257de0", "#f47230"][: _p.shape[1]], width=0.75)
    ax.axvline(0, color="#999999", lw=1)
    ax.set_xlabel("รายได้จากโฆษณาจริง (sim) เทียบงบเดิม (%)")
    ax.set_title(f"แต่ละวิธีจัดงบ: champion = {bo_champion}", loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    plt.tight_layout(); plt.show()

bo_results_df.to_csv(f"{BO_OUT}/optimizer_compare.csv", index=False)
bo_final_plan_df.to_csv(f"{BO_OUT}/final_plan.csv", index=False)
with open(f"{BO_OUT}/selection.json", "w") as f:
    json.dump({"model": list(_bo_key), "champion": bo_champion, "rule_metric": _bo_rule_col, "select_window": BO_SELECT_WINDOW,
               "report_window": BO_REPORT_WINDOW, "plan_window": BO_PLAN_WINDOW, "budget_thb": _B,
               "truth_check": {k: v for k, v in bo_truth_check.items()}}, f, ensure_ascii=False, indent=2, default=float)
print(f"บันทึกที่ {BO_OUT} | ใช้เวลา {(time.time() - _bo_t0) / 60:.1f} นาที")
