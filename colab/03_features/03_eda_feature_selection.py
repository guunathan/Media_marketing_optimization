import re
import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import lsq_linear
from IPython.display import display, Markdown

# %% Cell 9
FS_WEAK_ABS = 0.10          # |corr| กับ y ต่ำกว่านี้ทุกแบบ = อ่อน
FS_P_MAX = 0.05
FS_REDUNDANT_X = 0.70       # |corr| กับ spend ช่องทางใดสูงกว่านี้ = ซ้ำกับ X
FS_TOP_PLOT = 40

if "mmm_model_df" not in globals():
    raise NameError("รันเซลล์ transform_features_colab.py ก่อน")
_m = mmm_model_df.copy()
_m["week_start"] = pd.to_datetime(_m["week_start"])
_m = _m.set_index("week_start")
_tr = _m["split"] == "train"

# ---------- target 3 ตัว ----------
targets = {"y_log": _m["y_log"]}
_src = globals().get("cl_staging_raw", {}) or {}
_yt = next((t for t in _src if t.startswith("wk_y_calibrated_weekly")), None) or next((t for t in _src if t.startswith("wk_y_calibrated")), None)
_cands = {"baseline_log": ["baseline_revenue_calibrated", "baseline_revenue"], "ads_revenue_log": ["ads_revenue", "total_revenue_from_ads"]}
for _tbl in [_yt, "wk_pysimmmulator_daily"]:
    if not _tbl or _tbl not in _src:
        continue
    _d = _src[_tbl].copy()
    _d["week_start"] = pd.to_datetime(_d["week_start"])
    _d = _d.drop_duplicates("week_start").set_index("week_start").reindex(_m.index)
    _lower = {c.lower(): c for c in _d.columns}
    for _name, _opts in _cands.items():
        if _name in targets:
            continue
        _col = next((_lower[o] for o in _opts if o in _lower), None)
        if _col is not None and (_d[_col] > 0).all():
            targets[_name] = np.log(_d[_col].astype(float))
            print(f"{_name} = log({_tbl}.{_col})")
for _name in _cands:
    if _name not in targets:
        print(f"ไม่พบ {_name} ใน staging (ต้องโหลด y_calibrated_weekly_df เข้า raw แล้ว build staging ใหม่) -> ข้าม")

media = [c for c in _m.columns if c.endswith("_scaled")]
season = [c for c in _m.columns if c == "t" or c.startswith("fourier_")]
feats = [c for c in _m.columns if c not in ["split", "y_log"] + media + season and not c.endswith(("__filled", "__imputed"))]
print(f"ช่วง train {int(_tr.sum())} สัปดาห์ | ฟีเจอร์ {len(feats)} ตัว | X {len(media)} ช่องทาง | target {list(targets)}")

# ---------- หักแนวโน้ม + ฤดูกาล (fit บน train) ----------
_S = np.column_stack([np.ones(int(_tr.sum()))] + [_m.loc[_tr, c].values for c in season])

def _resid(v):
    v = np.asarray(v, dtype=float)
    beta, *_ = np.linalg.lstsq(_S, v, rcond=None)
    return v - _S @ beta

def _rel(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if np.nanstd(a) == 0 or np.nanstd(b) == 0:
        return np.nan, np.nan, np.nan, np.nan
    pr, pp = stats.pearsonr(a, b)
    sr, _ = stats.spearmanr(a, b)
    dr, _ = stats.pearsonr(_resid(a), _resid(b))
    return pr, pp, sr, dr

rows = []
for f in feats:
    x = _m.loc[_tr, f].values
    r = {"feature": f}
    for tn, tv in targets.items():
        pr, pp, sr, dr = _rel(x, tv[_tr].values)
        r[f"{tn}_pearson"], r[f"{tn}_p"], r[f"{tn}_spearman"], r[f"{tn}_detrended"] = pr, pp, sr, dr
    for mc in media:
        pr, _, sr, _ = _rel(x, _m.loc[_tr, mc].values)
        r[f"X_{mc.replace('spend_', '').replace('_scaled', '')}"] = pr
    rows.append(r)
rel_df = pd.DataFrame(rows)
_xcols = [c for c in rel_df.columns if c.startswith("X_")]
rel_df["max_abs_corr_X"] = rel_df[_xcols].abs().max(axis=1)
rel_df["closest_X"] = rel_df[_xcols].abs().idxmax(axis=1).str[2:]
rel_df["max_abs_corr_y"] = rel_df[["y_log_pearson", "y_log_spearman", "y_log_detrended"]].abs().max(axis=1)

def _advice(r):
    if r["max_abs_corr_X"] >= FS_REDUNDANT_X:
        return "DROP_REDUNDANT_WITH_X", f"ขึ้นลงตาม spend {r['closest_X']} (|r| = {r['max_abs_corr_X']:.2f}) โมเดลจะแย่งเครดิตกับโฆษณา"
    if r["max_abs_corr_y"] < FS_WEAK_ABS and r["y_log_p"] > FS_P_MAX:
        return "DROP_WEAK", f"แทบไม่สัมพันธ์กับ y ทุกแบบ (|r| สูงสุด {r['max_abs_corr_y']:.2f})"
    if abs(r["y_log_pearson"]) >= FS_WEAK_ABS and abs(r["y_log_detrended"]) < FS_WEAK_ABS:
        return "REVIEW", "สัมพันธ์กับ y เพราะแนวโน้ม/ฤดูกาลเท่านั้น หักออกแล้วหาย (t + Fourier อธิบายแทนได้)"
    return "KEEP", "สัมพันธ์กับ y หลังหักแนวโน้ม/ฤดูกาล และไม่ซ้ำกับ X"

rel_df[["advice", "reason"]] = rel_df.apply(lambda r: pd.Series(_advice(r)), axis=1)
rel_df = rel_df.sort_values("max_abs_corr_y", ascending=False).reset_index(drop=True)

# ---------- ตารางผล ----------
display(Markdown("### สรุปคำแนะนำ"))
display(rel_df["advice"].value_counts().to_frame("n_features"))
_show = ["feature", "advice", "reason", "y_log_pearson", "y_log_spearman", "y_log_detrended", "y_log_p"]
_show += [c for c in rel_df.columns if c.startswith(("baseline_log_", "ads_revenue_log_")) and not c.endswith("_p")]
_show += ["max_abs_corr_X", "closest_X"]
with pd.option_context("display.max_rows", None, "display.max_columns", None, "display.width", None,
                       "display.max_colwidth", 80, "display.float_format", "{:.3f}".format):
    for adv in ["DROP_REDUNDANT_WITH_X", "DROP_WEAK", "REVIEW", "KEEP"]:
        part = rel_df[rel_df["advice"] == adv]
        if len(part):
            display(Markdown(f"### {adv} ({len(part)} ฟีเจอร์)"))
            display(part[_show])

# ความสัมพันธ์ระหว่าง X ด้วยกันเอง (ตัด X ไม่ได้ แต่ต้องรู้ว่าช่องทางไหนแยกกันยาก)
display(Markdown("### X กับ X และ X กับ target (train)"))
_xt = _m.loc[_tr, media].assign(**{k: v[_tr] for k, v in targets.items()}).corr()
display(_xt.round(2))

# ---------- กราฟ ----------
_top = rel_df.head(FS_TOP_PLOT)
_hm_cols = [c for c in rel_df.columns if c.endswith("_detrended")] + _xcols
fig, ax = plt.subplots(1, 2, figsize=(16, max(6, 0.28 * len(_top))), gridspec_kw={"width_ratios": [1, 1.6]})
_c = _top.set_index("feature")["y_log_detrended"]
ax[0].barh(_c.index[::-1], _c.values[::-1], color=np.where(_c.values[::-1] >= 0, "#2a6fdb", "#d9534f"))
ax[0].axvline(0, color="grey", lw=0.6)
ax[0].set_title(f"corr with y after removing trend + season (top {len(_top)} by max |r|)", loc="left", fontsize=10)
ax[0].tick_params(axis="y", labelsize=7)
_h = _top.set_index("feature")[_hm_cols]
im = ax[1].imshow(_h.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax[1].set_xticks(range(len(_hm_cols)), [c.replace("_detrended", "\n(detrended)") for c in _hm_cols], rotation=45, ha="right", fontsize=7)
ax[1].set_yticks(range(len(_h)), _h.index, fontsize=7)
ax[1].set_title("corr with targets (detrended) and with each spend channel", loc="left", fontsize=10)
plt.colorbar(im, ax=ax[1], fraction=0.03)
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()

feature_relationship_df = rel_df
print("ผลทั้งหมดอยู่ใน feature_relationship_df | ข้อควรรู้: ข้อมูลรายสัปดาห์ต่อเนื่องกัน p-value จึงดูดีเกินจริง ใช้ประกอบเท่านั้น")
print("ฟีเจอร์ที่แนะนำให้ตัด:", rel_df.loc[rel_df["advice"].str.startswith("DROP"), "feature"].tolist())

# %% Cell 10
SEL_CV_YEARS = [2019, 2020, 2021, 2022, 2023]
SEL_ALPHAS = [0.01, 0.1, 1.0, 10.0]
SEL_LAMBDAS = [0.0, 0.1, 0.2, 0.3, 0.5]          # adstock รายสัปดาห์
SEL_HALVES = [0.2, 0.5, 1.0]                     # จุดครึ่งทางของ saturation (สเกล spend 0-1 ของ train)
SEL_MIN_GAIN = 0.005                             # ต้องลด CV RMSE อย่างน้อย 0.5% ถึงรับกลุ่มเพิ่ม
SEL_PCA_MIN_COLS, SEL_PCA_MIN_CORR, SEL_PCA_VAR = 3, 0.5, 0.90
SEL_OUT = "/content/mmm_selection"
TRUE_ROI = globals().get("TRUE_ROI")            # ใส่เองได้ เช่น {"facebook": 19.96, ...} ถ้าโหลดจาก Supabase ไม่ได้

for _need in ("mmm_model_df", "clean_weekly_df"):
    if _need not in globals():
        raise NameError("รันเซลล์ cleaning และ transform ก่อน")
M = mmm_model_df.copy()
M["week_start"] = pd.to_datetime(M["week_start"])
M = M.set_index("week_start").sort_index()
C = clean_weekly_df.copy()
C["week_start"] = pd.to_datetime(C["week_start"])
C = C.set_index("week_start").reindex(M.index)
tr, va = (M["split"] == "train").values, (M["split"] == "valid").values
media = [c for c in M.columns if c.endswith("_scaled")]
chan = [c.replace("spend_", "").replace("_scaled", "") for c in media]
season = [c for c in M.columns if c == "t" or c.startswith("fourier_")]

# %% Cell 11
display(Markdown("## 1) y และ baseline ตามเวลา"))
_src = globals().get("cl_staging_raw", {}) or {}
_yt = next((t for t in _src if t.startswith("wk_y_calibrated")), None)
base = None
if _yt:
    _d = _src[_yt].copy(); _d["week_start"] = pd.to_datetime(_d["week_start"])
    _d = _d.drop_duplicates("week_start").set_index("week_start").reindex(M.index)
    _bc = next((c for c in _d.columns if c.lower() in ("baseline_revenue_calibrated", "baseline_revenue")), None)
    base = _d[_bc] if _bc else None
_shade = {"COVID": r"covid|lockdown", "festival / promo": r"festival|songkran|new_year|11_11|12_12|double|black_friday|promo",
          "school term open": r"school.*(open|in_term)"}
fig, ax = plt.subplots(figsize=(16, 4.5))
ax.plot(C.index, C["y"] / 1e6, lw=0.9, label="y (M THB)")
if base is not None:
    ax.plot(C.index, base / 1e6, lw=0.9, label="baseline (M THB)")
_colors = {"COVID": "#d9534f", "festival / promo": "#f0ad4e", "school term open": "#5cb85c"}
_allcols = list(M.columns)
for lab, rx in _shade.items():
    cs = [c for c in _allcols if re.search(rx, c, re.I) and not c.endswith(("__filled", "__imputed", "__lead1"))]
    if not cs:
        continue
    on = (M[cs].fillna(0) > 0).any(axis=1)
    lo, hi = ax.get_ylim()
    ax.fill_between(M.index, lo, hi, where=on.values, color=_colors[lab], alpha=0.12, step="mid", label=lab)
for x in [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-30")]:
    ax.axvline(x, color="k", ls="--", lw=0.7)
ax.set_title("Weekly revenue: y and baseline (dashed lines = train | valid | test)", loc="left")
ax.legend(frameon=False, ncol=5, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()

# %% Cell 12
display(Markdown("## 2) spend 5 ช่องทาง"))
spend_thb = C[[f"spend_{c}" for c in chan]]
fig, ax = plt.subplots(1, 2, figsize=(16, 4), gridspec_kw={"width_ratios": [2.2, 1]})
(spend_thb / 1e6).plot(ax=ax[0], lw=0.8)
ax[0].set_title("Weekly spend by channel (M THB)", loc="left"); ax[0].legend(frameon=False, fontsize=8)
cm = spend_thb[tr].corr()
im = ax[1].imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax[1].set_xticks(range(len(chan)), chan, rotation=45, ha="right", fontsize=8); ax[1].set_yticks(range(len(chan)), chan, fontsize=8)
for i in range(len(chan)):
    for j in range(len(chan)):
        ax[1].text(j, i, f"{cm.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
ax[1].set_title("Spend correlation (train)", loc="left")
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
_vif = np.diag(np.linalg.pinv(M.loc[tr, media].corr().values))
display(pd.DataFrame({"channel": chan, "VIF (train)": _vif.round(2),
                      "อ่านผล": np.where(_vif > 5, "ขึ้นลงพร้อมช่องทางอื่นมาก แยก ROI ยาก", "แยกได้")}))

# %% Cell 13
display(Markdown("## 3-4) เตรียมกลุ่มตัวควบคุม"))
ctrl = [c for c in M.columns if c not in ["split", "y_log"] + media + season]
drop_x = []
if "feature_relationship_df" in globals():
    drop_x = feature_relationship_df.loc[feature_relationship_df["advice"] == "DROP_REDUNDANT_WITH_X", "feature"].tolist()
ctrl = [c for c in ctrl if c not in drop_x and not any(c.startswith(d + "__") for d in drop_x)]
print(f"ตัดเพราะซ้ำกับ spend: {len(drop_x)} ตัว {drop_x}")

# ============ 3) จัดกลุ่ม + PCA ทางเลือก ============
groups = {}
for c in ctrl:
    groups.setdefault(c.split("__")[0], []).append(c)
cands = {g: cs for g, cs in groups.items()}
pca_info = {}
for g, cs in groups.items():
    num = [c for c in cs if not c.endswith(("__filled", "__imputed")) and M[c].nunique() > 2]
    if len(num) < SEL_PCA_MIN_COLS:
        continue
    cc = M.loc[tr, num].corr().abs().values
    mean_corr = (cc.sum() - len(num)) / (len(num) * (len(num) - 1))
    if mean_corr < SEL_PCA_MIN_CORR:
        continue
    mu, sd = M.loc[tr, num].mean(), M.loc[tr, num].std(ddof=0).replace(0, 1)
    Z = ((M[num] - mu) / sd).values
    _, s, vt = np.linalg.svd(Z[tr], full_matrices=False)
    k = int(np.searchsorted(np.cumsum(s ** 2) / np.sum(s ** 2), SEL_PCA_VAR) + 1)
    for i in range(k):
        M[f"{g}__pc{i + 1}"] = Z @ vt[i]
    cands[g + " (PCA)"] = [f"{g}__pc{i + 1}" for i in range(k)]
    pca_info[g] = {"n_cols": len(num), "mean_abs_corr": round(float(mean_corr), 3), "n_pc": k}
print(f"กลุ่มตัวควบคุม {len(groups)} กลุ่ม | กลุ่มที่ซ้ำกันเองจนเพิ่มทางเลือก PCA: {pca_info if pca_info else 'ไม่มี'}")

# %% Cell 14
y = M["y_log"].values
years = M.index.year.values

def adstock(x, lam):
    out = np.zeros_like(x)
    carry = 0.0
    for i, v in enumerate(x):
        carry = v + lam * carry
        out[i] = carry
    return out * (1 - lam)

def media_block(params):
    cols = []
    for m in media:
        lam, half = params[m]
        a = adstock(M[m].values.astype(float), lam)
        cols.append(a / (a + half))
    return np.column_stack(cols)

def fit(Xm, Xo, rows, alpha):
    X = np.column_stack([np.ones(rows.sum()), Xm[rows], Xo[rows]])
    p = X.shape[1]
    pen = np.sqrt(alpha) * np.eye(p)[1:]
    A = np.vstack([X, pen]); b = np.concatenate([y[rows], np.zeros(p - 1)])
    lo = np.r_[-np.inf, np.zeros(Xm.shape[1]), np.full(Xo.shape[1], -np.inf)]
    return lsq_linear(A, b, bounds=(lo, np.full(p, np.inf)), lsmr_tol="auto").x

def predict(beta, Xm, Xo):
    return np.column_stack([np.ones(len(Xm)), Xm, Xo]) @ beta

def cv_rmse(Xm, Xo, alpha):
    errs = []
    for yr in SEL_CV_YEARS:
        trn, tst = tr & (years < yr), tr & (years == yr)
        if trn.sum() < 104 or tst.sum() == 0:
            continue
        b = fit(Xm, Xo, trn, alpha)
        errs.append(np.sqrt(np.mean((predict(b, Xm[tst], Xo[tst]) - y[tst]) ** 2)))
    return float(np.mean(errs))

def other_block(cols):
    return M[cols].values.astype(float) if cols else np.zeros((len(M), 0))

# adstock/saturation + alpha บนโมเดลฐาน (spend + t + Fourier) ด้วย coordinate search
mp = {m: (0.2, 0.5) for m in media}
Xs = other_block(season)
alpha = 1.0
for _ in range(2):
    alpha = min(SEL_ALPHAS, key=lambda a: cv_rmse(media_block(mp), Xs, a))
    for m in media:
        best = min(((l, h) for l in SEL_LAMBDAS for h in SEL_HALVES),
                   key=lambda lh: cv_rmse(media_block({**mp, m: lh}), Xs, alpha))
        mp[m] = best
Xm = media_block(mp)
print("adstock lambda / saturation half ต่อช่องทาง:", {m.replace('_scaled', ''): v for m, v in mp.items()}, "| alpha =", alpha)

# %% Cell 15
display(Markdown("## 5) เลือกกลุ่มตัวควบคุม (Ridge + time series CV)"))
chosen_groups, chosen_cols = [], list(season)
score = cv_rmse(Xm, other_block(chosen_cols), alpha)
rounds = [{"round": 0, "added": "(ฐาน: spend + t + Fourier)", "cv_rmse": score, "n_cols": len(chosen_cols)}]
remaining = dict(cands)
while remaining:
    trial = {g: cv_rmse(Xm, other_block(chosen_cols + cs), alpha) for g, cs in remaining.items()}
    g_best = min(trial, key=trial.get)
    gain = (score - trial[g_best]) / score
    if gain < SEL_MIN_GAIN:
        break
    chosen_groups.append(g_best); chosen_cols += remaining[g_best]; score = trial[g_best]
    rounds.append({"round": len(rounds), "added": g_best, "cv_rmse": score, "n_cols": len(chosen_cols), "gain_pct": round(gain * 100, 2)})
    base_g = g_best.replace(" (PCA)", "")
    for k in [base_g, base_g + " (PCA)"]:
        remaining.pop(k, None)
selection_rounds_df = pd.DataFrame(rounds)
display(selection_rounds_df.round(5))
cv_scores_df = pd.DataFrame([{"group": g, "cv_rmse_if_added_to_base": cv_rmse(Xm, other_block(list(season) + cs), alpha),
                              "n_cols": len(cs), "selected": g in chosen_groups} for g, cs in cands.items()])
cv_scores_df["gain_vs_base_pct"] = (rounds[0]["cv_rmse"] - cv_scores_df["cv_rmse_if_added_to_base"]) / rounds[0]["cv_rmse"] * 100
display(cv_scores_df.sort_values("gain_vs_base_pct", ascending=False).round(4))

def holdout(cols):
    b = fit(Xm, other_block(cols), tr, alpha)
    p = predict(b, Xm[va], other_block(cols)[va])
    return float(np.sqrt(np.mean((p - y[va]) ** 2))), float(np.mean(np.abs(np.exp(p) / np.exp(y[va]) - 1)) * 100), b

rb, mb, _ = holdout(list(season))
rs, ms, beta = holdout(chosen_cols)
display(pd.DataFrame({"model": ["ฐาน (spend + t + Fourier)", "ฐาน + กลุ่มที่เลือก"], "valid 2024 RMSE (log)": [rb, rs],
                      "valid 2024 MAPE %": [mb, ms]}).round(4))

# %% Cell 16
display(Markdown("## 6) ROI ที่โมเดลหาได้ เทียบกับ ROI จริงของ sim"))
if TRUE_ROI is None and "cl_connect" in globals():
    try:
        _c = cl_connect()
        _r = cl_q(_c, "select channel, avg(true_roas_all_period) as roas from raw.experiment_results group by channel")
        _c.close()
        TRUE_ROI = {re.sub(r"[^a-z0-9]+", "_", str(k).lower()).strip("_"): float(v) - 1 for k, v in zip(_r.channel, _r.roas)}
    except Exception as e:
        print("โหลด ROI จริงจาก raw.experiment_results ไม่ได้:", type(e).__name__, e)

def roi_table(cols, b):
    Xo = other_block(cols)
    full = np.exp(predict(b, Xm, Xo))
    out = []
    for j, (m, ch) in enumerate(zip(media, chan)):
        Xz = Xm.copy(); Xz[:, j] = 0.0
        contrib = (full - np.exp(predict(b, Xz, Xo)))[tr].sum()
        sp = spend_thb[f"spend_{ch}"].values[tr].sum()
        out.append({"channel": ch, "model_roi": contrib / sp - 1, "spend_train_thb": sp, "contribution_thb": contrib})
    return pd.DataFrame(out)

roi_sel = roi_table(chosen_cols, beta)
roi_base = roi_table(list(season), fit(Xm, other_block(list(season)), tr, alpha)).rename(columns={"model_roi": "model_roi_base_only"})
roi_recovery_df = roi_sel.merge(roi_base[["channel", "model_roi_base_only"]], on="channel")
if TRUE_ROI:
    roi_recovery_df["true_roi"] = roi_recovery_df["channel"].map(TRUE_ROI)
    roi_recovery_df["abs_err_selected"] = (roi_recovery_df["model_roi"] - roi_recovery_df["true_roi"]).abs()
    roi_recovery_df["abs_err_base_only"] = (roi_recovery_df["model_roi_base_only"] - roi_recovery_df["true_roi"]).abs()
    print("ค่าคลาดเฉลี่ย ROI | ชุดที่เลือก:", round(roi_recovery_df["abs_err_selected"].mean(), 3),
          "| ฐานอย่างเดียว:", round(roi_recovery_df["abs_err_base_only"].mean(), 3),
          "-> ชุดที่เลือก", "ช่วยให้ ROI ใกล้ค่าจริงขึ้น" if roi_recovery_df["abs_err_selected"].mean() < roi_recovery_df["abs_err_base_only"].mean() else "ไม่ได้ช่วยเรื่อง ROI")
else:
    print("ไม่มี ROI จริง: ตั้ง TRUE_ROI = {'facebook': ..., 'instagram': ..., 'tiktok': ..., 'youtube': ..., 'google_search': ...} แล้วรันใหม่")
display(roi_recovery_df.round(3))

selected_features = list(media) + chosen_cols
os.makedirs(SEL_OUT, exist_ok=True)
selection_rounds_df.to_csv(f"{SEL_OUT}/selection_rounds.csv", index=False)
cv_scores_df.to_csv(f"{SEL_OUT}/group_cv_scores.csv", index=False)
roi_recovery_df.to_csv(f"{SEL_OUT}/roi_recovery.csv", index=False)
with open(f"{SEL_OUT}/selected_features.json", "w", encoding="utf-8") as f:
    json.dump({"selected_features": selected_features, "groups": chosen_groups, "media_params": {k: list(v) for k, v in mp.items()},
               "alpha": alpha, "dropped_redundant_with_x": drop_x, "pca_groups": pca_info}, f, ensure_ascii=False, indent=1)
print(f"\nฟีเจอร์ที่เลือก {len(selected_features)} ตัว (กลุ่ม: {chosen_groups}) -> ตัวแปร selected_features และไฟล์ใน {SEL_OUT}")

# %% Cell 17
import json as _ffjson
import os as _ffos
import re as _ffre
import numpy as _ffnp
import pandas as _ffpd

# %% Cell 18
FF_ADD_GROUPS = ["cc_pageviews_raw", "general_interest_daily"]
FF_BASE_GROUPS = ["competitor_category_interest_daily"]   # ใช้เมื่อไม่มี selected_features ใน notebook
FF_KEEP_FLAG_COLS = False   # True = เก็บคอลัมน์ธง (is_imputed / imputed / has_pageviews / term_has_imputed / __filled) ไว้ด้วย
FF_OUT = "/content/mmm_selection"
FF_FLAG_RX = _ffre.compile(r"(__filled$|__imputed$|imputed__|is_imputed|term_has_imputed|has_pageviews)")

if "mmm_model_df" not in globals():
    raise NameError("รัน cell transform ก่อน (ต้องมี mmm_model_df)")

_ffm = mmm_model_df.copy()
_ffm["week_start"] = _ffpd.to_datetime(_ffm["week_start"])
_ffm = _ffm.set_index("week_start").sort_index()
_ffmedia = [c for c in _ffm.columns if c.startswith("spend_") and c.endswith("_scaled")]
_ffseason = [c for c in _ffm.columns if c == "t" or c.startswith("fourier_")]

def _ff_group_cols(group):
    cols = [c for c in _ffm.columns if c.startswith(group + "__")]
    return cols if FF_KEEP_FLAG_COLS else [c for c in cols if not FF_FLAG_RX.search(c)]

if "selected_features" in globals():
    _ffbase = [c for c in selected_features if c in _ffm.columns]
else:
    _ffbase = _ffmedia + _ffseason + [c for g in FF_BASE_GROUPS for c in _ff_group_cols(g)]

_ffadded = {g: [c for c in _ff_group_cols(g) if c not in _ffbase] for g in FF_ADD_GROUPS}
final_features = _ffbase + [c for cs in _ffadded.values() for c in cs]
_ffflags_out = [c for g in FF_ADD_GROUPS for c in _ffm.columns if c.startswith(g + "__") and FF_FLAG_RX.search(c)]

final_model_df = _ffm[["split", "y_log"] + final_features].reset_index()

print(f"ชุดเดิม {len(_ffbase)} ตัว + เพิ่ม {sum(len(v) for v in _ffadded.values())} ตัว = {len(final_features)} ตัว")
for g, cs in _ffadded.items():
    print(f"\n{g} ({len(cs)} ตัว):")
    for c in cs:
        print("  ", c)
if _ffflags_out and not FF_KEEP_FLAG_COLS:
    print(f"\nคอลัมน์ธงที่ไม่ได้ใส่ (ตั้ง FF_KEEP_FLAG_COLS = True ถ้าต้องการ): {_ffflags_out}")
_ffnan = final_model_df[final_features].isna().sum()
if _ffnan.any():
    print("\nเตือน: ยังมีค่าว่าง ->", _ffnan[_ffnan > 0].to_dict())

# เทียบผลกับชุดเดิม (ใช้ฟังก์ชันและพารามิเตอร์ adstock/saturation จาก cell EDA ถ้ามี)
if all(k in globals() for k in ("cv_rmse", "fit", "predict", "Xm", "alpha", "media")):
    _ffy = _ffm["y_log"].values
    _fftr = (_ffm["split"] == "train").values
    _ffva = (_ffm["split"] == "valid").values

    def _ff_score(cols):
        other = [c for c in cols if c not in media]
        Xo = _ffm[other].values.astype(float) if other else _ffnp.zeros((len(_ffm), 0))
        b = fit(Xm, Xo, _fftr, alpha)
        p = predict(b, Xm[_ffva], Xo[_ffva])
        return {"cv_rmse (2019-2023)": cv_rmse(Xm, Xo, alpha),
                "valid 2024 MAPE %": float(_ffnp.mean(_ffnp.abs(_ffnp.exp(p) / _ffnp.exp(_ffy[_ffva]) - 1)) * 100)}

    display(_ffpd.DataFrame([{"ชุด": "เดิม", "n": len(_ffbase), **_ff_score(_ffbase)},
                             {"ชุด": "เดิม + กลุ่มที่เพิ่ม", "n": len(final_features), **_ff_score(final_features)}]).round(4))

_ffos.makedirs(FF_OUT, exist_ok=True)
with open(f"{FF_OUT}/final_features.json", "w", encoding="utf-8") as _fff:
    _ffjson.dump({"final_features": final_features, "base": _ffbase, "added_groups": _ffadded,
                  "flag_cols_excluded": [] if FF_KEEP_FLAG_COLS else _ffflags_out}, _fff, ensure_ascii=False, indent=1)
final_model_df.to_parquet(f"{FF_OUT}/final_model_df.parquet", index=False)
print(f"\nตัวแปร final_features, final_model_df และไฟล์ใน {FF_OUT}")

# %% Cell 19
import os as _fdos
import re as _fdre
import numpy as _fdnp
import pandas as _fdpd
import matplotlib.pyplot as _fdplt
from IPython.display import display as _fddisplay, Markdown as _fdmd

# %% Cell 20
FD_OUT = "/content/mmm_selection"
FD_NEAR_DUP_CORR = 0.98      # สองคอลัมน์ที่ |corr| เกินนี้ใน train ถือว่าแทบซ้ำกัน
FD_SHIFT_SD = 2.0            # ค่าเฉลี่ยช่วง valid/test ห่างจาก train เกินกี่ SD ถึงเตือนว่าการกระจายเลื่อน

for _need in ("final_model_df", "final_features"):
    if _need not in globals():
        raise NameError("รัน final_feature_list_cell.py ก่อน")

final_dataset_df = final_model_df.copy()
final_dataset_df["week_start"] = _fdpd.to_datetime(final_dataset_df["week_start"])
final_dataset_df = final_dataset_df.sort_values("week_start").reset_index(drop=True)
final_dataset_df.insert(final_dataset_df.columns.get_loc("y_log") + 1, "y_thb", _fdnp.exp(final_dataset_df["y_log"]))
_fdtr = (final_dataset_df["split"] == "train").values
_fdoos = ~_fdtr

_fdlog = globals().get("mmm_transform_log_df")
_fdsteps = {}
if _fdlog is not None and len(_fdlog):
    for _c, _g in _fdlog.groupby("column", sort=False):
        _fdsteps[_c] = [s for s in _g["step"].tolist() if s != "drop"]

def _fd_role(c):
    if c in ("week_start", "split"):
        return "key"
    if c in ("y_log", "y_thb"):
        return "target"
    if c.startswith("spend_") and c.endswith("_scaled"):
        return "media"
    if c == "t" or c.startswith("fourier_"):
        return "trend_season"
    if c.endswith(("__filled", "__imputed")) or _fdre.search(r"(is_imputed|imputed__|term_has_imputed|has_pageviews)", c):
        return "flag"
    return "control"

def _fd_unit_before(c):
    n = c.lower()
    if c == "y_log":
        return "log(บาท)"
    if c == "y_thb" or n.startswith("spend_"):
        return "บาท/สัปดาห์"
    if c == "t":
        return "ลำดับสัปดาห์"
    if n.startswith("fourier_"):
        return "ไม่มีหน่วย"
    if n.endswith(("__filled", "__imputed", "__lead1", "__over_std")) or "is_" in n or "has_" in n or "flag" in n:
        return "flag 0/1" if not n.endswith("__intensity") else "จำนวนวันในสัปดาห์"
    if n.endswith("__intensity"):
        return "จำนวนวันในสัปดาห์"
    if n.endswith("__yoy_pct"):
        return "% เทียบปีก่อน"
    if _fdre.search(r"(views|pageview|devices)", n):
        return "ครั้ง/สัปดาห์"
    if _fdre.search(r"_pct", n):
        return "% (0-100)"
    if _fdre.search(r"(share|_rate$)", n):
        return "สัดส่วน 0-1"
    if _fdre.search(r"temperature|temp_", n):
        return "°C"
    if _fdre.search(r"precip|rain", n):
        return "mm"
    if _fdre.search(r"pm2", n):
        return "µg/m³"
    if _fdre.search(r"_hours", n):
        return "ชั่วโมง"
    if _fdre.search(r"price", n):
        return "บาท"
    return "ไม่ทราบ (ดูต้นทาง)"

def _fd_unit_model(c, steps):
    if c == "y_log":
        return "log(บาท)"
    if c == "y_thb":
        return "บาท/สัปดาห์"
    if c.endswith("_scaled"):
        return "สัดส่วนของ spend สูงสุดใน train (train 0-1)"
    if c == "t":
        return "0-1 (สัปดาห์สุดท้ายของ train = 1)"
    if c.startswith("fourier_"):
        return "-1 ถึง 1"
    if "zscore" in steps:
        return "z-score (หน่วย = SD ของ train)"
    if c.endswith("__intensity"):
        return "สัดส่วนวันในสัปดาห์ 0-1"
    if "discount_rate" in c:
        return "สัดส่วน 0-1"
    return "flag 0/1" if _fd_role(c) == "flag" or c.endswith(("__lead1", "__over_std")) else "ไม่ได้สเกล (หน่วยเดิม)"

def _fd_unit_check(c, s, steps):
    v, vt = s.dropna(), s[_fdtr].dropna()
    if not len(v):
        return "ไม่มีข้อมูล"
    issues = []
    if not _fdnp.isfinite(v).all():
        issues.append("มีค่า inf")
    u = _fd_unit_model(c, steps)
    if u.startswith("z-score"):
        if abs(vt.mean()) > 0.05 or not 0.95 <= vt.std(ddof=0) <= 1.05:
            issues.append(f"train mean {vt.mean():.2f} / SD {vt.std(ddof=0):.2f} ไม่ใช่ 0/1")
    elif u == "flag 0/1":
        if not set(_fdnp.unique(v)).issubset({0, 1}):
            issues.append(f"มีค่าที่ไม่ใช่ 0/1 เช่น {sorted(set(_fdnp.unique(v)) - {0, 1})[:3]}")
    elif "0-1" in u and not c.endswith("_scaled") and c != "t":
        if v.min() < 0 or v.max() > 1:
            issues.append(f"หลุดช่วง 0-1 ({v.min():.3g} ถึง {v.max():.3g})")
    elif c.endswith("_scaled"):
        if vt.min() < 0 or abs(vt.max() - 1) > 1e-9:
            issues.append(f"train ควรอยู่ 0-1 ได้ {vt.min():.3g} ถึง {vt.max():.3g}")
    elif c.startswith("fourier_") and (v.min() < -1 - 1e-9 or v.max() > 1 + 1e-9):
        issues.append("หลุดช่วง -1 ถึง 1")
    elif u.startswith("ไม่ได้สเกล") and vt.std(ddof=0) > 5:
        issues.append(f"สเกลต่างจากตัวอื่นมาก (SD {vt.std(ddof=0):.3g})")
    if "imputed__intensity" in c:
        issues.append("ธง ffill ถูกหาร 7 (ค่า 0 หรือ 1/7)")
    return "ok" if not issues else "; ".join(issues)

# ---------- 1) รายชื่อคอลัมน์ (field list) ----------
_fdrows = []
for c in final_dataset_df.columns:
    s = final_dataset_df[c]
    steps = _fdsteps.get(c, [])
    row = {"field_name": c, "role": _fd_role(c), "dtype": str(s.dtype)}
    if _fdpd.api.types.is_numeric_dtype(s):
        row.update({"หน่วยเดิม": _fd_unit_before(c), "หน่วยในโมเดล": _fd_unit_model(c, steps),
                    "transform": " -> ".join(steps) if steps else "-",
                    "n_missing": int(s.isna().sum()), "n_unique": int(s.nunique()),
                    "min": s.min(), "max": s.max(), "mean_train": s[_fdtr].mean(), "sd_train": s[_fdtr].std(ddof=0),
                    "ตรวจหน่วย": _fd_unit_check(c, s.astype(float), steps)})
    else:
        row.update({"หน่วยเดิม": "-", "หน่วยในโมเดล": "-", "transform": "-", "n_missing": int(s.isna().sum()),
                    "n_unique": int(s.nunique()), "ตรวจหน่วย": "-"})
    _fdrows.append(row)
final_fields_df = _fdpd.DataFrame(_fdrows)

_fddisplay(_fdmd(f"## 1) dataset สุดท้าย: {len(final_dataset_df)} สัปดาห์ x {final_dataset_df.shape[1]} คอลัมน์ "
                 f"({final_dataset_df['week_start'].min().date()} ถึง {final_dataset_df['week_start'].max().date()})"))
_fddisplay(final_dataset_df["split"].value_counts().rename("สัปดาห์").to_frame().T)
_fddisplay(final_fields_df.groupby("role").size().rename("n_columns").to_frame().T)
with _fdpd.option_context("display.max_rows", 500, "display.max_colwidth", 70):
    _fddisplay(final_fields_df.round(4))

# ---------- 2) duplicate ----------
_fddisplay(_fdmd("## 2) ตรวจ duplicate"))
_fdnum = [c for c in final_dataset_df.columns if c not in ("week_start", "split")]
_fdfeat = [c for c in final_features if c in final_dataset_df.columns]
_fdgap = final_dataset_df["week_start"].diff().dt.days.dropna()
_fddup_cols = []
_fdseen = {}
for c in _fdnum:
    key = tuple(_fdnp.round(final_dataset_df[c].astype(float).fillna(-9e99).values, 10))
    if key in _fdseen:
        _fddup_cols.append(f"{c} = {_fdseen[key]}")
    else:
        _fdseen[key] = c
_fdcorr = final_dataset_df.loc[_fdtr, _fdfeat].astype(float).corr().abs()
_fdnear = [(a, b, round(float(_fdcorr.loc[a, b]), 4)) for i, a in enumerate(_fdfeat) for b in _fdfeat[i + 1:]
           if _fdnp.isfinite(_fdcorr.loc[a, b]) and _fdcorr.loc[a, b] > FD_NEAR_DUP_CORR]
_fddisplay(_fdpd.DataFrame([
    {"ตรวจ": "แถวซ้ำทั้งแถว", "จำนวน": int(final_dataset_df.duplicated().sum())},
    {"ตรวจ": "week_start ซ้ำ", "จำนวน": int(final_dataset_df["week_start"].duplicated().sum())},
    {"ตรวจ": "สัปดาห์ขาดช่วง (ห่างกันไม่ใช่ 7 วัน)", "จำนวน": int((_fdgap != 7).sum())},
    {"ตรวจ": "week_start ที่ไม่ใช่วันจันทร์", "จำนวน": int((final_dataset_df["week_start"].dt.day_of_week != 0).sum())},
    {"ตรวจ": "คอลัมน์ที่ค่าเหมือนกันทุกแถว", "จำนวน": len(_fddup_cols)},
    {"ตรวจ": f"คู่ฟีเจอร์ที่แทบซ้ำ (|corr| > {FD_NEAR_DUP_CORR} ใน train)", "จำนวน": len(_fdnear)}]))
if _fddup_cols:
    print("คอลัมน์ซ้ำ:", _fddup_cols)
if _fdnear:
    _fddisplay(_fdpd.DataFrame(_fdnear, columns=["feature_a", "feature_b", "abs_corr_train"]))

# ---------- 3) missing ----------
_fddisplay(_fdmd("## 3) ตรวจ missing value"))
_fdmiss = final_dataset_df.isna().sum()
_fdinf = final_dataset_df[_fdnum].apply(lambda s: int(_fdnp.isinf(s.astype(float)).sum()))
if _fdmiss.sum() == 0 and _fdinf.sum() == 0:
    print(f"ไม่มีค่าว่างและไม่มี inf ทั้ง {final_dataset_df.shape[1]} คอลัมน์")
else:
    _fddisplay(_fdpd.DataFrame({"n_missing": _fdmiss, "n_inf": _fdinf}).fillna(0).astype(int)
               .query("n_missing > 0 or n_inf > 0"))
_fdfilled = [c for c in final_dataset_df.columns if c.endswith("__filled")]
if _fdfilled:
    print("สัปดาห์ที่ transform เติมด้วย median ของ train (ดูจากคอลัมน์ __filled):")
    _fddisplay(final_dataset_df[_fdfilled].sum().astype(int).rename("สัปดาห์ที่ถูกเติม").to_frame())

# ---------- 4) หน่วย ----------
_fddisplay(_fdmd("## 4) ตรวจหน่วย"))
_fdbad = final_fields_df[~final_fields_df["ตรวจหน่วย"].isin(["ok", "-"])]
_fddisplay(final_fields_df.groupby(["role", "หน่วยในโมเดล"]).size().rename("n_columns").reset_index())
if len(_fdbad):
    print(f"คอลัมน์ที่หน่วยหรือช่วงค่าผิดปกติ {len(_fdbad)} ตัว:")
    _fddisplay(_fdbad[["field_name", "หน่วยเดิม", "หน่วยในโมเดล", "transform", "min", "max", "ตรวจหน่วย"]].round(4))
else:
    print("ทุกคอลัมน์อยู่ในหน่วยและช่วงที่ควรเป็น")

# ---------- 5) การกระจาย ----------
_fddisplay(_fdmd("## 5) การกระจายของแต่ละฟีเจอร์ (ฟ้า = train, ส้ม = valid + test)"))
_fdplot = ["y_thb"] + _fdfeat
_fdshift = []
for c in _fdplot:
    s = final_dataset_df[c].astype(float)
    sd = s[_fdtr].std(ddof=0)
    shift = (s[_fdoos].mean() - s[_fdtr].mean()) / sd if sd else _fdnp.nan
    _fdshift.append({"feature": c, "skew_train": float(s[_fdtr].skew()), "shift_valid_test_sd": float(shift)})
final_shift_df = _fdpd.DataFrame(_fdshift)
_fdncol = 4
_fdnrow = int(_fdnp.ceil(len(_fdplot) / _fdncol))
fig, axes = _fdplt.subplots(_fdnrow, _fdncol, figsize=(16, 2.6 * _fdnrow))
for ax, c in zip(_fdnp.ravel(axes), _fdplot):
    s = final_dataset_df[c].astype(float)
    bins = _fdnp.histogram_bin_edges(s.dropna(), bins=30) if s.nunique() > 2 else _fdnp.array([-0.25, 0.25, 0.75, 1.25])
    ax.hist(s[_fdtr], bins=bins, color="#4C78A8", alpha=0.75, label="train")
    ax.hist(s[_fdoos], bins=bins, color="#F58518", alpha=0.65, label="valid+test")
    sh = final_shift_df.set_index("feature").loc[c, "shift_valid_test_sd"]
    ax.set_title((c if len(c) <= 48 else c[:22] + "..." + c[-23:]) + f"\nshift {sh:+.1f} SD", fontsize=7.5, loc="left")
    ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
for ax in _fdnp.ravel(axes)[len(_fdplot):]:
    ax.axis("off")
_fdnp.ravel(axes)[0].legend(frameon=False, fontsize=7)
_fdplt.tight_layout()
_fdplt.show()
_fdbig = final_shift_df[final_shift_df["shift_valid_test_sd"].abs() > FD_SHIFT_SD]
if len(_fdbig):
    print(f"ฟีเจอร์ที่ช่วง valid/test เลื่อนออกจาก train เกิน {FD_SHIFT_SD} SD (โมเดลจะต้องทายนอกช่วงที่เคยเห็น):")
    _fddisplay(_fdbig.sort_values("shift_valid_test_sd", key=abs, ascending=False).round(2))

_fdos.makedirs(FD_OUT, exist_ok=True)
final_dataset_df.to_parquet(f"{FD_OUT}/final_dataset.parquet", index=False)
final_fields_df.to_csv(f"{FD_OUT}/final_fields.csv", index=False, encoding="utf-8-sig")
print("field_name ทั้งหมด:", list(final_dataset_df.columns))
print(f"ตัวแปร final_dataset_df, final_fields_df, final_shift_df และไฟล์ใน {FD_OUT}")
