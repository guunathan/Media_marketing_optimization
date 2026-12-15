from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import lsq_linear

log = logging.getLogger("mmo.features")

FLAG_SUFFIXES = ("__filled", "__imputed")
TARGET_CANDIDATES = {
    "baseline_log": ["baseline_revenue_calibrated", "baseline_revenue"],
    "ads_revenue_log": ["ads_revenue", "total_revenue_from_ads"],
}


@dataclass
class RelationshipOptions:
    weak_abs: float = 0.10
    p_max: float = 0.05
    redundant_x: float = 0.70


@dataclass
class SelectionOptions:
    cv_years: list[int] = field(default_factory=lambda: [2019, 2020, 2021, 2022, 2023])
    alphas: list[float] = field(default_factory=lambda: [0.01, 0.1, 1.0, 10.0])
    lambdas: list[float] = field(default_factory=lambda: [0.0, 0.1, 0.2, 0.3, 0.5])
    halves: list[float] = field(default_factory=lambda: [0.2, 0.5, 1.0])
    min_gain: float = 0.005
    pca_min_cols: int = 3
    pca_min_corr: float = 0.5
    pca_var: float = 0.90


@dataclass
class SelectionResult:
    selected_features: list[str]
    chosen_groups: list[str]
    media_params: dict[str, tuple[float, float]]
    alpha: float
    rounds: pd.DataFrame
    cv_scores: pd.DataFrame
    holdout: pd.DataFrame
    roi_recovery: pd.DataFrame
    media_vif: pd.DataFrame
    dropped_redundant_with_x: list[str]
    pca_groups: dict


def _indexed(df):
    m = df.copy()
    m["week_start"] = pd.to_datetime(m["week_start"])
    return m.set_index("week_start").sort_index()


def _targets(m, staging_raw):
    targets = {"y_log": m["y_log"]}
    src = staging_raw or {}
    yt = next((t for t in src if t.startswith("wk_y_calibrated_weekly")), None) or next(
        (t for t in src if t.startswith("wk_y_calibrated")), None
    )
    for tbl in [yt, "wk_pysimmmulator_daily"]:
        if not tbl or tbl not in src:
            continue
        d = src[tbl].copy()
        d["week_start"] = pd.to_datetime(d["week_start"])
        d = d.drop_duplicates("week_start").set_index("week_start").reindex(m.index)
        lower = {c.lower(): c for c in d.columns}
        for name, opts in TARGET_CANDIDATES.items():
            if name in targets:
                continue
            col = next((lower[x] for x in opts if x in lower), None)
            if col is not None and (d[col] > 0).all():
                targets[name] = np.log(d[col].astype(float))
                log.info("%s = log(%s.%s)", name, tbl, col)
    return targets


def _advice(r, o: RelationshipOptions):
    if r["max_abs_corr_X"] >= o.redundant_x:
        return "DROP_REDUNDANT_WITH_X", f"moves with {r['closest_X']} spend (|r| = {r['max_abs_corr_X']:.2f})"
    if r["max_abs_corr_y"] < o.weak_abs and r["y_log_p"] > o.p_max:
        return "DROP_WEAK", f"barely related to y (max |r| {r['max_abs_corr_y']:.2f})"
    if abs(r["y_log_pearson"]) >= o.weak_abs and abs(r["y_log_detrended"]) < o.weak_abs:
        return "REVIEW", "related to y only through trend/season"
    return "KEEP", "related to y after removing trend/season, not redundant with spend"


def feature_relationship(
    model: pd.DataFrame,
    staging_raw: dict[str, pd.DataFrame] | None = None,
    options: RelationshipOptions | None = None,
) -> pd.DataFrame:
    o = options or RelationshipOptions()
    m = _indexed(model)
    tr = m["split"] == "train"
    targets = _targets(m, staging_raw)
    media = [c for c in m.columns if c.endswith("_scaled")]
    season = [c for c in m.columns if c == "t" or c.startswith("fourier_")]
    feats = [c for c in m.columns if c not in ["split", "y_log"] + media + season and not c.endswith(FLAG_SUFFIXES)]
    S = np.column_stack([np.ones(int(tr.sum()))] + [m.loc[tr, c].values for c in season])

    def resid(v):
        v = np.asarray(v, dtype=float)
        beta, *_ = np.linalg.lstsq(S, v, rcond=None)
        return v - S @ beta

    def rel(a, b):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if np.nanstd(a) == 0 or np.nanstd(b) == 0:
            return np.nan, np.nan, np.nan, np.nan
        pr, pp = stats.pearsonr(a, b)
        sr, _ = stats.spearmanr(a, b)
        dr, _ = stats.pearsonr(resid(a), resid(b))
        return pr, pp, sr, dr

    rows = []
    for f in feats:
        x = m.loc[tr, f].values
        r = {"feature": f}
        for tn, tv in targets.items():
            pr, pp, sr, dr = rel(x, tv[tr].values)
            r[f"{tn}_pearson"], r[f"{tn}_p"], r[f"{tn}_spearman"], r[f"{tn}_detrended"] = pr, pp, sr, dr
        for mc in media:
            pr, _, _, _ = rel(x, m.loc[tr, mc].values)
            r[f"X_{mc.replace('spend_', '').replace('_scaled', '')}"] = pr
        rows.append(r)
    df = pd.DataFrame(rows)
    xcols = [c for c in df.columns if c.startswith("X_")]
    df["max_abs_corr_X"] = df[xcols].abs().max(axis=1)
    df["closest_X"] = df[xcols].abs().idxmax(axis=1).str[2:]
    df["max_abs_corr_y"] = df[["y_log_pearson", "y_log_spearman", "y_log_detrended"]].abs().max(axis=1)
    df[["advice", "reason"]] = df.apply(lambda r: pd.Series(_advice(r, o)), axis=1)
    return df.sort_values("max_abs_corr_y", ascending=False).reset_index(drop=True)


def adstock(x, lam):
    out = np.zeros_like(x)
    carry = 0.0
    for i, v in enumerate(x):
        carry = v + lam * carry
        out[i] = carry
    return out * (1 - lam)


class RidgeMMM:
    def __init__(self, M, y, train, years, media, cv_years):
        self.M, self.y, self.tr, self.years, self.media, self.cv_years = M, y, train, years, media, cv_years

    def media_block(self, params):
        cols = []
        for m in self.media:
            lam, half = params[m]
            a = adstock(self.M[m].values.astype(float), lam)
            cols.append(a / (a + half))
        return np.column_stack(cols)

    def other_block(self, cols):
        return self.M[cols].values.astype(float) if cols else np.zeros((len(self.M), 0))

    def fit(self, Xm, Xo, rows, alpha):
        X = np.column_stack([np.ones(rows.sum()), Xm[rows], Xo[rows]])
        p = X.shape[1]
        pen = np.sqrt(alpha) * np.eye(p)[1:]
        A = np.vstack([X, pen])
        b = np.concatenate([self.y[rows], np.zeros(p - 1)])
        lo = np.r_[-np.inf, np.zeros(Xm.shape[1]), np.full(Xo.shape[1], -np.inf)]
        return lsq_linear(A, b, bounds=(lo, np.full(p, np.inf)), lsmr_tol="auto").x

    @staticmethod
    def predict(beta, Xm, Xo):
        return np.column_stack([np.ones(len(Xm)), Xm, Xo]) @ beta

    def cv_rmse(self, Xm, Xo, alpha):
        errs = []
        for yr in self.cv_years:
            trn, tst = self.tr & (self.years < yr), self.tr & (self.years == yr)
            if trn.sum() < 104 or tst.sum() == 0:
                continue
            b = self.fit(Xm, Xo, trn, alpha)
            errs.append(np.sqrt(np.mean((self.predict(b, Xm[tst], Xo[tst]) - self.y[tst]) ** 2)))
        return float(np.mean(errs))


def _control_groups(M, ctrl, tr, o: SelectionOptions):
    groups = {}
    for c in ctrl:
        groups.setdefault(c.split("__")[0], []).append(c)
    cands = dict(groups)
    pca_info = {}
    for g, cs in groups.items():
        num = [c for c in cs if not c.endswith(FLAG_SUFFIXES) and M[c].nunique() > 2]
        if len(num) < o.pca_min_cols:
            continue
        cc = M.loc[tr, num].corr().abs().values
        mean_corr = (cc.sum() - len(num)) / (len(num) * (len(num) - 1))
        if mean_corr < o.pca_min_corr:
            continue
        mu, sd = M.loc[tr, num].mean(), M.loc[tr, num].std(ddof=0).replace(0, 1)
        Z = ((M[num] - mu) / sd).values
        _, s, vt = np.linalg.svd(Z[tr], full_matrices=False)
        k = int(np.searchsorted(np.cumsum(s**2) / np.sum(s**2), o.pca_var) + 1)
        for i in range(k):
            M[f"{g}__pc{i + 1}"] = Z @ vt[i]
        cands[g + " (PCA)"] = [f"{g}__pc{i + 1}" for i in range(k)]
        pca_info[g] = {"n_cols": len(num), "mean_abs_corr": round(float(mean_corr), 3), "n_pc": k}
    return cands, pca_info


def _roi_table(rm, Xm, Xo, b, chan, spend_thb):
    full = np.exp(rm.predict(b, Xm, Xo))
    out = []
    for j, ch in enumerate(chan):
        Xz = Xm.copy()
        Xz[:, j] = 0.0
        contrib = (full - np.exp(rm.predict(b, Xz, Xo)))[rm.tr].sum()
        sp = spend_thb[f"spend_{ch}"].values[rm.tr].sum()
        out.append({"channel": ch, "model_roi": contrib / sp - 1, "spend_train_thb": sp, "contribution_thb": contrib})
    return pd.DataFrame(out)


def select_features(
    model: pd.DataFrame,
    clean: pd.DataFrame,
    relationship: pd.DataFrame | None = None,
    true_roi: dict[str, float] | None = None,
    options: SelectionOptions | None = None,
) -> SelectionResult:
    o = options or SelectionOptions()
    M = _indexed(model)
    C = _indexed(clean).reindex(M.index)
    tr, va = (M["split"] == "train").values, (M["split"] == "valid").values
    media = [c for c in M.columns if c.endswith("_scaled")]
    chan = [c.replace("spend_", "").replace("_scaled", "") for c in media]
    season = [c for c in M.columns if c == "t" or c.startswith("fourier_")]
    spend_thb = C[[f"spend_{c}" for c in chan]]
    vif = np.diag(np.linalg.pinv(M.loc[tr, media].corr().values))
    media_vif = pd.DataFrame({"channel": chan, "vif_train": vif.round(2)})

    ctrl = [c for c in M.columns if c not in ["split", "y_log"] + media + season]
    drop_x = []
    if relationship is not None:
        drop_x = relationship.loc[relationship["advice"] == "DROP_REDUNDANT_WITH_X", "feature"].tolist()
    ctrl = [c for c in ctrl if c not in drop_x and not any(c.startswith(d + "__") for d in drop_x)]
    cands, pca_info = _control_groups(M, ctrl, tr, o)

    rm = RidgeMMM(M, M["y_log"].values, tr, M.index.year.values, media, o.cv_years)
    mp = {m: (0.2, 0.5) for m in media}
    Xs = rm.other_block(season)
    alpha = 1.0
    for _ in range(2):
        alpha = min(o.alphas, key=lambda a: rm.cv_rmse(rm.media_block(mp), Xs, a))
        for m in media:
            mp[m] = min(
                ((lam, h) for lam in o.lambdas for h in o.halves),
                key=lambda lh, m=m: rm.cv_rmse(rm.media_block({**mp, m: lh}), Xs, alpha),
            )
    Xm = rm.media_block(mp)
    log.info("media params %s, alpha %s", mp, alpha)

    chosen_groups, chosen_cols = [], list(season)
    score = rm.cv_rmse(Xm, rm.other_block(chosen_cols), alpha)
    rounds = [{"round": 0, "added": "(base: spend + t + Fourier)", "cv_rmse": score, "n_cols": len(chosen_cols)}]
    remaining = dict(cands)
    while remaining:
        trial = {g: rm.cv_rmse(Xm, rm.other_block(chosen_cols + cs), alpha) for g, cs in remaining.items()}
        g_best = min(trial, key=trial.get)
        gain = (score - trial[g_best]) / score
        if gain < o.min_gain:
            break
        chosen_groups.append(g_best)
        chosen_cols += remaining[g_best]
        score = trial[g_best]
        rounds.append(
            {
                "round": len(rounds),
                "added": g_best,
                "cv_rmse": score,
                "n_cols": len(chosen_cols),
                "gain_pct": round(gain * 100, 2),
            }
        )
        base_g = g_best.replace(" (PCA)", "")
        for k in [base_g, base_g + " (PCA)"]:
            remaining.pop(k, None)
    rounds_df = pd.DataFrame(rounds)
    cv_scores = pd.DataFrame(
        [
            {
                "group": g,
                "cv_rmse_if_added_to_base": rm.cv_rmse(Xm, rm.other_block(list(season) + cs), alpha),
                "n_cols": len(cs),
                "selected": g in chosen_groups,
            }
            for g, cs in cands.items()
        ]
    )
    base_rmse = rounds[0]["cv_rmse"]
    cv_scores["gain_vs_base_pct"] = (base_rmse - cv_scores["cv_rmse_if_added_to_base"]) / base_rmse * 100

    def holdout(cols):
        Xo = rm.other_block(cols)
        b = rm.fit(Xm, Xo, tr, alpha)
        p = rm.predict(b, Xm[va], Xo[va])
        yv = rm.y[va]
        return float(np.sqrt(np.mean((p - yv) ** 2))), float(np.mean(np.abs(np.exp(p) / np.exp(yv) - 1)) * 100), b

    rb, mb, beta_base = holdout(list(season))
    rs, ms, beta = holdout(chosen_cols)
    holdout_df = pd.DataFrame(
        {
            "model": ["base (spend + t + Fourier)", "base + selected groups"],
            "valid_rmse_log": [rb, rs],
            "valid_mape_pct": [mb, ms],
        }
    )

    roi_sel = _roi_table(rm, Xm, rm.other_block(chosen_cols), beta, chan, spend_thb)
    roi_base = _roi_table(rm, Xm, rm.other_block(list(season)), beta_base, chan, spend_thb)
    roi = roi_sel.merge(
        roi_base[["channel", "model_roi"]].rename(columns={"model_roi": "model_roi_base_only"}), on="channel"
    )
    if true_roi:
        roi["true_roi"] = roi["channel"].map(true_roi)
        roi["abs_err_selected"] = (roi["model_roi"] - roi["true_roi"]).abs()
        roi["abs_err_base_only"] = (roi["model_roi_base_only"] - roi["true_roi"]).abs()

    return SelectionResult(
        selected_features=list(media) + chosen_cols,
        chosen_groups=chosen_groups,
        media_params=mp,
        alpha=alpha,
        rounds=rounds_df,
        cv_scores=cv_scores,
        holdout=holdout_df,
        roi_recovery=roi,
        media_vif=media_vif,
        dropped_redundant_with_x=drop_x,
        pca_groups=pca_info,
    )
