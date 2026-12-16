from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from mmo.models.bayes import DEFAULT_SAMPLER, BayesHybridMMM, HybridNLSMMM, PyMCMarketingMMM
from mmo.models.classic import HGBMMM, Chronos2, ProphetMMM, RidgeLogMMM, SarimaxMMM, SeasonalNaive
from mmo.models.data import ModelData

log = logging.getLogger("mmo.models")

ALL_MODELS = [
    "seasonal_naive",
    "ridge_log_mmm",
    "hybrid_nls_mmm",
    "bayes_hybrid_mmm",
    "pymc_marketing_mmm",
    "sarimax",
    "hgb_mmm",
    "prophet",
    "chronos2",
    "chronos2_cov",
    "hybrid_nls_lift",
    "bayes_hybrid_lift",
    "pymc_marketing_lift",
]
LIGHT_MODELS = ["seasonal_naive", "ridge_log_mmm", "hybrid_nls_mmm", "hybrid_nls_lift", "sarimax", "hgb_mmm"]
BAYES = {"bayes_hybrid_mmm", "bayes_hybrid_lift", "pymc_marketing_mmm", "pymc_marketing_lift"}
LEADERBOARD_COLUMNS = [
    "model",
    "feature_set",
    "n_features",
    "selected",
    "valid_MAPE_%",
    "test_MAPE_%",
    "valid_WAPE_%",
    "test_WAPE_%",
    "valid_RMSE_log",
    "test_RMSE_log",
    "valid_bias_%",
    "test_bias_%",
    "beats_naive_valid",
    "beats_naive_test",
    "ROI_MAE",
    "ROI_x_true_median",
    "ROI_rank_corr",
    "total_ads_contrib_vs_true",
    "rhat_max",
    "divergences",
    "ess_bulk_min",
    "converged",
    "budget_eligible",
    "roi_window",
    "fit_sec",
]


@dataclass
class CompareOptions:
    models: list[str] = field(default_factory=lambda: list(ALL_MODELS))
    focus: tuple[str, str] | None = None
    sampler: dict = field(default_factory=lambda: dict(DEFAULT_SAMPLER))
    focus_sampler: dict = field(
        default_factory=lambda: {"draws": 1000, "tune": 1500, "chains": 4, "target_accept": 0.95}
    )
    refit_for_test: bool = False
    rhat_max: float = 1.05
    div_max_frac: float = 0.01
    contrib_range: tuple[float, float] = (0.5, 2.0)
    max_draws_used: int = 300
    chronos_model: str = "amazon/chronos-2"
    seed: int = 42

    def resolved(self, feature_sets: list[str]):
        models, sets, sampler = list(self.models), list(feature_sets), dict(self.sampler)
        if self.focus:
            sets = [self.focus[1]] if self.focus[1] != "-" else sets[:1]
            models = [m for m in ALL_MODELS if m in ("seasonal_naive", self.focus[0])]
            sampler = dict(self.focus_sampler)
        return models, sets, sampler


@dataclass
class CompareResult:
    leaderboard: pd.DataFrame
    roi: pd.DataFrame
    predictions: pd.DataFrame
    best_forecast: tuple[str, str]
    best_budget: tuple[str, str] | None
    naive_valid_mape: float
    naive_test_mape: float
    models: dict
    errors: dict
    lift_audit: pd.DataFrame
    lift_channel: pd.DataFrame
    sampler: dict
    options: CompareOptions

    def selection(self, build_id=None) -> dict:
        o = self.options
        return {
            "build_id": build_id,
            "locked_before_test": True,
            "best_forecast": list(self.best_forecast),
            "best_budget": list(self.best_budget) if self.best_budget else None,
            "contrib_range": list(o.contrib_range),
            "rhat_max": o.rhat_max,
            "div_max_frac": o.div_max_frac,
            "focus": list(o.focus) if o.focus else None,
            "pymc": self.sampler,
            "naive_valid_mape": self.naive_valid_mape,
            "refit_for_test": o.refit_for_test,
            "errors": {f"{k[0]}|{k[1]}": v for k, v in self.errors.items()},
        }


class _Runner:
    def __init__(self, d: ModelData, o: CompareOptions, sampler: dict):
        self.d, self.o, self.sampler = d, o, sampler
        self.models, self.rows, self.preds, self.rois, self.errors = {}, [], {}, [], {}

    def run(self, key, build):
        d, o = self.d, self.o
        t0 = time.time()
        try:
            model = build().tune(d.tr, d.va)
            pv = np.asarray(model.predict(d.va), dtype=float)
            if not np.isfinite(pv).all():
                raise ValueError("NaN/inf in validation predictions")
            roi_rows = d.va if isinstance(model, Chronos2) else d.tr
            roi, contrib = model.roi(roi_rows) if model.has_roi else (None, None)
            row = {
                "model": key[0],
                "feature_set": key[1],
                "n_features": len(d.feature_sets.get(key[1], [])),
                **{f"valid_{k}": v for k, v in d.metrics(d.va, pv).items()},
                **d.roi_scores(roi, contrib, roi_rows),
                "roi_window": "valid" if roi_rows is d.va else "train",
                "fit_sec": round(time.time() - t0, 1),
            }
            if key[0] in BAYES:
                inf = model.info() if hasattr(model, "info") else {}
                rh, dv = float(inf.get("rhat_max", np.nan)), float(inf.get("divergences", np.nan))
                n_draw = self.sampler["chains"] * self.sampler["draws"]
                ok = bool(np.isfinite(rh) and rh <= o.rhat_max and 0 <= dv <= o.div_max_frac * n_draw)
                row.update(
                    {
                        "rhat_max": rh,
                        "divergences": dv,
                        "ess_bulk_min": inf.get("ess_bulk_min", np.nan),
                        "converged": ok,
                    }
                )
            else:
                row.update({"rhat_max": np.nan, "divergences": np.nan, "ess_bulk_min": np.nan, "converged": True})
            self.models[key] = model
            self.preds[key] = {"valid": pv}
            self.rows.append(row)
            if roi:
                ivl = model.roi_interval() if hasattr(model, "roi_interval") else {}
                for ch in d.chan:
                    lo, hi = ivl.get(ch, (np.nan, np.nan))
                    self.rois.append(
                        {
                            "model": key[0],
                            "feature_set": key[1],
                            "channel": ch,
                            "model_roi": roi.get(ch),
                            "model_roi_p05": lo,
                            "model_roi_p95": hi,
                            "true_roi": d.true_roi.get(ch, np.nan),
                            "contribution_thb": contrib.get(ch),
                            "spend_thb": float(d.spend_thb[ch].values[roi_rows].sum()),
                            "roi_window": row["roi_window"],
                        }
                    )
            log.info("ok %s %s valid MAPE %.2f%% (%.1f s)", key[0], key[1], row["valid_MAPE_%"], row["fit_sec"])
        except Exception as e:
            self.errors[key] = f"{type(e).__name__}: {e}"
            log.warning("skip %s %s: %s: %s", key[0], key[1], type(e).__name__, str(e)[:300])


def _run_all(d: ModelData, o: CompareOptions, models, sets, sampler) -> _Runner:
    r = _Runner(d, o, sampler)
    on = set(models)
    kw = {"sampler": sampler, "seed": o.seed}
    feature_sets = {k: v for k, v in d.all_feature_sets.items() if k in sets}
    first = list(feature_sets)[0] if feature_sets else None
    for fs, feats in feature_sets.items():
        if "seasonal_naive" in on and fs == first:
            r.run(("seasonal_naive", "-"), lambda feats=feats: SeasonalNaive(d, feats))
        if "ridge_log_mmm" in on:
            r.run(("ridge_log_mmm", fs), lambda feats=feats: RidgeLogMMM(d, feats))
        ridge = r.models.get(("ridge_log_mmm", fs))
        mp = ridge.mp if ridge is not None else {m: (0.3, 0.5) for m in d.media}
        if "hybrid_nls_mmm" in on:
            r.run(("hybrid_nls_mmm", fs), lambda feats=feats: HybridNLSMMM(d, feats))
        if "sarimax" in on:
            r.run(("sarimax", fs), lambda feats=feats, mp=mp: SarimaxMMM(d, feats, mp))
        if "hgb_mmm" in on:
            r.run(("hgb_mmm", fs), lambda feats=feats, mp=mp: HGBMMM(d, feats, mp, seed=o.seed))
        if "prophet" in on:
            r.run(("prophet", fs), lambda feats=feats, mp=mp: ProphetMMM(d, feats, mp))
        if "bayes_hybrid_mmm" in on:
            r.run(
                ("bayes_hybrid_mmm", fs),
                lambda feats=feats: BayesHybridMMM(d, feats, max_draws_used=o.max_draws_used, **kw),
            )
        if "pymc_marketing_mmm" in on:
            r.run(("pymc_marketing_mmm", fs), lambda feats=feats: PyMCMarketingMMM(d, feats, **kw))
        if d.lift_all:
            if "hybrid_nls_lift" in on:
                r.run(("hybrid_nls_lift", fs), lambda feats=feats: HybridNLSMMM(d, feats, use_lift=True))
            if "bayes_hybrid_lift" in on:
                r.run(
                    ("bayes_hybrid_lift", fs),
                    lambda feats=feats: BayesHybridMMM(d, feats, use_lift=True, max_draws_used=o.max_draws_used, **kw),
                )
            if "pymc_marketing_lift" in on:
                r.run(("pymc_marketing_lift", fs), lambda feats=feats: PyMCMarketingMMM(d, feats, use_lift=True, **kw))
        if "chronos2" in on and fs == first:
            r.run(("chronos2", "-"), lambda feats=feats: Chronos2(d, feats, model_name=o.chronos_model))
        if "chronos2_cov" in on:
            r.run(
                ("chronos2_cov", fs),
                lambda feats=feats, mp=mp: Chronos2(d, feats, mp, with_cov=True, model_name=o.chronos_model),
            )
    return r


def select_models(lb: pd.DataFrame, models: dict, o: CompareOptions):
    naive = lb.loc[lb["model"] == "seasonal_naive", "valid_MAPE_%"]
    naive_mape = float(naive.iloc[0]) if len(naive) else np.nan
    lb["beats_naive_valid"] = lb["valid_MAPE_%"] < naive_mape if np.isfinite(naive_mape) else np.nan
    best_forecast = tuple(lb.sort_values("valid_MAPE_%").iloc[0][["model", "feature_set"]])
    roi_models = {k[0] for k, m in models.items() if m.has_roi}
    for c in ("ROI_MAE", "total_ads_contrib_vs_true"):
        if c not in lb.columns:
            lb[c] = np.nan
    if "converged" not in lb.columns:
        lb["converged"] = True
    lo, hi = o.contrib_range
    lb["has_roi"] = lb["model"].isin(roi_models) & lb["ROI_MAE"].notna()
    lb["contrib_ok"] = lb["total_ads_contrib_vs_true"].between(lo, hi)
    lb["budget_eligible"] = lb["has_roi"] & (lb["beats_naive_valid"]) & lb["contrib_ok"] & (lb["converged"])  # noqa: E712
    cand = lb[lb["budget_eligible"]].copy()
    best_budget = None
    if len(cand):
        cand["score"] = cand["valid_MAPE_%"].rank() + cand["ROI_MAE"].rank()
        cand = cand.sort_values(["score", "valid_MAPE_%", "ROI_MAE"])
        best_budget = tuple(cand.iloc[0][["model", "feature_set"]])
        lb["budget_score"] = lb.index.map(cand["score"].to_dict())
    else:
        log.warning("no model passes the budget rule (beats naive, ads total within %s-%sx truth, converged)", lo, hi)
    return lb, naive_mape, best_forecast, best_budget


def _test_scores(d: ModelData, r: _Runner, o: CompareOptions, lb, best_forecast, best_budget):
    trva = d.tr | d.va
    rows = []
    for key, model in r.models.items():
        try:
            if o.refit_for_test and not isinstance(model, (SeasonalNaive, Chronos2, SarimaxMMM)):
                model.fit(trva)
            p = np.asarray(model.predict(d.te), dtype=float)
            r.preds[key]["test"] = p
            rows.append(
                {"model": key[0], "feature_set": key[1], **{f"test_{k}": v for k, v in d.metrics(d.te, p).items()}}
            )
        except Exception as e:
            log.warning("test failed %s: %s: %s", key, type(e).__name__, str(e)[:200])
    lb = lb.merge(pd.DataFrame(rows), on=["model", "feature_set"], how="left")
    naive = lb.loc[lb["model"] == "seasonal_naive", "test_MAPE_%"]
    naive_test = float(naive.iloc[0]) if len(naive) else np.nan
    lb["beats_naive_test"] = lb["test_MAPE_%"] < naive_test
    lb["selected"] = ""
    for tag, key in (("best_forecast", best_forecast), ("best_budget", best_budget)):
        if key is None:
            continue
        sel = (lb["model"] == key[0]) & (lb["feature_set"] == key[1])
        lb.loc[sel, "selected"] = (lb.loc[sel, "selected"] + " " + tag).str.strip()
    return lb, naive_test


def _predictions(d: ModelData, preds) -> pd.DataFrame:
    out = pd.DataFrame({"week_start": d.df.index, "split": d.split, "y_thb": d.y_thb})
    for key, p in preds.items():
        col = np.full(d.n, np.nan)
        col[d.va] = p["valid"]
        if "test" in p:
            col[d.te] = p["test"]
        out[f"{key[0]}|{key[1]}"] = np.exp(col)
    return out


def _diagnosis(r):
    if "z_measured_vs_true" in r and abs(r["z_measured_vs_true"]) > 2:
        return "lift test itself is off from the truth, so the model is pulled the wrong way"
    if "z_model_vs_measured" in r and abs(r["z_model_vs_measured"]) > 2:
        return "model does not follow the lift tests (too little weight, or conflicts with weekly data)"
    if (
        {"model_roas_all_period", "true_roas_all_period"} <= set(r.index)
        and np.isfinite(r["model_roas_all_period"])
        and abs(np.log(max(r["model_roas_all_period"], 1e-6) / max(r["true_roas_all_period"], 1e-6))) > np.log(1.5)
    ):
        return "matches during tests, but full-period ROAS is more than 1.5x off: saturation/adstock outside tests"
    return "consistent"


def lift_audit(d: ModelData, models, roi_df, best_budget, focus):
    if not d.lift_all:
        return pd.DataFrame(), pd.DataFrame()
    tr_ids = {e["experiment_id"] for e in d.lift_tests(d.tr)}
    a = pd.DataFrame(
        [
            {
                "experiment_id": e["experiment_id"],
                "channel": e["channel"],
                "test_end": e["test_end"],
                "used_in_fit": e["experiment_id"] in tr_ids,
                "measured_iroas": e["iroas"],
                "se": e["se"],
                "spend_thb": e["spend_thb"],
            }
            for e in d.lift_all
        ]
    )
    if d.experiments is not None and "test_type" in d.experiments.columns:
        a = a.merge(d.experiments[["experiment_id", "test_type"]], on="experiment_id", how="left")
    if d.experiment_truth is not None:
        a = a.merge(d.experiment_truth, on="experiment_id", how="left")
        a["meas_minus_true"] = a["measured_iroas"] - a["true_incremental_roas"]
        a["ci_covers_true"] = (a["meas_minus_true"] / a["se"]).abs() <= 1.96
    cands = [tuple(focus)] if focus else []
    cands += [best_budget] if best_budget else []
    cands += [k for k in models if k[0] == "pymc_marketing_lift"]
    ak = next((k for k in cands if k in models and hasattr(models[k], "lift_implied")), None)
    if ak is not None:
        imp = models[ak].lift_implied()
        if len(imp):
            a = a.merge(imp, on="experiment_id", how="left")
            a["model_minus_meas"] = a["model_iroas"] - a["measured_iroas"]
    u = a[a["used_in_fit"]]
    if not len(u):
        return a, pd.DataFrame()
    agg = {
        "n_tests": ("experiment_id", "count"),
        "measured_iroas": ("measured_iroas", "mean"),
        "se_of_mean": ("se", lambda x: float(np.sqrt((x**2).sum())) / len(x)),
    }
    if "true_incremental_roas" in u:
        agg.update(
            {
                "true_iroas": ("true_incremental_roas", "mean"),
                "ci_cover_rate": ("ci_covers_true", "mean"),
                "true_roas_all_period": ("true_roas_all_period", "first"),
            }
        )
    if "model_iroas" in u:
        agg["model_iroas"] = ("model_iroas", "mean")
    c = u.groupby("channel").agg(**agg)
    if ak is not None and len(roi_df):
        rr = roi_df[(roi_df["model"] == ak[0]) & (roi_df["feature_set"] == ak[1])].set_index("channel")
        c["model_roas_all_period"] = rr["model_roi"].reindex(c.index) + 1
    if "true_iroas" in c:
        c["z_measured_vs_true"] = (c["measured_iroas"] - c["true_iroas"]) / c["se_of_mean"]
    if "model_iroas" in c:
        c["z_model_vs_measured"] = (c["model_iroas"] - c["measured_iroas"]) / c["se_of_mean"]
    c["diagnosis"] = c.apply(_diagnosis, axis=1)
    return a, c.reset_index()


def compare(d: ModelData, options: CompareOptions | None = None) -> CompareResult:
    o = options or CompareOptions()
    models, sets, sampler = o.resolved(list(d.feature_sets))
    r = _run_all(d, o, models, sets, sampler)
    if not r.rows:
        raise RuntimeError(f"no model ran: {r.errors}")
    lb, naive_valid, best_forecast, best_budget = select_models(pd.DataFrame(r.rows), r.models, o)
    lb, naive_test = _test_scores(d, r, o, lb, best_forecast, best_budget)
    roi = pd.DataFrame(r.rois)
    if len(roi):
        roi["abs_err"] = (roi["model_roi"] - roi["true_roi"]).abs()
        roi["roas_ratio"] = (roi["model_roi"] + 1) / (roi["true_roi"] + 1)
    audit, channel = lift_audit(d, r.models, roi, best_budget, o.focus)
    return CompareResult(
        leaderboard=lb,
        roi=roi,
        predictions=_predictions(d, r.preds),
        best_forecast=best_forecast,
        best_budget=best_budget,
        naive_valid_mape=naive_valid,
        naive_test_mape=naive_test,
        models=r.models,
        errors=r.errors,
        lift_audit=audit,
        lift_channel=channel,
        sampler=sampler,
        options=o,
    )
