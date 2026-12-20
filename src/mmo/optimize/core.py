from __future__ import annotations

import logging
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize

from mmo.optimize.response import ModelResponse
from mmo.optimize.truth import true_revenue, truth_window

log = logging.getLogger("mmo.optimize")

METHODS = [
    "current_split",
    "equal_split",
    "roas_weighted",
    "greedy_marginal",
    "slsqp_mean",
    "de_mean",
    "mean_minus_sd",
    "cvar10",
    "posterior_bagging",
    "pymc_marketing_opt",
]


@dataclass
class OptimizeOptions:
    select_window: str = "valid"
    report_window: str = "test"
    plan_window: str = "test"
    budget_thb: float | None = None
    bounds_mult: tuple[float, float] | None = (0.0, 3.0)
    draws: int = 300
    risk_lambda: float = 1.0
    cvar_q: float = 0.10
    bag_draws: int = 60
    greedy_steps: int = 400
    de: dict = field(default_factory=lambda: {"maxiter": 150, "popsize": 20, "tol": 1e-8, "seed": 42})
    tail_weeks: int = 8
    tie_tol: float = 0.001
    simplicity_order: list[str] = field(
        default_factory=lambda: [
            "current_split",
            "equal_split",
            "roas_weighted",
            "greedy_marginal",
            "slsqp_mean",
            "mean_minus_sd",
            "posterior_bagging",
            "pymc_marketing_opt",
            "de_mean",
            "cvar10",
        ]
    )
    methods: list[str] | None = None

    def config(self) -> dict:
        return {
            "BO_DRAWS": self.draws,
            "BO_RISK_LAMBDA": self.risk_lambda,
            "BO_CVAR_Q": self.cvar_q,
            "BO_BAG_DRAWS": self.bag_draws,
            "BO_GREEDY_STEPS": self.greedy_steps,
            "BO_DE": self.de,
            "BO_TAIL_WEEKS": self.tail_weeks,
            "BO_TIE_TOL": self.tie_tol,
            "BO_SIMPLICITY_ORDER": self.simplicity_order,
            "BO_BUDGET_THB": self.budget_thb,
        }


@dataclass
class OptimizeResult:
    results: pd.DataFrame
    champion: str
    rule_metric: str
    final_plan: pd.DataFrame
    plan_budget_thb: int
    truth_check: dict
    model_key: tuple[str, str] | None
    model_roi_train: dict
    runs: dict
    options: OptimizeOptions

    def selection(self) -> dict:
        o = self.options
        return {
            "model": list(self.model_key) if self.model_key else None,
            "champion": self.champion,
            "rule_metric": self.rule_metric,
            "select_window": o.select_window,
            "report_window": o.report_window,
            "plan_window": o.plan_window,
            "budget_thb": self.plan_budget_thb,
            "truth_check": dict(self.truth_check),
        }


def project(b, lo, hi, B):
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


def slsqp(f, g, x0s, lo, hi, B):
    best = None
    cons = [{"type": "eq", "fun": lambda x: x.sum() - 1.0, "jac": lambda x: np.ones_like(x)}]
    for x0 in x0s:
        x0 = project(x0, lo, hi, B)
        sc = max(abs(f(x0)), 1e-9)
        r = minimize(
            lambda x, sc=sc: -f(x * B) / sc,
            x0 / B,
            jac=(lambda x, sc=sc: -g(x * B) * B / sc) if g else None,
            method="SLSQP",
            bounds=list(zip(lo / B, hi / B, strict=True)),
            constraints=cons,
            options={"maxiter": 500, "ftol": 1e-10},
        )
        x = project(r.x * B, lo, hi, B)
        v = f(x)
        if best is None or v > best[1]:
            best = (x, v)
    return best[0]


def de(f, lo, hi, B, cfg):
    span = np.maximum(hi - lo, 1e-9)

    def obj(z):
        return -f(project(lo + z * span, lo, hi, B))

    r = differential_evolution(
        obj,
        [(0.0, 1.0)] * len(lo),
        polish=False,
        maxiter=cfg["maxiter"],
        popsize=cfg["popsize"],
        tol=cfg["tol"],
        seed=cfg["seed"],
        init="sobol",
    )
    x = project(lo + r.x * span, lo, hi, B)
    return slsqp(f, None, [x], lo, hi, B)


def starts(base, lo, hi, B, n=6):
    rng = np.random.default_rng(7)
    C = len(base)
    xs = [base * B / base.sum(), np.full(C, B / C)]
    xs += [rng.dirichlet(np.ones(C)) * B for _ in range(n)]
    return [project(x, lo, hi, B) for x in xs]


class Optimizer:
    def __init__(self, resp: ModelResponse, weeks, channels, truth=None, options: OptimizeOptions | None = None):
        self.r = resp
        self.weeks = weeks
        self.ch = list(channels)
        self.C = len(self.ch)
        self.truth = truth
        self.o = options or OptimizeOptions()

    def rows(self, win):
        r = self.r.split == win
        if not r.any():
            raise ValueError(f"no weeks with split = {win}")
        return np.where(r)[0]

    def truth_window(self, rows):
        return truth_window(self.truth, self.weeks, rows, self.o.tail_weeks) if self.truth is not None else None

    def true_revenue(self, b, tw):
        return true_revenue(self.truth, b, tw)

    def bounds(self, base, B):
        if self.o.bounds_mult is None:
            lo, hi = np.zeros(self.C), np.full(self.C, B)
        else:
            lo, hi = self.o.bounds_mult[0] * base, np.minimum(self.o.bounds_mult[1] * base, B)
        if lo.sum() > B or hi.sum() < B:
            log.warning("per-channel bounds conflict with the total budget, widening to 0..budget")
            lo, hi = np.zeros(self.C), np.full(self.C, B)
        return lo, hi

    def pymc_opt(self, rows, B, lo, hi):
        mmm = self.r.mmm
        n = len(rows)
        start, end = self.weeks[rows[0]], self.weeks[rows[-1]]
        if hasattr(mmm, "budget_optimizer"):
            opt = mmm.budget_optimizer(start_date=start, end_date=end)
            bounds = {c: (lo_ / n, hi_ / n) for c, lo_, hi_ in zip(self.r.chcols, lo, hi, strict=True)}
            res = opt.allocate_budget(total_budget=B / n, budget_bounds=bounds)
        else:
            from pymc_marketing.mmm.multidimensional import MultiDimensionalBudgetOptimizerWrapper

            res = MultiDimensionalBudgetOptimizerWrapper(
                model=mmm, start_date=str(start.date()), end_date=str(end.date())
            ).optimize_budget(budget=B / n, budget_bounds=None)
        bud = res[0] if isinstance(res, tuple) else getattr(res, "budgets", res)
        other = [d for d in bud.dims if d != "channel"]
        bud = (bud.sum(other) if other else bud).sel(channel=self.r.chcols).values.astype(float)
        return bud / bud.sum() * B

    def run_methods(self, rows, B=None, methods=None):
        o, r = self.o, self.r
        mw = r.window(rows, o.tail_weeks)
        base = mw["spend_win"].copy()
        B = float(base.sum() if B is None else B)
        lo, hi = self.bounds(base, B)
        plans, secs, errs = {}, {}, {}
        q = max(1, int(round(o.cvar_q * len(r.pick))))

        def mean_f(b):
            return float(r.draws(b, mw).mean())

        def mean_g(b):
            return r.grad(b, mw)

        def mean_sd(b):
            x = r.draws(b, mw)
            return float(x.mean() - o.risk_lambda * x.std())

        def cvar(b):
            return float(np.sort(r.draws(b, mw))[:q].mean())

        def greedy():
            b = lo.copy()
            step = (B - lo.sum()) / o.greedy_steps
            for _ in range(o.greedy_steps):
                g = mean_g(b)
                g = np.where(b + step <= hi + 1e-6, g, -np.inf)
                b[int(np.argmax(g))] += step
            return b

        def roas_weighted():
            roas = np.maximum(np.array(r.roi_train) + 1, 0)
            return base * roas if (base * roas).sum() > 0 else base

        def bagging():
            rng = np.random.default_rng(11)
            idx = rng.choice(len(r.pick), size=min(o.bag_draws, len(r.pick)), replace=False)
            out = []
            for i in idx:

                def f1(b, i=i):
                    return float(r.draws(b, mw, idx=[i])[0])

                def g1(b, i=i):
                    return r.grad(b, mw, idx=[i])

                out.append(slsqp(f1, g1, starts(base, lo, hi, B, n=1), lo, hi, B))
            return np.mean(out, axis=0)

        def oracle():
            tw = self.truth_window(rows)

            def ft(b):
                return self.true_revenue(b, tw)

            corners = [project(np.eye(self.C)[j] * B, lo, hi, B) for j in range(self.C)]
            x0s = starts(base, lo, hi, B) + corners + list(plans.values())
            cands = [slsqp(ft, None, x0s, lo, hi, B), de(ft, lo, hi, B, o.de)]
            return max(cands, key=ft)

        todo = {
            "current_split": lambda: base * B / base.sum(),
            "equal_split": lambda: np.full(self.C, B / self.C),
            "roas_weighted": roas_weighted,
            "greedy_marginal": greedy,
            "slsqp_mean": lambda: slsqp(mean_f, mean_g, starts(base, lo, hi, B), lo, hi, B),
            "de_mean": lambda: de(mean_f, lo, hi, B, o.de),
            "mean_minus_sd": lambda: slsqp(mean_sd, None, starts(base, lo, hi, B), lo, hi, B),
            "cvar10": lambda: de(cvar, lo, hi, B, o.de),
            "posterior_bagging": bagging,
            "pymc_marketing_opt": lambda: self.pymc_opt(rows, B, lo, hi),
        }
        if self.truth is not None:
            todo["oracle_truth"] = oracle
        if methods is None and o.methods:
            methods = set(o.methods) | {"oracle_truth"}
        for name, fn in todo.items():
            if methods and name not in methods:
                continue
            t0 = time.time()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    plans[name] = project(fn(), lo, hi, B)
            except Exception as e:
                errs[name] = f"{type(e).__name__}: {str(e)[:200]}"
                log.warning("skipped %s: %s", name, errs[name])
            secs[name] = round(time.time() - t0, 1)
        return {"plans": plans, "secs": secs, "errs": errs, "mw": mw, "base": base, "B": B, "lo": lo, "hi": hi}

    def score(self, run, window):
        r = self.r
        mw, base, B = run["mw"], run["base"], run["B"]
        cur = base * B / base.sum()
        r_cur = r.draws(cur, mw)
        tw = self.truth_window(mw["rows"])
        t_cur = self.true_revenue(cur, tw) if tw else np.nan
        t_or = self.true_revenue(run["plans"]["oracle_truth"], tw) if tw and "oracle_truth" in run["plans"] else np.nan
        rows = []
        for name, b in run["plans"].items():
            x = r.draws(b, mw)
            t = self.true_revenue(b, tw) if tw else np.nan
            gain_ok = tw and np.isfinite(t_or) and t_or - t_cur > 1e-6
            rows.append(
                {
                    "window": window,
                    "method": name,
                    "budget_thb": B,
                    **{f"share_{c}": b[j] / B for j, c in enumerate(self.ch)},
                    "model_rev_mean": x.mean(),
                    "model_rev_p10": np.percentile(x, 10),
                    "model_rev_p90": np.percentile(x, 90),
                    "model_lift_thb": x.mean() - r_cur.mean(),
                    "model_lift_%": (x.mean() / r_cur.mean() - 1) * 100,
                    "model_prob_beats_current": float((x > r_cur).mean()),
                    "true_rev": t,
                    "true_lift_thb": t - t_cur,
                    "true_lift_%": (t / t_cur - 1) * 100 if tw else np.nan,
                    "true_roi": t / B - 1 if tw else np.nan,
                    "pct_of_oracle_gain": ((t - t_cur) / (t_or - t_cur) * 100) if gain_ok else np.nan,
                    "eligible": name != "oracle_truth",
                    "sec": run["secs"].get(name),
                }
            )
        return pd.DataFrame(rows)

    def pick_champion(self, df):
        d = df[df["eligible"]].copy()
        col = "true_rev" if self.truth is not None and d["true_rev"].notna().all() else "model_rev_p10"
        top = d[col].max()
        tie = d[d[col] >= top - self.o.tie_tol * abs(top)].copy()
        tie["order"] = tie["method"].map({m: i for i, m in enumerate(self.o.simplicity_order)}).fillna(99)
        return tie.sort_values(["order", col], ascending=[True, False]).iloc[0]["method"], col

    def channel_roi(self, b, f):
        tot = f(b)
        out = []
        for j in range(self.C):
            z = b.copy()
            z[j] = 0.0
            out.append((tot - f(z)) / b[j] - 1 if b[j] > 0 else np.nan)
        return out

    def final_plan(self, runs, champion):
        o, r = self.o, self.r
        rows = self.rows(o.plan_window)
        if o.plan_window in runs and o.budget_thb is None:
            fin = runs[o.plan_window]
        else:
            fin = self.run_methods(rows, B=o.budget_thb, methods={champion, "current_split", "oracle_truth"})
        b = fin["plans"][champion].copy()
        B = int(round(fin["B"]))
        b[b < 1e-6 * B] = 0.0
        thb = np.floor(b).astype(np.int64)
        rem = B - thb.sum()
        thb[np.argsort(-(b - np.floor(b)))[: max(0, int(rem))]] += 1
        cur = fin["base"] * fin["B"] / fin["base"].sum()
        mw = fin["mw"]
        tw = self.truth_window(rows)
        plan = pd.DataFrame(
            {
                "channel": self.ch,
                "budget_thb": thb,
                "share_%": thb / B * 100,
                "current_thb": np.round(cur).astype(np.int64),
                "change_%": (thb / np.maximum(cur, 1e-9) - 1) * 100,
                "model_roi_at_plan": self.channel_roi(thb.astype(float), lambda x: float(r.draws(x, mw).mean())),
                "true_roi_at_plan": self.channel_roi(thb.astype(float), lambda x: self.true_revenue(x, tw))
                if tw
                else np.nan,
            }
        )
        total = {
            "channel": "TOTAL",
            "budget_thb": int(thb.sum()),
            "share_%": 100.0,
            "current_thb": int(np.round(cur).sum()),
            "change_%": 0.0,
        }
        plan = pd.concat([plan, pd.DataFrame([total])], ignore_index=True)
        rm, rc = r.draws(thb.astype(float), mw), r.draws(cur, mw)
        summary = {
            "model_rev_plan": float(rm.mean()),
            "model_rev_current": float(rc.mean()),
            "model_prob_beats_current": float(np.mean(rm > rc)),
        }
        if tw:
            summary["true_rev_plan"] = self.true_revenue(thb.astype(float), tw)
            summary["true_rev_current"] = self.true_revenue(cur, tw)
        return plan, B, summary

    def run(self, model_key=None, truth_check=None) -> OptimizeResult:
        o = self.o
        runs, tabs = {}, []
        for w in dict.fromkeys([o.select_window, o.report_window]):
            rows = self.rows(w)
            log.info(
                "optimising %s: %s to %s (%s weeks)",
                w,
                self.weeks[rows[0]].date(),
                self.weeks[rows[-1]].date(),
                len(rows),
            )
            runs[w] = self.run_methods(rows)
            tabs.append(self.score(runs[w], w))
        res = pd.concat(tabs, ignore_index=True)
        champion, col = self.pick_champion(res[res["window"] == o.select_window])
        plan, B, summary = self.final_plan(runs, champion)
        self.plan_summary = summary
        return OptimizeResult(
            results=res,
            champion=champion,
            rule_metric=col,
            final_plan=plan,
            plan_budget_thb=B,
            truth_check=truth_check or {"ok": False, "reason": "no truth"},
            model_key=model_key,
            model_roi_train=dict(zip(self.ch, self.r.roi_train, strict=True)),
            runs=runs,
            options=o,
        )
