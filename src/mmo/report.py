from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from mmo.warehouse.common import query_df

log = logging.getLogger("mmo.report")

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
MODEL = "#257de0"
TRUTH = "#f47230"
BASELINE = "#a6a6a6"


@dataclass
class ReportData:
    leaderboard: pd.DataFrame
    predictions: pd.DataFrame
    roi: pd.DataFrame
    roi_run: pd.Series | None
    optimizer: pd.DataFrame
    plan: pd.DataFrame
    opt_run: pd.Series | None


def _latest_runs(conn) -> pd.DataFrame:
    runs = query_df(
        conn,
        """select distinct on (model_name, feature_set) run_id, model_name, feature_set, selected_as, rhat_max,
                  converged, budget_eligible, created_at
           from model.training_run order by model_name, feature_set, run_id desc""",
    )
    if not len(runs):
        return runs
    mets = query_df(
        conn,
        "select run_id, split || '_' || metric as k, value from model.metric where run_id = any(%s)",
        (runs["run_id"].tolist(),),
    )
    wide = mets.pivot_table(index="run_id", columns="k", values="value").reset_index()
    return runs.merge(wide, on="run_id", how="left")


def load(conn, run_id: int | None = None, opt_id: int | None = None) -> ReportData:
    runs = _latest_runs(conn)
    if not len(runs):
        raise RuntimeError("schema model has no training runs: run `mmo train --save` first")
    best = runs.sort_values("valid_MAPE_%").drop_duplicates("model_name")
    lb = best.sort_values("test_MAPE_%").reset_index(drop=True)

    def tagged(tag):
        hit = runs[runs["selected_as"].map(lambda v: isinstance(v, list) and tag in v)]
        return hit.sort_values("run_id").iloc[-1] if len(hit) else None

    fc = tagged("best_forecast")
    ids = [int(fc["run_id"])] if fc is not None else []
    pred = query_df(
        conn,
        """select p.run_id, r.model_name, r.feature_set, p.week_start, p.split, p.y_thb, p.pred_thb
           from model.weekly_prediction p join model.training_run r using (run_id)
           where p.run_id = any(%s) order by p.week_start""",
        (ids,),
    )

    roi_run = None
    if run_id is not None:
        roi_run = runs[runs["run_id"] == run_id].iloc[0] if (runs["run_id"] == run_id).any() else None
    if roi_run is None:
        bayes = runs[runs["model_name"].str.startswith("pymc_marketing")]
        roi_run = bayes.sort_values("run_id").iloc[-1] if len(bayes) else tagged("best_budget")
    roi = pd.DataFrame()
    if roi_run is not None:
        roi = query_df(
            conn,
            "select channel, model_roi, roi_p05, roi_p95, true_roi from model.channel_roi where run_id = %s",
            (int(roi_run["run_id"]),),
        )

    opt = query_df(conn, "select * from model.optimizer_run order by opt_id desc")
    if opt_id is not None:
        opt = opt[opt["opt_id"] == opt_id]
    opt_run = opt.iloc[0] if len(opt) else None
    res = plan = pd.DataFrame()
    if opt_run is not None:
        oid = int(opt_run["opt_id"])
        res = query_df(conn, "select * from model.optimizer_result where opt_id = %s", (oid,))
        plan = query_df(
            conn,
            "select channel, budget_thb, current_thb, share from model.budget_allocation "
            "where opt_id = %s and window_name = 'final_plan' order by budget_thb desc",
            (oid,),
        )
    return ReportData(lb, pred, roi, roi_run, res, plan, opt_run)


def _style(ax, grid_axis="x"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, length=0, labelsize=9)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _fig(plt, w, h):
    fig, ax = plt.subplots(figsize=(w, h), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    return fig, ax


def _layout(fig, left, right=0.95):
    h = fig.get_figheight()
    fig.subplots_adjust(left=left, right=right, top=1 - 0.8 / h, bottom=0.62 / h)


def _title(ax, title, subtitle):
    fig = ax.figure
    h = fig.get_figheight()
    x = ax.get_position().x0
    fig.text(x, 1 - 0.22 / h, title, ha="left", va="top", fontsize=12, color=TEXT, fontweight="bold")
    fig.text(x, 1 - 0.47 / h, subtitle, ha="left", va="top", fontsize=9, color=TEXT_2)


def _label(name):
    return name.replace("_", " ")


def plot_leaderboard(plt, lb):
    lb = lb.dropna(subset=["test_MAPE_%"]).sort_values("test_MAPE_%", ascending=False)
    fig, ax = _fig(plt, 7, 0.36 * len(lb) + 1.4)
    colors = [BASELINE if m == "seasonal_naive" else MODEL for m in lb["model_name"]]
    y = np.arange(len(lb))
    ax.barh(y, lb["test_MAPE_%"], color=colors, height=0.6, edgecolor=SURFACE, linewidth=2)
    for yi, v in zip(y, lb["test_MAPE_%"], strict=True):
        ax.text(v, yi, f" {v:.1f}%", va="center", fontsize=8, color=TEXT)
    names = [
        f"{_label(m)} ({f})" if f != "-" else _label(m)
        for m, f in zip(lb["model_name"], lb["feature_set"], strict=True)
    ]
    ax.set_yticks(y, names, color=TEXT)
    ax.set_xlabel("test MAPE (%), lower is better", color=TEXT_2, fontsize=9)
    _style(ax)
    _layout(fig, 0.32, 0.95)
    _title(
        ax, "Forecast error on the test year", "best feature set per model, chosen on validation; grey = seasonal naive"
    )
    return fig


def plot_forecast(plt, pred):
    fig, ax = _fig(plt, 8, 3.4)
    p = pred.copy()
    p["week_start"] = pd.to_datetime(p["week_start"])
    ax.plot(p["week_start"], p["y_thb"] / 1e6, color=TEXT_2, linewidth=2, label="actual")
    name = f"{_label(p['model_name'].iloc[0])} ({p['feature_set'].iloc[0]})"
    ax.plot(p["week_start"], p["pred_thb"] / 1e6, color=MODEL, linewidth=2, label=name)
    t0 = p.loc[p["split"] == "test", "week_start"].min()
    if pd.notna(t0):
        ax.axvline(t0, color=GRID, linewidth=1.5)
        ax.text(t0, ax.get_ylim()[1], " test", va="top", fontsize=8, color=TEXT_2)
    ax.set_ylabel("weekly revenue (M THB)", color=TEXT_2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=TEXT)
    _style(ax, "y")
    _layout(fig, 0.1, 0.97)
    _title(
        ax, "Weekly revenue: actual vs best forecast", "validation and test weeks, model fitted on training weeks only"
    )
    return fig


def plot_roi(plt, roi, run):
    r = roi.sort_values("true_roi").reset_index(drop=True)
    fig, ax = _fig(plt, 7, 0.55 * len(r) + 1.6)
    y = np.arange(len(r))
    has_ci = r["roi_p05"].notna().any()
    if has_ci:
        ax.hlines(y + 0.12, r["roi_p05"], r["roi_p95"], color=MODEL, linewidth=2, alpha=0.45)
    ax.scatter(r["model_roi"], y + 0.12, s=60, color=MODEL, edgecolor=SURFACE, linewidth=2, zorder=3, label="model")
    ax.scatter(
        r["true_roi"],
        y - 0.12,
        s=60,
        color=TRUTH,
        marker="D",
        edgecolor=SURFACE,
        linewidth=2,
        zorder=3,
        label="simulator truth",
    )
    ax.axvline(0, color=GRID, linewidth=1.5)
    ax.set_yticks(y, [_label(c) for c in r["channel"]], color=TEXT)
    ax.set_xlabel(
        "ROI = revenue from ads / spend - 1" + (" (line = 90% interval)" if has_ci else ""), color=TEXT_2, fontsize=9
    )
    ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=TEXT)
    _style(ax)
    _layout(fig, 0.2, 0.96)
    who = f"{_label(run['model_name'])} ({run['feature_set']})" if run is not None else "model"
    _title(ax, "Channel ROI: model vs truth", f"{who}, training weeks")
    return fig


def plot_optimizer(plt, res, run, window="test"):
    d = res[res["window_name"] == window].dropna(subset=["true_lift_pct"]).sort_values("true_lift_pct")
    fig, ax = _fig(plt, 7, 0.36 * len(d) + 1.4)
    y = np.arange(len(d))
    colors = [
        BASELINE if m == "oracle_truth" else (TRUTH if c else MODEL)
        for m, c in zip(d["method"], d["is_champion"], strict=True)
    ]
    ax.barh(y, d["true_lift_pct"], color=colors, height=0.6, edgecolor=SURFACE, linewidth=2)
    for yi, v in zip(y, d["true_lift_pct"], strict=True):
        ax.text(max(v, 0), yi, f" {v:+.1f}%", va="center", ha="left", fontsize=8, color=TEXT)
    names = [
        _label(m) + (" (champion)" if c else " (upper bound)" if m == "oracle_truth" else "")
        for m, c in zip(d["method"], d["is_champion"], strict=True)
    ]
    ax.set_yticks(y, names, color=TEXT)
    ax.axvline(0, color=TEXT_2, linewidth=1)
    ax.set_xlabel("true ad revenue vs current split (%), from the simulator", color=TEXT_2, fontsize=9)
    _style(ax)
    _layout(fig, 0.32, 0.93)
    sub = f"{window} year, champion chosen on {run['select_window']}; simulated data" if run is not None else window
    _title(ax, "Budget allocation methods", sub)
    return fig


def plot_plan(plt, plan):
    p = plan.sort_values("current_thb").reset_index(drop=True)
    fig, ax = _fig(plt, 7, 0.6 * len(p) + 1.6)
    y = np.arange(len(p))
    h = 0.36
    ax.barh(
        y + h / 2,
        p["current_thb"] / 1e6,
        height=h,
        color=BASELINE,
        edgecolor=SURFACE,
        linewidth=2,
        label="current split",
    )
    ax.barh(y - h / 2, p["budget_thb"] / 1e6, height=h, color=MODEL, edgecolor=SURFACE, linewidth=2, label="plan")
    for yi, v in zip(y, p["budget_thb"] / 1e6, strict=True):
        ax.text(v, yi - h / 2, f" {v:,.1f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, [_label(c) for c in p["channel"]], color=TEXT)
    ax.set_xlabel("budget (M THB), same total", color=TEXT_2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=TEXT)
    _style(ax)
    _layout(fig, 0.2, 0.94)
    _title(ax, "Final budget plan", "test year, champion method, whole baht; simulated data")
    return fig


def render(data: ReportData, out: str | Path) -> dict[str, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    figs = {}
    if len(data.leaderboard):
        figs["model_leaderboard"] = plot_leaderboard(plt, data.leaderboard)
    if len(data.predictions):
        figs["forecast"] = plot_forecast(plt, data.predictions)
    if len(data.roi):
        figs["roi_vs_truth"] = plot_roi(plt, data.roi, data.roi_run)
    if len(data.optimizer) and data.optimizer["true_lift_pct"].notna().any():
        figs["optimizer_methods"] = plot_optimizer(plt, data.optimizer, data.opt_run)
    if len(data.plan):
        figs["final_plan"] = plot_plan(plt, data.plan)
    paths = {}
    for name, fig in figs.items():
        paths[name] = out / f"{name}.png"
        fig.savefig(paths[name], facecolor=SURFACE)
        plt.close(fig)
    return paths


def summary_markdown(data: ReportData) -> str:
    lines = ["| Model | Feature set | Valid MAPE | Test MAPE | ROI MAE |", "|---|---|---|---|---|"]
    for _, r in data.leaderboard.iterrows():
        roi = f"{r['train_ROI_MAE']:.2f}" if pd.notna(r.get("train_ROI_MAE")) else ""
        lines.append(
            f"| {r['model_name']} | {r['feature_set']} | {r['valid_MAPE_%']:.1f}% | {r['test_MAPE_%']:.1f}% | {roi} |"
        )
    if len(data.plan):
        lines += ["", "| Channel | Current (THB) | Plan (THB) |", "|---|---|---|"]
        for _, r in data.plan.iterrows():
            lines.append(f"| {r['channel']} | {r['current_thb']:,.0f} | {r['budget_thb']:,.0f} |")
    return "\n".join(lines) + "\n"
