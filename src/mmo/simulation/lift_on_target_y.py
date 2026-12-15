from __future__ import annotations

LX_RELOAD_TABLES = {
    "experiment_design_df",
    "experiment_assignment_df",
    "experiment_unit_daily_df",
    "experiment_results_df",
}


def _lx_quality(r):
    r = r.assign(
        abs_err=(r["incremental_roas"] - r["true_incremental_roas"]).abs(),
        ci_width=r["iroas_ci_high"] - r["iroas_ci_low"],
    )
    return r.groupby(["test_type", "channel"]).agg(
        n=("abs_err", "size"),
        iroas_measured=("incremental_roas", "mean"),
        iroas_true=("true_incremental_roas", "mean"),
        abs_err=("abs_err", "mean"),
        ci_width=("ci_width", "mean"),
        ci_covers_truth=("ci_covers_truth", "mean"),
    )


def build(ns: dict) -> dict:
    LX_REVENUE_BASE_USED = ns["LX_REVENUE_BASE_USED"]
    experiment_results_df = ns.get("experiment_results_df")
    lx_build_experiments = ns["lx_build_experiments"]
    _lx_old = experiment_results_df.copy() if "experiment_results_df" in ns else None
    lx_build_experiments("calibrated")
    if not LX_REVENUE_BASE_USED.startswith("y_calibrated"):
        pass
    else:
        _q_new = _lx_quality(experiment_results_df)
        if _lx_old is not None:
            _q_old = _lx_quality(_lx_old)
            _cmp = _q_new[["n", "iroas_true"]].join(
                _q_old[["iroas_measured", "abs_err", "ci_width"]].add_suffix("_sim_base")
            )
            _cmp = _cmp.join(_q_new[["iroas_measured", "abs_err", "ci_width", "ci_covers_truth"]].add_suffix("_plan_b"))
        else:
            pass
    return {"LX_RELOAD_TABLES": LX_RELOAD_TABLES}
