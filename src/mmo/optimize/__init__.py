from __future__ import annotations

import logging

from mmo.optimize.core import METHODS, OptimizeOptions, Optimizer, OptimizeResult
from mmo.optimize.response import ModelResponse
from mmo.optimize.save import save_optimizer
from mmo.optimize.truth import TruthOptions, build_truth, load_truth_inputs, true_revenue, truth_window

log = logging.getLogger("mmo.optimize")


def prepare_truth(conn, channels, options: TruthOptions | None = None, raw=None, ads=None):
    try:
        if raw is None or ads is None:
            raw, ads = load_truth_inputs(conn)
        truth, why = build_truth(raw, ads, channels, options)
    except Exception as e:
        truth, why = None, f"{type(e).__name__}: {e}"
    if truth is None:
        log.warning("true response curve not usable (%s); champion falls back to model p10 revenue", why)
        return None, {"ok": False, "reason": why}
    check = {
        "ok": True,
        "rev_per_conv": truth["rpc"],
        "weekly_MAPE_vs_staging": truth["check_mape"],
        "true_roi_all_period": truth["roi_all"],
    }
    return truth, check


def optimize(
    d, response: ModelResponse, truth=None, truth_check=None, options: OptimizeOptions | None = None, model_key=None
) -> OptimizeResult:
    opt = Optimizer(response, d.df.index, d.chan, truth=truth, options=options)
    return opt.run(model_key=model_key, truth_check=truth_check)


__all__ = [
    "METHODS",
    "ModelResponse",
    "OptimizeOptions",
    "OptimizeResult",
    "Optimizer",
    "TruthOptions",
    "build_truth",
    "load_truth_inputs",
    "optimize",
    "prepare_truth",
    "save_optimizer",
    "true_revenue",
    "truth_window",
]
