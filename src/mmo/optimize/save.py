from __future__ import annotations

import logging

from psycopg.types.json import Jsonb

from mmo.models.save import flag, num, plain_json, signature
from mmo.optimize.core import OptimizeResult

log = logging.getLogger("mmo.optimize")

RESULT_SQL = """insert into model.optimizer_result (opt_id, window_name, method, budget_thb, model_rev_mean,
    model_rev_p10, model_rev_p90, model_lift_thb, model_lift_pct, model_prob_beats_current, true_rev, true_lift_thb,
    true_lift_pct, true_roi, pct_of_oracle_gain, eligible, is_champion, sec)
    values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"""

ALLOC_SQL = """insert into model.budget_allocation (opt_id, window_name, method, channel, budget_thb, share,
    current_thb, change_pct, model_roi_at_plan, true_roi_at_plan) values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"""


def save_optimizer(conn, res: OptimizeResult, run_id: int | None, channels, notes: str | None = None) -> int:
    o = res.options
    fp = res.final_plan
    sig = signature(
        {
            "run": run_id,
            "champion": res.champion,
            "res": res.results.round(6).to_csv(index=False),
            "plan": None if fp is None else fp.round(6).to_csv(index=False),
        }
    )
    plan_b = None
    if fp is not None and (fp["channel"] == "TOTAL").any():
        plan_b = int(fp.loc[fp["channel"] == "TOTAL", "budget_thb"].iloc[0])
    bounds = [float(x) for x in o.bounds_mult] if o.bounds_mult else None
    try:
        with conn.cursor() as c:
            c.execute(
                """insert into model.optimizer_run (opt_signature, run_id, champion, rule_metric, select_window,
                       report_window, plan_window, plan_budget_thb, bounds_mult, truth_check, config, notes)
                   values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                   on conflict (opt_signature) do nothing returning opt_id""",
                (
                    sig,
                    run_id,
                    res.champion,
                    res.rule_metric,
                    o.select_window,
                    o.report_window,
                    o.plan_window,
                    plan_b,
                    bounds,
                    Jsonb(plain_json(res.truth_check)),
                    Jsonb(plain_json(o.config())),
                    notes or None,
                ),
            )
            row = c.fetchone()
            new = row is not None
            if not new:
                c.execute("select opt_id from model.optimizer_run where opt_signature = %s", (sig,))
                row = c.fetchone()
            opt_id = int(row[0])
            c.execute("delete from model.optimizer_result where opt_id = %s", (opt_id,))
            c.execute("delete from model.budget_allocation where opt_id = %s", (opt_id,))
            results, alloc = [], []
            for _, x in res.results.iterrows():
                results.append(
                    (
                        opt_id,
                        x["window"],
                        x["method"],
                        num(x.get("budget_thb")),
                        num(x.get("model_rev_mean")),
                        num(x.get("model_rev_p10")),
                        num(x.get("model_rev_p90")),
                        num(x.get("model_lift_thb")),
                        num(x.get("model_lift_%")),
                        num(x.get("model_prob_beats_current")),
                        num(x.get("true_rev")),
                        num(x.get("true_lift_thb")),
                        num(x.get("true_lift_%")),
                        num(x.get("true_roi")),
                        num(x.get("pct_of_oracle_gain")),
                        flag(x.get("eligible")),
                        bool(x["method"] == res.champion),
                        num(x.get("sec")),
                    )
                )
                for ch in channels:
                    sh = num(x.get(f"share_{ch}"))
                    if sh is not None:
                        b = sh * float(x["budget_thb"])
                        alloc.append((opt_id, x["window"], x["method"], ch, b, sh, None, None, None, None))
            if fp is not None:
                for _, x in fp[fp["channel"] != "TOTAL"].iterrows():
                    alloc.append(
                        (
                            opt_id,
                            "final_plan",
                            res.champion,
                            x["channel"],
                            float(x["budget_thb"]),
                            num(x.get("share_%")) / 100,
                            num(x.get("current_thb")),
                            num(x.get("change_%")),
                            num(x.get("model_roi_at_plan")),
                            num(x.get("true_roi_at_plan")),
                        )
                    )
            c.executemany(RESULT_SQL, results)
            c.executemany(ALLOC_SQL, alloc)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    log.info(
        "optimizer opt_id %s (%s), %s method rows, %s allocation rows",
        opt_id,
        "new" if new else "updated",
        len(results),
        len(alloc),
    )
    return opt_id
