from __future__ import annotations

import logging
from importlib import import_module

log = logging.getLogger(__name__)

STEPS = [
    "campaign_launch",
    "ad_accounts",
    "campaign_settings",
    "campaign_budget",
    "clicks_cpc",
    "budget_plan",
    "cost_metrics",
    "vat_fees",
    "reach_frequency",
    "viewability",
    "click_types",
    "engagement",
    "funnel",
    "conversion_value",
    "orders",
    "profit",
    "sales_mix",
    "promotions",
    "owned_media",
    "competitor_promo",
    "lift_experiments",
    "config_check",
    "target_y",
    "lift_on_target_y",
]


def run(ns: dict | None = None, options=None, steps: list[str] | None = None) -> dict:
    from mmo.simulation import simulator

    ns = {} if ns is None else ns
    if "result" not in ns:
        ns.update(simulator.run(options))
    for name in steps or STEPS:
        log.info("simulation step %s", name)
        ns.update(import_module(f"{__name__}.{name}").build(ns))
    return ns
