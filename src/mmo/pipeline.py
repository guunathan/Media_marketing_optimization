from __future__ import annotations

import logging
from collections.abc import Iterable

log = logging.getLogger(__name__)


def collect_all(
    sources: Iterable[str] | None = None,
    simulate: bool = True,
    simulation_options=None,
    ns: dict | None = None,
) -> dict:
    from mmo import catalog, ingestion, simulation

    ns = {} if ns is None else ns
    ns.update(ingestion.collect(sources))
    if simulate:
        simulation.run(ns, simulation_options)
    catalog.build(ns)
    cat = ns["data_catalog_df"]
    log.info("catalog: %d tables, %d registered", len(cat), int(cat["registered"].sum()))
    return ns
