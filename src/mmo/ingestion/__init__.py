from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from importlib import import_module

log = logging.getLogger(__name__)

SOURCES: dict[str, str] = {
    "holidays": "holidays_th:build",
    "weather": "weather:build",
    "festival": "festival:build",
    "school_terms": "school_terms:build",
    "payday": "payday:build",
    "population": "population:build",
    "branded_search": "wikipedia:branded_search",
    "competitor_interest": "wikipedia:competitor_interest",
    "fuel_price": "fuel_price:build",
    "pm25": "pm25:build",
    "general_interest": "wikipedia:general_interest",
    "event_flags": "event_flags:build",
    "kaggle": "kaggle:build",
}


def builder(name: str) -> Callable[..., dict]:
    module, func = SOURCES[name].split(":")
    return getattr(import_module(f"{__name__}.{module}"), func)


def collect(names: Iterable[str] | None = None) -> dict:
    out = {}
    for name in names or SOURCES:
        log.info("collect %s", name)
        out.update(builder(name)())
    return out
