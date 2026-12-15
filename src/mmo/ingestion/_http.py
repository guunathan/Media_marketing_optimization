from __future__ import annotations

import time
from importlib import resources

import pandas as pd
import requests

USER_AGENT = "mmo-research-pipeline"


def get(url: str, session=None, timeout: int = 30, **kwargs) -> requests.Response:
    s = session or requests
    headers = {"User-Agent": USER_AGENT, **kwargs.pop("headers", {})}
    r = s.get(url, timeout=timeout, headers=headers, **kwargs)
    r.raise_for_status()
    return r


def pause(seconds: float, sleep=time.sleep) -> None:
    if seconds > 0:
        sleep(seconds)


def read_data_csv(name: str, **kwargs) -> pd.DataFrame:
    with resources.files("mmo.ingestion").joinpath("snapshots", name).open("r", encoding="utf-8") as f:
        return pd.read_csv(f, **kwargs)
