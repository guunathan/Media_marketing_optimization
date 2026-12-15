from __future__ import annotations

import contextlib
import glob
import logging
import os

import pandas as pd

from mmo.config import MissingSecretError, get_secret

log = logging.getLogger(__name__)

DATASETS = {
    "ds1": "orosas/marketing-mix-dataset",
    "ds2": "muyiwawilliams/advertising-dataset",
    "ds3": "yugagrawal95/sample-media-spends-data",
    "ds4": "tohuangjia/advertising-simple-dataset",
    "ds5": "yasserh/advertising-sales-dataset",
    "ds6": "mediaearth/traditional-and-digital-media-impact-on-sales",
    "ds7": "loveall/clicks-conversion-tracking",
}
DATA_EXT = (".csv", ".tsv", ".txt", ".xlsx", ".xls", ".json", ".parquet")


def _credentials_to_env() -> None:
    for name in ("KAGGLE_USERNAME", "KAGGLE_KEY"):
        if not os.environ.get(name):
            with contextlib.suppress(MissingSecretError):
                os.environ[name] = get_secret(name)


def download(handle: str, downloader=None) -> str | None:
    if downloader is None:
        import kagglehub

        _credentials_to_env()
        downloader = kagglehub.dataset_download
    try:
        return downloader(handle)
    except Exception as e:
        log.warning("Kaggle download %s failed: %s: %s", handle, type(e).__name__, e)
        return None


def list_data_files(path: str) -> list[str]:
    files = sorted(f for f in glob.glob(os.path.join(path, "**", "*"), recursive=True) if os.path.isfile(f))
    return [f for f in files if f.lower().endswith(DATA_EXT)]


def read_table(f: str) -> dict[str, pd.DataFrame]:
    low = f.lower()
    name = os.path.basename(f)
    if low.endswith((".xlsx", ".xls")):
        sheets = pd.read_excel(f, sheet_name=None, keep_default_na=False, na_values=[""])
        return {f"{name} [sheet: {s}]": d for s, d in sheets.items()}
    if low.endswith(".json"):
        return {name: pd.read_json(f)}
    if low.endswith(".parquet"):
        return {name: pd.read_parquet(f)}
    sep = "\t" if low.endswith(".tsv") else None
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return {name: pd.read_csv(f, sep=sep, engine="python", encoding=enc, keep_default_na=False, na_values=[""])}
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot read {name}")


def load_dataset(handle: str, downloader=None) -> dict[str, pd.DataFrame] | None:
    path = download(handle, downloader)
    if path is None:
        return None
    tables = {}
    for f in list_data_files(path):
        try:
            tables.update(read_table(f))
        except Exception as e:
            log.warning("cannot read %s: %s", os.path.basename(f), e)
    return tables


def build(datasets: dict[str, str] | None = None, downloader=None) -> dict[str, dict | None]:
    return {var: load_dataset(handle, downloader) for var, handle in (datasets or DATASETS).items()}
