from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import platform
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from psycopg.types.json import Jsonb
from psycopg.types.range import Range

from mmo import storage
from mmo.models.compare import BAYES, CompareResult
from mmo.models.data import ModelData

log = logging.getLogger("mmo.models")

METRIC_COLS = ("MAPE_%", "WAPE_%", "RMSE_log", "bias_%")
ROI_METRIC_COLS = ("ROI_MAE", "ROI_x_true_median", "ROI_rank_corr", "total_ads_contrib_vs_true")


@dataclass
class SaveOptions:
    run_group: str | None = None
    notebook_url: str | None = None
    notes: str | None = None
    save_predictions: bool = True
    bucket: str = "model-files"
    max_file_mb: float = 48
    local_dir: str = "model_files"


def num(x):
    if x is None:
        return None
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    try:
        v = float(x)
    except (TypeError, ValueError):
        return x
    return v if np.isfinite(v) else None


def flag(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    try:
        if pd.isna(x):
            return None
    except (TypeError, ValueError):
        pass
    return bool(x)


def plain_json(o):
    return json.loads(json.dumps(o, default=lambda v: num(v) if isinstance(v, (np.generic, float)) else str(v)))


def signature(o) -> str:
    return hashlib.md5(json.dumps(plain_json(o), sort_keys=True).encode()).hexdigest()


def lib_versions() -> dict:
    out = {"python": platform.python_version()}
    for lib in ("pymc", "pymc_marketing", "arviz", "numpy", "pandas"):
        with contextlib.suppress(Exception):
            out[lib] = __import__(lib).__version__
    return out


def _range(d: ModelData, mask):
    w = d.df.index[np.asarray(mask, dtype=bool)]
    return Range(w.min().date(), w.max().date(), "[]") if len(w) else None


def _save_run(cur, d: ModelData, res: CompareResult, r: pd.Series, group, versions, o: SaveOptions):
    key = (r["model"], r["feature_set"])
    mdl = res.models.get(key)
    feats = list(d.all_feature_sets.get(key[1], []))
    sel = [
        t for t, k in (("best_forecast", res.best_forecast), ("best_budget", res.best_budget)) if k and tuple(k) == key
    ]
    vals = {
        c: num(r.get(c))
        for c in r.index
        if c.startswith(("valid_", "test_")) or c in ("rhat_max", "fit_sec", "ROI_MAE")
    }
    sig = signature({"key": key, "build_id": d.build_id, "vals": vals})
    div = num(r.get("divergences"))
    cur.execute(
        """insert into model.training_run (run_signature, run_group, model_name, feature_set, n_features, features,
               build_id, mart_table, train_weeks, valid_weeks, test_weeks, link, sampler_config, n_lift_tests, rhat_max,
               divergences, ess_bulk_min, converged, budget_eligible, selected_as, fit_sec, lib_versions, notebook_url,
               notes)
           values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
           on conflict (run_signature) do nothing returning run_id""",
        (
            sig,
            group,
            key[0],
            key[1],
            num(r.get("n_features")),
            Jsonb(feats),
            d.build_id,
            d.mart_table,
            _range(d, d.tr),
            _range(d, d.va),
            _range(d, d.te),
            getattr(mdl, "link", None),
            Jsonb(plain_json(res.sampler)) if key[0] in BAYES else None,
            num(getattr(mdl, "n_lift", None)),
            num(r.get("rhat_max")),
            None if div is None else int(div),
            num(r.get("ess_bulk_min")),
            flag(r.get("converged")),
            flag(r.get("budget_eligible")),
            sel or None,
            num(r.get("fit_sec")),
            Jsonb(versions),
            o.notebook_url,
            o.notes or None,
        ),
    )
    row = cur.fetchone()
    new = row is not None
    if not new:
        cur.execute("select run_id from model.training_run where run_signature = %s", (sig,))
        row = cur.fetchone()
    run_id = int(row[0])

    cur.execute("delete from model.metric where run_id = %s", (run_id,))
    mets = []
    for sp in ("valid", "test"):
        for m in METRIC_COLS:
            if f"{sp}_{m}" in r.index and num(r[f"{sp}_{m}"]) is not None:
                mets.append((run_id, sp, m, num(r[f"{sp}_{m}"])))
        if f"beats_naive_{sp}" in r.index and flag(r[f"beats_naive_{sp}"]) is not None:
            mets.append((run_id, sp, "beats_naive", float(bool(r[f"beats_naive_{sp}"]))))
    roi_win = r.get("roi_window") if isinstance(r.get("roi_window"), str) else "train"
    for m in ROI_METRIC_COLS:
        if m in r.index and num(r[m]) is not None:
            mets.append((run_id, roi_win, m, num(r[m])))
    if mets:
        cur.executemany("insert into model.metric (run_id, split, metric, value) values (%s, %s, %s, %s)", mets)

    cur.execute("delete from model.channel_roi where run_id = %s", (run_id,))
    rd = res.roi
    if rd is not None and len(rd):
        rr = rd[(rd["model"] == key[0]) & (rd["feature_set"] == key[1])]
        cur.executemany(
            """insert into model.channel_roi (run_id, channel, roi_window, spend_thb, contribution_thb, model_roi,
                   roi_p05, roi_p95, true_roi, abs_err) values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            [
                (
                    run_id,
                    x["channel"],
                    x.get("roi_window", roi_win),
                    num(x.get("spend_thb")),
                    num(x.get("contribution_thb")),
                    num(x.get("model_roi")),
                    num(x.get("model_roi_p05")),
                    num(x.get("model_roi_p95")),
                    num(x.get("true_roi")),
                    num(x.get("abs_err")),
                )
                for _, x in rr.iterrows()
            ],
        )

    cur.execute("delete from model.weekly_prediction where run_id = %s", (run_id,))
    pdf, col = res.predictions, f"{key[0]}|{key[1]}"
    if o.save_predictions and pdf is not None and col in pdf.columns:
        pp = pdf[pdf["split"].isin(["valid", "test"]) & pdf[col].notna()]
        cur.executemany(
            "insert into model.weekly_prediction (run_id, week_start, split, y_thb, pred_thb) "
            "values (%s, %s, %s, %s, %s)",
            [
                (run_id, pd.Timestamp(w).date(), s, num(y), num(p))
                for w, s, y, p in zip(pp["week_start"], pp["split"], pp["y_thb"], pp[col], strict=True)
            ],
        )
    return run_id, new


def save_runs(conn, d: ModelData, res: CompareResult, options: SaveOptions | None = None) -> dict:
    o = options or SaveOptions()
    if not conn.execute("select to_regclass('model.training_run') is not null").fetchone()[0]:
        raise RuntimeError("schema model is missing: run `mmo migrate` first")
    group = o.run_group or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    versions = lib_versions()
    ids = {}
    for _, r in res.leaderboard.iterrows():
        try:
            with conn.cursor() as cur:
                rid, new = _save_run(cur, d, res, r, group, versions, o)
            conn.commit()
            ids[(r["model"], r["feature_set"])] = rid
            log.info("%s run_id %s %s %s", "new" if new else "exists", rid, r["model"], r["feature_set"])
        except Exception as e:
            conn.rollback()
            log.warning("could not save %s %s: %s: %s", r["model"], r["feature_set"], type(e).__name__, str(e)[:300])
    return ids


def reduced_idata(mmm, thin=1):
    idata = mmm.idata
    det = {v.name for v in mmm.model.deterministics} if getattr(mmm, "model", None) is not None else set()
    red = idata.copy()
    is_tree = hasattr(red, "children")
    post = red["posterior"].to_dataset() if is_tree else red.posterior
    drop = [v for v in post.data_vars if v in det and "date" in post[v].dims]
    post = post.drop_vars(drop)
    if thin > 1:
        post = post.isel(draw=slice(None, None, thin))
    groups = list(red.children) if is_tree else list(red.groups())
    for g in ("posterior_predictive", "predictions", "prior", "prior_predictive", "log_likelihood"):
        if g in groups:
            if is_tree:
                del red[g]
            else:
                delattr(red, g)
    if is_tree:
        red["posterior"] = post
        if thin > 1 and "sample_stats" in red.children:
            red["sample_stats"] = red["sample_stats"].to_dataset().isel(draw=slice(None, None, thin))
    else:
        red.posterior = post
        if thin > 1 and "sample_stats" in red.groups():
            red.sample_stats = red.sample_stats.isel(draw=slice(None, None, thin))
    return red, drop, post


def write_model_file(mmm, path, max_mb=48):
    orig = mmm.idata
    for thin in (1, 2, 4, 8):
        red, drop, post = reduced_idata(mmm, thin)
        enc_key = "/posterior" if hasattr(red, "children") else "posterior"
        mmm.idata = red
        try:
            try:
                mmm.save(path, encoding={enc_key: {v: {"zlib": True, "complevel": 4} for v in post.data_vars}})
            except Exception:
                mmm.save(path)
        finally:
            mmm.idata = orig
        mb = os.path.getsize(path) / 2**20
        note = f"weekly deterministics dropped ({', '.join(drop)}), rebuild with sample_posterior_predictive" + (
            f"; draws thinned x{thin}" if thin > 1 else ""
        )
        if mb <= max_mb:
            return mb, note
        log.info("model file %.1f MB is over %s MB, thinning draws x%d", mb, max_mb, thin * 2)
    raise RuntimeError(f"model file is still over {max_mb} MB after thinning")


def save_model_files(conn, res: CompareResult, run_ids: dict, keys=None, options: SaveOptions | None = None) -> dict:
    o = options or SaveOptions()
    if keys is None:
        keys = [k for k in (res.options.focus, res.best_budget) if k]
    keys = [tuple(k) for k in dict.fromkeys(tuple(k) for k in keys) if tuple(k) in res.models]
    url, _ = storage.credentials()
    os.makedirs(o.local_dir, exist_ok=True)
    out = {}
    for k in keys:
        mdl, rid = res.models[k], run_ids.get(k)
        if rid is None or getattr(mdl, "mmm", None) is None:
            log.info("skip model file %s: not a saved PyMC-Marketing run", k)
            continue
        if conn.execute("select model_file_path from model.training_run where run_id = %s", (rid,)).fetchone()[0]:
            continue
        path = os.path.join(o.local_dir, f"{k[0]}_{k[1]}_run{rid}.nc")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mb, note = write_model_file(mdl.mmm, path, o.max_file_mb)
            with open(path, "rb") as f:
                blob = f.read()
            sha = hashlib.sha256(blob).hexdigest()
            out[k] = path
            if not url:
                log.warning("no SUPABASE_URL / SUPABASE_SECRET_KEY: model file kept locally at %s", path)
                continue
            obj = f"{k[0]}/{k[1]}/run_{rid}_{sha[:12]}.nc"
            resp = storage.upload(o.bucket, obj, blob, "application/x-netcdf")
            if resp.status_code >= 300:
                log.warning("upload failed HTTP %s: %s", resp.status_code, resp.text[:300])
                continue
            conn.execute(
                """update model.training_run set model_file_bucket = %s, model_file_path = %s, model_file_bytes = %s,
                       model_file_sha256 = %s, model_file_note = %s where run_id = %s""",
                (o.bucket, obj, len(blob), sha, note, rid),
            )
            conn.commit()
            out[k] = f"{o.bucket}/{obj}"
            log.info("uploaded %s (%.1f MB)", obj, mb)
        except Exception as e:
            conn.rollback()
            log.warning("could not save model file %s: %s: %s", k, type(e).__name__, str(e)[:300])
    return out


def load_model(conn, run_id: int, local_dir: str = "model_files"):
    from pymc_marketing.mmm import MMM

    row = conn.execute(
        "select model_file_bucket, model_file_path, model_file_sha256 from model.training_run where run_id = %s",
        (run_id,),
    ).fetchone()
    if not row or not row[1]:
        raise RuntimeError(f"run_id {run_id} has no model file in Storage")
    path = os.path.join(local_dir, os.path.basename(row[1]))
    ok = False
    if os.path.exists(path):
        with open(path, "rb") as f:
            ok = hashlib.sha256(f.read()).hexdigest() == row[2]
    if not ok:
        blob = storage.download(row[0], row[1])
        if hashlib.sha256(blob).hexdigest() != row[2]:
            raise RuntimeError("sha256 of the downloaded file does not match the saved one")
        os.makedirs(local_dir, exist_ok=True)
        with open(path, "wb") as f:
            f.write(blob)
    return MMM.load(path)
