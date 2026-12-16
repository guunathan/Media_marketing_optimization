from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from mmo.warehouse.common import query_df

log = logging.getLogger("mmo.models")

NON_FEATURES = {"split", "y_log", "y_thb"}


def norm(s) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


def adstock(x, lam):
    out = np.empty_like(x, dtype=float)
    carry = 0.0
    for i, v in enumerate(x):
        carry = v + lam * carry
        out[i] = carry
    return out * (1 - lam)


@dataclass
class DataOptions:
    mart_table: str = "mart.mmm_model_weekly"
    added_groups: list[str] = field(default_factory=lambda: ["cc_pageviews_raw", "general_interest_daily"])
    feature_sets: list[str] = field(default_factory=lambda: ["fs40", "fs33"])
    true_roi: dict[str, float] | None = None
    lift_min_se: float = 0.05


@dataclass
class Sources:
    mart: pd.DataFrame
    build_id: int | None
    features_meta: list | None
    params: dict
    true_roi_db: dict[str, float]
    experiments: pd.DataFrame | None
    experiment_truth: pd.DataFrame | None
    ads_true: pd.Series | None


def load_sources(conn, options: DataOptions | None = None) -> Sources:
    o = options or DataOptions()
    mart = query_df(conn, f"select * from {o.mart_table} order by week_start")
    meta = query_df(
        conn,
        "select build_id, features, params from meta.model_dataset "
        "where mart_table = %s order by build_id desc limit 1",
        (o.mart_table,),
    )
    if not len(meta):
        raise RuntimeError(f"no row for {o.mart_table} in meta.model_dataset: run `mmo features` first")
    feats, params = meta["features"].iloc[0], meta["params"].iloc[0]
    feats = json.loads(feats) if isinstance(feats, str) else feats
    params = json.loads(params) if isinstance(params, str) else params

    def optional(q):
        try:
            return query_df(conn, q)
        except Exception as e:
            conn.rollback()
            log.warning("%s: %s", type(e).__name__, e)
            return None

    r = optional("select channel, avg(true_roas_all_period) as roas from raw.experiment_results group by channel")
    true_roi = {norm(k): float(v) - 1 for k, v in zip(r["channel"], r["roas"], strict=False)} if r is not None else {}
    exps = optional(
        "select experiment_id, test_type, channel, test_start, test_end, incremental_roas, "
        "iroas_ci_low, iroas_ci_high from raw.experiment_results order by test_start"
    )
    truth = optional("select experiment_id, true_incremental_roas, true_roas_all_period from raw.experiment_results")
    ads = optional("select week_start, ads_revenue from staging.wk_y_calibrated_daily")
    if ads is not None:
        ads["week_start"] = pd.to_datetime(ads["week_start"])
        ads = ads.set_index("week_start")["ads_revenue"].astype(float)
    return Sources(mart, int(meta["build_id"].iloc[0]), feats, params or {}, true_roi, exps, truth, ads)


class ModelData:
    def __init__(self, src: Sources, options: DataOptions | None = None):
        o = options or DataOptions()
        self.options = o
        self.build_id = src.build_id
        self.mart_table = o.mart_table
        df = src.mart.copy()
        df["week_start"] = pd.to_datetime(df["week_start"])
        df = df.sort_values("week_start").set_index("week_start")
        for c in df.columns:
            if c != "split":
                df[c] = df[c].astype(float)
        if "y_log" not in df.columns:
            raise KeyError("y_log column not found in the mart table")
        if df.isna().any().any():
            bad = df.isna().sum()
            raise ValueError(f"mart has missing values: {bad[bad > 0].to_dict()}")
        self.df = df
        self.experiments = src.experiments
        self.experiment_truth = src.experiment_truth

        col2field = {}
        if isinstance(src.features_meta, list):
            for f in src.features_meta:
                if isinstance(f, dict) and f.get("column_name"):
                    col2field[f["column_name"]] = f.get("field_name") or f["column_name"]
        feats40 = [c for c in col2field if c in df.columns] or [c for c in df.columns if c not in NON_FEATURES]
        for c in feats40:
            col2field.setdefault(c, c)
        params = src.params if isinstance(src.params, dict) else {}
        added = (params.get("selection") or {}).get("added_groups") or o.added_groups
        prefix = tuple(g + "__" for g in added)
        feats33 = [c for c in feats40 if not (col2field[c].startswith(prefix) or c.startswith(prefix))]
        self.added_groups = added
        self.col2field = col2field
        self.all_feature_sets = {"fs40": feats40, "fs33": feats33}
        self.feature_sets = {k: v for k, v in self.all_feature_sets.items() if k in o.feature_sets}

        self.media = [c for c in feats40 if c.startswith("spend_") and c.endswith("_scaled")]
        if not self.media:
            raise ValueError("no spend_*_scaled columns in the mart table")
        self.chan = [c[len("spend_") : -len("_scaled")] for c in self.media]
        smax = (params.get("transform_params") or {}).get("spend_train_max") or {}
        self.spend_thb = pd.DataFrame(index=df.index)
        for c, ch in zip(self.media, self.chan, strict=True):
            key = next((k for k in (col2field[c][: -len("_scaled")], f"spend_{ch}") if k in smax), None)
            if key is None:
                raise KeyError(f"spend_train_max for {c} not found in meta.model_dataset.params")
            self.spend_thb[ch] = df[c] * float(smax[key])

        self.y = df["y_log"].values
        self.y_thb = np.exp(self.y)
        self.split = df["split"].values
        self.tr, self.va, self.te = (self.split == "train"), (self.split == "valid"), (self.split == "test")
        self.n = len(df)
        self.idx = np.arange(self.n)
        if not (self.tr.any() and self.va.any() and self.te.any()):
            raise ValueError(f"missing split: {pd.Series(self.split).value_counts().to_dict()}")
        if not (
            self.idx[self.tr].max() < self.idx[self.va].min() and self.idx[self.va].max() < self.idx[self.te].min()
        ):
            raise ValueError("splits are not ordered train < valid < test")

        src_roi = o.true_roi if o.true_roi else src.true_roi_db
        self.true_roi = {}
        for ch in self.chan:
            hit = [v for k, v in (src_roi or {}).items() if norm(k) == ch]
            hit = hit or [v for k, v in (src_roi or {}).items() if norm(k) in ch or ch in norm(k)]
            if hit:
                self.true_roi[ch] = float(hit[0])
        if len(self.true_roi) < len(self.chan):
            log.warning("true ROI only for %s of %s", sorted(self.true_roi), self.chan)
        self.ads_true = src.ads_true.reindex(df.index).values if src.ads_true is not None else None
        self.lift_all = self._match_lift_tests()

    def _match_lift_tests(self):
        out = []
        exps = self.experiments
        if exps is None or not len(exps):
            return out
        ws = self.df.index.values.astype("datetime64[D]")
        for _, r in exps.iterrows():
            ch = norm(r["channel"])
            ch = next((c for c in self.chan if c == ch), next((c for c in self.chan if c in ch or ch in c), None))
            if ch is None or pd.isna(r["incremental_roas"]):
                continue
            ts, te = pd.Timestamp(r["test_start"]), pd.Timestamp(r["test_end"])
            end = np.minimum(ws + np.timedelta64(6, "D"), np.datetime64(te.date(), "D"))
            ov = (end - np.maximum(ws, np.datetime64(ts.date(), "D"))).astype("timedelta64[D]").astype(int) + 1
            W = np.where(ov >= 4)[0]
            if not len(W):
                continue
            lo, hi = r.get("iroas_ci_low"), r.get("iroas_ci_high")
            if pd.notna(lo) and pd.notna(hi):
                se = (float(hi) - float(lo)) / 3.92
            else:
                se = abs(float(r["incremental_roas"])) * 0.3
            out.append(
                {
                    "experiment_id": r["experiment_id"],
                    "channel": ch,
                    "j": self.chan.index(ch),
                    "W": W,
                    "test_end": te,
                    "iroas": float(r["incremental_roas"]),
                    "se": max(se, self.options.lift_min_se),
                    "spend_thb": float(self.spend_thb[ch].values[W].sum()),
                }
            )
        return out

    def lift_tests(self, rows):
        return [e for e in self.lift_all if rows[e["W"]].all() and e["spend_thb"] > 0]

    def true_total_roi(self, rows):
        if self.ads_true is None or np.isnan(self.ads_true[rows]).any():
            return np.nan
        return float(self.ads_true[rows].sum() / self.spend_thb.values[rows].sum() - 1)

    def media_block(self, params, zero=None):
        cols = []
        zs = zero if isinstance(zero, (list, tuple, set)) else [zero]
        for j, m in enumerate(self.media):
            lam, half = params[m]
            x = self.df[m].values.astype(float)
            if zero is not None and j in zs:
                x = np.zeros_like(x)
            a = adstock(x, lam)
            cols.append(a / (a + half))
        return np.column_stack(cols)

    def other_block(self, cols):
        return self.df[cols].values.astype(float) if cols else np.zeros((self.n, 0))

    def metrics(self, rows, pred_log):
        yt, yp = self.y_thb[rows], np.exp(pred_log)
        return {
            "MAPE_%": float(np.mean(np.abs(yp / yt - 1)) * 100),
            "WAPE_%": float(np.abs(yp - yt).sum() / yt.sum() * 100),
            "RMSE_log": float(np.sqrt(np.mean((pred_log - self.y[rows]) ** 2))),
            "bias_%": float((yp.sum() / yt.sum() - 1) * 100),
        }

    def roi_from_contrib(self, contrib, rows):
        return {ch: float(contrib[ch] / self.spend_thb[ch].values[rows].sum() - 1) for ch in contrib}

    def roi_scores(self, roi, contrib, rows):
        if not roi:
            return {}
        out = {}
        common = [ch for ch in self.chan if ch in roi and ch in self.true_roi and np.isfinite(roi[ch])]
        if common:
            m = np.array([roi[c] for c in common])
            t = np.array([self.true_roi[c] for c in common])
            out["ROI_MAE"] = float(np.mean(np.abs(m - t)))
            out["ROI_x_true_median"] = float(np.median((m + 1) / (t + 1)))
            out["ROI_rank_corr"] = float(spearmanr(m, t).correlation) if len(common) > 2 else np.nan
        tot = self.true_total_roi(rows)
        if contrib and np.isfinite(tot):
            sp = self.spend_thb.values[rows].sum()
            out["total_ads_contrib_vs_true"] = float(sum(contrib.values()) / (sp * (1 + tot)))
        return out

    def logy_contrib(self, pred_fn, rows):
        full = np.exp(pred_fn(None))[rows]
        return {ch: float((full - np.exp(pred_fn(j))[rows]).sum()) for j, ch in enumerate(self.chan)}

    def naive_index(self, rows):
        idx = self.idx[rows]
        origin = idx.min()
        src = idx - 52
        while (src >= origin).any():
            src = np.where(src >= origin, src - 52, src)
        return src


def load_model_data(conn, options: DataOptions | None = None) -> ModelData:
    o = options or DataOptions()
    return ModelData(load_sources(conn, o), o)
