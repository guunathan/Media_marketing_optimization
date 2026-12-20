from __future__ import annotations

import copy
import logging
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from mmo.models.data import norm
from mmo.warehouse.common import query_df

log = logging.getLogger("mmo.optimize")


def _default_config():
    from mmo.simulation.config import CONFIG

    return copy.deepcopy(CONFIG)


@dataclass
class TruthOptions:
    sim_config: dict = field(default_factory=_default_config)
    seed: int = 42
    fix_click_bug: bool = True
    spend_tol: float = 0.005
    revenue_tol: float = 0.02


def load_truth_inputs(conn) -> tuple[pd.DataFrame, pd.Series]:
    raw = query_df(conn, "select * from raw.pysimmmulator_daily")
    ads = query_df(conn, "select week_start, ads_revenue from staging.wk_y_calibrated_daily")
    ads["week_start"] = pd.to_datetime(ads["week_start"])
    return raw, ads.set_index("week_start")["ads_revenue"].astype(float)


def sat(x, a, k):
    x = np.maximum(x, 0.0)
    return x**a / (x**a + k**a) * x


def simulate_conversions(o: TruthOptions) -> pd.DataFrame:
    from mmo.simulation.simulator import make_simulator

    base = make_simulator(fix_click_bug=o.fix_click_bug)

    class KeepConversions(base):
        def calculate_conversions(self, mmm_df):
            out = super().calculate_conversions(mmm_df=mmm_df)
            self.kept = out.copy()
            return out

    sim = KeepConversions(random_seed=o.seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim.run_with_config(config=copy.deepcopy(o.sim_config))
    simdf = sim.kept.copy()
    simdf["date"] = pd.to_datetime(simdf["date"])
    return simdf.set_index("date")


def _conv(T, c):
    return (
        sat(lfilter([1.0], [1.0, -T["lam"][c]], T["ratio"][c] * T["spend"][c]), T["alpha"][c], T["k"][c]) * T["cvr"][c]
    )


def build_truth(
    raw_daily: pd.DataFrame,
    ads_weekly: pd.Series,
    channels,
    options: TruthOptions | None = None,
    simdf: pd.DataFrame | None = None,
):
    o = options or TruthOptions()
    cfg = o.sim_config
    if simdf is None:
        simdf = simulate_conversions(o)
    raw = raw_daily.copy()
    raw.columns = [norm(c) for c in raw.columns]
    dcol = next(c for c in raw.columns if c in ("date", "day", "ds"))
    raw[dcol] = pd.to_datetime(raw[dcol])
    raw = raw.set_index(dcol).sort_index()
    sim_names = cfg["basic_params"]["channels_impressions"] + cfg["basic_params"]["channels_clicks"]
    ch2sim = {}
    for ch in channels:
        hit = [s for s in sim_names if norm(s) == ch] or [s for s in sim_names if norm(s) in ch or ch in norm(s)]
        if not hit:
            raise KeyError(f"cannot match channel {ch} to the simulator channels {sim_names}")
        ch2sim[ch] = hit[0]
    days = raw.index[raw.index.isin(simdf.index)]
    spend_cols = [f"{norm(ch2sim[c])}_spend" for c in channels]
    days = days[np.isfinite(raw.loc[days, spend_cols].to_numpy(dtype=float)).all(axis=1)]
    out = {"days": days, "ch2sim": ch2sim, "lam": {}, "alpha": {}, "k": {}, "ratio": {}, "cvr": {}, "spend": {}}
    for ch in channels:
        s = ch2sim[ch]
        metric = "impressions" if s in cfg["basic_params"]["channels_impressions"] else "clicks"
        sp_raw = raw.loc[days, f"{norm(s)}_spend"].to_numpy(dtype=float)
        sp_sim = simdf.loc[days, f"{s}_spend"].to_numpy(dtype=float)
        d = abs(sp_sim.sum() / sp_raw.sum() - 1)
        if d > o.spend_tol or np.corrcoef(sp_raw, sp_sim)[0, 1] < 0.999:
            return None, f"re-simulated spend does not match raw ({s}: {d:.2%} apart): config or seed differ"
        media = raw.loc[days, f"{norm(s)}_{metric}"].to_numpy(dtype=float)
        ratio = np.where(sp_raw > 0, media / np.where(sp_raw > 0, sp_raw, 1), np.nan)
        ratio = pd.Series(ratio).ffill().bfill().to_numpy()
        ad = cfg["adstock_params"]["adstock"][s]
        st = cfg["adstock_params"]["saturation"][s]
        if ad["type"] != "geometric" or st["type"] not in ("scurve", "hill"):
            return None, f"only geometric adstock with scurve/hill saturation is supported ({s})"
        lam = float(ad["params"].get("lambda", ad["params"].get("lambda_")))
        A = lfilter([1.0], [1.0, -lam], media)
        g, a = float(st["params"]["gamma"]), float(st["params"]["alpha"])
        if st["type"] == "scurve":
            k = float(np.quantile(np.linspace(np.min(A), np.max(A), num=100), g))
        else:
            k = g * float(np.max(A)) if g <= 1.0 else g
        out["lam"][ch], out["alpha"][ch], out["k"][ch], out["sat"] = lam, a, k, st["type"]
        out["ratio"][ch], out["spend"][ch] = ratio, sp_raw
        out["cvr"][ch] = simdf.loc[days, f"{s}_cvr"].to_numpy(dtype=float)
    conv = sum(_conv(out, c) for c in channels)
    wk = pd.Series(conv, index=days).groupby(days - pd.to_timedelta(days.dayofweek, unit="D")).agg(["sum", "size"])
    wk = wk[wk["size"] == 7]
    both = wk.index.intersection(ads_weekly.index)
    if len(both) < 52:
        return None, "too few weeks overlap with staging.wk_y_calibrated_daily"
    rpc = float(ads_weekly.loc[both].sum() / wk.loc[both, "sum"].sum())
    pred = wk.loc[both, "sum"] * rpc
    mape = float((pred / ads_weekly.loc[both] - 1).abs().mean())
    out["rpc"], out["check_mape"] = rpc, mape
    if mape > o.revenue_tol:
        return (
            None,
            f"ad revenue rebuilt from the simulator is {mape:.2%} off staging per week (limit {o.revenue_tol:.0%})",
        )
    out["roi_all"] = {c: float(_conv(out, c).sum() * rpc / out["spend"][c].sum() - 1) for c in channels}
    out["channels"] = list(channels)
    return out, ""


def truth_window(T, weeks, rows, tail_weeks):
    chans = T["channels"]
    days = T["days"]
    w0, w1 = weeks[rows[0]], weeks[rows[-1]] + pd.Timedelta(days=6)
    tail = tail_weeks * 7
    last = days[-1]
    ext = pd.date_range(days[0], max(last, w1 + pd.Timedelta(days=tail)), freq="D")
    inwin = (ext >= w0) & (ext <= w1)
    R = (ext >= w0) & (ext <= w1 + pd.Timedelta(days=tail))
    out = {"Aw": [], "Ar": [], "cvr": [], "spend_win": np.zeros(len(chans))}
    pos = ext.get_indexer(days)
    for j, c in enumerate(chans):
        sp = np.zeros(len(ext))
        rt = np.zeros(len(ext))
        cv = np.zeros(len(ext))
        sp[pos], rt[pos], cv[pos] = T["spend"][c], T["ratio"][c], T["cvr"][c]
        after = ext > last
        if after.any():
            cv[after] = T["cvr"][c][-28:].mean()
        media = rt * sp
        out["Aw"].append(lfilter([1.0], [1.0, -T["lam"][c]], np.where(inwin, media, 0.0))[R])
        out["Ar"].append(lfilter([1.0], [1.0, -T["lam"][c]], np.where(inwin, 0.0, media))[R])
        out["cvr"].append(cv[R])
        out["spend_win"][j] = sp[inwin].sum()
    return out


def true_revenue(T, budget, tw):
    m = np.asarray(budget, float) / np.maximum(tw["spend_win"], 1e-9)
    tot = 0.0
    for j, c in enumerate(T["channels"]):
        tot += (sat(tw["Ar"][j] + m[j] * tw["Aw"][j], T["alpha"][c], T["k"][c]) * tw["cvr"][j]).sum()
    return float(tot * T["rpc"])
