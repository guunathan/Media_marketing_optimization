from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

PROMO_LEAD_RX = re.compile(r"(11_11|12_12|mega_double|double_date|black_friday)", re.I)
LOG1P_RX = re.compile(r"(precip|rain|pm2|pm10|views|pageview|devices|visitors)", re.I)
NO_SCALE_RX = re.compile(r"(multiplier|scaler|price_index)", re.I)
FLAG_SUFFIXES = ("__filled", "__imputed")


@dataclass
class TransformOptions:
    fourier_k: int = 2
    period_days: float = 365.25
    fourier_origin: str = "2015-01-05"
    pm25_standard: float = 37.5
    corr_max: float = 0.90
    vif_max: float = 10.0
    pageview_tables: tuple[str, ...] = ("competitor_category_interest", "general_interest", "cc_pageviews")
    branded_tables: tuple[str, ...] = ("branded_search", "wiki_pageviews_raw")
    drop_tables: dict[str, str] = field(
        default_factory=lambda: {"province_population": "population changes once a year, duplicates t"}
    )


@dataclass
class TransformResult:
    model: pd.DataFrame
    log: pd.DataFrame
    params: dict


def geometric_adstock(x, lam, l_max=8, normalize=True):
    x = np.asarray(x, dtype=float)
    w = lam ** np.arange(l_max)
    w = w / w.sum() if normalize else w
    return np.convolve(x, w)[: len(x)]


def hill_saturation(x, half, slope):
    x = np.asarray(x, dtype=float)
    return x**slope / (x**slope + half**slope)


def _table(col):
    return col.split("__")[0]


def _fuel_history(staging_raw):
    if staging_raw is None:
        return None
    t_fuel = next((t for t in staging_raw if t.startswith("wk_fuel_price")), None)
    if t_fuel is None:
        return None
    fr = staging_raw[t_fuel].copy()
    fr["week_start"] = pd.to_datetime(fr["week_start"])
    return fr.drop_duplicates("week_start").set_index("week_start").sort_index()


def _drop_reason(c, role, o: TransformOptions):
    base = c[: -len("__imputed")] if c.endswith("__imputed") else c
    if role.get(base, "control") == "leakage_sim_outcome":
        return "leakage: outcome after spend, derived from y or duplicates spend"
    if _table(c).startswith(o.branded_tables):
        return "branded search is a mediator of ads (takes credit from media)"
    if _table(c) in o.drop_tables:
        return o.drop_tables[_table(c)]
    if re.search(r"soil_", c):
        return "soil variables duplicate rainfall"
    if re.search(r"_idx2019$", c):
        return "fuel price index duplicates the price (YoY is used instead)"
    return None


def _new_features(d, feats, train, staging_raw, o: TransformOptions, tl, params):
    out = pd.DataFrame(index=d.index)
    t = np.arange(len(d), dtype=float)
    t_max = float(t[train].max())
    out["t"] = t / t_max
    params["t_train_max"] = t_max
    tl("t", "new", f"week index / {t_max:.0f} (last train week = 1)")
    origin = pd.Timestamp(o.fourier_origin)
    phase = ((d.index - origin).days.values / o.period_days) * 2 * np.pi
    for k in range(1, o.fourier_k + 1):
        out[f"fourier_sin_{k}"] = np.sin(k * phase)
        out[f"fourier_cos_{k}"] = np.cos(k * phase)
        tl(f"fourier_sin_{k} / fourier_cos_{k}", "new", f"yearly wave, period {o.period_days / 7:.2f} weeks, order {k}")
    params["fourier"] = {"k": o.fourier_k, "period_days": o.period_days, "origin": str(origin.date())}

    used = set()
    for dc in [c for c in feats if "__days" in c]:
        base = dc.replace("__days", "", 1)
        name = base + "__intensity"
        out[name] = (d[dc] / 7.0).clip(0, 1)
        used.update({dc, base})
        tl(name, "days/7", f"{dc} / 7 instead of the 0/1 flag {base}")
    for c in feats:
        if c in used or c.endswith("__imputed"):
            continue
        v = d[c].dropna()
        if len(v) and set(np.unique(v)).issubset({0, 1}):
            out[c] = d[c]
            used.add(c)
            tl(c, "flag_0_1", "weekly event, kept as 0/1")
    for c in [c for c in out.columns if PROMO_LEAD_RX.search(c)]:
        out[c + "__lead1"] = out[c].shift(-1).fillna(0)
        tl(c + "__lead1", "lead1", "next week's value (the week before the sale)")

    fuel_raw = _fuel_history(staging_raw)
    for c in [c for c in feats if _table(c).startswith("fuel_price") and c not in used and not c.endswith("__imputed")]:
        src = c.split("__", 1)[1]
        s = fuel_raw[src].astype(float) if fuel_raw is not None and src in fuel_raw else d[c]
        full = pd.date_range(min(s.index.min(), d.index.min()), d.index.max(), freq="W-MON")
        s = s.reindex(full).ffill()
        yoy = (s / s.shift(52) - 1) * 100
        out[c + "__yoy_pct"] = yoy.reindex(d.index)
        used.add(c)
        tl(
            c + "__yoy_pct",
            "yoy",
            "price vs the same week last year (%)" + (" from raw staging" if fuel_raw is not None else ""),
        )

    for c in [
        c for c in feats if _table(c).startswith(o.pageview_tables) and c not in used and not c.endswith("__imputed")
    ]:
        s = d[c].astype(float)
        if LOG1P_RX.search(c):
            s = np.log1p(s.clip(lower=0))
        out[c + "__lag1"] = s.shift(1)
        used.add(c)
        tl(c + "__lag1", "log1p+lag1" if LOG1P_RX.search(c) else "lag1", "interest in the previous week")

    for c in [c for c in feats if re.search(r"pm2", c) and c not in used and not c.endswith("__imputed")]:
        if re.search(r"mean", c):
            out[c + "__over_std"] = (d[c] > o.pm25_standard).astype(float).where(d[c].notna())
            tl(c + "__over_std", "flag", f"weekly mean > {o.pm25_standard} µg/m³")

    for c in [c for c in feats if re.search(r"discount_pct", c) and c not in used]:
        out[c.replace("_pct", "_rate")] = d[c] / 100
        used.add(c)
        tl(c.replace("_pct", "_rate"), "/100", "discount as 0-1")

    for c in feats:
        if c in used or c.endswith("__imputed"):
            continue
        s = d[c].astype(float)
        if LOG1P_RX.search(c):
            s = np.log1p(s.clip(lower=0))
            tl(c, "log1p", "right-skewed")
        out[c] = s

    for c in [c for c in feats if c.endswith("__imputed")]:
        base = c[: -len("__imputed")]
        if any(x == base or x.startswith(base + "__") for x in out.columns):
            out[c] = d[c]
    return out


def _fill_leading(out, train, tl, params):
    params["fill_median"] = {}
    for c in list(out.columns):
        if out[c].isna().any():
            med = float(out.loc[train, c].median()) if out.loc[train, c].notna().any() else 0.0
            miss = out[c].isna()
            out[c] = out[c].fillna(med)
            fl = c + "__filled"
            out[fl] = miss.astype("int8")
            params["fill_median"][c] = med
            tl(c, "fill_train_median", f"{int(miss.sum())} weeks = {med:.4g} + flag {fl}")


def _scale(d, out, media, train, tl, params):
    model = pd.DataFrame(index=d.index)
    model["split"] = d["split"]
    if (d["y"] <= 0).any():
        raise ValueError("y has values <= 0, cannot take log")
    model["y_log"] = np.log(d["y"].astype(float))
    params["y"] = {"method": "log", "inverse": "y = exp(y_log)"}
    tl("y_log", "log", "log of weekly revenue")
    params["spend_train_max"] = {}
    for c in media:
        mx = float(d.loc[train, c].max())
        model[c + "_scaled"] = d[c].astype(float) / mx
        params["spend_train_max"][c] = mx
        tl(c + "_scaled", "maxabs", f"spend / {mx:,.2f} (train max); adstock + saturation happen in the model")
    params["zscore"] = {}
    for c in out.columns:
        s = out[c].astype(float)
        vals = s.dropna().unique()
        is_01 = set(np.unique(vals)).issubset({0, 1})
        if (
            c in ("t",)
            or c.startswith("fourier_")
            or is_01
            or c.endswith(("__intensity", "__lead1", "__filled", "__imputed"))
            or "discount_rate" in c
            or NO_SCALE_RX.search(c)
        ):
            model[c] = s
            continue
        mu, sd = float(s[train].mean()), float(s[train].std(ddof=0))
        if not sd or not np.isfinite(sd):
            tl(c, "drop", "train SD = 0")
            continue
        model[c] = (s - mu) / sd
        params["zscore"][c] = [mu, sd]
        tl(c, "zscore", f"(x - {mu:.4g}) / {sd:.4g}")
    return model


def _prune_redundant(model, train, o: TransformOptions, tl, params):
    protect = {"split", "y_log", "t"} | {c for c in model.columns if c.startswith("fourier_") or c.endswith("_scaled")}
    ctrl = [c for c in model.columns if c not in protect and not c.endswith(FLAG_SUFFIXES)]
    Xtr = model.loc[train, ctrl].astype(float)
    Xtr = Xtr.loc[:, Xtr.std(ddof=0) > 0]
    for c in [c for c in ctrl if c not in set(Xtr.columns)]:
        tl(c, "drop", "constant in train after transform")
    keep = []
    corr = Xtr.corr().abs()
    for c in Xtr.columns:
        hit = [k for k in keep if corr.loc[c, k] > o.corr_max]
        if hit:
            tl(c, "drop", f"|corr| = {corr.loc[c, hit[0]]:.3f} with {hit[0]} (> {o.corr_max})")
        else:
            keep.append(c)
    while len(keep) > 2:
        vif = np.diag(np.linalg.pinv(Xtr[keep].corr().values))
        i = int(np.argmax(vif))
        if vif[i] <= o.vif_max:
            break
        tl(keep[i], "drop", f"VIF = {vif[i]:.1f} (> {o.vif_max})")
        keep.pop(i)
    gone = set(ctrl) - set(keep)
    model = model.drop(columns=[c for c in gone if c in model.columns])
    real = [x for x in model.columns if not x.endswith(FLAG_SUFFIXES)]
    orphan = [
        c
        for c in model.columns
        if c.endswith(FLAG_SUFFIXES) and not any(x.startswith(c.rsplit("__", 1)[0]) for x in real)
    ]
    model = model.drop(columns=orphan)
    for c in orphan:
        tl(c, "drop", "flag of a dropped column")
    season = [c for c in model.columns if c.endswith("_scaled") or c == "t" or c.startswith("fourier_")]
    params["media_season_corr_train"] = model.loc[train, season].corr().round(3).to_dict()
    return model


def transform(
    clean: pd.DataFrame,
    columns: pd.DataFrame,
    staging_raw: dict[str, pd.DataFrame] | None = None,
    options: TransformOptions | None = None,
) -> TransformResult:
    o = options or TransformOptions()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
        return _transform(clean, columns, staging_raw, o)


def _transform(clean, columns, staging_raw, o: TransformOptions) -> TransformResult:
    rows = []

    def tl(column, step, detail=""):
        rows.append({"column": column, "step": step, "detail": detail})

    d = clean.copy()
    d["week_start"] = pd.to_datetime(d["week_start"])
    d = d.sort_values("week_start").set_index("week_start")
    train = (d["split"] == "train").values
    role = columns.set_index("column")["role"].to_dict()
    params = {"train_weeks": [str(d.index[train].min().date()), str(d.index[train].max().date())]}
    media = [c for c in d.columns if role.get(c) == "media"]

    drop = {c: why for c in d.columns if (why := _drop_reason(c, role, o))}
    for c, why in drop.items():
        tl(c, "drop", why)
    d = d.drop(columns=list(drop))

    feats = [c for c in d.columns if c not in ["y", "split"] + media]
    out = _new_features(d, feats, train, staging_raw, o, tl, params)
    _fill_leading(out, train, tl, params)
    model = _scale(d, out, media, train, tl, params)
    model = _prune_redundant(model, train, o, tl, params)
    params["columns"] = list(model.columns)
    return TransformResult(model.reset_index(), pd.DataFrame(rows), params)
