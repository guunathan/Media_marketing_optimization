from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

FLAG_RX = re.compile(r"(__filled$|__imputed$|imputed__|is_imputed|term_has_imputed|has_pageviews)")


@dataclass
class FinalOptions:
    add_groups: list[str] = field(default_factory=lambda: ["cc_pageviews_raw", "general_interest_daily"])
    base_groups: list[str] = field(default_factory=lambda: ["competitor_category_interest_daily"])
    drop_groups: list[str] = field(default_factory=lambda: ["school_term_weekly"])
    drop_cols: list[str] = field(default_factory=list)
    keep_flag_cols: bool = False
    near_dup_corr: float = 0.98
    shift_sd: float = 2.0


@dataclass
class FinalFeatures:
    features: list[str]
    base: list[str]
    added: dict[str, list[str]]
    dropped: list[str]
    flag_cols_excluded: list[str]


@dataclass
class FinalDataset:
    data: pd.DataFrame
    fields: pd.DataFrame
    shift: pd.DataFrame
    checks: pd.DataFrame
    features: FinalFeatures


def final_feature_list(
    model: pd.DataFrame, selected_features: list[str] | None = None, options: FinalOptions | None = None
) -> FinalFeatures:
    o = options or FinalOptions()
    cols = list(model.columns)
    media = [c for c in cols if c.startswith("spend_") and c.endswith("_scaled")]
    season = [c for c in cols if c == "t" or c.startswith("fourier_")]

    def group_cols(group):
        gc = [c for c in cols if c.startswith(group + "__")]
        return gc if o.keep_flag_cols else [c for c in gc if not FLAG_RX.search(c)]

    def dropped(c):
        return c in o.drop_cols or any(c.startswith(g + "__") for g in o.drop_groups)

    if selected_features is not None:
        base = [c for c in selected_features if c in cols]
    else:
        base = media + season + [c for g in o.base_groups for c in group_cols(g)]
    added = {g: [c for c in group_cols(g) if c not in base] for g in o.add_groups}
    gone = [c for c in base + [c for cs in added.values() for c in cs] if dropped(c)]
    base = [c for c in base if not dropped(c)]
    added = {g: [c for c in cs if not dropped(c)] for g, cs in added.items() if g not in o.drop_groups}
    flags_out = [c for g in o.add_groups for c in cols if c.startswith(g + "__") and FLAG_RX.search(c)]
    return FinalFeatures(
        features=base + [c for cs in added.values() for c in cs],
        base=base,
        added=added,
        dropped=gone,
        flag_cols_excluded=[] if o.keep_flag_cols else flags_out,
    )


def _role(c):
    if c in ("week_start", "split"):
        return "key"
    if c in ("y_log", "y_thb"):
        return "target"
    if c.startswith("spend_") and c.endswith("_scaled"):
        return "media"
    if c == "t" or c.startswith("fourier_"):
        return "trend_season"
    if c.endswith(("__filled", "__imputed")) or re.search(r"(is_imputed|imputed__|term_has_imputed|has_pageviews)", c):
        return "flag"
    return "control"


def _unit_before(c):
    n = c.lower()
    if c == "y_log":
        return "log(THB)"
    if c == "y_thb" or n.startswith("spend_"):
        return "THB/week"
    if c == "t":
        return "week index"
    if n.startswith("fourier_"):
        return "unitless"
    if n.endswith(("__filled", "__imputed", "__lead1", "__over_std")) or "is_" in n or "has_" in n or "flag" in n:
        return "flag 0/1" if not n.endswith("__intensity") else "days in week"
    if n.endswith("__intensity"):
        return "days in week"
    if n.endswith("__yoy_pct"):
        return "% vs last year"
    rules = [
        (r"(views|pageview|devices)", "count/week"),
        (r"_pct", "% (0-100)"),
        (r"(share|_rate$)", "ratio 0-1"),
        (r"temperature|temp_", "°C"),
        (r"precip|rain", "mm"),
        (r"pm2", "µg/m³"),
        (r"_hours", "hours"),
        (r"price", "THB"),
    ]
    for rx, u in rules:
        if re.search(rx, n):
            return u
    return "unknown (see source)"


def _unit_model(c, steps):
    if c == "y_log":
        return "log(THB)"
    if c == "y_thb":
        return "THB/week"
    if c.endswith("_scaled"):
        return "share of train max spend (train 0-1)"
    if c == "t":
        return "0-1 (last train week = 1)"
    if c.startswith("fourier_"):
        return "-1 to 1"
    if "zscore" in steps:
        return "z-score (train SD units)"
    if c.endswith("__intensity"):
        return "share of days in week 0-1"
    if "discount_rate" in c:
        return "ratio 0-1"
    if _role(c) == "flag" or c.endswith(("__lead1", "__over_std")):
        return "flag 0/1"
    return "unscaled (original unit)"


def _unit_check(c, s, steps, train):
    v, vt = s.dropna(), s[train].dropna()
    if not len(v):
        return "no data"
    issues = []
    if not np.isfinite(v).all():
        issues.append("has inf")
    u = _unit_model(c, steps)
    if u.startswith("z-score"):
        if abs(vt.mean()) > 0.05 or not 0.95 <= vt.std(ddof=0) <= 1.05:
            issues.append(f"train mean {vt.mean():.2f} / SD {vt.std(ddof=0):.2f} is not 0/1")
    elif u == "flag 0/1":
        if not set(np.unique(v)).issubset({0, 1}):
            issues.append(f"values other than 0/1, e.g. {sorted(set(np.unique(v)) - {0, 1})[:3]}")
    elif "0-1" in u and not c.endswith("_scaled") and c != "t":
        if v.min() < 0 or v.max() > 1:
            issues.append(f"outside 0-1 ({v.min():.3g} to {v.max():.3g})")
    elif c.endswith("_scaled"):
        if vt.min() < 0 or abs(vt.max() - 1) > 1e-9:
            issues.append(f"train should be 0-1, got {vt.min():.3g} to {vt.max():.3g}")
    elif c.startswith("fourier_") and (v.min() < -1 - 1e-9 or v.max() > 1 + 1e-9):
        issues.append("outside -1 to 1")
    elif u.startswith("unscaled") and vt.std(ddof=0) > 5:
        issues.append(f"scale differs from other features (SD {vt.std(ddof=0):.3g})")
    if "imputed__intensity" in c:
        issues.append("ffill flag divided by 7 (values 0 or 1/7)")
    return "ok" if not issues else "; ".join(issues)


def _fields(df, steps_by_col, train):
    rows = []
    for c in df.columns:
        s = df[c]
        steps = steps_by_col.get(c, [])
        row = {"field_name": c, "role": _role(c), "dtype": str(s.dtype)}
        if pd.api.types.is_numeric_dtype(s):
            row.update(
                {
                    "unit_before": _unit_before(c),
                    "unit_model": _unit_model(c, steps),
                    "transform": " -> ".join(steps) if steps else "-",
                    "n_missing": int(s.isna().sum()),
                    "n_unique": int(s.nunique()),
                    "min_value": s.min(),
                    "max_value": s.max(),
                    "mean_train": s[train].mean(),
                    "sd_train": s[train].std(ddof=0),
                    "unit_check": _unit_check(c, s.astype(float), steps, train),
                }
            )
        else:
            row.update(
                {
                    "unit_before": "-",
                    "unit_model": "-",
                    "transform": "-",
                    "n_missing": int(s.isna().sum()),
                    "n_unique": int(s.nunique()),
                    "unit_check": "-",
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _checks(df, feats, train, o: FinalOptions):
    num = [c for c in df.columns if c not in ("week_start", "split")]
    gap = df["week_start"].diff().dt.days.dropna()
    dup_cols, seen = [], {}
    for c in num:
        key = tuple(np.round(df[c].astype(float).fillna(-9e99).values, 10))
        if key in seen:
            dup_cols.append(f"{c} = {seen[key]}")
        else:
            seen[key] = c
    corr = df.loc[train, feats].astype(float).corr().abs()
    near = [
        (a, b)
        for i, a in enumerate(feats)
        for b in feats[i + 1 :]
        if np.isfinite(corr.loc[a, b]) and corr.loc[a, b] > o.near_dup_corr
    ]
    n_inf = int(df[num].apply(lambda s: int(np.isinf(s.astype(float)).sum())).sum())
    return pd.DataFrame(
        [
            ("duplicate_rows", int(df.duplicated().sum()), ""),
            ("duplicate_week_start", int(df["week_start"].duplicated().sum()), ""),
            ("week_gap_not_7_days", int((gap != 7).sum()), ""),
            ("week_start_not_monday", int((df["week_start"].dt.day_of_week != 0).sum()), ""),
            ("identical_columns", len(dup_cols), "; ".join(dup_cols)),
            ("near_duplicate_feature_pairs", len(near), "; ".join(f"{a} ~ {b}" for a, b in near)),
            ("missing_values", int(df.isna().sum().sum()), ""),
            ("infinite_values", n_inf, ""),
        ],
        columns=["check", "n", "detail"],
    )


def build_dataset(
    model: pd.DataFrame,
    final: FinalFeatures,
    transform_log: pd.DataFrame | None = None,
    options: FinalOptions | None = None,
) -> FinalDataset:
    o = options or FinalOptions()
    m = model.copy()
    m["week_start"] = pd.to_datetime(m["week_start"])
    m = m.set_index("week_start").sort_index()
    df = m[["split", "y_log"] + final.features].reset_index()
    df = df.sort_values("week_start").reset_index(drop=True)
    df.insert(df.columns.get_loc("y_log") + 1, "y_thb", np.exp(df["y_log"]))
    train = (df["split"] == "train").values
    steps = {}
    if transform_log is not None and len(transform_log):
        for c, g in transform_log.groupby("column", sort=False):
            steps[c] = [s for s in g["step"].tolist() if s != "drop"]
    fields = _fields(df, steps, train)
    feats = [c for c in final.features if c in df.columns]
    shift = []
    for c in ["y_thb"] + feats:
        s = df[c].astype(float)
        sd = s[train].std(ddof=0)
        sh = (s[~train].mean() - s[train].mean()) / sd if sd else np.nan
        shift.append({"feature": c, "skew_train": float(s[train].skew()), "shift_valid_test_sd": float(sh)})
    return FinalDataset(df, fields, pd.DataFrame(shift), _checks(df, feats, train, o), final)
