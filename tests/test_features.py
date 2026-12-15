import os
import uuid

import numpy as np
import pandas as pd
import psycopg
import pytest

from mmo import features
from mmo.db import migrate
from mmo.features import FeatureOptions, build_features, clean, transform
from mmo.features.dataset import FinalOptions, build_dataset, final_feature_list
from mmo.features.mart import column_ident
from mmo.warehouse.common import connect, query_df

DSN = os.environ.get("TEST_DATABASE_URL")
CHANNELS = ["facebook", "instagram", "tiktok", "youtube", "google_search"]


def synthetic_staging(seed=7):
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2015-01-05", "2025-12-29", freq="W-MON")
    n = len(weeks)
    t = np.arange(n)
    spend = {c: 1e6 * (1 + 0.5 * np.sin(t / (9 + i)) + rng.uniform(0, 0.5, n)) for i, c in enumerate(CHANNELS)}
    festival = ((weeks.month == 11) & (weeks.day <= 14)).astype(int)
    covid_days = np.where((weeks >= "2020-03-23") & (weeks < "2020-06-01"), 7, 0)
    ads = sum((0.4 + 0.1 * i) * v for i, v in enumerate(spend.values()))
    base = 4e7 * (1 + 0.002 * t) * (1 + 0.1 * np.sin(2 * np.pi * t / 52.18)) * (1 + 0.3 * festival)
    base = base * (1 - 0.2 * covid_days / 7) * rng.normal(1, 0.01, n)
    days = np.full(n, 7)
    days[-1] = 3
    y = pd.DataFrame(
        {
            "week_start": weeks.date,
            "days_in_week_observed": days,
            "total_revenue_calibrated": base + ads,
            "baseline_revenue_calibrated": base,
            "ads_revenue": ads,
        }
    )
    sim = pd.DataFrame({"week_start": weeks.date, **{f"{c}_spend": v for c, v in spend.items()}})
    sim["facebook_impressions"] = spend["facebook"] / 120 * 1000
    sim["total_revenue"] = base * 0.9
    views = rng.lognormal(10, 0.3, n)
    views[:60] = np.nan
    views[200:203] = np.nan
    precip = rng.gamma(2, 10, n)
    precip[5] = -1
    stg = {
        "wk_y_calibrated_daily": y,
        "wk_pysimmmulator_daily": sim,
        "wk_event_flags_daily": pd.DataFrame({"week_start": weeks.date, "covid__days": covid_days}),
        "wk_festival_weekly": pd.DataFrame({"week_start": weeks.date, "dd_11_11": festival}),
        "wk_weather_daily": pd.DataFrame(
            {
                "week_start": weeks.date,
                "temperature_2m_mean": 28 + 3 * np.sin(2 * np.pi * t / 52.18) + rng.normal(0, 0.5, n),
                "precipitation_sum": precip,
            }
        ),
        "wk_general_interest_daily": pd.DataFrame({"week_start": weeks.date, "wiki_th_views": views}),
        "wk_school_term_weekly": pd.DataFrame(
            {"week_start": weeks.date, "in_term_share": ((weeks.month % 6) > 1).astype(float) * 0.9}
        ),
        "wk_product_category_daily": pd.DataFrame(
            {
                "week_start": np.repeat(weeks.date, 2),
                "category": np.tile(["Fashion", "Beauty & Health"], n),
                "price_index": rng.normal(100, 2, 2 * n),
            }
        ),
    }
    names = list(stg)
    keys = [["category"] if s == "wk_product_category_daily" else [] for s in names]
    sources = {s: s[3:] for s in names}
    meta = {
        "staging_table": pd.DataFrame(
            {"staging_table": names, "category_keys": keys, "source_table": [sources[s] for s in names]}
        ),
        "source": pd.DataFrame(
            {
                "source_key": list(sources.values()),
                "method": ["SIMULATION" if "pysim" in s or "y_cal" in s else "API" for s in sources.values()],
            }
        ),
        "split_config": pd.DataFrame(
            {
                "split_name": ["train", "valid", "test"],
                "start_week": pd.to_datetime(["2015-01-05", "2024-01-01", "2024-12-30"]).date,
                "end_week": pd.to_datetime(["2023-12-25", "2024-12-23", "2025-12-29"]).date,
            }
        ),
    }
    return meta, stg


@pytest.fixture(scope="module")
def staging():
    return synthetic_staging()


@pytest.fixture(scope="module")
def run(staging):
    meta, stg = staging
    return build_features(meta, stg, true_roi={c: 0.5 for c in CHANNELS})


def test_clean_aligns_weeks_and_flags_problems(staging):
    meta, stg = staging
    res = clean(meta, stg)
    w = res.weekly
    assert res.target == ("wk_y_calibrated_daily", "total_revenue_calibrated")
    assert len(w) == len(stg["wk_y_calibrated_daily"]) - 1
    assert set(w["split"]) == {"train", "valid", "test"}
    checks = set(res.report["check"])
    assert {"partial_week", "impossible_value", "ffill_gap", "leading_null"} <= checks
    assert w["weather_daily__precipitation_sum"].min() >= 0
    assert "general_interest_daily__wiki_th_views__imputed" in w
    assert "product_category_daily__price_index__fashion" in w
    roles = res.columns.set_index("column")["role"]
    assert roles["y"] == "target"
    assert (roles[[f"spend_{c}" for c in CHANNELS]] == "media").all()


def test_transform_is_fit_on_train_only(run):
    m = run.transformed.model
    train = m["split"] == "train"
    assert {"y_log", "t", "fourier_sin_1", "fourier_cos_2"} <= set(m.columns)
    assert m.loc[train, "t"].max() == 1
    for c in CHANNELS:
        assert m.loc[train, f"spend_{c}_scaled"].max() == pytest.approx(1.0)
    assert "event_flags_daily__covid__intensity" in m
    assert "festival_weekly__dd_11_11__lead1" in m
    assert "general_interest_daily__wiki_th_views__lag1" in m
    z = run.transformed.params["zscore"]
    col = "weather_daily__temperature_2m_mean"
    assert col in z
    assert m.loc[train, col].mean() == pytest.approx(0, abs=1e-9)
    assert np.exp(m["y_log"]).sum() == pytest.approx(run.cleaned.weekly["y"].sum())


def test_selection_and_final_dataset(run):
    sel, ds = run.selection, run.dataset
    assert sel.rounds["cv_rmse"].is_monotonic_decreasing
    assert set(sel.media_params) == {f"spend_{c}_scaled" for c in CHANNELS}
    assert "true_roi" in sel.roi_recovery
    feats = ds.features.features
    assert not any(f.startswith("school_term_weekly__") for f in feats)
    assert any(f.startswith("general_interest_daily__") for f in feats)
    assert ds.data[feats].notna().all().all()
    assert list(ds.data.columns[:4]) == ["week_start", "split", "y_log", "y_thb"]
    hard = ds.checks[~ds.checks["check"].isin(["identical_columns", "near_duplicate_feature_pairs"])]
    assert (hard["n"] == 0).all()
    assert set(ds.fields["field_name"]) == set(ds.data.columns)


def test_final_feature_list_options(run):
    m = run.transformed.model
    keep_all = final_feature_list(m, None, FinalOptions(drop_groups=[], add_groups=["school_term_weekly"]))
    assert any(f.startswith("school_term_weekly__") for f in keep_all.features)
    dropped = final_feature_list(m, None, FinalOptions(drop_cols=["t"]))
    assert "t" not in dropped.features and "t" in dropped.dropped
    ds = build_dataset(m, dropped, run.transformed.log)
    assert "t" not in ds.data


def test_transform_rejects_non_positive_target(staging):
    meta, stg = staging
    res = clean(meta, stg)
    bad = res.weekly.copy()
    bad.loc[0, "y"] = 0
    with pytest.raises(ValueError, match="log"):
        transform(bad, res.columns, stg)


def test_column_ident_is_short_and_unique():
    used = set()
    long = "x" * 80
    a, b = column_ident(long, used), column_ident(long + "y", used)
    assert len(a) <= 63 and len(b) <= 63 and a != b
    assert column_ident("1st col", used) == "c_1st_col"


@pytest.mark.skipif(not DSN, reason="TEST_DATABASE_URL not set")
def test_publish_writes_mart_and_meta(run):
    name = f"mmo_feat_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(DSN, autocommit=True) as admin:
        admin.execute(f"create database {name}")
    conn = connect(DSN.rsplit("/", 1)[0] + "/" + name)
    try:
        migrate(conn)
        ids = [
            features.publish(conn, run.dataset, run.transformed.log, run.mart_params(), features.PublishOptions())
            for _ in range(2)
        ]
        assert ids[1] > ids[0]
        mart = query_df(conn, "select * from mart.mmm_model_weekly order by week_start")
        assert mart.shape == run.dataset.data.shape
        assert mart["y_thb"].sum() == pytest.approx(run.dataset.data["y_thb"].sum())
        n_valid = query_df(conn, "select count(*) as n from mart.v_model_valid").n[0]
        assert n_valid == (run.dataset.data["split"] == "valid").sum()
        ds = query_df(conn, "select build_id, n_features, params from meta.model_dataset order by build_id")
        assert list(ds.build_id) == ids
        params = ds.params.iloc[-1]
        assert params["transform_params"]["spend_train_max"]
        assert params["selection"]["added_groups"] == FeatureOptions().final.add_groups
        n_feat = query_df(conn, "select count(*) as n from meta.model_feature where build_id = %s", (ids[1],)).n[0]
        assert n_feat == run.dataset.data.shape[1]
    finally:
        conn.close()
        with psycopg.connect(DSN, autocommit=True) as admin:
            admin.execute(f"drop database {name} with (force)")
