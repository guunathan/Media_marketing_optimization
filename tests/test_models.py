import os
import uuid

import numpy as np
import pandas as pd
import psycopg
import pytest

from mmo import cli
from mmo.db import migrate
from mmo.models import CompareOptions, ModelData, compare, save_runs
from mmo.models.compare import select_models
from mmo.models.data import Sources, adstock
from mmo.warehouse.common import connect, query_df

DSN = os.environ.get("TEST_DATABASE_URL")
CHANNELS = ["google_search", "facebook", "instagram", "tiktok", "youtube"]
TRUE_ROI = {"google_search": 2.0, "facebook": 1.2, "instagram": 0.5, "tiktok": 0.1, "youtube": 1.0}


def synthetic_sources(seed=3, n_weeks=300):
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2019-01-07", periods=n_weeks, freq="W-MON")
    t = np.arange(n_weeks)
    split = np.where(weeks.year <= 2022, "train", np.where(weeks.year == 2023, "valid", "test"))
    spend = {c: 2e6 * (1 + 0.6 * np.sin(t / (7 + i)) + rng.uniform(0, 0.4, n_weeks)) for i, c in enumerate(CHANNELS)}
    ads = sum((1 + TRUE_ROI[c]) * adstock(v, 0.3) for c, v in spend.items())
    base = 8e7 * (1 + 0.002 * t) * (1 + 0.08 * np.sin(2 * np.pi * t / 52.18)) * rng.normal(1, 0.01, n_weeks)
    y = base + ads
    smax = {f"spend_{c}": float(v[split == "train"].max()) for c, v in spend.items()}
    mart = pd.DataFrame({"week_start": weeks.date, "split": split, "y_log": np.log(y)})
    for c, v in spend.items():
        mart[f"spend_{c}_scaled"] = v / smax[f"spend_{c}"]
    mart["t"] = t / n_weeks
    mart["sin52_1"] = np.sin(2 * np.pi * t / 52.18)
    mart["cos52_1"] = np.cos(2 * np.pi * t / 52.18)
    mart["general_interest_daily__views"] = rng.normal(0, 1, n_weeks)
    features = [{"column_name": c, "field_name": c} for c in mart.columns if c not in ("week_start", "split", "y_log")]
    exps, truth = [], []
    for i, c in enumerate(CHANNELS):
        for k in range(4):
            start = weeks[20 + 40 * k + 3 * i]
            exps.append(
                {
                    "experiment_id": f"e{i}{k}",
                    "test_type": "geo_holdout",
                    "channel": c,
                    "test_start": start,
                    "test_end": start + pd.Timedelta(days=27),
                    "incremental_roas": 1 + TRUE_ROI[c] + rng.normal(0, 0.1),
                    "iroas_ci_low": 1 + TRUE_ROI[c] - 0.4,
                    "iroas_ci_high": 1 + TRUE_ROI[c] + 0.4,
                }
            )
            truth.append(
                {
                    "experiment_id": f"e{i}{k}",
                    "true_incremental_roas": 1 + TRUE_ROI[c],
                    "true_roas_all_period": 1 + TRUE_ROI[c],
                }
            )
    params = {"transform_params": {"spend_train_max": smax}, "selection": {"added_groups": ["general_interest_daily"]}}
    return Sources(
        mart=mart,
        build_id=1,
        features_meta=features,
        params=params,
        true_roi_db=dict(TRUE_ROI),
        experiments=pd.DataFrame(exps),
        experiment_truth=pd.DataFrame(truth),
        ads_true=pd.Series(ads, index=pd.DatetimeIndex(weeks)),
    )


@pytest.fixture(scope="module")
def data():
    return ModelData(synthetic_sources())


@pytest.fixture(scope="module")
def result(data):
    return compare(data, CompareOptions(models=["seasonal_naive", "ridge_log_mmm", "hybrid_nls_lift"]))


def test_model_data_shapes(data):
    assert data.chan == CHANNELS
    assert set(data.feature_sets) == {"fs40", "fs33"}
    assert "general_interest_daily__views" in data.feature_sets["fs40"]
    assert "general_interest_daily__views" not in data.feature_sets["fs33"]
    assert data.true_roi == TRUE_ROI
    assert data.tr.sum() and data.va.sum() and data.te.sum()
    smax = synthetic_sources().params["transform_params"]["spend_train_max"]
    assert np.allclose(data.spend_thb[data.tr].max().values, [smax[f"spend_{c}"] for c in CHANNELS])


def test_lift_tests_matched_to_weeks(data):
    assert len(data.lift_all) == 20
    e = data.lift_all[0]
    assert len(e["W"]) == 4 and e["se"] == pytest.approx(0.8 / 3.92)
    assert all(t["W"].max() < data.idx[data.va].min() for t in data.lift_tests(data.tr))


def test_naive_never_reads_forecast_block(data):
    src = data.naive_index(data.va)
    assert (src < data.idx[data.va].min()).all()


def test_compare_light_models(result, data):
    lb = result.leaderboard
    assert {"seasonal_naive", "ridge_log_mmm", "hybrid_nls_lift"} <= set(lb["model"])
    assert result.best_forecast in result.models
    assert np.isfinite(result.naive_valid_mape) and np.isfinite(result.naive_test_mape)
    assert len(result.predictions) == data.n
    hyb = result.roi[(result.roi["model"] == "hybrid_nls_lift") & (result.roi["feature_set"] == "fs33")]
    assert len(hyb) == len(CHANNELS)
    assert hyb["abs_err"].mean() < 1.0
    assert result.selection(build_id=1)["locked_before_test"] is True


def test_budget_rule_requires_contrib_and_convergence():
    lb = pd.DataFrame(
        [
            {"model": "seasonal_naive", "feature_set": "-", "valid_MAPE_%": 10.0},
            {
                "model": "ridge_log_mmm",
                "feature_set": "fs40",
                "valid_MAPE_%": 5.0,
                "ROI_MAE": 0.1,
                "total_ads_contrib_vs_true": 5.0,
            },
            {
                "model": "pymc_marketing_lift",
                "feature_set": "fs33",
                "valid_MAPE_%": 6.0,
                "ROI_MAE": 0.5,
                "total_ads_contrib_vs_true": 1.1,
                "converged": False,
            },
            {
                "model": "hybrid_nls_lift",
                "feature_set": "fs33",
                "valid_MAPE_%": 8.0,
                "ROI_MAE": 0.3,
                "total_ads_contrib_vs_true": 0.9,
            },
        ]
    )
    lb["converged"] = lb["converged"].fillna(True).astype(bool)

    class Fitted:
        def __init__(self, has_roi):
            self.has_roi = has_roi

    models = {(r.model, r.feature_set): Fitted(r.model != "seasonal_naive") for r in lb.itertuples()}
    out, naive, best_forecast, best_budget = select_models(lb, models, CompareOptions())
    assert naive == 10.0
    assert best_forecast == ("ridge_log_mmm", "fs40")
    assert best_budget == ("hybrid_nls_lift", "fs33")


def test_cli_rejects_unknown_model(capsys):
    assert cli.main(["train", "--dsn", "postgresql://x@localhost:1/x", "--models", "nope"]) == 2
    assert "nope" in capsys.readouterr().err


@pytest.fixture
def pg_conn():
    if not DSN:
        pytest.skip("TEST_DATABASE_URL not set")
    name = f"mmo_models_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(DSN, autocommit=True) as admin:
        admin.execute(f'create database "{name}"')
    dsn = DSN.rsplit("/", 1)[0] + "/" + name
    conn = connect(dsn)
    try:
        yield conn
    finally:
        conn.close()
        with psycopg.connect(DSN, autocommit=True) as admin:
            admin.execute(f'drop database "{name}" with (force)')


def test_save_runs_is_idempotent(pg_conn, data, result):
    migrate(pg_conn)
    pg_conn.execute("insert into meta.model_dataset (build_id, mart_table) values (1, 'mart.mmm_model_weekly')")
    pg_conn.commit()
    first = save_runs(pg_conn, data, result)
    second = save_runs(pg_conn, data, result)
    assert first == second
    runs = query_df(pg_conn, "select run_id, model_name, feature_set, selected_as from model.training_run")
    assert len(runs) == len(result.leaderboard)
    tags = {t for v in runs["selected_as"].dropna() for t in v}
    assert "best_forecast" in tags and tags <= {"best_forecast", "best_budget"}
    n_roi = query_df(pg_conn, "select count(*) as n from model.channel_roi")["n"].iloc[0]
    assert n_roi == len(result.roi)
    n_pred = query_df(pg_conn, "select count(*) as n from model.weekly_prediction")["n"].iloc[0]
    assert n_pred > 0
