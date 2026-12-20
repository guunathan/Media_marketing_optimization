import os
import uuid

import numpy as np
import pandas as pd
import psycopg
import pytest
from test_models import synthetic_sources
from test_optimize import CHANNELS, StubResponse

from mmo import report
from mmo.db import migrate
from mmo.models import CompareOptions, ModelData, compare, save_runs
from mmo.optimize import OptimizeOptions, Optimizer, save_optimizer
from mmo.warehouse.common import connect

DSN = os.environ.get("TEST_DATABASE_URL")


def synthetic_report():
    lb = pd.DataFrame(
        {
            "model_name": ["ridge_log_mmm", "seasonal_naive", "pymc_marketing_lift"],
            "feature_set": ["fs40", "-", "fs33"],
            "valid_MAPE_%": [3.0, 13.5, 4.6],
            "test_MAPE_%": [7.2, 16.2, 4.1],
            "train_ROI_MAE": [8.5, np.nan, 1.0],
        }
    )
    weeks = pd.date_range("2024-01-01", periods=104, freq="W-MON")
    y = 1e8 * (1 + 0.1 * np.sin(np.arange(104) / 8))
    pred = pd.DataFrame(
        {
            "model_name": "ridge_log_mmm",
            "feature_set": "fs40",
            "week_start": weeks,
            "split": ["valid"] * 52 + ["test"] * 52,
            "y_thb": y,
            "pred_thb": y * 1.02,
        }
    )
    roi = pd.DataFrame(
        {
            "channel": CHANNELS,
            "model_roi": [0.3, 0.9, 0.3, -0.2, 0.4],
            "roi_p05": [0.1, 0.7, 0.1, -0.4, 0.0],
            "roi_p95": [0.5, 1.1, 0.5, 0.0, 0.8],
            "true_roi": [2.0, 1.2, 0.6, 0.1, 1.0],
        }
    )
    opt = pd.DataFrame(
        {
            "window_name": "test",
            "method": ["current_split", "slsqp_mean", "oracle_truth", "equal_split"],
            "true_lift_pct": [0.0, 5.6, 60.0, -3.9],
            "is_champion": [False, True, False, False],
        }
    )
    plan = pd.DataFrame(
        {"channel": CHANNELS, "budget_thb": [5e7, 4e7, 1e7, 0, 1e7], "current_thb": [4e7, 2e7, 2e7, 2e7, 1e7]}
    )
    run = pd.Series({"model_name": "pymc_marketing_lift", "feature_set": "fs33"})
    return report.ReportData(lb, pred, roi, run, opt, plan, pd.Series({"select_window": "valid"}))


def test_render_writes_every_chart(tmp_path):
    pytest.importorskip("matplotlib")
    paths = report.render(synthetic_report(), tmp_path)
    assert set(paths) == {"model_leaderboard", "forecast", "roi_vs_truth", "optimizer_methods", "final_plan"}
    assert all(p.stat().st_size > 10_000 for p in paths.values())


def test_summary_markdown_lists_models_and_plan():
    md = report.summary_markdown(synthetic_report())
    assert "| pymc_marketing_lift | fs33 | 4.6% | 4.1% | 1.00 |" in md
    assert "| tiktok | 20,000,000 | 0 |" in md


@pytest.fixture
def pg_conn():
    if not DSN:
        pytest.skip("TEST_DATABASE_URL not set")
    name = f"mmo_report_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(DSN, autocommit=True) as admin:
        admin.execute(f'create database "{name}"')
    conn = connect(DSN.rsplit("/", 1)[0] + "/" + name)
    try:
        yield conn
    finally:
        conn.close()
        with psycopg.connect(DSN, autocommit=True) as admin:
            admin.execute(f'drop database "{name}" with (force)')


def test_load_reads_saved_runs(pg_conn):
    migrate(pg_conn)
    pg_conn.execute("insert into meta.model_dataset (build_id, mart_table) values (1, 'mart.mmm_model_weekly')")
    pg_conn.commit()
    d = ModelData(synthetic_sources())
    res = compare(d, CompareOptions(models=["seasonal_naive", "hybrid_nls_lift"]))
    save_runs(pg_conn, d, res)
    r = StubResponse()
    weeks = pd.date_range("2020-01-06", periods=len(r.split), freq="W-MON")
    o = OptimizeOptions(de={"maxiter": 10, "popsize": 5, "tol": 1e-8, "seed": 42}, bag_draws=3, greedy_steps=50)
    save_optimizer(pg_conn, Optimizer(r, weeks, CHANNELS, options=o).run(), None, CHANNELS)

    data = report.load(pg_conn)
    assert set(data.leaderboard["model_name"]) == {"seasonal_naive", "hybrid_nls_lift"}
    assert len(data.predictions) > 0 and len(data.roi) == len(CHANNELS)
    assert len(data.plan) == len(CHANNELS) and len(data.optimizer) > 0
