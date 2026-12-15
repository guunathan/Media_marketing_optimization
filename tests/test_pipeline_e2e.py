import functools
import os
import uuid

import psycopg
import pytest
import requests
from fakes import FakeSession, eppo_p09, kaggle_conversion_data, router

from mmo import cli, features, ingestion, pipeline
from mmo.db import migrate
from mmo.ingestion import fuel_price, pm25, population, weather, wikipedia
from mmo.simulation import simulator
from mmo.warehouse import LoadOptions, StagingOptions, build, load_raw, validate
from mmo.warehouse.common import connect

DSN = os.environ.get("TEST_DATABASE_URL")
PUBLIC = [s for s in ingestion.SOURCES if s != "kaggle"]


def no_sleep(_seconds):
    return None


@pytest.fixture(scope="module")
def offline(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    session = FakeSession(router)
    client = wikipedia.Client(session, sleep=no_sleep)
    mp.setattr(requests, "get", session.get)
    mp.setattr(weather, "build", functools.partial(weather.build, end="2025-12-31", sleep=no_sleep, delay=0))
    mp.setattr(pm25, "build", functools.partial(pm25.build, sleep=no_sleep))
    mp.setattr(population, "build", functools.partial(population.build, delay=0))
    mp.setattr(fuel_price, "build", functools.partial(fuel_price.build, raw=eppo_p09(range(2014, 2026))))
    for name in ("branded_search", "competitor_interest", "general_interest"):
        mp.setattr(wikipedia, name, functools.partial(getattr(wikipedia, name), client))
    opts = simulator.SimulationOptions(
        contact_email="a@b.org",
        sec_kwargs={"session": session, "sleep": no_sleep, "cache_dir": tmp_path_factory.mktemp("sec")},
    )
    mp.setattr(simulator, "SimulationOptions", lambda: opts)
    mp.chdir(tmp_path_factory.mktemp("work"))
    yield
    mp.undo()


@pytest.fixture(scope="module")
def ns(offline):
    start = {"ds7": {"KAG_conversion_data.csv": kaggle_conversion_data()}}
    return pipeline.collect_all(PUBLIC, simulation_options=simulator.SimulationOptions(), ns=start)


def test_catalog_registers_public_and_simulated_tables(ns):
    cat = ns["data_catalog_df"].set_index("table_name")
    for name in ["hol_daily", "pm25_daily_df", "general_interest_daily_df", "df", "experiment_results_df"]:
        assert cat.loc[name, "registered"] == 1, name
    assert cat.loc["y_calibrated_daily_df", "is_synthetic"] == 1
    assert cat.loc["pm25_daily_df", "grain"] == "daily"
    assert len(ns["anomaly_summary_df"]) > 0


def test_cli_rejects_unknown_source(capsys):
    assert cli.main(["ingest", "--sources", "nope", "--dry-run"]) == 2
    assert "unknown sources" in capsys.readouterr().err


@pytest.mark.skipif(not DSN, reason="TEST_DATABASE_URL not set")
def test_ingest_load_stage_validate_features(ns):
    name = f"mmo_e2e_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(DSN, autocommit=True) as admin:
        admin.execute(f"create database {name}")
    conn = connect(DSN.rsplit("/", 1)[0] + "/" + name)
    try:
        migrate(conn)
        load_id = load_raw(conn, ns, LoadOptions(upload_files=False))
        status, n_loaded = conn.execute(
            "select status, n_loaded from meta.load_run where load_id = %s", (load_id,)
        ).fetchone()
        assert status == "success"
        assert n_loaded >= 50
        assert build(conn, StagingOptions(build_mart=False)) == {"staging": "success"}
        report = validate(conn)
        assert report.attrs["n_error"] == 0, report[~report.passed & (report.severity == "ERROR")].to_string()
        run = features.run(conn)
        assert run.build_id is not None
        assert run.cleaned.target[0] == "wk_y_calibrated_daily"
        n = conn.execute("select count(*) from mart.mmm_model_weekly").fetchone()[0]
        assert n == len(run.dataset.data) > 500
        assert "true_roi" in run.selection.roi_recovery
    finally:
        conn.close()
        with psycopg.connect(DSN, autocommit=True) as admin:
            admin.execute(f"drop database {name} with (force)")


def test_cli_dry_run_lists_registered_tables(ns, monkeypatch, capsys):
    monkeypatch.setattr(pipeline, "collect_all", lambda sources, simulate=True: ns)
    assert cli.main(["ingest", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "registered" in out
    assert "experiment_results_df" in out
