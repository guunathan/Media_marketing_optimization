import os
import uuid

import psycopg
import pytest
from warehouse_data import make_namespace

from mmo.db import migrate
from mmo.warehouse import LoadOptions, StagingOptions, build, load_raw, validate
from mmo.warehouse.common import connect

DSN = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DSN, reason="TEST_DATABASE_URL not set")


@pytest.fixture()
def conn():
    name = f"mmo_test_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(DSN, autocommit=True) as admin:
        admin.execute(f"create database {name}")
    dsn = DSN.rsplit("/", 1)[0] + "/" + name
    c = connect(dsn)
    try:
        yield c
    finally:
        c.close()
        with psycopg.connect(DSN, autocommit=True) as admin:
            admin.execute(f"drop database {name} with (force)")


def test_load_stage_mart_validate(conn):
    migrate(conn)
    ns = make_namespace()
    load_id = load_raw(conn, ns, LoadOptions(upload_files=False))
    status = conn.execute("select status, n_loaded from meta.load_run where load_id = %s", (load_id,)).fetchone()
    assert status == ("success", 9)

    result = build(conn, StagingOptions(build_mart=True))
    assert result == {"staging": "success", "mart": "success"}

    staged = dict(conn.execute("select source_table, status from meta.staging_table").fetchall())
    assert staged["pysimmmulator_daily"] == "built"
    assert staged["fuel_price_monthly"] == "built"
    assert staged["ctr_benchmark"] == "skipped"

    keys = conn.execute(
        "select category_keys from meta.staging_table where source_table = 'fuel_price_monthly'"
    ).fetchone()[0]
    assert keys == ["fuel_type"]

    weeks, splits = conn.execute("select count(*), count(distinct split) from mart.mmm_weekly").fetchone()
    assert weeks > 150
    assert splits == 3

    raw_total = conn.execute(
        "select sum(total_revenue) from raw.pysimmmulator_daily "
        "where date >= (select min(week_start) from mart.mmm_weekly) "
        "and date < (select max(week_start) + 7 from mart.mmm_weekly)"
    ).fetchone()[0]
    mart_total = conn.execute("select sum(target_revenue) from mart.mmm_weekly").fetchone()[0]
    assert abs(float(raw_total) - float(mart_total)) < 1e-3

    report = validate(conn)
    assert report.attrs["n_error"] == 0
    assert report.attrs["status"] in ("pass", "warn")
    assert set(report.layer) >= {"raw", "staging", "mart", "db"}


def test_reload_is_idempotent(conn):
    migrate(conn)
    ns = make_namespace()
    load_raw(conn, ns, LoadOptions(upload_files=False))
    load_raw(conn, ns, LoadOptions(upload_files=False))
    n = conn.execute("select count(*) from raw.pysimmmulator_daily").fetchone()[0]
    assert n == len(ns["df"])
