import pandas as pd
from warehouse_data import make_namespace

from mmo.warehouse.common import ident
from mmo.warehouse.load_raw import LoadOptions, build_worklist, prepare, raw_table_name
from mmo.warehouse.staging import choose_keys, column_rules, expand_to_daily, to_weekly


def test_ident_is_postgres_safe():
    assert ident("Total Revenue (THB)") == "total_revenue_thb"
    assert ident("2024 sales") == "c_2024_sales"
    long = ident("x" * 80)
    assert len(long) == 63


def test_raw_table_names():
    assert raw_table_name("df") == "pysimmmulator_daily"
    assert raw_table_name("fuel_price_monthly_df") == "fuel_price_monthly"
    assert raw_table_name("ds1[mmm_data.csv]", "Kaggle someone/mmm-data") == "kaggle_someone_mmm_data"


def test_worklist_skips_unregistered_and_adds_meta_tables():
    ns = make_namespace()
    ns["data_catalog_df"].loc[ns["data_catalog_df"].table_name == "ctr_benchmark_df", "registered"] = 0
    items = build_worklist(ns, LoadOptions())
    names = {(i["schema"], i["table"]) for i in items}
    assert ("raw", "ctr_benchmark") not in names
    assert ("meta", "data_catalog_snapshot") in names
    assert ("meta", "anomaly_flag") in names


def test_prepare_maps_types():
    df = pd.DataFrame(
        {
            "Day": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "_hidden": [1, 2],
            "flag": [True, False],
            "obj": [{"a": 1}, None],
        }
    )
    frame, cols = prepare(df)
    assert [(c, t) for c, _, t in cols] == [
        ("day", "date"),
        ("hidden", "bigint"),
        ("flag", "boolean"),
        ("obj", "jsonb"),
    ]
    assert frame["day"].tolist() == ["2024-01-01", "2024-01-02"]


def test_weekly_rules_sum_mean_and_flags():
    days = pd.date_range("2024-01-01", periods=14, freq="D")
    df = pd.DataFrame({"date": days, "spend": [1.0, 3.0] * 7, "price_index": 2.0, "is_holiday": [1] + [0] * 13})
    rules = column_rules(df, "t", "date", [], False, False, {})
    assert rules["spend"][0] == "sum"
    assert rules["price_index"][0] == "mean"
    assert rules["is_holiday"][0] == "flag"
    w, _ = to_weekly(df, "date", [], rules, False)
    assert w["week_start"].dt.day_of_week.eq(0).all()
    assert w["spend"].tolist() == [13.0, 15.0]
    assert w["price_index"].tolist() == [2.0, 2.0]
    assert w["is_holiday__days"].tolist() == [1.0, 0.0]


def test_monthly_spread_keeps_totals():
    df = pd.DataFrame({"month": pd.to_datetime(["2024-01-01", "2024-02-01"]), "budget": [310.0, 290.0]})
    rules = {"budget": ("sum", "")}
    daily = expand_to_daily(df, "month", [], rules)
    assert abs(daily["budget"].sum() - 600.0) < 1e-9
    jan = daily[daily["month"] < "2024-02-01"]
    assert len(jan) == 31
    assert abs(jan["budget"].sum() - 310.0) < 1e-9


def test_choose_keys_finds_category():
    df = pd.DataFrame({"d": pd.to_datetime(["2024-01-01"] * 2), "kind": ["a", "b"], "v": [1, 2]})
    assert choose_keys(df, "d") == ["kind"]
