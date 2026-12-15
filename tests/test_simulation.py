import copy

import numpy as np
import pandas as pd
import pytest
import requests
from fakes import FakeSession, kaggle_conversion_data, sec_edgar, statcounter, wikimedia

import mmo.simulation as simulation
from mmo.ingestion import population, wikipedia
from mmo.simulation import market_cost, simulator
from mmo.simulation.config import CONFIG

SEC = {"session": FakeSession(sec_edgar), "sleep": lambda s: None}


def small_config(years=2):
    cfg = copy.deepcopy(CONFIG)
    cfg["basic_params"]["years"] = years
    return cfg


def test_search_cpc_multiplier_has_mean_one():
    m = market_cost.search_daily_cpc_multiplier("2015-01-01", "2025-12-31")
    assert m.index.is_monotonic_increasing
    assert abs(m.mean() - 1) < 1e-9
    assert (m > 0).all()


def test_meta_quarterly_from_fake_sec(tmp_path):
    f = market_cost.build_meta_market_cost_quarterly("a@b.org", cache_dir=tmp_path, **SEC)
    assert f["price_index"].notna().sum() > 40
    assert f["available_from"].is_monotonic_increasing


def test_meta_requires_real_contact_email(tmp_path):
    with pytest.raises(ValueError, match="contact_email"):
        market_cost.meta_quarterly_from_sec("", cache_dir=tmp_path)


def test_scalers_change_prices_but_not_spend(tmp_path):
    opts = simulator.SimulationOptions(
        config=small_config(), contact_email="a@b.org", sec_kwargs={**SEC, "cache_dir": tmp_path}
    )
    scaled = simulator.run(opts)
    plain = simulator.run(
        simulator.SimulationOptions(config=small_config(), meta_cpm_scaler=False, search_cpc_scaler=False)
    )
    spend = [c for c in scaled["df_raw"].columns if c.endswith("_spend")]
    np.testing.assert_allclose(scaled["df_raw"][spend].values, plain["df_raw"][spend].values)
    for ch in ["TikTok", "YouTube"]:
        assert scaled["roi"][ch] == pytest.approx(plain["roi"][ch])
    assert scaled["df_raw"]["Facebook_impressions"].sum() != plain["df_raw"]["Facebook_impressions"].sum()
    assert scaled["df"].notna().all().all()


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(requests, "get", FakeSession(statcounter).get)
    ns = population.build(live=False)
    ns.update(wikipedia.branded_search(wikipedia.Client(FakeSession(wikimedia), sleep=lambda s: None)))
    ns["ds7"] = {"KAG_conversion_data.csv": kaggle_conversion_data()}
    cache = tmp_path_factory.mktemp("sec")
    opts = simulator.SimulationOptions(contact_email="a@b.org", sec_kwargs={**SEC, "cache_dir": cache})
    try:
        yield simulation.run(ns, opts)
    finally:
        mp.undo()


def test_full_chain_builds_every_table(full_run):
    expected = [
        "ad_campaign_df", "campaign_budget_daily_df", "cost_metrics_daily_df", "vat_fees_daily_df",
        "reach_frequency_daily_df", "funnel_events_daily_df", "orders_revenue_daily_df", "profit_daily_df",
        "experiment_results_df", "y_calibrated_daily_df", "config_check_df",
    ]  # fmt: skip
    for name in expected:
        assert isinstance(full_run[name], pd.DataFrame) and not full_run[name].empty, name
    assert set(full_run["roi"].index) == {"Facebook", "Instagram", "TikTok", "YouTube", "Google_Search"}


def test_target_y_covers_simulated_days(full_run):
    y = full_run["y_calibrated_daily_df"]
    assert pd.to_datetime(y["date"]).is_unique
    assert len(y) == len(full_run["df"])


def test_lift_experiments_use_calibrated_target(full_run):
    assert full_run["LX_REVENUE_BASE_USED"].startswith("y_calibrated")
    r = full_run["experiment_results_df"]
    assert {"incremental_roas", "true_incremental_roas", "iroas_ci_low", "iroas_ci_high"} <= set(r.columns)
