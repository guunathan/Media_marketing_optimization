import copy
import os
import uuid
import warnings

import numpy as np
import pandas as pd
import psycopg
import pytest

from mmo import cli
from mmo.db import migrate
from mmo.optimize import OptimizeOptions, Optimizer, TruthOptions, build_truth, save_optimizer, true_revenue
from mmo.optimize.core import project
from mmo.optimize.truth import truth_window
from mmo.warehouse.common import connect, query_df

DSN = os.environ.get("TEST_DATABASE_URL")
CHANNELS = ["google_search", "facebook", "instagram", "tiktok", "youtube"]


class StubResponse:
    def __init__(self, n_weeks=160, seed=1):
        rng = np.random.default_rng(seed)
        self.S = rng.uniform(1e5, 1e6, (n_weeks, len(CHANNELS)))
        self.split = np.array(["train"] * 100 + ["valid"] * 30 + ["test"] * 30)
        self.chcols = [f"ch_{c}" for c in CHANNELS]
        self.pick = np.arange(40)
        self.beta = rng.uniform(1e6, 5e6, (40, len(CHANNELS))) * np.array([3, 2, 1, 0.5, 1.5])
        self.k = np.full(len(CHANNELS), 3e6)
        self.roi_train = [1.0, 0.8, 0.3, 0.1, 0.5]
        self.mmm = None

    def window(self, rows, tail_weeks):
        return {"spend_win": self.S[rows].sum(0), "rows": rows}

    def draws(self, budget, mw, idx=None):
        b = self.beta if idx is None else self.beta[idx]
        return (b * np.tanh(np.asarray(budget, float) / self.k)).sum(1)

    def grad(self, budget, mw, idx=None):
        b = self.beta if idx is None else self.beta[idx]
        return (b / self.k * (1 - np.tanh(np.asarray(budget, float) / self.k) ** 2)).mean(0)


@pytest.fixture(scope="module")
def optimizer():
    r = StubResponse()
    weeks = pd.date_range("2020-01-06", periods=len(r.split), freq="W-MON")
    o = OptimizeOptions(de={"maxiter": 30, "popsize": 10, "tol": 1e-8, "seed": 42}, bag_draws=10, greedy_steps=100)
    return Optimizer(r, weeks, CHANNELS, options=o)


@pytest.fixture(scope="module")
def result(optimizer):
    return optimizer.run(model_key=("stub", "fs33"))


def test_project_keeps_budget_and_bounds():
    lo, hi = np.zeros(3), np.array([5.0, 5.0, 5.0])
    b = project([10.0, 0.0, 0.0], lo, hi, 9.0)
    assert b.sum() == pytest.approx(9.0)
    assert (b <= hi + 1e-9).all() and (b >= lo - 1e-9).all()


def test_every_method_spends_the_whole_budget(result):
    sel = result.results[result.results["window"] == "valid"]
    shares = sel[[f"share_{c}" for c in CHANNELS]].sum(axis=1)
    assert np.allclose(shares, 1.0)
    assert "pymc_marketing_opt" not in set(sel["method"])
    assert {"current_split", "slsqp_mean", "greedy_marginal"} <= set(sel["method"])


def test_model_based_methods_beat_current_split(result):
    sel = result.results[result.results["window"] == "valid"].set_index("method")
    assert sel.loc["slsqp_mean", "model_rev_mean"] >= sel.loc["current_split", "model_rev_mean"]
    assert sel.loc["slsqp_mean", "model_rev_mean"] >= sel.loc["equal_split", "model_rev_mean"]


def test_champion_without_truth_uses_model_p10(result):
    assert result.rule_metric == "model_rev_p10"
    assert result.truth_check["ok"] is False
    sel = result.results[result.results["window"] == "valid"]
    assert result.champion in set(sel["method"])


def test_final_plan_rounds_to_whole_baht(result):
    plan = result.final_plan
    total = plan[plan["channel"] == "TOTAL"].iloc[0]
    rest = plan[plan["channel"] != "TOTAL"]
    assert rest["budget_thb"].sum() == total["budget_thb"] == result.plan_budget_thb
    assert rest["share_%"].sum() == pytest.approx(100.0)


def test_tie_goes_to_the_simpler_method(optimizer):
    df = pd.DataFrame(
        {
            "method": ["de_mean", "slsqp_mean", "current_split"],
            "model_rev_p10": [100.0, 99.95, 90.0],
            "true_rev": [np.nan] * 3,
            "eligible": [True] * 3,
        }
    )
    assert optimizer.pick_champion(df) == ("slsqp_mean", "model_rev_p10")


def test_cli_rejects_unknown_method(capsys):
    assert cli.main(["optimize", "--dsn", "postgresql://x@localhost:1/x", "--methods", "nope"]) == 2
    assert "nope" in capsys.readouterr().err


@pytest.fixture(scope="module")
def simulated():
    pytest.importorskip("pysimmmulator")
    from mmo.optimize.truth import simulate_conversions
    from mmo.simulation.simulator import make_simulator

    o = TruthOptions()
    base = make_simulator()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = base(random_seed=o.seed).run_with_config(config=copy.deepcopy(o.sim_config)).df.reset_index()
    raw.columns = [c.lower() for c in raw.columns]
    simdf = simulate_conversions(o)
    conv = simdf[[c for c in simdf.columns if c.endswith("_conversions")]].sum(axis=1) * 500
    days = simdf.index
    wk = conv.groupby(days - pd.to_timedelta(days.dayofweek, unit="D")).agg(["sum", "size"])
    ads = wk[wk["size"] == 7]["sum"]
    return raw, ads, simdf, o


def test_truth_rebuilds_simulator_revenue(simulated):
    raw, ads, simdf, o = simulated
    truth, why = build_truth(raw, ads, CHANNELS, o, simdf=simdf)
    assert truth is not None, why
    assert truth["rpc"] == pytest.approx(500, rel=1e-6)
    assert truth["check_mape"] < 1e-6
    weeks = ads.index
    rows = np.arange(200, 252)
    tw = truth_window(truth, weeks, rows, tail_weeks=0)
    rev = true_revenue(truth, tw["spend_win"], tw)
    assert rev == pytest.approx(ads.iloc[rows].sum(), rel=0.01)
    assert true_revenue(truth, tw["spend_win"] * 0, tw) < rev


def test_truth_refuses_a_different_simulation(simulated):
    raw, ads, simdf, o = simulated
    other = simdf.copy()
    other["Facebook_spend"] = other["Facebook_spend"] * 1.1
    truth, why = build_truth(raw, ads, CHANNELS, o, simdf=other)
    assert truth is None and "spend" in why


@pytest.fixture
def pg_conn():
    if not DSN:
        pytest.skip("TEST_DATABASE_URL not set")
    name = f"mmo_opt_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(DSN, autocommit=True) as admin:
        admin.execute(f'create database "{name}"')
    conn = connect(DSN.rsplit("/", 1)[0] + "/" + name)
    try:
        yield conn
    finally:
        conn.close()
        with psycopg.connect(DSN, autocommit=True) as admin:
            admin.execute(f'drop database "{name}" with (force)')


def test_save_optimizer_is_idempotent(pg_conn, result):
    migrate(pg_conn)
    first = save_optimizer(pg_conn, result, None, CHANNELS, notes="test")
    second = save_optimizer(pg_conn, result, None, CHANNELS, notes="test")
    assert first == second
    n = query_df(pg_conn, "select count(*) as n from model.optimizer_result")["n"].iloc[0]
    assert n == len(result.results)
    plan = query_df(pg_conn, "select channel, budget_thb, champion from model.v_final_plan order by channel")
    assert sorted(plan["channel"]) == sorted(CHANNELS)
    assert plan["budget_thb"].sum() == result.plan_budget_thb
    assert set(plan["champion"]) == {result.champion}
