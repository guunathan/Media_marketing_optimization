# Media Mix Modelling & Ad Budget Optimisation (Thailand)

[![ci](https://github.com/guunathan/media_marketing_optimization/actions/workflows/ci.yml/badge.svg)](https://github.com/guunathan/media_marketing_optimization/actions/workflows/ci.yml)

End-to-end project that splits a fixed ad budget across Facebook, Instagram, TikTok, YouTube and Google Search to maximise ROI for a Thai e-commerce shop. It covers both halves of the work:

- **Data engineering**: collect 40 public and simulated datasets, load them into a layered Postgres warehouse on Supabase (`meta` → `raw` → `staging` → `mart` → `model`), validate every load, version the schema with migrations.
- **Data science**: clean and transform weekly features without leakage, compare 10 media mix models against a seasonal-naive baseline, check estimated ROI against the simulator's true ROI, then search for the best budget split with 10 optimisation methods.

> All sales and ad-spend data is **simulated** with [PySiMMMulator](https://pypi.org/project/pysimmmulator/) and calibrated to public Thai benchmarks. Context features (holidays, weather, PM2.5, fuel price, school terms, paydays, online interest, population) are real public data. Because the simulator knows the true effect of each channel, every model can be scored on whether it recovers the truth, not only on forecast error.

## Architecture

```mermaid
flowchart LR
    subgraph DE["Data engineering"]
        S["Public sources<br/>APIs, Kaggle, PySiMMMulator"] --> I["mmo ingest<br/>collect + simulate + catalog"]
        I --> R[("raw<br/>1 table per source")]
        R -->|validate| ST[("staging<br/>weekly, Monday")]
        ST --> F["mmo features<br/>clean, transform, select"]
        F --> M[("mart<br/>model dataset")]
    end
    subgraph DS["Data science"]
        M --> T["Train 10 models<br/>scored vs true ROI"]
        T --> O["Budget optimiser<br/>THB per channel"]
        O --> MO[("model<br/>runs, metrics, plans")]
        MO --> RES["Results"]
    end
```

| Layer | Holds | Built by |
|---|---|---|
| `meta` | source registry, load and build runs, validation results, train/valid/test split | migrations + loaders |
| `raw` | one table per source, exactly as collected, with load id and extraction time | `mmo ingest` |
| `staging` | every raw table aligned to Monday weeks (Asia/Bangkok), aggregation rule logged per column | `mmo stage` |
| `mart` | model-ready weekly dataset (`mmm_model_weekly`) with train/valid/test views; every column documented in `meta.model_feature` | `mmo features` |
| `model` | training runs, metrics, ROI per channel, weekly predictions, optimiser plans (`v_final_plan`); fitted PyMC models as `.nc` files in Supabase Storage | `mmo train --save`, `mmo optimize --save` |

## Repository layout

```
├── src/mmo/              Python package: ingestion, simulation, catalog, warehouse, features, models, optimize, CLI
├── sql/migrations/       versioned warehouse schema, applied with `mmo migrate`
├── notebooks/            thin Colab notebooks that install the package and call it (pipeline, models, optimiser)
├── docs/                 data sources (all 40 datasets), feature pipeline, model comparison, budget optimiser
├── tests/                unit tests, mocked-API tests, end-to-end pipeline test on Postgres 16
├── .github/workflows/    ci.yml: lint + tests on every push; pipeline.yml: weekly ingest -> validate -> staging -> features -> train -> report
├── Makefile
└── pyproject.toml
```

## Quickstart

```bash
git clone https://github.com/guunathan/media_marketing_optimization.git
cd media_marketing_optimization
make setup                 # pip install -e ".[dev,collect]"
cp .env.example .env       # fill in SUPABASE_DB_URL
make test
mmo migrate                # create or update the warehouse schemas
mmo status
mmo ingest --dry-run       # collect public data, simulate, build the data catalog (no database writes)
mmo ingest                 # same, then load every registered table into raw
mmo stage                  # raw -> weekly staging (add --mart for the model dataset)
mmo validate               # 70+ data quality checks, exit 1 on any ERROR
mmo features --out reports # clean, transform, select features, publish mart.mmm_model_weekly
mmo train --save           # compare the fast models vs seasonal naive, save runs to schema model
mmo optimize --run-id 42 --save  # split the budget with a saved PyMC-Marketing model, save the plan
mmo report --out docs/img  # result charts and a summary table from schema model
```

In Google Colab:

```python
!pip install -q "mmo[collect,model] @ git+https://github.com/guunathan/media_marketing_optimization.git"
```

Then collect, simulate and load everything from a notebook, keeping every table as a notebook variable:

```python
from mmo.pipeline import collect_all
from mmo.warehouse import load_raw
from mmo.warehouse.common import connect

collect_all(ns=globals())
conn = connect()
load_raw(conn, globals())
```

Bayesian models are slow on two CPUs, so they run in Colab with the same package ([`notebooks/02_models.ipynb`](notebooks/02_models.ipynb)):

```python
from mmo.models import CompareOptions, compare, load_model_data, save_model_files, save_runs

d = load_model_data(conn)
res = compare(d, CompareOptions(focus=("pymc_marketing_lift", "fs33")))
run_ids = save_runs(conn, d, res)
save_model_files(conn, res, run_ids)
```

The budget optimiser then loads the saved model ([`notebooks/03_budget_optimizer.ipynb`](notebooks/03_budget_optimizer.ipynb)):

```python
from mmo import models, optimize

resp = optimize.ModelResponse.from_mmm(models.load_model(conn, run_id), d)
truth, check = optimize.prepare_truth(conn, d.chan)
res = optimize.optimize(d, resp, truth=truth, truth_check=check)
optimize.save_optimizer(conn, res, run_id, d.chan)
```

Secrets are read from environment variables, then Colab Secrets, then a local `.env` file. Nothing secret is stored in the repository; see [`.env.example`](.env.example) for the names.

## Data quality

`mmo validate` writes every check to `meta.validation_result`, so the history of data quality is queryable in SQL. Checks include:

- raw: row counts and per-column sums and null counts match the source DataFrame, no duplicate rows, no gaps in daily series, no future dates, non-negative spend and revenue, value ranges (temperature, PM2.5, percentages, shares), every row flagged real or simulated
- staging: weeks start on Monday, no missing weeks, summed columns reconcile with raw
- mart: target reconciles with raw, splits do not overlap and run train → valid → test, no feature that only exists after the training period, every column documented in `meta.mart_feature`
- database size against the Supabase Free plan limit

## Data sources

Public sources are collected by `mmo.ingestion` (`collect()` returns every table as a DataFrame, under the same names the warehouse loader expects) and simulated data by `mmo.simulation` (`run(ns)` adds the simulator output and every derived table to the same namespace). `mmo.catalog` registers every table with its source, method and grain, and flags anomalies with a rolling robust z-score. The full list of the 40 datasets, with source and method for each, is in [`docs/data_sources.md`](docs/data_sources.md). Every raw table carries its source URL, extraction time and an `is_synthetic` flag in `meta.source`.

## Modelling approach

- Features: see [`docs/features.md`](docs/features.md) for the cleaning, transform and selection rules and how leakage is kept out.
- Target: weekly revenue, log-transformed. Spend is scaled on the training period only; adstock and saturation are fitted inside the models.
- Split by time: train 2015–2023, validation 2024, test 2025. Model choice is locked on validation before the test set is read.
- Models: seasonal naive, log-Ridge MMM, hybrid NLS MMM, Bayesian hybrid MMM (PyMC), PyMC-Marketing MMM, SARIMAX, gradient boosting, Prophet, Chronos-2 zero-shot, plus lift-test calibrated variants.
- A model is allowed to drive the budget only if it beats the naive baseline, its total ad contribution is within 0.5–2× the simulator's truth and, for Bayesian models, it has converged (R-hat ≤ 1.05, divergences ≤ 1%). See [`docs/models.md`](docs/models.md).

## Results

Latest full run in Colab (December 2026, PyMC-Marketing with lift-test calibration, feature set `fs33`, 4 chains × 1,000 draws, R-hat 1.003):

| Weekly revenue MAPE | Test 2025 |
|---|---|
| PyMC-Marketing + lift tests | 4.1% (validation 2024: 4.6%) |
| Seasonal naive baseline | 16.2% |

| Channel | Model ROI | True ROI (simulator) |
|---|---|---|
| Google Search | 0.28 | 2.01 |
| Facebook | 0.91 | 1.23 |
| YouTube | 0.37 | 1.04 |
| Instagram | 0.33 | 0.56 |
| TikTok | -0.22 | 0.09 |

The model forecasts weekly revenue four times better than the baseline, but it still underestimates every channel's ROI and ranks Google Search fourth when it is the best channel. Because the simulator knows the truth, the project can show this gap instead of hiding it: the budget rule refuses to hand the plan to a model whose ad contribution is far from the truth, and the optimiser reports how much of the achievable gain (the oracle) each method captures.

`mmo report --out docs/img` draws the charts from schema `model`: test error per model against the naive baseline, actual vs forecast weeks, model vs true ROI per channel with 90% intervals, true revenue lift of each allocation method, and the final plan against the current split. The weekly workflow keeps them as a run artifact, and [`notebooks/03_budget_optimizer.ipynb`](notebooks/03_budget_optimizer.ipynb) shows them after the optimiser runs.

## Current status

| Stage | State |
|---|---|
| Data collection: 12 public sources | done as `mmo.ingestion` (holidays, Open-Meteo weather, calendars, DOPA population, Wikipedia pageviews, EPPO fuel, PCD + Open-Meteo PM2.5, event flags); HTTP clients injectable, mocked in tests, bundled snapshots as fallback; output identical to the original notebook code |
| Data collection: simulation (25 datasets) | done as `mmo.simulation`: PySiMMMulator with Meta CPM and Google Search CPC market scalers (from SEC filings), then 24 derived steps (campaigns, costs, reach, funnel, orders, profit, lift tests, calibrated target y); full chain tested offline and output identical to the original notebook code |
| Kaggle sets, data catalog, anomaly flags | done as `mmo.ingestion.kaggle` and `mmo.catalog`; `mmo ingest` runs collection, simulation, catalog and raw load in one command, tested end to end on Postgres 16 with mocked APIs |
| Warehouse: load, staging, validation | done as `mmo.warehouse` with CLI and tests; output identical to the original notebook code on a Postgres 16 test run |
| Cleaning, transform, feature selection | done as `mmo.features` with `mmo features` (about 1,000 cleaned columns down to 40 final features); tested on Postgres 16 and identical to the original notebook output (see [`docs/features.md`](docs/features.md)) |
| Model comparison | done as `mmo.models` with `mmo train` (13 models, results saved to schema `model`); fast models identical to the original notebook output. Best test MAPE 4.1% (PyMC-Marketing with lift tests) vs 16.2% naive; no model yet recovers channel ROI well enough to drive the budget |
| Budget optimiser | done as `mmo.optimize` with `mmo optimize`: 10 allocation methods on the model's posterior, scored on the simulator's true response curve with an oracle upper bound, champion locked on validation, final plan in whole baht saved to `model.v_final_plan`; identical to the original notebook output (see [`docs/optimizer.md`](docs/optimizer.md)). Waits for a model that passes the budget rule before the plan is used |
| Scheduled pipeline | `.github/workflows/pipeline.yml`: every Monday 08:00 Bangkok time, migrate → ingest → validate raw → staging → validate → features → train fast models → result charts (reports kept as run artifacts); runs once the repository secrets are set, can also be started by hand (with a dry-run option) |

Every stage is a module in `src/mmo` with a CLI command (`mmo ingest`, `mmo stage`, `mmo features`, `mmo train`, `mmo optimize`) and tests; the weekly workflow runs everything up to the fast models and the result charts. Heavy Bayesian and Chronos training and the optimiser run in Colab through the thin notebooks in `notebooks/`, calling the same package.
