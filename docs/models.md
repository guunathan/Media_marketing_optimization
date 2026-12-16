# Model comparison

`mmo train` (or `mmo.models.compare` in a notebook) fits every model on the model dataset that `mmo features` published (`mart.mmm_model_weekly` plus the latest `meta.model_dataset` row), scores it on forecast error and on how close its channel ROI is to the simulator's truth, and picks two models before the test set is read.

## Data

| Input | Used for |
|---|---|
| `mart.mmm_model_weekly` | `y_log`, features, `split` (train / valid / test by time) |
| `meta.model_dataset.params` | `spend_train_max` to turn scaled spend back into THB; `selection.added_groups` to build the two feature sets |
| `raw.experiment_results` | measured lift tests (`incremental_roas` with its 95% interval) for the calibrated models; `true_roas_all_period - 1` as the true ROI per channel |
| `staging.wk_y_calibrated_daily.ads_revenue` | true total ad contribution, to check the size of each model's media effect |

Two feature sets are compared: `fs40` is every mart feature, `fs33` drops the groups added by hand after forward selection (`cc_pageviews_raw`, `general_interest_daily`).

A lift test is matched to every week that overlaps it by at least 4 days. Only tests that end inside the fitted rows are used, so no test from the validation or test period leaks into training.

## Models

| Name | Kind | ROI per channel |
|---|---|---|
| `seasonal_naive` | same week last year, never reads inside the forecast block | no |
| `ridge_log_mmm` | log-linear ridge, adstock and saturation by grid search, spend coefficients ≥ 0 | yes |
| `hybrid_nls_mmm` | `y = exp(controls) + additive media`, nonlinear least squares | yes |
| `hybrid_nls_lift` | same, with lift tests as penalty terms | yes |
| `bayes_hybrid_mmm`, `bayes_hybrid_lift` | the hybrid model in PyMC, lift tests as likelihood terms | yes, with intervals |
| `pymc_marketing_mmm` | PyMC-Marketing `MMM`, log link | yes, with intervals |
| `pymc_marketing_lift` | PyMC-Marketing `MMM`, identity link, time-varying intercept, `add_lift_test_measurements` | yes, with intervals |
| `sarimax` | SARIMAX with exogenous features on demeaned `y_log` | yes |
| `hgb_mmm` | histogram gradient boosting on adstocked spend and controls | yes (zero-out) |
| `prophet` | Prophet with regressors | yes |
| `chronos2`, `chronos2_cov` | Chronos-2 zero-shot, without and with covariates | covariate version only |

`--models light` runs the six models that need only scipy, statsmodels and scikit-learn (about 2 minutes on 4 CPUs). Bayesian and Chronos models are slow on two CPUs, so run them in Colab, usually one at a time with `focus`:

```python
res = compare(d, CompareOptions(focus=("pymc_marketing_lift", "fs33")))
```

Focus mode runs only that model and the naive baseline with 4 chains × 1,000 draws (tune 1,500, target accept 0.95).

## Selection rule

Locked on the validation year, before test scores are computed:

- **best forecast**: lowest validation MAPE.
- **best budget**: among models that give ROI per channel, beat the naive baseline on validation, have total ad contribution within 0.5–2× the truth, and (Bayesian only) have converged with R-hat ≤ 1.05 and divergences ≤ 1% of draws. Ranked by validation MAPE rank + ROI MAE rank, ties broken by validation MAPE. If no model passes, there is no budget model and the optimiser should not run.

The ROI-size check exists because ROI MAE alone favours models that estimate zero effect for every channel.

## Lift audit

For the budget model (or the focus model) the audit compares, per lift test, the measured iROAS, the simulator's true iROAS and the iROAS implied by the model, and labels each channel: consistent, model ignores the test, test itself is off from the truth, and so on (`lift_audit.csv`, `lift_audit_channel.csv`).

## Saved results

`--save` (or `save_runs`) writes to schema `model`: `training_run` (one row per model and feature set, with sampler settings, diagnostics, library versions and a signature so reruns do not duplicate), `metric` (long format per split), `channel_roi` (model vs true ROI, 5th–95th percentile for Bayesian models) and `weekly_prediction` (validation and test weeks). `save_model_files` stores fitted PyMC-Marketing models as reduced `.nc` files in the private Storage bucket `model-files`, and `load_model(conn, run_id)` downloads one, checks its sha256 and loads it back.

## Equivalence with the notebook

The six light models were run on the same Postgres 16 test database by the original Colab cell and by the package: leaderboard, ROI table, weekly predictions and both lift audit tables are identical, and the same two models are selected. Bayesian runs differ only by MCMC sampling noise: two runs of the original cell differ from each other by the same amount as the package does.
