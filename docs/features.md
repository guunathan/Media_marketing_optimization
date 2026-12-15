# From staging to the model dataset

`mmo features` (or `mmo.features.run(conn)`) turns the weekly `staging` tables into `mart.mmm_model_weekly`, the one table every model reads. Each step is a plain function, so a notebook can run them one by one and look at the intermediate tables.

| Step | Function | Output |
|---|---|---|
| Load | `load_staging(conn)` | staging tables + `meta` tables |
| Clean | `clean(meta, staging)` | `weekly` (1 row per week), `columns` (role, unit, source), `report`, `outliers` |
| Transform | `transform(weekly, columns, staging)` | model-scale table, transform log, params for the inverse transform |
| Relationship | `feature_relationship(model, staging)` | correlation of each feature with y, with y after removing trend and season, and with each spend channel |
| Selection | `select_features(model, weekly, relationship, true_roi)` | chosen control groups, adstock/saturation per channel, CV scores, ROI vs truth |
| Final list | `final_feature_list(model, selected)` | selected features plus fixed extra groups, minus dropped groups |
| Dataset | `build_dataset(model, final, log)` | final table, field list with units, distribution shift, integrity checks |
| Publish | `publish(conn, dataset, log, params)` | `mart.mmm_model_weekly`, views `mart.v_model_train/valid/test`, `meta.model_dataset`, `meta.model_feature`, `meta.model_transform_log` |

Every option has a default in a dataclass (`CleanOptions`, `TransformOptions`, `SelectionOptions`, `FinalOptions`, `PublishOptions`), collected in `FeatureOptions`.

## Leakage rules

Everything that is fitted (scaling, medians for filling, feature pruning, PCA, model selection) uses the training weeks only. The rest of the time series is transformed with the training values.

- No backfill. Gaps are forward-filled for at most 13 weeks and flagged; weeks before a source starts are filled with the training median and flagged.
- No centred windows. Outliers are flagged against the 13 weeks before, not removed.
- Simulator outcomes that happen after the money is spent (impressions, clicks, orders, revenue, ROAS) are marked `leakage_sim_outcome` and never used as features. Branded search is dropped because it is a mediator of ads.

## Cleaning

- Keep only full weeks of the target; drop weeks outside the train/valid/test split.
- Units: seconds to hours, 0-1 ratios to 0-100 percentages, USD to THB with the yearly average rate (FRED AEXTHUS).
- Impossible values (negative spend or rainfall, shares above 1, temperatures outside -10..50 °C) become missing.
- Category tables are pivoted to one column per category.
- Drop columns that are empty, cover less than half of the training weeks, are constant in training, or duplicate another column.

## Transform

| Feature | Transform |
|---|---|
| target | `y_log = log(revenue)` |
| spend | divided by the training maximum; adstock and saturation are fitted inside each model |
| trend and season | `t` (last training week = 1) and yearly Fourier terms, order 2 |
| events with day counts | days in week / 7 |
| 11.11, 12.12, Black Friday | plus a one-week lead |
| fuel price | year-on-year % change |
| online interest | log1p, lagged one week |
| PM2.5 | flag for weeks above the 37.5 µg/m³ standard |
| other controls | z-score with training mean and SD |

Controls that correlate above 0.90 with an earlier control, or have VIF above 10, are dropped.

## Feature selection

A non-negative Ridge MMM with geometric adstock and a simple saturation curve is fitted on log revenue. Adstock decay, saturation half-point and the penalty are chosen by expanding-window CV over 2019-2023. Control groups (one per staging table, plus a PCA version for groups whose columns move together) are then added greedily while they lower CV RMSE by at least 0.5%. The result is checked on the 2024 validation year and the channel ROI it implies is compared with the simulator's true ROI.

`FinalOptions` then applies the project's decisions on top of the automatic choice: add the Wikipedia interest groups, drop the school-term group.
