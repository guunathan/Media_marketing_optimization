# Budget optimiser

`mmo optimize` (or `mmo.optimize.optimize` in a notebook) splits a fixed budget across the five channels using a fitted PyMC-Marketing model, compares ten ways of doing it, and keeps the winner's plan.

## Model response

`ModelResponse` rebuilds each channel's response from the posterior: geometric adstock (`l_max` weeks, normalised or not), logistic saturation `beta * tanh(lam * x / 2)`, channel and target scales from the model. Before it is used, the rebuilt contribution over the fitted weeks is compared with the library's own `channel_contribution`; more than 2% apart and the optimiser stops. Models loaded from Storage carry no `channel_contribution` (it is dropped to keep the file small), so the check is skipped for them; the response is identical to the in-memory model.

A plan keeps each channel's weekly spending pattern inside the window and scales it, so a plan is a vector of totals in THB. Spend outside the window still carries over through adstock, and the window is followed by 8 tail weeks so carry-over from the plan is counted.

## True response (scoring only)

`prepare_truth` re-runs PySiMMMulator with the same config and seed as `mmo.simulation`, checks that its spend matches `raw.pysimmmulator_daily` (within 0.5%) and that the ad revenue it implies matches `staging.wk_y_calibrated_daily.ads_revenue` (within 2% per week), and then gives the true revenue of any budget split. If either check fails, the champion rule falls back to the model's 10th percentile revenue. The true curve is never used to fit or choose inside a method, only to score methods and to compute the `oracle_truth` upper bound, which cannot be champion.

## Methods

| Method | Idea |
|---|---|
| `current_split` | actual spend, rescaled to the budget |
| `equal_split` | same budget per channel |
| `roas_weighted` | actual spend weighted by the model's ROAS on the fitted weeks |
| `greedy_marginal` | add budget in 400 steps to the channel with the highest marginal return |
| `slsqp_mean` | maximise mean posterior revenue with SLSQP from 8 starts |
| `de_mean` | same objective with differential evolution, polished by SLSQP |
| `mean_minus_sd` | mean minus one standard deviation (risk averse) |
| `cvar10` | mean of the worst 10% of posterior draws |
| `posterior_bagging` | optimise 60 single draws and average the plans |
| `pymc_marketing_opt` | the library's own budget optimiser |

Every plan is projected onto the budget and per-channel bounds of 0–3× actual spend.

## Champion rule

Locked before results are read: the highest true revenue on the validation year; within 0.1% the simpler method wins, in this order: `current_split`, `equal_split`, `roas_weighted`, `greedy_marginal`, `slsqp_mean`, `mean_minus_sd`, `posterior_bagging`, `pymc_marketing_opt`, `de_mean`, `cvar10`. Results on the test year are reported but not used to choose. The final plan covers the test year, rounded to whole baht that add up to the budget exactly, with each channel's marginal ROI at the plan from the model and from the truth.

## Saved results

`--save` (or `save_optimizer`) writes `model.optimizer_run` (champion, rule, windows, bounds, truth check, settings; a signature avoids duplicates), `model.optimizer_result` (every method on both windows) and `model.budget_allocation` (THB per channel for every method, plus `final_plan`). `model.v_final_plan` shows the latest plan.

## Equivalence with the notebook

On a Postgres 16 test database with a simulated raw table, the original Colab cell and the package were run on the same fitted model and simulator config: all 22 result rows (11 methods × 2 windows), the champion and the final plan are identical. The cell's simulator config was the PySiMMMulator example in USD; the package uses the config from `mmo.simulation` that produced the raw data, which the truth checks above require.
