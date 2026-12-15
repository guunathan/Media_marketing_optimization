# Colab cells

Original code from the project's Google Colab notebooks, one file per notebook cell or group of cells. The files share variables across cells, so they run only inside a notebook, in numeric order.

Each stage is being moved into the `mmo` package (`src/mmo`) as plain functions with tests and a CLI command. When a stage is moved, its folder here is removed.

| Folder | Notebook stage | Target module |
|---|---|---|
| `01_data_collection/` | collect and simulate the 40 raw datasets | `mmo.ingestion`, `mmo.simulation` |
| `03_features/` | cleaning, transform, EDA and feature selection | `mmo.features` |
| `04_models/` | model comparison and saving results to schema `model` | `mmo.models` |
| `05_optimization/` | budget optimiser comparison | `mmo.optimize` |

Already moved: `02_warehouse/` is now `mmo.warehouse`, and the 12 public-source cells of `01_data_collection/` (holidays, weather, calendars, population, Wikipedia, fuel, PM2.5, event flags) are now `mmo.ingestion`; the simulation cells (PySiMMMulator and the 24 tables derived from it) are now `mmo.simulation`. Only the Kaggle download, the data catalog and the target-y registration cells are left in `01_data_collection/`.

The SQL that these cells expect is in `sql/migrations/` and is applied with `mmo migrate`.
