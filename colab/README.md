# Colab cells

Original code from the project's Google Colab notebooks, one file per notebook cell or group of cells. The files share variables across cells, so they run only inside a notebook, in numeric order.

Each stage is being moved into the `mmo` package (`src/mmo`) as plain functions with tests and a CLI command. When a stage is moved, its folder here is removed.

| Folder | Notebook stage | Target module |
|---|---|---|
| `05_optimization/` | budget optimiser comparison | `mmo.optimize` |

Already moved: model comparison and saving results (`04_models/`) are now `mmo.models`, run with `mmo train`; cleaning, transform and feature selection (`03_features/`) are now `mmo.features`, run with `mmo features`; data collection (`01_data_collection/`) is now `mmo.ingestion`, `mmo.simulation` and `mmo.catalog`, run with `mmo ingest`; the warehouse (`02_warehouse/`) is now `mmo.warehouse`. See [`docs/data_sources.md`](../docs/data_sources.md) for where each dataset comes from.

The SQL that these cells expect is in `sql/migrations/` and is applied with `mmo migrate`.
