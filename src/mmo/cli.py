from __future__ import annotations

import argparse
import logging
import sys

from mmo import __version__
from mmo.db import applied_migrations, connect, list_migrations, migrate


def _cmd_migrate(args: argparse.Namespace) -> int:
    with connect(args.dsn) as conn:
        applied = migrate(conn)
    for version in applied:
        print(f"applied {version}")
    if not applied:
        print("database is up to date")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    with connect(args.dsn) as conn:
        done = applied_migrations(conn)
        conn.commit()
    for m in list_migrations():
        state = "applied" if m.version in done else "pending"
        print(f"{state:8} {m.version}")
    return 0


def _cmd_stage(args: argparse.Namespace) -> int:
    from mmo.warehouse import StagingOptions, build
    from mmo.warehouse.common import connect as wh_connect

    with wh_connect(args.dsn, app="mmo_stage") as conn:
        result = build(conn, StagingOptions(build_mart=args.mart))
    print(" ".join(f"{layer}={status}" for layer, status in result.items()))
    return 0 if all(s == "success" for s in result.values()) else 1


def _cmd_validate(args: argparse.Namespace) -> int:
    from mmo.warehouse import ValidationOptions, validate
    from mmo.warehouse.common import connect as wh_connect

    layers = tuple(x.strip() for x in args.layers.split(",") if x.strip())
    with wh_connect(args.dsn, app="mmo_validate") as conn:
        df = validate(conn, ValidationOptions(layers=layers))
    shown = df[~df.passed & df.severity.isin(["ERROR", "WARN"])]
    for r in shown.sort_values(["severity", "layer", "table_name"]).itertuples():
        print(f"{r.severity:5} {r.layer:8} {r.table_name:40} {r.check_name}: {r.observed}")
    a = df.attrs
    print(f"validation_id={a['validation_id']} checks={len(df)} errors={a['n_error']} warnings={a['n_warn']}")
    failed = a["n_error"] > 0 or (args.fail_on == "warn" and a["n_warn"] > 0)
    return 1 if failed else 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    from mmo import ingestion
    from mmo.pipeline import collect_all

    sources = [x.strip() for x in args.sources.split(",") if x.strip()] if args.sources else None
    if sources:
        unknown = sorted(set(sources) - set(ingestion.SOURCES))
        if unknown:
            print(f"unknown sources: {', '.join(unknown)} (known: {', '.join(ingestion.SOURCES)})", file=sys.stderr)
            return 2
    ns = collect_all(sources, simulate=not args.no_simulation)
    cat = ns["data_catalog_df"]
    reg = cat[cat["registered"] == 1]
    print(f"collected {len(cat)} tables ({len(reg)} registered, {int(reg['n_rows'].sum()):,} rows)")
    if args.dry_run:
        for r in reg.sort_values("table_name").itertuples():
            print(f"  {r.table_name:45} {r.n_rows:>9,} rows  {r.grain}")
        return 0

    from mmo.warehouse import LoadOptions, load_raw
    from mmo.warehouse.common import connect as wh_connect

    only = {x.strip() for x in args.only_tables.split(",") if x.strip()} if args.only_tables else None
    opts = LoadOptions(only_tables=only, upload_files=args.upload_files)
    with wh_connect(args.dsn, app="mmo_ingest") as conn:
        load_id = load_raw(conn, ns, opts)
    print(f"load_id={load_id}")
    return 0


def _cmd_features(args: argparse.Namespace) -> int:
    from pathlib import Path

    from mmo import features
    from mmo.warehouse.common import connect as wh_connect

    with wh_connect(args.dsn, app="mmo_features") as conn:
        run = features.run(conn, publish_mart=not args.dry_run)
    sel, ds = run.selection, run.dataset
    print(f"clean: {run.cleaned.weekly.shape[0]} weeks x {run.cleaned.weekly.shape[1]} columns")
    print(f"transform: {run.transformed.model.shape[1]} columns")
    print(f"selected groups: {', '.join(sel.chosen_groups) or '-'} (ridge alpha {sel.alpha})")
    for r in sel.holdout.itertuples():
        print(f"  {r.model:30} valid MAPE {r.valid_mape_pct:.2f}%")
    print(f"final dataset: {ds.data.shape[0]} weeks x {ds.data.shape[1]} columns, {len(ds.features.features)} features")
    issues = ds.checks[ds.checks["n"] > 0]
    for r in issues.itertuples():
        print(f"  check {r.check}: {r.n}")
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        tables = {
            "clean_report": run.cleaned.report,
            "transform_log": run.transformed.log,
            "feature_relationship": run.relationship,
            "selection_rounds": sel.rounds,
            "group_cv_scores": sel.cv_scores,
            "roi_recovery": sel.roi_recovery,
            "final_fields": ds.fields,
            "final_dataset": ds.data,
        }
        for name, df in tables.items():
            df.to_csv(out / f"{name}.csv", index=False)
        print(f"reports written to {out}")
    if run.build_id is not None:
        print(f"build_id={run.build_id}")
    hard = issues[~issues["check"].isin(["identical_columns", "near_duplicate_feature_pairs"])]
    return 1 if len(hard) else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mmo", description="Media mix modelling pipeline")
    parser.add_argument("--version", action="version", version=f"mmo {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="show progress logs")
    sub = parser.add_subparsers(dest="command", required=True)
    dsn_help = "Postgres URL, defaults to SUPABASE_DB_URL"

    p = sub.add_parser("migrate", help="apply SQL migrations to the warehouse")
    p.add_argument("--dsn", help=dsn_help)
    p.set_defaults(func=_cmd_migrate)

    p = sub.add_parser("status", help="show which migrations are applied")
    p.add_argument("--dsn", help=dsn_help)
    p.set_defaults(func=_cmd_status)

    p = sub.add_parser("ingest", help="collect public and simulated data, catalog it and load it into raw")
    p.add_argument("--dsn", help=dsn_help)
    p.add_argument("--sources", help="comma-separated public sources to collect (default: all)")
    p.add_argument("--no-simulation", action="store_true", help="skip the PySiMMMulator chain")
    p.add_argument("--only-tables", help="comma-separated tables to load (default: every registered table)")
    p.add_argument("--upload-files", action="store_true", help="also upload downloaded source files to Storage")
    p.add_argument("--dry-run", action="store_true", help="collect and catalog only, do not touch the database")
    p.set_defaults(func=_cmd_ingest)

    p = sub.add_parser("stage", help="build weekly staging tables from the latest raw load")
    p.add_argument("--dsn", help=dsn_help)
    p.add_argument("--mart", action="store_true", help="also build mart.mmm_weekly and mart.feature_weekly")
    p.set_defaults(func=_cmd_stage)

    p = sub.add_parser("features", help="clean, transform and select features from staging, publish the model dataset")
    p.add_argument("--dsn", help=dsn_help)
    p.add_argument("--dry-run", action="store_true", help="build everything but do not write mart.mmm_model_weekly")
    p.add_argument("--out", help="folder for CSV reports (cleaning, transform log, selection, final fields)")
    p.set_defaults(func=_cmd_features)

    p = sub.add_parser("validate", help="run data quality checks and store them in meta.validation_result")
    p.add_argument("--dsn", help=dsn_help)
    p.add_argument("--layers", default="raw,staging,mart", help="comma-separated layers to check")
    p.add_argument("--fail-on", choices=["error", "warn"], default="error", help="exit 1 on errors or warnings")
    p.set_defaults(func=_cmd_validate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
