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


def _cmd_train(args: argparse.Namespace) -> int:
    from pathlib import Path

    import pandas as pd

    from mmo import models
    from mmo.warehouse.common import connect as wh_connect

    if args.models == "light":
        names = list(models.LIGHT_MODELS)
    elif args.models == "all":
        names = list(models.ALL_MODELS)
    else:
        names = [x.strip() for x in args.models.split(",") if x.strip()]
    unknown = sorted(set(names) - set(models.ALL_MODELS))
    if unknown:
        print(f"unknown models: {', '.join(unknown)} (known: {', '.join(models.ALL_MODELS)})", file=sys.stderr)
        return 2
    sampler = {"draws": args.draws, "tune": args.tune, "chains": args.chains, "target_accept": args.target_accept}
    focus = tuple(args.focus.split(":", 1)) if args.focus else None
    opts = models.CompareOptions(models=names, focus=focus, sampler=sampler, focus_sampler=sampler)
    data_opts = models.DataOptions(feature_sets=[x.strip() for x in args.feature_sets.split(",") if x.strip()])
    with wh_connect(args.dsn, app="mmo_train") as conn:
        data = models.load_model_data(conn, data_opts)
        res = models.compare(data, opts)
        run_ids = models.save_runs(conn, data, res) if args.save else {}
        files = models.save_model_files(conn, res, run_ids) if args.save and args.save_files else {}
    lb = res.leaderboard.sort_values("valid_MAPE_%")
    print(f"build_id={data.build_id} weeks={data.n} lift tests={len(data.lift_all)}")
    for _, r in lb.iterrows():
        roi = f"  ROI MAE {r['ROI_MAE']:.3f}" if pd.notna(r.get("ROI_MAE")) else ""
        test = f"  test {r['test_MAPE_%']:6.2f}%" if pd.notna(r.get("test_MAPE_%")) else ""
        tag = f"  [{r['selected']}]" if r["selected"] else ""
        print(f"  {r['model']:22} {r['feature_set']:5} valid {r['valid_MAPE_%']:6.2f}%{test}{roi}{tag}")
    print(f"best forecast: {res.best_forecast}; budget model: {res.best_budget or 'none passes the rule'}")
    for key, err in res.errors.items():
        print(f"  failed {key[0]} {key[1]}: {err[:200]}")
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        res.leaderboard.to_csv(out / "leaderboard.csv", index=False)
        res.roi.to_csv(out / "roi_compare.csv", index=False)
        res.predictions.to_csv(out / "predictions.csv", index=False)
        res.lift_audit.to_csv(out / "lift_audit.csv", index=False)
        res.lift_channel.to_csv(out / "lift_audit_channel.csv", index=False)
        print(f"reports written to {out}")
    if run_ids:
        print(f"saved {len(run_ids)} runs to schema model")
    for key, path in (files or {}).items():
        print(f"model file for {key[0]} {key[1]}: {path}")
    return 0


def _cmd_optimize(args: argparse.Namespace) -> int:
    import json
    from pathlib import Path

    from mmo import models, optimize
    from mmo.warehouse.common import connect as wh_connect

    methods = [x.strip() for x in args.methods.split(",") if x.strip()] if args.methods else None
    unknown = sorted(set(methods or []) - set(optimize.METHODS))
    if unknown:
        print(f"unknown methods: {', '.join(unknown)} (known: {', '.join(optimize.METHODS)})", file=sys.stderr)
        return 2
    opts = optimize.OptimizeOptions(
        plan_window=args.plan_window, budget_thb=args.budget, draws=args.posterior_draws, methods=methods
    )
    with wh_connect(args.dsn, app="mmo_optimize") as conn:
        data = models.load_model_data(conn)
        run_id, key = args.run_id, None
        if args.run_id is not None:
            row = conn.execute(
                "select model_name, feature_set from model.training_run where run_id = %s", (args.run_id,)
            ).fetchone()
            if not row:
                print(f"run_id {args.run_id} not found in model.training_run", file=sys.stderr)
                return 2
            key = (row[0], row[1])
            resp = optimize.ModelResponse.from_mmm(models.load_model(conn, args.run_id), data, draws=opts.draws)
        elif args.model_file:
            from pymc_marketing.mmm import MMM

            resp = optimize.ModelResponse.from_mmm(MMM.load(args.model_file), data, draws=opts.draws)
        else:
            name, fs = args.fit.split(":", 1)
            if name not in ("pymc_marketing_mmm", "pymc_marketing_lift") or fs not in data.feature_sets:
                print("--fit needs pymc_marketing_mmm or pymc_marketing_lift and a feature set", file=sys.stderr)
                return 2
            sampler = {
                "draws": args.draws,
                "tune": args.tune,
                "chains": args.chains,
                "target_accept": args.target_accept,
            }
            mdl = models.PyMCMarketingMMM(
                data, data.feature_sets[fs], use_lift=name.endswith("_lift"), sampler=sampler
            ).fit(data.tr)
            key = (name, fs)
            resp = optimize.ModelResponse.from_model(mdl, data, draws=opts.draws)
        truth, check = optimize.prepare_truth(conn, data.chan) if not args.no_truth else (None, {"ok": False})
        res = optimize.optimize(data, resp, truth=truth, truth_check=check, options=opts, model_key=key)
        opt_id = optimize.save_optimizer(conn, res, run_id, data.chan) if args.save else None
    sel = res.results[res.results["window"] == opts.select_window].sort_values(res.rule_metric, ascending=False)
    print(f"model {key or args.model_file}; truth check {'passed' if check.get('ok') else 'not used'}")
    for _, r in sel.iterrows():
        true = f"  true lift {r['true_lift_%']:+7.2f}%" if r["true_rev"] == r["true_rev"] else ""
        tag = "  (upper bound, not eligible)" if not r["eligible"] else ""
        print(f"  {r['method']:20} model lift {r['model_lift_%']:+7.2f}%{true}{tag}")
    print(f"champion: {res.champion} (rule: highest {res.rule_metric} on {opts.select_window})")
    plan = res.final_plan
    for _, r in plan.iterrows():
        print(f"  {r['channel']:15} {int(r['budget_thb']):>15,} THB  ({r['share_%']:5.1f}%)")
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        res.results.to_csv(out / "optimizer_compare.csv", index=False)
        plan.to_csv(out / "final_plan.csv", index=False)
        (out / "selection.json").write_text(json.dumps(models.save.plain_json(res.selection()), indent=2))
        print(f"reports written to {out}")
    if opt_id is not None:
        print(f"saved optimizer run opt_id {opt_id} to schema model")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from pathlib import Path

    from mmo import report
    from mmo.warehouse.common import connect as wh_connect

    with wh_connect(args.dsn, app="mmo_report") as conn:
        data = report.load(conn, run_id=args.run_id, opt_id=args.opt_id)
    paths = report.render(data, args.out)
    (Path(args.out) / "results.md").write_text(report.summary_markdown(data))
    for name, path in paths.items():
        print(f"{name}: {path}")
    print(f"summary table: {Path(args.out) / 'results.md'}")
    return 0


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

    p = sub.add_parser("train", help="train and compare MMM models on the model dataset, scored against true ROI")
    p.add_argument("--dsn", help=dsn_help)
    p.add_argument("--models", default="light", help="'light' (default, no PyMC), 'all', or a comma-separated list")
    p.add_argument(
        "--feature-sets", default="fs40,fs33", help="feature sets to try (fs40 = all, fs33 = without added groups)"
    )
    p.add_argument(
        "--focus", help="run one model and feature set plus the naive baseline, e.g. pymc_marketing_lift:fs33"
    )
    p.add_argument("--draws", type=int, default=500)
    p.add_argument("--tune", type=int, default=700)
    p.add_argument("--chains", type=int, default=2)
    p.add_argument("--target-accept", type=float, default=0.9)
    p.add_argument("--save", action="store_true", help="save runs, metrics, ROI and predictions to schema model")
    p.add_argument(
        "--save-files", action="store_true", help="with --save, upload fitted PyMC-Marketing models to Storage"
    )
    p.add_argument("--out", help="folder for CSV reports")
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("optimize", help="split the ad budget across channels with a fitted PyMC-Marketing model")
    p.add_argument("--dsn", help=dsn_help)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--run-id", type=int, help="use the model file saved for this model.training_run run_id")
    src.add_argument("--model-file", help="use a local PyMC-Marketing .nc file")
    src.add_argument(
        "--fit", default="pymc_marketing_lift:fs33", help="fit this model now (default pymc_marketing_lift:fs33)"
    )
    p.add_argument("--draws", type=int, default=1000, help="sampler draws when fitting")
    p.add_argument("--tune", type=int, default=1500)
    p.add_argument("--chains", type=int, default=4)
    p.add_argument("--target-accept", type=float, default=0.95)
    p.add_argument("--posterior-draws", type=int, default=300, help="posterior draws used by the optimiser")
    p.add_argument("--methods", help="comma-separated methods (default: all ten)")
    p.add_argument("--plan-window", default="test", help="split whose weeks the final plan covers")
    p.add_argument("--budget", type=float, help="total budget in THB for the final plan (default: actual spend)")
    p.add_argument("--no-truth", action="store_true", help="do not rebuild the simulator's true response curve")
    p.add_argument("--save", action="store_true", help="save results and the final plan to schema model")
    p.add_argument("--out", help="folder for CSV reports")
    p.set_defaults(func=_cmd_optimize)

    p = sub.add_parser("report", help="draw result charts from schema model (models, ROI, optimiser, final plan)")
    p.add_argument("--dsn", help=dsn_help)
    p.add_argument("--out", default="docs/img", help="folder for the PNG charts and results.md")
    p.add_argument("--run-id", type=int, help="training run for the ROI chart (default: the budget model)")
    p.add_argument("--opt-id", type=int, help="optimizer run (default: the latest)")
    p.set_defaults(func=_cmd_report)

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
