from __future__ import annotations

import argparse
import sys

from mmo import __version__
from mmo.db import applied_migrations, connect, list_migrations, migrate


def _cmd_migrate(args: argparse.Namespace) -> int:
    with connect(args.dsn) as conn:
        applied = migrate(conn)
    if applied:
        for version in applied:
            print(f"applied {version}")
    else:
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mmo", description="Media mix modelling pipeline")
    parser.add_argument("--version", action="version", version=f"mmo {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_migrate = sub.add_parser("migrate", help="apply SQL migrations to the warehouse")
    p_migrate.add_argument("--dsn", help="Postgres URL, defaults to SUPABASE_DB_URL")
    p_migrate.set_defaults(func=_cmd_migrate)

    p_status = sub.add_parser("status", help="show which migrations are applied")
    p_status.add_argument("--dsn", help="Postgres URL, defaults to SUPABASE_DB_URL")
    p_status.set_defaults(func=_cmd_status)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
