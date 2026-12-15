from __future__ import annotations

import hashlib
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import psycopg

from mmo.config import get_secret

MIGRATION_TABLE = "public.schema_migration"


def connect(dsn: str | None = None) -> psycopg.Connection:
    return psycopg.connect(dsn or get_secret("SUPABASE_DB_URL"), autocommit=False)


def migrations_dir() -> Path:
    repo_dir = Path(__file__).resolve().parents[2] / "sql" / "migrations"
    if repo_dir.is_dir():
        return repo_dir
    return Path(str(resources.files("mmo") / "migrations"))


@dataclass(frozen=True)
class Migration:
    version: str
    path: Path

    @property
    def sql(self) -> str:
        return self.path.read_text(encoding="utf-8")

    @property
    def checksum(self) -> str:
        return hashlib.sha256(self.path.read_bytes()).hexdigest()


def list_migrations(directory: Path | None = None) -> list[Migration]:
    directory = directory or migrations_dir()
    files = sorted(directory.glob("[0-9][0-9][0-9]_*.sql"))
    return [Migration(version=f.stem, path=f) for f in files]


def _ensure_migration_table(conn: psycopg.Connection) -> None:
    conn.execute(
        f"""
        create table if not exists {MIGRATION_TABLE} (
            version     text primary key,
            checksum    text not null,
            applied_at  timestamptz not null default now()
        )
        """
    )


def applied_migrations(conn: psycopg.Connection) -> dict[str, str]:
    _ensure_migration_table(conn)
    rows = conn.execute(f"select version, checksum from {MIGRATION_TABLE}").fetchall()
    return dict(rows)


def migrate(conn: psycopg.Connection, directory: Path | None = None) -> list[str]:
    done = applied_migrations(conn)
    conn.commit()
    applied: list[str] = []
    for m in list_migrations(directory):
        if m.version in done:
            if done[m.version] != m.checksum:
                raise RuntimeError(
                    f"Migration {m.version} changed after it was applied. Add a new migration file instead."
                )
            continue
        with conn.transaction():
            conn.execute(m.sql)
            conn.execute(
                f"insert into {MIGRATION_TABLE} (version, checksum) values (%s, %s)",
                (m.version, m.checksum),
            )
        applied.append(m.version)
    conn.commit()
    return applied
