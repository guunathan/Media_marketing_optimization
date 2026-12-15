from __future__ import annotations

import hashlib
import logging
import re

import pandas as pd
import psycopg
from psycopg import sql

from mmo.config import get_secret

log = logging.getLogger("mmo.warehouse")


def connect(dsn: str | None = None, app: str = "mmo", autocommit: bool = False) -> psycopg.Connection:
    url = dsn or get_secret("SUPABASE_DB_URL")
    if "pooler.supabase.com" not in url and "supabase.co" in url:
        log.warning("This looks like a direct (IPv6) Supabase URL; Colab and GitHub runners need the session pooler.")
    if ":6543" in url:
        log.warning("Port 6543 is the transaction pooler; use the session pooler on port 5432.")
    conn = psycopg.connect(url, connect_timeout=30, prepare_threshold=None, application_name=app, autocommit=autocommit)
    conn.execute("set statement_timeout = 0; set lock_timeout = '60s'; set timezone = 'UTC'")
    if not autocommit:
        conn.commit()
    return conn


def query_df(conn: psycopg.Connection, query, params=None) -> pd.DataFrame:
    if isinstance(query, sql.Composable):
        query = query.as_string(conn)
    with conn.cursor() as cur:
        cur.execute(query, params)
        cols = [d.name for d in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)


def ident(name, maxlen: int = 63) -> str:
    s = re.sub(r"[^0-9a-zA-Z_]+", "_", str(name)).strip("_").lower()
    s = re.sub(r"_+", "_", s) or "col"
    if s[0].isdigit():
        s = "c_" + s
    if len(s) > maxlen:
        s = s[: maxlen - 7].rstrip("_") + "_" + hashlib.md5(str(name).encode()).hexdigest()[:6]
    return s


def table_exists(conn: psycopg.Connection, schema: str, table: str) -> bool:
    return bool(query_df(conn, "select to_regclass(%s) is not null as ok", (f"{schema}.{table}",)).ok[0])
