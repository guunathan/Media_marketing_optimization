import os

import pytest

from mmo.db import connect, list_migrations, migrate

DSN = os.environ.get("TEST_DATABASE_URL")


def test_migration_files_are_ordered_and_unique():
    versions = [m.version for m in list_migrations()]
    assert versions, "no migration files found"
    assert versions == sorted(versions)
    assert len({v[:3] for v in versions}) == len(versions)


@pytest.mark.skipif(not DSN, reason="TEST_DATABASE_URL not set")
def test_migrations_apply_and_are_idempotent():
    with connect(DSN) as conn:
        first = migrate(conn)
        second = migrate(conn)
        schemas = {
            r[0]
            for r in conn.execute(
                "select schema_name from information_schema.schemata "
                "where schema_name in ('meta', 'raw', 'staging', 'mart', 'model')"
            )
        }
        splits = conn.execute(
            "select split_name, start_week, end_week from meta.split_config order by start_week"
        ).fetchall()
    assert second == []
    assert set(first) <= {m.version for m in list_migrations()}
    assert schemas == {"meta", "raw", "staging", "mart", "model"}
    assert [s[0] for s in splits] == ["train", "valid", "test"]
    for (_, _, end), (_, start, _) in zip(splits, splits[1:], strict=False):
        assert end < start
