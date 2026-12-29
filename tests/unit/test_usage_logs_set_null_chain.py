"""Deleting a key or user on SQLite keeps its usage history, as on PostgreSQL.

``5911f4bbf98d`` set the ``usage_logs`` keys to ``ON DELETE SET NULL`` on
PostgreSQL and skipped SQLite, so a migrated SQLite database refused the
delete instead. Integration runs migrate only PostgreSQL; this walks the
SQLite chain across the revision that finishes the job there.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from _alembic_support import parent_of
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, event, inspect, text
from sqlalchemy.exc import IntegrityError

_ALEMBIC_DIR = Path(__file__).resolve().parents[2] / "alembic"
_REVISION = "e4368b7a1c4d"
_PREVIOUS = parent_of(_REVISION, alembic_dir=_ALEMBIC_DIR)


@pytest.fixture
def enforcing_foreign_keys() -> Iterator[None]:
    """Every engine opened while this is active enforces foreign keys, as the gateway does."""

    @event.listens_for(Engine, "connect")
    def _enforce(dbapi_connection: Any, _: Any) -> None:  # noqa: ANN401
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    try:
        yield
    finally:
        event.remove(Engine, "connect", _enforce)


def _config(database_url: str) -> Config:
    config = Config()
    config.set_main_option("script_location", str(_ALEMBIC_DIR))
    config.set_main_option("sqlalchemy.url", database_url)
    config.attributes["configure_logger"] = False
    return config


def _on_delete(engine: Engine, table: str = "usage_logs") -> dict[str, str | None]:
    """The delete action each single-column foreign key on ``table`` declares."""
    return {
        key["constrained_columns"][0]: key["options"].get("ondelete")
        for key in inspect(engine).get_foreign_keys(table)
        if len(key["constrained_columns"]) == 1
    }


def _schema(
    engine: Engine,
) -> tuple[set[tuple[str, str, bool, str]], set[tuple[str, tuple[str, ...], bool]], set[tuple[str, tuple[str, ...]]]]:
    inspector = inspect(engine)
    return (
        {
            (column["name"], str(column["type"]), column["nullable"], str(column["default"]))
            for column in inspector.get_columns("usage_logs")
        },
        {
            (name, tuple(str(column) for column in index["column_names"]), index["unique"])
            for index in inspector.get_indexes("usage_logs")
            if (name := index["name"])
        },
        {
            (name, tuple(constraint["column_names"]))
            for constraint in inspector.get_unique_constraints("usage_logs")
            if (name := constraint["name"])
        },
    )


def test_deleting_a_key_or_user_nulls_its_usage_rows_on_sqlite(enforcing_foreign_keys: None, tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'usage-logs.db'}"
    config = _config(url)
    command.upgrade(config, _PREVIOUS)
    engine = create_engine(url)
    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO users (user_id, spend, blocked, created_at, updated_at, metadata)"
                    " VALUES ('alice', 0, 0, '2026-12-29', '2026-12-29', '{}')"
                )
            )
            connection.execute(
                text(
                    "INSERT INTO api_keys (id, key_hash, created_at, is_active, metadata)"
                    " VALUES ('key-1', 'hash', '2026-12-29', 1, '{}')"
                )
            )
            connection.execute(
                text(
                    "INSERT INTO usage_logs (id, api_key_id, user_id, timestamp, model, endpoint, status)"
                    " VALUES ('log-1', 'key-1', 'alice', '2026-12-29', 'gpt-4', '/v1/chat/completions', 'success')"
                )
            )
            workspace_id = connection.execute(text("SELECT id FROM workspace LIMIT 1")).scalar_one()
            connection.execute(
                text(
                    "INSERT INTO traces (workspace_id, trace_id, user_id, api_key_id, session_source,"
                    " started_at, last_activity_at)"
                    " VALUES (:workspace_id, 'trace-1', 'alice', 'key-1', 'test', '2026-12-29', '2026-12-29')"
                ),
                {"workspace_id": workspace_id},
            )
            connection.execute(
                text(
                    "INSERT INTO agent_telemetry (id, api_key_id, user_id, timestamp, name, source, dedup_key,"
                    " created_at)"
                    " VALUES ('telemetry-1', 'key-1', 'alice', '2026-12-29', 'tool_call', 'test', 'dedup-1',"
                    " '2026-12-29')"
                )
            )

        # Traces and telemetry were created with SET NULL keys; only usage_logs drifted.
        assert _on_delete(engine, "traces")["api_key_id"] == "SET NULL"
        assert _on_delete(engine, "agent_telemetry") == {"api_key_id": "SET NULL", "user_id": "SET NULL"}

        # The drift this revision repairs: the plain keys refuse the delete.
        with pytest.raises(IntegrityError), engine.begin() as connection:
            connection.execute(text("DELETE FROM api_keys WHERE id = 'key-1'"))

        columns, indexes, uniques = _schema(engine)
        command.upgrade(config, _REVISION)

        assert _on_delete(engine) == {"api_key_id": "SET NULL", "user_id": "SET NULL", "workspace_id": "RESTRICT"}
        # The rebuild carried the whole table across, not just the two keys.
        assert _schema(engine) == (columns, indexes, uniques)

        with engine.begin() as connection:
            connection.execute(text("DELETE FROM api_keys WHERE id = 'key-1'"))
            trace = connection.execute(text("SELECT api_key_id, user_id FROM traces WHERE trace_id = 'trace-1'")).one()
            telemetry_after_key = connection.execute(
                text("SELECT api_key_id, user_id FROM agent_telemetry WHERE id = 'telemetry-1'")
            ).one()
            connection.execute(text("DELETE FROM users WHERE user_id = 'alice'"))
            row = connection.execute(text("SELECT api_key_id, user_id, model FROM usage_logs WHERE id = 'log-1'")).one()
            telemetry = connection.execute(
                text("SELECT api_key_id, user_id FROM agent_telemetry WHERE id = 'telemetry-1'")
            ).one()
        assert trace == (None, "alice"), "the trace survives the key, naming no key"
        assert telemetry_after_key == (None, "alice"), "the telemetry survives the key, naming no key"
        assert row == (None, None, "gpt-4"), "the history survives, naming nobody"
        assert telemetry == (None, None), "the telemetry survives, naming nobody"

        command.downgrade(config, _PREVIOUS)
        assert _on_delete(engine) == {"api_key_id": None, "user_id": None, "workspace_id": "RESTRICT"}
        assert _schema(engine) == (columns, indexes, uniques)
        with engine.connect() as connection:
            assert connection.execute(text("SELECT COUNT(*) FROM usage_logs")).scalar_one() == 1
    finally:
        engine.dispose()
