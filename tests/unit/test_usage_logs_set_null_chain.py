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
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, event, inspect, text
from sqlalchemy.exc import IntegrityError

from _alembic_support import parent_of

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


def _on_delete(engine: Engine) -> dict[str, str | None]:
    """The delete action each single-column foreign key on ``usage_logs`` declares."""
    return {
        key["constrained_columns"][0]: key["options"].get("ondelete")
        for key in inspect(engine).get_foreign_keys("usage_logs")
    }


def _schema(engine: Engine) -> tuple[set[str], set[str], set[str]]:
    inspector = inspect(engine)
    return (
        {column["name"] for column in inspector.get_columns("usage_logs")},
        {name for index in inspector.get_indexes("usage_logs") if (name := index["name"])},
        {name for constraint in inspector.get_unique_constraints("usage_logs") if (name := constraint["name"])},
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
            connection.execute(text("DELETE FROM users WHERE user_id = 'alice'"))
            row = connection.execute(
                text("SELECT api_key_id, user_id, model FROM usage_logs WHERE id = 'log-1'")
            ).one()
        assert row == (None, None, "gpt-4"), "the history survives, naming nobody"

        command.downgrade(config, _PREVIOUS)
        assert _on_delete(engine) == {"api_key_id": None, "user_id": None, "workspace_id": "RESTRICT"}
        assert _schema(engine) == (columns, indexes, uniques)
        with engine.connect() as connection:
            assert connection.execute(text("SELECT COUNT(*) FROM usage_logs")).scalar_one() == 1
    finally:
        engine.dispose()
