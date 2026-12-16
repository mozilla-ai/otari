"""The two revisions that shape the membership reason column, on PostgreSQL, down and up again.

The SQLite half is ``tests/unit/test_tenancy_schema_chain.py``.
"""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect
from sqlalchemy.orm import Session

_ALEMBIC_DIR = Path(__file__).resolve().parents[2] / "alembic"
_REVISION = "e4a9c2f7b1d6"
_BEFORE = "d5b8e1f3a7c2"
_RENAME_REVISION = "f3c7a81d4e52"
_BEFORE_RENAME = "e9c3b5d7f1a4"
_MEMBERS = "organization_member"
# NOTE: The column is spelled ``ended_reason`` from ``_RENAME_REVISION`` on.
# ``_OLD_NAME`` is the name it carries at the earlier revision these tests pin.
_OLD_NAME = "suspension_cause"
_RENAMED_CAUSE = "ended_reason"
_GRANTED_THROUGH = "granted_through"


def _alembic_config(database_url: str) -> Config:
    config = Config()
    config.set_main_option("script_location", str(_ALEMBIC_DIR))
    config.set_main_option("sqlalchemy.url", database_url)
    config.attributes["configure_logger"] = False
    return config


def test_the_columns_come_and_go_with_their_revision_on_postgresql(test_db: Session, postgres_url: str) -> None:
    """Both columns leave with the downgrade and come back nullable and defaulted as the guard reads them."""
    engine = test_db.get_bind()
    # Released before the DDL: an idle transaction would block it.
    test_db.close()
    config = _alembic_config(postgres_url)
    try:
        command.downgrade(config, _BEFORE)
        gone = {column["name"] for column in inspect(engine).get_columns(_MEMBERS)}
        assert {_OLD_NAME, _GRANTED_THROUGH}.isdisjoint(gone)

        command.upgrade(config, _REVISION)
        columns = {column["name"]: column for column in inspect(engine).get_columns(_MEMBERS)}
        assert str(columns[_OLD_NAME]["type"]) == "VARCHAR(32)"
        assert columns[_OLD_NAME]["nullable"]
        assert columns[_OLD_NAME]["default"] is None
        assert str(columns[_GRANTED_THROUGH]["type"]) == "VARCHAR(32)"
        assert not columns[_GRANTED_THROUGH]["nullable"]
        assert "unknown" in (columns[_GRANTED_THROUGH]["default"] or "")
    finally:
        # Back at head whatever happened, or every later test on this worker gets a schema its models do not match.
        test_db.close()
        command.upgrade(config, "head")


def test_the_reason_column_is_renamed_and_renamed_back_on_postgresql(test_db: Session, postgres_url: str) -> None:
    """The rename moves the column's name and leaves its type and nullability alone."""
    engine = test_db.get_bind()
    # Released before the DDL: an idle transaction would block it.
    test_db.close()
    config = _alembic_config(postgres_url)
    try:
        command.downgrade(config, _BEFORE_RENAME)
        before = {column["name"] for column in inspect(engine).get_columns(_MEMBERS)}
        assert _OLD_NAME in before
        assert _RENAMED_CAUSE not in before

        command.upgrade(config, _RENAME_REVISION)
        columns = {column["name"]: column for column in inspect(engine).get_columns(_MEMBERS)}
        assert _OLD_NAME not in columns
        assert str(columns[_RENAMED_CAUSE]["type"]) == "VARCHAR(32)"
        assert columns[_RENAMED_CAUSE]["nullable"]
        assert columns[_RENAMED_CAUSE]["default"] is None
    finally:
        # Back at head whatever happened, or every later test on this worker gets a schema its models do not match.
        test_db.close()
        command.upgrade(config, "head")
