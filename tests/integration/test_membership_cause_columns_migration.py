"""The ``record_what_switched_a_membership_off`` revision on PostgreSQL, down and up again.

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
_MEMBERS = "organization_member"
_CAUSE = "suspension_cause"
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
        assert {_CAUSE, _GRANTED_THROUGH}.isdisjoint(gone)

        command.upgrade(config, _REVISION)
        columns = {column["name"]: column for column in inspect(engine).get_columns(_MEMBERS)}
        assert str(columns[_CAUSE]["type"]) == "VARCHAR(32)"
        assert columns[_CAUSE]["nullable"]
        assert columns[_CAUSE]["default"] is None
        assert str(columns[_GRANTED_THROUGH]["type"]) == "VARCHAR(32)"
        assert not columns[_GRANTED_THROUGH]["nullable"]
        assert "unknown" in (columns[_GRANTED_THROUGH]["default"] or "")
    finally:
        # Back at head whatever happened, or every later test on this worker gets a schema its models do not match.
        test_db.close()
        command.upgrade(config, "head")
