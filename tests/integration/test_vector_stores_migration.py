"""The vector store tables come and go with their revision on PostgreSQL."""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect
from sqlalchemy.orm import Session

_ALEMBIC_DIR = Path(__file__).resolve().parents[2] / "alembic"
_REVISION = "b8e2d4f6a1c3"
_BEFORE = "a7d3f5b9c1e2"
_TABLES = {
    "vector_database_connections",
    "vector_stores",
    "vector_store_files",
    "vector_store_chunks",
    "vector_store_jobs",
    "forgotten_vector_stores",
}


def _alembic_config(database_url: str) -> Config:
    config = Config()
    config.set_main_option("script_location", str(_ALEMBIC_DIR))
    config.set_main_option("sqlalchemy.url", database_url)
    config.attributes["configure_logger"] = False
    return config


def test_the_tables_come_and_go_with_their_revision_on_postgresql(test_db: Session, postgres_url: str) -> None:
    engine = test_db.get_bind()
    # Released before the DDL: an idle transaction would block it.
    test_db.close()
    config = _alembic_config(postgres_url)
    try:
        command.downgrade(config, _BEFORE)
        assert _TABLES.isdisjoint(inspect(engine).get_table_names())

        command.upgrade(config, _REVISION)
        inspector = inspect(engine)
        assert _TABLES <= set(inspector.get_table_names())
        queued = {index["name"]: index for index in inspector.get_indexes("vector_store_jobs")}
        assert "ix_vector_store_jobs_queued" in queued
        unique = {c["name"] for c in inspector.get_unique_constraints("vector_database_connections")}
        assert "uq_vector_database_connections_workspace_id" in unique
    finally:
        # Back at head whatever happened, or every later test on this worker gets a schema its models do not match.
        test_db.close()
        command.upgrade(config, "head")
