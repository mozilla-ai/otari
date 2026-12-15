"""The vector store tables and their later columns come and go with their revisions on PostgreSQL."""

from __future__ import annotations

import uuid
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, inspect, text
from sqlalchemy.orm import Session

_ALEMBIC_DIR = Path(__file__).resolve().parents[2] / "alembic"
_REVISION = "b8e2d4f6a1c3"
_BEFORE = "a7d3f5b9c1e2"
_VISIBILITY_REVISION = "e6c8a0b2d4f7"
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


def test_stores_that_existed_stay_shared_across_the_visibility_revision_on_postgresql(
    test_db: Session, postgres_url: str
) -> None:
    engine = test_db.get_bind()
    assert isinstance(engine, Engine)
    test_db.close()
    config = _alembic_config(postgres_url)
    organization_id, workspace_id = uuid.uuid4(), uuid.uuid4()
    try:
        command.downgrade(config, _REVISION)
        with engine.begin() as connection:
            connection.execute(
                text("INSERT INTO organization (id, name, slug) VALUES (:id, 'Org', :slug)"),
                {"id": organization_id, "slug": f"org-{organization_id.hex[:8]}"},
            )
            connection.execute(
                text(
                    "INSERT INTO workspace (id, organization_id, name, activation_classification) "
                    "VALUES (:id, :organization_id, 'Main', 'eligible')"
                ),
                {"id": workspace_id, "organization_id": organization_id},
            )
            connection.execute(
                text(
                    "INSERT INTO vector_stores (id, workspace_id, metadata, collection_name, embedding_model) "
                    "VALUES ('vs_before', :workspace_id, '{}', 'c', 'm')"
                ),
                {"workspace_id": workspace_id},
            )
            connection.execute(
                text(
                    "INSERT INTO forgotten_vector_stores "
                    "(id, workspace_id, vector_store_id, provider, collection_names, forgotten_by) "
                    "VALUES (:id, :workspace_id, 'vs_gone', 'qdrant', '[]', 'someone')"
                ),
                {"id": uuid.uuid4(), "workspace_id": workspace_id},
            )

        command.upgrade(config, _VISIBILITY_REVISION)
        with engine.begin() as connection:
            existing = connection.execute(
                text("SELECT visibility, created_by FROM vector_stores WHERE id = 'vs_before'")
            ).one()
            connection.execute(
                text(
                    "INSERT INTO vector_stores (id, workspace_id, metadata, collection_name, embedding_model) "
                    "VALUES ('vs_after', :workspace_id, '{}', 'c', 'm')"
                ),
                {"workspace_id": workspace_id},
            )
            fresh = connection.execute(text("SELECT visibility FROM vector_stores WHERE id = 'vs_after'")).scalar_one()
            record = connection.execute(
                text("SELECT visibility, created_by FROM forgotten_vector_stores WHERE workspace_id = :id"),
                {"id": workspace_id},
            ).one()
        assert tuple(existing) == ("workspace", None)
        assert fresh == "private"
        assert tuple(record) == ("workspace", None)

        command.downgrade(config, _REVISION)
        columns = {column["name"] for column in inspect(engine).get_columns("vector_stores")}
        assert {"visibility", "created_by"}.isdisjoint(columns)
        columns = {column["name"] for column in inspect(engine).get_columns("forgotten_vector_stores")}
        assert {"visibility", "created_by"}.isdisjoint(columns)
    finally:
        test_db.close()
        with engine.begin() as connection:
            connection.execute(text("DELETE FROM vector_stores WHERE workspace_id = :id"), {"id": workspace_id})
            connection.execute(
                text("DELETE FROM forgotten_vector_stores WHERE workspace_id = :id"), {"id": workspace_id}
            )
            connection.execute(text("DELETE FROM workspace WHERE id = :id"), {"id": workspace_id})
            connection.execute(text("DELETE FROM organization WHERE id = :id"), {"id": organization_id})
        command.upgrade(config, "head")
