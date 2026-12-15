"""The vector store tables, and the ingestion worker's columns, come and go with their revisions on PostgreSQL."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import cast

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, inspect, text
from sqlalchemy.orm import Session

from gateway.models.tenancy import Organization, Workspace

_ALEMBIC_DIR = Path(__file__).resolve().parents[2] / "alembic"
_REVISION = "b8e2d4f6a1c3"
_BEFORE = "a7d3f5b9c1e2"
_INGESTION_REVISION = "c5e7a9b1d3f2"
_KEY_FK = "fk_vector_store_jobs_api_key"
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
    engine = cast(Engine, test_db.get_bind())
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


def test_the_ingestion_columns_come_and_go_with_their_revision_on_postgresql(
    test_db: Session, postgres_url: str
) -> None:
    engine = cast(Engine, test_db.get_bind())
    test_db.close()
    config = _alembic_config(postgres_url)
    added = {"api_key_id", "client_country", "uncounted_attempts", "kept_until", "workspace_id"}
    indexes = {"ix_vector_store_jobs_api_key", "ix_vector_store_jobs_running", "ix_vector_store_jobs_kept"}
    try:
        command.downgrade(config, _REVISION)
        inspector = inspect(engine)
        assert added.isdisjoint(c["name"] for c in inspector.get_columns("vector_store_jobs"))
        assert indexes.isdisjoint(i["name"] for i in inspector.get_indexes("vector_store_jobs"))
        assert "embedding_dimension_requested" not in {c["name"] for c in inspector.get_columns("vector_stores")}

        command.upgrade(config, _INGESTION_REVISION)
        inspector = inspect(engine)
        assert added <= {c["name"] for c in inspector.get_columns("vector_store_jobs")}
        assert "embedding_dimension_requested" in {c["name"] for c in inspector.get_columns("vector_stores")}
        assert indexes <= {i["name"] for i in inspector.get_indexes("vector_store_jobs")}
        (key,) = [fk for fk in inspector.get_foreign_keys("vector_store_jobs") if fk["name"] == _KEY_FK]
        assert (key["referred_table"], key["options"].get("ondelete")) == ("api_keys", "SET NULL")
    finally:
        test_db.close()
        command.upgrade(config, "head")


def test_existing_jobs_get_their_stores_workspace_on_postgresql(test_db: Session, postgres_url: str) -> None:
    """A job queued before the revision is counted by the workspace cap once the revision fills its workspace in."""
    engine = cast(Engine, test_db.get_bind())
    organization = test_db.query(Organization).first()
    assert organization is not None
    workspace = Workspace(name="Before", organization_id=organization.id)
    test_db.add(workspace)
    test_db.commit()
    workspace_id = workspace.id
    test_db.close()
    config = _alembic_config(postgres_url)
    try:
        command.downgrade(config, _REVISION)
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO vector_stores (id, workspace_id, name, metadata, collection_name, embedding_model) "
                    "VALUES ('vs_before', :workspace, 'n', '{}', 'c', 'm')"
                ),
                {"workspace": workspace_id},
            )
            connection.execute(
                text(
                    "INSERT INTO vector_store_files (vector_store_id, file_id, status, chunking_strategy) "
                    "VALUES ('vs_before', 'file-before', 'in_progress', '{}')"
                )
            )
            connection.execute(
                text(
                    "INSERT INTO vector_store_jobs (id, vector_store_id, file_id, kind, status) "
                    "VALUES (:id, 'vs_before', 'file-before', 'ingest_file', 'queued')"
                ),
                {"id": uuid.uuid4()},
            )

        command.upgrade(config, _INGESTION_REVISION)

        with engine.connect() as connection:
            filled = connection.execute(
                text("SELECT workspace_id FROM vector_store_jobs WHERE vector_store_id = 'vs_before'")
            ).scalar_one()
        assert filled == workspace_id
    finally:
        test_db.close()
        command.upgrade(config, "head")


def test_a_downgrade_that_would_lose_a_generation_is_refused_on_postgresql(test_db: Session, postgres_url: str) -> None:
    """A job retried under a new generation marks chunks the earlier schema cannot record: the downgrade is
    refused, so an upgrade after it never backfills a generation that misses them. Without one, the downgrade
    and the upgrade back keep every row's generation."""
    engine = cast(Engine, test_db.get_bind())
    organization = test_db.query(Organization).first()
    assert organization is not None
    workspace = Workspace(name="Rollback", organization_id=organization.id)
    test_db.add(workspace)
    test_db.commit()
    workspace_id = workspace.id
    test_db.close()
    config = _alembic_config(postgres_url)
    job_id, retried = uuid.uuid4(), uuid.uuid4()
    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO vector_stores (id, workspace_id, name, metadata, collection_name, embedding_model) "
                    "VALUES ('vs_rollback', :workspace, 'n', '{}', 'c', 'm')"
                ),
                {"workspace": workspace_id},
            )
            connection.execute(
                text(
                    "INSERT INTO vector_store_files (vector_store_id, file_id, status, chunking_strategy, "
                    "published_generation) VALUES ('vs_rollback', 'file-r', 'completed', '{}', :generation)"
                ),
                {"generation": retried},
            )
            connection.execute(
                text(
                    "INSERT INTO vector_store_jobs (id, vector_store_id, file_id, kind, status, generation) "
                    "VALUES (:id, 'vs_rollback', 'file-r', 'ingest_file', 'succeeded', :generation)"
                ),
                {"id": job_id, "generation": retried},
            )
            connection.execute(
                text(
                    "INSERT INTO vector_store_chunks (vector_store_id, file_id, index_version, chunk_id, ordinal, "
                    "generation) VALUES ('vs_rollback', 'file-r', 1, 'k0', 0, :generation)"
                ),
                {"generation": retried},
            )

        try:
            command.downgrade(config, _REVISION)
        except RuntimeError as exc:
            assert "would lose the generation" in str(exc)
        else:
            raise AssertionError("the downgrade was not refused")
        with engine.connect() as connection:
            assert "generation" in {c["name"] for c in inspect(connection).get_columns("vector_store_jobs")}

        # As before the revision: every generation is its job's id, which an upgrade backfills again.
        with engine.begin() as connection:
            for table, column in (
                ("vector_store_jobs", "generation"),
                ("vector_store_files", "published_generation"),
                ("vector_store_chunks", "generation"),
            ):
                connection.execute(text(f"UPDATE {table} SET {column} = :id"), {"id": job_id})  # noqa: S608
        command.downgrade(config, _REVISION)
        command.upgrade(config, "head")
        with engine.connect() as connection:
            published = connection.execute(
                text("SELECT published_generation FROM vector_store_files WHERE file_id = 'file-r'")
            ).scalar_one()
            chunk = connection.execute(
                text("SELECT generation FROM vector_store_chunks WHERE chunk_id = 'k0'")
            ).scalar_one()
        assert published == chunk == job_id
    finally:
        test_db.close()
        command.upgrade(config, "head")
