"""The vector store tables, the ingestion worker's columns and the creator and visibility columns come and go
with their revisions on PostgreSQL."""

from __future__ import annotations

import asyncio
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import Engine, inspect, text
from sqlalchemy.orm import Session

from gateway.models.tenancy import Organization, Workspace
from gateway.models.users import User

from ._lock_waits import until_a_session_waits_on_a_lock

_ALEMBIC_DIR = Path(__file__).resolve().parents[2] / "alembic"
_REVISION = "b8e2d4f6a1c3"
_BEFORE = "a7d3f5b9c1e2"
_VISIBILITY_REVISION = "e6c8a0b2d4f7"
_INGESTION_REVISION = "c5e7a9b1d3f2"
_BEFORE_VISIBILITY = "d4f7a2c9e1b5"
_RETRY_REVISION = "f2b6d8a4c0e1"
_BEFORE_RETRY = "d3a7c9e1f5b2"
_CERTIFICATE_REVISION = "a9c1e3f5b7d2"
_PUBLICATIONS_REVISION = "a8c3e5f7b1d4"
_COSTS_REVISION = "d3f7b1a9c5e8"
_BEFORE_COSTS = "ea33948b600a"
_ROLLBACKS_REVISION = "b6e1d4f8a2c7"
_KEY_FK = "fk_vector_store_jobs_api_key"
_USER_FK = "fk_vector_store_jobs_user"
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
    added = {"api_key_id", "user_id", "client_country", "uncounted_attempts", "kept_until", "workspace_id"}
    indexes = {
        "ix_vector_store_jobs_api_key",
        "ix_vector_store_jobs_user",
        "ix_vector_store_jobs_running",
        "ix_vector_store_jobs_kept",
    }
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
        keys = {fk["name"]: fk for fk in inspector.get_foreign_keys("vector_store_jobs")}
        for name, referred in ((_KEY_FK, "api_keys"), (_USER_FK, "users")):
            assert (keys[name]["referred_table"], keys[name]["options"].get("ondelete")) == (referred, "SET NULL")
    finally:
        test_db.close()
        command.upgrade(config, "head")


def test_existing_jobs_get_their_stores_workspace_on_postgresql(test_db: Session, postgres_url: str) -> None:
    """A job queued before the revision gets its workspace, and is failed with its file: it names no key to bill."""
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
            job = connection.execute(text("SELECT status, last_error FROM vector_store_jobs")).one()
            file = connection.execute(text("SELECT status, last_error_message FROM vector_store_files")).one()
        assert filled == workspace_id
        assert job == file
        assert job[0] == "failed"
        assert "attach it again" in job[1]
    finally:
        test_db.close()
        command.upgrade(config, "head")


def test_a_downgrade_is_refused_while_a_file_or_a_removals_record_is_left_and_clean_after_on_postgresql(
    test_db: Session, postgres_url: str
) -> None:
    """Refused before any change while a store holds a file or a removal left a record, so the schema and the
    revision stay at head; once both are gone it drops everything the revision added, and the upgrade back
    restores it."""
    engine = cast(Engine, test_db.get_bind())
    organization = test_db.query(Organization).first()
    assert organization is not None
    workspace = Workspace(name="Rollback", organization_id=organization.id)
    test_db.add(workspace)
    test_db.commit()
    workspace_id = workspace.id
    test_db.close()
    config = _alembic_config(postgres_url)
    # A later revision's columns stay too: losing who a private store belongs to would share it on the way back up.
    added_to_stores = {"embedding_dimension_requested", "embedding_target", "removing_at", "created_by", "visibility"}
    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO vector_stores "
                    "(id, workspace_id, name, metadata, collection_name, embedding_model, visibility) "
                    "VALUES ('vs_rollback', :workspace, 'n', '{}', 'c', 'm', 'workspace')"
                ),
                {"workspace": workspace_id},
            )
            connection.execute(
                text(
                    "INSERT INTO vector_store_files (vector_store_id, file_id, status, chunking_strategy) "
                    "VALUES ('vs_rollback', 'file-r', 'completed', '{}')"
                )
            )

        try:
            command.downgrade(config, _REVISION)
        except RuntimeError as exc:
            assert "holds a file" in str(exc)
        else:
            raise AssertionError("the downgrade was not refused")
        inspector = inspect(engine)
        assert added_to_stores <= {c["name"] for c in inspector.get_columns("vector_stores")}
        assert "vector_store_leftovers" in inspector.get_table_names()
        with engine.connect() as connection:
            assert connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == (
                ScriptDirectory.from_config(config).get_current_head()
            )

        # A removal's record is the only trace of chunks that may have landed late, so it holds the downgrade too.
        with engine.begin() as connection:
            connection.execute(text("DELETE FROM vector_store_files"))
            connection.execute(
                text(
                    "INSERT INTO vector_store_leftovers (id, workspace_id, vector_store_id, collection_names, "
                    "generations) VALUES (:id, :workspace, 'vs_rollback', '[]', '[]')"
                ),
                {"id": uuid.uuid4(), "workspace": workspace_id},
            )
        with pytest.raises(RuntimeError, match="vector_store_leftovers holds a"):
            command.downgrade(config, _REVISION)
        assert added_to_stores <= {c["name"] for c in inspect(engine).get_columns("vector_stores")}

        with engine.begin() as connection:
            connection.execute(text("DELETE FROM vector_store_leftovers"))
        command.downgrade(config, _REVISION)
        inspector = inspect(engine)
        assert added_to_stores.isdisjoint(c["name"] for c in inspector.get_columns("vector_stores"))
        assert "removing_at" not in {c["name"] for c in inspector.get_columns("vector_store_files")}
        assert "vector_store_leftovers" not in inspector.get_table_names()

        command.upgrade(config, "head")
        inspector = inspect(engine)
        assert added_to_stores <= {c["name"] for c in inspector.get_columns("vector_stores")}
        assert "removing_at" in {c["name"] for c in inspector.get_columns("vector_store_files")}
        assert "vector_store_leftovers" in inspector.get_table_names()
    finally:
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
        command.downgrade(config, _BEFORE_VISIBILITY)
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

        with pytest.raises(RuntimeError, match="while a vector store is private"):
            command.downgrade(config, _BEFORE_VISIBILITY)
        with engine.begin() as connection:
            connection.execute(text("UPDATE vector_stores SET visibility = 'workspace'"))

        command.downgrade(config, _BEFORE_VISIBILITY)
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


def test_the_downgrade_waits_for_a_store_being_written_and_is_refused_once_it_is_private_on_postgresql(
    test_db: Session, postgres_url: str, db_session_factory: Callable[[], Session]
) -> None:
    """An instance still running can commit a private store after the check looked and before the columns go."""
    engine = cast(Engine, test_db.get_bind())
    organization = test_db.query(Organization).first()
    assert organization is not None
    workspace = Workspace(name="Writing", organization_id=organization.id)
    test_db.add(workspace)
    test_db.commit()
    workspace_id = workspace.id
    test_db.close()
    config = _alembic_config(postgres_url)
    outcome: list[str] = []

    def downgrade() -> None:
        try:
            command.downgrade(config, _BEFORE_VISIBILITY)
            outcome.append("downgraded")
        except RuntimeError as exc:
            outcome.append(str(exc))

    writer = engine.connect()
    try:
        transaction = writer.begin()
        writer.execute(
            text(
                "INSERT INTO vector_stores (id, workspace_id, metadata, collection_name, embedding_model) "
                "VALUES ('vs_late', :workspace, '{}', 'c', 'm')"
            ),
            {"workspace": workspace_id},
        )
        thread = threading.Thread(target=downgrade)
        thread.start()
        asyncio.run(until_a_session_waits_on_a_lock(db_session_factory))
        transaction.commit()
        thread.join(60)

        assert len(outcome) == 1
        assert "is refused while a vector store is private" in outcome[0]
        assert (
            writer.execute(text("SELECT visibility FROM vector_stores WHERE id = 'vs_late'")).scalar_one() == "private"
        )
    finally:
        writer.close()
        command.upgrade(config, "head")


def test_removal_records_get_their_stores_privacy_and_a_given_up_files_record_holds_the_downgrade_on_postgresql(
    test_db: Session, postgres_url: str
) -> None:
    engine = cast(Engine, test_db.get_bind())
    organization = test_db.query(Organization).first()
    assert organization is not None
    workspace = Workspace(name="Retry", organization_id=organization.id)
    probed = Workspace(name="Probed", organization_id=organization.id)
    test_db.add_all([workspace, probed, User(user_id="ada")])
    test_db.commit()
    workspace_id = workspace.id
    probed_id = probed.id
    test_db.close()
    config = _alembic_config(postgres_url)
    added = {
        "attempts",
        "failures",
        "run_after",
        "late_writes_until",
        "deleted_once",
        "last_error",
        "visibility",
        "created_by",
        "provider",
        "api_base",
        "kept_database_id",
    }
    try:
        command.downgrade(config, _BEFORE_RETRY)
        assert added.isdisjoint(c["name"] for c in inspect(engine).get_columns("vector_store_leftovers"))
        assert "vector_store_removal_databases" not in inspect(engine).get_table_names()
        with engine.begin() as connection:
            for store_id, visibility in (("vs_shared", "workspace"), ("vs_mine", "private")):
                connection.execute(
                    text(
                        "INSERT INTO vector_stores (id, workspace_id, name, metadata, collection_name, "
                        "embedding_model, visibility, created_by) "
                        "VALUES (:id, :workspace, :id, '{}', 'c', 'm', :visibility, 'ada')"
                    ),
                    {"id": store_id, "workspace": workspace_id, "visibility": visibility},
                )
            connection_id = uuid.uuid4()
            connection.execute(
                text(
                    "INSERT INTO vector_database_connections (id, workspace_id, provider, api_base, revision) "
                    "VALUES (:id, :workspace, 'qdrant', 'https://who:secret@1.1.1.1:6333/base', 1)"
                ),
                {"id": connection_id, "workspace": workspace_id},
            )
            # Never moved nor given another key, only tested since the removal: its address is the removal's.
            probed_connection = uuid.uuid4()
            connection.execute(
                text(
                    "INSERT INTO vector_database_connections (id, workspace_id, provider, api_base, last_probe_at) "
                    "VALUES (:id, :workspace, 'qdrant', 'https://2.2.2.2:6333', now())"
                ),
                {"id": probed_connection, "workspace": probed_id},
            )
            connection.execute(
                text(
                    "INSERT INTO vector_store_leftovers (id, workspace_id, vector_store_id, collection_names, "
                    "generations, connection_id, removed_at) VALUES (:id, :workspace, 'vs_probed', '[]', '[]', "
                    ":connection, '2000-01-01T00:00:00+00:00')"
                ),
                {"id": uuid.uuid4(), "workspace": probed_id, "connection": probed_connection},
            )
            connection.execute(
                text(
                    "INSERT INTO vector_store_leftovers (id, workspace_id, vector_store_id, collection_names, "
                    "generations, connection_id) VALUES (:id, :workspace, 'vs_tenant', '[]', '[]', :connection)"
                ),
                {"id": uuid.uuid4(), "workspace": workspace_id, "connection": connection_id},
            )
            # Left before the connection last changed: where its data is, the connection no longer says.
            connection.execute(
                text(
                    "INSERT INTO vector_store_leftovers (id, workspace_id, vector_store_id, collection_names, "
                    "generations, connection_id, removed_at) VALUES (:id, :workspace, 'vs_moved', "
                    "'[\"otari_vs_moved_v1\"]', '[]', :connection, '2000-01-01T00:00:00+00:00')"
                ),
                {"id": uuid.uuid4(), "workspace": workspace_id, "connection": connection_id},
            )
            for store_id in ("vs_shared", "vs_mine", "vs_gone"):
                connection.execute(
                    text(
                        "INSERT INTO vector_store_leftovers (id, workspace_id, vector_store_id, collection_names, "
                        "generations, operator_database) VALUES (:id, :workspace, :store, '[]', '[]', 'qdrant:abc')"
                    ),
                    {"id": uuid.uuid4(), "workspace": workspace_id, "store": store_id},
                )

        command.upgrade(config, _RETRY_REVISION)
        with engine.connect() as connection:
            rows = connection.execute(
                text(
                    "SELECT vector_store_id, visibility, created_by, vector_store_name, attempts, deleted_once, "
                    "provider FROM vector_store_leftovers"
                )
            ).all()
        with engine.connect() as connection:
            tenant = connection.execute(
                text("SELECT provider, api_base FROM vector_store_leftovers WHERE vector_store_id = 'vs_tenant'")
            ).one()
        assert tuple(tenant) == ("qdrant", "https://1.1.1.1:6333/base")
        assert [row[6] for row in rows if row[0] == "vs_probed"] == ["qdrant"]
        with engine.connect() as connection:
            assert (
                connection.execute(
                    text("SELECT 1 FROM vector_store_leftovers WHERE vector_store_id = 'vs_moved'")
                ).first()
                is None
            )
            moved = connection.execute(
                text(
                    "SELECT provider, api_base, reason, forgotten_by, collection_names FROM forgotten_vector_stores "
                    "WHERE vector_store_id = 'vs_moved'"
                )
            ).one()
        assert tuple(moved[:4]) == ("unknown", None, "database_changed", "otari")
        assert "otari_vs_moved_v1" in str(moved[4])
        rows = [row for row in rows if row[0] not in ("vs_moved", "vs_probed")]
        rows = [row for row in rows if row[0] != "vs_tenant"]
        assert {row[0]: tuple(row[1:]) for row in rows} == {
            "vs_shared": ("workspace", "ada", "vs_shared", 0, False, "qdrant"),
            "vs_mine": ("private", "ada", None, 0, False, "qdrant"),
            "vs_gone": ("private", None, None, 0, False, "qdrant"),
        }

        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO forgotten_vector_stores (id, workspace_id, vector_store_id, collection_names, "
                    "provider, forgotten_by, visibility, file_id, generations, reason) VALUES (:id, :workspace, "
                    "'vs_gone', '[]', 'qdrant', 'otari', 'private', 'file-1', '[]', 'unreachable')"
                ),
                {"id": uuid.uuid4(), "workspace": workspace_id},
            )
        with pytest.raises(RuntimeError, match="removal still waiting"):
            command.downgrade(config, _BEFORE_RETRY)
        assert "attempts" in {c["name"] for c in inspect(engine).get_columns("vector_store_leftovers")}

        with engine.begin() as connection:
            connection.execute(text("DELETE FROM vector_store_leftovers"))
        with pytest.raises(RuntimeError, match="one file's chunks"):
            command.downgrade(config, _BEFORE_RETRY)
        assert "file_id" in {c["name"] for c in inspect(engine).get_columns("forgotten_vector_stores")}

        with engine.begin() as connection:
            connection.execute(text("DELETE FROM forgotten_vector_stores WHERE file_id IS NOT NULL"))
        command.downgrade(config, _BEFORE_RETRY)
        inspector = inspect(engine)
        assert added.isdisjoint(c["name"] for c in inspector.get_columns("vector_store_leftovers"))
        assert "reason" not in {c["name"] for c in inspector.get_columns("forgotten_vector_stores")}
    finally:
        test_db.close()
        with engine.begin() as connection:
            connection.execute(text("DELETE FROM vector_store_leftovers"))
            connection.execute(text("DELETE FROM vector_stores WHERE id IN ('vs_shared', 'vs_mine')"))
            connection.execute(
                text("DELETE FROM vector_database_connections WHERE workspace_id IN (:w, :p)"),
                {"w": workspace_id, "p": probed_id},
            )
            connection.execute(text("DELETE FROM users WHERE user_id = 'ada'"))
        command.upgrade(config, "head")


def test_the_ca_certificate_columns_come_and_go_with_their_revision_on_postgresql(
    test_db: Session, postgres_url: str
) -> None:
    engine = cast(Engine, test_db.get_bind())
    test_db.close()
    config = _alembic_config(postgres_url)
    before = cast(str, ScriptDirectory.from_config(config).get_revision(_CERTIFICATE_REVISION).down_revision)
    tables = ("vector_database_connections", "vector_store_removal_databases")
    try:
        command.downgrade(config, before)
        for table in tables:
            assert "ca_certificate" not in {c["name"] for c in inspect(engine).get_columns(table)}
        command.upgrade(config, _CERTIFICATE_REVISION)
        for table in tables:
            (column,) = [c for c in inspect(engine).get_columns(table) if c["name"] == "ca_certificate"]
            assert column["nullable"] is True
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO forgotten_vector_stores (id, workspace_id, vector_store_id, collection_names, "
                    "provider, forgotten_by, visibility, reason) VALUES "
                    "(gen_random_uuid(), gen_random_uuid(), 'vs_x', '[]', 'pgvector', 'otari', 'workspace', "
                    "'database_not_allowed')"
                )
            )
        command.downgrade(config, before)
        with engine.begin() as connection:
            reasons = connection.execute(text("SELECT reason FROM forgotten_vector_stores")).scalars().all()
            connection.execute(text("DELETE FROM forgotten_vector_stores WHERE vector_store_id = 'vs_x'"))
        assert reasons == ["unreachable"], "the version before does not read the other"
    finally:
        test_db.close()
        command.upgrade(config, "head")


def test_searchable_files_are_recorded_per_index_while_a_worker_is_mid_file_on_postgresql(
    test_db: Session, postgres_url: str
) -> None:
    """The copy waits for a worker's open transaction, so a file completed in it is recorded too, and one still
    being ingested is not."""
    engine = cast(Engine, test_db.get_bind())
    organization = test_db.query(Organization).first()
    assert organization is not None
    workspace = Workspace(name="Publications", organization_id=organization.id)
    test_db.add(workspace)
    test_db.commit()
    workspace_id = workspace.id
    test_db.close()
    config = _alembic_config(postgres_url)
    before = ScriptDirectory.from_config(config).get_revision(_PUBLICATIONS_REVISION).down_revision
    done, just_done = uuid.uuid4(), uuid.uuid4()
    failures: list[BaseException] = []

    def upgrade() -> None:
        try:
            command.upgrade(config, _PUBLICATIONS_REVISION)
        except BaseException as exc:  # noqa: BLE001 - reported by the test's own thread
            failures.append(exc)

    try:
        command.downgrade(config, cast(str, before))
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO vector_stores (id, workspace_id, metadata, collection_name, embedding_model) "
                    "VALUES ('vs_pub', :workspace, '{}', 'c', 'm')"
                ),
                {"workspace": workspace_id},
            )
            for file_id, status, generation in (
                ("done", "completed", done),
                ("finishing", "in_progress", None),
                ("busy", "in_progress", None),
            ):
                connection.execute(
                    text(
                        "INSERT INTO vector_store_files (vector_store_id, file_id, status, chunking_strategy, "
                        "published_generation) VALUES ('vs_pub', :file, :status, '{}', :generation)"
                    ),
                    {"file": file_id, "status": status, "generation": generation},
                )
        migration = threading.Thread(target=upgrade)
        with engine.begin() as worker:
            worker.execute(
                text(
                    "UPDATE vector_store_files SET status = 'completed', published_generation = :generation "
                    "WHERE file_id = 'finishing'"
                ),
                {"generation": just_done},
            )
            migration.start()
            asyncio.run(until_a_session_waits_on_a_lock(lambda: Session(engine)))
        migration.join(timeout=60)
        assert not migration.is_alive()
        assert failures == []
        with engine.connect() as connection:
            recorded = connection.execute(
                text("SELECT file_id, index_version, generation FROM vector_store_file_publications ORDER BY file_id")
            ).all()
        assert [tuple(row) for row in recorded] == [("done", 1, done), ("finishing", 1, just_done)]
    finally:
        with engine.begin() as connection:
            connection.execute(text("DELETE FROM vector_stores WHERE id = 'vs_pub'"))
        command.upgrade(config, "head")


@pytest.mark.parametrize("direction", ["upgrade", "downgrade"])
def test_a_searchable_file_being_removed_does_not_deadlock_the_publications_revision_on_postgresql(
    test_db: Session, postgres_url: str, direction: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A removal locks the file's row, then deletes it. The revision waits for it rather than each for the other."""
    engine = cast(Engine, test_db.get_bind())
    organization = test_db.query(Organization).first()
    assert organization is not None
    workspace = Workspace(name="Removal", organization_id=organization.id)
    test_db.add(workspace)
    test_db.commit()
    workspace_id = workspace.id
    test_db.close()
    # A statement that cannot get its lock fails, on this thread and the migration's, rather than hanging.
    monkeypatch.setenv("PGOPTIONS", "-c lock_timeout=60s")
    engine.dispose()
    config = _alembic_config(postgres_url)
    before = cast(str, ScriptDirectory.from_config(config).get_revision(_PUBLICATIONS_REVISION).down_revision)
    failures: list[BaseException] = []

    def migrate() -> None:
        try:
            if direction == "upgrade":
                command.upgrade(config, _PUBLICATIONS_REVISION)
            else:
                command.downgrade(config, before)
        except BaseException as exc:  # noqa: BLE001 - reported by the test's own thread
            failures.append(exc)

    migration = threading.Thread(target=migrate, daemon=True)
    try:
        command.downgrade(config, before)
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO vector_stores (id, workspace_id, metadata, collection_name, embedding_model) "
                    "VALUES ('vs_pub', :workspace, '{}', 'c', 'm')"
                ),
                {"workspace": workspace_id},
            )
            for file_id in ("going", "staying"):
                connection.execute(
                    text(
                        "INSERT INTO vector_store_files (vector_store_id, file_id, status, chunking_strategy, "
                        "published_generation) VALUES ('vs_pub', :file, 'completed', '{}', :generation)"
                    ),
                    {"file": file_id, "generation": uuid.uuid4()},
                )
        if direction == "downgrade":
            command.upgrade(config, _PUBLICATIONS_REVISION)
        with engine.begin() as removal:
            removal.execute(text("SELECT 1 FROM vector_store_files WHERE file_id = 'going' FOR UPDATE"))
            migration.start()
            asyncio.run(until_a_session_waits_on_a_lock(lambda: Session(engine)))
            removal.execute(text("DELETE FROM vector_store_files WHERE file_id = 'going'"))
        migration.join(timeout=90)
        assert not migration.is_alive()
        assert failures == []
        if direction == "upgrade":
            with engine.connect() as connection:
                recorded = connection.execute(text("SELECT file_id FROM vector_store_file_publications")).scalars()
                assert list(recorded) == ["staying"]
    finally:
        # Alembic's context is process-wide, so the cleanup cannot run beside a migration.
        if migration.ident is not None:
            migration.join(timeout=90)
        assert not migration.is_alive(), "the migration did not finish, so the schema is left as it is"
        with engine.begin() as connection:
            connection.execute(text("DELETE FROM vector_stores WHERE id = 'vs_pub'"))
        command.upgrade(config, "head")


@pytest.mark.parametrize("direction", ["upgrade", "downgrade"])
def test_going_back_comes_and_goes_beside_a_worker_that_holds_a_store_on_postgresql(
    test_db: Session, postgres_url: str, direction: str
) -> None:
    """A worker locks the store, then its run. The revision waits for it rather than each for the other."""
    engine = cast(Engine, test_db.get_bind())
    organization = test_db.query(Organization).first()
    assert organization is not None
    workspace = Workspace(name="Back", organization_id=organization.id)
    test_db.add(workspace)
    test_db.commit()
    workspace_id = workspace.id
    test_db.close()
    config = _alembic_config(postgres_url)
    failures: list[BaseException] = []

    def migrate() -> None:
        try:
            if direction == "upgrade":
                command.upgrade(config, _ROLLBACKS_REVISION)
            else:
                command.downgrade(config, _COSTS_REVISION)
        except BaseException as exc:  # noqa: BLE001 - reported by the test's own thread
            failures.append(exc)

    def runs() -> list[tuple[str, bool]]:
        with engine.connect() as connection:
            query = "SELECT id, old_index_removed_at IS NOT NULL FROM vector_store_reindexes ORDER BY id"
            return [(row[0], row[1]) for row in connection.execute(text(query))]

    add_run = (
        "INSERT INTO vector_store_reindexes (id, vector_store_id, workspace_id, status, from_index_version, "
        "from_collection, from_embedding_model, to_index_version, to_collection, to_embedding_model, completed_at, "
        "old_index_removed_at) VALUES (:id, 'vs_back', :workspace, 'completed', :left, 'c', 'm', :built, 'c2', 'm2', "
        "now(), :removed)"
    )
    try:
        command.downgrade(config, _COSTS_REVISION)
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO vector_stores (id, workspace_id, metadata, collection_name, embedding_model) "
                    "VALUES ('vs_back', :workspace, '{}', 'c', 'm')"
                ),
                {"workspace": workspace_id},
            )
            first = {"id": "vsri_1", "workspace": workspace_id, "left": 1, "built": 2, "removed": None}
            connection.execute(text(add_run), first)
        if direction == "downgrade":
            command.upgrade(config, _ROLLBACKS_REVISION)
            with engine.begin() as connection:
                connection.execute(
                    text(add_run), first | {"id": "vsri_2", "left": 2, "built": 1, "removed": "2026-12-30 00:00:00+00"}
                )
                connection.execute(text("UPDATE vector_store_reindexes SET rolls_back = 'vsri_1' WHERE id = 'vsri_2'"))
                connection.execute(
                    text(
                        "INSERT INTO vector_store_jobs (id, generation, vector_store_id, workspace_id, kind, status, "
                        "reindex_id) VALUES (:id, :id, 'vs_back', :workspace, 'reindex_store', 'succeeded', 'vsri_2')"
                    ),
                    {"id": uuid.uuid4(), "workspace": workspace_id},
                )
        migration = threading.Thread(target=migrate)
        with engine.begin() as worker:
            worker.execute(text("SELECT 1 FROM vector_stores WHERE id = 'vs_back' FOR UPDATE"))
            migration.start()
            asyncio.run(until_a_session_waits_on_a_lock(lambda: Session(engine)))
            worker.execute(text("SELECT 1 FROM vector_store_reindexes WHERE id = 'vsri_1' FOR UPDATE"))
        migration.join(timeout=60)
        assert not migration.is_alive()
        assert failures == []
        assert runs() == [("vsri_1", direction == "downgrade")]
        if direction == "downgrade":
            with engine.connect() as connection:
                jobs = text("SELECT COUNT(*) FROM vector_store_jobs WHERE vector_store_id = 'vs_back'")
                assert connection.execute(jobs).scalar_one() == 0
    finally:
        with engine.begin() as connection:
            connection.execute(text("DELETE FROM vector_stores WHERE id = 'vs_back'"))
        command.upgrade(config, "head")


@pytest.mark.parametrize("direction", ["upgrade", "downgrade"])
def test_re_index_costs_come_and_go_beside_a_worker_that_holds_a_store_on_postgresql(
    test_db: Session, postgres_url: str, direction: str
) -> None:
    """A worker locks the store, then its run. The revisions wait for it rather than each for the other. The upgrade
    goes to the last one, as a deployment's does, in one transaction.
    """
    engine = cast(Engine, test_db.get_bind())
    organization = test_db.query(Organization).first()
    assert organization is not None
    workspace = Workspace(name="Costs", organization_id=organization.id)
    test_db.add(workspace)
    test_db.commit()
    workspace_id = workspace.id
    test_db.close()
    config = _alembic_config(postgres_url)
    failures: list[BaseException] = []

    def migrate() -> None:
        try:
            if direction == "upgrade":
                command.upgrade(config, "head")
            else:
                command.downgrade(config, _BEFORE_COSTS)
        except BaseException as exc:  # noqa: BLE001 - reported by the test's own thread
            failures.append(exc)

    try:
        command.downgrade(config, _BEFORE_COSTS)
        if direction == "downgrade":
            command.upgrade(config, _COSTS_REVISION)
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO vector_stores (id, workspace_id, metadata, collection_name, embedding_model) "
                    "VALUES ('vs_costs', :workspace, '{}', 'c', 'm')"
                ),
                {"workspace": workspace_id},
            )
            connection.execute(
                text(
                    "INSERT INTO vector_store_reindexes (id, vector_store_id, workspace_id, status, "
                    "from_index_version, from_collection, from_embedding_model, to_index_version, to_collection, "
                    "to_embedding_model) VALUES ('vsri_costs', 'vs_costs', :workspace, 'cancelled', 1, 'c', 'm', 2, "
                    "'c2', 'm2')"
                ),
                {"workspace": workspace_id},
            )
        migration = threading.Thread(target=migrate)
        with engine.begin() as worker:
            worker.execute(text("SELECT 1 FROM vector_stores WHERE id = 'vs_costs' FOR UPDATE"))
            migration.start()
            asyncio.run(until_a_session_waits_on_a_lock(lambda: Session(engine)))
            worker.execute(text("SELECT 1 FROM vector_store_reindexes WHERE id = 'vsri_costs' FOR UPDATE"))
        migration.join(timeout=60)
        assert not migration.is_alive()
        assert failures == []
        columns = {column["name"] for column in inspect(engine).get_columns("vector_store_reindexes")}
        assert ("estimated_cost" in columns) is (direction == "upgrade")
    finally:
        with engine.begin() as connection:
            connection.execute(text("DELETE FROM vector_stores WHERE id = 'vs_costs'"))
        command.upgrade(config, "head")
