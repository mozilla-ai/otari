"""Add the vector store tables.

The bookkeeping Otari keeps for vector stores whose chunks live in a tenant's own
vector database: the database connection per workspace, the stores, the files
attached to them, the chunk ids written for each file, and the ingestion jobs a
worker claims, each naming the API key its embedding calls are billed to. No table holds document text or a vector.

Revision ID: b8e2d4f6a1c3
Revises: f3c7a81d4e52
Create Date: 2026-12-14
"""

from collections.abc import Sequence
from datetime import datetime

import sqlalchemy as sa
from alembic import op

revision: str = "b8e2d4f6a1c3"
down_revision: str | Sequence[str] | None = "f3c7a81d4e52"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _timestamps() -> list[sa.Column[datetime]]:
    return [
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    ]


def upgrade() -> None:
    op.create_table(
        "vector_database_connections",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("workspace_id", sa.Uuid(), nullable=False),
        sa.Column("provider", sa.String(length=64), nullable=False),
        sa.Column("api_base", sa.String(length=1024), nullable=False),
        sa.Column("encrypted_api_key", sa.Text(), nullable=True),
        sa.Column("last4", sa.String(length=8), nullable=True),
        sa.Column("default_embedding_model", sa.String(length=255), nullable=True),
        sa.Column("default_embedding_dimension", sa.Integer(), nullable=True),
        sa.Column("last_probe_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_probe_ok", sa.Boolean(), nullable=True),
        sa.Column("last_probe_error", sa.String(length=64), nullable=True),
        sa.Column("capabilities", sa.JSON(), nullable=True),
        *_timestamps(),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspace.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("workspace_id", name="uq_vector_database_connections_workspace_id"),
    )
    op.create_table(
        "vector_stores",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("workspace_id", sa.Uuid(), nullable=False),
        sa.Column("connection_id", sa.Uuid(), nullable=True),
        sa.Column("name", sa.String(length=512), nullable=True),
        sa.Column("metadata", sa.JSON(), nullable=False),
        sa.Column("expires_after", sa.JSON(), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_active_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("collection_name", sa.String(length=255), nullable=False),
        sa.Column("collection_created", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("embedding_model", sa.String(length=255), nullable=False),
        sa.Column("embedding_dimension", sa.Integer(), nullable=True),
        sa.Column("index_version", sa.Integer(), server_default="1", nullable=False),
        sa.Column("next_index_version", sa.Integer(), nullable=True),
        sa.Column("next_embedding_model", sa.String(length=255), nullable=True),
        sa.Column("next_embedding_dimension", sa.Integer(), nullable=True),
        *_timestamps(),
        sa.CheckConstraint("index_version >= 1", name="ck_vector_stores_index_version"),
        sa.CheckConstraint(
            "next_index_version IS NULL OR next_index_version > index_version",
            name="ck_vector_stores_next_index_version",
        ),
        sa.ForeignKeyConstraint(["connection_id"], ["vector_database_connections.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspace.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_vector_stores_connection_id", "vector_stores", ["connection_id"], unique=False)
    op.create_index(
        "ix_vector_stores_workspace_created", "vector_stores", ["workspace_id", "created_at", "id"], unique=False
    )
    op.create_table(
        "vector_store_files",
        sa.Column("vector_store_id", sa.String(length=64), nullable=False),
        sa.Column("file_id", sa.String(length=255), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("last_error_code", sa.String(length=64), nullable=True),
        sa.Column("last_error_message", sa.String(length=1024), nullable=True),
        sa.Column("attributes", sa.JSON(), nullable=True),
        sa.Column("chunking_strategy", sa.JSON(), nullable=False),
        sa.Column("chunk_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("usage_bytes", sa.Integer(), server_default="0", nullable=False),
        sa.Column("index_version", sa.Integer(), server_default="1", nullable=False),
        *_timestamps(),
        sa.CheckConstraint(
            "status IN ('in_progress', 'completed', 'failed', 'cancelled')", name="ck_vector_store_files_status"
        ),
        sa.ForeignKeyConstraint(["vector_store_id"], ["vector_stores.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("vector_store_id", "file_id"),
    )
    op.create_index(
        "ix_vector_store_files_store_created",
        "vector_store_files",
        ["vector_store_id", "created_at", "file_id"],
        unique=False,
    )
    op.create_table(
        "vector_store_chunks",
        sa.Column("vector_store_id", sa.String(length=64), nullable=False),
        sa.Column("file_id", sa.String(length=255), nullable=False),
        sa.Column("index_version", sa.Integer(), nullable=False),
        sa.Column("chunk_id", sa.String(length=256), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(
            ["vector_store_id", "file_id"],
            ["vector_store_files.vector_store_id", "vector_store_files.file_id"],
            name="fk_vector_store_chunks_file",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("vector_store_id", "file_id", "index_version", "chunk_id"),
    )
    op.create_table(
        "vector_store_jobs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("vector_store_id", sa.String(length=64), nullable=False),
        sa.Column("file_id", sa.String(length=255), nullable=True),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("api_key_id", sa.String(), nullable=True),
        sa.Column("client_country", sa.String(length=2), nullable=True),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("attempts", sa.Integer(), server_default="0", nullable=False),
        sa.Column("uncounted_attempts", sa.Integer(), server_default="0", nullable=False),
        sa.Column("run_after", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("claimed_by", sa.String(length=255), nullable=True),
        sa.Column("claimed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("checkpoint", sa.JSON(), nullable=True),
        sa.Column("last_error", sa.String(length=1024), nullable=True),
        sa.Column("kept_until", sa.DateTime(timezone=True), nullable=True),
        *_timestamps(),
        sa.CheckConstraint(
            "(kind = 'ingest_file' AND file_id IS NOT NULL) OR (kind = 'reindex_store' AND file_id IS NULL)",
            name="ck_vector_store_jobs_kind",
        ),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')", name="ck_vector_store_jobs_status"
        ),
        sa.ForeignKeyConstraint(
            ["vector_store_id", "file_id"],
            ["vector_store_files.vector_store_id", "vector_store_files.file_id"],
            name="fk_vector_store_jobs_file",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["vector_store_id"], ["vector_stores.id"], name="fk_vector_store_jobs_store", ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["api_key_id"], ["api_keys.id"], name="fk_vector_store_jobs_api_key", ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_vector_store_jobs_file", "vector_store_jobs", ["vector_store_id", "file_id"], unique=False)
    op.create_index("ix_vector_store_jobs_api_key", "vector_store_jobs", ["api_key_id"], unique=False)
    op.create_index(
        "ix_vector_store_jobs_queued",
        "vector_store_jobs",
        ["run_after"],
        unique=False,
        postgresql_where=sa.text("status = 'queued'"),
        sqlite_where=sa.text("status = 'queued'"),
    )
    op.create_index(
        "ix_vector_store_jobs_running",
        "vector_store_jobs",
        ["heartbeat_at"],
        unique=False,
        postgresql_where=sa.text("status = 'running'"),
        sqlite_where=sa.text("status = 'running'"),
    )
    op.create_index(
        "ix_vector_store_jobs_kept",
        "vector_store_jobs",
        ["kept_until"],
        unique=False,
        postgresql_where=sa.text("kept_until IS NOT NULL"),
        sqlite_where=sa.text("kept_until IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index("ix_vector_store_jobs_kept", table_name="vector_store_jobs")
    op.drop_index("ix_vector_store_jobs_running", table_name="vector_store_jobs")
    op.drop_index("ix_vector_store_jobs_queued", table_name="vector_store_jobs")
    op.drop_index("ix_vector_store_jobs_api_key", table_name="vector_store_jobs")
    op.drop_index("ix_vector_store_jobs_file", table_name="vector_store_jobs")
    op.drop_table("vector_store_jobs")
    op.drop_table("vector_store_chunks")
    op.drop_index("ix_vector_store_files_store_created", table_name="vector_store_files")
    op.drop_table("vector_store_files")
    op.drop_index("ix_vector_stores_workspace_created", table_name="vector_stores")
    op.drop_index("ix_vector_stores_connection_id", table_name="vector_stores")
    op.drop_table("vector_stores")
    op.drop_table("vector_database_connections")
