"""Add vector store re-indexes: moving a store to another embedding model while it stays searchable.

``vector_store_reindexes`` has a row per run, one of them active per store at a
time. A run queues one job to steer it (``reindex_store``) and one per file
(``reindex_file``, a new kind), which name it in ``reindex_id``. An instance of
the earlier version takes neither kind.

``vector_stores.embedding_text_limit`` is the most tokens to send the store's model
in one text, which a re-index finds out. A downgrade forgets it.

Downgrading is refused while a store has a second index, which the earlier version
would neither finish nor drop. Otherwise each file's own row is given what its store
serves of it, since that version reads nothing else.

Revision ID: ea33948b600a
Revises: a9c1e3f5b7d2
Create Date: 2026-12-28
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "ea33948b600a"
down_revision: str | Sequence[str] | None = "a9c1e3f5b7d2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_RUNS = "vector_store_reindexes"
_JOBS = "vector_store_jobs"
_KIND = "ck_vector_store_jobs_kind"
_JOB_FK = "fk_vector_store_jobs_reindex"
_JOB_INDEX = "ix_vector_store_jobs_reindex"
_ACTIVE = "status IN ('queued', 'in_progress', 'paused')"


def upgrade() -> None:
    if op.get_context().dialect.name == "sqlite":
        # The driver commits each schema change by itself until a row is written.
        op.execute("BEGIN IMMEDIATE")
    op.create_table(
        _RUNS,
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("vector_store_id", sa.String(length=64), nullable=False),
        sa.Column("workspace_id", sa.Uuid(), nullable=False),
        sa.Column("api_key_id", sa.String(), nullable=True),
        sa.Column("user_id", sa.String(), nullable=True),
        sa.Column("client_country", sa.String(length=2), nullable=True),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("reason", sa.String(length=32), nullable=True),
        sa.Column("error", sa.String(length=1024), nullable=True),
        sa.Column("from_index_version", sa.Integer(), nullable=False),
        sa.Column("from_collection", sa.String(length=255), nullable=False),
        sa.Column("from_embedding_model", sa.String(length=255), nullable=False),
        sa.Column("from_embedding_target", sa.String(), nullable=True),
        sa.Column("from_embedding_dimension", sa.Integer(), nullable=True),
        sa.Column("from_dimension_requested", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("from_text_limit", sa.Integer(), nullable=True),
        sa.Column("to_index_version", sa.Integer(), nullable=False),
        sa.Column("to_collection", sa.String(length=255), nullable=False),
        sa.Column("to_collection_attempted", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("to_embedding_model", sa.String(length=255), nullable=False),
        sa.Column("to_embedding_target", sa.String(), nullable=True),
        sa.Column("to_embedding_dimension", sa.Integer(), nullable=True),
        sa.Column("to_dimension_requested", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("to_text_limit", sa.Integer(), nullable=True),
        sa.Column("skip_failed_files", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("closing_since", sa.DateTime(timezone=True), nullable=True),
        sa.Column("pauses", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("wait_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("rate_limited_since", sa.DateTime(timezone=True), nullable=True),
        sa.Column("close_after", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("old_index_kept_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("old_index_removed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint(
            "status IN ('queued', 'in_progress', 'paused', 'completed', 'failed', 'cancelled')",
            name="ck_vector_store_reindexes_status",
        ),
        sa.ForeignKeyConstraint(
            ["vector_store_id"], ["vector_stores.id"], name="fk_vector_store_reindexes_store", ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["api_key_id"], ["api_keys.id"], name="fk_vector_store_reindexes_api_key", ondelete="SET NULL"
        ),
        sa.ForeignKeyConstraint(
            ["user_id"], ["users.user_id"], name="fk_vector_store_reindexes_user", ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("vector_store_id", "to_index_version", name="uq_vector_store_reindexes_version"),
    )
    op.create_index(
        "uq_vector_store_reindexes_active",
        _RUNS,
        ["vector_store_id"],
        unique=True,
        postgresql_where=sa.text(_ACTIVE),
        sqlite_where=sa.text(_ACTIVE),
    )
    op.create_index("ix_vector_store_reindexes_api_key", _RUNS, ["api_key_id"])
    op.create_index("ix_vector_store_reindexes_user", _RUNS, ["user_id"])
    with op.batch_alter_table("vector_stores") as batch_op:
        batch_op.add_column(sa.Column("embedding_text_limit", sa.Integer(), nullable=True))
    with op.batch_alter_table(_JOBS) as batch_op:
        batch_op.add_column(sa.Column("reindex_id", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("failed_after_pauses", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("waived", sa.Boolean(), server_default=sa.text("false"), nullable=False))
        batch_op.create_foreign_key(_JOB_FK, _RUNS, ["reindex_id"], ["id"], ondelete="CASCADE")
        batch_op.drop_constraint(_KIND, type_="check")
        batch_op.create_check_constraint(
            _KIND,
            "(kind = 'ingest_file' AND file_id IS NOT NULL AND reindex_id IS NULL) "
            "OR (kind = 'reindex_file' AND file_id IS NOT NULL AND reindex_id IS NOT NULL) "
            "OR (kind = 'reindex_store' AND file_id IS NULL AND reindex_id IS NOT NULL)",
        )
    op.create_index(_JOB_INDEX, _JOBS, ["reindex_id", "status"])


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "sqlite":
        op.execute("BEGIN IMMEDIATE")
    elif bind.dialect.name == "postgresql":
        # In the order the app locks them, and before the check, so no run starts between it and the drops.
        op.execute(f"LOCK TABLE vector_stores, vector_store_files, {_RUNS}, {_JOBS} IN ACCESS EXCLUSIVE MODE")
    if bind.execute(
        sa.text(
            f"SELECT 1 FROM {_RUNS} WHERE {_ACTIVE} OR (status = 'completed' AND old_index_removed_at IS NULL) LIMIT 1"
        )
    ).first():
        raise RuntimeError(
            "Downgrading below ea33948b600a is refused while a vector store has a second index: the earlier version "
            "would neither finish its re-index nor delete the index left over. Cancel the re-indexes that run, and "
            "delete the old indexes of those that completed or wait for their time to run out, then downgrade."
        )
    op.execute(
        "UPDATE vector_store_files SET (index_version, published_generation, chunk_count, usage_bytes) = ("
        "SELECT p.index_version, p.generation, p.chunk_count, p.usage_bytes FROM vector_store_file_publications p "
        "JOIN vector_stores s ON s.id = p.vector_store_id AND s.index_version = p.index_version "
        "WHERE p.vector_store_id = vector_store_files.vector_store_id AND p.file_id = vector_store_files.file_id) "
        "WHERE EXISTS (SELECT 1 FROM vector_store_file_publications p "
        "JOIN vector_stores s ON s.id = p.vector_store_id AND s.index_version = p.index_version "
        "WHERE p.vector_store_id = vector_store_files.vector_store_id AND p.file_id = vector_store_files.file_id "
        "AND p.index_version <> vector_store_files.index_version)"
    )
    op.execute(f"DELETE FROM {_JOBS} WHERE reindex_id IS NOT NULL")
    op.drop_index(_JOB_INDEX, table_name=_JOBS)
    with op.batch_alter_table(_JOBS) as batch_op:
        batch_op.drop_constraint(_JOB_FK, type_="foreignkey")
        batch_op.drop_constraint(_KIND, type_="check")
        batch_op.create_check_constraint(
            _KIND,
            "(kind = 'ingest_file' AND file_id IS NOT NULL) OR (kind = 'reindex_store' AND file_id IS NULL)",
        )
        batch_op.drop_column("waived")
        batch_op.drop_column("failed_after_pauses")
        batch_op.drop_column("reindex_id")
    with op.batch_alter_table("vector_stores") as batch_op:
        batch_op.drop_column("embedding_text_limit")
    op.drop_table(_RUNS)
