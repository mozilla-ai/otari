"""Add the columns the vector store ingestion worker needs on its jobs and stores.

A job now names the API key its embedding calls are billed to (``api_key_id``, set
to null when the key is deleted, which fails the job rather than billing nobody)
and the country the attaching request came from (``client_country``).
``uncounted_attempts`` counts the claims that do not count against the attempt
limit, and ``kept_until`` says when a failed job's kept chunks are deleted. Two
partial indexes serve the lease reclaim and the retention sweep. Existing jobs
need no backfill: no worker has run before this revision, so none is running or
holds kept chunks, and a job with no key fails when claimed.
A job also copies its store's ``workspace_id``, backfilled here, so a claim
counts a workspace's running jobs from the jobs table alone.
A store's ``embedding_dimension_requested`` says its create request named the
dimension, which the worker then asks the model for; existing stores are
backfilled false, so they keep being embedded as before.
``batch_alter_table`` keeps the foreign key valid on SQLite too.

Revision ID: c5e7a9b1d3f2
Revises: b8e2d4f6a1c3
Create Date: 2026-12-15
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c5e7a9b1d3f2"
down_revision: str | Sequence[str] | None = "b8e2d4f6a1c3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE = "vector_store_jobs"
_STORES = "vector_stores"
_FK = "fk_vector_store_jobs_api_key"


def upgrade() -> None:
    """Upgrade schema."""
    with op.batch_alter_table(_STORES) as batch_op:
        batch_op.add_column(
            sa.Column("embedding_dimension_requested", sa.Boolean(), server_default=sa.false(), nullable=False)
        )
    with op.batch_alter_table(_TABLE) as batch_op:
        batch_op.add_column(sa.Column("api_key_id", sa.String(), nullable=True))
        batch_op.add_column(sa.Column("client_country", sa.String(length=2), nullable=True))
        batch_op.add_column(sa.Column("uncounted_attempts", sa.Integer(), server_default="0", nullable=False))
        batch_op.add_column(sa.Column("kept_until", sa.DateTime(timezone=True), nullable=True))
        batch_op.add_column(sa.Column("workspace_id", sa.Uuid(), nullable=True))
        batch_op.create_foreign_key(_FK, "api_keys", ["api_key_id"], ["id"], ondelete="SET NULL")
    op.execute(
        sa.text(
            "UPDATE vector_store_jobs SET workspace_id = "
            "(SELECT workspace_id FROM vector_stores WHERE vector_stores.id = vector_store_jobs.vector_store_id)"
        )
    )
    op.create_index("ix_vector_store_jobs_api_key", _TABLE, ["api_key_id"], unique=False)
    op.create_index(
        "ix_vector_store_jobs_running",
        _TABLE,
        ["heartbeat_at"],
        unique=False,
        postgresql_where=sa.text("status = 'running'"),
        sqlite_where=sa.text("status = 'running'"),
    )
    op.create_index(
        "ix_vector_store_jobs_kept",
        _TABLE,
        ["kept_until"],
        unique=False,
        postgresql_where=sa.text("kept_until IS NOT NULL"),
        sqlite_where=sa.text("kept_until IS NOT NULL"),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_vector_store_jobs_kept", table_name=_TABLE)
    op.drop_index("ix_vector_store_jobs_running", table_name=_TABLE)
    op.drop_index("ix_vector_store_jobs_api_key", table_name=_TABLE)
    with op.batch_alter_table(_TABLE) as batch_op:
        batch_op.drop_constraint(_FK, type_="foreignkey")
        batch_op.drop_column("workspace_id")
        batch_op.drop_column("kept_until")
        batch_op.drop_column("uncounted_attempts")
        batch_op.drop_column("client_country")
        batch_op.drop_column("api_key_id")
    with op.batch_alter_table(_STORES) as batch_op:
        batch_op.drop_column("embedding_dimension_requested")
