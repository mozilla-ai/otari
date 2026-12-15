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
backfilled false, so they keep being embedded as before. Whether an existing
store's dimension came from its request or from a default cannot be told from
what is stored (defaults may have changed since), so one created with an
explicit dimension its model does not make by default fails its files with a
dimension mismatch until it is created again, as docs/vector-stores.md says.
A job's ``generation`` marks the chunks its current attempt writes, backfilled
from the job's id, which served as the generation before. Each recorded chunk id
notes the generation that wrote it, backfilled from its file's newest job, and
an attachment's ``published_generation`` names the generation a search counts,
backfilled for completed files from the same job.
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
_CHUNKS = "vector_store_chunks"
_FILES = "vector_store_files"
_STORES = "vector_stores"
_FK = "fk_vector_store_jobs_api_key"
# The newest job's generation for the row of ``{table}``'s file: what an upgrade backfills a generation with.
_NEWEST_JOB = (
    "(SELECT j.generation FROM vector_store_jobs j WHERE j.vector_store_id = {table}.vector_store_id "
    "AND j.file_id = {table}.file_id ORDER BY j.created_at DESC, j.id DESC LIMIT 1)"
)
# Rows whose generation an upgrade could not backfill again: one the earlier schema has no column for.
_LOST_BY_A_DOWNGRADE = (
    "SELECT 1 FROM vector_store_jobs WHERE generation <> id",
    f"SELECT 1 FROM vector_store_chunks WHERE generation IS NOT NULL "
    f"AND generation <> {_NEWEST_JOB.format(table=_CHUNKS)}",
    f"SELECT 1 FROM vector_store_files WHERE published_generation IS NOT NULL "
    f"AND published_generation <> {_NEWEST_JOB.format(table=_FILES)}",
)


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
        batch_op.add_column(sa.Column("generation", sa.Uuid(), nullable=True))
        batch_op.create_foreign_key(_FK, "api_keys", ["api_key_id"], ["id"], ondelete="SET NULL")
    with op.batch_alter_table(_CHUNKS) as batch_op:
        batch_op.add_column(sa.Column("generation", sa.Uuid(), nullable=True))
    with op.batch_alter_table(_FILES) as batch_op:
        batch_op.add_column(sa.Column("published_generation", sa.Uuid(), nullable=True))
    op.execute(sa.text("UPDATE vector_store_jobs SET generation = id"))
    with op.batch_alter_table(_TABLE) as batch_op:
        batch_op.alter_column("generation", existing_type=sa.Uuid(), nullable=False)
    newest_job = _NEWEST_JOB
    op.execute(sa.text(f"UPDATE vector_store_chunks SET generation = {newest_job.format(table=_CHUNKS)}"))
    op.execute(
        sa.text(
            f"UPDATE vector_store_files SET published_generation = {newest_job.format(table=_FILES)} "
            "WHERE status = 'completed'"
        )
    )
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
    """Downgrade schema, refused while it would lose a generation an upgrade cannot backfill again.

    Before this revision a chunk's generation was its job's id. A job given a new generation since (a retry
    after an unconfirmed write, a takeover) marks its chunks with one the earlier schema has no column for, and
    an upgrade after the downgrade would backfill the job's id instead: its file would then never be published.
    Remove such files, or their stores, first; a deployment with none downgrades and upgrades back losslessly.
    """
    connection = op.get_bind()
    for query in _LOST_BY_A_DOWNGRADE:
        if connection.execute(sa.text(f"{query} LIMIT 1")).first() is not None:
            raise RuntimeError(
                "Downgrading below c5e7a9b1d3f2 would lose the generation some vector store chunks were written "
                "under. Remove the files whose ingestion was retried (or their stores) first, then downgrade."
            )
    op.drop_index("ix_vector_store_jobs_kept", table_name=_TABLE)
    op.drop_index("ix_vector_store_jobs_running", table_name=_TABLE)
    op.drop_index("ix_vector_store_jobs_api_key", table_name=_TABLE)
    with op.batch_alter_table(_FILES) as batch_op:
        batch_op.drop_column("published_generation")
    with op.batch_alter_table(_CHUNKS) as batch_op:
        batch_op.drop_column("generation")
    with op.batch_alter_table(_TABLE) as batch_op:
        batch_op.drop_constraint(_FK, type_="foreignkey")
        batch_op.drop_column("generation")
        batch_op.drop_column("workspace_id")
        batch_op.drop_column("kept_until")
        batch_op.drop_column("uncounted_attempts")
        batch_op.drop_column("client_country")
        batch_op.drop_column("api_key_id")
    with op.batch_alter_table(_STORES) as batch_op:
        batch_op.drop_column("embedding_dimension_requested")
