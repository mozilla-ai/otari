"""Add the columns the vector store ingestion worker needs on its jobs and stores.

A job now names the API key its embedding calls are billed to (``api_key_id``, set
to null when the key is deleted, which fails the job rather than billing nobody)
whose key it was then (``user_id``, set to null when the user is deleted), and the
country the attaching request came from (``client_country``). Neither the key nor
its user is backfilled: what is stored does not say who attached a file.
``uncounted_attempts`` counts the claims that do not count against the attempt
limit, and ``kept_until`` says when a failed job's kept chunks are deleted. Two
partial indexes serve the lease reclaim and the retention sweep. No worker has
run before this revision, so no job is running or holds kept chunks, and a job
waiting in the queue names no key to bill: it and its file are failed here, with
a message saying to attach the file again.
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
A store's ``embedding_target`` pins the model its name first reached, so one
store never holds vectors of two models; nullable with no backfill, so an
existing store pins at its next ingestion, and unbounded, since an alias may
reach a model id longer than the name a create request may give. ``removing_at`` on a store and on an
attachment marks a deletion under way, and ``vector_store_leftovers`` keeps
what a finished removal may have left in the tenant's database, for a later
pass to delete again. Nothing is being removed mid-upgrade, so none of them is
backfilled.
``batch_alter_table`` keeps the foreign key valid on SQLite too. No ``copy_from``:
reflection sees everything these tables have, their named CHECKs and partial
indexes included, which tests/unit/test_vector_store_ingestion_schema_chain.py holds.

NOTE: a task still running the code before this revision attaches files without
a generation, which the column refuses, and without the key to bill, so the old
tasks must be drained before this upgrade rather than replaced one by one. A
server default for the generation would only move that failure to the file's
ingestion.

The downgrade is refused while any store holds a file: the earlier schema
cannot record what ingestion wrote for it (its generations, its model pin, a
removal under way). Remove the files, or their stores, first. It is refused
while a store is being deleted, which the earlier schema would show as live. It
is refused too while ``vector_store_leftovers`` holds a record, the only one there is of
chunks that may have landed after their removal; an operator who accepts
losing it empties that table by hand.

Revision ID: c5e7a9b1d3f2
Revises: f9c5e1b74a03
Create Date: 2026-12-15
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c5e7a9b1d3f2"
down_revision: str | Sequence[str] | None = "f9c5e1b74a03"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE = "vector_store_jobs"
_CHUNKS = "vector_store_chunks"
_FILES = "vector_store_files"
_STORES = "vector_stores"
_FK = "fk_vector_store_jobs_api_key"
_USER_FK = "fk_vector_store_jobs_user"
_LEFTOVERS = "vector_store_leftovers"
_ATTACHED_TOO_EARLY = (
    "This file was attached before Otari ingested files. Remove it from the vector store and attach it again."
)
_NEWEST_JOB = (
    "(SELECT j.generation FROM vector_store_jobs j WHERE j.vector_store_id = {table}.vector_store_id "
    "AND j.file_id = {table}.file_id ORDER BY j.created_at DESC, j.id DESC LIMIT 1)"
)


def upgrade() -> None:
    """Upgrade schema."""
    with op.batch_alter_table(_STORES) as batch_op:
        batch_op.add_column(
            sa.Column("embedding_dimension_requested", sa.Boolean(), server_default=sa.false(), nullable=False)
        )
        batch_op.add_column(sa.Column("embedding_target", sa.String(), nullable=True))
        batch_op.add_column(sa.Column("removing_at", sa.DateTime(timezone=True), nullable=True))
    with op.batch_alter_table(_TABLE) as batch_op:
        batch_op.add_column(sa.Column("api_key_id", sa.String(), nullable=True))
        batch_op.add_column(sa.Column("user_id", sa.String(), nullable=True))
        batch_op.add_column(sa.Column("client_country", sa.String(length=2), nullable=True))
        batch_op.add_column(sa.Column("uncounted_attempts", sa.Integer(), server_default="0", nullable=False))
        batch_op.add_column(sa.Column("kept_until", sa.DateTime(timezone=True), nullable=True))
        batch_op.add_column(sa.Column("workspace_id", sa.Uuid(), nullable=True))
        batch_op.add_column(sa.Column("generation", sa.Uuid(), nullable=True))
        batch_op.create_foreign_key(_FK, "api_keys", ["api_key_id"], ["id"], ondelete="SET NULL")
        batch_op.create_foreign_key(_USER_FK, "users", ["user_id"], ["user_id"], ondelete="SET NULL")
    with op.batch_alter_table(_CHUNKS) as batch_op:
        batch_op.add_column(sa.Column("generation", sa.Uuid(), nullable=True))
    with op.batch_alter_table(_FILES) as batch_op:
        batch_op.add_column(sa.Column("published_generation", sa.Uuid(), nullable=True))
        batch_op.add_column(sa.Column("removing_at", sa.DateTime(timezone=True), nullable=True))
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
    op.execute(
        sa.text(
            "UPDATE vector_store_jobs SET status = 'failed', last_error = :message, updated_at = CURRENT_TIMESTAMP "
            "WHERE status = 'queued' AND kind = 'ingest_file'"
        ).bindparams(message=_ATTACHED_TOO_EARLY)
    )
    op.execute(
        sa.text(
            "UPDATE vector_store_files SET status = 'failed', last_error_code = 'server_error', "
            "last_error_message = :message, updated_at = CURRENT_TIMESTAMP WHERE status = 'in_progress'"
        ).bindparams(message=_ATTACHED_TOO_EARLY)
    )
    op.create_index("ix_vector_store_jobs_api_key", _TABLE, ["api_key_id"], unique=False)
    op.create_index("ix_vector_store_jobs_user", _TABLE, ["user_id"], unique=False)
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
    op.create_table(
        _LEFTOVERS,
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("workspace_id", sa.Uuid(), nullable=False),
        sa.Column("vector_store_id", sa.String(length=64), nullable=False),
        sa.Column("file_id", sa.String(length=255), nullable=True),
        sa.Column("connection_id", sa.Uuid(), nullable=True),
        sa.Column("operator_database", sa.String(length=128), nullable=True),
        sa.Column("collection_names", sa.JSON(), nullable=False),
        sa.Column("generations", sa.JSON(), nullable=False),
        sa.Column("chunk_ids", sa.JSON(), nullable=True),
        sa.Column("removed_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_vector_store_leftovers_removed", _LEFTOVERS, ["removed_at"], unique=False)


def downgrade() -> None:
    """Downgrade schema, refused before any change while a store holds a file or is being deleted, or a removal
    left a record."""
    bind = op.get_bind()
    if bind.execute(sa.text("SELECT 1 FROM vector_store_files LIMIT 1")).first() is not None:
        raise RuntimeError(
            "Downgrading below c5e7a9b1d3f2 is refused while a vector store holds a file: the earlier schema "
            "cannot record what ingestion wrote for it. Remove the files from their vector stores (or delete "
            "the stores) first, then downgrade."
        )
    if bind.execute(sa.text("SELECT 1 FROM vector_stores WHERE removing_at IS NOT NULL LIMIT 1")).first() is not None:
        raise RuntimeError(
            "Downgrading below c5e7a9b1d3f2 is refused while a vector store is being deleted: the earlier schema "
            "would bring it back as a live store. Repeat the delete request until it succeeds, then downgrade."
        )
    if bind.execute(sa.text("SELECT 1 FROM vector_store_leftovers LIMIT 1")).first() is not None:
        raise RuntimeError(
            "Downgrading below c5e7a9b1d3f2 is refused while vector_store_leftovers holds a record: each is the "
            "only trace of chunks that may have reached a vector database after their file or store was removed. "
            "Delete what they name there, or accept losing track of it, then empty the table and downgrade."
        )
    op.drop_index("ix_vector_store_leftovers_removed", table_name=_LEFTOVERS)
    op.drop_table(_LEFTOVERS)
    op.drop_index("ix_vector_store_jobs_kept", table_name=_TABLE)
    op.drop_index("ix_vector_store_jobs_running", table_name=_TABLE)
    op.drop_index("ix_vector_store_jobs_user", table_name=_TABLE)
    op.drop_index("ix_vector_store_jobs_api_key", table_name=_TABLE)
    with op.batch_alter_table(_FILES) as batch_op:
        batch_op.drop_column("removing_at")
        batch_op.drop_column("published_generation")
    with op.batch_alter_table(_CHUNKS) as batch_op:
        batch_op.drop_column("generation")
    with op.batch_alter_table(_TABLE) as batch_op:
        batch_op.drop_constraint(_USER_FK, type_="foreignkey")
        batch_op.drop_constraint(_FK, type_="foreignkey")
        batch_op.drop_column("generation")
        batch_op.drop_column("workspace_id")
        batch_op.drop_column("kept_until")
        batch_op.drop_column("uncounted_attempts")
        batch_op.drop_column("client_country")
        batch_op.drop_column("user_id")
        batch_op.drop_column("api_key_id")
    with op.batch_alter_table(_STORES) as batch_op:
        batch_op.drop_column("removing_at")
        batch_op.drop_column("embedding_target")
        batch_op.drop_column("embedding_dimension_requested")
