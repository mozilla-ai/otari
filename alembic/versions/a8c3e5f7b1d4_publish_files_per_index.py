"""Record which generation of a file each index of its vector store serves.

``vector_store_files`` names one index version and one published generation, so a
file could not be ready in a second index while the first still serves it.
``vector_store_file_publications`` has a row per file and index version. The
completed files that exist get theirs here; one still being ingested gets it
when it completes.

The columns on ``vector_store_files`` stay, and every version keeps writing them:
an instance of the earlier version running beside a new one writes only those,
and a search reads them first for the index version they name.

On PostgreSQL each direction locks ``vector_store_files`` before anything else:
a removal that already holds a file's row then finishes first, where the foreign
key check and the removal would otherwise wait for each other. Upgrading holds
off writes to the table until the copy is committed, not reads.

Revision ID: a8c3e5f7b1d4
Revises: b4d6f8a0c2e3
Create Date: 2026-12-28
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "a8c3e5f7b1d4"
down_revision: str | Sequence[str] | None = "b4d6f8a0c2e3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE = "vector_store_file_publications"


def upgrade() -> None:
    if op.get_context().dialect.name == "sqlite":
        # The driver commits each schema change by itself until a row is written.
        op.execute("BEGIN IMMEDIATE")
    elif op.get_context().dialect.name == "postgresql":
        op.execute("LOCK TABLE vector_store_files IN EXCLUSIVE MODE")
    op.create_table(
        _TABLE,
        sa.Column("vector_store_id", sa.String(length=64), nullable=False),
        sa.Column("file_id", sa.String(length=255), nullable=False),
        sa.Column("index_version", sa.Integer(), nullable=False),
        sa.Column("generation", sa.Uuid(), nullable=False),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column("usage_bytes", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(
            ["vector_store_id", "file_id"],
            ["vector_store_files.vector_store_id", "vector_store_files.file_id"],
            name="fk_vector_store_file_publications_file",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("vector_store_id", "file_id", "index_version"),
    )
    op.execute(
        "INSERT INTO vector_store_file_publications "
        "(vector_store_id, file_id, index_version, generation, chunk_count, usage_bytes) "
        "SELECT vector_store_id, file_id, index_version, published_generation, chunk_count, usage_bytes "
        "FROM vector_store_files WHERE status = 'completed' AND published_generation IS NOT NULL"
    )


def downgrade() -> None:
    if op.get_context().dialect.name == "sqlite":
        op.execute("BEGIN IMMEDIATE")
    elif op.get_context().dialect.name == "postgresql":
        op.execute("LOCK TABLE vector_store_files IN ACCESS EXCLUSIVE MODE")
    op.drop_table(_TABLE)
