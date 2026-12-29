"""Let a vector store go back to the index a re-index left.

``vector_store_reindexes.rolls_back`` names the run being undone. Such a run aims at an index
an earlier run had, so a store may have several runs for one index version, and its next index
may have a lower number than its current one.

Downgrading is refused while a store is going back, or while the index it went back from is kept:
the earlier version would delete an index the store uses. Otherwise the runs that went back are forgotten.

Revision ID: b6e1d4f8a2c7
Revises: d3f7b1a9c5e8
Create Date: 2026-12-29
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "b6e1d4f8a2c7"
down_revision: str | Sequence[str] | None = "d3f7b1a9c5e8"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_RUNS = "vector_store_reindexes"
_JOBS = "vector_store_jobs"
_UNIQUE = "uq_vector_store_reindexes_version"
_INDEX = "ix_vector_store_reindexes_version"
_COLUMNS = ["vector_store_id", "to_index_version"]
_NEXT = "ck_vector_stores_next_index_version"


def upgrade() -> None:
    dialect = op.get_context().dialect.name
    if dialect == "sqlite":
        # The driver commits each schema change by itself until a row is written.
        op.execute("BEGIN IMMEDIATE")
    elif dialect == "postgresql":
        # In the order the app locks them, since workers of the earlier version run meanwhile.
        op.execute(f"LOCK TABLE vector_stores, {_RUNS} IN ACCESS EXCLUSIVE MODE")
    with op.batch_alter_table(_RUNS) as batch_op:
        batch_op.add_column(sa.Column("rolls_back", sa.String(length=64), nullable=True))
        batch_op.drop_constraint(_UNIQUE, type_="unique")
    op.create_index(_INDEX, _RUNS, _COLUMNS)
    with op.batch_alter_table("vector_stores") as batch_op:
        batch_op.drop_constraint(_NEXT, type_="check")
        batch_op.create_check_constraint(_NEXT, "next_index_version IS NULL OR next_index_version <> index_version")


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "sqlite":
        op.execute("BEGIN IMMEDIATE")
    elif bind.dialect.name == "postgresql":
        # In the order the app locks them, and before the check, so no run starts between it and the changes.
        op.execute(f"LOCK TABLE vector_stores, {_RUNS}, {_JOBS} IN ACCESS EXCLUSIVE MODE")
    if bind.execute(
        sa.text(
            f"SELECT 1 FROM {_RUNS} WHERE rolls_back IS NOT NULL AND (status IN ('queued', 'in_progress', 'paused') "
            "OR (status = 'completed' AND old_index_removed_at IS NULL AND old_index_kept_until IS NOT NULL)) LIMIT 1"
        )
    ).first():
        raise RuntimeError(
            "Downgrading below b6e1d4f8a2c7 is refused while a vector store is going back to an earlier index, or "
            "while the index it went back from is kept: the earlier version would delete an index in use. Cancel what "
            "runs, and delete the old indexes of those that completed or wait for their time to run out, then "
            "downgrade."
        )
    # The index such a run left is in use again. The earlier version would take it for one still to delete.
    op.execute(
        f"UPDATE {_RUNS} SET old_index_removed_at = completed_at "
        "WHERE status = 'completed' AND old_index_removed_at IS NULL AND old_index_kept_until IS NULL"
    )
    op.execute(f"DELETE FROM {_JOBS} WHERE reindex_id IN (SELECT id FROM {_RUNS} WHERE rolls_back IS NOT NULL)")
    op.execute(f"DELETE FROM {_RUNS} WHERE rolls_back IS NOT NULL")
    with op.batch_alter_table("vector_stores") as batch_op:
        batch_op.drop_constraint(_NEXT, type_="check")
        batch_op.create_check_constraint(_NEXT, "next_index_version IS NULL OR next_index_version > index_version")
    op.drop_index(_INDEX, table_name=_RUNS)
    with op.batch_alter_table(_RUNS) as batch_op:
        batch_op.create_unique_constraint(_UNIQUE, _COLUMNS)
        batch_op.drop_column("rolls_back")
