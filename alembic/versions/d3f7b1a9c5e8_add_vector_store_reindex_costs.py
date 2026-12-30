"""Add what a vector store re-index was expected to cost, what it has cost, and why each file failed.

Both costs are null for a run started before, and for one whose model has no known price. The code of a file's
failure is null for one that failed before. A downgrade forgets them; the usage rows keep every call.

Revision ID: d3f7b1a9c5e8
Revises: ea33948b600a
Create Date: 2026-12-29
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "d3f7b1a9c5e8"
down_revision: str | Sequence[str] | None = "ea33948b600a"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_RUNS = "vector_store_reindexes"
_JOBS = "vector_store_jobs"


def _in_one_step() -> None:
    dialect = op.get_context().dialect.name
    if dialect == "sqlite":
        # The driver commits each schema change by itself until a row is written.
        op.execute("BEGIN IMMEDIATE")
    elif dialect == "postgresql":
        # In the order the app locks them, since workers of another version run meanwhile. The stores come first for
        # the revisions after this one, which run in the same transaction.
        op.execute(f"LOCK TABLE vector_stores, {_RUNS}, {_JOBS} IN ACCESS EXCLUSIVE MODE")


def upgrade() -> None:
    _in_one_step()
    op.add_column(_RUNS, sa.Column("estimated_cost", sa.Numeric(18, 6), nullable=True))
    op.add_column(_RUNS, sa.Column("cost", sa.Numeric(18, 6), nullable=True))
    op.add_column(_JOBS, sa.Column("last_error_code", sa.String(64), nullable=True))


def downgrade() -> None:
    _in_one_step()
    op.drop_column(_JOBS, "last_error_code")
    op.drop_column(_RUNS, "cost")
    op.drop_column(_RUNS, "estimated_cost")
