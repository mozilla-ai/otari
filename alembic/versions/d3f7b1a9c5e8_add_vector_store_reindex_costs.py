"""Add what a vector store re-index was expected to cost, and what it has cost.

Both are null for a run started before, and for one whose model has no known price.
A downgrade forgets them; the usage rows keep every call.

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


def _in_one_step() -> None:
    if op.get_context().dialect.name == "sqlite":
        # The driver commits each schema change by itself until a row is written.
        op.execute("BEGIN IMMEDIATE")


def upgrade() -> None:
    _in_one_step()
    op.add_column(_RUNS, sa.Column("estimated_cost", sa.Numeric(18, 6), nullable=True))
    op.add_column(_RUNS, sa.Column("cost", sa.Numeric(18, 6), nullable=True))


def downgrade() -> None:
    _in_one_step()
    op.drop_column(_RUNS, "cost")
    op.drop_column(_RUNS, "estimated_cost")
