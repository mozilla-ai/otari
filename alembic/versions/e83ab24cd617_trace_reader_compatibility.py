"""Older readers validate every attribute and outcome against closed sets.

Revision ID: e83ab24cd617
Revises: b3e1d9f4a6c2
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "e83ab24cd617"
down_revision: str | Sequence[str] | None = "b3e1d9f4a6c2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("trace_spans", sa.Column("routing_attributes", sa.JSON(), nullable=True))
    op.add_column("trace_spans", sa.Column("cancelled", sa.Boolean(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("trace_spans") as batch:
        batch.drop_column("routing_attributes")
        batch.drop_column("cancelled")
