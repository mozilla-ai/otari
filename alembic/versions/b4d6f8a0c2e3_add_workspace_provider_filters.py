"""Organization provider and model maker filters.

A missing row and null lists both mean unrestricted access.

Revision ID: b4d6f8a0c2e3
Revises: c3f8a1e6d2b9
Create Date: 2026-12-17 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "b4d6f8a0c2e3"
down_revision: str | Sequence[str] | None = "c3f8a1e6d2b9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE = "organization_provider_filters"


def upgrade() -> None:
    op.create_table(
        _TABLE,
        sa.Column("organization_id", sa.Uuid(), nullable=False),
        sa.Column("allowed_providers", sa.JSON(), nullable=True),
        sa.Column("blocked_providers", sa.JSON(), nullable=True),
        sa.Column("allowed_vendors", sa.JSON(), nullable=True),
        sa.Column("blocked_vendors", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("organization_id"),
        sa.ForeignKeyConstraint(["organization_id"], ["organization.id"], ondelete="CASCADE"),
    )


def downgrade() -> None:
    op.drop_table(_TABLE)
