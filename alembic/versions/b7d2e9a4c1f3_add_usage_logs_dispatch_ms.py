"""Add usage_logs dispatch_ms column.

Revision ID: b7d2e9a4c1f3
Revises: e7a1c3f5b9d2
Create Date: 2026-12-01 18:30:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "b7d2e9a4c1f3"
down_revision: str | Sequence[str] | None = "e7a1c3f5b9d2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column("usage_logs", sa.Column("dispatch_ms", sa.Integer(), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("usage_logs", "dispatch_ms")
