"""Add the gateway's error code to usage_logs.

A 402 means two things here: a model nobody priced, and an organization with no
funds. The status cannot tell them apart, and the setup guide needs to, since one
is fixed on the Models page and the other by adding funds. The code the gateway
refused the request with is recorded beside the status.

Nullable with no backfill: a row that predates the column carries no code, and
the guide keeps classifying it by its status as before.

Revision ID: e9c3b5d7f1a4
Revises: c011c1568412
Create Date: 2026-12-10
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "e9c3b5d7f1a4"
down_revision: str | Sequence[str] | None = "c011c1568412"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column("usage_logs", sa.Column("error_code", sa.String(), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("usage_logs", "error_code")
