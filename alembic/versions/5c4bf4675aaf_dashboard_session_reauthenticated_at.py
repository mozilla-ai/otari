"""Record when a dashboard session last re-proved who holds it.

Adds ``reauthenticated_at`` to ``dashboard_sessions``. A sensitive account change
(adding or removing a passkey, turning password sign-in off, deleting an account
with no password) asks that the session was started or re-proved in the last few
minutes. NULL means the session has only its sign-in to show, which is
``created_at``, so existing sessions need no backfill.

Revision ID: 5c4bf4675aaf
Revises: f9c2e4a6b8d1
Create Date: 2026-11-30
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "5c4bf4675aaf"
down_revision: str | Sequence[str] | None = "f9c2e4a6b8d1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add the column; no existing session has re-proved anything."""
    op.add_column("dashboard_sessions", sa.Column("reauthenticated_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    """Drop the column."""
    with op.batch_alter_table("dashboard_sessions") as batch:
        batch.drop_column("reauthenticated_at")
