"""Record whether a file counts against its owner's own allowance rather than its workspace's.

A member whose plan grants them Files storage is held to that allowance across
their organization, so their files must not also fill the workspace they were
uploaded into. Every existing row counted against its workspace, so it reads
false.

Revision ID: d8f3a1c6e924
Revises: e9c3b5d7f1a4
Create Date: 2026-12-08
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "d8f3a1c6e924"
down_revision: str | Sequence[str] | None = "e9c3b5d7f1a4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column("file_objects", sa.Column("owner_allowance", sa.Boolean(), nullable=False, server_default=sa.false()))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("file_objects", "owner_allowance")
