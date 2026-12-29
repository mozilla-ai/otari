"""Name the membership column for why the membership ended.

An admin removing somebody is one of the three ways a membership ends, beside
an invitation refused and an invitation withdrawn, so naming the column for a
suspension named only one of them. Its values and the width of the column are
unchanged.

Revision ID: f3c7a81d4e52
Revises: e9c3b5d7f1a4
Create Date: 2026-12-10
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "f3c7a81d4e52"
down_revision: str | Sequence[str] | None = "e9c3b5d7f1a4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_MEMBERS = "organization_member"
_OLD_NAME = "suspension_cause"
_NEW_NAME = "ended_reason"
_COLUMN_WIDTH = 32


def upgrade() -> None:
    """Upgrade schema."""
    op.alter_column(
        _MEMBERS,
        _OLD_NAME,
        new_column_name=_NEW_NAME,
        existing_type=sa.String(length=_COLUMN_WIDTH),
        existing_nullable=True,
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.alter_column(
        _MEMBERS,
        _NEW_NAME,
        new_column_name=_OLD_NAME,
        existing_type=sa.String(length=_COLUMN_WIDTH),
        existing_nullable=True,
    )
