"""Add the departed_workspace_member table.

A row remembers the membership ID a person held in a workspace they were removed from,
so adding them back gives them the same ID, and what is keyed on it, such as a spend
ceiling and its spend, is theirs again. Nothing existing needs a row: a member removed
before this revision already had their ceilings deleted.

Revision ID: a7d3f5b9c1e2
Revises: a4c6e8f0b2d3
Create Date: 2026-12-10
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "a7d3f5b9c1e2"
down_revision: str | Sequence[str] | None = "a4c6e8f0b2d3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE = "departed_workspace_member"


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        _TABLE,
        sa.Column("workspace_id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("member_id", sa.Uuid(), nullable=False),
        sa.Column("departed_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspace.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["user.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("workspace_id", "user_id"),
        sa.UniqueConstraint("member_id"),
    )
    op.create_index(op.f("ix_departed_workspace_member_user_id"), _TABLE, ["user_id"])


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f("ix_departed_workspace_member_user_id"), table_name=_TABLE)
    op.drop_table(_TABLE)
