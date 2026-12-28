"""Add usage_task_budgets.

What one user means to spend on one branch of one repository. An agent reads
it as advice; no request is checked against it. Budgets go with their workspace
and their user.

Revision ID: b5d7f9a1c3e4
Revises: e6c8a0b2d4f7
Create Date: 2026-12-15 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "b5d7f9a1c3e4"
down_revision: str | Sequence[str] | None = "e6c8a0b2d4f7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "usage_task_budgets",
        sa.Column("workspace_id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("repo", sa.String(length=200), nullable=False),
        sa.Column("branch", sa.String(length=255), nullable=False),
        sa.Column("limit_usd", sa.Numeric(18, 6), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspace.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.user_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("workspace_id", "user_id", "repo", "branch"),
    )
    op.create_index("ix_usage_task_budgets_user_id", "usage_task_budgets", ["user_id"])


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_usage_task_budgets_user_id", table_name="usage_task_budgets")
    op.drop_table("usage_task_budgets")
