"""Add usage_task_contexts.

The repository and branch a coding agent's session reported working in, from a
moment on, keyed by the session's trace id. Usage is added up by branch by
joining a session's usage rows to the context in force at each row's time.
Contexts go with their workspace and their user.

Revision ID: a4c6e8f0b2d3
Revises: f3c7a81d4e52
Create Date: 2026-12-14 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "a4c6e8f0b2d3"
down_revision: str | Sequence[str] | None = "f3c7a81d4e52"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "usage_task_contexts",
        sa.Column("workspace_id", sa.Uuid(), nullable=False),
        sa.Column("trace_id", sa.String(length=64), nullable=False),
        sa.Column("observed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("user_id", sa.String(), nullable=True),
        sa.Column("repo", sa.String(length=200), nullable=False),
        sa.Column("branch", sa.String(length=255), nullable=False),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspace.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.user_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("workspace_id", "trace_id", "observed_at"),
    )
    op.create_index("ix_usage_task_contexts_user_id", "usage_task_contexts", ["user_id"])
    op.create_index("ix_usage_task_contexts_workspace_task", "usage_task_contexts", ["workspace_id", "repo", "branch"])
    op.create_index("ix_usage_task_contexts_observed_at", "usage_task_contexts", ["observed_at"])


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_usage_task_contexts_observed_at", table_name="usage_task_contexts")
    op.drop_index("ix_usage_task_contexts_workspace_task", table_name="usage_task_contexts")
    op.drop_index("ix_usage_task_contexts_user_id", table_name="usage_task_contexts")
    op.drop_table("usage_task_contexts")
