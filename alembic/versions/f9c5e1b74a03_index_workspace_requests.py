"""Index a workspace's requests by time, with a smaller index for tool reads.

Revision ID: f9c5e1b74a03
Revises: b8e2d4f6a1c3
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "f9c5e1b74a03"
down_revision: str | Sequence[str] | None = "b8e2d4f6a1c3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_WORKSPACE = "ix_usage_logs_workspace_timestamp"
_TOOLS = "ix_usage_logs_workspace_tools_timestamp"


def upgrade() -> None:
    op.create_index(_WORKSPACE, "usage_logs", ["workspace_id", "timestamp"])
    if op.get_bind().dialect.name == "postgresql":
        op.create_index(
            _TOOLS,
            "usage_logs",
            ["workspace_id", "timestamp"],
            postgresql_where=sa.text("CAST((billing_meters ->> 'tools') AS VARCHAR) IS NOT NULL"),
        )


def downgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.drop_index(_TOOLS, table_name="usage_logs")
    op.drop_index(_WORKSPACE, table_name="usage_logs")
