"""Let an MCP server expose every tool except the ones a manager blocks."""

import sqlalchemy as sa
from alembic import op

revision = "3f7a9c2e5d18"
down_revision = "b6e1d4f8a2c7"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("workspace_mcp_servers", sa.Column("blocked_tools", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("workspace_mcp_servers", "blocked_tools")
