"""Remember every refresh token an MCP sign-in rotates out.

The sign-in row keeps only the latest rotated-out hash. A token from any earlier
rotation has to end that sign-in too, so each one is stored here. Deleting the
sign-in takes its hashes with it.

Revision ID: a8e4c2b7d1f6
Revises: b5d7f9a1c3e4
Create Date: 2026-12-17
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "a8e4c2b7d1f6"
down_revision: str | Sequence[str] | None = "b5d7f9a1c3e4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "retired_mcp_refresh_token",
        sa.Column("refresh_token_hash", sa.String(length=64), nullable=False),
        sa.Column("token_id", sa.Uuid(), nullable=False),
        sa.ForeignKeyConstraint(["token_id"], ["personal_access_token.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("refresh_token_hash"),
    )
    op.create_index(
        "ix_retired_mcp_refresh_token_token_id",
        "retired_mcp_refresh_token",
        ["token_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_retired_mcp_refresh_token_token_id", table_name="retired_mcp_refresh_token")
    op.drop_table("retired_mcp_refresh_token")
