"""Add the commands Otari Remote queues for runners, and what each runner advertises.

A new table and two columns with defaults, so existing runners advertise nothing until they
register again. A message's text is stored sealed under its session's data key.

Revision ID: b4d61e9a2c07
Revises: 81ba402c922b
Create Date: 2026-12-17
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "b4d61e9a2c07"
down_revision: str | Sequence[str] | None = "81ba402c922b"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_KINDS = "'start', 'message', 'interrupt', 'close'"
_STATUSES = "'queued', 'claimed', 'done', 'failed'"


def upgrade() -> None:
    op.add_column("remote_runners", sa.Column("agents", sa.JSON(), nullable=False, server_default="[]"))
    op.add_column("remote_runners", sa.Column("projects", sa.JSON(), nullable=False, server_default="[]"))
    op.create_table(
        "remote_commands",
        sa.Column(
            "session_id", sa.String(64), sa.ForeignKey("remote_sessions.id", ondelete="CASCADE"), primary_key=True
        ),
        sa.Column("command_id", sa.String(64), primary_key=True),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("sealed_text", sa.LargeBinary(), nullable=True),
        sa.Column("error", sa.String(64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("claimed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("session_id", "ordinal", name="uq_remote_commands_ordinal"),
        sa.CheckConstraint(f"kind IN ({_KINDS})", name="ck_remote_commands_kind"),
        sa.CheckConstraint(f"status IN ({_STATUSES})", name="ck_remote_commands_status"),
    )


def downgrade() -> None:
    op.drop_table("remote_commands")
    with op.batch_alter_table("remote_runners") as batch:
        batch.drop_column("projects")
        batch.drop_column("agents")
