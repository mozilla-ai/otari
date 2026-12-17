"""Add Otari Remote's approvals, session modes and the commands that decide and switch them.

Existing sessions take the ``auto`` mode, which is what their agents did: no agent held a tool call
before approvals existed.

Revision ID: c7e2a9f4b1d3
Revises: b4d61e9a2c07
Create Date: 2026-12-17
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c7e2a9f4b1d3"
down_revision: str | Sequence[str] | None = "b4d61e9a2c07"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_KINDS_BEFORE = "'start', 'message', 'interrupt', 'close'"
_KINDS = "'start', 'message', 'interrupt', 'close', 'approve', 'deny', 'set_mode'"
_MODES = "'approval', 'plan', 'auto'"


def upgrade() -> None:
    with op.batch_alter_table("remote_sessions") as batch:
        batch.add_column(sa.Column("mode", sa.String(16), nullable=False, server_default="auto"))
        batch.create_check_constraint("ck_remote_sessions_mode", f"mode IN ({_MODES})")
    with op.batch_alter_table("remote_commands") as batch:
        batch.add_column(sa.Column("approval_id", sa.String(64), nullable=True))
        batch.add_column(sa.Column("mode", sa.String(16), nullable=True))
        batch.drop_constraint("ck_remote_commands_kind", type_="check")
        batch.create_check_constraint("ck_remote_commands_kind", f"kind IN ({_KINDS})")
    op.create_table(
        "remote_approvals",
        sa.Column(
            "session_id", sa.String(64), sa.ForeignKey("remote_sessions.id", ondelete="CASCADE"), primary_key=True
        ),
        sa.Column("approval_id", sa.String(64), primary_key=True),
        sa.Column("turn_id", sa.String(64), nullable=False),
        sa.Column("tool", sa.String(64), nullable=False),
        sa.Column("requested_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("decision", sa.String(16), nullable=True),
        sa.Column("decided_by", sa.String(), nullable=True),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("command_id", sa.String(64), nullable=True),
        sa.Column("outcome", sa.String(16), nullable=True),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("decision IN ('approved', 'denied')", name="ck_remote_approvals_decision"),
        sa.CheckConstraint("outcome IN ('approved', 'denied', 'expired')", name="ck_remote_approvals_outcome"),
    )


def downgrade() -> None:
    op.drop_table("remote_approvals")
    op.execute("DELETE FROM remote_commands WHERE kind IN ('approve', 'deny', 'set_mode')")
    with op.batch_alter_table("remote_commands") as batch:
        batch.drop_constraint("ck_remote_commands_kind", type_="check")
        batch.create_check_constraint("ck_remote_commands_kind", f"kind IN ({_KINDS_BEFORE})")
        batch.drop_column("mode")
        batch.drop_column("approval_id")
    with op.batch_alter_table("remote_sessions") as batch:
        batch.drop_constraint("ck_remote_sessions_mode", type_="check")
        batch.drop_column("mode")
