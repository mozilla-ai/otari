"""Add Otari Remote's runners, sessions and session events.

New tables only, so a downgrade drops them with everything Remote recorded.
An event's payload is stored sealed under its session's data key.

Revision ID: 81ba402c922b
Revises: e6c8a0b2d4f7
Create Date: 2026-12-17
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "81ba402c922b"
down_revision: str | Sequence[str] | None = "e6c8a0b2d4f7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_STATES = "'created', 'ready', 'running', 'waiting_approval', 'unknown', 'failed', 'closed'"


def upgrade() -> None:
    op.create_table(
        "remote_runners",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("user_id", sa.String(), sa.ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False),
        sa.Column("workspace_id", sa.Uuid(), sa.ForeignKey("workspace.id", ondelete="CASCADE"), nullable=False),
        sa.Column("label", sa.String(64), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_remote_runners_user_id", "remote_runners", ["user_id"])
    op.create_table(
        "remote_sessions",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("user_id", sa.String(), sa.ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False),
        sa.Column("workspace_id", sa.Uuid(), sa.ForeignKey("workspace.id", ondelete="CASCADE"), nullable=False),
        sa.Column("runner_id", sa.String(64), sa.ForeignKey("remote_runners.id", ondelete="CASCADE"), nullable=False),
        sa.Column("project_id", sa.String(64), nullable=False),
        sa.Column("agent", sa.String(64), nullable=False),
        sa.Column("model", sa.String(256), nullable=True),
        sa.Column("state", sa.String(32), nullable=False),
        sa.Column("last_sequence", sa.Integer(), server_default="0", nullable=False),
        sa.Column("content_key_wrapper", sa.String(64), nullable=False),
        sa.Column("content_key_wrapped", sa.LargeBinary(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint(f"state IN ({_STATES})", name="ck_remote_sessions_state"),
        sa.CheckConstraint("last_sequence >= 0", name="ck_remote_sessions_last_sequence"),
    )
    op.create_index("ix_remote_sessions_user_updated", "remote_sessions", ["user_id", "updated_at"])
    op.create_index("ix_remote_sessions_runner_id", "remote_sessions", ["runner_id"])
    op.create_index("ix_remote_sessions_updated_at", "remote_sessions", ["updated_at"])
    op.create_table(
        "remote_session_events",
        sa.Column(
            "session_id", sa.String(64), sa.ForeignKey("remote_sessions.id", ondelete="CASCADE"), primary_key=True
        ),
        sa.Column("sequence", sa.Integer(), primary_key=True, autoincrement=False),
        sa.Column("event_id", sa.String(64), nullable=False),
        sa.Column("type", sa.String(32), nullable=False),
        sa.Column("turn_id", sa.String(64), nullable=True),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("recorded_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("sealed_payload", sa.LargeBinary(), nullable=False),
        sa.UniqueConstraint("session_id", "event_id", name="uq_remote_session_events_event_id"),
    )


def downgrade() -> None:
    op.drop_table("remote_session_events")
    op.drop_index("ix_remote_sessions_updated_at", table_name="remote_sessions")
    op.drop_index("ix_remote_sessions_runner_id", table_name="remote_sessions")
    op.drop_index("ix_remote_sessions_user_updated", table_name="remote_sessions")
    op.drop_table("remote_sessions")
    op.drop_index("ix_remote_runners_user_id", table_name="remote_runners")
    op.drop_table("remote_runners")
