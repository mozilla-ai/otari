"""Let Otari Remote queue ``review``, which asks a runner for its project's changes.

Revision ID: d2f8b5c1e6a4
Revises: c7e2a9f4b1d3
Create Date: 2026-12-18
"""

from collections.abc import Sequence

from alembic import op

revision: str = "d2f8b5c1e6a4"
down_revision: str | Sequence[str] | None = "c7e2a9f4b1d3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_KINDS_BEFORE = "'start', 'message', 'interrupt', 'close', 'approve', 'deny', 'set_mode'"
_KINDS = "'start', 'message', 'interrupt', 'close', 'approve', 'deny', 'set_mode', 'review'"


def upgrade() -> None:
    with op.batch_alter_table("remote_commands") as batch:
        batch.drop_constraint("ck_remote_commands_kind", type_="check")
        batch.create_check_constraint("ck_remote_commands_kind", f"kind IN ({_KINDS})")


def downgrade() -> None:
    op.execute("DELETE FROM remote_commands WHERE kind = 'review'")
    with op.batch_alter_table("remote_commands") as batch:
        batch.drop_constraint("ck_remote_commands_kind", type_="check")
        batch.create_check_constraint("ck_remote_commands_kind", f"kind IN ({_KINDS_BEFORE})")
