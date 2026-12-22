"""Drop the table the old invitation flow kept.

Invitations live in ``organization_invitation`` now. Since v0.81.0 no gateway
reads or writes ``invitation``, so a rolling deploy from that release on has no
server left that queries it. What remains in it is history of the old flow:
invitations that were accepted, declined or revoked. The unanswered ones were
already deleted by ``d7c4e9a2b613``.

NOTE: The downgrade recreates the table empty. The rows dropped here are not
restored.

Revision ID: c3f8a1e6d2b9
Revises: b7e2d9f4a1c3
Create Date: 2026-12-22 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c3f8a1e6d2b9"
down_revision: str | Sequence[str] | None = "b7e2d9f4a1c3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.drop_index(op.f("ix_invitation_token_hash"), table_name="invitation")
    op.drop_index(op.f("ix_invitation_invited_by_user_id"), table_name="invitation")
    op.drop_index(op.f("ix_invitation_organization_member_id"), table_name="invitation")
    op.drop_index(op.f("ix_invitation_organization_id"), table_name="invitation")
    op.drop_table("invitation")


def downgrade() -> None:
    """Downgrade schema."""
    op.create_table(
        "invitation",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("organization_id", sa.Uuid(), nullable=False),
        sa.Column("organization_member_id", sa.Uuid(), nullable=False),
        sa.Column("invited_by_user_id", sa.Uuid(), nullable=True),
        sa.Column("token_hash", sa.String(length=64), nullable=False),
        sa.Column("workspace_assignments", sa.JSON(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["organization_id"], ["organization.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["organization_member_id"], ["organization_member.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["invited_by_user_id"], ["user.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_invitation_organization_id"), "invitation", ["organization_id"], unique=False)
    op.create_index(
        op.f("ix_invitation_organization_member_id"), "invitation", ["organization_member_id"], unique=False
    )
    op.create_index(op.f("ix_invitation_invited_by_user_id"), "invitation", ["invited_by_user_id"], unique=False)
    op.create_index(op.f("ix_invitation_token_hash"), "invitation", ["token_hash"], unique=True)
