"""Record who created a vector store and who in its workspace reaches it.

``created_by`` is the billing user behind the key that created the store, set
to null when that user is deleted. ``visibility`` is ``private`` (the creator's
keys only) or ``workspace`` (every key of the workspace). Every store that
exists already was reachable by the whole workspace and has no recorded
creator, so it is backfilled ``workspace``; the column's default then becomes
``private``, so a row written without naming one is never shared by accident.
A downgrade drops both, so every store is again reachable by its whole
workspace, as the code before this revision reaches it: private stores are
shared by a downgrade, and an upgrade after it cannot tell them apart.
``batch_alter_table`` keeps the foreign key and the check valid on SQLite too.

The record a forgotten store leaves gets the same two columns, without a
foreign key since the record outlives its creator, so a private store's record
is shown only to its creator and the workspace's managers. Records that exist
already were left by stores every member reached, so they are backfilled
``workspace`` too.

Revision ID: e6c8a0b2d4f7
Revises: b8e2d4f6a1c3
Create Date: 2026-12-15
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "e6c8a0b2d4f7"
down_revision: str | Sequence[str] | None = "b8e2d4f6a1c3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE = "vector_stores"
_FK = "fk_vector_stores_created_by"
_CHECK = "ck_vector_stores_visibility"
_INDEX = "ix_vector_stores_created_by"
_FORGOTTEN = "forgotten_vector_stores"
_FORGOTTEN_CHECK = "ck_forgotten_vector_stores_visibility"


def upgrade() -> None:
    """Upgrade schema."""
    with op.batch_alter_table(_TABLE) as batch_op:
        batch_op.add_column(sa.Column("created_by", sa.String(), nullable=True))
        batch_op.add_column(sa.Column("visibility", sa.String(length=16), server_default="workspace", nullable=False))
    with op.batch_alter_table(_TABLE) as batch_op:
        batch_op.alter_column(
            "visibility", existing_type=sa.String(length=16), existing_nullable=False, server_default="private"
        )
        batch_op.create_foreign_key(_FK, "users", ["created_by"], ["user_id"], ondelete="SET NULL")
        batch_op.create_check_constraint(_CHECK, "visibility IN ('private', 'workspace')")
    op.create_index(_INDEX, _TABLE, ["created_by"], unique=False)
    with op.batch_alter_table(_FORGOTTEN) as batch_op:
        batch_op.add_column(sa.Column("created_by", sa.String(length=255), nullable=True))
        batch_op.add_column(sa.Column("visibility", sa.String(length=16), server_default="workspace", nullable=False))
    with op.batch_alter_table(_FORGOTTEN) as batch_op:
        batch_op.alter_column(
            "visibility", existing_type=sa.String(length=16), existing_nullable=False, server_default="private"
        )
        batch_op.create_check_constraint(_FORGOTTEN_CHECK, "visibility IN ('private', 'workspace')")


def downgrade() -> None:
    """Downgrade schema."""
    with op.batch_alter_table(_FORGOTTEN) as batch_op:
        batch_op.drop_constraint(_FORGOTTEN_CHECK, type_="check")
        batch_op.drop_column("visibility")
        batch_op.drop_column("created_by")
    op.drop_index(_INDEX, table_name=_TABLE)
    with op.batch_alter_table(_TABLE) as batch_op:
        batch_op.drop_constraint(_CHECK, type_="check")
        batch_op.drop_constraint(_FK, type_="foreignkey")
        batch_op.drop_column("visibility")
        batch_op.drop_column("created_by")
