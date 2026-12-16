"""Record who created a vector store and who in its workspace reaches it.

``created_by`` is the billing user behind the key that created the store, set
to null when that user is deleted. ``visibility`` is ``private`` (the creator's
keys only) or ``workspace`` (every key of the workspace). Every store that
exists already was reachable by the whole workspace and has no recorded
creator, so it is backfilled ``workspace``; the column's default then becomes
``private``, so a row written without naming one is never shared by accident.
A downgrade drops both, after which every store is reachable by its whole
workspace and an upgrade cannot tell which were private, so it is refused while
any store is private. Delete or share those first, or, to share them all, set
their ``visibility`` to ``workspace`` by hand. Refused here rather than left to
the revision below, which refuses for reasons of its own: SQLite commits each
revision by itself, so this one's columns would be gone by then.
``batch_alter_table`` keeps the foreign key and the check valid on SQLite too.

The record a forgotten store leaves gets the same two columns, without a
foreign key since the record outlives its creator, so a private store's record
is shown only to its creator and the workspace's managers. Records that exist
already were left by stores every member reached, so they are backfilled
``workspace`` too.

NOTE: a task still running the code before this revision creates stores without
naming a visibility or a creator, so they are private to nobody and only a
workspace's managers reach them. Drain the old tasks before this upgrade.

Revision ID: e6c8a0b2d4f7
Revises: c5e7a9b1d3f2
Create Date: 2026-12-15
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "e6c8a0b2d4f7"
down_revision: str | Sequence[str] | None = "c5e7a9b1d3f2"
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
    """Downgrade schema, refused before any change while a store is private."""
    private = sa.text("SELECT 1 FROM vector_stores WHERE visibility = 'private' LIMIT 1")
    if op.get_bind().execute(private).first() is not None:
        raise RuntimeError(
            "Downgrading below e6c8a0b2d4f7 is refused while a vector store is private: the earlier schema would "
            "share it with its whole workspace. Delete or share the private stores first, or accept sharing them "
            "all by setting visibility to 'workspace' in vector_stores, then downgrade."
        )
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
