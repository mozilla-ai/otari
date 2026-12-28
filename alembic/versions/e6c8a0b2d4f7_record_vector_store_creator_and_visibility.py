"""Record who created a vector store and who in its workspace reaches it.

``created_by`` is the billing user behind the key that created the store, set
to null when that user is deleted. ``visibility`` is ``private`` (the creator's
keys only) or ``workspace`` (every key of the workspace). Every store that
exists already was reachable by the whole workspace and has no recorded
creator, so it is backfilled ``workspace``; the column's default then becomes
``private``, so a row written without naming one is never shared by accident.
A downgrade drops both, after which every store is reachable by its whole
workspace and an upgrade cannot tell which were private, so it is refused while
any store, or any forgotten store's record, is private. A creator can share a
store, and a workspace owner or admin can delete any of them, one with no
creator included; a record is never deleted, so sharing it means setting its
``visibility`` to ``workspace`` by hand, which works for stores too. Refused here rather than left to
the revision below, which refuses for reasons of its own: SQLite commits each
revision by itself, so this one's columns would be gone by then.
``batch_alter_table`` keeps the foreign key and the check valid on SQLite too.

The record a forgotten store leaves gets the same two columns, without a
foreign key since the record outlives its creator, so a private store's record
is shown only to its creator and the workspace's managers. Records that exist
already were left by stores every member reached, so they are backfilled
``workspace`` too.

``vector_store_files.attached_by`` is the billing user who attached the file,
set to null when that user is deleted: a store turns private only while every
file in it is its creator's, and the file's own row is gone once a deleted file
is swept. Backfilled from the file's owner, since only a file's owner can attach
it, or else from its ingestion job. Null where neither is left.

NOTE: a task still running the code before this revision looks stores up by
workspace alone, so it serves every private store to the whole workspace. It
also creates stores without naming a visibility or a creator, so they are
private to nobody. Drain the old tasks before this upgrade.

Revision ID: e6c8a0b2d4f7
Revises: d4f7a2c9e1b5
Create Date: 2026-12-15
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "e6c8a0b2d4f7"
down_revision: str | Sequence[str] | None = "d4f7a2c9e1b5"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE = "vector_stores"
_FK = "fk_vector_stores_created_by"
_CHECK = "ck_vector_stores_visibility"
_INDEX = "ix_vector_stores_created_by"
_FORGOTTEN = "forgotten_vector_stores"
_FORGOTTEN_CHECK = "ck_forgotten_vector_stores_visibility"
_FILES = "vector_store_files"
_FILES_FK = "fk_vector_store_files_attached_by"
_FILES_INDEX = "ix_vector_store_files_attached_by"


def upgrade() -> None:
    if op.get_context().dialect.name == "sqlite":
        # The driver commits each schema change by itself until a row is written, so an interrupted upgrade would
        # leave columns behind that the next attempt could not add again.
        op.execute("BEGIN IMMEDIATE")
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
    with op.batch_alter_table(_FILES) as batch_op:
        batch_op.add_column(sa.Column("attached_by", sa.String(), nullable=True))
        batch_op.create_foreign_key(_FILES_FK, "users", ["attached_by"], ["user_id"], ondelete="SET NULL")
    op.create_index(_FILES_INDEX, _FILES, ["attached_by"], unique=False)
    op.execute(
        "UPDATE vector_store_files SET attached_by = COALESCE("
        "(SELECT file_objects.user_id FROM file_objects WHERE file_objects.id = vector_store_files.file_id), "
        "(SELECT vector_store_jobs.user_id FROM vector_store_jobs "
        "WHERE vector_store_jobs.vector_store_id = vector_store_files.vector_store_id "
        "AND vector_store_jobs.file_id = vector_store_files.file_id AND vector_store_jobs.user_id IS NOT NULL "
        "ORDER BY vector_store_jobs.created_at DESC LIMIT 1))"
    )


def downgrade() -> None:
    """Downgrade schema, refused before any change while a store or a forgotten store's record is private."""
    if op.get_bind().dialect.name == "sqlite":
        # The driver begins a transaction only at the first row written, which would leave the check outside it.
        op.execute("BEGIN IMMEDIATE")
    elif op.get_bind().dialect.name == "postgresql":
        # Held from before the check, so an instance still running commits no private row between it and the drops.
        # The mode the drops need anyway: raised from a weaker one, two waiters could deadlock.
        op.execute("LOCK TABLE vector_stores, vector_store_files, forgotten_vector_stores IN ACCESS EXCLUSIVE MODE")
    for table, private in ((_TABLE, "a vector store"), (_FORGOTTEN, "a forgotten vector store's record")):
        if op.get_bind().execute(sa.text(f"SELECT 1 FROM {table} WHERE visibility = 'private' LIMIT 1")).first():
            raise RuntimeError(
                f"Downgrading below e6c8a0b2d4f7 is refused while {private} is private: the earlier schema would show "
                "it to its whole workspace. Delete or share the private stores first, or accept sharing everything by "
                "setting visibility to 'workspace' in vector_stores and forgotten_vector_stores, then downgrade."
            )
    op.drop_index(_FILES_INDEX, table_name=_FILES)
    with op.batch_alter_table(_FILES) as batch_op:
        batch_op.drop_constraint(_FILES_FK, type_="foreignkey")
        batch_op.drop_column("attached_by")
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
