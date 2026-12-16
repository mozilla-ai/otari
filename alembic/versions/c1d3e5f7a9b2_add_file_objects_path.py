"""Give a stored file an optional path in its owner's tree.

A path makes a file addressable by name, so it can be rewritten in place: the
new version is served once its bytes land and the old one is soft-deleted in
the same commit. The partial unique index holds one served file per path, and
`path_created_at` carries when the path was first written across versions.

Revision ID: c1d3e5f7a9b2
Revises: b6d2e8f4a1c7, c5e7a9b1d3f2
Create Date: 2026-11-24
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c1d3e5f7a9b2"
down_revision: str | Sequence[str] | None = ("b6d2e8f4a1c7", "c5e7a9b1d3f2")
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_INDEX = "uq_file_objects_served_path"
_WHERE = "path IS NOT NULL AND pending_since IS NULL AND deleted_at IS NULL"


def upgrade() -> None:
    with op.batch_alter_table("file_objects") as batch:
        batch.add_column(sa.Column("path", sa.String(), nullable=True))
        batch.add_column(sa.Column("path_created_at", sa.DateTime(timezone=True), nullable=True))
    op.create_index(
        _INDEX,
        "file_objects",
        ["user_id", "workspace_id", "path"],
        unique=True,
        postgresql_where=sa.text(_WHERE),
        sqlite_where=sa.text(_WHERE),
    )


def downgrade() -> None:
    op.drop_index(_INDEX, table_name="file_objects")
    with op.batch_alter_table("file_objects") as batch:
        batch.drop_column("path_created_at")
        batch.drop_column("path")
