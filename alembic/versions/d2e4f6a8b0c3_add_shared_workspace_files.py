"""Let a path-addressed file belong to its workspace rather than to one person.

A shared file has no owner, so `user_id` becomes nullable, and a check holds
that such a file has a path, the only way it is reached. Unowned rows are
never equal under the per-owner unique index, so a second partial index holds
one served shared file per path in a workspace.

The downgrade hard-deletes every shared file's row, since the column it restores
cannot hold one, and leaves those rows' bytes in the blob store: nothing names
them afterwards, so the sweep never reclaims them and they need removing by hand.

Revision ID: d2e4f6a8b0c3
Revises: c1d3e5f7a9b2
Create Date: 2026-11-25
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "d2e4f6a8b0c3"
down_revision: str | Sequence[str] | None = "c1d3e5f7a9b2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_INDEX = "uq_file_objects_served_shared_path"
_WHERE = "user_id IS NULL AND path IS NOT NULL AND pending_since IS NULL AND deleted_at IS NULL"
_CHECK = "ck_file_objects_shared_has_path"


def upgrade() -> None:
    with op.batch_alter_table("file_objects") as batch:
        batch.alter_column("user_id", existing_type=sa.String(), nullable=True)
        batch.create_check_constraint(_CHECK, "user_id IS NOT NULL OR path IS NOT NULL")
    op.create_index(
        _INDEX,
        "file_objects",
        ["workspace_id", "path"],
        unique=True,
        postgresql_where=sa.text(_WHERE),
        sqlite_where=sa.text(_WHERE),
    )


def downgrade() -> None:
    op.drop_index(_INDEX, table_name="file_objects")
    # Shared files have no owner to fall back to, so they go with the column's constraint.
    op.execute(sa.text("DELETE FROM file_objects WHERE user_id IS NULL"))
    with op.batch_alter_table("file_objects") as batch:
        batch.drop_constraint(_CHECK, type_="check")
        batch.alter_column("user_id", existing_type=sa.String(), nullable=False)
