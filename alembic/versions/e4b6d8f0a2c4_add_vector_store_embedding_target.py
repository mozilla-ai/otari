"""Add embedding_target to vector_stores, and the columns that serialize removal with ingestion.

A store's ``embedding_model`` is the name its create request gave, which an
alias, a routing policy or the catalog may later send to another model. The
first ingestion resolves it and pins what it reached here, and every
embedding call after that uses the pin, so one store never holds vectors of
two models.

Nullable with no backfill: an existing store pins its target at its next
ingestion.

``removing_at`` on a store and on an attachment marks a deletion under way: no
worker sends the vector database anything for a marked row, and the row stays
marked until its chunks are gone. A job's ``writing_until`` says when the call
its attempt last sent must have been answered by, which a removal waits out.
All nullable, with no backfill: nothing is being removed or written mid-upgrade.

Revision ID: e4b6d8f0a2c4
Revises: c5e7a9b1d3f2
Create Date: 2026-12-15 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "e4b6d8f0a2c4"
down_revision: str | Sequence[str] | None = "c5e7a9b1d3f2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column("vector_stores", sa.Column("embedding_target", sa.String(length=255), nullable=True))
    op.add_column("vector_stores", sa.Column("removing_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("vector_store_files", sa.Column("removing_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("vector_store_jobs", sa.Column("writing_until", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    with op.batch_alter_table("vector_store_jobs") as batch_op:
        batch_op.drop_column("writing_until")
    with op.batch_alter_table("vector_store_files") as batch_op:
        batch_op.drop_column("removing_at")
    with op.batch_alter_table("vector_stores") as batch_op:
        batch_op.drop_column("removing_at")
        batch_op.drop_column("embedding_target")
