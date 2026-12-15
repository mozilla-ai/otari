"""Add embedding_target to vector_stores.

A store's ``embedding_model`` is the name its create request gave, which an
alias, a routing policy or the catalog may later send to another model. The
first ingestion resolves it and pins what it reached here, and every
embedding call after that uses the pin, so one store never holds vectors of
two models.

Nullable with no backfill: an existing store pins its target at its next
ingestion.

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


def downgrade() -> None:
    """Downgrade schema."""
    with op.batch_alter_table("vector_stores") as batch_op:
        batch_op.drop_column("embedding_target")
