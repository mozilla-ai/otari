"""Backfill batches.workspace_id from the key that created each batch.

A batch row predating 7c5ba82a601b has no workspace_id, and batch
authorization now treats that as master-key-only (otari#787). The creating
key's workspace recovers it wherever that key still exists; rows whose key is
gone stay NULL.

The subquery is correlated rather than a JOIN so the statement runs on SQLite
as well as PostgreSQL.

Revision ID: c011c1568412
Revises: d5b8e1f3a7c2
Create Date: 2026-12-10
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c011c1568412"
down_revision: str | Sequence[str] | None = "d5b8e1f3a7c2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Fill in the creating key's workspace wherever that key still exists."""
    op.execute(
        sa.text(
            "UPDATE batches SET workspace_id = "
            "(SELECT api_keys.workspace_id FROM api_keys WHERE api_keys.id = batches.api_key_id) "
            "WHERE workspace_id IS NULL AND api_key_id IS NOT NULL"
        )
    )


def downgrade() -> None:
    """Data-only: the backfilled values are indistinguishable from stamped ones, so nothing is undone."""
