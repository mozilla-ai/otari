"""Record that a provider stopped listing a hosted model.

``delisted_since`` is null while the provider's listing names the model, and
otherwise when a refresh first found it missing. ``delisted_misses`` counts the
listings in a row that lacked it. Existing rows start as listed: the next
refresh says which are not.

Revision ID: d7e2a9c4b6f1
Revises: c4b1e7f20a15
Create Date: 2026-11-30
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "d7e2a9c4b6f1"
down_revision: str | Sequence[str] | None = "c4b1e7f20a15"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE = "hosted_provider_models"


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(_TABLE, sa.Column("delisted_since", sa.DateTime(timezone=True), nullable=True))
    op.add_column(_TABLE, sa.Column("delisted_misses", sa.Integer(), nullable=False, server_default="0"))


def downgrade() -> None:
    """Downgrade schema."""
    # The earlier code does not know the "delisted" reason. Such a row stays
    # off, as one an operator switched off, so nothing is served by surprise.
    op.execute(f"UPDATE {_TABLE} SET disabled_reason = 'operator' WHERE disabled_reason = 'delisted'")
    op.drop_column(_TABLE, "delisted_misses")
    op.drop_column(_TABLE, "delisted_since")
