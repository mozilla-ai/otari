"""Let an organization decide whether its members may use private inference.

Private inference (the Tinfoil relay) carries requests Otari cannot read, so an
organization's mandated guardrails cannot run on them. ``organization`` gains a
nullable ``private_inference_enabled``: null follows the default (allowed unless
the organization mandates guardrails), true is an admin's opt-in despite them,
and false turns it off.

Revision ID: d3e5f7a9b1c2
Revises: 64867fdb472d
Create Date: 2026-12-01
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "d3e5f7a9b1c2"
down_revision: str | Sequence[str] | None = "64867fdb472d"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE = "organization"


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(_TABLE, sa.Column("private_inference_enabled", sa.Boolean(), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column(_TABLE, "private_inference_enabled")
