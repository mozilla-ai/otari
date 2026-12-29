"""Record a person's consent to storing their IP address: user.ip_consented_at, consent_ip and consent_country.

Revision ID: d4f7a2c9e1b5
Revises: b6d2e8f4a1c7
Create Date: 2026-12-15
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "d4f7a2c9e1b5"
down_revision: str | Sequence[str] | None = "b6d2e8f4a1c7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("user", sa.Column("ip_consented_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("user", sa.Column("consent_ip", sa.String(length=45), nullable=True))
    op.add_column("user", sa.Column("consent_country", sa.String(length=2), nullable=True))


def downgrade() -> None:
    op.drop_column("user", "consent_country")
    op.drop_column("user", "consent_ip")
    op.drop_column("user", "ip_consented_at")
