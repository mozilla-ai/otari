"""Record where an account signed up: user.signup_ip and user.signup_country.

The country is stored beside the address because a proxy header's answer
cannot be found again from the address later.

Revision ID: a9c3e5b7d1f4
Revises: c011c1568412
Create Date: 2026-12-09
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "a9c3e5b7d1f4"
down_revision: str | Sequence[str] | None = "c011c1568412"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("user", sa.Column("signup_ip", sa.String(length=45), nullable=True))
    op.add_column("user", sa.Column("signup_country", sa.String(length=2), nullable=True))


def downgrade() -> None:
    op.drop_column("user", "signup_country")
    op.drop_column("user", "signup_ip")
