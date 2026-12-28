"""Add hosted_provider_name to agent_recommenders.

Revision ID: c7e2a4b9d103
Revises: b4d6f8a0c2e3
Create Date: 2026-12-28 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c7e2a4b9d103"
down_revision: str | Sequence[str] | None = "b4d6f8a0c2e3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("agent_recommenders", sa.Column("hosted_provider_name", sa.String(length=64), nullable=True))
    op.add_column("agent_recommenders", sa.Column("hosted_provider_id", sa.Uuid(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("agent_recommenders") as batch_op:
        batch_op.drop_column("hosted_provider_id")
        batch_op.drop_column("hosted_provider_name")
