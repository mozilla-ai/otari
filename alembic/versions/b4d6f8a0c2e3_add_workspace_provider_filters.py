"""Add the provider and model maker filters of an organization and of a workspace.

Four nullable name lists on each of ``organization_provider_filters`` and
``workspace_provider_filters``, one row per owner that sets any of them. Null on an allow list
allows every name, and null on a block list blocks none, so an owner without a row keeps serving
as it did.

Revision ID: b4d6f8a0c2e3
Revises: e83ab24cd617
Create Date: 2026-12-17 00:00:00.000000

"""

from collections.abc import Sequence
from typing import Any

import sqlalchemy as sa
from alembic import op

revision: str = "b4d6f8a0c2e3"
down_revision: str | Sequence[str] | None = "e83ab24cd617"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _columns() -> list[sa.Column[Any]]:
    return [
        sa.Column("allowed_providers", sa.JSON(), nullable=True),
        sa.Column("blocked_providers", sa.JSON(), nullable=True),
        sa.Column("allowed_vendors", sa.JSON(), nullable=True),
        sa.Column("blocked_vendors", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
    ]


def upgrade() -> None:
    op.create_table(
        "organization_provider_filters",
        sa.Column("organization_id", sa.Uuid(), nullable=False),
        *_columns(),
        sa.PrimaryKeyConstraint("organization_id"),
        sa.ForeignKeyConstraint(["organization_id"], ["organization.id"], ondelete="CASCADE"),
    )
    op.create_table(
        "workspace_provider_filters",
        sa.Column("workspace_id", sa.Uuid(), nullable=False),
        *_columns(),
        sa.PrimaryKeyConstraint("workspace_id"),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspace.id"], ondelete="CASCADE"),
    )


def downgrade() -> None:
    op.drop_table("workspace_provider_filters")
    op.drop_table("organization_provider_filters")
