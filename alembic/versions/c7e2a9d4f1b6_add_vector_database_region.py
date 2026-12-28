"""Add the region a workspace's vector database connection creates indexes in.

Null is the provider's default, and the only value for a provider without regions, so a stored
connection keeps working as it did. A removal also records whether the store's collection was known to exist,
null for one recorded before, and which of the deployment's accounts its first delete was made on. A store
keeps the region its first file chose, so all its files share one collection, and the connection revision its
collection was named under, so a collection made with a former key is never taken up again.

Revision ID: c7e2a9d4f1b6
Revises: a8c3e5f7b1d4
Create Date: 2026-12-28 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c7e2a9d4f1b6"
down_revision: str | Sequence[str] | None = "a8c3e5f7b1d4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("vector_database_connections", sa.Column("region", sa.String(length=64), nullable=True))
    op.add_column("vector_store_leftovers", sa.Column("collection_created", sa.Boolean(), nullable=True))
    op.add_column("vector_store_leftovers", sa.Column("deleted_account", sa.String(length=64), nullable=True))
    op.add_column("vector_stores", sa.Column("collection_region", sa.String(length=64), nullable=True))
    op.add_column("vector_stores", sa.Column("collection_revision", sa.Integer(), nullable=True))


def downgrade() -> None:
    op.drop_column("vector_stores", "collection_revision")
    op.drop_column("vector_stores", "collection_region")
    op.drop_column("vector_store_leftovers", "deleted_account")
    op.drop_column("vector_store_leftovers", "collection_created")
    op.drop_column("vector_database_connections", "region")
