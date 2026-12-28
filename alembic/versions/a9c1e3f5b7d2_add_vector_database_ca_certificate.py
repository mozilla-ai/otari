"""Add the CA certificate of a workspace's vector database connection.

Nullable on ``vector_database_connections`` and on ``vector_store_removal_databases``, which keeps what
reaching a deleted or re-pointed connection's database takes. Null, as every existing row is, verifies
the server against the public authorities.

The version this one follows does not read ``database_not_allowed``, a reason a removal can be given up for from
here on, so the downgrade records those as ``unreachable``.

Revision ID: a9c1e3f5b7d2
Revises: c7e2a9d4f1b6
Create Date: 2026-12-28

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "a9c1e3f5b7d2"
down_revision: str | Sequence[str] | None = "c7e2a9d4f1b6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLES = ("vector_database_connections", "vector_store_removal_databases")


def upgrade() -> None:
    for table in _TABLES:
        op.add_column(table, sa.Column("ca_certificate", sa.Text(), nullable=True))


def downgrade() -> None:
    op.execute("UPDATE forgotten_vector_stores SET reason = 'unreachable' WHERE reason = 'database_not_allowed'")
    for table in _TABLES:
        op.drop_column(table, "ca_certificate")
