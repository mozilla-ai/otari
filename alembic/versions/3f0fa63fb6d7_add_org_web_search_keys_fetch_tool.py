"""Let an organization search key read no page of its results.

``org_web_search_keys`` gains a nullable ``fetch_tool``: ``none`` on a search key
whose searches keep the provider's snippets and read no page, and null on every
other key, whose searches read pages through the fetch order.

Revision ID: 3f0fa63fb6d7
Revises: b7d2e9a4c1f3
Create Date: 2026-12-04 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "3f0fa63fb6d7"
down_revision: str | Sequence[str] | None = "b7d2e9a4c1f3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("org_web_search_keys", sa.Column("fetch_tool", sa.String(length=255), nullable=True))


def downgrade() -> None:
    op.drop_column("org_web_search_keys", "fetch_tool")
