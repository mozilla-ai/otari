"""Record the error code and reason a failed request carried, on its usage row and its span.

``usage_logs.error_reason`` holds the ``Otari-Error-Reason`` a refusal was sent with,
such as the billing adapter's reason behind ``insufficient_funds``. ``trace_spans``
gets ``error_code`` and ``error_reason`` copied from the usage row behind a gateway
LLM call, so a session can say which failure it held. All nullable with no
backfill: rows written before this revision name neither.

Revision ID: b3e1d9f4a6c2
Revises: d3a7c9e1f5b2
Create Date: 2026-12-17 00:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "b3e1d9f4a6c2"
down_revision: str | Sequence[str] | None = "d3a7c9e1f5b2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("usage_logs", sa.Column("error_reason", sa.String(), nullable=True))
    op.add_column("trace_spans", sa.Column("error_code", sa.String(), nullable=True))
    op.add_column("trace_spans", sa.Column("error_reason", sa.String(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("trace_spans") as batch:
        batch.drop_column("error_reason")
        batch.drop_column("error_code")
    with op.batch_alter_table("usage_logs") as batch:
        batch.drop_column("error_reason")
