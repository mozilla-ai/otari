"""Keep refusal reasons nullable because providers may supply only a status code.

Revision ID: b3e1d9f4a6c2
Revises: c3f8a1e6d2b9
Create Date: 2026-12-17 00:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "b3e1d9f4a6c2"
down_revision: str | Sequence[str] | None = "c3f8a1e6d2b9"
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
