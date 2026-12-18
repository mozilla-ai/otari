"""Index usage rows by workspace and offering, newest last.

An offering's measured speed on its catalog page reads the newest few hundred
requests one workspace sent to it. With only the workspace, source and status
index, that read took every row the workspace sent in the window to keep that
many, which for a popular model is most of a week's traffic.

The index alone is not enough: the read also skips requests that ran a gateway
tool, and PostgreSQL has no statistics on that JSON expression, so it guesses
one row in 200 matches, expects a few hundred rows, sees no point stopping at
the newest few hundred, and reads the window anyway. Statistics on the exact
expression the repository writes (with the key as a literal) fix the estimate.
SQLite has no such statistics and is left with the index.

Revision ID: d5b8e1f3a7c2
Revises: c2e9a4b71f38
Create Date: 2026-12-09
"""

from collections.abc import Sequence

from alembic import op

revision: str = "d5b8e1f3a7c2"
down_revision: str | Sequence[str] | None = "c2e9a4b71f38"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_INDEX = "ix_usage_logs_workspace_offering_timestamp"
_STATISTICS = "usage_logs_tool_meter"


def upgrade() -> None:
    op.create_index(_INDEX, "usage_logs", ["workspace_id", "provider", "model", "timestamp"])
    if op.get_bind().dialect.name == "postgresql":
        op.execute(
            f"CREATE STATISTICS {_STATISTICS} ON (CAST((billing_meters ->> 'tools') AS VARCHAR)) FROM usage_logs"
        )
        op.execute("ANALYZE usage_logs")


def downgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.execute(f"DROP STATISTICS IF EXISTS {_STATISTICS}")
    op.drop_index(_INDEX, table_name="usage_logs")
