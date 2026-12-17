"""Add the hourly usage rollup.

``usage_hourly`` sums the usage log by UTC hour and by every column a summary
groups or filters by, so a summary over a month reads cells instead of every
row. It starts empty: the usage rollup worker builds each hour once it has
closed, and fills older ones a chunk at a time, recording in
``usage_hourly_coverage`` which hours the cells are complete for, so a deploy
never waits on a pass over the whole usage log.

Revision ID: d3a7c9e1f5b2
Revises: b5d7f9a1c3e4
Create Date: 2026-12-15
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "d3a7c9e1f5b2"
down_revision: str | Sequence[str] | None = "b5d7f9a1c3e4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_KEY = (
    "workspace_id",
    "hour",
    "model",
    "provider",
    "user_id",
    "api_key_id",
    "source",
    "endpoint",
    "status",
    "status_code",
    "counts_toward_budget",
    "deployment_paid",
)
_COUNTS = (
    "rows",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "cache_write_1h_tokens",
    "reasoning_tokens",
    "billed_input_tokens",
    "billed_output_tokens",
    "billed_cache_read_tokens",
    "billed_cache_write_tokens",
    "latency_ms_sum",
    "latency_ms_count",
    "needs_pricing",
)


def upgrade() -> None:
    op.create_table(
        "usage_hourly",
        sa.Column("workspace_id", sa.Uuid(), nullable=False),
        sa.Column("hour", sa.BigInteger(), nullable=False),
        sa.Column("model", sa.String(), nullable=False),
        sa.Column("provider", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("api_key_id", sa.String(), nullable=False),
        sa.Column("source", sa.String(), nullable=False),
        sa.Column("endpoint", sa.String(), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("status_code", sa.Integer(), nullable=False),
        sa.Column("counts_toward_budget", sa.Boolean(), nullable=False),
        sa.Column("deployment_paid", sa.Boolean(), nullable=False),
        *(sa.Column(name, sa.BigInteger(), nullable=False) for name in _COUNTS),
        sa.Column("cost", sa.Numeric(18, 6), nullable=False),
        sa.Column("deployment_paid_cost", sa.Numeric(18, 6), nullable=False),
        sa.PrimaryKeyConstraint(*_KEY),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspace.id"], ondelete="CASCADE"),
    )
    op.create_index("ix_usage_hourly_hour", "usage_hourly", ["hour"])
    op.create_table(
        "usage_hourly_coverage",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("from_hour", sa.BigInteger(), nullable=False),
        sa.Column("through_hour", sa.BigInteger(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )


def downgrade() -> None:
    op.drop_table("usage_hourly_coverage")
    op.drop_table("usage_hourly")
