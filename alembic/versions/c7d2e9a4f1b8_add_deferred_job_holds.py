"""Keep the hold a deployment-paid video job or batch claims until it is charged.

A video or a batch is charged when it completes, long after the request that
started it returned. The estimate is held on the organization's funds from the
start, so concurrent jobs cannot all pass on the same funds, and the record
keeps the amount until the settlement or the failure that ends it. A batch
also keeps its estimate, which a plan-funded batch holds none of, to charge
the finished share of one the provider stops. Each keeps whether the
deployment paid for its credential, which existing rows leave unknown (NULL)
and settle by the current config. The indexes and the last attempt serve the
sweeps that settle the deployment-paid jobs nobody reads back.

Revision ID: c7d2e9a4f1b8
Revises: 3f0fa63fb6d7
Create Date: 2026-12-07
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c7d2e9a4f1b8"
down_revision: str | Sequence[str] | None = "3f0fa63fb6d7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

UNSETTLED_INDEX = "ix_video_jobs_unsettled"
UNSETTLED_BATCHES_INDEX = "ix_batches_unsettled"
# The sweeps' order, never tried first: SQLite sorts NULLs first and refuses NULLS FIRST in an index.
SWEEP_ORDER = ["settle_attempted_at", "created_at", "id"]
SWEEP_ORDER_OPS = {"settle_attempted_at": "NULLS FIRST"}
# Only what the deployment paid for is swept; an existing row is only if it holds funds or keeps an estimate.
SWEPT_VIDEO_JOBS = (
    "accounted_at IS NULL AND ended_at IS NULL AND (deployment_paid IS TRUE OR (deployment_paid IS NULL AND held > 0))"
)
SWEPT_BATCHES = (
    "results_accounted_at IS NULL AND ended_at IS NULL"
    " AND (deployment_paid IS TRUE OR (deployment_paid IS NULL AND (held > 0 OR estimate IS NOT NULL)))"
)


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column("video_jobs", sa.Column("held", sa.Numeric(18, 6), nullable=True))
    op.add_column("video_jobs", sa.Column("hold_id", sa.String(64), nullable=True))
    op.add_column("video_jobs", sa.Column("deployment_paid", sa.Boolean(), nullable=True))
    op.add_column("video_jobs", sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("video_jobs", sa.Column("settle_attempted_at", sa.DateTime(timezone=True), nullable=True))
    op.create_index(
        UNSETTLED_INDEX,
        "video_jobs",
        SWEEP_ORDER,
        postgresql_ops=SWEEP_ORDER_OPS,
        postgresql_where=sa.text(SWEPT_VIDEO_JOBS),
        sqlite_where=sa.text(SWEPT_VIDEO_JOBS),
    )
    op.add_column("batches", sa.Column("held", sa.Numeric(18, 6), nullable=True))
    op.add_column("batches", sa.Column("hold_id", sa.String(64), nullable=True))
    op.add_column("batches", sa.Column("estimate", sa.Numeric(18, 6), nullable=True))
    op.add_column("batches", sa.Column("deployment_paid", sa.Boolean(), nullable=True))
    op.add_column("batches", sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("batches", sa.Column("settle_attempted_at", sa.DateTime(timezone=True), nullable=True))
    op.create_index(
        UNSETTLED_BATCHES_INDEX,
        "batches",
        SWEEP_ORDER,
        postgresql_ops=SWEEP_ORDER_OPS,
        postgresql_where=sa.text(SWEPT_BATCHES),
        sqlite_where=sa.text(SWEPT_BATCHES),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(UNSETTLED_BATCHES_INDEX, table_name="batches")
    op.drop_column("batches", "settle_attempted_at")
    op.drop_column("batches", "ended_at")
    op.drop_column("batches", "deployment_paid")
    op.drop_column("batches", "estimate")
    op.drop_column("batches", "hold_id")
    op.drop_column("batches", "held")
    op.drop_index(UNSETTLED_INDEX, table_name="video_jobs")
    op.drop_column("video_jobs", "settle_attempted_at")
    op.drop_column("video_jobs", "ended_at")
    op.drop_column("video_jobs", "deployment_paid")
    op.drop_column("video_jobs", "hold_id")
    op.drop_column("video_jobs", "held")
