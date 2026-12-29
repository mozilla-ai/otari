"""Record whether a video job ran on a credential an organization supplied.

A job's output URL is dialed under the rule of the provider the job actually ran
on, so that decision is kept on the job's record when it starts: a job that ran
on an organization's key, or on an endpoint the organization named, keeps the
public-address rule however its provider is keyed when the output is read. A job
started before this revision records nothing, and is read as an organization's
unless its provider is a ``providers:`` instance.

Revision ID: c2e9a4b71f38
Revises: c7d2e9a4f1b8
Create Date: 2026-12-07
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c2e9a4b71f38"
down_revision: str | Sequence[str] | None = "c7d2e9a4f1b8"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column("video_jobs", sa.Column("on_tenant_credential", sa.Boolean(), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("video_jobs", "on_tenant_credential")
