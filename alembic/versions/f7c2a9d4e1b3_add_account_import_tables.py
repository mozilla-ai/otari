"""Add the account import runs and items tables.

A run holds one import plan, with no secret in it, and its outcome. An item
records what an import created from one source item; its unique index is what
keeps a second import from creating it again, and it outlives its run.

Revision ID: f7c2a9d4e1b3
Revises: c011c1568412
Create Date: 2026-12-10
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "f7c2a9d4e1b3"
down_revision: str | Sequence[str] | None = "c011c1568412"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "account_import_runs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("organization_id", sa.Uuid(), nullable=False),
        sa.Column("workspace_id", sa.Uuid(), nullable=False),
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.Column("token_sha256", sa.String(length=64), nullable=False),
        sa.Column("plan", sa.JSON(), nullable=True),
        sa.Column("status", sa.String(length=24), server_default="planned", nullable=False),
        sa.Column("created_by", sa.Uuid(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("applied_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "status IN ('planned', 'applying', 'applied', 'partially_applied', 'failed')",
            name="ck_account_import_runs_status",
        ),
        sa.ForeignKeyConstraint(["organization_id"], ["organization.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspace.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["created_by"], ["user.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_account_import_runs_organization_id"), "account_import_runs", ["organization_id"])
    op.create_index(op.f("ix_account_import_runs_workspace_id"), "account_import_runs", ["workspace_id"])
    op.create_index(op.f("ix_account_import_runs_created_by"), "account_import_runs", ["created_by"])
    op.create_index(op.f("ix_account_import_runs_expires_at"), "account_import_runs", ["expires_at"])
    op.create_table(
        "account_import_items",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=True),
        sa.Column("organization_id", sa.Uuid(), nullable=False),
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.Column("source_kind", sa.String(length=32), nullable=False),
        sa.Column("source_id", sa.String(length=128), nullable=False),
        sa.Column("target_id", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["run_id"], ["account_import_runs.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["organization_id"], ["organization.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_account_import_items_run_id"), "account_import_items", ["run_id"])
    op.create_index(
        "uq_account_import_items_source",
        "account_import_items",
        ["organization_id", "source", "source_kind", "source_id"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index("uq_account_import_items_source", table_name="account_import_items")
    op.drop_index(op.f("ix_account_import_items_run_id"), table_name="account_import_items")
    op.drop_table("account_import_items")
    op.drop_index(op.f("ix_account_import_runs_expires_at"), table_name="account_import_runs")
    op.drop_index(op.f("ix_account_import_runs_created_by"), table_name="account_import_runs")
    op.drop_index(op.f("ix_account_import_runs_workspace_id"), table_name="account_import_runs")
    op.drop_index(op.f("ix_account_import_runs_organization_id"), table_name="account_import_runs")
    op.drop_table("account_import_runs")
