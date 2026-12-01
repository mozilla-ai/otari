"""Add scoped free-tier credit lots and model rules.

Revision ID: nr_0002_free_tier
Revises: nr_0001_initial
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "nr_0002_free_tier"
down_revision: str | None = "nr_0001_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_MONEY = sa.Numeric(18, 6)


def upgrade() -> None:
    op.add_column("nr_orgs", sa.Column("program", sa.String(length=32), nullable=True))
    op.add_column("nr_orgs", sa.Column("program_enrolled_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("nr_orgs", sa.Column("ever_paid_model_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column(
        "nr_orgs",
        sa.Column("categories_used", sa.String(length=128), server_default=sa.text("'[]'"), nullable=False),
    )
    op.add_column(
        "nr_ledger_entries",
        sa.Column("scope", sa.String(length=64), server_default="general", nullable=False),
    )
    op.add_column(
        "nr_grant_events",
        sa.Column("scope", sa.String(length=64), server_default="general", nullable=False),
    )
    op.add_column("nr_grant_events", sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True))

    op.create_table(
        "nr_credit_lots",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("org_id", sa.Uuid(), nullable=False),
        sa.Column("scope", sa.String(length=64), nullable=False),
        sa.Column("amount", _MONEY, nullable=False),
        sa.Column("remaining", _MONEY, nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("source_ref", sa.String(length=255), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["org_id"], ["nr_orgs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_nr_credit_lots_org_scope_expiry",
        "nr_credit_lots",
        ["org_id", "scope", "expires_at"],
    )
    op.create_index(
        "uq_nr_credit_lots_org_source",
        "nr_credit_lots",
        ["org_id", "source_ref"],
        unique=True,
        sqlite_where=sa.text("source_ref IS NOT NULL"),
        postgresql_where=sa.text("source_ref IS NOT NULL"),
    )

    # The ledger type vocabulary gains "expire" (free-credit write-offs and clawbacks).
    # The check constraint from nr_0001 is replaced in place; batch mode keeps SQLite
    # able to rebuild the table, PostgreSQL gets a direct drop/add.
    with op.batch_alter_table("nr_ledger_entries") as batch_op:
        batch_op.drop_constraint("ck_nr_ledger_type", type_="check")
        batch_op.create_check_constraint(
            "ck_nr_ledger_type",
            "type IN ('grant', 'consume', 'hold', 'release', 'refund', 'expire')",
        )

    op.create_table(
        "nr_model_rules",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("provider", sa.String(length=128), nullable=False),
        sa.Column("model_glob", sa.String(length=255), nullable=False),
        sa.Column("category", sa.String(length=16), nullable=False),
        sa.Column("free_tier_scope", sa.String(length=64), nullable=True),
        sa.CheckConstraint(
            "category IN ('text', 'vision', 'embedding', 'audio', 'other')",
            name="ck_nr_model_rules_category",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("provider", "model_glob", name="uq_nr_model_rules_provider_model"),
    )


def downgrade() -> None:
    with op.batch_alter_table("nr_ledger_entries") as batch_op:
        batch_op.drop_constraint("ck_nr_ledger_type", type_="check")
        batch_op.create_check_constraint(
            "ck_nr_ledger_type",
            "type IN ('grant', 'consume', 'hold', 'release', 'refund')",
        )
    op.drop_table("nr_model_rules")
    op.drop_index("uq_nr_credit_lots_org_source", table_name="nr_credit_lots")
    op.drop_index("ix_nr_credit_lots_org_scope_expiry", table_name="nr_credit_lots")
    op.drop_table("nr_credit_lots")
    op.drop_column("nr_grant_events", "expires_at")
    op.drop_column("nr_grant_events", "scope")
    op.drop_column("nr_ledger_entries", "scope")
    op.drop_column("nr_orgs", "categories_used")
    op.drop_column("nr_orgs", "ever_paid_model_at")
    op.drop_column("nr_orgs", "program_enrolled_at")
    op.drop_column("nr_orgs", "program")
