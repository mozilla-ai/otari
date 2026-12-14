"""Add the policy model access tables.

A rule reserves one resolved offering in a workspace for the routing policies a
grant names. Nothing existing needs a row: without a rule, every offering stays
directly callable, as it was.

Revision ID: e2a4c6e8f0b3
Revises: a7d3f5b9c1e2
Create Date: 2026-12-14
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "e2a4c6e8f0b3"
down_revision: str | Sequence[str] | None = "a7d3f5b9c1e2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_RULES = "policy_model_access_rules"
_GRANTS = "policy_model_access_grants"


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        _RULES,
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("workspace_id", sa.Uuid(), nullable=False),
        sa.Column("selector", sa.String(length=512), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspace.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("workspace_id", "selector", name="uq_policy_model_access_rules_selector"),
    )
    op.create_index(op.f("ix_policy_model_access_rules_workspace_id"), _RULES, ["workspace_id"])
    op.create_table(
        _GRANTS,
        sa.Column("rule_id", sa.Uuid(), nullable=False),
        sa.Column("policy_id", sa.String(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["rule_id"], [f"{_RULES}.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["policy_id"], ["routing_policies.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("rule_id", "policy_id"),
    )
    op.create_index(op.f("ix_policy_model_access_grants_policy_id"), _GRANTS, ["policy_id"])


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f("ix_policy_model_access_grants_policy_id"), table_name=_GRANTS)
    op.drop_table(_GRANTS)
    op.drop_index(op.f("ix_policy_model_access_rules_workspace_id"), table_name=_RULES)
    op.drop_table(_RULES)
