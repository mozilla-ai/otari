"""Clear the rows the old invitation flow left behind.

Inviting an address used to write an identity for it and a membership with
status ``invited``, and the invitation row carried the token. No code reads
those rows now, so an unanswered invitation can never be accepted and the
identity it created belongs to nobody.

The deletions run in order. Every unanswered invitation goes, then every
membership with status ``invited``, then every identity the flow created that
nobody ever used. A ``suspended`` membership is left alone, because it may
belong to a real member.

An identity counts as unused only when deleting it destroys nothing. That is no
row in any table naming it through a cascading foreign key, and no column on the
identity that only a person can set. A table added after this revision does not
exist while this runs, so the list below is complete.

NOTE: The downgrade restores the schema, which this migration does not change,
and not the deleted rows.

Revision ID: d7c4e9a2b613
Revises: a8e4c2b7d1f6
Create Date: 2026-12-16 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "d7c4e9a2b613"
down_revision: str | Sequence[str] | None = "a8e4c2b7d1f6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Every table naming an identity through a cascading foreign key, with the column that names it.
# A row in any of them is destroyed with the identity, which is what makes the identity used.
_OWNED_ROWS: tuple[tuple[str, str], ...] = (
    ("dashboard_sessions", "user_id"),
    ("departed_workspace_member", "user_id"),
    ("mcp_server_requests", "requester_id"),
    ("oauth_app_grants", "user_id"),
    ("oauth_identity_link", "user_id"),
    ("organization_member", "user_id"),
    ("personal_access_token", "user_id"),
    ("playground_comparison", "user_id"),
    ("playground_consent", "user_id"),
    ("playground_conversation", "user_id"),
    ("playground_favorite_model", "user_id"),
    ("webauthn_challenge", "user_id"),
    ("webauthn_credential", "user_id"),
    ("workspace_member", "user_id"),
    ("workspace_member_activation_state", "user_id"),
)

# Columns only a person sets, by signing in, proving an address or accepting the terms.
_USE_MARKS: tuple[str, ...] = (
    "email_proven_at",
    "email_verified_at",
    "hashed_password",
    "last_sign_in_at",
    "oauth_provider",
    "terms_accepted_at",
)

# Unanswered: nobody accepted it and no admin withdrew it.
_UNANSWERED = ("pending", "expired")


def _unused_identities() -> str:
    """The statement that deletes each identity the old flow created and nobody used.

    NOTE: A superuser is never cleared, whatever marks it carries. The membership delete above
    takes away the row that would otherwise own it, and this delete cannot be undone.
    """
    unmarked = " AND ".join(f'"user".{column} IS NULL' for column in _USE_MARKS)
    unowned = " AND ".join(
        f'NOT EXISTS (SELECT 1 FROM "{table}" WHERE "{table}".{column} = "user".id)' for table, column in _OWNED_ROWS
    )
    return f'DELETE FROM "user" WHERE NOT "user".is_superuser AND {unmarked} AND {unowned}'


def upgrade() -> None:
    """Upgrade schema."""
    bind = op.get_bind()
    bind.execute(
        sa.text("DELETE FROM invitation WHERE status IN :statuses").bindparams(
            sa.bindparam("statuses", _UNANSWERED, expanding=True)
        )
    )
    bind.execute(sa.text("DELETE FROM organization_member WHERE status = 'invited'"))
    bind.execute(sa.text(_unused_identities()))


def downgrade() -> None:
    """Downgrade schema."""
