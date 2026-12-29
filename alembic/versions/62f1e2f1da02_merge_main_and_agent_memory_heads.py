"""Rejoin main's migration head and agent memory's into one.

Agent memory's revisions were first authored on a branch off main and rejoined
here. They have since been re-pointed to follow main's head
(``b4d6f8a0c2e3``) directly, so this revision now has one parent and no schema
of its own; it stays so a database stamped at it still resolves.

Revision ID: 62f1e2f1da02
Revises: 69080982e58d
Create Date: 2026-11-26
"""

from collections.abc import Sequence

revision: str = "62f1e2f1da02"
down_revision: str | Sequence[str] | None = "69080982e58d"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Nothing to apply."""


def downgrade() -> None:
    """Nothing to undo."""
