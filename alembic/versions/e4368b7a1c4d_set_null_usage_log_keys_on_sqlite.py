"""let a key or user go without taking its usage history on SQLite

``5911f4bbf98d`` changed the ``usage_logs`` foreign keys to ``ON DELETE SET
NULL`` so audit history outlives the key or user it names, but it returned
early on SQLite, so a migrated SQLite database still holds plain foreign keys
while the models declare ``ondelete="SET NULL"``. With foreign keys enforced,
deleting a key that has usage rows fails instead of nulling the reference, as
it does on PostgreSQL. This finishes that revision on SQLite: the table is
rebuilt with both keys carrying ``SET NULL``, and PostgreSQL, which is already
correct, is left alone.

``budget_reset_logs.user_id`` drifted the same way in the same skip and is
deliberately not touched here, so this revision stays scoped to the reported
failure; it remains the known deferred drift ``b3f8d1c6a4e7`` recorded.

The rebuild copies ``usage_logs``, so a deployment with a long history pauses
while it runs, the same class of pause as the earlier money-column rebuild.
A deployment that would rather choose that moment should run ``otari migrate``
deliberately instead of relying on ``auto_migrate`` at startup.

Revision ID: e4368b7a1c4d
Revises: b6e1d4f8a2c7
Create Date: 2026-12-29
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "e4368b7a1c4d"
down_revision: str | Sequence[str] | None = "b6e1d4f8a2c7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE = "usage_logs"
_REPLACED = ("api_key_id", "user_id")


def _table_without_replaced_keys() -> sa.Table:
    """``usage_logs`` as it stands, minus the two foreign keys being replaced.

    Reflected rather than spelled out: the table carries no CHECK constraint
    for reflection to lose, and its ``workspace_id`` server default names the
    workspace the deployment was seeded with, which a written-out copy would
    have to guess. The old keys come off the reflected table, or the rebuild
    keeps them beside the new ones and the stricter of the two decides.
    """
    table = sa.Table(_TABLE, sa.MetaData(), autoload_with=op.get_bind())
    for constraint in list(table.constraints):
        if isinstance(constraint, sa.ForeignKeyConstraint) and set(constraint.column_keys) <= set(_REPLACED):
            table.constraints.discard(constraint)
            for element in constraint.elements:
                element.parent.foreign_keys.discard(element)
    return table


def _repoint(ondelete: str | None) -> None:
    with op.batch_alter_table(_TABLE, copy_from=_table_without_replaced_keys()) as batch:
        batch.create_foreign_key("fk_usage_logs_api_key_id", "api_keys", ["api_key_id"], ["id"], ondelete=ondelete)
        batch.create_foreign_key("fk_usage_logs_user_id", "users", ["user_id"], ["user_id"], ondelete=ondelete)


def upgrade() -> None:
    if op.get_bind().dialect.name != "sqlite":
        return
    _repoint("SET NULL")


def downgrade() -> None:
    # Rows whose key or user is already gone keep their NULL reference: both
    # columns are nullable, so restoring the plain keys loses nothing.
    if op.get_bind().dialect.name != "sqlite":
        return
    _repoint(None)
