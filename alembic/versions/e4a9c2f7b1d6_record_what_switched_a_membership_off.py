"""Record why a membership is out of force, and what granted it.

``suspension_cause`` names why a membership is out of force, from
``invitation_declined``, ``invitation_revoked`` and ``removed_by_admin``, and is
null when nothing has taken it out of force. ``granted_through`` names what granted the membership most
recently and is never null, so a reader of it needs no null case.

Nothing recovers what granted an existing membership, so every row is recorded
as ``unknown``. That is a value a reader can count and exempt, rather than an
absence it has to remember, and it is the value that claims nothing.

The cause of an existing suspension is read from the ``invitation`` table, which
still holds a row per round against the same membership. This is the last
revision that can do so, because the invitation cutover replaces that table with
one that keeps no history.

The five statements that do it are ordered, and each one writes only rows the
statements before it left null, so the first rule that matches a membership is
the one that decides it. The first four read a suspended membership:

1. An acceptance newer than every cancellation proves the holder joined after
   anything that withdrew or refused an offer, so only a removal is left.
   Recorded as ``removed_by_admin``. A refusal and a withdrawal each cancel the
   invitation they act on, and that row is the newest one in existence at the
   time, so neither can hide behind an older acceptance.
2. A cancelled invitation is a withdrawn offer or a refusal, and neither is
   consent. Recorded as ``invitation_revoked``. The two cannot be told apart
   after the fact and both refuse reinstatement, so collapsing them loses
   nothing.
3. An accepted invitation, or no invitation at all, means the holder joined.
   Recorded as ``removed_by_admin``.
4. Anything left holds only pending or expired invitations, so nobody agreed.
   Recorded as ``invitation_revoked``.

The fifth reads a membership with an offer standing:

5. An acceptance proves the holder once held the place, and either no
   cancellation at all or an acceptance newer than every one of them means
   nothing since withdrew or refused it. Recorded as ``removed_by_admin``.

Rule 2 runs before rule 3 on purpose. A membership can hold both an acceptance
and a later cancellation, and reading the acceptance alone would let an admin
overturn a refusal.

The comparison reads ``invitation.created_at``, which is stamped in Python when
a round is issued, and never ``updated_at``, which the database stamps on
update: PostgreSQL gives two updates in one transaction the same
transaction-start value, and SQLite resolves to one second. No two values the
comparison reads are written by one transaction, so it needs no tolerance.

Two cohorts still get a stricter answer here than the running code gives,
because the invitation history cannot separate either one from a cohort that has
to be refused. A membership whose newest cancellation is newer than its newest
acceptance holds a holder who refused that last offer and also one whom an admin
removed and whose later offer was then withdrawn. A membership holding a
cancelled invitation and no accepted one holds a holder who only ever refused and
also one who joined without an invitation, by founding, auto-join, a connection or
a provisioning run, and was removed and then offered the place again. Rule 2
refuses all of both, so a holder who has earned a reinstatement does not get one.

Reading a membership's own creation time against its first invitation's would
separate the second cohort, because every other way of granting a place creates
the membership active and holding no invitation. It is declined because it buys
convenience rather than correctness: an invitation carries an address, so an
admin can offer the place again and reach the holder, and a backfill that runs
once should not carry a tolerance to save one invitation.

Rule 3 is also what recovers a member of an organization that signs in through
its own connection, whose account holds no address. An invitation is addressed,
so no invitation can name such a membership, and rule 3 reads it as the holder's
own act. A rule keyed on the missing address instead would answer the same way
today and the wrong way if an address ever became removable, because a holder
invited and then refused would read as one who had joined.

Rule 5 reads a membership that is out of force with an offer standing. The
column names why for one of those as it does for a suspended one, across any
number of invitations offered meanwhile. Left null, the withdrawal of that
standing offer would write itself as the cause, and an admin would lose a
reinstatement they still hold. An acceptance is the only proof of having held the
place that such a membership can carry, so rule 5 abandons the holder who joined
without an invitation for the reason above, withholds a cause from one whose
newest cancellation outlives its acceptance for the reason rule 2 does, and
withholds one from a first-time invitee because nothing has taken that membership
out of force.

Revision ID: e4a9c2f7b1d6
Revises: d5b8e1f3a7c2
Create Date: 2026-12-09
"""

import logging
from collections.abc import Sequence
from datetime import datetime

import sqlalchemy as sa
from alembic import op

revision: str = "e4a9c2f7b1d6"
down_revision: str | Sequence[str] | None = "d5b8e1f3a7c2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_MEMBERS = "organization_member"
_CAUSE = "suspension_cause"
_GRANTED_THROUGH = "granted_through"
_COLUMN_WIDTH = 32

_UNKNOWN = "unknown"
_INVITED = "invited"
_SUSPENDED = "suspended"
_INVITATION_REVOKED = "invitation_revoked"
_REMOVED_BY_ADMIN = "removed_by_admin"

_log = logging.getLogger("alembic.runtime.migration")

_members = sa.table(
    _MEMBERS,
    sa.column("id", sa.Uuid()),
    sa.column("status", sa.String()),
    sa.column(_CAUSE, sa.String()),
)
_invitations = sa.table(
    "invitation",
    sa.column("organization_member_id", sa.Uuid()),
    sa.column("status", sa.String()),
    sa.column("created_at", sa.DateTime(timezone=True)),
)


def _invitation_with_status(status: str) -> sa.Exists:
    """An invitation of this status issued for the membership under consideration."""
    return sa.exists().where(
        _invitations.c.organization_member_id == _members.c.id,
        _invitations.c.status == status,
    )


def _newest_invitation_issued_at(status: str) -> sa.ScalarSelect[datetime]:
    """When the membership under consideration was last issued an invitation of this status."""
    return (
        sa.select(sa.func.max(_invitations.c.created_at))
        .where(
            _invitations.c.organization_member_id == _members.c.id,
            _invitations.c.status == status,
        )
        .scalar_subquery()
    )


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(_MEMBERS, sa.Column(_CAUSE, sa.String(length=_COLUMN_WIDTH), nullable=True))
    op.add_column(
        _MEMBERS,
        sa.Column(_GRANTED_THROUGH, sa.String(length=_COLUMN_WIDTH), nullable=False, server_default=_UNKNOWN),
    )

    connection = op.get_bind()
    accepted = _invitation_with_status("accepted")
    cancelled = _invitation_with_status("cancelled")
    any_invitation = sa.exists().where(_invitations.c.organization_member_id == _members.c.id)
    suspended = _members.c.status == _SUSPENDED
    invited = _members.c.status == _INVITED
    accepted_last = _newest_invitation_issued_at("accepted") > _newest_invitation_issued_at("cancelled")
    rules = (
        (_REMOVED_BY_ADMIN, sa.and_(suspended, accepted, cancelled, accepted_last)),
        (_INVITATION_REVOKED, sa.and_(suspended, cancelled)),
        (_REMOVED_BY_ADMIN, sa.and_(suspended, sa.or_(accepted, ~any_invitation))),
        (_INVITATION_REVOKED, suspended),
        (_REMOVED_BY_ADMIN, sa.and_(invited, accepted, sa.or_(~cancelled, accepted_last))),
    )
    uncaused = _members.c[_CAUSE].is_(None)
    recorded = {_REMOVED_BY_ADMIN: 0, _INVITATION_REVOKED: 0}
    for cause, matches in rules:
        result = connection.execute(sa.update(_members).where(uncaused, matches).values({_CAUSE: cause}))
        recorded[cause] += result.rowcount

    _log.info(
        "memberships out of force: %d recorded as removed by an admin, %d as an offer withdrawn or refused",
        recorded[_REMOVED_BY_ADMIN],
        recorded[_INVITATION_REVOKED],
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column(_MEMBERS, _GRANTED_THROUGH)
    op.drop_column(_MEMBERS, _CAUSE)
