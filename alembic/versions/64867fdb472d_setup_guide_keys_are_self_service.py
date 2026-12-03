"""Record the setup guide's keys as made by their holders, and switch off those left on that should be off.

The first-request setup guide minted its key without ``self_service``, which reads as
"origin not recorded". A demotion to viewer and an account deactivation switch off only the
keys a member made for themselves, so both left the guide's key on. It is one its holder made:
this records that on every key the guide issued, unless an operator made it a service key.

It then switches off keys still on that should not be:

- a guide key carrying a ``disabled_reason``, which an earlier guide switched back on when it
  rotated it. It keeps its reason.
- any key a member made whose holder is a member of the organization but not an active member
  of the workspace, and a guide key whose holder is a viewer of the organization and no member
  of the workspace. An organization owner or admin demoted to member or viewer kept these on in
  the workspaces only that role reached. Switched off with the operator reason a removal records.
- any key a member made in a workspace where they are a viewer while a member of the
  organization, which the same demotion left on.
- a guide key whose holder is a viewer of the organization, or deactivated, as that change
  would have. Every other key a member made was switched off by it.

The last two are switched off with no reason, so a holder promoted or reactivated again may
switch theirs back on.

The rest were switched off when their holder changed, so one still on was switched on again
by an operator, and is left as it is: any key of someone no longer an active member of the
organization (a removal or suspension from it switched off every key they held there, the
guide's too), and any key but the guide's of an organization viewer or a deactivated account.

What cannot be told apart is left off: a member of the organization removed from the workspace
or made a viewer there, whose key an operator then switched on again, is held the same as one
the demotion left on. Each key switched off is logged by id, so an operator can switch on again
any that was meant to stay on.

Revision ID: 64867fdb472d
Revises: d7e2a9c4b6f1
Create Date: 2026-11-26
"""

import logging
import uuid
from collections.abc import Iterable, Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "64867fdb472d"
down_revision: str | Sequence[str] | None = "d7e2a9c4b6f1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_log = logging.getLogger("alembic.runtime.migration")

# The columns this revision reads, as they stand at it. ``Uuid`` so SQLite's CHAR(32)
# and PostgreSQL's native type both come back as ``uuid.UUID``.
_api_keys = sa.table(
    "api_keys",
    sa.column("id", sa.String()),
    sa.column("user_id", sa.String()),
    sa.column("workspace_id", sa.Uuid()),
    sa.column("self_service", sa.Boolean()),
    sa.column("is_service_key", sa.Boolean()),
    sa.column("is_active", sa.Boolean()),
    sa.column("disabled_reason", sa.String()),
)
_activation_state = sa.table("workspace_activation_state", sa.column("api_key_id", sa.String()))
_workspace = sa.table("workspace", sa.column("id", sa.Uuid()), sa.column("organization_id", sa.Uuid()))
_workspace_member = sa.table(
    "workspace_member",
    sa.column("workspace_id", sa.Uuid()),
    sa.column("user_id", sa.Uuid()),
    sa.column("role", sa.String()),
    sa.column("status", sa.String()),
)
_organization_member = sa.table(
    "organization_member",
    sa.column("organization_id", sa.Uuid()),
    sa.column("user_id", sa.Uuid()),
    sa.column("role", sa.String()),
    sa.column("status", sa.String()),
)
_account = sa.table("user", sa.column("id", sa.Uuid()), sa.column("is_active", sa.Boolean()))

_ACTIVE = "active"
_MEMBER = "member"
_VIEWER = "viewer"
_OPERATOR = "operator"
_BATCH = 500


def _holder(user_id: str | None) -> uuid.UUID | None:
    """The account a key is billed to, which for the guide's key is its holder's id as a string."""
    try:
        return uuid.UUID(user_id) if user_id else None
    except ValueError:
        return None


def _batches(values: Sequence[object]) -> Iterable[Sequence[object]]:
    for start in range(0, len(values), _BATCH):
        yield values[start : start + _BATCH]


def _switch_off(bind: sa.Connection, key_ids: list[str], *, reason: str | None, why: str) -> None:
    """Switch these keys off, recording ``reason`` on any that has none, and log which they were."""
    if not key_ids:
        return
    values: dict[str, object] = {"is_active": False}
    if reason is not None:
        values["disabled_reason"] = sa.func.coalesce(_api_keys.c.disabled_reason, reason)
    for batch in _batches(key_ids):
        bind.execute(sa.update(_api_keys).where(_api_keys.c.id.in_(batch)).values(**values))
    _log.warning("Switched off %d setup guide key(s) %s: %s", len(key_ids), why, ", ".join(sorted(key_ids)))


def _active_roles(
    bind: sa.Connection, table: sa.TableClause, scope: str, holders: list[uuid.UUID]
) -> dict[tuple[uuid.UUID, uuid.UUID], str]:
    """The role of each active membership of ``holders``, by (``scope`` id, holder)."""
    roles: dict[tuple[uuid.UUID, uuid.UUID], str] = {}
    for batch in _batches(holders):
        rows = bind.execute(
            sa.select(table.c[scope], table.c.user_id, table.c.role).where(
                table.c.user_id.in_(batch), table.c.status == _ACTIVE
            )
        )
        roles.update({(scope_id, user_id): role for scope_id, user_id, role in rows})
    return roles


def upgrade() -> None:
    bind = op.get_bind()
    issued = sa.select(_activation_state.c.api_key_id).where(_activation_state.c.api_key_id.is_not(None))
    bind.execute(
        sa.update(_api_keys)
        .where(
            _api_keys.c.id.in_(issued),
            _api_keys.c.self_service.is_(None),
            _api_keys.c.is_service_key.is_(False),
        )
        .values(self_service=True)
    )

    on_with_a_reason = list(
        bind.execute(
            sa.select(_api_keys.c.id).where(
                _api_keys.c.id.in_(issued),
                _api_keys.c.is_active.is_(True),
                _api_keys.c.disabled_reason.is_not(None),
            )
        ).scalars()
    )
    _switch_off(bind, on_with_a_reason, reason=None, why="left on with a disabled reason")

    guide_keys = set(bind.execute(issued).scalars())
    still_on = [
        (key_id, key_id in guide_keys, holder, workspace_id, organization_id)
        for key_id, user_id, workspace_id, organization_id in bind.execute(
            sa.select(_api_keys.c.id, _api_keys.c.user_id, _api_keys.c.workspace_id, _workspace.c.organization_id)
            .select_from(_api_keys.join(_workspace, _workspace.c.id == _api_keys.c.workspace_id))
            .where(_api_keys.c.is_active.is_(True), _api_keys.c.self_service.is_(True))
        )
        if (holder := _holder(user_id)) is not None
    ]
    if not still_on:
        return
    holders = sorted({holder for _, _, holder, _, _ in still_on})
    organization_roles = _active_roles(bind, _organization_member, "organization_id", holders)
    workspace_roles = _active_roles(bind, _workspace_member, "workspace_id", holders)
    deactivated: set[uuid.UUID] = set()
    for batch in _batches(holders):
        deactivated.update(
            bind.execute(
                sa.select(_account.c.id).where(_account.c.id.in_(batch), _account.c.is_active.is_(False))
            ).scalars()
        )

    out_of_reach: list[str] = []
    demoted: list[str] = []
    for key_id, guide, holder, workspace_id, organization_id in still_on:
        organization_role = organization_roles.get((organization_id, holder))
        workspace_role = workspace_roles.get((workspace_id, holder))
        if organization_role is None:
            # Removed or suspended from the organization, which switched off every key they held there.
            continue
        if not guide and (organization_role == _VIEWER or holder in deactivated):
            # Made a viewer of the organization or deactivated, which switched off every key they made.
            continue
        if organization_role in (_MEMBER, _VIEWER) and workspace_role is None:
            out_of_reach.append(key_id)
        elif organization_role == _MEMBER and workspace_role == _VIEWER:
            demoted.append(key_id)
        elif guide and (holder in deactivated or organization_role == _VIEWER):
            demoted.append(key_id)
    _switch_off(bind, out_of_reach, reason=_OPERATOR, why="whose holder no longer reaches their workspace")
    _switch_off(bind, demoted, reason=None, why="whose holder may no longer write keys there")


def downgrade() -> None:
    """Nothing to undo: the keys were made by their holders either way, and one switched off stays off."""
