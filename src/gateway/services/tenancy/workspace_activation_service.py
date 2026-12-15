"""The dashboard's first-request setup guide, per workspace.

A workspace that has never served a request is a dashboard full of empty
panels, and the one thing an operator needs from it is a working call. This
service is the state behind the guide that walks them there: whether to offer
it at all, the API key it hands out, what the workspace's traffic says about
the attempt, and the dismissal that retires it.

Ported from the platform's ``WorkspaceActivationService``
(`otari-ai` `backend/app/services/workspace_activation_service.py`), with three
deliberate departures, each of which is a consequence of this edition rather
than a simplification:

- **Activation is derived, not recorded.** The platform stores the attempt
  telemetry in columns because its usage pipeline is asynchronous and crosses
  services, so it has no local row to read. Here the usage row is written by
  this process into this database, so the first successful gateway request in
  the workspace *is* the evidence, queried through the index the migration adds
  for it. Nothing to backfill, and nothing that can disagree with the Activity
  page.
- **Per workspace for its managers.** The platform keys its state on the user,
  because activation there is a person's first request on a hosted account.
  For the people who manage a workspace the guide is about the workspace, so
  dismissing it says "this workspace is set up" for all of them. A member who
  does not manage it is the exception (``WorkspaceMemberActivationState``). The
  key is each person's either way, so it is named on that person's row, a
  manager's too: two managers taking turns each rotate their own.
- **No profile survey, and no analytics.** The platform's success screen
  carries a questionnaire whose answers exist to be mapped onto CRM properties,
  which is permanently hosted-only (otari-ai#1749), and its presentation counter
  feeds a product-analytics funnel this dashboard deliberately does not have.
  Neither crosses.

The guide never invents a credential quietly: a manager's setup key is a
workspace management action, authorized exactly like renaming the workspace,
and a member's is authorized exactly like a key they create for themselves.
Either is an ordinary ``api_keys`` row that shows up on the Keys page under its
own name.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Literal

from fastapi import BackgroundTasks
from pydantic import BaseModel, Field
from sqlalchemy import ColumnElement, delete, false, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.auth.models import hash_key, key_suffix
from gateway.core.config import GatewayConfig
from gateway.core.error_codes import INSUFFICIENT_FUNDS
from gateway.core.sql import dialect_name, utc_iso
from gateway.exceptions.organizations_exceptions import (
    NotAuthorizedError,
    WorkspaceActivationSpendIdentityRevokedError,
    WorkspaceActivationUnavailableError,
    WorkspaceAlreadyActivatedError,
)
from gateway.models.api_keys import APIKey
from gateway.models.money import as_float
from gateway.models.tenancy import (
    MANAGEMENT_ROLES,
    User,
    Workspace,
    WorkspaceActivationState,
    WorkspaceMemberActivationState,
)
from gateway.models.usage import PLAYGROUND_USAGE_ENDPOINT, SERVED_HERE_SLUG, UsageLog
from gateway.ports.api_key_format_port import ApiKeyFormatPort
from gateway.ports.growth_signal_port import GrowthAction, GrowthSignalPort
from gateway.repositories.organizations import WorkspaceMemberActivationRepository
from gateway.repositories.users_repository import (
    is_attribution_user_revoked,
    lock_live_users,
    provision_attribution_users,
)
from gateway.services.api_keys import ApiKeyService, key_refusal
from gateway.services.tenancy import authorization
from gateway.services.tenancy.organization_service import OrganizationService
from gateway.types.key_scope import DEFAULT_KEY_SCOPES, KeyScopeSet

# What the guide calls the key it mints, as the Keys page shows it. One name for
# every deployment, so an operator who finds it there can tell where it came
# from without a lookup.
ACTIVATION_KEY_NAME = "Setup guide"

# ``absorbed`` is excluded on purpose: it marks a failed attempt a routing
# policy recovered from, so the request it belongs to also wrote the
# ``success`` or ``error`` row that says what happened. Counting it would report
# a failure for a request that succeeded on its next candidate.
_ATTEMPT_STATUSES = ("success", "error")

_NOT_ISSUABLE_DETAIL = (
    "Only an owner or admin of this workspace who is not a viewer of it or of its organization can take its setup key"
)

# The workspace roles that may make a key for themselves there, as on the member key surface.
_KEY_WRITING_WORKSPACE_ROLES = frozenset({"owner", "admin", "member"})

# The one classification that is offered the guide. The column is the platform's
# and nothing else in this edition reads it; an operator who marks a workspace
# ``internal``, ``automated``, ``migrated`` or ``enterprise_assisted`` is saying
# its first request is not a milestone worth walking anyone through.
_ELIGIBLE_CLASSIFICATION = "eligible"

ActivationStatus = Literal["waiting", "failed", "activated"]
ActivationAttemptStatus = Literal["success", "failed"]
ActivationErrorCategory = Literal[
    "invalid_request",
    "configuration",
    "funding",
    "policy",
    "upstream",
    "timeout",
    "internal",
]

# The failure the guide reports, from the status that classifies the usage row.
# Grouped by what an operator would go and fix, which is why 402 (no pricing for
# the model, unless it carries the insufficient-funds code) is configuration while
# 403 (a budget, a model allow-list, a rate limit) is policy: different screens.
_ERROR_CATEGORY_BY_STATUS: dict[int, ActivationErrorCategory] = {
    400: "invalid_request",
    402: "configuration",
    403: "policy",
    404: "invalid_request",
    422: "invalid_request",
    429: "policy",
    502: "upstream",
    503: "upstream",
    504: "timeout",
}


def activation_error_category(status_code: int | None, error_code: str | None = None) -> ActivationErrorCategory:
    """Classify a failed request for the guide's failure copy.

    Never the provider's error prose, which is the whole point: the dashboard
    renders its own sentence per category, so a category is all that has to
    cross the wire and nothing upstream chooses what an operator reads.

    A status with no entry falls to ``invalid_request`` for the rest of the 4xx
    range (the caller sent something this gateway refused) and to ``internal``
    otherwise, including a row with no status at all, which is what a stream
    that ended without usage data leaves behind.

    A 402 is ``funding`` when the gateway refused it for insufficient funds, and
    stays ``configuration`` otherwise, which is how an unpriced model and every
    row written before the error code was recorded read.
    """
    if status_code is None:
        return "internal"
    if status_code == 402 and error_code == INSUFFICIENT_FUNDS:
        return "funding"
    mapped = _ERROR_CATEGORY_BY_STATUS.get(status_code)
    if mapped is not None:
        return mapped
    if 400 <= status_code < 500:
        return "invalid_request"
    return "internal"


def _integration_traffic() -> ColumnElement[bool]:
    """Match usage rows made from outside the product.

    The guide closes when a workspace first calls this gateway *from somebody's own
    code*; a message typed into our own Playground is the product being
    demonstrated, not integrated, so closing on one would congratulate somebody for
    something they have not done yet and then never offer the guide again. A
    Playground row carries ``PLAYGROUND_USAGE_ENDPOINT``.

    ``UsageSignalPort`` reports the same test for each row it is told about
    (``_integration_traffic`` in ``services/log_writer``), so change the two together.
    """
    return UsageLog.endpoint != PLAYGROUND_USAGE_ENDPOINT


# Either row the guide keeps: the workspace's, for its managers, or one member's.
type _GuideState = WorkspaceActivationState | WorkspaceMemberActivationState


class ActivationAttemptPublic(BaseModel):
    """One gateway request in this workspace, as the guide reports it."""

    occurred_at: str = Field(description="When the request was recorded, UTC ISO-8601.")
    request_id: str = Field(description="The usage row's id, which the Activity page can be filtered by.")
    status: ActivationAttemptStatus
    provider: str | None = Field(default=None, description="Provider instance that served it, when one did.")
    model: str | None = Field(default=None, description="Model the request named.")
    error_category: ActivationErrorCategory | None = Field(
        default=None,
        description=(
            "What kind of failure this was, for a failed attempt only. The dashboard renders its "
            "own sentence per category; the provider's own error text is never returned here."
        ),
    )
    cost_usd: float | None = None
    latency_ms: int | None = None


class ActivationIssuedKeyPublic(BaseModel):
    """The setup key the guide already issued, identified as the Keys page lists it. Never its plaintext."""

    key_id: str
    key_prefix: str | None
    key_suffix: str | None


class WorkspaceActivationPublic(BaseModel):
    """Where a workspace stands on its first successful request."""

    status: ActivationStatus = Field(
        description=(
            "'activated' once a gateway request in this workspace has succeeded, 'failed' when the "
            "last one failed and none has yet succeeded, 'waiting' when there has been none at all. "
            "For a member who does not manage the workspace, only their own requests count."
        )
    )
    activation_attempt: ActivationAttemptPublic | None = Field(
        default=None,
        description="The first request that succeeded, which is the guide's receipt. Null until one does.",
    )
    latest_attempt: ActivationAttemptPublic | None = Field(
        default=None,
        description="The most recent request, so a failure can be reported while the guide keeps waiting.",
    )
    experience_eligible: bool = Field(
        description=(
            "Whether the dashboard should offer the guide to this caller right now: the deployment "
            "has it enabled, the workspace is classified for it, and the caller may run requests "
            "there. For someone who manages the workspace, nobody dismissed it and no request in the "
            "workspace has succeeded yet; for a member who does not, they have not dismissed it and "
            "no request of their own has succeeded yet."
        )
    )
    dismissed: bool = Field(
        description=(
            "Whether the guide was skipped: for the workspace, or for a member who does not manage it, by that member."
        )
    )
    issued_key: ActivationIssuedKeyPublic | None = Field(
        default=None,
        description=(
            "The setup key the guide already issued, so a reopened guide can offer it instead of "
            "rotating it. Null until one is issued, once it is revoked, deleted or expired, when "
            "the caller is not the one it was issued to, and whenever the guide is not offered to "
            "this caller."
        ),
    )


class ActivationApiKeyPublic(BaseModel):
    """The API key the guide hands out, with its plaintext.

    Returned once, on the press that asked for it, and never stored in
    plaintext, like every other key this gateway mints.
    """

    key: str
    key_id: str
    key_prefix: str | None
    key_suffix: str | None
    key_name: str | None
    expires_at: str | None = Field(
        default=None,
        description=(
            "When the key stops working, in UTC ISO-8601, or null for never. Where the deployment sets "
            "max_api_key_lifetime_days, a new key expires at that limit, the latest it allows."
        ),
    )


class WorkspaceActivationService:
    """State and key issuance for the first-request setup guide."""

    def __init__(self, db: AsyncSession, config: GatewayConfig, key_format: ApiKeyFormatPort):
        self.db = db
        self.config = config
        self.key_format = key_format
        self.organizations = OrganizationService(db, membership_listener=None)

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    async def get_status(self, *, user: User, workspace_id: uuid.UUID) -> WorkspaceActivationPublic:
        """Where the workspace stands, and whether the guide should be offered.

        Reachable by any member who can see the workspace; ``experience_eligible``
        is what says whether they are the one being offered the guide, so a
        viewer gets an honest "not for you" rather than a 403 the dashboard
        would have to interpret.
        """
        workspace = await authorization.resolve_visible_workspace(
            self.db,
            user=user,
            workspace_id=workspace_id,
            organizations=self.organizations,
        )
        if await self._is_member_not_manager(user=user, workspace=workspace):
            return await self._member_status(user=user, workspace=workspace)
        state = await self.db.get(WorkspaceActivationState, workspace.id)
        dismissed = state is not None and state.dismissed_at is not None

        first_success = await self._first_successful_request(workspace.id)
        if first_success is not None:
            # Activated: the receipt is the request that did it, and the latest
            # attempt is not read at all. That keeps the steady state (every
            # dashboard load on an established workspace) at one index seek.
            return WorkspaceActivationPublic(
                status="activated",
                activation_attempt=_attempt_public(first_success),
                experience_eligible=False,
                dismissed=dismissed,
            )

        latest = await self._latest_request(workspace.id)
        eligible = await self._is_eligible(user=user, workspace=workspace, dismissed=dismissed)
        issued_key = None
        if eligible:
            own = await WorkspaceMemberActivationRepository(self.db).get(workspace.id, user.id)
            issued_key = await self._usable_issued_key(_own_key_id(own, state), user=user)
        return WorkspaceActivationPublic(
            status="failed" if latest is not None else "waiting",
            latest_attempt=_attempt_public(latest) if latest is not None else None,
            experience_eligible=eligible,
            dismissed=dismissed,
            issued_key=issued_key,
        )

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    async def issue_api_key(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID,
        growth: GrowthSignalPort | None = None,
        background_tasks: BackgroundTasks | None = None,
    ) -> ActivationApiKeyPublic:
        """Mint the caller's setup key for the workspace, rotating the one the guide already issued them.

        A second press by the same person rotates their working key in place, so it
        leaves one key on the Keys page rather than two. Any other key the guide
        issued is left as it is, and the caller gets a new one: another manager's,
        one switched off or expired, or one an operator made a service key.

        Refuses once the workspace has activated or the guide was dismissed: a
        retired flow does not get to keep handing out credentials, and a stale
        browser tab is the caller most likely to try. Refuses, as the member key
        route does, a caller who is a viewer of the workspace or of its
        organization, and one whose spend identity an operator revoked.

        The key is one its holder made for themselves (``self_service``), so a
        demotion to viewer or a deactivation switches it off as it does every other
        key a member made.

        With ``growth``, a key this call inserted is reported as
        ``API_KEY_CREATED`` once it commits. A rotation creates no key, so it
        reports nothing. A member who does not manage the workspace gets their
        own instead (:meth:`_issue_member_key`).
        """
        workspace = await authorization.resolve_visible_workspace(
            self.db,
            user=user,
            workspace_id=workspace_id,
            organizations=self.organizations,
        )
        if await self._is_member_not_manager(user=user, workspace=workspace):
            return await self._issue_member_key(
                user=user, workspace=workspace, growth=growth, background_tasks=background_tasks
            )
        await authorization.require_workspace_management_access(
            self.db,
            user=user,
            workspace=workspace,
            organizations=self.organizations,
        )
        await self._hold_issuance(user=user, workspace=workspace, manages=True)
        state = await self._state_for_update(workspace.id)
        self._require_offerable(workspace=workspace, state=state)
        if await self._first_successful_request(workspace.id) is not None:
            raise WorkspaceAlreadyActivatedError

        # The rows exist before a key is minted, never after, and that ordering is
        # what makes "one setup key per manager" hold under concurrency. On
        # PostgreSQL two first-time calls start with no row to lock, so the
        # serialization point is the insert: the winner holds the row, the loser
        # blocks on the primary key, adopts the committed row, and finds the key
        # already named on it, so it rotates that one. On SQLite the loser is
        # already held at the lock above and reaches the insert after it.
        if state is None:
            state = await self._create_state(workspace.id)
            # The row it adopted may have been dismissed by whoever created it.
            self._require_offerable(workspace=workspace, state=state)
        # The caller's own row names their key: the workspace's names only the last one issued there.
        members = WorkspaceMemberActivationRepository(self.db)
        own = await members.get_for_update(workspace.id, user.id)

        # The key is owned by the caller's attribution row and not the shared ``default`` user,
        # so its requests bill through that member's scoped ceilings.
        owner_id = await self._live_spend_identity(user)
        if own is None:
            own = await self._create_member_state(members, workspace_id=workspace.id, user_id=user.id)
        plaintext = self.key_format.mint()
        record, inserted = await self._key_for(
            _own_key_id(own, state), owner_id=owner_id, workspace_id=workspace.id, plaintext=plaintext
        )

        now = datetime.now(UTC)
        for row in (state, own):
            if row.first_presented_at is None:
                row.first_presented_at = now
            row.last_presented_at = now
            row.api_key_id = record.id
        await self.db.commit()
        return await self._issued(
            plaintext, record, inserted=inserted, user=user, workspace=workspace, growth=growth, tasks=background_tasks
        )

    async def dismiss(self, *, user: User, workspace_id: uuid.UUID) -> None:
        """Retire the guide for this workspace, or for one member who does not manage it. Permanent, and idempotent.

        The key the guide issued is left as it is. It is minted only on a press,
        so an unused one means "not used *yet*": revoking it would break the
        likeliest sequence in the flow, which is copy the key, Skip, and have the
        first request answer 401. A key's lifecycle belongs to the Keys page.
        """
        workspace = await authorization.resolve_visible_workspace(
            self.db,
            user=user,
            workspace_id=workspace_id,
            organizations=self.organizations,
        )
        if await self._is_member_not_manager(user=user, workspace=workspace):
            await self._dismiss_for_member(user=user, workspace=workspace)
            return
        await authorization.require_workspace_management_access(
            self.db,
            user=user,
            workspace=workspace,
            organizations=self.organizations,
        )
        # Before the state row, the order issuing a key takes them: inserting that row reads the
        # workspace's, so the other order deadlocks against a press holding the workspace.
        await self.organizations.lock_workspace(workspace.id)
        state = await self._state_for_update(workspace.id)
        if state is None:
            state = await self._create_state(workspace.id)
        if state.dismissed_at is None:
            state.dismissed_at = datetime.now(UTC)
        await self.db.commit()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _is_member_not_manager(self, *, user: User, workspace: Workspace) -> bool:
        """Whether the caller may run requests in the workspace without managing it.

        The contributor rule is the member key surface's, so an organization
        viewer holding ``member`` in the workspace is not one.
        """
        if await authorization.has_workspace_management_access(
            self.db, user=user, workspace=workspace, organizations=self.organizations
        ):
            return False
        try:
            await self.organizations.require_workspace_contributor_access(
                user=user, organization_id=workspace.organization_id, workspace_id=workspace.id
            )
        except NotAuthorizedError:
            return False
        return True

    async def _member_status(self, *, user: User, workspace: Workspace) -> WorkspaceActivationPublic:
        """Where a member stands on their own first successful request in the workspace."""
        state = await WorkspaceMemberActivationRepository(self.db).get(workspace.id, user.id)
        dismissed = state is not None and state.dismissed_at is not None
        attribution = str(user.id)

        first_success = await self._first_successful_request(workspace.id, user_id=attribution)
        if first_success is not None:
            return WorkspaceActivationPublic(
                status="activated",
                activation_attempt=_attempt_public(first_success),
                experience_eligible=False,
                dismissed=dismissed,
            )

        latest = await self._latest_request(workspace.id, user_id=attribution)
        eligible = (
            self.config.activation_guide
            and workspace.activation_classification == _ELIGIBLE_CLASSIFICATION
            and not dismissed
            # Its only action would be refused: `_issue_member_key` mints nothing for a revoked identity.
            and not await is_attribution_user_revoked(self.db, attribution)
        )
        issued_key = None
        if eligible:
            workspace_state = await self.db.get(WorkspaceActivationState, workspace.id)
            issued_key = await self._usable_issued_key(_own_key_id(state, workspace_state), user=user)
        return WorkspaceActivationPublic(
            status="failed" if latest is not None else "waiting",
            latest_attempt=_attempt_public(latest) if latest is not None else None,
            experience_eligible=eligible,
            dismissed=dismissed,
            issued_key=issued_key,
        )

    async def _issue_member_key(
        self,
        *,
        user: User,
        workspace: Workspace,
        growth: GrowthSignalPort | None,
        background_tasks: BackgroundTasks | None,
    ) -> ActivationApiKeyPublic:
        """Mint a member's own setup key, rotating the one the guide already issued them.

        Held to what the member key surface holds a key a member creates for
        themselves to: the contributor check under the workspace's write lock, the
        refusal of a revoked spend identity, and a key that inherits its owner's
        model and tool access rather than granting more (no allow-list of its own).
        It is marked ``self_service``, so demoting the member to viewer switches
        it off with their other keys. Its key is reused as a manager's is
        (:meth:`_key_for`).
        """
        await self._hold_issuance(user=user, workspace=workspace, manages=False)
        repository = WorkspaceMemberActivationRepository(self.db)
        state = await repository.get_for_update(workspace.id, user.id)
        self._require_offerable(workspace=workspace, state=state)
        if await self._first_successful_request(workspace.id, user_id=str(user.id)) is not None:
            raise WorkspaceAlreadyActivatedError
        owner_id = await self._live_spend_identity(user)
        if state is None:
            state = await self._create_member_state(repository, workspace_id=workspace.id, user_id=user.id)
            self._require_offerable(workspace=workspace, state=state)

        plaintext = self.key_format.mint()
        workspace_state = await self.db.get(WorkspaceActivationState, workspace.id)
        record, inserted = await self._key_for(
            _own_key_id(state, workspace_state), owner_id=owner_id, workspace_id=workspace.id, plaintext=plaintext
        )

        now = datetime.now(UTC)
        if state.first_presented_at is None:
            state.first_presented_at = now
        state.last_presented_at = now
        state.api_key_id = record.id
        await self.db.commit()
        return await self._issued(
            plaintext, record, inserted=inserted, user=user, workspace=workspace, growth=growth, tasks=background_tasks
        )

    async def _dismiss_for_member(self, *, user: User, workspace: Workspace) -> None:
        """Retire the guide for this member alone."""
        # Before their row, as issuing their key takes them: see :meth:`dismiss`.
        await self.organizations.lock_workspace(workspace.id)
        repository = WorkspaceMemberActivationRepository(self.db)
        state = await repository.get_for_update(workspace.id, user.id)
        if state is None:
            state = await self._create_member_state(repository, workspace_id=workspace.id, user_id=user.id)
        if state.dismissed_at is None:
            state.dismissed_at = datetime.now(UTC)
        await self.db.commit()

    async def _create_member_state(
        self, repository: WorkspaceMemberActivationRepository, *, workspace_id: uuid.UUID, user_id: uuid.UUID
    ) -> WorkspaceMemberActivationState:
        """Insert a member's row, adopting a concurrent creator's, as :meth:`_create_state` does."""
        try:
            async with self.db.begin_nested():
                state = repository.stage(workspace_id, user_id)
        except IntegrityError:
            winner = await repository.get_for_update(workspace_id, user_id)
            if winner is None:
                raise
            return winner
        return state

    async def _issued(
        self,
        plaintext: str,
        record: APIKey,
        *,
        inserted: bool,
        user: User,
        workspace: Workspace,
        growth: GrowthSignalPort | None,
        tasks: BackgroundTasks | None,
    ) -> ActivationApiKeyPublic:
        """Report a key this call inserted once it committed, and return its plaintext once."""
        if inserted and growth is not None and tasks is not None:
            await growth.record_action(
                background_tasks=tasks,
                action=GrowthAction.API_KEY_CREATED,
                user_id=user.id,
                email=user.email,
                organization_id=workspace.organization_id,
                details={"origin": "dashboard"},
            )
        return ActivationApiKeyPublic(
            key=plaintext,
            key_id=record.id,
            key_prefix=record.key_prefix,
            key_suffix=record.key_suffix,
            key_name=record.key_name,
            expires_at=utc_iso(record.expires_at) if record.expires_at else None,
        )

    async def _is_eligible(self, *, user: User, workspace: Workspace, dismissed: bool) -> bool:
        """Whether this caller is being offered the guide for this workspace.

        Callers reach this only on the not-yet-activated path, so activation is
        not re-checked here.
        """
        if not self.config.activation_guide:
            return False
        if workspace.activation_classification != _ELIGIBLE_CLASSIFICATION or dismissed:
            return False
        if not await self._may_issue(user=user, workspace=workspace, manages=True):
            return False
        # Its only action would be refused: no key is issued to a revoked spend identity.
        return not await is_attribution_user_revoked(self.db, str(user.id))

    def _require_offerable(self, *, workspace: Workspace, state: _GuideState | None) -> None:
        """Refuse a write when the guide is not on offer for this workspace."""
        if not self.config.activation_guide:
            raise WorkspaceActivationUnavailableError("The first-request setup guide is disabled on this deployment")
        if workspace.activation_classification != _ELIGIBLE_CLASSIFICATION:
            raise WorkspaceActivationUnavailableError(
                f"This workspace is classified '{workspace.activation_classification}', "
                "which is not offered the first-request setup guide"
            )
        if state is not None and state.dismissed_at is not None:
            raise WorkspaceActivationUnavailableError("The first-request setup guide was dismissed for this workspace")

    async def _state_for_update(self, workspace_id: uuid.UUID) -> WorkspaceActivationState | None:
        """The workspace's row, and a hold on it until the transaction ends.

        The hold is what makes one press at a time decide whether to rotate the key this row names
        or mint one.
        Two deciding together, on a row that names none, each mint a key, and the one the row does
        not end up naming is offered back to nobody and retired by no later press while it still
        authenticates.

        On PostgreSQL the hold is this row's own lock.
        SQLite has no row locks, so it is the engine's one write lock, which every other writer in
        the deployment waits on, and a caller that waits out the driver's busy timeout is refused
        rather than ordered behind the holder.
        """
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(WorkspaceActivationState).where(false()))
        statement = (
            select(WorkspaceActivationState)
            .where(WorkspaceActivationState.workspace_id == workspace_id)
            .with_for_update()
        )
        return (await self.db.execute(statement)).scalar_one_or_none()

    async def _create_state(self, workspace_id: uuid.UUID) -> WorkspaceActivationState:
        """Insert the workspace's row, adopting a concurrent creator's instead of failing.

        Through a SAVEPOINT for the reason ``get_or_create_default_user`` uses
        one: losing the race must roll back this row alone, not the key rotation
        the caller has already staged.
        """
        state = WorkspaceActivationState(workspace_id=workspace_id)
        try:
            async with self.db.begin_nested():
                self.db.add(state)
        except IntegrityError:
            winner = await self._state_for_update(workspace_id)
            if winner is None:
                raise
            return winner
        return state

    async def _hold_issuance(self, *, user: User, workspace: Workspace, manages: bool) -> None:
        """Refuse a key the caller may no longer be issued here, holding the locks that a change to that takes.

        The identity's lock, then the workspace's: the order an organization role
        change or suspension takes them, and each of a deactivation and a workspace
        demotion or removal takes one of them. ``_may_issue`` reads the roles from
        their rows, because an instance this session loaded before the locks may
        predate that change.

        NOTE: Both locks are row locks, so they hold on PostgreSQL alone. There, a
        change that committed while this waited decides it, and one that comes later
        waits for this key and then switches it off. On SQLite neither holds, and a
        deactivation or a demotion that commits between these reads and the write
        below is not seen, so the key is issued from the authority the reads found.
        """
        identity = await self.organizations.users.get_locked(user.id)
        if identity is None or not identity.is_active:
            raise NotAuthorizedError("This account has been deactivated")
        await self.organizations.lock_workspace(workspace.id)
        if not await self._may_issue(user=user, workspace=workspace, manages=manages):
            raise NotAuthorizedError(_NOT_ISSUABLE_DETAIL)

    async def _may_issue(self, *, user: User, workspace: Workspace, manages: bool) -> bool:
        """Whether the caller may take the guide's key here: a viewer of neither the workspace nor its organization.

        Minting a key is a key write, so the rule is the member key route's
        (``require_workspace_contributor_access``, where the more restrictive role
        wins): an organization viewer who is an owner or admin of the workspace
        manages it, and may still not hold a key. With ``manages``, the workspace's
        own key, the caller must also manage the workspace.
        """
        organization_role = await self.organizations.members.active_role(workspace.organization_id, user.id)
        if organization_role in MANAGEMENT_ROLES:
            return True
        if organization_role != "member":
            return False
        workspace_role = await self.organizations.workspaces.active_role(workspace.id, user.id)
        return workspace_role in (MANAGEMENT_ROLES if manages else _KEY_WRITING_WORKSPACE_ROLES)

    async def _live_spend_identity(self, user: User) -> str:
        """The caller's request-plane owner id, locked live until the commit, or refuse a revoked one.

        ``DELETE /api/v1/users`` revokes a spend identity by soft-deleting its row, and
        ``get_or_create_attribution_user`` would revive it, so the row is minted only
        where there is none and never revived. Locked as that route locks it, so a
        revocation committing meanwhile is either seen here or waits for this key and
        then switches it off with the rest.
        """
        owner_id = str(user.id)
        await provision_attribution_users(self.db, [owner_id])
        if owner_id not in await lock_live_users(self.db, [owner_id]):
            raise WorkspaceActivationSpendIdentityRevokedError
        return owner_id

    async def _key_for(
        self, key_id: str | None, *, owner_id: str, workspace_id: uuid.UUID, plaintext: str
    ) -> tuple[APIKey, bool]:
        """The key ``plaintext`` goes on, and whether it is a new row: the caller's own working key, or a new one.

        The key the guide issued the caller (`_own_key_id`) is read again under its
        lock, as an edit on the Keys page reads it, so an operator switching it off
        meanwhile is either seen here or waits and switches off this key. It is
        rotated in place only while it is the caller's own working key. Another
        person's carries what was set on it for them (federation rules, grants, a
        budget exemption); one switched off or expired was retired by its owner, an
        operator or a revocation; a service key is the organization's. Each is left
        as it stands, except that one an earlier guide switched back on despite its
        ``disabled_reason`` is switched off again.

        A new key expires at the deployment's ``max_api_key_lifetime_days`` limit, the
        latest it allows. A rotation changes only the secret, so the key keeps its
        creation and expiry.
        """
        # Null after someone deleted it from the Keys page, which is a legitimate thing to do:
        # ``api_key_id`` is ``SET NULL``, so the next press mints a fresh row.
        record = await self.db.get(APIKey, key_id) if key_id is not None else None
        if record is not None:
            await self.db.refresh(record, with_for_update=True)
            if record.disabled_reason is not None and record.is_active:
                record.is_active = False
            if (
                record.user_id != owner_id
                or record.is_service_key
                or key_refusal(record, datetime.now(UTC)) is not None
            ):
                record = None
        if record is not None:
            record.key_hash = hash_key(plaintext)
            record.key_prefix = self.key_format.fingerprint(plaintext)
            record.key_suffix = key_suffix(plaintext)
            # Issued before the guide recorded it, or not: the caller made it.
            record.self_service = True
            return record, False
        now = datetime.now(UTC)
        expires_at = ApiKeyService.lifetime_limit(self.config, now)
        record = APIKey(
            id=str(uuid.uuid4()),
            workspace_id=workspace_id,
            key_hash=hash_key(plaintext),
            key_prefix=self.key_format.fingerprint(plaintext),
            key_suffix=key_suffix(plaintext),
            key_name=ACTIVATION_KEY_NAME,
            user_id=owner_id,
            # The guide's one job is a first model call.
            scopes=KeyScopeSet.checked(DEFAULT_KEY_SCOPES, is_service_key=False),
            exclude_from_budget=False,
            # Made by the caller for themselves, which is what a demotion to viewer and a
            # deactivation switch off.
            self_service=True,
            created_at=now,
            expires_at=expires_at,
        )
        self.db.add(record)
        # Written before the state row names it: nothing tells the flush that
        # ``api_key_id`` refers to this row, so it could otherwise update that row first.
        await self.db.flush()
        return record, True

    async def _usable_issued_key(self, key_id: str | None, *, user: User) -> ActivationIssuedKeyPublic | None:
        """The key the guide issued the caller (`_own_key_id`), offered back while it still authenticates.

        Only to its holder, who saw its plaintext: a key the workspace's row names
        from before each person's row did may be another manager's.
        """
        record = await self.db.get(APIKey, key_id) if key_id is not None else None
        if record is None or record.user_id != str(user.id):
            return None
        if key_refusal(record, datetime.now(UTC)) is not None:
            return None
        return ActivationIssuedKeyPublic(key_id=record.id, key_prefix=record.key_prefix, key_suffix=record.key_suffix)

    async def _first_successful_request(
        self, workspace_id: uuid.UUID, *, user_id: str | None = None
    ) -> UsageLog | None:
        """The oldest successful gateway request in the workspace, which is the activation.

        Only requests this deployment served count, migrated hosted history
        included. Imported usage (``POST /v1/usage/external-events``) is somebody
        else's traffic recorded here for cost reporting, so a workspace whose only
        rows came from an import has still never called this gateway, and the guide
        would be lying to close.

        Two exclusions, not one, and the second is a different kind of thing.
        Imported usage is traffic this deployment did not serve; a Playground
        request is traffic it served for its own UI. The guide exists to mark the
        moment somebody's own code first reached this gateway, so a message typed
        into the product is the demo rather than the integration, and closing on
        one would retire the guide for a workspace that has not integrated
        anything. See :func:`_integration_traffic`.

        With ``user_id``, only requests billed to that attribution owner count,
        which is a member's own key: spend binds to the key's user, whatever a
        request's ``user`` field says.
        """
        statement = (
            select(UsageLog)
            .where(
                UsageLog.workspace_id == workspace_id,
                UsageLog.source == SERVED_HERE_SLUG,
                _integration_traffic(),
                UsageLog.status == "success",
                *_billed_to(user_id),
            )
            # Tie-broken on the id so two rows sharing a timestamp still name one
            # winner, rather than the receipt changing between two page loads.
            .order_by(UsageLog.timestamp.asc(), UsageLog.id.asc())
            .limit(1)
        )
        return (await self.db.execute(statement)).scalars().first()

    async def _latest_request(self, workspace_id: uuid.UUID, *, user_id: str | None = None) -> UsageLog | None:
        """The most recent gateway request in the workspace, successful or not.

        Scoped the same two ways as :meth:`_first_successful_request`, and the
        Playground exclusion matters here for a second reason: this row is what
        the guide shows as "your last attempt", so a Playground message would
        otherwise report the product talking to itself as the caller's most
        recent try and hide the failing request they are actually debugging.
        """
        statement = (
            select(UsageLog)
            .where(
                UsageLog.workspace_id == workspace_id,
                UsageLog.source == SERVED_HERE_SLUG,
                _integration_traffic(),
                UsageLog.status.in_(_ATTEMPT_STATUSES),
                *_billed_to(user_id),
            )
            .order_by(UsageLog.timestamp.desc(), UsageLog.id.desc())
            .limit(1)
        )
        return (await self.db.execute(statement)).scalars().first()


def _own_key_id(
    own: WorkspaceMemberActivationState | None, workspace_state: WorkspaceActivationState | None
) -> str | None:
    """The id of the key the guide issued the caller in a workspace, as far as its rows say.

    Their own row names it. Before it did, a manager's key was named only on the
    workspace's row, which names the last key issued there: the caller's only if
    they took it last, which `_key_for` and `_usable_issued_key` check.
    """
    if own is not None and own.api_key_id is not None:
        return own.api_key_id
    return workspace_state.api_key_id if workspace_state is not None else None


def _billed_to(user_id: str | None) -> tuple[ColumnElement[bool], ...]:
    """Narrow a usage read to one attribution owner's rows, or leave it workspace-wide."""
    return () if user_id is None else (UsageLog.user_id == user_id,)


def _attempt_public(row: UsageLog) -> ActivationAttemptPublic:
    """Render one usage row as the attempt the guide reports."""
    succeeded = row.status == "success"
    return ActivationAttemptPublic(
        occurred_at=utc_iso(row.timestamp),
        request_id=row.id,
        status="success" if succeeded else "failed",
        provider=row.provider,
        model=row.model,
        error_category=None if succeeded else activation_error_category(row.status_code, row.error_code),
        cost_usd=as_float(row.cost),
        latency_ms=row.latency_ms,
    )
