"""Activation is derived, not recorded: the first successful gateway request in the workspace, so
nothing can disagree with the Activity page.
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

ACTIVATION_KEY_NAME = "Setup guide"

# ``absorbed`` is excluded because it marks a failure a routing policy recovered from, not a failed
# request.
_ATTEMPT_STATUSES = ("success", "error")

_NOT_ISSUABLE_DETAIL = (
    "Only an owner or admin of this workspace who is not a viewer of it or of its organization can take its setup key"
)

_KEY_WRITING_WORKSPACE_ROLES = frozenset({"owner", "admin", "member"})

# An operator marking a workspace ``internal``, ``automated``, ``migrated`` or
# ``enterprise_assisted`` says its first request is not a milestone.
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

# Grouped by what an operator would fix: 402 (no pricing, unless the insufficient-funds code) is
# configuration while 403 (budget, allow-list, rate limit) is policy.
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
    """Only a category crosses the wire, never the provider's error prose; 402 is ``funding`` only
    with the insufficient-funds code.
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
    """A Playground message is the demo, not an integration; ``UsageSignalPort`` applies the same
    test in ``services/log_writer``, so change both together.
    """
    return UsageLog.endpoint != PLAYGROUND_USAGE_ENDPOINT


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
    def __init__(self, db: AsyncSession, config: GatewayConfig, key_format: ApiKeyFormatPort):
        self.db = db
        self.config = config
        self.key_format = key_format
        self.organizations = OrganizationService(db, membership_listener=None)

    async def get_status(self, *, user: User, workspace_id: uuid.UUID) -> WorkspaceActivationPublic:
        """Reachable by any member who can see the workspace; ``experience_eligible`` says whether
        they are offered the guide.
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
            # Activated: the latest attempt is not read at all, keeping the steady state at one
            # index seek.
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

    async def issue_api_key(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID,
        growth: GrowthSignalPort | None = None,
        background_tasks: BackgroundTasks | None = None,
    ) -> ActivationApiKeyPublic:
        """A second press rotates the caller's own working key in place, else mints a new one; the
        key is ``self_service``, so demotion switches it off.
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

        # Rows exist before a key is minted so one setup key per manager holds: on PostgreSQL the
        # loser adopts the committed row and rotates its key.
        if state is None:
            state = await self._create_state(workspace.id)
            # The row it adopted may have been dismissed by whoever created it.
            self._require_offerable(workspace=workspace, state=state)
        members = WorkspaceMemberActivationRepository(self.db)
        own = await members.get_for_update(workspace.id, user.id)

        # Owned by the caller's attribution row, not the shared ``default`` user, so requests bill
        # through that member's scoped ceilings.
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
        """The issued key is left alone because it is minted only on a press, and revoking an unused
        one would break the copy, Skip, first-request flow.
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
        # workspace's, so the other order deadlocks.
        await self.organizations.lock_workspace(workspace.id)
        state = await self._state_for_update(workspace.id)
        if state is None:
            state = await self._create_state(workspace.id)
        if state.dismissed_at is None:
            state.dismissed_at = datetime.now(UTC)
        await self.db.commit()

    async def _is_member_not_manager(self, *, user: User, workspace: Workspace) -> bool:
        """The contributor rule is the member key surface's, so an organization viewer holding
        ``member`` in the workspace is not one.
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
            # Its only action would be refused: `_issue_member_key` mints nothing for a revoked
            # identity.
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
        """Held to the member key surface: contributor check under the workspace write lock and
        refusal of a revoked spend identity.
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
        if not self.config.activation_guide:
            return False
        if workspace.activation_classification != _ELIGIBLE_CLASSIFICATION or dismissed:
            return False
        if not await self._may_issue(user=user, workspace=workspace, manages=True):
            return False
        return not await is_attribution_user_revoked(self.db, str(user.id))

    def _require_offerable(self, *, workspace: Workspace, state: _GuideState | None) -> None:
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
        """The hold lets one press at a time decide rotate or mint, or two would each mint a key and
        the loser's would authenticate yet be offered to nobody.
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
        """Through a SAVEPOINT so losing the race rolls back this row alone, not the key rotation
        already staged.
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
        """Identity lock then workspace lock, the order an organization role change takes them; row
        locks hold on PostgreSQL only.
        """
        identity = await self.organizations.users.get_locked(user.id)
        if identity is None or not identity.is_active:
            raise NotAuthorizedError("This account has been deactivated")
        await self.organizations.lock_workspace(workspace.id)
        if not await self._may_issue(user=user, workspace=workspace, manages=manages):
            raise NotAuthorizedError(_NOT_ISSUABLE_DETAIL)

    async def _may_issue(self, *, user: User, workspace: Workspace, manages: bool) -> bool:
        """Minting a key is a key write, so the more restrictive role wins: an organization viewer
        who admins the workspace may not hold a key.
        """
        organization_role = await self.organizations.members.active_role(workspace.organization_id, user.id)
        if organization_role in MANAGEMENT_ROLES:
            return True
        if organization_role != "member":
            return False
        workspace_role = await self.organizations.workspaces.active_role(workspace.id, user.id)
        return workspace_role in (MANAGEMENT_ROLES if manages else _KEY_WRITING_WORKSPACE_ROLES)

    async def _live_spend_identity(self, user: User) -> str:
        """``DELETE /api/v1/users`` soft-deletes a spend identity, which
        ``get_or_create_attribution_user`` would revive, so the row is minted only if absent.
        """
        owner_id = str(user.id)
        await provision_attribution_users(self.db, [owner_id])
        if owner_id not in await lock_live_users(self.db, [owner_id]):
            raise WorkspaceActivationSpendIdentityRevokedError
        return owner_id

    async def _key_for(
        self, key_id: str | None, *, owner_id: str, workspace_id: uuid.UUID, plaintext: str
    ) -> tuple[APIKey, bool]:
        """Rotated in place only while it is the caller's own working key; another person's, a
        retired one and a service key are left alone.
        """
        # Null after someone deleted the key from the Keys page; ``api_key_id`` is ``SET NULL``, so
        # the next press mints a fresh row.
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
            scopes=KeyScopeSet.checked(DEFAULT_KEY_SCOPES, is_service_key=False),
            exclude_from_budget=False,
            # Made by the caller for themselves, which is what a demotion to viewer and a
            # deactivation switch off.
            self_service=True,
            created_at=now,
            expires_at=expires_at,
        )
        self.db.add(record)
        # Written before the state row names it: nothing tells the flush that ``api_key_id`` refers
        # to this row, so it could update that row first.
        await self.db.flush()
        return record, True

    async def _usable_issued_key(self, key_id: str | None, *, user: User) -> ActivationIssuedKeyPublic | None:
        """Offered back only to its holder, who saw its plaintext: a key the workspace's row names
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
        """Only requests this deployment served count: imported usage and Playground requests do
        not; with ``user_id``, only requests billed to that owner.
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
            # Tie-broken on the id so two rows sharing a timestamp name one winner.
            .order_by(UsageLog.timestamp.asc(), UsageLog.id.asc())
            .limit(1)
        )
        return (await self.db.execute(statement)).scalars().first()

    async def _latest_request(self, workspace_id: uuid.UUID, *, user_id: str | None = None) -> UsageLog | None:
        """Scoped like :meth:`_first_successful_request`; the Playground exclusion keeps the last
        attempt from hiding the failing request.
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
    """The caller's own row names the key; the workspace's row names only the last one issued there."""
    if own is not None and own.api_key_id is not None:
        return own.api_key_id
    return workspace_state.api_key_id if workspace_state is not None else None


def _billed_to(user_id: str | None) -> tuple[ColumnElement[bool], ...]:
    return () if user_id is None else (UsageLog.user_id == user_id,)


def _attempt_public(row: UsageLog) -> ActivationAttemptPublic:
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
