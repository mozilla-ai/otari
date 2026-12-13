import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from pydantic import BaseModel, Field
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import (
    ApiKeyServiceDep,
    CallerOrganization,
    McpConnectionServiceDep,
    TelemetryStoragePortDep,
    TraceServiceDep,
    get_config,
    get_db,
    require_deployment_operator,
)
from gateway.api.routes._helpers import database_error, erase_user_records
from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS
from gateway.core.surface import Surface
from gateway.models.api_keys import APIKey
from gateway.models.budgets import Budget
from gateway.models.money import as_float
from gateway.models.usage import UsageLog
from gateway.models.users import User
from gateway.repositories.users_repository import (
    UserFilter,
    count_users,
    in_organization,
    lock_live_users,
    page_users,
)
from gateway.services.budgets import budget_window
from gateway.services.model_access import revoke_user_mcp_grants, validate_allowed_models, validate_allowed_tools
from gateway.services.organizations import AccessLists

router = APIRouter(
    prefix="/users",
    tags=["users"],
    dependencies=[Depends(require_deployment_operator)],
)

SURFACE = Surface("users")


class CreateUserRequest(BaseModel):
    """Request model for creating a new user."""

    user_id: str = Field(description="Unique user identifier")
    alias: str | None = Field(default=None, description="Optional admin-facing alias")
    budget_id: str | None = Field(default=None, description="Optional budget ID")
    blocked: bool = Field(default=False, description="Whether user is blocked")
    allowed_models: list[str] | None = Field(
        default=None,
        description="Default model access-list this user's keys inherit; null = unrestricted, [] = deny all",
    )
    allowed_tools: list[str] | None = Field(
        default=None,
        description="Default tool access-list this user's keys inherit, for POST /api/v1/search and /api/v1/fetch: "
        "null = the search tools allowed_models grants, [] = no tool, "
        "or search and fetch tool names ('*' for every tool).",
    )
    metadata: dict[str, Any] = Field(default_factory=dict, description="Optional metadata")


class UserResponse(BaseModel):
    """Response model for user information."""

    user_id: str
    alias: str | None
    spend: float
    reserved: float
    # The other two axes the attached budget can cap, carried for the same reason
    # the ceiling reads carry theirs: a caller refused on a token or request cap
    # has to be able to see the counter that refused them.
    current_tokens: int
    reserved_tokens: int
    current_requests: int
    reserved_requests: int
    budget_id: str | None
    allowed_models: list[str] | None
    allowed_tools: list[str] | None
    budget_started_at: str | None
    next_budget_reset_at: str | None
    blocked: bool
    created_at: str
    updated_at: str
    metadata: dict[str, Any]
    # Set on an end user a service key created: the key's user, and the id the
    # service named it by. Null on every other user.
    parent_user_id: str | None = None
    external_id: str | None = None

    @classmethod
    def from_model(cls, user: User) -> "UserResponse":
        return cls(
            user_id=user.user_id,
            alias=user.alias,
            spend=float(user.spend),
            # In-flight budget held by accepted-but-not-yet-settled requests;
            # the effective committed amount is spend + reserved.
            reserved=float(user.reserved),
            current_tokens=user.current_tokens,
            reserved_tokens=user.reserved_tokens,
            current_requests=user.current_requests,
            reserved_requests=user.reserved_requests,
            budget_id=user.budget_id,
            allowed_models=list(user.allowed_models) if user.allowed_models is not None else None,
            allowed_tools=list(user.allowed_tools) if user.allowed_tools is not None else None,
            budget_started_at=user.budget_started_at.isoformat() if user.budget_started_at else None,
            next_budget_reset_at=user.next_budget_reset_at.isoformat() if user.next_budget_reset_at else None,
            blocked=bool(user.blocked),
            created_at=user.created_at.isoformat(),
            updated_at=user.updated_at.isoformat(),
            metadata=dict(user.metadata_) if user.metadata_ else {},
            parent_user_id=user.parent_user_id,
            external_id=user.external_id,
        )


class UpdateUserRequest(BaseModel):
    """Request model for updating a user."""

    alias: str | None = None
    budget_id: str | None = None
    blocked: bool | None = None
    allowed_models: list[str] | None = None
    allowed_tools: list[str] | None = None
    metadata: dict[str, Any] | None = None


class UsageLogResponse(BaseModel):
    """Response model for usage log."""

    id: str
    user_id: str | None
    api_key_id: str | None
    timestamp: str
    model: str
    provider: str | None
    endpoint: str
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    cost: float | None
    status: str
    error_message: str | None
    latency_ms: int | None
    provider_latency_ms: int | None

    @classmethod
    def from_model(cls, log: UsageLog) -> "UsageLogResponse":
        return cls(
            id=log.id,
            user_id=log.user_id,
            api_key_id=log.api_key_id,
            timestamp=log.timestamp.isoformat(),
            model=log.model,
            provider=log.provider,
            endpoint=log.endpoint,
            prompt_tokens=log.prompt_tokens,
            completion_tokens=log.completion_tokens,
            total_tokens=log.total_tokens,
            cost=as_float(log.cost),
            status=log.status,
            error_message=log.error_message,
            latency_ms=log.latency_ms,
            provider_latency_ms=log.provider_latency_ms,
        )


def _require_assignable_budget(budget: Budget | None, budget_id: str) -> Budget:
    """The budget a gateway user may be capped at, or the not-found an unknown id gets.

    An organization's budget is not one. A ``users`` row is deployment-wide with
    no tenancy column, so pointing one at a tenant's budget lets a tenant admin
    editing their own figure move what a gateway user may spend, and neither side
    can see the coupling: the admin cannot reach this surface, and the operator
    sees no sign the budget they picked is a tenant's. Answered as the 404 this
    route already gives an id naming nothing, because from the deployment
    surface's point of view a tenant's budget is not one it may assign, and
    telling the two apart says nothing useful.
    """
    if budget is None or budget.organization_id is not None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Budget with id '{budget_id}' not found",
        )
    return budget


async def _load_user_in_organization(
    db: AsyncSession,
    user_id: str,
    organization_id: uuid.UUID,
    *,
    include_deleted: bool = False,
) -> User:
    """Load one user the caller's organization can name, or answer 404.

    Scope and existence answer the same 404, for the reason ``keys.py`` gives
    for a workspace: otherwise this router reports which ids another
    organization holds.
    """
    statement = select(User).where(User.user_id == user_id, in_organization(organization_id))
    if not include_deleted:
        statement = statement.where(User.deleted_at.is_(None))
    user = (await db.execute(statement)).scalar_one_or_none()
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User with id '{user_id}' not found",
        )
    return user


@router.post("")
async def create_user(
    request: CreateUserRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    organization_id: CallerOrganization,
    api_keys: ApiKeyServiceDep,
) -> UserResponse:
    """Create a new user."""
    try:
        allowed_models = validate_allowed_models(config, request.allowed_models)
        allowed_tools = validate_allowed_tools(config, request.allowed_tools)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    # The id is looked up in the caller's organization, deleted rows included, so
    # a recreate restores this organization's user or answers the same 404 an
    # unknown id does. Looking it up by primary key alone let an operator acting
    # in one organization revive another's deleted user with its spend zeroed.
    existing = (await db.execute(select(User).where(User.user_id == request.user_id))).scalar_one_or_none()
    if existing is not None:
        existing_user = await _load_user_in_organization(db, request.user_id, organization_id, include_deleted=True)
        if existing_user.deleted_at is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"User with id '{request.user_id}' already exists",
            )
    else:
        existing_user = None

    budget: Budget | None = None
    if request.budget_id:
        budget_result = await db.execute(select(Budget).where(Budget.budget_id == request.budget_id))
        budget = _require_assignable_budget(budget_result.scalar_one_or_none(), request.budget_id)

    if existing_user is not None:
        # The deleted user's keys come back with it, so they are pinned as in
        # update_user, before anything is staged.
        try:
            await api_keys.pin_before_user_grant(
                config,
                existing_user.user_id,
                before=AccessLists(existing_user.allowed_models, existing_user.allowed_tools),
                user_tools=allowed_tools,
            )
        except DATABASE_ERRORS as exc:
            raise database_error("create user", exc) from None
        user = existing_user
        user.deleted_at = None
        # Every axis, or the recreated user inherits a cap the deleted one had
        # already partly spent.
        user.spend = Decimal(0)
        user.current_tokens = 0
        user.current_requests = 0
        user.alias = request.alias
        user.budget_id = request.budget_id
        user.blocked = request.blocked
        user.allowed_models = allowed_models
        user.allowed_tools = allowed_tools
        user.metadata_ = request.metadata
        user.budget_started_at = None
        user.next_budget_reset_at = None
    else:
        user = User(
            user_id=request.user_id,
            alias=request.alias,
            budget_id=request.budget_id,
            blocked=request.blocked,
            allowed_models=allowed_models,
            allowed_tools=allowed_tools,
            metadata_=request.metadata,
        )
        db.add(user)

    if budget is not None:
        now = datetime.now(UTC)
        window = budget_window(now, budget)
        user.budget_started_at, user.next_budget_reset_at = window if window is not None else (now, None)

    try:
        await db.commit()
    except DATABASE_ERRORS as exc:
        await db.rollback()
        raise database_error("create user", exc) from None
    await db.refresh(user)

    return UserResponse.from_model(user)


_PARENT_DESC = "Only the end users of this owner: the user a service key belongs to."
_EXTERNAL_DESC = "Only the end user a service key names with this `user` value."
_BLOCKED_DESC = "Only blocked users (true) or only unblocked ones (false)."
_TOTAL_DESC = "Also count every matching user, in the Otari-Total-Count response header."
TOTAL_COUNT_HEADER = "Otari-Total-Count"


@router.get("")
async def list_users(
    response: Response,
    db: Annotated[AsyncSession, Depends(get_db)],
    organization_id: CallerOrganization,
    skip: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    parent_user_id: Annotated[str | None, Query(description=_PARENT_DESC)] = None,
    external_id: Annotated[str | None, Query(description=_EXTERNAL_DESC)] = None,
    blocked: Annotated[bool | None, Query(description=_BLOCKED_DESC)] = None,
    include_total: Annotated[bool, Query(description=_TOTAL_DESC)] = False,
) -> list[UserResponse]:
    """List the users the caller's organization can name, with pagination.

    ``users`` is deployment-global and has no organization column, so which of
    them this organization can name is derived: a key, usage, or a roster row
    puts one in reach, and one reached from nowhere at all (the shared
    ``default`` owner, or a user just created) is shared rather than hidden.
    See ``repositories.users_repository.in_organization``.

    ``parent_user_id`` with ``external_id`` finds the end user a service key
    created for a ``user`` value, which is how a caller maps its own ids to
    Otari's. ``include_total`` adds an ``Otari-Total-Count`` header counting
    every match, so ``limit=1`` with it counts a service key's end users.
    """
    filters = UserFilter(parent_user_id=parent_user_id, external_id=external_id, blocked=blocked)
    if include_total:
        response.headers[TOTAL_COUNT_HEADER] = str(await count_users(db, organization_id, filters))
    users = await page_users(db, organization_id, filters, skip=skip, limit=limit)
    return [UserResponse.from_model(user) for user in users]


@router.get("/{user_id}")
async def get_user(
    user_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    organization_id: CallerOrganization,
) -> UserResponse:
    """Get details of a user in the caller's organization."""
    user = await _load_user_in_organization(db, user_id, organization_id)

    return UserResponse.from_model(user)


@router.patch("/{user_id}")
async def update_user(
    user_id: str,
    request: UpdateUserRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    organization_id: CallerOrganization,
    api_keys: ApiKeyServiceDep,
) -> UserResponse:
    """Update a user in the caller's organization."""
    user = await _load_user_in_organization(db, user_id, organization_id)

    # Tri-state like the per-key list: omit leaves it unchanged, a supplied null
    # clears to unrestricted, [] denies all, a list restricts. Note this default
    # caps a key only at key-write time; changing it does not retroactively
    # re-validate existing keys (see keys.py, validate-subset-on-write).
    fields = request.model_fields_set
    stored = AccessLists(user.allowed_models, user.allowed_tools)
    try:
        access = await api_keys.check_access_lists(
            config,
            AccessLists(
                request.allowed_models if "allowed_models" in fields else stored.models,
                request.allowed_tools if "allowed_tools" in fields else stored.tools,
            ),
            stored=stored,
            owner_id=None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    budget: Budget | None = None
    if "budget_id" in fields and request.budget_id is not None:
        budget_result = await db.execute(select(Budget).where(Budget.budget_id == request.budget_id))
        budget = _require_assignable_budget(budget_result.scalar_one_or_none(), request.budget_id)

    # Everything that can refuse the request has run, so the user's keys are pinned
    # now, in a save of their own just before the user's. A pin never widens a key:
    # should the user's save then fail, the keys stay pinned to what both lists
    # allow, and sending the request again completes the change.
    try:
        await api_keys.pin_before_user_grant(config, user.user_id, before=stored, user_tools=access.tools)
    except DATABASE_ERRORS as exc:
        raise database_error("update user", exc) from None

    user.allowed_models = access.models
    user.allowed_tools = access.tools
    if request.alias is not None:
        user.alias = request.alias
    # Tri-state like ``allowed_models`` above, keyed on ``model_fields_set``
    # rather than on the value: omitting the field leaves the assignment alone,
    # and an explicit null detaches. Testing ``is not None`` made a budget
    # assignable and never removable, which is the state the budgets page's
    # deselect writes and reported as saved.
    if "budget_id" in fields:
        if budget is None:
            user.budget_id = None
            user.budget_started_at = None
            user.next_budget_reset_at = None
        else:
            user.budget_id = request.budget_id
            now = datetime.now(UTC)
            window = budget_window(now, budget)
            user.budget_started_at, user.next_budget_reset_at = window if window is not None else (now, None)
    if request.blocked is not None:
        user.blocked = request.blocked
    if request.metadata is not None:
        user.metadata_ = request.metadata

    try:
        await db.commit()
    except DATABASE_ERRORS as exc:
        await db.rollback()
        raise database_error("update user", exc) from None
    await db.refresh(user)

    return UserResponse.from_model(user)


@router.delete("/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_user(
    request: Request,
    user_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    storage: TelemetryStoragePortDep,
    traces: TraceServiceDep,
    organization_id: CallerOrganization,
    connections: McpConnectionServiceDep,
) -> None:
    """Delete a user in the caller's organization, and erase their telemetry and agent traces."""
    user = await _load_user_in_organization(db, user_id, organization_id)

    # Explicit erasure, not a database ON DELETE cascade: this endpoint
    # soft-deletes the user (deleted_at), so the users row is never hard-deleted
    # and the telemetry FK's SET NULL never fires here regardless of its setting.
    await erase_user_records(request, storage, traces, user_id)

    # After the erasure, which commits, so the lock is held by the transaction that removes the user's grants and
    # marks them deleted: a grant to this user committing meanwhile waits for it and is then refused.
    if user_id not in await lock_live_users(db, [user_id]):
        # Another delete of this user held the lock first and has already revoked their
        # grants and recorded when they were deleted. Erasure is idempotent and the
        # answer is the same, so the first deletion's time is left as the one that stands.
        return
    await db.execute(
        update(APIKey)
        .where(APIKey.user_id == user_id)
        .values(is_active=False)
        .execution_options(synchronize_session=False)
    )
    await revoke_user_mcp_grants(db, user_id)
    user.deleted_at = datetime.now(UTC)

    try:
        # Its block commits the deletion staged above with the connections it removes, and asks the
        # authorization servers to end them only once that has committed.
        await connections.end_for_deleted_user(user_id)
    except DATABASE_ERRORS as exc:
        raise database_error("delete user", exc) from None


@router.get("/{user_id}/usage")
async def get_user_usage(
    user_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    organization_id: CallerOrganization,
    skip: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
) -> list[UsageLogResponse]:
    """Get usage history for a user in the caller's organization."""
    await _load_user_in_organization(db, user_id, organization_id, include_deleted=True)

    usage_result = await db.execute(
        select(UsageLog)
        .where(UsageLog.user_id == user_id)
        .order_by(UsageLog.timestamp.desc())
        .offset(skip)
        .limit(limit)
    )
    usage_logs = usage_result.scalars().all()

    return [UsageLogResponse.from_model(log) for log in usage_logs]
