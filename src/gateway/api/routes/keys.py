import uuid
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Response, status
from pydantic import BaseModel, Field
from sqlalchemy import ColumnElement, and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from gateway.api.deps import (
    ApiKeyFormatPortDep,
    ApiKeyServiceDep,
    BudgetServiceDep,
    CallerOrganization,
    OrgProviderKeyServiceDep,
    get_config,
    get_db,
    require_deployment_operator,
)
from gateway.api.routes._helpers import KEY_LIFETIME_CAPPED_HEADERS, database_error
from gateway.api.routes.users import TOTAL_COUNT_HEADER
from gateway.auth.models import hash_key, key_suffix
from gateway.core.config import KEY_LIFETIME_CAPPED_HEADER, GatewayConfig
from gateway.core.database import DATABASE_ERRORS
from gateway.core.sql import utc_iso
from gateway.core.surface import Surface
from gateway.models.api_keys import MAX_END_USER_BUDGETS, APIKey, DisabledReason
from gateway.models.tenancy import Workspace
from gateway.models.users import User
from gateway.repositories.users_repository import get_or_create_default_user, owned_by_organization
from gateway.schemas.api_keys import FederationRuleCreate, FederationRulePublic
from gateway.schemas.budgets import EndUserPublic, EndUserPut, EndUserUpdate, KeyEndUsersPublic
from gateway.services.api_keys import (
    ApiKeyService,
    operator_enable_refusal,
    operator_max_end_users,
    operator_set_active,
    refuse_service_key_flag_change,
)
from gateway.services.budgets import BudgetService, check_path_external_id
from gateway.services.model_access import (
    KEY_MODELS_EXCEED_USER_DETAIL,
    KEY_TOOLS_EXCEED_USER_DETAIL,
    is_allowlist_subset,
    tools_within_user,
    validate_allowed_models,
    validate_allowed_tools,
)
from gateway.services.organizations import AccessLists
from gateway.services.workspace_scope import organization_default_workspace_id
from gateway.types.key_scope import DEFAULT_KEY_SCOPES, KeyScope, KeyScopeSet

router = APIRouter(
    prefix="/keys",
    tags=["keys"],
    dependencies=[Depends(require_deployment_operator)],
)

SURFACE = Surface("keys")


async def _load_key_in_organization(
    db: AsyncSession,
    key_id: str,
    organization_id: uuid.UUID,
    *,
    owner_user_id: str | None = None,
    or_organization_service_keys: bool = False,
) -> APIKey:
    """Load a key by id within one organization, or raise 404.

    Joined to the workspace rather than loaded by id alone: a key belongs to
    exactly one workspace and a workspace to exactly one organization, so this is
    what keeps a read, a rotation or a revoke inside the caller's tenant. A key in
    another organization answers the same 404 as one that does not exist, the
    ``resolve_workspace_in_organization`` rule in
    `services/tenancy/authorization.py`: a 403 would confirm the id names a real
    key somewhere.

    ``owner_user_id`` narrows the load to keys billed to that owner, for the
    member-scoped routes in ``organization_keys.py``: somebody else's key in the
    caller's own organization answers the same 404, for the same reason.
    ``or_organization_service_keys`` also admits the organization's own service
    keys, for an owner or admin, who manages them whoever made them.
    """
    statement = (
        select(APIKey)
        .join(Workspace, col(Workspace.id) == col(APIKey.workspace_id))
        .where(
            col(APIKey.id) == key_id,
            col(Workspace.organization_id) == organization_id,
        )
    )
    if owner_user_id is not None:
        owned = col(APIKey.user_id) == owner_user_id
        statement = statement.where(or_(owned, _organization_service_key()) if or_organization_service_keys else owned)
    result = await db.execute(statement)
    key = result.scalar_one_or_none()

    if not key:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"API key with id '{key_id}' not found",
        )

    return key


def _organization_service_key() -> ColumnElement[bool]:
    """The SQL form of :meth:`APIKey.is_organization_service_key`."""
    return and_(col(APIKey.is_service_key).is_(True), col(APIKey.self_service).is_(True))


# The ``scopes`` field's description on every surface that writes a key.
CREATE_SCOPES_DESCRIPTION = (
    "The endpoint groups the key may reach. Omitted, the key gets 'inference:run', 'web:search', 'web:fetch', "
    "'code:execute', 'mcp:read' and 'mcp:execute': it calls models and tools and lists MCP servers, and nothing "
    "else. The end-users scopes are a service key's alone."
)
UPDATE_SCOPES_DESCRIPTION = (
    "The endpoint groups the key may reach, replacing the ones it holds; omitted or null leaves them unchanged. "
    "Takes effect on the key's next request. The end-users scopes are a service key's alone."
)


class CreateKeyRequest(BaseModel):
    """Request model for creating a new API key."""

    key_name: str | None = Field(default=None, description="Optional name for the key")
    user_id: str | None = Field(default=None, description="Optional user ID to associate with this key")
    expires_at: datetime | None = Field(
        default=None,
        description=(
            "Optional expiration timestamp. Where the deployment sets max_api_key_lifetime_days, an expiry "
            "past the key's creation plus that cap is clamped to it, and a key minted without one gets an "
            "expiry at the cap; either answers with the Otari-Key-Lifetime-Capped header. An expiry within "
            "the cap is stored as sent, with no header."
        ),
    )
    allowed_models: list[str] | None = Field(
        default=None,
        description="Model allow-list: null = any model, [] = deny all, or canonical "
        "instance:model entries (with instance:* / instance:prefix* wildcards).",
    )
    allowed_tools: list[str] | None = Field(
        default=None,
        description="Tool allow-list for POST /api/v1/search and /api/v1/fetch: null = inherit the user's, "
        "[] = no tool, or search and fetch tool names ('*' for every tool). A model wildcard never grants a tool.",
    )
    scopes: list[KeyScope] = Field(
        default_factory=lambda: list(DEFAULT_KEY_SCOPES), min_length=1, description=CREATE_SCOPES_DESCRIPTION
    )
    exclude_from_budget: bool = Field(
        default=False,
        description="When true, requests on this key are logged with cost but never reserved, "
        "reconciled into the user's spend, or gated by budget.",
    )
    reject_user_mismatch: bool | None = Field(
        default=None,
        description="Per-key override of the deployment-wide reject_user_mismatch setting: "
        "null (default) inherits it, true always rejects a request naming a different 'user', "
        "false always accepts it. Spend binds to this key's own user either way.",
    )
    capture_agent_telemetry: bool | None = Field(
        default=None,
        description="Per-key override of the deployment-wide capture_agent_telemetry setting: "
        "null (default) inherits it, true always stores this key's coding-agent telemetry, false "
        "always discards it. Covers both behavioral events (tool_result, tool_decision, "
        "user_prompt, api_error) from POST /otlp/v1/logs and outcome-metric data points (lines of code, "
        "commits, pull requests, active time) from POST /otlp/v1/metrics. Usage capture and billing are "
        "unaffected either way.",
    )
    is_service_key: bool = Field(
        default=False,
        description="When true, a request may name an end user in its 'user' field. Each end user is "
        "created on first use, owned by this key's user, and billed to its own budget, while this key's "
        "own ceiling caps all of them together.",
    )
    end_user_budget_id: str | None = Field(
        default=None,
        description="Budget each end user this key creates is capped at, unless the request names another "
        "with Otari-End-User-Budget. Null leaves end users capped only by this key's own ceiling.",
    )
    end_user_budget_ids: list[str] | None = Field(
        default=None,
        max_length=MAX_END_USER_BUDGETS,
        description="Budgets a request may start a new end user on by naming one in Otari-End-User-Budget. "
        "Null allows end_user_budget_id alone. When both are set, end_user_budget_id must be on the list.",
    )
    max_end_users: int | None = Field(
        default=None,
        ge=0,
        description="Most live end users this key may have on the budgets it assigns (all of its owner's end users "
        "when it assigns none). A request that would create one more is refused with 403 and "
        "end_user_limit_reached; deleting end users frees room. Null is no cap.",
    )
    workspace_id: uuid.UUID | None = Field(
        default=None,
        description="Workspace this key belongs to, which must be one in the caller's "
        "organization. Omitted means that organization's default workspace. A key belongs "
        "to exactly one workspace: requests on it are scoped and billed there, so the "
        "workspace is read off the key rather than off a request header.",
    )
    metadata: dict[str, Any] = Field(default_factory=dict, description="Optional metadata")


class CreateKeyResponse(BaseModel):
    """Response model for creating a new API key."""

    id: str
    key: str
    # Leading and trailing characters of the key, echoed so the client can key its
    # show-once reveal to the same fingerprint the list will display afterward.
    key_prefix: str | None
    key_suffix: str | None
    key_name: str | None
    user_id: str | None
    created_at: str
    expires_at: str | None
    is_active: bool
    allowed_models: list[str] | None
    allowed_tools: list[str] | None
    scopes: list[KeyScope]
    exclude_from_budget: bool
    reject_user_mismatch: bool | None
    capture_agent_telemetry: bool | None
    is_service_key: bool
    is_organization_service_key: bool = False
    end_user_budget_id: str | None
    end_user_budget_ids: list[str]
    max_end_users: int | None
    metadata: dict[str, Any]


class KeyInfo(BaseModel):
    """Response model for key information."""

    id: str
    # Display-only fingerprint (leading and trailing characters of the plaintext
    # key). Either is null for keys minted before that half was recorded, and neither
    # can be back-filled; the full key is never returned.
    key_prefix: str | None
    key_suffix: str | None
    key_name: str | None
    user_id: str | None
    created_at: str
    last_used_at: str | None
    expires_at: str | None
    is_active: bool
    # The reason the owner cannot enable this key. Null for every other key,
    # including one the owner disabled.
    disabled_reason: DisabledReason | None
    # Whether an operator can enable this key, which some reasons also block.
    # True wherever there is no reason, since nothing then blocks enabling it.
    operator_can_enable: bool
    allowed_models: list[str] | None
    allowed_tools: list[str] | None
    # The endpoint groups the key may reach (``types/key_scope.py``).
    scopes: list[KeyScope]
    exclude_from_budget: bool
    reject_user_mismatch: bool | None
    capture_agent_telemetry: bool | None
    is_service_key: bool
    # A service key an organization made for itself, whose end users go on that
    # organization's budgets; an operator's service key uses the deployment's.
    is_organization_service_key: bool = False
    end_user_budget_id: str | None
    # The budgets a request may start an end user on: the key's list, or its default alone.
    end_user_budget_ids: list[str]
    max_end_users: int | None = None
    workspace_id: uuid.UUID
    # Set while config.yml declares this key: a start writes the declared secret
    # and settings back when the key's entry changed, so a change made here lasts
    # until config.yml changes the entry.
    config_name: str | None = None
    metadata: dict[str, Any]

    @classmethod
    def from_model(cls, key: APIKey) -> "KeyInfo":
        return cls(
            id=str(key.id),
            workspace_id=key.workspace_id,
            key_prefix=str(key.key_prefix) if key.key_prefix else None,
            key_suffix=str(key.key_suffix) if key.key_suffix else None,
            key_name=str(key.key_name) if key.key_name else None,
            user_id=str(key.user_id) if key.user_id else None,
            created_at=utc_iso(key.created_at),
            last_used_at=utc_iso(key.last_used_at) if key.last_used_at else None,
            expires_at=utc_iso(key.expires_at) if key.expires_at else None,
            is_active=bool(key.is_active),
            disabled_reason=key.disabled_reason,
            operator_can_enable=operator_enable_refusal(key) is None,
            allowed_models=list(key.allowed_models) if key.allowed_models is not None else None,
            allowed_tools=list(key.allowed_tools) if key.allowed_tools is not None else None,
            scopes=list(key.scopes),
            exclude_from_budget=bool(key.exclude_from_budget),
            reject_user_mismatch=None if key.reject_user_mismatch is None else bool(key.reject_user_mismatch),
            capture_agent_telemetry=(
                None if key.capture_agent_telemetry is None else bool(key.capture_agent_telemetry)
            ),
            is_service_key=bool(key.is_service_key),
            is_organization_service_key=key.is_organization_service_key(),
            end_user_budget_id=key.end_user_budget_id,
            end_user_budget_ids=key.assignable_end_user_budgets(),
            max_end_users=key.max_end_users,
            config_name=key.config_name,
            metadata=dict(key.metadata_) if key.metadata_ else {},
        )


class UpdateKeyRequest(BaseModel):
    """Request model for updating a key."""

    key_name: str | None = None
    is_active: bool | None = None
    expires_at: datetime | None = Field(
        default=None,
        description=(
            "New expiration timestamp, or null to clear it. Where the deployment sets "
            "max_api_key_lifetime_days, a change that lets the key live longer (a later expiry, or null "
            "on a key that has one) reaches at most the key's creation plus that cap: past it, the change "
            "is clamped to it and answers with the Otari-Key-Lifetime-Capped header, or 409 on a key older "
            "than the cap. Any other expiry is stored as sent, with no header."
        ),
    )
    exclude_from_budget: bool | None = None
    # Tri-state via model_fields_set, like allowed_models below: absent =
    # unchanged, null = clear to inheriting the deployment setting, true/false =
    # pin this key strict/lenient.
    reject_user_mismatch: bool | None = None
    # Tri-state via model_fields_set, same idiom: absent = unchanged, null =
    # clear to inheriting the deployment setting, true/false = pin this key's
    # behavioral-capture on/off.
    capture_agent_telemetry: bool | None = None
    # Tri-state via model_fields_set: absent = unchanged, null = clear to
    # unrestricted, [] = deny all, list = restrict. A plain default cannot tell
    # "absent" from "explicit null", so the handler checks model_fields_set.
    allowed_models: list[str] | None = None
    # Tri-state the same way: null = inherit the user's search tool access.
    allowed_tools: list[str] | None = None
    # Not nullable on the key, so absent and null both leave it unchanged.
    scopes: list[KeyScope] | None = Field(default=None, min_length=1, description=UPDATE_SCOPES_DESCRIPTION)
    is_service_key: bool | None = None
    # Tri-state via model_fields_set: absent = unchanged, null = end users this
    # key creates from now on are uncapped. End users already created keep theirs.
    end_user_budget_id: str | None = None
    # Tri-state via model_fields_set: absent = unchanged, null = the default alone.
    end_user_budget_ids: list[str] | None = Field(default=None, max_length=MAX_END_USER_BUDGETS)
    # Tri-state via model_fields_set: absent = unchanged, null = no cap.
    max_end_users: int | None = Field(default=None, ge=0)
    metadata: dict[str, Any] | None = None


@router.post("", responses={200: {"headers": KEY_LIFETIME_CAPPED_HEADERS}})
async def create_key(
    request: CreateKeyRequest,
    response: Response,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    organization_id: CallerOrganization,
    key_format: ApiKeyFormatPortDep,
    budgets: BudgetServiceDep,
    org_provider_keys: OrgProviderKeyServiceDep,
) -> CreateKeyResponse:
    """Create a new API key in the caller's organization.

    Requires master key authentication.

    If user_id is provided, the key will be associated with that user (creates user if it doesn't exist).
    If user_id is not provided, the key is associated with the shared "default" user, which is created
    on first use. Keys without an explicit owner therefore share one identity, and so share budget,
    usage, and files.

    Where the deployment sets ``max_api_key_lifetime_days``, an expiry past the key's creation
    plus that cap is clamped to it, a mint naming none gets one at the cap, and either answers
    with ``Otari-Key-Lifetime-Capped``. An expiry within the cap is stored as sent, with no header.

    ``workspace_id`` names a workspace in the caller's organization, and omitting
    it mints into that organization's default workspace. A key resolves that
    organization's provider credentials and bills there, so minting into another
    organization's workspace would spend its budget on its credentials.
    """
    key_slugs = await org_provider_keys.slug_providers(organization_id)
    try:
        allowed_models = validate_allowed_models(
            config, request.allowed_models, organization_id=organization_id, key_slugs=key_slugs
        )
        allowed_tools = validate_allowed_tools(config, request.allowed_tools)
        scopes = KeyScopeSet.checked(request.scopes, is_service_key=request.is_service_key)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    # Before anything is staged: the check runs in a Unit of Work block, and the
    # block's commit would store whatever this route had added by then.
    end_user_budget_ids = await budgets.check_end_user_budgets(
        request.end_user_budget_ids, request.end_user_budget_id, check_default=True
    )

    api_key = key_format.mint()
    key_hash = hash_key(api_key)
    key_id = uuid.uuid4()

    if request.user_id:
        result = await db.execute(select(User).where(User.user_id == request.user_id))
        user = result.scalar_one_or_none()
        if not user:
            user = User(
                user_id=request.user_id,
                alias=f"User {request.user_id}",
            )
            db.add(user)
        elif not await owned_by_organization(db, user.user_id, organization_id):
            # An owner this organization cannot name, which is another
            # organization's person: the same 404 an unknown id would get, so the
            # refusal reports no more than the read on ``/users`` does. Minting
            # here would bill this organization's traffic to their ledger and
            # their budget (otari-ai#2108).
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"User with id '{request.user_id}' not found",
            )
        elif user.deleted_at is not None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"User '{request.user_id}' has been deleted. Recreate via POST /api/v1/users first.",
            )
        user_id = request.user_id
    else:
        # No owner given: attach to the shared "default" user rather than minting a
        # throwaway per-key user, so the key still has a real, visible, budgetable
        # owner and nothing is untracked.
        user = await get_or_create_default_user(db)
        user_id = user.user_id

    # A key must not grant more than its user's default (a freshly created user
    # has no default, so this only bites when attaching to a restricted user).
    # A catalog ID stands for the offerings that default covers.
    if user.allowed_models is not None:
        try:
            allowed_models = validate_allowed_models(
                config,
                request.allowed_models,
                organization_id=organization_id,
                within=user.allowed_models,
                key_slugs=key_slugs,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if not is_allowlist_subset(allowed_models, user.allowed_models, tool_keys=config.legacy_search_tool_keys()):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=KEY_MODELS_EXCEED_USER_DETAIL)
    if not tools_within_user(config, allowed_tools, user_tools=user.allowed_tools, user_models=user.allowed_models):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=KEY_TOOLS_EXCEED_USER_DETAIL)

    # Checked rather than left to the foreign key: an id naming no workspace is
    # a bad request, and letting it reach the constraint answered 500 "Database
    # error" for a value the caller supplied and can fix. Checked for ownership
    # and not only existence, and answering the same 404 either way, so a caller
    # cannot use this route to discover another organization's workspace ids.
    if request.workspace_id is not None:
        named = await db.execute(
            select(col(Workspace.id)).where(
                col(Workspace.id) == request.workspace_id,
                col(Workspace.organization_id) == organization_id,
            )
        )
        if named.scalar_one_or_none() is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Workspace '{request.workspace_id}' not found",
            )
        workspace_id = request.workspace_id
    else:
        resolved = await organization_default_workspace_id(db, organization_id)
        if resolved is None:
            # Not reachable through any path that creates an organization here,
            # each of which provisions a workspace; refused rather than
            # provisioned so a mint never creates a workspace inside a tenant.
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This organization has no workspace to hold a key; create one first.",
            )
        workspace_id = resolved

    # The deployment's lifetime cap, if set, binds what is stored: a mint past it, or naming
    # no expiry, is clamped before insert, and the answer then says so in
    # ``Otari-Key-Lifetime-Capped``.
    created_at = datetime.now(UTC)
    expires_at, capped_to = ApiKeyService.cap_key_expiry(
        config, request.expires_at, created_at=created_at, now=created_at
    )
    if capped_to is not None:
        response.headers[KEY_LIFETIME_CAPPED_HEADER] = utc_iso(capped_to)

    db_key = APIKey(
        id=str(key_id),
        workspace_id=workspace_id,
        key_hash=key_hash,
        key_prefix=key_format.fingerprint(api_key),
        key_suffix=key_suffix(api_key),
        key_name=request.key_name,
        user_id=user_id,
        created_at=created_at,
        expires_at=expires_at,
        allowed_models=allowed_models,
        allowed_tools=allowed_tools,
        scopes=scopes,
        exclude_from_budget=request.exclude_from_budget,
        reject_user_mismatch=request.reject_user_mismatch,
        capture_agent_telemetry=request.capture_agent_telemetry,
        is_service_key=request.is_service_key,
        self_service=False,
        end_user_budget_id=request.end_user_budget_id,
        end_user_budget_ids=end_user_budget_ids,
        max_end_users=request.max_end_users,
        metadata_=request.metadata,
    )

    db.add(db_key)
    try:
        await db.commit()
    except DATABASE_ERRORS as exc:
        await db.rollback()
        raise database_error("create key", exc) from None
    await db.refresh(db_key)

    key_info = KeyInfo.from_model(db_key)
    return CreateKeyResponse(
        **key_info.model_dump(exclude={"last_used_at"}),
        key=api_key,
    )


@router.get("")
async def list_keys(
    db: Annotated[AsyncSession, Depends(get_db)],
    organization_id: CallerOrganization,
    skip: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    workspace_id: Annotated[uuid.UUID | None, Query(description="Only keys in this workspace.")] = None,
) -> list[KeyInfo]:
    """List the API keys in the caller's organization.

    Requires master key authentication. An unset ``workspace_id`` lists every key
    in that organization; naming a workspace in another one lists nothing rather
    than refusing, so the filter reports no more than the unfiltered read does.
    """
    statement = (
        select(APIKey)
        .join(Workspace, col(Workspace.id) == col(APIKey.workspace_id))
        .where(col(Workspace.organization_id) == organization_id)
    )
    if workspace_id is not None:
        statement = statement.where(col(APIKey.workspace_id) == workspace_id)
    result = await db.execute(statement.offset(skip).limit(limit))
    keys = result.scalars().all()

    return [KeyInfo.from_model(key) for key in keys]


@router.get("/{key_id}")
async def get_key(
    key_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    organization_id: CallerOrganization,
) -> KeyInfo:
    """Get details of a specific API key in the caller's organization.

    Requires master key authentication.
    """
    key = await _load_key_in_organization(db, key_id, organization_id)

    return KeyInfo.from_model(key)


@router.patch("/{key_id}", responses={200: {"headers": KEY_LIFETIME_CAPPED_HEADERS}})
async def update_key(
    key_id: str,
    request: UpdateKeyRequest,
    response: Response,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    organization_id: CallerOrganization,
    budgets: BudgetServiceDep,
    api_keys: ApiKeyServiceDep,
    org_provider_keys: OrgProviderKeyServiceDep,
) -> KeyInfo:
    """Update an API key in the caller's organization.

    Requires master key authentication. An ``expires_at`` that lets the key live longer is
    capped by the deployment's ``max_api_key_lifetime_days``, measured from the key's
    creation: a capped change answers with ``Otari-Key-Lifetime-Capped``, and one on a key
    older than the cap with 409.
    """
    key = await _load_key_in_organization(db, key_id, organization_id)
    refuse_service_key_flag_change(key, request.is_service_key)
    max_end_users = (
        operator_max_end_users(key, request.max_end_users) if "max_end_users" in request.model_fields_set else None
    )
    # Before the key is changed, for the reason create_key gives. The pair is
    # checked as the key will hold it, so a field left out keeps its stored value.
    fields = request.model_fields_set
    end_user_budget_ids = await budgets.check_end_user_budgets(
        request.end_user_budget_ids if "end_user_budget_ids" in fields else key.end_user_budget_ids,
        request.end_user_budget_id if "end_user_budget_id" in fields else key.end_user_budget_id,
        check_default="end_user_budget_id" in fields,
        check_list="end_user_budget_ids" in fields,
        organization_id=organization_id if key.is_organization_service_key() else None,
    )

    # The access lists the same way. A supplied null clears (models: unrestricted;
    # tools: inherit the user's); [] denies all; a list restricts.
    stored = AccessLists(key.allowed_models, key.allowed_tools)
    try:
        access = await api_keys.check_access_lists(
            config,
            AccessLists(
                request.allowed_models if "allowed_models" in fields else stored.models,
                request.allowed_tools if "allowed_tools" in fields else stored.tools,
            ),
            stored=stored,
            owner_id=key.user_id,
            organization_id=organization_id,
            key_slugs=await org_provider_keys.slug_providers(organization_id),
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    try:
        scopes = key.scopes.updated(
            request.scopes,
            was_service_key=key.is_service_key,
            is_service_key=key.is_service_key if request.is_service_key is None else request.is_service_key,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    # A plain key names no end user, so its user's end users would be billed to that user instead.
    if request.is_service_key is False:
        await budgets.refuse_demotion_with_live_end_users(key)

    # Tri-state via model_fields_set, like the lists above: both columns
    # are nullable and the dashboard's edit form sends null to clear them
    # ("Blank clears the expiry"), which an ``is not None`` guard silently
    # dropped. ``is_active`` and ``exclude_from_budget`` are not nullable, so
    # ``is not None`` is the whole distinction there.
    if "key_name" in request.model_fields_set:
        key.key_name = request.key_name
    if request.is_active is not None:
        operator_set_active(key, request.is_active)
    if "expires_at" in request.model_fields_set:
        key.expires_at, capped_to = ApiKeyService.cap_expiry_update(
            config, key, request.expires_at, now=datetime.now(UTC)
        )
        if capped_to is not None:
            response.headers[KEY_LIFETIME_CAPPED_HEADER] = utc_iso(capped_to)
    if request.exclude_from_budget is not None:
        key.exclude_from_budget = request.exclude_from_budget
    if "reject_user_mismatch" in request.model_fields_set:
        key.reject_user_mismatch = request.reject_user_mismatch
    if "capture_agent_telemetry" in request.model_fields_set:
        key.capture_agent_telemetry = request.capture_agent_telemetry
    key.allowed_models = access.models
    key.allowed_tools = access.tools
    key.scopes = scopes
    if request.is_service_key is not None:
        key.is_service_key = request.is_service_key
    if "end_user_budget_id" in request.model_fields_set:
        key.end_user_budget_id = request.end_user_budget_id
    if "end_user_budget_ids" in request.model_fields_set:
        key.end_user_budget_ids = end_user_budget_ids
    if "max_end_users" in request.model_fields_set:
        key.max_end_users = max_end_users
    if request.metadata is not None:
        key.metadata_ = request.metadata

    try:
        await db.commit()
    except DATABASE_ERRORS as exc:
        await db.rollback()
        raise database_error("update key", exc) from None
    await db.refresh(key)

    return KeyInfo.from_model(key)


@router.post("/{key_id}/rotate")
async def rotate_key(
    key_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    organization_id: CallerOrganization,
    key_format: ApiKeyFormatPortDep,
) -> CreateKeyResponse:
    """Rotate an API key's secret in place, within the caller's organization.

    Requires master key authentication.

    Generates a new secret for the same key row (id, user, name, expiry, and
    metadata are preserved) and returns the new raw key once, using the same
    response shape as key creation. The previous secret stops authenticating
    immediately; there is no grace window.
    """
    key = await _load_key_in_organization(db, key_id, organization_id)

    new_api_key = key_format.mint()
    key.key_hash = hash_key(new_api_key)
    key.key_prefix = key_format.fingerprint(new_api_key)
    key.key_suffix = key_suffix(new_api_key)
    key.last_used_at = None

    try:
        await db.commit()
    except DATABASE_ERRORS as exc:
        await db.rollback()
        raise database_error("rotate key", exc) from None
    await db.refresh(key)

    key_info = KeyInfo.from_model(key)
    return CreateKeyResponse(
        **key_info.model_dump(exclude={"last_used_at"}),
        key=new_api_key,
    )


@router.delete("/{key_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_key(
    key_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    organization_id: CallerOrganization,
) -> None:
    """Delete (revoke) an API key in the caller's organization.

    Requires master key authentication.
    """
    key = await _load_key_in_organization(db, key_id, organization_id)

    await db.delete(key)
    try:
        await db.commit()
    except DATABASE_ERRORS as exc:
        await db.rollback()
        raise database_error("delete key", exc) from None


@router.post("/{key_id}/federation-rules", status_code=status.HTTP_201_CREATED)
async def create_federation_rule(
    key_id: str,
    request: FederationRuleCreate,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    organization_id: CallerOrganization,
    api_keys: ApiKeyServiceDep,
) -> FederationRulePublic:
    """Let an OpenID Connect identity token authenticate as this key, in place of its secret.

    The issuer must be one of the deployment's ``federation_issuers``, else 400. A token authenticates when it is
    signed by that issuer, its ``aud`` contains ``audience``, and it carries the rule's ``subject`` and verified
    ``email``, whichever the rule sets. A rule naming the identity of an existing rule answers 409: the same issuer,
    audience, subject and email on this key, or on another key the same issuer and audience with a subject or email
    in common and no contradicting value.
    """
    key = await _load_key_in_organization(db, key_id, organization_id)
    allowed = [entry.issuer for entry in config.federation_issuers]
    return await api_keys.add_federation_rule(key.id, request, allowed_issuers=allowed)


@router.get("/{key_id}/federation-rules")
async def list_federation_rules(
    key_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    organization_id: CallerOrganization,
    api_keys: ApiKeyServiceDep,
) -> list[FederationRulePublic]:
    """List the identities that may authenticate as this key, oldest first."""
    key = await _load_key_in_organization(db, key_id, organization_id)
    return await api_keys.list_federation_rules(key.id)


@router.delete("/{key_id}/federation-rules/{rule_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_federation_rule(
    key_id: str,
    rule_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    organization_id: CallerOrganization,
    api_keys: ApiKeyServiceDep,
) -> Response:
    """Remove a federation rule. Tokens it matched stop authenticating with the next request."""
    key = await _load_key_in_organization(db, key_id, organization_id)
    await api_keys.delete_federation_rule(key.id, rule_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


ExternalId = Annotated[str, Path(description="The id the service names the end user by in a request's user field")]
ExternalIdParam = Annotated[
    str,
    Query(
        min_length=1,
        description="The id the service names the end user by in a request's user field, any id, '/' included",
    ),
]

# An end user is named in the path, or by the ``external_id`` query parameter on
# ``/{key_id}/end-users`` itself, which names any id intact, one with '/' included
# (see ``routes/end_users.py``). No ``{external_id:path}`` route matches that path.


@router.get("/{key_id}/end-users")
async def list_end_users(
    key_id: str,
    response: Response,
    db: Annotated[AsyncSession, Depends(get_db)],
    organization_id: CallerOrganization,
    budgets: BudgetServiceDep,
    skip: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    budget_id: Annotated[str | None, Query(description="Only end users on this budget.")] = None,
    blocked: Annotated[bool | None, Query(description="Only end users that are, or are not, blocked.")] = None,
    external_id: Annotated[
        str | None, Query(description="Only the end user the service names with this `user` value: zero or one.")
    ] = None,
    include_total: Annotated[
        bool, Query(description="Also count every matching end user, in the Otari-Total-Count response header.")
    ] = False,
) -> list[EndUserPublic]:
    """List the end users of a service key, oldest first.

    End users belong to the key's user, so every service key of one user lists the same end users. A deleted end
    user is not listed. ``external_id`` reads one end user by any id, one containing '/' included, as a list of zero
    or one.
    """
    key = await _load_key_in_organization(db, key_id, organization_id)
    if include_total:
        total = await budgets.count_end_users(
            api_key=key, external_id=external_id, budget_id=budget_id, blocked=blocked
        )
        response.headers[TOTAL_COUNT_HEADER] = str(total)
    return await budgets.list_end_users(
        api_key=key, external_id=external_id, budget_id=budget_id, blocked=blocked, skip=skip, limit=limit
    )


@router.get("/{key_id}/end-user-count")
async def get_end_user_count(
    key_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    organization_id: CallerOrganization,
    budgets: BudgetServiceDep,
) -> KeyEndUsersPublic:
    """How many end users a service key's ``max_end_users`` counts, and the cap itself."""
    key = await _load_key_in_organization(db, key_id, organization_id)
    return await budgets.end_user_seats(api_key=key)


@router.put(
    "/{key_id}/end-users",
    responses={status.HTTP_201_CREATED: {"model": EndUserPublic, "description": "The end user was created"}},
)
async def put_end_user_by_query(
    key_id: str,
    external_id: ExternalIdParam,
    request: EndUserPut,
    response: Response,
    db: Annotated[AsyncSession, Depends(get_db)],
    organization_id: CallerOrganization,
    budgets: BudgetServiceDep,
) -> EndUserPublic:
    """Put the end user named by ``external_id`` on a budget from the key's list, creating it if it does not exist yet.

    The same as ``PUT /keys/{key_id}/end-users/{external_id}``, for any id, one containing '/' included.
    """
    key = await _load_key_in_organization(db, key_id, organization_id)
    return await _put_end_user(budgets, key, external_id, request, response)


@router.patch("/{key_id}/end-users")
async def update_end_user_by_query(
    key_id: str,
    external_id: ExternalIdParam,
    request: EndUserUpdate,
    db: Annotated[AsyncSession, Depends(get_db)],
    organization_id: CallerOrganization,
    budgets: BudgetServiceDep,
) -> EndUserPublic:
    """Block, unblock or move the end user of a service key named by ``external_id``.

    The same as ``PATCH /keys/{key_id}/end-users/{external_id}``, for any id, one containing '/' included.
    """
    key = await _load_key_in_organization(db, key_id, organization_id)
    return await budgets.update_end_user(
        api_key=key, external_id=external_id, blocked=request.blocked, budget_id=request.budget_id
    )


@router.get("/{key_id}/end-users/{external_id:path}")
async def get_end_user(
    key_id: str,
    external_id: ExternalId,
    db: Annotated[AsyncSession, Depends(get_db)],
    organization_id: CallerOrganization,
    budgets: BudgetServiceDep,
) -> EndUserPublic:
    """Get an end user of a service key by the id the service names it by.

    End users belong to the key's user, so every service key of one user reaches the same end users. An id with a
    '.' or '..' segment is refused with 400; ``GET /keys/{key_id}/end-users?external_id=`` reads any end user.
    """
    check_path_external_id(external_id)
    key = await _load_key_in_organization(db, key_id, organization_id)
    return await budgets.get_end_user(api_key=key, external_id=external_id)


@router.put(
    "/{key_id}/end-users/{external_id:path}",
    responses={status.HTTP_201_CREATED: {"model": EndUserPublic, "description": "The end user was created"}},
)
async def put_end_user(
    key_id: str,
    external_id: ExternalId,
    request: EndUserPut,
    response: Response,
    db: Annotated[AsyncSession, Depends(get_db)],
    organization_id: CallerOrganization,
    budgets: BudgetServiceDep,
) -> EndUserPublic:
    """Put an end user of a service key on a budget from the key's list, creating it if it does not exist yet.

    Answers 201 when the end user was created, so one can be placed on a budget before its first request. An end
    user already on the budget keeps its current period, so repeating the call changes nothing. A budget that is
    not on the key's ``end_user_budget_ids`` is refused with 403 and ``end_user_budget_not_allowed``. An id with a
    '.' or '..' segment is refused with 400; ``PUT /keys/{key_id}/end-users?external_id=`` takes any id.
    """
    check_path_external_id(external_id)
    key = await _load_key_in_organization(db, key_id, organization_id)
    return await _put_end_user(budgets, key, external_id, request, response)


@router.patch("/{key_id}/end-users/{external_id:path}")
async def update_end_user(
    key_id: str,
    external_id: ExternalId,
    request: EndUserUpdate,
    db: Annotated[AsyncSession, Depends(get_db)],
    organization_id: CallerOrganization,
    budgets: BudgetServiceDep,
) -> EndUserPublic:
    """Block, unblock or move an end user of a service key.

    A move restarts the end user's period on the new budget but keeps what it has spent and used so far, as the users
    API does. The budget must be on the key's ``end_user_budget_ids``. An id with a '.' or '..' segment is refused
    with 400; ``PATCH /keys/{key_id}/end-users?external_id=`` takes any id.
    """
    check_path_external_id(external_id)
    key = await _load_key_in_organization(db, key_id, organization_id)
    return await budgets.update_end_user(
        api_key=key, external_id=external_id, blocked=request.blocked, budget_id=request.budget_id
    )


async def _put_end_user(
    budgets: BudgetService, key: APIKey, external_id: str, request: EndUserPut, response: Response
) -> EndUserPublic:
    end_user, created = await budgets.put_end_user(api_key=key, external_id=external_id, budget_id=request.budget_id)
    if created:
        response.status_code = status.HTTP_201_CREATED
    return end_user
