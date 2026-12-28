"""The hosted original leaked prompts across organizations through a client-supplied scope, so every
query carries the user_id predicate.
"""

import uuid
from dataclasses import dataclass
from typing import Literal, Protocol

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from gateway.core.config import GatewayConfig
from gateway.exceptions import TenancyConflictError, TenancyForbiddenError
from gateway.exceptions.organizations_exceptions import WorkspaceNotFoundError
from gateway.exceptions.tools_exceptions import SearchToolMisconfiguredError
from gateway.models.playground import (
    MAX_FAVORITE_MODELS,
    MAX_SAVED_COMPARISONS,
    MAX_SAVED_CONVERSATIONS,
    PlaygroundAttachment,
    PlaygroundComparison,
    PlaygroundComparisonCreate,
    PlaygroundComparisonSummary,
    PlaygroundConsent,
    PlaygroundConsentPublic,
    PlaygroundConsentUpdate,
    PlaygroundConversation,
    PlaygroundConversationCreate,
    PlaygroundConversationSummary,
    PlaygroundFavoriteModel,
    PlaygroundMessage,
    PlaygroundMessagePublic,
)
from gateway.models.tenancy import User as TenancyUser
from gateway.models.tools import (
    McpCredentialMode,
    ResolvedWebSearchConfig,
    WorkspaceWebSearchConfig,
)
from gateway.repositories.tenancy import WorkspaceRepository
from gateway.repositories.users_repository import ensure_attribution_user
from gateway.services.model_access import resolve_request_mcp_access
from gateway.services.sandbox_backend import CODE_EXECUTION_TOOL_NAME
from gateway.services.tenancy import OrganizationService
from gateway.services.tenancy.authorization import resolve_workspace_in_organization
from gateway.services.tools import (
    BUILTIN_TOOLS,
    McpSignedInServers,
    McpWorkspaceServers,
    WorkspaceCodeExecutionPolicies,
    fetch_resolves,
    search_resolves,
)
from gateway.services.workspace_scope import organization_default_workspace_id
from gateway.types.session_principal import SessionPrincipal

RetainedContent = Literal["conversations", "comparisons"]

# Refusals use the tenancy error family, not HTTPException, which the handler registered in
# gateway.main renders.
_SPEND_IDENTITY_REVOKED = "Your spend identity has been deactivated on this deployment; ask an operator to restore it."
_NO_WORKSPACE = "You are not a member of a workspace on this deployment; ask an operator to add you to one."


async def resolve_playground_workspace(
    db: AsyncSession,
    *,
    identity: TenancyUser,
    workspace_id: uuid.UUID | None,
    spending: bool = False,
) -> uuid.UUID:
    """A workspace in another organization, or one the caller is not in, answers 404 like a
    nonexistent one; spending also refuses a viewer.
    """
    organizations = OrganizationService(db, membership_listener=None)
    organization = await organizations.get_active_organization_for_user(identity)

    resolved = workspace_id
    if resolved is None:
        resolved = await organization_default_workspace_id(db, organization.id)
        if resolved is None:
            raise TenancyConflictError(_NO_WORKSPACE)
    try:
        workspace = await resolve_workspace_in_organization(
            db,
            user=identity,
            workspace_id=resolved,
            organization=organization,
            organizations=organizations,
        )
    except WorkspaceNotFoundError:
        # A caller who named nothing is in an organization whose default workspace they are not a
        # member of, which an operator fixes.
        if workspace_id is None:
            raise TenancyConflictError(_NO_WORKSPACE) from None
        raise
    if spending:
        await organizations.require_workspace_contributor_access(
            user=identity, organization_id=organization.id, workspace_id=workspace.id
        )
    return workspace.id


async def resolve_playground_principal(
    db: AsyncSession,
    *,
    identity: TenancyUser,
    workspace_id: uuid.UUID | None,
) -> SessionPrincipal:
    """Spend binds to the caller's own attribution row, never a request parameter; the user's
    allowed_models default is the effective list.
    """
    resolved_workspace_id = await resolve_playground_workspace(
        db, identity=identity, workspace_id=workspace_id, spending=True
    )

    # Deleting a spend identity is an operator's revocation: it is refused and never revived, as on
    # the member key surface.
    owner = await ensure_attribution_user(
        db,
        user_id=str(identity.id),
        alias=identity.full_name or identity.email,
    )
    if owner.deleted_at is not None:
        raise TenancyConflictError(_SPEND_IDENTITY_REVOKED)
    return SessionPrincipal(
        user_id=owner.user_id,
        workspace_id=resolved_workspace_id,
        allowed_models=owner.allowed_models,
    )


@dataclass(frozen=True, slots=True)
class ToolAvailability:
    """Two fields for three states: unconfigured is not offered, workspace-disabled is shown
    disabled with its reason.
    """

    configured: bool
    enabled: bool
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class McpServerAvailability:
    """One of the workspace's MCP servers, as the tools menu lists it."""

    id: uuid.UUID
    name: str
    purpose_hint: str | None
    enabled: bool
    sign_in_required: bool = False


@dataclass(frozen=True, slots=True)
class PlaygroundToolAvailability:
    web_search: ToolAvailability
    web_fetch: ToolAvailability
    code_execution: ToolAvailability
    files: ToolAvailability
    mcp_servers: list[McpServerAvailability]


_WORKSPACE_DISABLED = "Turned off for this workspace."
_WORKSPACE_NOT_ENABLED = "Not turned on for this workspace."
_NOT_CONFIGURED = "No backend is configured on this deployment."
_FILES_OFF = "File uploads are turned off on this deployment."
_FETCH_OFF = "Web fetch is turned off on this deployment."
_WEB_POLICY_UNREADABLE = "This workspace's web search settings hold a domain rule that cannot be read."
_FETCH_KEY_UNUSABLE = "The organization's web fetch key for this workspace cannot be used."
# Fetch is turned on and off with web search, so its reasons point there.
_FETCH_WORKSPACE_DISABLED = "Turned off for this workspace, with web search."
_FETCH_WORKSPACE_NOT_ENABLED = "Not turned on for this workspace. Turning on web search turns it on."


class PlaygroundToolOffer(Protocol):
    def code_execution(self, workspace_enabled: bool | None) -> ToolAvailability: ...

    def files(self) -> ToolAvailability: ...


class WebAccessPolicies(Protocol):
    async def access(self, workspace_id: uuid.UUID) -> tuple[bool, ResolvedWebSearchConfig]: ...


def _sandbox_ready(config: GatewayConfig) -> bool:
    """Asked through the registry so the menu and GET /api/v1/tools cannot disagree."""
    tool = next((candidate for candidate in BUILTIN_TOOLS if candidate.name == CODE_EXECUTION_TOOL_NAME), None)
    return bool(tool is not None and tool.configured(config))


class LocalToolOffer:
    def __init__(self, config: GatewayConfig) -> None:
        self._config = config

    def code_execution(self, workspace_enabled: bool | None) -> ToolAvailability:
        """The same question the request path asks, so the menu cannot hide a tool a request may use."""
        return _tool_availability(
            _sandbox_ready(self._config),
            workspace_enabled,
            on_without_policy=self._config.code_execution_workspace_default,
        )

    def files(self) -> ToolAvailability:
        if not self._config.files_api_enabled:
            return ToolAvailability(configured=False, enabled=False, reason=_FILES_OFF)
        return ToolAvailability(configured=True, enabled=True)


async def resolve_tool_availability(
    db: AsyncSession,
    *,
    config: GatewayConfig,
    offer: PlaygroundToolOffer,
    code_execution_policies: WorkspaceCodeExecutionPolicies,
    web_policies: WebAccessPolicies,
    signed_in: McpSignedInServers,
    mcp_servers: McpWorkspaceServers,
    workspace_id: uuid.UUID,
    user_id: str,
) -> PlaygroundToolAvailability:
    """The workspace only narrows what the deployment offers, as prepare_gateway_tools enforces; a
    read of stored policy that dials nothing.
    """
    web_search_row = (
        await db.execute(
            select(WorkspaceWebSearchConfig.enabled).where(WorkspaceWebSearchConfig.workspace_id == workspace_id)
        )
    ).scalar_one_or_none()
    web_allowed, web_policy = await web_policies.access(workspace_id)
    code_execution_policy = await code_execution_policies.resolve(workspace_id)
    code_execution_row = code_execution_policy.enabled if code_execution_policy is not None else None
    organization_id = await WorkspaceRepository(db).get_organization_id(workspace_id)
    servers = (
        sorted(await mcp_servers.every(workspace_id, organization_id), key=lambda view: view.row.name)
        if organization_id is not None
        else []
    )
    access = await resolve_request_mcp_access(db, None, workspace_id, session_user_id=user_id)
    per_user = [server.id for server in servers if server.row.credential_mode == McpCredentialMode.PER_USER]
    connected = await signed_in.signed_in(user_id, per_user)

    return PlaygroundToolAvailability(
        web_search=_web_availability(
            _search_resolves(config, web_policy),
            web_allowed,
            web_search_row,
            not_configured_reason=_NOT_CONFIGURED,
            disabled_reason=_WORKSPACE_DISABLED,
            not_enabled_reason=_WORKSPACE_NOT_ENABLED,
        ),
        web_fetch=_web_availability(
            config.web_fetch_enabled,
            web_allowed,
            web_search_row,
            not_configured_reason=_FETCH_OFF,
            disabled_reason=_FETCH_WORKSPACE_DISABLED,
            not_enabled_reason=_FETCH_WORKSPACE_NOT_ENABLED,
            # Fetch always has the built-in fetcher, so only the organization's own key can fail to resolve.
            unresolved_reason=None if fetch_resolves(config, web_policy) else _FETCH_KEY_UNUSABLE,
        ),
        code_execution=offer.code_execution(code_execution_row),
        files=offer.files(),
        mcp_servers=[
            McpServerAvailability(
                id=server.id,
                name=server.row.name,
                purpose_hint=server.row.purpose_hint,
                enabled=server.enabled,
                sign_in_required=server.id in per_user and server.id not in connected,
            )
            for server in servers
            if server.patterns_for(access)
        ],
    )


def _web_availability(
    configured: bool,
    allowed: bool,
    web_search_row: bool | None,
    *,
    not_configured_reason: str,
    disabled_reason: str,
    not_enabled_reason: str,
    unresolved_reason: str | None = None,
) -> ToolAvailability:
    """Fetch has no switch of its own: the request path refuses it whenever the search row refuses
    search.
    """
    if not configured:
        return ToolAvailability(configured=False, enabled=False, reason=not_configured_reason)
    if allowed:
        if unresolved_reason is not None:
            return ToolAvailability(configured=True, enabled=False, reason=unresolved_reason)
        return ToolAvailability(configured=True, enabled=True)
    if web_search_row is None:
        return ToolAvailability(configured=True, enabled=False, reason=not_enabled_reason)
    if web_search_row is False:
        return ToolAvailability(configured=True, enabled=False, reason=disabled_reason)
    return ToolAvailability(configured=True, enabled=False, reason=_WEB_POLICY_UNREADABLE)


def _search_resolves(config: GatewayConfig, policy: ResolvedWebSearchConfig) -> bool:
    """A search instance admission refuses as misconfigured counts as nothing to run on, so one bad
    instance leaves the menu readable.
    """
    try:
        return search_resolves(config, policy)
    except SearchToolMisconfiguredError:
        return False


def _tool_availability(
    configured: bool, workspace_enabled: bool | None, *, on_without_policy: bool
) -> ToolAvailability:
    """None for the workspace means no row, which the deployment's on_without_policy decides, as on
    the request path.
    """
    if not configured:
        return ToolAvailability(configured=False, enabled=False, reason=_NOT_CONFIGURED)
    if workspace_enabled is None and not on_without_policy:
        return ToolAvailability(configured=True, enabled=False, reason=_WORKSPACE_NOT_ENABLED)
    if workspace_enabled is False:
        return ToolAvailability(configured=True, enabled=False, reason=_WORKSPACE_DISABLED)
    return ToolAvailability(configured=True, enabled=True)


async def read_consent(db: AsyncSession, *, user_id: uuid.UUID) -> PlaygroundConsentPublic:
    """A missing row reads as both flags false and provisions nothing, since writing one would
    record an answer never given.
    """
    row = (
        await db.execute(select(PlaygroundConsent).where(col(PlaygroundConsent.user_id) == user_id))
    ).scalar_one_or_none()
    return row.to_public() if row is not None else PlaygroundConsentPublic()


async def update_consent(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    update: PlaygroundConsentUpdate,
) -> PlaygroundConsentPublic:
    """The row is read first because the page grants one flag at a time and a defaulted write would
    move the other.
    """
    row = (
        await db.execute(select(PlaygroundConsent).where(col(PlaygroundConsent.user_id) == user_id))
    ).scalar_one_or_none()
    if row is None:
        row = PlaygroundConsent(user_id=user_id)
        db.add(row)
    if update.store_conversations is not None:
        row.store_conversations = update.store_conversations
    if update.store_comparisons is not None:
        row.store_comparisons = update.store_comparisons
    await db.commit()
    return row.to_public()


async def _require_consent(db: AsyncSession, *, user_id: uuid.UUID, kind: RetainedContent) -> None:
    """A consent gate enforced only in the browser is not a gate, so the server refuses too."""
    consent = await read_consent(db, user_id=user_id)
    granted = consent.store_conversations if kind == "conversations" else consent.store_comparisons
    if not granted:
        raise TenancyForbiddenError(f"Saving {kind} requires agreeing to content retention first.")


async def list_conversations(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    workspace_id: uuid.UUID,
) -> list[PlaygroundConversationSummary]:
    """The turn count is a correlated subquery: grouping would aggregate every person's messages
    before the join discards them.
    """
    message_count = (
        select(func.count())
        .select_from(PlaygroundMessage)
        .where(col(PlaygroundMessage.conversation_id) == col(PlaygroundConversation.id))
        .correlate(PlaygroundConversation)
        .scalar_subquery()
    )
    rows = (
        await db.execute(
            select(PlaygroundConversation, message_count)
            .where(
                col(PlaygroundConversation.user_id) == user_id,
                col(PlaygroundConversation.workspace_id) == workspace_id,
            )
            .order_by(col(PlaygroundConversation.created_at).desc())
            .limit(MAX_SAVED_CONVERSATIONS)
        )
    ).all()
    return [
        PlaygroundConversationSummary(
            id=conversation.id,
            workspace_id=conversation.workspace_id,
            title=conversation.title,
            model=conversation.model,
            message_count=message_count,
            created_at=conversation.created_at,
        )
        for conversation, message_count in rows
    ]


async def save_conversation(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    workspace_id: uuid.UUID,
    request: PlaygroundConversationCreate,
) -> PlaygroundConversationSummary:
    """workspace_id is the resolved one, not the body's, and position comes from list order so no
    client can write two turns into one slot.
    """
    await _require_consent(db, user_id=user_id, kind="conversations")

    conversation = PlaygroundConversation(
        user_id=user_id,
        workspace_id=workspace_id,
        title=request.title,
        model=request.model,
    )
    db.add(conversation)
    await db.flush()
    for position, message in enumerate(request.messages):
        db.add(
            PlaygroundMessage(
                conversation_id=conversation.id,
                position=position,
                role=message.role,
                content=message.content,
                reasoning=message.reasoning,
                attachments=[attachment.model_dump() for attachment in message.attachments],
            )
        )
    await _prune_oldest(
        db,
        model=PlaygroundConversation,
        user_id=user_id,
        workspace_id=workspace_id,
        keep=MAX_SAVED_CONVERSATIONS,
    )
    await db.commit()
    return PlaygroundConversationSummary(
        id=conversation.id,
        workspace_id=conversation.workspace_id,
        title=conversation.title,
        model=conversation.model,
        message_count=len(request.messages),
        created_at=conversation.created_at,
    )


async def read_conversation_messages(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    conversation_id: uuid.UUID,
) -> list[PlaygroundMessagePublic]:
    """The owner predicate is on the joined conversation, so another person's id returns nothing and
    becomes the same 404 as an unknown id.
    """
    rows = (
        (
            await db.execute(
                select(PlaygroundMessage)
                .join(
                    PlaygroundConversation,
                    col(PlaygroundConversation.id) == col(PlaygroundMessage.conversation_id),
                )
                .where(
                    col(PlaygroundMessage.conversation_id) == conversation_id,
                    col(PlaygroundConversation.user_id) == user_id,
                )
                .order_by(col(PlaygroundMessage.position))
            )
        )
        .scalars()
        .all()
    )
    return [
        PlaygroundMessagePublic(
            role=row.role,
            content=row.content,
            reasoning=row.reasoning,
            attachments=[PlaygroundAttachment.model_validate(attachment) for attachment in row.attachments],
        )
        for row in rows
    ]


async def delete_conversation(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    conversation_id: uuid.UUID,
) -> bool:
    """Turns go through the foreign key's CASCADE, so a partially deleted transcript is unreachable."""
    result = await db.execute(
        delete(PlaygroundConversation).where(
            col(PlaygroundConversation.id) == conversation_id,
            col(PlaygroundConversation.user_id) == user_id,
        )
    )
    await db.commit()
    # mypy sees execute() as Result, which has no rowcount; it lives on CursorResult.
    return bool(getattr(result, "rowcount", 0))


async def list_comparisons(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    workspace_id: uuid.UUID,
) -> list[PlaygroundComparisonSummary]:
    rows = (
        (
            await db.execute(
                select(PlaygroundComparison)
                .where(
                    col(PlaygroundComparison.user_id) == user_id,
                    col(PlaygroundComparison.workspace_id) == workspace_id,
                )
                .order_by(col(PlaygroundComparison.created_at).desc())
                .limit(MAX_SAVED_COMPARISONS)
            )
        )
        .scalars()
        .all()
    )
    return [row.to_summary() for row in rows]


async def save_comparison(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    workspace_id: uuid.UUID,
    request: PlaygroundComparisonCreate,
) -> PlaygroundComparisonSummary:
    await _require_consent(db, user_id=user_id, kind="comparisons")

    comparison = PlaygroundComparison(
        user_id=user_id,
        workspace_id=workspace_id,
        user_question=request.user_question,
        model_a=request.model_a,
        model_b=request.model_b,
        model_a_answer=request.model_a_answer,
        model_b_answer=request.model_b_answer,
        preference=request.preference,
    )
    db.add(comparison)
    await _prune_oldest(
        db,
        model=PlaygroundComparison,
        user_id=user_id,
        workspace_id=workspace_id,
        keep=MAX_SAVED_COMPARISONS,
    )
    await db.commit()
    return comparison.to_summary()


async def delete_comparison(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    comparison_id: uuid.UUID,
) -> bool:
    result = await db.execute(
        delete(PlaygroundComparison).where(
            col(PlaygroundComparison.id) == comparison_id,
            col(PlaygroundComparison.user_id) == user_id,
        )
    )
    await db.commit()
    # mypy sees execute() as Result, which has no rowcount; it lives on CursorResult.
    return bool(getattr(result, "rowcount", 0))


async def _prune_oldest(
    db: AsyncSession,
    *,
    model: type[PlaygroundConversation] | type[PlaygroundComparison],
    user_id: uuid.UUID,
    workspace_id: uuid.UUID,
    keep: int,
) -> None:
    """autoflush counts the staged new row, so keep is the total kept; delete by id since PostgreSQL
    rejects ORDER BY ... LIMIT on delete.
    """
    stale = (
        (
            await db.execute(
                select(col(model.id))
                .where(
                    col(model.user_id) == user_id,
                    col(model.workspace_id) == workspace_id,
                )
                .order_by(col(model.created_at).desc())
                .offset(keep)
            )
        )
        .scalars()
        .all()
    )
    if stale:
        await db.execute(delete(model).where(col(model.id).in_(stale)))


async def list_favorite_models(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    workspace_id: uuid.UUID,
) -> list[str]:
    """Ordered by position, not created_at: a reorder-only replace writes no new rows."""
    return list(
        (
            await db.execute(
                select(col(PlaygroundFavoriteModel.model_key))
                .where(
                    col(PlaygroundFavoriteModel.user_id) == user_id,
                    col(PlaygroundFavoriteModel.workspace_id) == workspace_id,
                )
                .order_by(col(PlaygroundFavoriteModel.position))
            )
        )
        .scalars()
        .all()
    )


async def replace_favorite_models(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    workspace_id: uuid.UUID,
    model_keys: list[str],
) -> list[str]:
    """Duplicates collapse keeping the first occurrence, as the unique constraint would refuse them;
    the request schema caps the list so no pruning.
    """
    deduplicated = list(dict.fromkeys(model_keys))
    await db.execute(
        delete(PlaygroundFavoriteModel).where(
            col(PlaygroundFavoriteModel.user_id) == user_id,
            col(PlaygroundFavoriteModel.workspace_id) == workspace_id,
        )
    )
    for position, model_key in enumerate(deduplicated[:MAX_FAVORITE_MODELS]):
        db.add(
            PlaygroundFavoriteModel(
                user_id=user_id,
                workspace_id=workspace_id,
                model_key=model_key,
                position=position,
            )
        )
    await db.commit()
    return deduplicated[:MAX_FAVORITE_MODELS]
