import uuid
from collections.abc import Collection
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, Query, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps._base import (
    UnitOfWorkDep,
    get_config,
)
from gateway.api.deps.auth import (
    get_session_identity,
)
from gateway.api.deps.identity import CurrentIdentity
from gateway.api.deps.usage_and_telemetry import get_usage_service
from gateway.core.config import (
    TRACE_CONTENT_HEADER,
    TRACE_CONTENT_KEEP,
    GatewayConfig,
)
from gateway.core.database import DATABASE_ERRORS, describe_database_error, get_db, release_session
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.traces_exceptions import (
    TraceBreakGlassForbiddenError,
    TraceBreakGlassUnnamedError,
)
from gateway.log_config import logger
from gateway.models.tenancy import MANAGEMENT_ROLES, Workspace
from gateway.models.tenancy import User as TenancyUser
from gateway.repositories.tenancy import (
    OrganizationMemberRepository,
    UserRepository,
    WorkspaceMemberRepository,
    WorkspaceRepository,
)
from gateway.repositories.traces import TracesRepositories
from gateway.services.catalog import ModelNames, served_context_window
from gateway.services.tenancy import OrganizationService, resolve_visible_workspace_scope
from gateway.services.tenancy import VisibleWorkspaces as VisibleWorkspaces
from gateway.services.traces import SpanContent, TraceService
from gateway.types.traces import (
    ContentCapture,
    ContentReader,
    ModelLabel,
    SessionOwners,
    TraceScope,
    WorkspaceContent,
)


def build_trace_service(uow: UnitOfWork, content: SpanContent, owners: SessionOwners) -> TraceService:
    usage = get_usage_service(uow)
    return TraceService(
        uow,
        TracesRepositories.on(uow),
        content,
        owners,
        served_context_window,
        _model_labels,
        charges=usage,
        session_tasks=usage.session_tasks,
    )


def _model_labels(model_ids: Collection[str]) -> dict[str, ModelLabel]:
    return {
        model_id: ModelLabel(group=name.group, name=name.name, maker=name.maker)
        for model_id, name in ModelNames.current().of(model_ids).items()
    }


async def is_workspace_member(
    db: AsyncSession, workspace_id: uuid.UUID, user_id: str | None, workspace: Workspace | None = None
) -> bool:
    person = _person(user_id)
    if person is None:
        return False
    if workspace is None:
        workspace = await WorkspaceRepository(db).get(workspace_id)
    if workspace is None:
        return False
    account = await UserRepository(db).get(person)
    if account is None or not account.is_active:
        return False
    membership = await OrganizationMemberRepository(db).get_active_by_organization_and_user(
        workspace.organization_id, person
    )
    if membership is None:
        return False
    if membership.role in MANAGEMENT_ROLES:
        return True
    member = await WorkspaceMemberRepository(db).get_by_workspace_and_user(workspace_id, person)
    return member is not None and member.status == "active"


def _person(user_id: str | None) -> uuid.UUID | None:
    """The canonical spelling only: ownership compares ids as strings, so another spelling would
    keep content its owner could never open.
    """
    if user_id is None:
        return None
    try:
        person = uuid.UUID(user_id)
    except ValueError:
        return None
    return person if str(person) == user_id else None


async def workspace_members(
    db: AsyncSession, pairs: Collection[tuple[uuid.UUID, str | None]]
) -> set[tuple[uuid.UUID, str | None]]:
    people = {pair: person for pair in pairs if (person := _person(pair[1])) is not None}
    if not people:
        return set()
    workspaces = {
        workspace.id: workspace.organization_id
        for workspace in await WorkspaceRepository(db).get_by_ids({workspace_id for workspace_id, _ in people})
    }
    active = await UserRepository(db).get_active_ids(set(people.values()))
    candidates = {pair: person for pair, person in people.items() if pair[0] in workspaces and person in active}
    roles = await OrganizationMemberRepository(db).get_active_roles(
        {workspaces[workspace_id] for workspace_id, _ in candidates}, set(candidates.values())
    )
    by_organization = {pair: roles.get((workspaces[pair[0]], person)) for pair, person in candidates.items()}
    explicit = await WorkspaceMemberRepository(db).get_active_pairs(
        {workspace_id for (workspace_id, _), role in by_organization.items() if role is not None},
        {candidates[pair] for pair, role in by_organization.items() if role is not None},
    )
    return {
        pair
        for pair, role in by_organization.items()
        if role is not None and (role in MANAGEMENT_ROLES or (pair[0], candidates[pair]) in explicit)
    }


async def workspaces_keeping_content_for(
    db: AsyncSession, pairs: Collection[tuple[uuid.UUID, str | None]]
) -> set[tuple[uuid.UUID, str | None]]:
    """The switch is read here, not trusted from the export's admission: turning it off and moving
    the content generation are two commits.
    """
    members = await workspace_members(db, pairs)
    if not members:
        return set()
    keeping = {
        workspace.id
        for workspace in await WorkspaceRepository(db).get_by_ids({workspace_id for workspace_id, _ in members})
        if workspace.trace_content_enabled
    }
    return {pair for pair in members if pair[0] in keeping}


class DatabaseSessionOwners:
    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def is_member(self, workspace_id: uuid.UUID, user_id: str | None) -> bool:
        return await is_workspace_member(self._db, workspace_id, user_id)

    async def content_kept_for(
        self, pairs: Collection[tuple[uuid.UUID, str | None]]
    ) -> set[tuple[uuid.UUID, str | None]]:
        return await workspaces_keeping_content_for(self._db, pairs)

    async def content_kept(self, workspace_id: uuid.UUID, user_id: str | None) -> WorkspaceContent:
        workspace = await WorkspaceRepository(self._db).get(workspace_id)
        if workspace is None or not workspace.trace_content_enabled:
            return WorkspaceContent()
        if not await is_workspace_member(self._db, workspace_id, user_id, workspace):
            return WorkspaceContent()
        return WorkspaceContent(keeps=True, tool_output=workspace.trace_content_tool_output)

    async def organization_of(self, workspace_id: uuid.UUID) -> uuid.UUID | None:
        workspace = await WorkspaceRepository(self._db).get(workspace_id)
        return workspace.organization_id if workspace is not None else None


class NoSessionOwners:
    async def is_member(self, workspace_id: uuid.UUID, user_id: str | None) -> bool:
        return False

    async def content_kept_for(
        self, pairs: Collection[tuple[uuid.UUID, str | None]]
    ) -> set[tuple[uuid.UUID, str | None]]:
        return set()

    async def content_kept(self, workspace_id: uuid.UUID, user_id: str | None) -> WorkspaceContent:
        return WorkspaceContent()

    async def organization_of(self, workspace_id: uuid.UUID) -> uuid.UUID | None:
        return None


async def workspace_keeps_trace_content(
    db: AsyncSession, config: GatewayConfig, workspace_id: uuid.UUID, user_id: str | None
) -> bool:
    """Read fresh and fails closed: where any of it cannot be read, nothing is kept; the transaction
    ends at once so no connection idles.
    """
    if not config.trace_content_enabled:
        return False
    try:
        keeps = (await DatabaseSessionOwners(db).content_kept(workspace_id, user_id)).keeps
        await release_session(db)
    except DATABASE_ERRORS as exc:
        logger.warning("Could not read whether a workspace keeps trace content (%s)", describe_database_error(exc))
        return False
    return keeps


TRACE_CONTENT_HEADER_INVALID_DETAIL = f"{TRACE_CONTENT_HEADER} must be {TRACE_CONTENT_KEEP!r}, or be left out"


def asks_to_keep_trace_content(request: Request) -> bool:
    """A misspelled header is reported, or Otari-Trace-Content: true would keep nothing and say
    nothing.
    """
    value = request.headers.get(TRACE_CONTENT_HEADER)
    if value is None or not value.strip():
        return False
    if value.strip().lower() != TRACE_CONTENT_KEEP:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=TRACE_CONTENT_HEADER_INVALID_DETAIL)
    return True


async def routed_trace_content(
    request: Request,
    uow: UnitOfWork,
    db: AsyncSession,
    config: GatewayConfig,
    workspace_id: uuid.UUID,
    user_id: str | None,
) -> ContentCapture | None:
    if not config.trace_content_enabled:
        return None
    content: SpanContent | None = getattr(request.app.state, "trace_content", None)
    if content is None or not content.sealing:
        return None
    try:
        return await get_trace_service(uow, request, db).routed_content(
            workspace_id, user_id, tool_output=config.trace_content_tool_output
        )
    except DATABASE_ERRORS as exc:
        logger.warning("Could not read whether a routed request keeps its content (%s)", describe_database_error(exc))
        return None


def get_trace_service(
    uow: UnitOfWorkDep, request: Request, db: Annotated[AsyncSession, Depends(get_db)]
) -> TraceService:
    content: SpanContent = getattr(request.app.state, "trace_content", None) or SpanContent.disabled()
    return build_trace_service(uow, content, DatabaseSessionOwners(db))


TraceServiceDep = Annotated[TraceService, Depends(get_trace_service)]


async def get_visible_workspaces(
    identity: CurrentIdentity, db: Annotated[AsyncSession, Depends(get_db)]
) -> VisibleWorkspaces:
    organizations = OrganizationService(db, membership_listener=None)
    scope = await resolve_visible_workspace_scope(db, user=identity, organizations=organizations)
    workspace_ids = (
        await WorkspaceRepository(db).get_ids_by_organization(scope.organization.id)
        if scope.workspace_ids is None
        else scope.workspace_ids
    )
    return VisibleWorkspaces(
        organization_id=scope.organization.id,
        workspace_ids=frozenset(workspace_ids),
        whole_organization=scope.workspace_ids is None,
    )


VisibleWorkspacesDep = Annotated[VisibleWorkspaces, Depends(get_visible_workspaces)]


async def get_organization_trace_scope(
    visible: VisibleWorkspacesDep,
    identity: CurrentIdentity,
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> TraceScope:
    own_only: frozenset[uuid.UUID] = frozenset()
    if not visible.whole_organization:
        managed = await WorkspaceMemberRepository(db).get_workspace_ids_for_user(
            user_id=identity.id, organization_id=visible.organization_id, roles=MANAGEMENT_ROLES
        )
        own_only = visible.workspace_ids - frozenset(managed)
    if session_identity is None:
        return TraceScope.workspaces(visible.workspace_ids, own_only=own_only, organization_id=visible.organization_id)
    return TraceScope.workspaces(
        visible.workspace_ids,
        reader=ContentReader(
            user_id=identity.id,
            email=identity.email or str(identity.id),
            audiences=frozenset({"organization_admins"}) if visible.whole_organization else frozenset(),
        ),
        own_only=own_only,
        organization_id=visible.organization_id,
    )


async def require_signed_in_reader(
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
) -> None:
    """The record must say which person opened the content; the bootstrap operator a master key
    falls back to is an account, not a person.
    """
    if session_identity is None:
        raise TraceBreakGlassUnnamedError


@dataclass(frozen=True)
class OrganizationBreakGlass:
    scope: TraceScope
    organization_id: uuid.UUID
    reader: ContentReader


async def get_organization_break_glass(
    visible: VisibleWorkspacesDep, identity: CurrentIdentity, db: Annotated[AsyncSession, Depends(get_db)]
) -> OrganizationBreakGlass:
    """Owners only, not admins: break-glass is kept to the smallest group that can answer for it."""
    membership = await OrganizationMemberRepository(db).get_active_by_organization_and_user(
        visible.organization_id, identity.id
    )
    if membership is None or membership.role != "owner":
        raise TraceBreakGlassForbiddenError
    reader = ContentReader(user_id=identity.id, email=identity.email or str(identity.id))
    return OrganizationBreakGlass(
        scope=TraceScope.workspaces(visible.workspace_ids, reader=reader),
        organization_id=visible.organization_id,
        reader=reader,
    )


@dataclass(frozen=True)
class PlatformBreakGlass:
    reader: ContentReader
    workspace_id: uuid.UUID
    organization_id: uuid.UUID


async def get_platform_break_glass(
    config: Annotated[GatewayConfig, Depends(get_config)],
    identity: CurrentIdentity,
    db: Annotated[AsyncSession, Depends(get_db)],
    workspace_id: Annotated[uuid.UUID, Query(description="The workspace the session is in.")],
) -> PlatformBreakGlass:
    if not config.trace_platform_break_glass_enabled:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not Found")
    workspace = await WorkspaceRepository(db).get(workspace_id)
    if workspace is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not Found")
    return PlatformBreakGlass(
        reader=ContentReader(user_id=identity.id, email=identity.email or str(identity.id)),
        workspace_id=workspace_id,
        organization_id=workspace.organization_id,
    )
