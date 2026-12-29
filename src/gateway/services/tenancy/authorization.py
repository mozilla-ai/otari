"""Leaf module: nothing in organizations may import it back. ``User.is_superuser`` is never
consulted here.
"""

import uuid
from collections.abc import Collection
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.sql import UsageScope
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.organizations_exceptions import NotAuthorizedError, WorkspaceNotFoundError
from gateway.models.tenancy import MANAGEMENT_ROLES, Organization, User, Workspace
from gateway.repositories.tenancy import (
    OrganizationRepository,
    UserRepository,
    WorkspaceMemberRepository,
    WorkspaceRepository,
    ids_in_organization,
)
from gateway.services.tenancy.organization_service import OrganizationService


async def workspace_organizations(
    db: AsyncSession | UnitOfWork, organization_ids: Collection[uuid.UUID]
) -> dict[uuid.UUID, uuid.UUID]:
    return await WorkspaceRepository(db).list_workspace_organizations(organization_ids)


async def lock_organization_settings(uow: UnitOfWork, organization_id: uuid.UUID) -> None:
    await OrganizationRepository(uow).lock_settings(organization_id)


async def resolve_visible_workspace(
    db: AsyncSession,
    *,
    user: User,
    workspace_id: uuid.UUID,
    organizations: OrganizationService,
) -> Workspace:
    """Every "may not see" case answers 404, so another organization's workspace is
    indistinguishable from one that does not exist.
    """
    organization = await organizations.get_active_organization_for_user(user)
    return await resolve_workspace_in_organization(
        db,
        user=user,
        workspace_id=workspace_id,
        organization=organization,
        organizations=organizations,
    )


async def resolve_workspace_in_organization(
    db: AsyncSession,
    *,
    user: User,
    workspace_id: uuid.UUID,
    organization: Organization,
    organizations: OrganizationService,
) -> Workspace:
    workspace = await WorkspaceRepository(db).get(workspace_id)
    if workspace is None or workspace.organization_id != organization.id:
        raise WorkspaceNotFoundError(workspace_id)

    organization_membership = await organizations.members.get_active_by_organization_and_user(
        organization.id,
        user.id,
    )
    if organization_membership is not None and organization_membership.role in MANAGEMENT_ROLES:
        return workspace

    if await WorkspaceMemberRepository(db).get_active_by_workspace_and_user(workspace.id, user.id) is None:
        raise WorkspaceNotFoundError(workspace_id)
    return workspace


async def has_workspace_management_access(
    db: AsyncSession,
    *,
    user: User,
    workspace: Workspace,
    organizations: OrganizationService,
) -> bool:
    return await _manages_workspace(
        db,
        user_id=user.id,
        workspace_id=workspace.id,
        organization_id=workspace.organization_id,
        organizations=organizations,
    )


async def _manages_workspace(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    workspace_id: uuid.UUID,
    organization_id: uuid.UUID,
    organizations: OrganizationService,
) -> bool:
    organization_membership = await organizations.members.get_active_by_organization_and_user(organization_id, user_id)
    if organization_membership is not None and organization_membership.role in MANAGEMENT_ROLES:
        return True

    membership = await WorkspaceMemberRepository(db).get_active_by_workspace_and_user(workspace_id, user_id)
    return membership is not None and membership.role in MANAGEMENT_ROLES


async def require_workspace_management_access(
    db: AsyncSession,
    *,
    user: User,
    workspace: Workspace,
    organizations: OrganizationService,
) -> None:
    if not await has_workspace_management_access(db, user=user, workspace=workspace, organizations=organizations):
        raise NotAuthorizedError


@dataclass(frozen=True)
class VisibleWorkspaces:
    organization_id: uuid.UUID
    workspace_ids: frozenset[uuid.UUID]
    whole_organization: bool = False


class WorkspaceAccess:
    def __init__(self, db: AsyncSession, organizations: OrganizationService) -> None:
        self._db = db
        self._organizations = organizations

    async def resolve_visible_workspace(self, *, user: User, workspace_id: uuid.UUID) -> Workspace:
        return await resolve_visible_workspace(
            self._db, user=user, workspace_id=workspace_id, organizations=self._organizations
        )

    async def require_organization_management_access(self, *, user: User) -> Organization:
        organization = await self._organizations.get_active_organization_for_user(user)
        await self._organizations.require_active_organization_management_access(user=user, organization=organization)
        return organization

    async def readable_usage(self, *, user: User, workspace_id: uuid.UUID | None) -> UsageScope:
        visible = await resolve_visible_workspace_scope(self._db, user=user, organizations=self._organizations)
        organization_id = visible.organization.id
        if visible.workspace_ids is None:
            if workspace_id is None:
                return UsageScope(workspaces=ids_in_organization(organization_id))
            if await WorkspaceRepository(self._db).get_organization_id(workspace_id) != organization_id:
                raise WorkspaceNotFoundError(workspace_id)
            return UsageScope(workspaces=[workspace_id])

        workspaces = visible.workspace_ids
        if workspace_id is not None:
            if workspace_id not in workspaces:
                raise WorkspaceNotFoundError(workspace_id)
            workspaces = [workspace_id]
        return await self._member_usage(user_id=user.id, organization_id=organization_id, workspaces=workspaces)

    async def usage_for_visible_workspaces(self, *, user_id: uuid.UUID, visible: VisibleWorkspaces) -> UsageScope:
        if visible.whole_organization:
            return UsageScope(workspaces=visible.workspace_ids)
        return await self._member_usage(
            user_id=user_id, organization_id=visible.organization_id, workspaces=visible.workspace_ids
        )

    async def _member_usage(
        self, *, user_id: uuid.UUID, organization_id: uuid.UUID, workspaces: Collection[uuid.UUID]
    ) -> UsageScope:
        """Only pass workspaces the caller's active membership grants."""
        managed = await WorkspaceMemberRepository(self._db).get_workspace_ids_for_user(
            user_id=user_id, organization_id=organization_id, roles=MANAGEMENT_ROLES
        )
        return UsageScope(
            workspaces=workspaces,
            reader_id=str(user_id),
            managed_workspaces=frozenset(managed).intersection(workspaces),
        )

    async def require_workspace_management_access(self, *, user: User, workspace: Workspace) -> None:
        await require_workspace_management_access(
            self._db, user=user, workspace=workspace, organizations=self._organizations
        )

    async def has_workspace_management_access(self, *, user: User, workspace: Workspace) -> bool:
        return await has_workspace_management_access(
            self._db, user=user, workspace=workspace, organizations=self._organizations
        )

    async def manages_workspace(self, *, user_id: uuid.UUID, workspace_id: uuid.UUID) -> bool:
        """The same rule as ``has_workspace_management_access``, for a caller holding ids only. A
        workspace that does not exist is managed by nobody.
        """
        organization_id = await WorkspaceRepository(self._db).get_organization_id(workspace_id)
        if organization_id is None:
            return False
        return await _manages_workspace(
            self._db,
            user_id=user_id,
            workspace_id=workspace_id,
            organization_id=organization_id,
            organizations=self._organizations,
        )

    async def lock_and_recheck_management(
        self, *, user_id: uuid.UUID, workspace_id: uuid.UUID, organization_id: uuid.UUID
    ) -> None:
        """Locks organization, identity, workspace in the order account deletion takes them, so a
        credential write and a deletion run one after the other. An inactive organization
        membership is refused outright: suspension leaves the workspace row active.
        """
        await self._organizations.organizations.lock(organization_id)
        await self._organizations.users.lock(user_id)
        workspaces = WorkspaceRepository(self._db)
        await workspaces.lock(workspace_id)
        if await workspaces.get_organization_id(workspace_id) != organization_id:
            raise WorkspaceNotFoundError(workspace_id)
        if user_id not in await self._organizations.users.get_active_ids([user_id]):
            raise NotAuthorizedError
        organization_role = await self._organizations.members.active_role(organization_id, user_id)
        if organization_role is None:
            raise NotAuthorizedError
        if organization_role in MANAGEMENT_ROLES:
            return
        membership = await WorkspaceMemberRepository(self._db).get_active_by_workspace_and_user(workspace_id, user_id)
        if membership is None or membership.role not in MANAGEMENT_ROLES:
            raise NotAuthorizedError

    async def lock_workspace(self, workspace_id: uuid.UUID) -> None:
        await WorkspaceRepository(self._db).lock(workspace_id)

    async def workspace_managers(self, workspace: Workspace) -> list[User]:
        user_ids = await WorkspaceMemberRepository(self._db).active_user_ids_with_roles(workspace.id, MANAGEMENT_ROLES)
        user_ids += await self._organizations.members.active_user_ids_with_roles(
            workspace.organization_id, MANAGEMENT_ROLES
        )
        ordered = list(dict.fromkeys(user_ids))
        accounts = {account.id: account for account in await self.people(ordered)}
        return [accounts[user_id] for user_id in ordered if user_id in accounts and accounts[user_id].is_active]

    async def people(self, user_ids: Collection[uuid.UUID]) -> list[User]:
        return await UserRepository(self._db).get_by_ids(user_ids)


class ManagerChecks:
    """Whether a caller manages a workspace or their active organization, answered with the organization it is.

    For a domain that keeps a switch per workspace and organization, such as agent memory's.
    """

    def __init__(self, db: AsyncSession, organizations: OrganizationService) -> None:
        self._organizations = organizations
        self._access = WorkspaceAccess(db, organizations)

    async def require_manager(self, user: User, workspace_id: uuid.UUID) -> uuid.UUID:
        """The workspace's organization, unless ``user`` does not manage it; one they cannot see reads as missing."""
        workspace = await self._access.resolve_visible_workspace(user=user, workspace_id=workspace_id)
        await self._access.require_workspace_management_access(user=user, workspace=workspace)
        return workspace.organization_id

    async def require_organization_manager(self, user: User) -> uuid.UUID:
        """The caller's active organization, unless they are not one of its owners or admins."""
        organization = await self._organizations.get_active_organization_for_user(user)
        await self._organizations.require_active_organization_management_access(user=user, organization=organization)
        return organization.id


@dataclass(frozen=True)
class VisibleWorkspaceScope:
    """``workspace_ids`` is ``None`` for the whole organization and empty means nothing visible;
    ``WorkspaceService.list_workspaces`` re-derives this inline.
    """

    organization: Organization
    workspace_ids: list[uuid.UUID] | None

    @property
    def sees_every_workspace(self) -> bool:
        return self.workspace_ids is None


async def resolve_visible_workspace_scope(
    db: AsyncSession,
    *,
    user: User,
    organizations: OrganizationService,
) -> VisibleWorkspaceScope:
    """The organization is the caller's own active organization and is never taken from the request,
    so a cross-tenant read has no parameter to travel on.
    """
    organization = await organizations.get_active_organization_for_user(user)
    membership = await organizations.members.get_active_by_organization_and_user(organization.id, user.id)
    if membership is not None and membership.role in MANAGEMENT_ROLES:
        return VisibleWorkspaceScope(organization=organization, workspace_ids=None)

    workspace_ids = await WorkspaceMemberRepository(db).get_workspace_ids_for_user(
        user_id=user.id,
        organization_id=organization.id,
    )
    return VisibleWorkspaceScope(organization=organization, workspace_ids=workspace_ids)


__all__ = [
    "workspace_organizations",
    "lock_organization_settings",
    "VisibleWorkspaceScope",
    "WorkspaceAccess",
    "has_workspace_management_access",
    "require_workspace_management_access",
    "resolve_visible_workspace",
    "resolve_visible_workspace_scope",
    "resolve_workspace_in_organization",
]
