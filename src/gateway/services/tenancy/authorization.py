"""Leaf module: nothing in organizations may import it back. ``User.is_superuser`` is never
consulted here.
"""

import uuid
from collections.abc import Collection
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.sql import WorkspaceIds
from gateway.exceptions.organizations_exceptions import NotAuthorizedError, WorkspaceNotFoundError
from gateway.models.tenancy import MANAGEMENT_ROLES, Organization, User, Workspace
from gateway.repositories.tenancy import (
    UserRepository,
    WorkspaceMemberRepository,
    WorkspaceRepository,
    ids_in_organization,
)
from gateway.services.tenancy.organization_service import OrganizationService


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
    organization_membership = await organizations.members.get_active_by_organization_and_user(
        workspace.organization_id,
        user.id,
    )
    if organization_membership is not None and organization_membership.role in MANAGEMENT_ROLES:
        return True

    membership = await WorkspaceMemberRepository(db).get_active_by_workspace_and_user(workspace.id, user.id)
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


class WorkspaceAccess:
    def __init__(self, db: AsyncSession, organizations: OrganizationService) -> None:
        self._db = db
        self._organizations = organizations

    async def resolve_visible_workspace(self, *, user: User, workspace_id: uuid.UUID) -> Workspace:
        return await resolve_visible_workspace(
            self._db, user=user, workspace_id=workspace_id, organizations=self._organizations
        )

    async def readable_workspaces(self, *, user: User, workspace_id: uuid.UUID | None) -> WorkspaceIds:
        """``workspace_id`` narrows the scope and cannot widen it; resolved per call because a
        cached scope goes stale in the unsafe direction.
        """
        if workspace_id is not None:
            organization = await self._organizations.get_active_organization_for_user(user)
            await resolve_workspace_in_organization(
                self._db,
                user=user,
                workspace_id=workspace_id,
                organization=organization,
                organizations=self._organizations,
            )
            return [workspace_id]

        scope = await resolve_visible_workspace_scope(self._db, user=user, organizations=self._organizations)
        if scope.sees_every_workspace:
            return ids_in_organization(scope.organization.id)
        return scope.workspace_ids or []

    async def require_workspace_management_access(self, *, user: User, workspace: Workspace) -> None:
        await require_workspace_management_access(
            self._db, user=user, workspace=workspace, organizations=self._organizations
        )

    async def has_workspace_management_access(self, *, user: User, workspace: Workspace) -> bool:
        return await has_workspace_management_access(
            self._db, user=user, workspace=workspace, organizations=self._organizations
        )

    async def may_contribute(self, *, user: User, workspace: Workspace) -> bool:
        """Whether the caller may run things in the workspace: a viewer neither of it nor of its organization."""
        try:
            await self._organizations.require_workspace_contributor_access(
                user=user, organization_id=workspace.organization_id, workspace_id=workspace.id
            )
        except NotAuthorizedError:
            return False
        return True

    async def lock_and_recheck_management(
        self, *, user_id: uuid.UUID, workspace_id: uuid.UUID, organization_id: uuid.UUID
    ) -> None:
        """Locks organization, identity, workspace in the order account deletion takes them, so a
        credential write and a deletion run one after the other.
        """
        await self._organizations.organizations.lock(organization_id)
        await self._organizations.users.lock(user_id)
        workspaces = WorkspaceRepository(self._db)
        await workspaces.lock(workspace_id)
        if await workspaces.get_organization_id(workspace_id) != organization_id:
            raise WorkspaceNotFoundError(workspace_id)
        if user_id not in await self._organizations.users.get_active_ids([user_id]):
            raise NotAuthorizedError
        if await self._organizations.members.active_role(organization_id, user_id) in MANAGEMENT_ROLES:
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
    "VisibleWorkspaceScope",
    "WorkspaceAccess",
    "has_workspace_management_access",
    "require_workspace_management_access",
    "resolve_visible_workspace",
    "resolve_visible_workspace_scope",
    "resolve_workspace_in_organization",
]
