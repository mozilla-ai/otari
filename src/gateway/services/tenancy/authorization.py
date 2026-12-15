"""Shared workspace-visibility and workspace-management checks.

This is a leaf module: it reaches :class:`OrganizationService`, and nothing in organizations reaches back.
Every check reads only active organization and workspace membership.
``User.is_superuser`` is deployment-operator status and is never consulted here.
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
    """Resolve a workspace the caller may see, in their active organization, or raise not-found.

    Visible to an organization owner/admin (who see every workspace in it), or
    an active member of the workspace itself. Every "may not see" case answers
    404 rather than 403: another organization's workspace, and a workspace in
    this organization the caller is not a member of, must be indistinguishable
    from one that does not exist.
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
    """The body of :func:`resolve_visible_workspace`, for an already-resolved organization.

    Split out because a caller that already paid for the organization lookup
    (``WorkspaceService.delete_workspace``, which needs it for its own checks
    too) should not pay for it twice.
    """
    workspace = await WorkspaceRepository(db).get(workspace_id)
    if workspace is None or workspace.organization_id != organization.id:
        raise WorkspaceNotFoundError(workspace_id)

    organization_membership = await organizations.members.get_active_by_organization_and_user(
        organization.id,
        user.id,
    )
    if organization_membership is not None and organization_membership.role in MANAGEMENT_ROLES:
        return workspace

    # Active-only: a suspended membership grants nothing.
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
    """Whether the caller is an organization owner/admin, or an owner/admin of this workspace.

    The predicate form is for a caller that has to *report* the answer rather
    than act on it, so a member who may see the workspace without managing it is
    told "not for you" instead of being refused. Everything else wants
    :func:`require_workspace_management_access`.
    """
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
    """Allow an organization owner/admin, or an owner/admin of this workspace."""
    if not await has_workspace_management_access(db, user=user, workspace=workspace, organizations=organizations):
        raise NotAuthorizedError


class WorkspaceAccess:
    """The workspace visibility and management checks, for a domain whose services do not hold the session."""

    def __init__(self, db: AsyncSession, organizations: OrganizationService) -> None:
        self._db = db
        self._organizations = organizations

    async def resolve_visible_workspace(self, *, user: User, workspace_id: uuid.UUID) -> Workspace:
        """See :func:`resolve_visible_workspace`."""
        return await resolve_visible_workspace(
            self._db, user=user, workspace_id=workspace_id, organizations=self._organizations
        )

    async def readable_workspaces(self, *, user: User, workspace_id: uuid.UUID | None) -> WorkspaceIds:
        """The workspaces a tenant-scoped read of this caller's active organization may cover.

        ``workspace_id`` narrows the scope and cannot widen it: a workspace the
        caller may not see raises ``WorkspaceNotFoundError``, whether it is in
        another organization or in this one. A caller in no workspace gets an
        empty scope rather than a refusal.

        Resolved per call rather than cached: a membership can be suspended or a
        role changed between two requests, and a cached scope goes stale in the
        unsafe direction.
        """
        if workspace_id is not None:
            # The full scope would also build the caller's unpaged workspace-id set,
            # which this branch discards, on every read the Activity page issues.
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
        """See :func:`require_workspace_management_access`."""
        await require_workspace_management_access(
            self._db, user=user, workspace=workspace, organizations=self._organizations
        )

    async def has_workspace_management_access(self, *, user: User, workspace: Workspace) -> bool:
        """See :func:`has_workspace_management_access`."""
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
        """Hold the organization, the identity and the workspace, then ask the management rule again.

        The order account deletion takes them in (organization, identity,
        workspace), so a write that stores a workspace credential and an account
        deletion that clears those credentials run one after the other: a
        deletion that commits first leaves no identity here, and one that
        waits clears what this write stored. Takes plain ids, since the caller
        may have released its session, which can expire what it read before.

        Raises:
            WorkspaceNotFoundError: the workspace was deleted meanwhile.
            NotAuthorizedError: the identity is gone or inactive, or no longer manages the workspace.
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
        """Take the workspace's row lock, so what is read and written against it runs as if serialized."""
        await WorkspaceRepository(self._db).lock(workspace_id)

    async def workspace_managers(self, workspace: Workspace) -> list[User]:
        """The active accounts that may manage a workspace: its own owners and admins, then its organization's."""
        user_ids = await WorkspaceMemberRepository(self._db).active_user_ids_with_roles(workspace.id, MANAGEMENT_ROLES)
        user_ids += await self._organizations.members.active_user_ids_with_roles(
            workspace.organization_id, MANAGEMENT_ROLES
        )
        ordered = list(dict.fromkeys(user_ids))
        accounts = {account.id: account for account in await self.people(ordered)}
        return [accounts[user_id] for user_id in ordered if user_id in accounts and accounts[user_id].is_active]

    async def people(self, user_ids: Collection[uuid.UUID]) -> list[User]:
        """The accounts these ids name."""
        return await UserRepository(self._db).get_by_ids(user_ids)


@dataclass(frozen=True)
class VisibleWorkspaceScope:
    """How much of one organization the caller may be shown.

    The set form of :func:`resolve_visible_workspace`, and deliberately the same
    rule: an owner or an admin sees every workspace in the organization, and
    everyone else sees the ones they actively belong to. Superuser status is
    not part of that rule (see the module docstring). It is meant to be the one
    place this breadth decision is stated, so a tenant-scoped read cannot
    invent a fifth answer to "how much of this organization is yours"; the
    workspace resolver and the organization's usage and routing reads go
    through it. ``WorkspaceService.list_workspaces`` still re-derives the same
    boolean inline rather than calling this, for pagination reasons noted on
    that method; keep the two in agreement until that is unified.

    ``workspace_ids`` is ``None`` for the whole organization rather than a list of
    every workspace in it, so the caller can express that as a predicate over
    ``organization_id`` and not an ``IN`` list that grows with the tenant. An
    *empty* list is a real answer and not an error: a member who belongs to no
    workspace yet may see nothing, which is an empty page rather than a refusal.

    Carries no SQL. Turning this into a WHERE clause is the reading route's job,
    because the tables a scope applies to are not this module's business.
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
    """Resolve how much of their active organization this caller may be shown.

    The organization is the caller's own ``active_organization_id``, put through
    ``get_active_organization_for_user``: a pointer with no live membership
    behind it falls back to the caller's oldest live membership, and raises
    when there is none. It is never taken from the request:
    a caller moves between organizations with ``POST /v1/organizations/me/switch``,
    which refuses an organization they hold no active membership in, so there is
    no parameter here for a cross-tenant read to travel on.
    """
    organization = await organizations.get_active_organization_for_user(user)
    membership = await organizations.members.get_active_by_organization_and_user(organization.id, user.id)
    # Not None: ``get_active_organization_for_user`` refuses without one.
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
