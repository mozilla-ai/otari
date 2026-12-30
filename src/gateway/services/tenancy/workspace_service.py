"""Creating and deleting a workspace is organization owner/admin only; members and settings need
those or a workspace owner/admin; reads need membership.
"""

import uuid
from collections.abc import Awaitable, Callable

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.database import database_refusal
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.organizations_exceptions import (
    InvalidRoleError,
    LastWorkspaceError,
    NotAnOrganizationMemberError,
    NotAuthorizedError,
    WorkspaceAlreadyExistsError,
    WorkspaceHoldsVectorStoresError,
    WorkspaceInUseError,
    WorkspaceMemberAlreadyExistsError,
    WorkspaceMemberNotFoundError,
    WorkspaceNameRequiredError,
    WorkspaceNotFoundError,
)
from gateway.models.tenancy import (
    MANAGEMENT_ROLES,
    WORKSPACE_MEMBER_ROLES,
    Organization,
    User,
    Workspace,
    WorkspaceCreate,
    WorkspaceMemberPublic,
    WorkspaceMembersPublic,
    WorkspaceMemberUpdate,
    WorkspacePublic,
    WorkspacesPublic,
    WorkspaceUpdate,
)
from gateway.models.vector_stores import VECTOR_STORE_WORKSPACE_FK
from gateway.repositories.tenancy import WorkspaceMemberRepository, WorkspaceRepository
from gateway.repositories.vector_stores.vector_store_repository import VectorStoreRepository
from gateway.services.organizations import MembershipListener
from gateway.services.tenancy import authorization
from gateway.services.tenancy.organization_service import OrganizationService


class WorkspaceService:
    def __init__(
        self,
        db: AsyncSession,
        *,
        uow: UnitOfWork,
        membership_listener: MembershipListener,
    ):
        self.db = db
        self._uow = uow
        self.workspaces = WorkspaceRepository(db)
        self.members = WorkspaceMemberRepository(db)
        self.organizations = OrganizationService(db, membership_listener=None)
        self._membership_listener = membership_listener

    async def _active_organization(self, user: User) -> Organization:
        return await self.organizations.get_active_organization_for_user(user)

    async def workspace_in_active_organization(self, *, user: User, workspace_id: uuid.UUID) -> Workspace:
        return await authorization.resolve_visible_workspace(
            self.db,
            user=user,
            workspace_id=workspace_id,
            organizations=self.organizations,
        )

    async def _workspace_in_organization(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID,
        organization: Organization,
    ) -> Workspace:
        return await authorization.resolve_workspace_in_organization(
            self.db,
            user=user,
            workspace_id=workspace_id,
            organization=organization,
            organizations=self.organizations,
        )

    @staticmethod
    def _validated_role(role: str) -> str:
        """The role arrives as a query parameter and lands on a table model, and SQLModel skips
        validation when constructing a table instance, so nothing else checks it.
        """
        if role not in WORKSPACE_MEMBER_ROLES:
            raise InvalidRoleError(role, WORKSPACE_MEMBER_ROLES)
        return role

    @staticmethod
    def _validated_name(name: str | None) -> str:
        """``name`` lands on a table model with a NOT NULL column and no minimum length, so an
        explicit null would be an integrity error and an empty string a nameless workspace.
        """
        trimmed = (name or "").strip()
        if not trimmed:
            raise WorkspaceNameRequiredError
        return trimmed

    async def _require_workspace_management_access(self, *, user: User, workspace: Workspace) -> None:
        await authorization.require_workspace_management_access(
            self.db,
            user=user,
            workspace=workspace,
            organizations=self.organizations,
        )

    async def _require_still_managing(self, *, user: User, workspace: Workspace) -> None:
        """Both memberships are read from rows because this session's copies predate the lock wait;
        an inactive organization membership is refused outright.
        """
        organization_role = await self.organizations.members.active_role(workspace.organization_id, user.id)
        if organization_role is None:
            raise NotAuthorizedError
        if organization_role in MANAGEMENT_ROLES:
            return
        if await self.members.active_role(workspace.id, user.id) in MANAGEMENT_ROLES:
            return
        raise NotAuthorizedError

    async def _require_outranks_organization_manager(
        self, *, user: User, workspace: Workspace, target_user_id: uuid.UUID
    ) -> None:
        """A workspace role alone never reaches an organization owner or admin; callers must hold
        the workspace's lock.
        """
        target_role = await self.organizations.members.active_role(workspace.organization_id, target_user_id)
        if target_role not in MANAGEMENT_ROLES:
            return
        caller_role = await self.organizations.members.active_role(workspace.organization_id, user.id)
        if target_role == "owner" and caller_role != "owner":
            raise NotAuthorizedError(
                "Only an organization owner can change an organization owner's workspace role or remove them"
                " from a workspace"
            )
        if caller_role not in MANAGEMENT_ROLES:
            raise NotAuthorizedError(
                "Only an organization owner or admin can change an organization admin's workspace role or"
                " remove them from a workspace"
            )

    async def _require_still_managing_organization(self, *, user: User, organization: Organization) -> None:
        """Only the organization's role counts, so a demoted admin cannot delete a workspace through
        their workspace role.
        """
        if await self.organizations.members.active_role(organization.id, user.id) in MANAGEMENT_ROLES:
            return
        raise NotAuthorizedError

    async def create_workspace(self, *, user: User, workspace_create: WorkspaceCreate) -> WorkspacePublic:
        organization = await self._active_organization(user)
        await self.organizations.require_active_organization_management_access(
            user=user,
            organization=organization,
        )

        name = self._validated_name(workspace_create.name)
        if await self.workspaces.get_by_organization_and_name(organization.id, name) is not None:
            raise WorkspaceAlreadyExistsError(name)

        # The pre-check races the insert, so the unique constraint decides; without this the loser
        # answers 500 instead of 409.
        try:
            async with self._uow:
                workspace = await self.workspaces.create_workspace(
                    name=name,
                    description=workspace_create.description,
                    organization_id=organization.id,
                    created_by_user_id=user.id,
                )
                member = await self.members.create(workspace_id=workspace.id, user_id=user.id, role="owner")
                # No-op today, called anyway so every WorkspaceMember-creating path materializes the
                # same way.
                await self._membership_listener.member_joined(member)
        except IntegrityError:
            raise WorkspaceAlreadyExistsError(name) from None

        return WorkspacePublic.model_validate(workspace)

    async def get_workspace(self, *, user: User, workspace_id: uuid.UUID) -> WorkspacePublic:
        workspace = await self.workspace_in_active_organization(user=user, workspace_id=workspace_id)
        return WorkspacePublic.model_validate(workspace)

    async def list_workspaces(self, *, user: User, skip: int = 0, limit: int = 100) -> WorkspacesPublic:
        """Re-derived rather than delegated to ``authorization.resolve_visible_workspace_scope``
        because this pages in the query; keep the two in agreement.
        """
        organization = await self._active_organization(user)

        membership = await self.organizations.members.get_active_by_organization_and_user(organization.id, user.id)
        sees_every_workspace = membership is not None and membership.role in MANAGEMENT_ROLES

        if sees_every_workspace:
            workspaces, count = await self.workspaces.get_by_organization(organization.id, skip=skip, limit=limit)
        else:
            member_rows, count = await self.members.get_workspaces_for_user(
                user_id=user.id,
                organization_id=organization.id,
                skip=skip,
                limit=limit,
            )
            # Re-ordered to the page's order: membership rows are paged by created_at but
            # `get_by_ids` has no ORDER BY, so pages would hold the right workspaces in arbitrary
            # order.
            resolved = await self.workspaces.get_by_ids([row.workspace_id for row in member_rows])
            by_id = {workspace.id: workspace for workspace in resolved}
            workspaces = [by_id[row.workspace_id] for row in member_rows if row.workspace_id in by_id]

        return WorkspacesPublic(
            data=[WorkspacePublic.model_validate(workspace) for workspace in workspaces],
            count=count,
        )

    async def require_management_access(self, *, user: User, workspace_id: uuid.UUID) -> None:
        workspace = await self.workspace_in_active_organization(user=user, workspace_id=workspace_id)
        await self._require_workspace_management_access(user=user, workspace=workspace)

    async def update_workspace(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID,
        workspace_update: WorkspaceUpdate,
        stop_content: Callable[[uuid.UUID], Awaitable[None]] | None = None,
    ) -> WorkspacePublic:
        """Turning trace content or tool output off calls ``stop_content`` before the switch so a
        failure changes nothing, and again after for a racing export.
        """
        workspace = await self.workspace_in_active_organization(user=user, workspace_id=workspace_id)
        await self._require_workspace_management_access(user=user, workspace=workspace)
        narrows = workspace_update.trace_content_enabled is False or workspace_update.trace_content_tool_output is False
        if narrows and stop_content is not None:
            await stop_content(workspace.id)

        update_data = workspace_update.model_dump(exclude_unset=True)
        for switch in ("trace_content_enabled", "trace_content_tool_output", "request_mcp_servers_allowed"):
            if update_data.get(switch, False) is None:
                del update_data[switch]
        if "name" in update_data:
            new_name = self._validated_name(update_data["name"])
            update_data["name"] = new_name
            if new_name != workspace.name:
                clash = await self.workspaces.get_by_organization_and_name(workspace.organization_id, new_name)
                if clash is not None:
                    raise WorkspaceAlreadyExistsError(new_name)

        # Read now: a rollback expires the row, and an async session cannot reload it on access.
        attempted_name = str(update_data.get("name", workspace.name))
        try:
            async with self._uow:
                await self.workspaces.lock(workspace.id)
                await self._require_still_managing(user=user, workspace=workspace)
                current = await self.workspaces.get_as_stored(workspace.id)
                if current is None:
                    raise WorkspaceNotFoundError(workspace_id)
                if "name" in update_data and update_data["name"] != current.name:
                    clash = await self.workspaces.get_by_organization_and_name(
                        current.organization_id, update_data["name"]
                    )
                    if clash is not None:
                        raise WorkspaceAlreadyExistsError(update_data["name"])
                updated = await self.workspaces.update_workspace(current, update_data)
        except IntegrityError:
            raise WorkspaceAlreadyExistsError(attempted_name) from None
        if narrows and stop_content is not None:
            await stop_content(workspace.id)
        return WorkspacePublic.model_validate(updated)

    async def delete_workspace(self, *, user: User, workspace_id: uuid.UUID) -> None:
        """The last workspace cannot go, since nothing would provision a replacement; ``ON DELETE
        RESTRICT`` on request-plane rows reports a conflict.
        """
        organization = await self._active_organization(user)
        await self.organizations.require_active_organization_management_access(
            user=user,
            organization=organization,
        )
        workspace = await self._workspace_in_organization(
            user=user,
            workspace_id=workspace_id,
            organization=organization,
        )

        try:
            async with self._uow:
                # Serialized on the parent row before the count, since two concurrent deletes could
                # both read two remaining and leave none.
                await self.organizations.organizations.lock(organization.id)
                # A demotion holds that lock until it commits, so it has landed by now and the
                # organization role above may be gone.
                await self._require_still_managing_organization(user=user, organization=organization)
                _, remaining = await self.workspaces.get_by_organization(organization.id, limit=1)
                if remaining <= 1:
                    raise LastWorkspaceError

                # The same lock every membership-creation path takes; without it a member added
                # concurrently lands after this snapshot, rides the cascade and leaves an orphaned
                # ceiling.
                await self.workspaces.lock(workspace_id)

                member_ids = await self.members.ids_for_workspace(workspace_id)
                await self._membership_listener.workspace_deleted(workspace_id, member_ids)
                await self.workspaces.delete_workspace(workspace)
        except IntegrityError as exc:
            # Let the database answer rather than checking first, which would race; the rollback
            # takes the ceiling deletes back, so a refused delete leaves the workspace as it was.
            if await self._held_by_vector_stores(exc, [workspace_id]):
                raise WorkspaceHoldsVectorStoresError from None
            raise WorkspaceInUseError from None

    async def _held_by_vector_stores(self, refusal: IntegrityError, workspace_ids: list[uuid.UUID]) -> bool:
        """PostgreSQL names the constraint; SQLite names none, so the stores are looked for once the
        refused delete has rolled back.
        """
        constraint = database_refusal(refusal)[1]
        if constraint is not None:
            return constraint == VECTOR_STORE_WORKSPACE_FK
        async with self._uow:
            return await VectorStoreRepository(self._uow).any_in_workspaces(workspace_ids)

    async def list_members(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID,
        skip: int = 0,
        limit: int = 100,
    ) -> WorkspaceMembersPublic:
        workspace = await self.workspace_in_active_organization(user=user, workspace_id=workspace_id)
        members, count = await self.members.get_by_workspace(workspace.id, skip=skip, limit=limit)
        return WorkspaceMembersPublic(
            data=[WorkspaceMemberPublic.model_validate(member) for member in members],
            count=count,
        )

    async def add_member(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
        role: str = "member",
    ) -> WorkspaceMemberPublic:
        """Organization membership is a precondition, not something this grants: a workspace cannot
        be a back door into the tenant.
        """
        workspace = await self.workspace_in_active_organization(user=user, workspace_id=workspace_id)
        await self._require_workspace_management_access(user=user, workspace=workspace)
        role = self._validated_role(role)

        if not await self.organizations.user_has_active_membership(
            organization_id=workspace.organization_id,
            user_id=user_id,
        ):
            raise NotAnOrganizationMemberError(user_id)

        if await self.members.get_by_workspace_and_user(workspace.id, user_id) is not None:
            raise WorkspaceMemberAlreadyExistsError(user_id)

        async with self._uow:
            # Serialized against `BudgetService.create_member_policy` via the same row lock, or the
            # new member could get neither the defaults nor the policy.
            await self.workspaces.lock(workspace.id)
            await self._require_still_managing(user=user, workspace=workspace)

            # The pre-check races the insert and the database decides; ``add`` reports a concurrent
            # add as a duplicate and a concurrent delete as a missing workspace.
            member = await self.members.add(workspace_id=workspace.id, user_id=user_id, role=role)
            await self._membership_listener.member_joined(member)
        return WorkspaceMemberPublic.model_validate(member)

    async def update_member_role(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
        role: str,
    ) -> WorkspaceMemberPublic:
        """An organization owner's or admin's workspace role is changed only by a caller who
        outranks them (``_require_outranks_organization_manager``).
        """
        workspace = await self.workspace_in_active_organization(user=user, workspace_id=workspace_id)
        await self._require_workspace_management_access(user=user, workspace=workspace)
        role = self._validated_role(role)

        member = await self.members.get_by_workspace_and_user(workspace.id, user_id)
        if member is None:
            raise WorkspaceMemberNotFoundError(workspace_id, user_id)

        async with self._uow:
            # As in remove_member: a key minted while a demotion runs cannot outlive it.
            await self.workspaces.lock(workspace.id)
            await self._require_still_managing(user=user, workspace=workspace)
            await self._require_outranks_organization_manager(user=user, workspace=workspace, target_user_id=user_id)
            updated = await self.members.update(member, WorkspaceMemberUpdate(role=role))
            await self._membership_listener.member_role_changed(updated)
        return WorkspaceMemberPublic.model_validate(updated)

    async def remove_member(self, *, user: User, workspace_id: uuid.UUID, user_id: uuid.UUID) -> None:
        """An organization owner or admin is removed only by a caller who outranks them
        (``_require_outranks_organization_manager``).
        """
        workspace = await self.workspace_in_active_organization(user=user, workspace_id=workspace_id)
        await self._require_workspace_management_access(user=user, workspace=workspace)

        member = await self.members.get_by_workspace_and_user(workspace.id, user_id)
        if member is None:
            return

        async with self._uow:
            # The key write routes take the same lock before checking membership, so a key minted or
            # re-enabled while this runs cannot outlive it.
            await self.workspaces.lock(workspace.id)
            await self._require_still_managing(user=user, workspace=workspace)
            await self._require_outranks_organization_manager(user=user, workspace=workspace, target_user_id=user_id)
            await self._membership_listener.member_removed(member)
            await self.members.delete(member)


__all__ = ["WorkspaceService"]
