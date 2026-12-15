"""Workspaces and their members.

Rehomed from the platform's ``WorkspaceService``, converted to async, with the
same two-level authorization model:

- creating and deleting a workspace is an organization owner/admin action,
- managing a workspace's members and settings is open to an organization
  owner/admin *or* to an owner/admin of that workspace,
- reading is open to any member of the workspace, plus organization
  owners/admins, who see every workspace in the organization.

Dropped on arrival, each with its own slice to arrive in: mixpanel tracking,
per-member budget-policy materialization, the Playground token anchor, and
organization guardrail provisioning. Their absence is why creation is a plain
two-row insert here.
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
    """Business logic for the workspace surface."""

    def __init__(
        self,
        db: AsyncSession,
        *,
        uow: UnitOfWork,
        membership_listener: MembershipListener,
    ):
        """Build the service on a session and a Unit of Work over it, which the listener writes through."""
        self.db = db
        self._uow = uow
        self.workspaces = WorkspaceRepository(db)
        self.members = WorkspaceMemberRepository(db)
        self.organizations = OrganizationService(db, membership_listener=None)
        self._membership_listener = membership_listener

    # ------------------------------------------------------------------
    # Scoping and authorization
    # ------------------------------------------------------------------

    async def _active_organization(self, user: User) -> Organization:
        return await self.organizations.get_active_organization_for_user(user)

    async def workspace_in_active_organization(self, *, user: User, workspace_id: uuid.UUID) -> Workspace:
        """Resolve a workspace the caller may see, or raise not-found.

        Delegates to ``services.tenancy.authorization``, shared with
        the budgets domain (``WorkspaceAccess``) so the visibility rule is defined
        once.
        """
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
        """The body of the above, for a caller that already resolved the organization.

        ``delete_workspace`` needs the organization for its own checks, and
        resolving it twice cost an extra round trip plus a second membership read
        on a path that already does several.
        """
        return await authorization.resolve_workspace_in_organization(
            self.db,
            user=user,
            workspace_id=workspace_id,
            organization=organization,
            organizations=self.organizations,
        )

    @staticmethod
    def _validated_role(role: str) -> str:
        """Reject an unknown role before it is stored.

        The role arrives as a query parameter and lands on a table model, and
        SQLModel skips validation when constructing a table instance, so nothing
        else between the request and the row checks it.
        """
        if role not in WORKSPACE_MEMBER_ROLES:
            raise InvalidRoleError(role, WORKSPACE_MEMBER_ROLES)
        return role

    @staticmethod
    def _validated_name(name: str | None) -> str:
        """Reject a null or blank workspace name for the same reason as a role.

        ``name`` also lands on a table model, and the column is NOT NULL with no
        minimum length, so an explicit ``null`` reached the database as an
        integrity error and an empty string stored a nameless workspace.
        """
        trimmed = (name or "").strip()
        if not trimmed:
            raise WorkspaceNameRequiredError
        return trimmed

    async def _require_workspace_management_access(self, *, user: User, workspace: Workspace) -> None:
        """Allow an organization owner/admin, or an owner/admin of this workspace.

        Delegates to ``services.tenancy.authorization``, shared with
        the budgets domain (``WorkspaceAccess``) so the management rule is defined
        once. Private: `services.tenancy.org_provider_key_service` needs the
        same rule for workspace-scoped provider-key overrides and model
        restrictions, and calls ``authorization.require_workspace_management_access``
        directly rather than through this instance method, so there is one
        shared entry point rather than two.
        """
        await authorization.require_workspace_management_access(
            self.db,
            user=user,
            workspace=workspace,
            organizations=self.organizations,
        )

    async def _require_still_managing(self, *, user: User, workspace: Workspace) -> None:
        """Ask the management rule again after a wait on a lock, from the rows as they stand now.

        A membership mutation holds the organization's or the workspace's lock while it commits, so
        a demotion that held it has committed by the time a waiter is granted it. The caller's
        memberships were read before that wait, and this session's copies of them predate it, so both
        are read from the rows here: the role the caller acted on may be gone.

        An organization membership that is no longer active is refused outright. Suspending someone
        ends their place in the organization but leaves their workspace rows active, and the workspace
        role those rows carry reaches the organization's workspaces only through that place.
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
        """Refuse a workspace role change or removal aimed at someone the caller does not outrank.

        An organization owner or admin manages every workspace whatever their workspace role, and
        the organization's own rule for their membership is that only an owner acts on an owner
        (``OrganizationService._validate_membership_update``). Their workspace membership follows
        the same order: a workspace role alone never reaches an organization owner or admin, an
        organization admin reaches an admin, and only an owner reaches an owner. Demoting one to
        Viewer turns off the keys they made here, and removing one turns off every key billed to
        them here.

        Callers must hold the workspace's lock. Every write that changes an active organization
        role, or makes a membership active or ends one (a role change, a restore, a removal, an
        admission and an accepted invitation), locks all of the organization's workspaces before it
        writes, so the roles read here are the ones that commit. Joining through a verified domain
        locks none, and grants only Member or Viewer.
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
        """Ask the organization management rule again after a wait on a lock, from the rows as they stand now.

        Only the organization's role counts. Deleting a workspace is an organization owner or admin
        action, and a workspace role can never stand in for it: creation makes its creator the
        workspace owner, so a demoted admin holding a workspace role of their own would otherwise
        delete a workspace the organization no longer lets them manage.
        """
        if await self.organizations.members.active_role(organization.id, user.id) in MANAGEMENT_ROLES:
            return
        raise NotAuthorizedError

    # ------------------------------------------------------------------
    # Workspace lifecycle
    # ------------------------------------------------------------------

    async def create_workspace(self, *, user: User, workspace_create: WorkspaceCreate) -> WorkspacePublic:
        """Create a workspace in the caller's organization, with them as its owner."""
        organization = await self._active_organization(user)
        await self.organizations.require_active_organization_management_access(
            user=user,
            organization=organization,
        )

        name = self._validated_name(workspace_create.name)
        if await self.workspaces.get_by_organization_and_name(organization.id, name) is not None:
            raise WorkspaceAlreadyExistsError(name)

        # The pre-check above races the insert, so the unique constraint is what
        # actually decides. Without this the loser of that race answers 500
        # instead of the 409 the pre-check would have given it.
        try:
            async with self._uow:
                workspace = await self.workspaces.create_workspace(
                    name=name,
                    description=workspace_create.description,
                    organization_id=organization.id,
                    created_by_user_id=user.id,
                )
                member = await self.members.create(workspace_id=workspace.id, user_id=user.id, role="owner")
                # No-op today: a workspace this fresh has no defaults of its own yet.
                # Called anyway so every WorkspaceMember-creating path materializes
                # the same way, rather than three of four doing it and this one
                # relying on being first.
                await self._membership_listener.member_joined(member)
        except IntegrityError:
            raise WorkspaceAlreadyExistsError(name) from None

        return WorkspacePublic.model_validate(workspace)

    async def get_workspace(self, *, user: User, workspace_id: uuid.UUID) -> WorkspacePublic:
        """Return one workspace the caller may see."""
        workspace = await self.workspace_in_active_organization(user=user, workspace_id=workspace_id)
        return WorkspacePublic.model_validate(workspace)

    async def list_workspaces(self, *, user: User, skip: int = 0, limit: int = 100) -> WorkspacesPublic:
        """List the workspaces the caller may see in their organization.

        Organization owners and admins see all of them; everyone else sees the
        ones they are a member of. The same breadth rule as
        ``authorization.resolve_visible_workspace_scope``, re-derived here
        rather than delegated to it: that resolver returns an unpaged
        workspace-id list for the member case, while this method needs
        ``skip``/``limit`` pushed into the repository query. Keep the two in
        agreement.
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
            # Re-ordered to the page's own order: the membership rows are paged
            # by created_at, but `get_by_ids` resolves them with no ORDER BY, so
            # the page held the right workspaces in an arbitrary sequence and a
            # caller reading two pages could not tell where one ended.
            resolved = await self.workspaces.get_by_ids([row.workspace_id for row in member_rows])
            by_id = {workspace.id: workspace for workspace in resolved}
            workspaces = [by_id[row.workspace_id] for row in member_rows if row.workspace_id in by_id]

        return WorkspacesPublic(
            data=[WorkspacePublic.model_validate(workspace) for workspace in workspaces],
            count=count,
        )

    async def require_management_access(self, *, user: User, workspace_id: uuid.UUID) -> None:
        """Refuse unless ``user`` manages this workspace of their active organization.

        Raises the workspace's not-found error for a workspace outside it, and the
        management error for a member who does not manage it.
        """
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
        """Rename a workspace, change its description, or turn one of its trace content or MCP switches on or off.

        Turning trace content or tool output off calls ``stop_content``, so nothing taken in before the
        switch is stored after it. The order is the rule: only once the caller is
        known to manage the workspace; before the switch, so a failure there changes
        nothing; and again after it, for an export that read the switch on in between.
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

        try:
            async with self._uow:
                updated = await self.workspaces.update_workspace(workspace, update_data)
        except IntegrityError:
            raise WorkspaceAlreadyExistsError(str(update_data.get("name", workspace.name))) from None
        if narrows and stop_content is not None:
            await stop_content(workspace.id)
        return WorkspacePublic.model_validate(updated)

    async def delete_workspace(self, *, user: User, workspace_id: uuid.UUID) -> None:
        """Delete a workspace. Members ride the database cascade.

        The last one cannot go: every creation path provisions a workspace
        because an organization without one has no usable surface, and nothing
        would provision a replacement for an organization that already exists.

        Nor can one that still holds request-plane rows. Those foreign keys are
        ON DELETE RESTRICT, so the database refuses; without the guard below the
        refusal reached the client as a 500 rather than as the conflict it is.

        The workspace and its memberships are announced to the membership
        listener first, in the same transaction, so whatever else is keyed on
        them goes at the same time.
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
                # Serialized on the parent row before the count, because the count and
                # the delete are otherwise read-then-write with no unique index behind
                # them: two concurrent deletes both read two remaining and both commit,
                # leaving the organization with none. See ``OrganizationRepository.lock``.
                await self.organizations.organizations.lock(organization.id)
                # A demotion holds that lock until it commits, so it has landed by now:
                # the organization role above may be gone.
                await self._require_still_managing_organization(user=user, organization=organization)
                _, remaining = await self.workspaces.get_by_organization(organization.id, limit=1)
                if remaining <= 1:
                    raise LastWorkspaceError

                # The same lock every membership-creation path takes. Without it a member
                # added concurrently lands after this snapshot, rides the cascade, and
                # leaves an orphaned ceiling behind.
                await self.workspaces.lock(workspace_id)

                member_ids = await self.members.ids_for_workspace(workspace_id)
                await self._membership_listener.workspace_deleted(workspace_id, member_ids)
                await self.workspaces.delete_workspace(workspace)
        except IntegrityError as exc:
            # Checking first would be a race and four more queries; the database
            # already knows, so let it answer and translate what it says. The
            # rollback takes the ceiling deletes back with it, so a refused
            # delete leaves the workspace exactly as it was.
            if await self._held_by_vector_stores(exc, [workspace_id]):
                raise WorkspaceHoldsVectorStoresError from None
            raise WorkspaceInUseError from None

    async def _held_by_vector_stores(self, refusal: IntegrityError, workspace_ids: list[uuid.UUID]) -> bool:
        """Whether a refused delete was refused because of vector stores.

        PostgreSQL names the constraint. SQLite names none, so the stores are
        looked for once the refused delete has rolled back.
        """
        constraint = database_refusal(refusal)[1]
        if constraint is not None:
            return constraint == VECTOR_STORE_WORKSPACE_FK
        async with self._uow:
            return await VectorStoreRepository(self._uow).any_in_workspaces(workspace_ids)

    # ------------------------------------------------------------------
    # Membership
    # ------------------------------------------------------------------

    async def list_members(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID,
        skip: int = 0,
        limit: int = 100,
    ) -> WorkspaceMembersPublic:
        """List a workspace's members. Any member of the workspace may read it."""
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
        """Add an existing organization member to a workspace.

        Membership of the organization is a precondition, not something this
        grants: a workspace cannot be a back door into the tenant.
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
            # Serialized against a concurrent `BudgetService.create_member_policy`
            # on this workspace, via the same row lock it takes: without it, this
            # read of the current defaults and that one's read of the current
            # members can each run before the other's write commits, and the new
            # member gets neither.
            await self.workspaces.lock(workspace.id)
            await self._require_still_managing(user=user, workspace=workspace)

            # As in create_workspace: the pre-check races the insert, and the database
            # is what actually decides. ``add`` reports a concurrent add as a duplicate
            # and a concurrent delete as a missing workspace.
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
        """Change a workspace member's role.

        An organization owner's or admin's role here is changed only by a caller who outranks them
        in the organization; see ``_require_outranks_organization_manager``.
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
        """Remove a member from a workspace. Idempotent.

        An organization owner or admin is removed only by a caller who outranks them in the
        organization; see ``_require_outranks_organization_manager``.
        """
        workspace = await self.workspace_in_active_organization(user=user, workspace_id=workspace_id)
        await self._require_workspace_management_access(user=user, workspace=workspace)

        member = await self.members.get_by_workspace_and_user(workspace.id, user_id)
        if member is None:
            return

        async with self._uow:
            # The key write routes take the same lock before checking membership,
            # so a key minted or re-enabled while this runs cannot outlive it.
            await self.workspaces.lock(workspace.id)
            await self._require_still_managing(user=user, workspace=workspace)
            await self._require_outranks_organization_manager(user=user, workspace=workspace, target_user_id=user_id)
            await self._membership_listener.member_removed(member)
            await self.members.delete(member)


__all__ = ["WorkspaceService"]
