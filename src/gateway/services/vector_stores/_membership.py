import uuid
from collections.abc import Awaitable, Callable, Sequence

from gateway.models.tenancy import OrganizationMember, WorkspaceMember
from gateway.repositories.vector_stores import VectorStoreRepositories
from gateway.services.vector_stores._removals import keep_for_removals


class VectorStoreMembershipListener:
    """A workspace's connection goes with it by cascade, so what its waiting removals need is kept first.

    ``organization_of`` gives a workspace's organization. ``organization_workspaces``, given where a whole
    organization is deleted one workspace at a time, gives every workspace of it; its stores are then all locked in
    one id order on the first call. Without it only the deleted workspace's stores are locked.
    """

    def __init__(
        self,
        repositories: VectorStoreRepositories,
        organization_of: Callable[[uuid.UUID], Awaitable[uuid.UUID]],
        organization_workspaces: Callable[[uuid.UUID], Awaitable[Sequence[uuid.UUID]]] | None = None,
    ) -> None:
        self._repos = repositories
        self._organization_of = organization_of
        self._organization_workspaces = organization_workspaces

    async def member_joined(self, member: WorkspaceMember) -> None: ...

    async def member_removed(self, member: WorkspaceMember) -> None: ...

    async def member_role_changed(self, member: WorkspaceMember) -> None: ...

    async def organization_member_changed(
        self, membership: OrganizationMember, workspace_ids: Sequence[uuid.UUID]
    ) -> None: ...

    async def workspace_deleted(self, workspace_id: uuid.UUID, member_ids: Sequence[uuid.UUID]) -> None:
        # A store still there refuses the delete. One being deleted now is waited for, so its removal is seen.
        organization_id = await self._organization_of(workspace_id)
        workspaces = (
            [workspace_id]
            if self._organization_workspaces is None
            else await self._organization_workspaces(organization_id)
        )
        stores = await self._repos.stores.lock_in_workspaces(workspaces)
        if any(owner == workspace_id for _, owner in stores):
            return
        connection = await self._repos.connections.for_workspace_locked(workspace_id)
        if connection is not None:
            await keep_for_removals(self._repos, connection, organization_id)

    async def member_lost_workspaces(self, user_id: uuid.UUID, workspace_ids: Sequence[uuid.UUID]) -> None: ...

    async def account_deleted(self, member_ids: Sequence[uuid.UUID]) -> None: ...
