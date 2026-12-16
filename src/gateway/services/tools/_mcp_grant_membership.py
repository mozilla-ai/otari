import uuid
from collections.abc import Collection, Sequence
from datetime import UTC, datetime
from typing import Protocol

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.tenancy import OrganizationMember, WorkspaceMember
from gateway.repositories.tools import (
    McpOAuthFlowRepository,
    McpServerRequestRepository,
    McpUserConnectionRepository,
    WorkspaceMcpServerGrantRepository,
    WorkspaceMcpServerRepository,
)
from gateway.services.tools._mcp_connections import (
    MAX_BACKGROUND_REVOCATIONS,
    collect_revocations,
    revoke_in_background,
)


class McpOrganizationReach(Protocol):
    async def organizations_of(self, workspace_ids: Collection[uuid.UUID]) -> set[uuid.UUID]: ...

    async def people_of(self, member_ids: Collection[uuid.UUID]) -> list[uuid.UUID]: ...

    async def still_reaching(
        self, organization_id: uuid.UUID, user_ids: Collection[uuid.UUID], *, losing: Collection[uuid.UUID]
    ) -> set[uuid.UUID]: ...


class McpGrantMembershipListener:
    """A grant outliving its membership would reappear on re-invite, so regaining access revives
    none.
    """

    def __init__(self, uow: UnitOfWork, reach: McpOrganizationReach) -> None:
        self._reach = reach
        self._grants = WorkspaceMcpServerGrantRepository(uow)
        self._servers = WorkspaceMcpServerRepository(uow)
        self._connections = McpUserConnectionRepository(uow)
        self._flows = McpOAuthFlowRepository(uow)
        self._requests = McpServerRequestRepository(uow)

    async def _remove(self, user_id: uuid.UUID, workspace_ids: Sequence[uuid.UUID]) -> None:
        server_ids = await self._servers.ids_in_workspaces(workspace_ids)
        server_ids += await self._organization_servers_lost(user_id, workspace_ids)
        await self._revoke_after_commit(server_ids=server_ids, user_ids=[str(user_id)])
        await self._grants.remove_for_user_in_workspaces(str(user_id), workspace_ids)
        await self._connections.remove_for_user_on_servers(str(user_id), server_ids)
        await self._flows.remove_for_user(str(user_id), server_ids)
        await self._flows.remove_for_user_in_workspaces(str(user_id), workspace_ids)
        await self._requests.withdraw_for_requester(user_id, workspace_ids, at=datetime.now(UTC))

    async def _organization_servers_lost(
        self, user_id: uuid.UUID, workspace_ids: Sequence[uuid.UUID]
    ) -> list[uuid.UUID]:
        lost: list[uuid.UUID] = []
        for organization_id in await self._reach.organizations_of(workspace_ids):
            shared = await self._servers.ids_of_organization(organization_id)
            if shared and user_id not in await self._reach.still_reaching(
                organization_id, [user_id], losing=workspace_ids
            ):
                lost += shared
        return lost

    async def _revoke_after_commit(
        self,
        *,
        server_ids: Sequence[uuid.UUID],
        user_ids: Collection[str] | None = None,
        shared: bool = False,
        budget: int = MAX_BACKGROUND_REVOCATIONS,
    ) -> int:
        """The change may still roll back, so nothing is sent before it commits."""
        if not server_ids:
            return budget
        revocations, unread, read = await collect_revocations(
            self._connections,
            self._servers,
            server_ids=server_ids,
            user_ids=user_ids,
            shared=shared,
            limit=budget,
        )
        if revocations or unread:
            self._connections.after_commit(lambda: revoke_in_background(revocations, unread=unread))
        return max(budget - read, 0)

    async def member_joined(self, member: WorkspaceMember) -> None: ...

    async def member_removed(self, member: WorkspaceMember) -> None:
        await self._remove(member.user_id, [member.workspace_id])

    async def member_role_changed(self, member: WorkspaceMember) -> None: ...

    async def organization_member_changed(
        self, membership: OrganizationMember, workspace_ids: Sequence[uuid.UUID]
    ) -> None: ...

    async def workspace_deleted(self, workspace_id: uuid.UUID, member_ids: Sequence[uuid.UUID]) -> None:
        """The workspace's servers go with it and their tokens are revoked once it commits. A member
        for whom it was the last way into the organization loses their sign-ins too.
        """
        budget = await self._revoke_after_commit(
            server_ids=await self._servers.ids_in_workspaces([workspace_id]), shared=True
        )
        people = await self._reach.people_of(member_ids)
        for organization_id in await self._reach.organizations_of([workspace_id]):
            shared = await self._servers.ids_of_organization(organization_id)
            if not shared or not people:
                continue
            staying = await self._reach.still_reaching(organization_id, people, losing=[workspace_id])
            departing = [str(user_id) for user_id in people if user_id not in staying]
            budget = await self._revoke_after_commit(server_ids=shared, user_ids=departing, budget=budget)
            await self._connections.remove_for_users_on_servers(departing, shared)
            await self._flows.remove_for_users(departing, shared)

    async def member_lost_workspaces(self, user_id: uuid.UUID, workspace_ids: Sequence[uuid.UUID]) -> None:
        await self._remove(user_id, workspace_ids)

    async def account_deleted(self, member_ids: Sequence[uuid.UUID]) -> None: ...


__all__ = ["McpGrantMembershipListener"]
