import uuid
from collections.abc import Sequence
from datetime import UTC, datetime

from gateway.models.tenancy import OrganizationMember, WorkspaceMember
from gateway.repositories.traces import TracesRepositories


class TraceMembershipListener:
    """Nobody reads a departed member's content; reading through a share also checks the owner's
    membership.
    """

    def __init__(self, repositories: TracesRepositories) -> None:
        self._repositories = repositories

    async def member_joined(self, member: WorkspaceMember) -> None: ...

    async def member_removed(self, member: WorkspaceMember) -> None:
        # The lock a share's making takes, so one being made now waits for this, then refuses.
        await self._repositories.erasures.lock([str(member.user_id)])
        await self._repositories.shares.revoke_by([member.workspace_id], member.user_id, datetime.now(UTC))

    async def member_role_changed(self, member: WorkspaceMember) -> None: ...

    async def organization_member_changed(
        self, membership: OrganizationMember, workspace_ids: Sequence[uuid.UUID]
    ) -> None: ...

    async def workspace_deleted(self, workspace_id: uuid.UUID, member_ids: Sequence[uuid.UUID]) -> None: ...

    async def member_lost_workspaces(self, user_id: uuid.UUID, workspace_ids: Sequence[uuid.UUID]) -> None:
        """Ends the shares in these workspaces so regaining access revives none."""
        await self._repositories.erasures.lock([str(user_id)])
        await self._repositories.shares.revoke_by(workspace_ids, user_id, datetime.now(UTC))

    async def account_deleted(self, member_ids: Sequence[uuid.UUID]) -> None: ...
