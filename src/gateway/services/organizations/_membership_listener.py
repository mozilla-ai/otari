"""The domain that changes membership calls it and never imports the domain that implements it."""

import uuid
from collections.abc import Collection, Sequence
from typing import Protocol

from gateway.models.tenancy import MANAGEMENT_ROLES, OrganizationMember, WorkspaceMember
from gateway.repositories.tenancy import OrganizationMemberRepository, WorkspaceMemberRepository, WorkspaceRepository


class MembershipListener(Protocol):
    """An implementation must not commit or roll back: the caller owns the transaction, so a refused
    change takes the listener's writes with it.
    """

    async def member_joined(self, member: WorkspaceMember) -> None: ...

    async def member_removed(self, member: WorkspaceMember) -> None: ...

    async def member_role_changed(self, member: WorkspaceMember) -> None: ...

    async def organization_member_changed(
        self, membership: OrganizationMember, workspace_ids: Sequence[uuid.UUID]
    ) -> None: ...

    async def workspace_deleted(self, workspace_id: uuid.UUID, member_ids: Sequence[uuid.UUID]) -> None: ...

    async def member_lost_workspaces(self, user_id: uuid.UUID, workspace_ids: Sequence[uuid.UUID]) -> None: ...

    async def account_deleted(self, member_ids: Sequence[uuid.UUID]) -> None: ...


class MembershipListeners:
    def __init__(self, *listeners: MembershipListener) -> None:
        self._listeners = listeners

    async def member_joined(self, member: WorkspaceMember) -> None:
        for listener in self._listeners:
            await listener.member_joined(member)

    async def member_removed(self, member: WorkspaceMember) -> None:
        for listener in self._listeners:
            await listener.member_removed(member)

    async def member_role_changed(self, member: WorkspaceMember) -> None:
        for listener in self._listeners:
            await listener.member_role_changed(member)

    async def organization_member_changed(
        self, membership: OrganizationMember, workspace_ids: Sequence[uuid.UUID]
    ) -> None:
        for listener in self._listeners:
            await listener.organization_member_changed(membership, workspace_ids)

    async def workspace_deleted(self, workspace_id: uuid.UUID, member_ids: Sequence[uuid.UUID]) -> None:
        for listener in self._listeners:
            await listener.workspace_deleted(workspace_id, member_ids)

    async def member_lost_workspaces(self, user_id: uuid.UUID, workspace_ids: Sequence[uuid.UUID]) -> None:
        for listener in self._listeners:
            await listener.member_lost_workspaces(user_id, workspace_ids)

    async def account_deleted(self, member_ids: Sequence[uuid.UUID]) -> None:
        for listener in self._listeners:
            await listener.account_deleted(member_ids)


__all__ = ["MembershipListener", "MembershipListeners"]


class OrganizationReach:
    def __init__(
        self,
        workspaces: WorkspaceRepository,
        members: WorkspaceMemberRepository,
        organization_members: OrganizationMemberRepository,
    ) -> None:
        self._workspaces = workspaces
        self._members = members
        self._organization_members = organization_members

    async def organizations_of(self, workspace_ids: Collection[uuid.UUID]) -> set[uuid.UUID]:
        return await self._workspaces.get_organization_ids(workspace_ids)

    async def people_of(self, member_ids: Collection[uuid.UUID]) -> list[uuid.UUID]:
        return await self._members.user_ids_for_members(member_ids)

    async def still_reaching(
        self, organization_id: uuid.UUID, user_ids: Collection[uuid.UUID], *, losing: Collection[uuid.UUID]
    ) -> set[uuid.UUID]:
        """Memberships are locked first, so two removals of one person from two workspaces at once
        decide one after the other.
        """
        if not user_ids:
            return set()
        await self._organization_members.lock_for_users(organization_id, user_ids)
        kept = [
            workspace_id
            for workspace_id in await self._workspaces.get_ids_by_organization(organization_id)
            if workspace_id not in losing
        ]
        reaching = {user_id for _, user_id in await self._members.get_active_pairs(kept, user_ids)}
        return reaching | await self._organization_members.active_with_roles(
            organization_id, set(user_ids) - reaching, MANAGEMENT_ROLES
        )
