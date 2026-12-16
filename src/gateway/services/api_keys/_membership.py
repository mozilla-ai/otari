import uuid
from collections.abc import Sequence

from gateway.models.api_keys import DisabledReason
from gateway.models.tenancy import OrganizationMember, WorkspaceMember
from gateway.repositories.api_keys import ApiKeyRepositories

_VIEWER = "viewer"


class ApiKeyMembershipListener:
    """A demotion to viewer disables only keys the member created; keys an operator issued or of
    unrecorded origin are left alone.
    """

    def __init__(self, repositories: ApiKeyRepositories) -> None:
        self._keys = repositories.keys

    async def member_joined(self, member: WorkspaceMember) -> None: ...

    async def member_removed(self, member: WorkspaceMember) -> None:
        await self._keys.disable_owned_in_workspaces_with_reason(
            str(member.user_id), [member.workspace_id], self_service_only=False, reason=DisabledReason.OPERATOR
        )

    async def member_role_changed(self, member: WorkspaceMember) -> None:
        if member.role == _VIEWER:
            await self._keys.disable_owned_in_workspaces(
                str(member.user_id), [member.workspace_id], self_service_only=True
            )

    async def organization_member_changed(
        self, membership: OrganizationMember, workspace_ids: Sequence[uuid.UUID]
    ) -> None:
        if membership.status == "suspended":
            await self._keys.disable_owned_in_workspaces_with_reason(
                str(membership.user_id), workspace_ids, self_service_only=False, reason=DisabledReason.OPERATOR
            )
        elif membership.role == _VIEWER:
            await self._keys.disable_owned_in_workspaces(str(membership.user_id), workspace_ids, self_service_only=True)

    async def workspace_deleted(self, workspace_id: uuid.UUID, member_ids: Sequence[uuid.UUID]) -> None:
        """Nothing: a workspace that still holds keys cannot be deleted."""

    async def member_lost_workspaces(self, user_id: uuid.UUID, workspace_ids: Sequence[uuid.UUID]) -> None:
        """Losing an admin role disables keys in workspaces the member no longer reaches;
        ``organization_member_changed`` does nothing for a demotion to member.
        """
        await self._keys.disable_owned_in_workspaces_with_reason(
            str(user_id), workspace_ids, self_service_only=False, reason=DisabledReason.OPERATOR
        )

    async def account_deleted(self, member_ids: Sequence[uuid.UUID]) -> None: ...


class ApiKeyDeactivationListener:
    def __init__(self, repositories: ApiKeyRepositories) -> None:
        self._keys = repositories.keys

    async def deactivate_self_service_keys(self, user_id: uuid.UUID) -> None:
        await self._keys.disable_self_service_owned(str(user_id))
