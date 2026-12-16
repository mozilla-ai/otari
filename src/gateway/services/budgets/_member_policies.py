import uuid
from collections.abc import Sequence
from datetime import UTC, datetime

from gateway.exceptions.budget_exceptions import (
    MemberBudgetPolicyAlreadyExistsError,
    WorkspaceBudgetDefaultAlreadyExistsError,
    WorkspaceBudgetDefaultBudgetNotFoundError,
    WorkspaceBudgetDefaultNotFoundError,
)
from gateway.models.budgets import SCOPE_WORKSPACE_MEMBER, Budget, ScopedBudget, WorkspaceBudgetDefault
from gateway.models.tenancy import OrganizationMember, User, WorkspaceMember
from gateway.repositories.budgets import BudgetRepositories
from gateway.schemas.budgets import (
    WorkspaceMemberBudgetPoliciesPublic,
    WorkspaceMemberBudgetPolicyCreate,
    WorkspaceMemberBudgetPolicyPublic,
    WorkspaceMemberBudgetPolicyUpdate,
)
from gateway.services.budgets._periods import period_window
from gateway.services.tenancy.authorization import WorkspaceAccess
from gateway.services.tenancy.organization_service import OrganizationService

_MATERIALIZE_PAGE_SIZE = 500
_MAX_LIST_LIMIT = 1000


def _member_ceiling(member_id: uuid.UUID, policy: WorkspaceBudgetDefault, budget: Budget) -> ScopedBudget:
    window = period_window(datetime.now(UTC), duration=budget.budget_duration_sec, alignment=budget.reset_alignment)
    period_start, period_end = window if window is not None else (None, None)
    return ScopedBudget(
        scope_type=SCOPE_WORKSPACE_MEMBER,
        scope_id=str(member_id),
        provider_key_id=policy.provider_key_id,
        budget_id=budget.budget_id,
        period_start=period_start,
        period_end=period_end,
    )


async def _budget_for(repositories: BudgetRepositories, policy: WorkspaceBudgetDefault) -> Budget:
    budget = await repositories.budgets.get(policy.budget_id)
    if budget is None:
        raise WorkspaceBudgetDefaultBudgetNotFoundError(policy.budget_id)
    return budget


class BudgetMembershipListener:
    def __init__(self, repositories: BudgetRepositories) -> None:
        self._repositories = repositories

    async def member_joined(self, member: WorkspaceMember) -> None:
        for policy in await self._repositories.member_policies.for_workspace(member.workspace_id):
            if await self._repositories.ceilings.member_ceiling(member.id, policy.provider_key_id) is not None:
                continue
            budget = await _budget_for(self._repositories, policy)
            await self._repositories.ceilings.insert_member_ceilings([_member_ceiling(member.id, policy, budget)])

    async def member_removed(self, member: WorkspaceMember) -> None:
        """Nothing: the person gets this membership ID back if added again, so its ceilings and their spend stay.

        They are deleted with the workspace, or by an organization manager like any other ceiling.
        """

    async def member_role_changed(self, member: WorkspaceMember) -> None:
        """Nothing: a ceiling is keyed on the membership, not its role."""

    async def organization_member_changed(
        self, membership: OrganizationMember, workspace_ids: Sequence[uuid.UUID]
    ) -> None:
        """Nothing: ceilings follow workspace memberships, not the organization one."""

    async def workspace_deleted(self, workspace_id: uuid.UUID, member_ids: Sequence[uuid.UUID]) -> None:
        await self._repositories.ceilings.delete_for_workspace(workspace_id, member_ids)

    async def member_lost_workspaces(self, user_id: uuid.UUID, workspace_ids: Sequence[uuid.UUID]) -> None:
        """Nothing: ceilings are keyed on workspace memberships, which losing access this way leaves in place."""

    async def account_deleted(self, member_ids: Sequence[uuid.UUID]) -> None:
        await self._repositories.ceilings.delete_for_members(member_ids)


class _MemberPolicies:
    def __init__(
        self,
        repositories: BudgetRepositories,
        organizations: OrganizationService,
        access: WorkspaceAccess,
    ) -> None:
        self._repositories = repositories
        self._organizations = organizations
        self._access = access

    async def _require_budget(self, budget_id: str, *, organization_id: uuid.UUID) -> Budget:
        """A budget owned by another organization is refused, or one tenant's admin could hand their
        workspace another tenant's budget and then move that tenant's cap by editing it.
        A budget with no organization is the deployment's and stays nameable.
        """
        budget = await self._repositories.budgets.get(budget_id)
        if budget is None or (budget.organization_id is not None and budget.organization_id != organization_id):
            raise WorkspaceBudgetDefaultBudgetNotFoundError(budget_id)
        return budget

    async def _cap_active_members(self, policy: WorkspaceBudgetDefault, budget: Budget) -> None:
        skip = 0
        while True:
            member_ids, total = await self._organizations.page_active_workspace_member_ids(
                policy.workspace_id, skip=skip, limit=_MATERIALIZE_PAGE_SIZE
            )
            if not member_ids:
                return
            covered = await self._repositories.ceilings.members_with_ceiling(member_ids, policy.provider_key_id)
            await self._repositories.ceilings.insert_member_ceilings(
                [_member_ceiling(member_id, policy, budget) for member_id in member_ids if member_id not in covered]
            )
            skip += len(member_ids)
            if skip >= total:
                return

    async def list_policies(
        self, *, user: User, workspace_id: uuid.UUID, skip: int, limit: int
    ) -> WorkspaceMemberBudgetPoliciesPublic:
        await self._access.resolve_visible_workspace(user=user, workspace_id=workspace_id)
        policies, count = await self._repositories.member_policies.page_for_workspace(
            workspace_id, skip=skip, limit=min(limit, _MAX_LIST_LIMIT)
        )
        budgets = await self._repositories.budgets.get_many([policy.budget_id for policy in policies])
        missing = next((policy for policy in policies if policy.budget_id not in budgets), None)
        if missing is not None:
            raise WorkspaceBudgetDefaultBudgetNotFoundError(missing.budget_id)
        return WorkspaceMemberBudgetPoliciesPublic(
            data=[
                WorkspaceMemberBudgetPolicyPublic.from_model(policy, budgets[policy.budget_id]) for policy in policies
            ],
            count=count,
        )

    async def create_policy(
        self, *, user: User, workspace_id: uuid.UUID, request: WorkspaceMemberBudgetPolicyCreate
    ) -> WorkspaceMemberBudgetPolicyPublic:
        workspace = await self._access.resolve_visible_workspace(user=user, workspace_id=workspace_id)
        await self._access.require_workspace_management_access(user=user, workspace=workspace)
        # The lock every membership-creation path takes, so a member joining concurrently
        # is capped either here or by the listener, and never by neither.
        await self._organizations.lock_workspace(workspace.id)
        budget = await self._require_budget(request.budget_id, organization_id=workspace.organization_id)
        try:
            policy = await self._repositories.member_policies.add(
                WorkspaceBudgetDefault(
                    workspace_id=workspace.id,
                    budget_id=budget.budget_id,
                    provider_key_id=request.provider_key_id,
                )
            )
        except MemberBudgetPolicyAlreadyExistsError:
            raise WorkspaceBudgetDefaultAlreadyExistsError(workspace_id, request.provider_key_id) from None
        await self._cap_active_members(policy, budget)
        return WorkspaceMemberBudgetPolicyPublic.from_model(policy, budget)

    async def update_policy(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID,
        policy_id: str,
        request: WorkspaceMemberBudgetPolicyUpdate,
    ) -> WorkspaceMemberBudgetPolicyPublic:
        workspace = await self._access.resolve_visible_workspace(user=user, workspace_id=workspace_id)
        await self._access.require_workspace_management_access(user=user, workspace=workspace)
        policy = await self._repositories.member_policies.get_in_workspace(policy_id, workspace.id)
        if policy is None:
            raise WorkspaceBudgetDefaultNotFoundError(policy_id)
        budget = await self._require_budget(request.budget_id, organization_id=workspace.organization_id)
        policy = await self._repositories.member_policies.set_budget(policy, budget.budget_id)
        return WorkspaceMemberBudgetPolicyPublic.from_model(policy, budget)

    async def delete_policy(self, *, user: User, workspace_id: uuid.UUID, policy_id: str) -> None:
        workspace = await self._access.resolve_visible_workspace(user=user, workspace_id=workspace_id)
        await self._access.require_workspace_management_access(user=user, workspace=workspace)
        policy = await self._repositories.member_policies.get_in_workspace(policy_id, workspace.id)
        if policy is None:
            raise WorkspaceBudgetDefaultNotFoundError(policy_id)
        await self._repositories.member_policies.remove(policy)


__all__ = ["BudgetMembershipListener"]
