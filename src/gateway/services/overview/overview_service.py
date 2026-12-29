"""The split is deliberate: this scans, the dashboard writes the copy, so the API does not own UI
copy frozen into SDKs.
"""

import uuid
from dataclasses import dataclass

from gateway.exceptions.organizations_exceptions import NotAuthorizedError, WorkspaceNotFoundError
from gateway.models.tenancy import Organization
from gateway.models.tenancy import User as TenancyUser
from gateway.repositories.overview.overview_repository import Allocation, CeilingRollup, OverviewRepository
from gateway.services.identity import DeploymentAdministrationAccess
from gateway.services.tenancy.organization_service import OrganizationService
from gateway.services.tenancy.workspace_service import WorkspaceService

# The dashboard used the same fraction when it scanned itself; one definition keeps the two from
# drifting.
BUDGET_WARN = 0.8


@dataclass(frozen=True)
class WorstAllocation:
    budget_id: str
    name: str | None
    spent: float
    allocated: float
    scope_type: str | None
    scope_id: str | None


@dataclass(frozen=True)
class AllocationHealth:
    over_count: int
    near_count: int
    capped_count: int
    total_count: int
    worst: WorstAllocation | None


@dataclass(frozen=True)
class OverviewSummary:
    active_keys: int
    active_members: int
    budgets: AllocationHealth | None
    ceilings: AllocationHealth | None


def _utilization(row: Allocation) -> float:
    """A zero allocation reports 1.0 rather than infinity; it is a floor, so a row measurably
    further past its limit still wins ``worst``.
    """

    if row.allocated > 0:
        return row.spent / row.allocated
    return 1.0 if row.spent > 0 else 0.0


def judge(rows: list[Allocation], *, total_count: int, ceilings: CeilingRollup | None = None) -> AllocationHealth:

    scored = [(row, _utilization(row)) for row in rows]
    if ceilings is not None and ceilings.worst is not None:
        scored_worst = [*scored, (ceilings.worst, _utilization(ceilings.worst))]
    else:
        scored_worst = scored
    worst_row = max(scored_worst, key=lambda pair: pair[1], default=None)
    return AllocationHealth(
        over_count=sum(1 for _, pct in scored if pct >= 1) + (ceilings.over_count if ceilings else 0),
        near_count=sum(1 for _, pct in scored if BUDGET_WARN <= pct < 1) + (ceilings.near_count if ceilings else 0),
        capped_count=len(rows) + (ceilings.capped_count if ceilings else 0),
        total_count=total_count,
        worst=(
            WorstAllocation(
                budget_id=worst_row[0].budget_id,
                name=worst_row[0].name,
                spent=worst_row[0].spent,
                allocated=worst_row[0].allocated,
                scope_type=worst_row[0].scope_type,
                scope_id=worst_row[0].scope_id,
            )
            if worst_row is not None
            else None
        ),
    )


class OverviewService:
    def __init__(
        self,
        repository: OverviewRepository,
        organizations: OrganizationService,
        operators: DeploymentAdministrationAccess,
        workspaces: WorkspaceService,
    ):
        self._repository = repository
        self._organizations = organizations
        self._operators = operators
        self._workspaces = workspaces

    async def summary(
        self,
        *,
        identity: TenancyUser,
        workspace_id: uuid.UUID | None,
    ) -> OverviewSummary:
        """Both health fields are withheld rather than emptied, because the page draws a different
        strip for nothing to judge than for not yours to see.
        """

        organization = await self._organizations.get_active_organization_for_user(identity)
        is_deployment_operator = await self._operators.has_administration_access(identity)
        # A workspace the caller may not see is treated as none given, because the id comes from a
        # switcher that can go stale.
        scope = workspace_id
        if scope is not None:
            try:
                await self._workspaces.workspace_in_active_organization(user=identity, workspace_id=scope)
            except WorkspaceNotFoundError:
                scope = None

        budgets = None
        if is_deployment_operator:
            # An organization's budgets are spend ceilings judged on their own strip, so no row is
            # counted twice.
            budgets = judge(
                await self._repository.budget_allocations(owner_organization_id=None),
                total_count=await self._repository.count_budgets(owner_organization_id=None),
                ceilings=await self._repository.ceiling_rollup(owner_organization_id=None, warn_at=BUDGET_WARN),
            )

        ceilings = None
        if await self._manages_spend(identity, organization):
            ceilings = judge(
                [],
                total_count=await self._repository.count_ceilings(organization.id),
                ceilings=await self._repository.ceiling_rollup(
                    owner_organization_id=organization.id, warn_at=BUDGET_WARN
                ),
            )

        return OverviewSummary(
            active_keys=await self._repository.count_active_keys(workspace_id=scope, organization_id=organization.id),
            active_members=(await self._repository.count_active_workspace_members(scope)) if scope else 0,
            budgets=budgets,
            ceilings=ceilings,
        )

    async def _manages_spend(self, identity: TenancyUser, organization: Organization) -> bool:
        """The summary answers 200 for everyone and leaves the ceiling field out; the refusal is the
        ceilings route's own, so the two cannot disagree.
        """

        try:
            await self._organizations.require_active_organization_management_access(
                user=identity,
                organization=organization,
            )
        except NotAuthorizedError:
            return False
        return True
