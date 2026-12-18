from gateway.exceptions.budget_exceptions import (
    BudgetStillReferencedError,
    DeploymentBudgetEnforcedError,
    DeploymentBudgetIsMemberDefaultError,
    DeploymentBudgetNotFoundError,
    DeploymentBudgetNotReplaceableError,
    DeploymentBudgetOwnedByOrganizationError,
    DeploymentBudgetStillReferencedError,
)
from gateway.models.money import to_usd_or_none
from gateway.repositories.budgets import BudgetRepositories
from gateway.schemas.budgets import BudgetResponse, CreateBudgetRequest
from gateway.services.budgets._organization_surface import _current_window, _require_single_period_source
from gateway.services.budgets._retiming import cadence_of


class _DeploymentSurface:
    def __init__(self, repositories: BudgetRepositories) -> None:
        self._repositories = repositories

    async def delete_budget(self, budget_id: str) -> None:
        budget = await self._repositories.budgets.get(budget_id)
        if budget is None:
            raise DeploymentBudgetNotFoundError(budget_id)
        if budget.organization_id is not None:
            raise DeploymentBudgetOwnedByOrganizationError()
        if workspaces := await self._repositories.member_policies.workspace_names_for_budget(budget_id):
            raise DeploymentBudgetIsMemberDefaultError(workspaces)
        if ceilings := await self._repositories.ceilings.count_for_budget(budget_id):
            raise DeploymentBudgetEnforcedError(ceilings)
        await self._repositories.budgets.remove_reset_logs(budget_id)
        try:
            await self._repositories.budgets.remove(budget)
        except BudgetStillReferencedError:
            raise DeploymentBudgetStillReferencedError(budget_id) from None

    async def put_budget(self, budget_id: str, request: CreateBudgetRequest) -> tuple[BudgetResponse, bool]:
        _require_single_period_source(request.budget_duration_sec, request.reset_alignment)
        budgets = self._repositories.budgets
        budget = await budgets.get(budget_id)
        created = False
        if budget is None:
            created = await budgets.add_if_absent(budget_id)
            budget = await budgets.get(budget_id)
            if budget is None:
                raise RuntimeError("A budget's insert conflicted with a row that is not there")
        if budget.organization_id is not None:
            raise DeploymentBudgetNotReplaceableError(budget_id)

        cadence_before = cadence_of(budget.budget_duration_sec, budget.reset_alignment)
        changes = request.model_dump()
        changes["max_budget"] = to_usd_or_none(request.max_budget)
        budget = await budgets.update(budget, changes)
        if created:
            return BudgetResponse.from_model(budget), True
        if cadence_of(budget.budget_duration_sec, budget.reset_alignment) != cadence_before:
            period_start, period_end = _current_window(budget)
            await self._repositories.budgets.retime_users_for_budget(
                budget_id, budget_started_at=period_start, next_budget_reset_at=period_end
            )
            await self._repositories.ceilings.retime_for_budget(
                budget_id, period_start=period_start, period_end=period_end
            )
        user_count, total_spend, total_reserved = await budgets.usage(budget_id)
        return BudgetResponse.from_model(
            budget, user_count=user_count, total_spend=total_spend, total_reserved=total_reserved
        ), False
