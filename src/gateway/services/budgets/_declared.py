from gateway.exceptions.budget_exceptions import EndUserBudgetNotFoundError
from gateway.models.budgets import SCOPE_API_TOKEN
from gateway.repositories.budgets import BudgetRepositories
from gateway.services.budgets._organization_surface import _current_window


async def attach_key_ceiling(repositories: BudgetRepositories, key_id: str, budget_id: str) -> None:
    budget = await repositories.budgets.get(budget_id)
    if budget is None or budget.organization_id is not None:
        raise EndUserBudgetNotFoundError(budget_id)
    ceiling = await repositories.ceilings.scope_ceiling(SCOPE_API_TOKEN, key_id)
    if ceiling is None:
        period_start, period_end = _current_window(budget)
        if await repositories.ceilings.add_scope_ceiling_if_absent(
            scope_type=SCOPE_API_TOKEN,
            scope_id=key_id,
            budget_id=budget_id,
            period_start=period_start,
            period_end=period_end,
        ):
            return
        ceiling = await repositories.ceilings.scope_ceiling(SCOPE_API_TOKEN, key_id)
        if ceiling is None:
            raise RuntimeError("A ceiling's insert conflicted with a row that is not there")
    if ceiling.budget_id != budget_id:
        period_start, period_end = _current_window(budget)
        await repositories.ceilings.update(
            ceiling, {"budget_id": budget_id, "period_start": period_start, "period_end": period_end}
        )
