"""A key tightens its own cap, and never loosens it."""

import uuid
from decimal import Decimal

from gateway.exceptions.budget_exceptions import KeyLimitNeedsApprovalError, KeyLimitSharedError
from gateway.models.api_keys import APIKey
from gateway.models.budgets import SCOPE_API_TOKEN, Budget
from gateway.repositories.budgets import BudgetRepositories


class _KeyCap:
    """The lifetime dollar cap on one key, which the key itself may only lower."""

    def __init__(self, repositories: BudgetRepositories) -> None:
        self._repositories = repositories

    async def tighten(self, api_key: APIKey, limit: Decimal | None, *, organization_id: uuid.UUID | None) -> None:
        """Set the key's own dollar cap to ``limit`` when that leaves it no looser than it is.

        A key with no cap may be given one, and a cap may be lowered or kept. Raising it, or removing it
        (``limit`` None), is the key holder's decision made in a browser, not something the key may do.
        A cap the key did not have belongs to ``organization_id``, as an approved key's does.

        Raises:
            KeyLimitNeedsApprovalError: the change would raise or remove the cap.
            KeyLimitSharedError: the cap is a budget other keys or members share, which only an admin changes.
        """
        ceilings = self._repositories.ceilings
        ceiling = await ceilings.scope_ceiling(SCOPE_API_TOKEN, api_key.id)
        if limit is None:
            raise KeyLimitNeedsApprovalError
        if ceiling is None:
            budget_id = await self._repositories.budgets.add_lifetime_cap(
                organization_id=organization_id, name=f"{api_key.key_name or 'API key'} (limit)", max_budget=limit
            )
            if await ceilings.add_scope_ceiling_if_absent(
                scope_type=SCOPE_API_TOKEN, scope_id=api_key.id, budget_id=budget_id, period_start=None, period_end=None
            ):
                return
            # A concurrent request gave the key its cap first: drop the budget staged for this one, then compare
            # against the winner's, so a looser ``limit`` is still refused and a tighter one still applies.
            staged = await self._repositories.budgets.get(budget_id)
            if staged is not None:
                await self._repositories.budgets.remove(staged)
            ceiling = await ceilings.scope_ceiling(SCOPE_API_TOKEN, api_key.id)
            if ceiling is None:
                raise RuntimeError("A ceiling's insert conflicted with a row that is not there")
        await ceilings.lock([ceiling.id])
        current = await self._repositories.budgets.get(ceiling.budget_id)
        if current is None:
            raise KeyLimitNeedsApprovalError
        if current.max_budget is not None:
            if limit > current.max_budget:
                raise KeyLimitNeedsApprovalError
            if limit == current.max_budget:
                return
        if await self._is_shared(current):
            # Editing it would move the others' cap, and a copy would leave this key out of the admin's later
            # changes to the shared budget.
            raise KeyLimitSharedError
        if current.origin is not None or current.organization_id is None:
            copy = await self._repositories.budgets.add_copy(current, max_budget=limit)
            await ceilings.update(ceiling, {"budget_id": copy.budget_id})
            return
        await self._repositories.budgets.update(current, {"max_budget": limit})

    async def _is_shared(self, budget: Budget) -> bool:
        """Whether anything besides this key's own ceiling is capped by the budget."""
        repositories = self._repositories
        return (
            await repositories.ceilings.count_for_budget(budget.budget_id) > 1
            or await repositories.member_policies.count_for_budget(budget.budget_id) > 0
            or await repositories.budgets.count_users_for_budget(budget.budget_id) > 0
        )
