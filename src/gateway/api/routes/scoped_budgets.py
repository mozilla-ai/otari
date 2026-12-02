"""Manage the tenancy-scoped USD ceilings in ``scoped_budgets``.

It is operator-gated.
These routes create, list, retime and remove a ceiling, and they enforce none.
Every write names a scope and a budget by bare id, so the service refuses either
one that sits outside the organization the request acts in.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from gateway.api.deps import (
    BudgetServiceDep,
    CallerOrganization,
    require_deployment_operator,
)
from gateway.models.budgets import ScopeType
from gateway.schemas.budgets import CreateScopedBudgetRequest, ScopedBudgetResponse, UpdateScopedBudgetRequest

# Auth is declared on the router, not repeated on each handler, following
# `routes/organizations.py`: every handler here needs the master key, and a
# future one that forgot the decorator would be unauthenticated with nothing
# to notice.
router = APIRouter(
    prefix="/scoped-budgets",
    tags=["scoped-budgets"],
    dependencies=[Depends(require_deployment_operator)],
)


@router.post("")
async def create_scoped_budget(
    request: CreateScopedBudgetRequest,
    organization_id: CallerOrganization,
    service: BudgetServiceDep,
) -> ScopedBudgetResponse:
    """Create a scoped budget.

    Answers 404 when the scope names nothing, and when the scope or the budget
    sits in another organization than the one this request acts in, rather than
    creating a ceiling that can never bind or that another tenant can move.
    """
    return await service.create_deployment_ceiling(organization_id, request)


@router.get("")
async def list_scoped_budgets(
    organization_id: CallerOrganization,
    service: BudgetServiceDep,
    scope_type: Annotated[ScopeType | None, Query()] = None,
    scope_id: Annotated[str | None, Query(max_length=255)] = None,
    skip: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
) -> list[ScopedBudgetResponse]:
    """List the scoped budgets in the caller's organization, optionally filtered to one scope."""
    rows = await service.list_deployment_ceilings(
        organization_id, scope_type=scope_type, scope_id=scope_id, skip=skip, limit=limit
    )
    return [ScopedBudgetResponse.from_model(ceiling, limit_row) for ceiling, limit_row in rows]


@router.get("/{budget_id}")
async def get_scoped_budget(
    budget_id: str,
    organization_id: CallerOrganization,
    service: BudgetServiceDep,
) -> ScopedBudgetResponse:
    """Get one scoped budget."""
    ceiling = await service.get_deployment_ceiling_response(budget_id, organization_id)
    if ceiling is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scoped budget with id '{budget_id}' not found",
        )
    return ceiling


@router.patch("/{budget_id}")
async def update_scoped_budget(
    budget_id: str,
    request: UpdateScopedBudgetRequest,
    organization_id: CallerOrganization,
    service: BudgetServiceDep,
) -> ScopedBudgetResponse:
    """Relabel a ceiling, or point it at a different budget.

    The scope and the provider narrowing are not editable: changing either would
    move the ceiling to a different identity while carrying its spend, which is
    a delete and a create, not an update.

    There is no limit or period to set here any more. Both are properties of the
    budget, so changing what a ceiling allows is either editing that budget,
    which moves every ceiling naming it, or naming a different one.
    """
    ceiling = await service.update_deployment_ceiling(organization_id, budget_id, request)
    if ceiling is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scoped budget with id '{budget_id}' not found",
        )
    return ceiling


@router.delete("/{budget_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_scoped_budget(
    budget_id: str,
    organization_id: CallerOrganization,
    service: BudgetServiceDep,
) -> None:
    """Delete a scoped budget.

    A request holding a reservation against it settles into nothing afterwards,
    which is the right outcome: the ceiling no longer exists to be credited.
    """
    if not await service.delete_deployment_ceiling(organization_id, budget_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scoped budget with id '{budget_id}' not found",
        )
