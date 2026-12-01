"""Manage the tenancy-scoped USD ceilings in ``scoped_budgets``.

It is operator-gated.
These routes create, list, retime and remove a ceiling, and they enforce none.
"""

import uuid
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import (
    BudgetServiceDep,
    CallerOrganization,
    OrganizationServiceDep,
    get_db,
    require_deployment_operator,
)
from gateway.api.routes._helpers import database_error
from gateway.core.database import DATABASE_ERRORS
from gateway.models.budgets import Budget, ScopedBudget, ScopeType
from gateway.schemas.budgets import CreateScopedBudgetRequest, ScopedBudgetResponse, UpdateScopedBudgetRequest
from gateway.services.budgets import BudgetService, lock_workspace_for_scope, period_window

# Auth is declared on the router, not repeated on each handler, following
# `routes/organizations.py`: every handler here needs the master key, and a
# future one that forgot the decorator would be unauthenticated with nothing
# to notice.
router = APIRouter(
    prefix="/scoped-budgets",
    tags=["scoped-budgets"],
    dependencies=[Depends(require_deployment_operator)],
)


async def _get_or_404(service: BudgetService, budget_id: str, organization_id: uuid.UUID) -> ScopedBudget:
    budget = await service.get_deployment_ceiling(budget_id, organization_id)
    if budget is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scoped budget with id '{budget_id}' not found",
        )
    return budget


async def _get_with_budget_or_404(
    service: BudgetService, budget_id: str, organization_id: uuid.UUID
) -> tuple[ScopedBudget, Budget]:
    found = await service.get_deployment_ceiling_with_budget(budget_id, organization_id)
    if found is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scoped budget with id '{budget_id}' not found",
        )
    return found


@router.post("")
async def create_scoped_budget(
    request: CreateScopedBudgetRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    organization_id: CallerOrganization,
    organizations: OrganizationServiceDep,
    service: BudgetServiceDep,
) -> ScopedBudgetResponse:
    """Create a scoped budget.

    Answers 404 when the scope names nothing, and when the scope or the budget
    sits in another organization than the one this request acts in, rather than
    creating a ceiling that can never bind or that another tenant can move.
    """
    # The lock precedes the check, so a concurrent workspace deletion cannot
    # commit between the check and the insert.
    await lock_workspace_for_scope(organizations, request.scope_type, request.scope_id)
    await service.require_scope_in_organization(request.scope_type, request.scope_id, organization_id)
    limit = await service.require_reachable_budget(request.budget_id, organization_id)
    # The window opens now rather than on first spend, so a period-limited ceiling
    # has a defined end before any request has arrived. An aligned one opens on the
    # boundary it is already past, so its first period is the remainder of the
    # calendar period it was created in rather than a full one starting now. The
    # cadence is the budget's, which is the whole point of naming one.
    window = period_window(
        datetime.now(UTC),
        duration=limit.budget_duration_sec,
        alignment=limit.reset_alignment,
    )
    period_start, period_end = window if window is not None else (None, None)
    budget = ScopedBudget(
        scope_type=request.scope_type,
        scope_id=request.scope_id,
        provider_key_id=request.provider_key_id,
        budget_id=limit.budget_id,
        name=request.name,
        period_start=period_start,
        period_end=period_end,
    )
    db.add(budget)
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A budget already exists for this scope and provider",
        ) from None
    except DATABASE_ERRORS as exc:
        await db.rollback()
        raise database_error("create scoped budget", exc) from None
    await db.refresh(budget)
    return ScopedBudgetResponse.from_model(budget, limit)


@router.get("")
async def list_scoped_budgets(
    db: Annotated[AsyncSession, Depends(get_db)],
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
    ceiling, limit = await _get_with_budget_or_404(service, budget_id, organization_id)
    return ScopedBudgetResponse.from_model(ceiling, limit)


@router.patch("/{budget_id}")
async def update_scoped_budget(
    budget_id: str,
    request: UpdateScopedBudgetRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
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
    ceiling, limit = await _get_with_budget_or_404(service, budget_id, organization_id)

    # Tri-state on ``name`` only, keyed on ``model_fields_set`` rather than on the
    # value: omitting it leaves it alone, and an explicit null clears it back to
    # unnamed, which is a state ``POST`` can create.
    if "name" in request.model_fields_set:
        ceiling.name = request.name
    if request.budget_id is not None and request.budget_id != ceiling.budget_id:
        limit = await service.require_reachable_budget(request.budget_id, organization_id)
        ceiling.budget_id = limit.budget_id
        # Retiming restarts the window from now rather than re-deriving an end
        # from a ``period_start`` belonging to the old budget's cadence. Spend
        # already recorded stays: the ceiling is the same allowance, held to a
        # different figure from here on.
        window = period_window(
            datetime.now(UTC),
            duration=limit.budget_duration_sec,
            alignment=limit.reset_alignment,
        )
        ceiling.period_start, ceiling.period_end = window if window is not None else (None, None)

    try:
        await db.commit()
    except DATABASE_ERRORS as exc:
        await db.rollback()
        raise database_error("update scoped budget", exc) from None
    await db.refresh(ceiling)
    return ScopedBudgetResponse.from_model(ceiling, limit)


@router.delete("/{budget_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_scoped_budget(
    budget_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    organization_id: CallerOrganization,
    service: BudgetServiceDep,
) -> None:
    """Delete a scoped budget.

    A request holding a reservation against it settles into nothing afterwards,
    which is the right outcome: the ceiling no longer exists to be credited.
    """
    budget = await _get_or_404(service, budget_id, organization_id)
    await db.delete(budget)
    try:
        await db.commit()
    except DATABASE_ERRORS as exc:
        await db.rollback()
        raise database_error("delete scoped budget", exc) from None
