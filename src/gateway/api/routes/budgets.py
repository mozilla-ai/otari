from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Response, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import BudgetServiceDep, CallerOrganization, get_db, require_deployment_operator
from gateway.api.routes._helpers import database_error
from gateway.core.database import DATABASE_ERRORS
from gateway.core.surface import Surface
from gateway.models.budgets import Budget, BudgetResetLog
from gateway.models.money import to_usd_or_none
from gateway.models.users import User
from gateway.schemas.budgets import (
    BUDGET_ID_PATTERN,
    BudgetResetLogResponse,
    BudgetResponse,
    CreateBudgetRequest,
    UpdateBudgetRequest,
)
from gateway.services.budgets import cadence_of, retime_ceilings_for_budget

router = APIRouter(
    prefix="/budgets",
    tags=["budgets"],
    dependencies=[Depends(require_deployment_operator)],
)

SURFACE = Surface("budgets")

_ZERO = Decimal(0)


def _require_single_period_source(duration: int | None, alignment: str | None) -> None:
    if duration is not None and alignment is not None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A budget resets on budget_duration_sec or on reset_alignment, not both",
        )


async def _budget_usage(db: AsyncSession, budget_id: str) -> tuple[int, float, float]:
    row = (
        await db.execute(
            select(
                func.count(),
                # Decimal defaults, not 0.0: in PostgreSQL coalesce(numeric, double precision)
                # resolves the whole sum as double precision.
                func.coalesce(func.sum(User.spend), _ZERO),
                func.coalesce(func.sum(User.reserved), _ZERO),
            ).where(User.budget_id == budget_id, User.deleted_at.is_(None))
        )
    ).one()
    return int(row[0]), float(row[1]), float(row[2])


@router.post("")
async def create_budget(
    request: CreateBudgetRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> BudgetResponse:
    """Create a new budget."""
    _require_single_period_source(request.budget_duration_sec, request.reset_alignment)
    budget = Budget(
        name=request.name,
        max_budget=to_usd_or_none(request.max_budget),
        token_limit=request.token_limit,
        request_limit=request.request_limit,
        rpm_limit=request.rpm_limit,
        tpm_limit=request.tpm_limit,
        budget_duration_sec=request.budget_duration_sec,
        reset_alignment=request.reset_alignment,
    )

    db.add(budget)
    try:
        await db.commit()
    except DATABASE_ERRORS as exc:
        await db.rollback()
        raise database_error("create budget", exc) from None
    await db.refresh(budget)

    return BudgetResponse.from_model(budget)


@router.get("")
async def list_budgets(
    db: Annotated[AsyncSession, Depends(get_db)],
    organization_id: CallerOrganization,
    service: BudgetServiceDep,
    skip: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
) -> list[BudgetResponse]:
    """List the deployment's budgets and the caller's organization's, with pagination."""
    budgets = await service.list_deployment_budgets(organization_id, skip=skip, limit=limit)

    page_ids = [budget.budget_id for budget in budgets]
    usage: dict[str, tuple[int, float, float]] = {}
    if page_ids:
        usage_rows = await db.execute(
            select(
                User.budget_id,
                func.count(),
                func.coalesce(func.sum(User.spend), _ZERO),
                func.coalesce(func.sum(User.reserved), _ZERO),
            )
            .where(User.budget_id.in_(page_ids), User.deleted_at.is_(None))
            .group_by(User.budget_id)
        )
        usage = {row[0]: (int(row[1]), float(row[2]), float(row[3])) for row in usage_rows if row[0] is not None}

    return [
        BudgetResponse.from_model(
            budget,
            user_count=usage.get(budget.budget_id, (0, 0.0, 0.0))[0],
            total_spend=usage.get(budget.budget_id, (0, 0.0, 0.0))[1],
            total_reserved=usage.get(budget.budget_id, (0, 0.0, 0.0))[2],
        )
        for budget in budgets
    ]


@router.get("/{budget_id}")
async def get_budget(
    budget_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    organization_id: CallerOrganization,
    service: BudgetServiceDep,
) -> BudgetResponse:
    """Get details of a specific budget."""
    budget = await service.get_deployment_budget(budget_id, organization_id)

    if not budget:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Budget with id '{budget_id}' not found",
        )

    user_count, total_spend, total_reserved = await _budget_usage(db, budget_id)
    return BudgetResponse.from_model(
        budget, user_count=user_count, total_spend=total_spend, total_reserved=total_reserved
    )


@router.patch("/{budget_id}")
async def update_budget(
    budget_id: str,
    request: UpdateBudgetRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    organization_id: CallerOrganization,
    service: BudgetServiceDep,
) -> BudgetResponse:
    """Update a budget."""
    budget = await service.get_deployment_budget(budget_id, organization_id)

    if not budget:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Budget with id '{budget_id}' not found",
        )

    cadence_before = cadence_of(budget.budget_duration_sec, budget.reset_alignment)

    if "name" in request.model_fields_set:
        budget.name = request.name
    # null on a limit caps nothing on that axis, so each is tri-state like name.
    if "max_budget" in request.model_fields_set:
        budget.max_budget = to_usd_or_none(request.max_budget)
    if "token_limit" in request.model_fields_set:
        budget.token_limit = request.token_limit
    if "request_limit" in request.model_fields_set:
        budget.request_limit = request.request_limit
    if "rpm_limit" in request.model_fields_set:
        budget.rpm_limit = request.rpm_limit
    if "tpm_limit" in request.model_fields_set:
        budget.tpm_limit = request.tpm_limit
    if {"budget_duration_sec", "reset_alignment"} & request.model_fields_set:
        duration = (
            request.budget_duration_sec
            if "budget_duration_sec" in request.model_fields_set
            else budget.budget_duration_sec
        )
        alignment = request.reset_alignment if "reset_alignment" in request.model_fields_set else budget.reset_alignment
        _require_single_period_source(duration, alignment)
        budget.budget_duration_sec = duration
        budget.reset_alignment = alignment

    # _roll_expired_periods skips rows with a null period_end, so changing a budget's cadence must
    # rewrite its ceilings' windows.
    if cadence_of(budget.budget_duration_sec, budget.reset_alignment) != cadence_before:
        await retime_ceilings_for_budget(
            db,
            budget_id=budget.budget_id,
            duration=budget.budget_duration_sec,
            alignment=budget.reset_alignment,
        )

    try:
        await db.commit()
    except DATABASE_ERRORS as exc:
        await db.rollback()
        raise database_error("update budget", exc) from None
    await db.refresh(budget)

    user_count, total_spend, total_reserved = await _budget_usage(db, budget_id)
    return BudgetResponse.from_model(
        budget, user_count=user_count, total_spend=total_spend, total_reserved=total_reserved
    )


@router.put(
    "/{budget_id}",
    responses={status.HTTP_201_CREATED: {"model": BudgetResponse, "description": "The budget was created"}},
)
async def put_budget(
    budget_id: Annotated[
        str,
        Path(
            pattern=BUDGET_ID_PATTERN,
            description=(
                "An id you choose: up to 128 letters, digits, '.', '_' and '-', starting with a letter or digit"
            ),
        ),
    ],
    request: CreateBudgetRequest,
    response: Response,
    service: BudgetServiceDep,
) -> BudgetResponse:
    """Create a budget under an id you choose, or replace the one with that id.

    Every field takes the value in the body, and a field left out is cleared, so
    the same request always leaves the same budget. Answers 201 when it created
    the budget. Users on a budget it replaces stay on it, and its ceilings follow
    a change of reset period. A budget an organization owns is not replaced.
    """
    budget, created = await service.put_deployment_budget(budget_id, request)
    if created:
        response.status_code = status.HTTP_201_CREATED
    return budget


@router.delete("/{budget_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_budget(budget_id: str, service: BudgetServiceDep) -> None:
    """Delete a budget the deployment owns.

    Refused with 409 for an organization's budget: the operator may edit one
    (``PATCH`` retimes its ceilings) but deleting it would take a budget the
    tenant defined out from under them.

    Refused with 409, too, while anything still names this budget: a workspace
    handing it to its members, or a scoped ceiling enforcing it. The refusal says
    which, and where.

    Gateway users assigned to the budget are left uncapped, as the dashboard's
    confirmation says, its reset history is deleted with it, and it is taken off
    every service key's ``end_user_budget_ids``. A budget that is a key's
    ``end_user_budget_id`` is refused (409) until that key's default changes.
    """
    await service.delete_deployment_budget(budget_id)


@router.get("/{budget_id}/reset-logs")
async def list_budget_reset_logs(
    budget_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    organization_id: CallerOrganization,
    service: BudgetServiceDep,
    skip: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
) -> list[BudgetResetLogResponse]:
    """List per-user reset events for a budget, newest first."""
    budget = await service.get_deployment_budget(budget_id, organization_id)
    if not budget:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Budget with id '{budget_id}' not found",
        )

    result = await db.execute(
        select(BudgetResetLog)
        .where(BudgetResetLog.budget_id == budget_id)
        .order_by(BudgetResetLog.reset_at.desc())
        .offset(skip)
        .limit(limit)
    )
    return [BudgetResetLogResponse.from_model(log) for log in result.scalars().all()]
