import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query

from gateway.api.deps import CurrentIdentity, OverviewServiceDep, verify_master_key
from gateway.schemas.overview import AllocationHealthResponse, OverviewSummaryResponse, WorstAllocationResponse
from gateway.services.overview import AllocationHealth, OverviewSummary

router = APIRouter(
    prefix="/overview",
    tags=["overview"],
    dependencies=[Depends(verify_master_key)],
)


def _health(health: AllocationHealth | None) -> AllocationHealthResponse | None:
    if health is None:
        return None
    return AllocationHealthResponse(
        over_count=health.over_count,
        near_count=health.near_count,
        capped_count=health.capped_count,
        total_count=health.total_count,
        worst=(
            WorstAllocationResponse(
                budget_id=health.worst.budget_id,
                name=health.worst.name,
                spent=health.worst.spent,
                allocated=health.worst.allocated,
                scope_type=health.worst.scope_type,
                scope_id=health.worst.scope_id,
            )
            if health.worst is not None
            else None
        ),
    )


@router.get("")
async def get_overview(
    service: OverviewServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: Annotated[
        uuid.UUID | None,
        Query(description="Narrow the counts to one workspace of the caller's organization."),
    ] = None,
) -> OverviewSummaryResponse:
    """Summarize what the dashboard overview shows beside its usage chart.

    The counts and the budget judgment in one answer, so the page does not read
    four collections to compute them. A workspace outside the caller's
    organization is treated as none given rather than refused, because the id
    comes from a switcher whose contents can go stale.
    """

    summary: OverviewSummary = await service.summary(identity=current_identity, workspace_id=workspace_id)
    return OverviewSummaryResponse(
        active_keys=summary.active_keys,
        active_members=summary.active_members,
        budgets=_health(summary.budgets),
        ceilings=_health(summary.ceilings),
    )
