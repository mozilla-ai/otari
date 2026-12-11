"""Import from another gateway: read an OpenRouter account into a plan, check a key, and apply the plan.

For organization owners and admins. Listed in ``CORE_FEATURES`` as ``FEATURE`` below.
"""

from fastapi import APIRouter, Depends, status

from gateway.api.deps import CurrentIdentity, verify_master_key
from gateway.api.deps.account_import import AccountImportServiceDep
from gateway.core.feature import CoreFeature
from gateway.core.surface import Surface
from gateway.schemas.account_import import (
    ImportPlan,
    ImportResult,
    OpenRouterApplyRequest,
    OpenRouterKeyCheck,
    OpenRouterKeyCheckRequest,
    OpenRouterPlanRequest,
)

router = APIRouter(
    prefix="/organizations/me/imports",
    tags=["account-import"],
    # Authentication only, like the rest of ``/organizations/me``; the service checks the caller manages it.
    dependencies=[Depends(verify_master_key)],
)


@router.post("/openrouter/plan", status_code=status.HTTP_200_OK)
async def plan_openrouter_import(
    body: OpenRouterPlanRequest, user: CurrentIdentity, service: AccountImportServiceDep
) -> ImportPlan:
    """Read the OpenRouter account a key reaches and return the plan of importing it.

    Only reads at OpenRouter. The key is used for this request only and never stored. The plan is kept
    for 30 minutes, without any secret, for ``apply``.
    """
    return await service.plan_openrouter(user=user, workspace_id=body.workspace_id, token=body.token)


@router.post("/openrouter/key-check", status_code=status.HTTP_200_OK)
async def check_openrouter_key(
    body: OpenRouterKeyCheckRequest, user: CurrentIdentity, service: AccountImportServiceDep
) -> OpenRouterKeyCheck:
    """Say what an OpenRouter key is and whether it can serve the fallback. The key is never stored."""
    return await service.check_openrouter_key(user=user, token=body.token)


@router.post("/openrouter/apply", status_code=status.HTTP_200_OK)
async def apply_openrouter_import(
    body: OpenRouterApplyRequest, user: CurrentIdentity, service: AccountImportServiceDep
) -> ImportResult:
    """Apply a stored plan: create the selected keys, budgets and provider keys, and the fallback.

    Returns each created key's secret once; it cannot be read again. Applying the same plan twice is refused.
    """
    return await service.apply_openrouter(user=user, request=body)


FEATURE = CoreFeature(
    name="account_import",
    surface=Surface("account_import"),
    enabled=lambda config: config.account_import_enabled,
    routers=lambda config: (router,),
)
