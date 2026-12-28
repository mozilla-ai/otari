from fastapi import APIRouter, Depends

from gateway.api.deps import CurrentIdentity, WorkspaceHostedAccessServiceDep, verify_master_key
from gateway.core.surface import Surface
from gateway.schemas.providers import OrganizationProviderFiltersPublic, OrganizationProviderFiltersRequest

router = APIRouter(
    prefix="/organizations/me/provider-filters",
    tags=["organization-provider-filters"],
    dependencies=[Depends(verify_master_key)],
)

SURFACE = Surface("organization_guardrails")


@router.get("")
async def get_organization_provider_filters(
    service: WorkspaceHostedAccessServiceDep,
    current_identity: CurrentIdentity,
) -> OrganizationProviderFiltersPublic:
    """The provider and model maker filters the caller's organization applies to every workspace.

    Organization owners and admins only.
    """
    return await service.get_provider_filters(user=current_identity)


@router.put("")
async def set_organization_provider_filters(
    service: WorkspaceHostedAccessServiceDep,
    current_identity: CurrentIdentity,
    body: OrganizationProviderFiltersRequest,
) -> OrganizationProviderFiltersPublic:
    """Allow or block providers and model makers across every workspace in the caller's organization.

    Organization owners and admins only. Lists are trimmed, lowercased and deduplicated, and a hosted
    region-pinned name is stored as its provider. Omitted fields keep their stored list; an empty list
    or null clears one. A provider or model maker may not be both allowed and blocked.
    """
    return await service.set_provider_filters(user=current_identity, request=body)
