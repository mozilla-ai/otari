import uuid

from fastapi import APIRouter, Depends

from gateway.api.deps import CurrentIdentity, WorkspaceHostedAccessServiceDep, verify_master_key
from gateway.schemas.providers import (
    WorkspaceHostedProviderAccessRequest,
    WorkspaceHostedProviderPublic,
    WorkspaceHostedProvidersPublic,
    WorkspaceProviderFiltersPublic,
    WorkspaceProviderFiltersRequest,
    WorkspaceProviderPolicyPublic,
    WorkspaceProviderPolicyRequest,
)

router = APIRouter(
    prefix="/workspaces/{workspace_id}/hosted-providers",
    tags=["workspace-hosted-providers"],
    dependencies=[Depends(verify_master_key)],
)

policy_router = APIRouter(
    prefix="/workspaces/{workspace_id}/provider-policy",
    tags=["workspace-hosted-providers"],
    dependencies=[Depends(verify_master_key)],
)

filters_router = APIRouter(
    prefix="/workspaces/{workspace_id}/provider-filters",
    tags=["workspace-hosted-providers"],
    dependencies=[Depends(verify_master_key)],
)


@router.get("")
async def list_workspace_hosted_providers(
    service: WorkspaceHostedAccessServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
) -> WorkspaceHostedProvidersPublic:
    """Every hosted provider this workspace's organization may use, with what this workspace keeps of it.

    Any member of the workspace may read it.
    """
    return await service.list_for_workspace(user=current_identity, workspace_id=workspace_id)


@router.put("/{provider}")
async def set_workspace_hosted_provider(
    service: WorkspaceHostedAccessServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
    provider: str,
    body: WorkspaceHostedProviderAccessRequest,
) -> WorkspaceHostedProviderPublic:
    """Switch a hosted provider off for this workspace, or narrow it to some of its models.

    An organization owner/admin, or an owner/admin of this workspace, may write
    it. It can only narrow what the organization may use: a model the
    deployment does not serve on the provider is refused with 400. Sending the
    inherited state (enabled, every model) is a reset.
    """
    return await service.set_access(user=current_identity, workspace_id=workspace_id, provider=provider, request=body)


@router.delete("/{provider}")
async def reset_workspace_hosted_provider(
    service: WorkspaceHostedAccessServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
    provider: str,
) -> WorkspaceHostedProviderPublic:
    """Drop this workspace's rule for a hosted provider, so it inherits the provider whole. Idempotent."""
    return await service.reset_access(user=current_identity, workspace_id=workspace_id, provider=provider)


@policy_router.get("")
async def get_workspace_provider_policy(
    service: WorkspaceHostedAccessServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
) -> WorkspaceProviderPolicyPublic:
    """What this workspace requires of every provider serving it. Any member of the workspace may read it."""
    return await service.get_policy(user=current_identity, workspace_id=workspace_id)


@policy_router.put("")
async def set_workspace_provider_policy(
    service: WorkspaceHostedAccessServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
    body: WorkspaceProviderPolicyRequest,
) -> WorkspaceProviderPolicyPublic:
    """Require zero data retention of every provider serving this workspace, or stop requiring it.

    An organization owner/admin, or an owner/admin of this workspace, may write
    it. Required, a request is refused with 403 on an organization key or a
    hosted provider not declared zero data retention, and on any provider
    configured in config.yml or endpoint the workspace or its users own,
    neither of which can be declared.
    """
    return await service.set_policy(user=current_identity, workspace_id=workspace_id, request=body)


@filters_router.get("")
async def get_workspace_provider_filters(
    service: WorkspaceHostedAccessServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
) -> WorkspaceProviderFiltersPublic:
    """The workspace's provider and model maker filters, with its organization's read-only.

    Any member of the workspace may read it.
    """
    return await service.get_workspace_provider_filters(user=current_identity, workspace_id=workspace_id)


@filters_router.put("")
async def set_workspace_provider_filters(
    service: WorkspaceHostedAccessServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
    body: WorkspaceProviderFiltersRequest,
) -> WorkspaceProviderFiltersPublic:
    """Allow or block providers and model makers for this workspace.

    An organization owner/admin, or an owner/admin of this workspace, may write it. The lists only
    narrow what the organization allows: its own filters always apply. Lists are trimmed, lowercased
    and deduplicated, and a hosted region-pinned name is stored as its provider. Omitted fields keep
    their stored list; an empty list or null clears one. A provider or model maker may not be both
    allowed and blocked.
    """
    return await service.set_workspace_provider_filters(user=current_identity, workspace_id=workspace_id, request=body)
