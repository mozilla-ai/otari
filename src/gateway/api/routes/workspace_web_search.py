import uuid

from fastapi import APIRouter, Depends

from gateway.api.deps import CurrentIdentity, WorkspaceWebSearchServiceDep, verify_master_key
from gateway.services.tenancy.workspace_web_search_service import (
    WorkspaceWebSearchConfigPublic,
    WorkspaceWebSearchConfigUpdate,
)

router = APIRouter(
    prefix="/workspaces/{workspace_id}/web-search",
    tags=["workspace-web-search"],
    dependencies=[Depends(verify_master_key)],
)


@router.get("")
async def get_workspace_web_search_config(
    service: WorkspaceWebSearchServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
) -> WorkspaceWebSearchConfigPublic:
    """Read a workspace's web-access configuration.

    Takes the same role as setting it (an organization owner/admin, or an
    owner/admin of this workspace), because the row describes the workspace's
    posture rather than one member's allowance. A workspace with no row answers
    with the unconfigured shape (``configured: false``), which is the
    deployment's own behavior described in the same shape rather than a 404.
    """
    return await service.get_config(user=current_identity, workspace_id=workspace_id)


@router.put("")
async def set_workspace_web_search_config(
    service: WorkspaceWebSearchServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
    body: WorkspaceWebSearchConfigUpdate,
) -> WorkspaceWebSearchConfigPublic:
    """Set a workspace's web-access configuration, replacing any existing one.

    An organization owner/admin, or an owner/admin of this workspace, may write
    it. The configuration can only narrow what the deployment permits: turning
    web access off for the workspace, lowering the Search result ceiling, and
    constraining domains for Search and Fetch. It never turns on a backend the
    deployment has not configured, and it carries no credential.
    """
    return await service.set_config(user=current_identity, workspace_id=workspace_id, request=body)


@router.delete("")
async def clear_workspace_web_search_config(
    service: WorkspaceWebSearchServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
) -> WorkspaceWebSearchConfigPublic:
    """Drop a workspace's configuration, returning it to the deployment's behavior.

    Idempotent: a workspace that has no configuration is already in the state
    this asks for, so it answers with the unconfigured shape rather than a 404.
    """
    return await service.clear_config(user=current_identity, workspace_id=workspace_id)
