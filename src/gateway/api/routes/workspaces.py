"""Workspaces and workspace membership.

Thin composition over `gateway.services.tenancy.workspace_service`. Every path
resolves its workspace inside the caller's active organization, so a workspace id
from another tenant answers 404 rather than reaching the service's logic.
"""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, status

from gateway.api.deps import (
    CurrentIdentity,
    TraceServiceDep,
    WorkspaceServiceDep,
    verify_master_key,
)
from gateway.api.routes.organizations import Message
from gateway.core.surface import Surface
from gateway.models.tenancy import (
    WorkspaceCreate,
    WorkspaceMemberPublic,
    WorkspaceMemberRole,
    WorkspaceMembersPublic,
    WorkspacePublic,
    WorkspacesPublic,
    WorkspaceUpdate,
)
from gateway.schemas.organizations import OrganizationRefusal

# Auth is declared on the router, not left to arrive through `CurrentIdentity`:
# every handler here happens to take one today, and a future handler that did
# not would be unauthenticated with nothing to notice.
router = APIRouter(
    prefix="/workspaces",
    tags=["workspaces"],
    dependencies=[Depends(verify_master_key)],
)

SURFACE = Surface("workspaces")

WORKSPACE_ROLE_DESCRIPTION = "Role to assign in this workspace."


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_workspace(
    service: WorkspaceServiceDep,
    current_identity: CurrentIdentity,
    body: WorkspaceCreate,
) -> WorkspacePublic:
    """Create a workspace in the caller's organization. Owners and admins only."""
    return await service.create_workspace(user=current_identity, workspace_create=body)


@router.get("")
async def list_workspaces(
    service: WorkspaceServiceDep,
    current_identity: CurrentIdentity,
    skip: Annotated[int, Query(ge=0, description="Number of records to skip")] = 0,
    limit: Annotated[int, Query(ge=1, le=1000, description="Maximum number of records to return")] = 100,
) -> WorkspacesPublic:
    """List the workspaces the caller can see in their organization."""
    return await service.list_workspaces(user=current_identity, skip=skip, limit=limit)


@router.get("/{workspace_id}")
async def get_workspace(
    service: WorkspaceServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
) -> WorkspacePublic:
    """Get one workspace."""
    return await service.get_workspace(user=current_identity, workspace_id=workspace_id)


@router.patch("/{workspace_id}")
async def update_workspace(
    service: WorkspaceServiceDep,
    traces: TraceServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
    body: WorkspaceUpdate,
) -> WorkspacePublic:
    """Rename a workspace, change its description, or turn keeping its agent sessions' content or tool output on or off.

    Turning either off keeps nothing new of it from the next export on; what is already
    stored stays until it ages out, or until ``DELETE .../trace-content`` deletes it.
    """
    return await service.update_workspace(
        user=current_identity, workspace_id=workspace_id, workspace_update=body, stop_content=traces.stop_content
    )


@router.delete("/{workspace_id}/trace-content")
async def delete_workspace_trace_content(
    service: WorkspaceServiceDep,
    traces: TraceServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
) -> Message:
    """Delete what this workspace's agent sessions were about, keeping the sessions. Its managers only."""
    await service.require_management_access(user=current_identity, workspace_id=workspace_id)
    await traces.forget_content(workspace_id)
    return Message(message="Session content deleted")


@router.delete("/{workspace_id}")
async def delete_workspace(
    service: WorkspaceServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
) -> Message:
    """Delete a workspace and its memberships. Organization owners and admins only."""
    await service.delete_workspace(user=current_identity, workspace_id=workspace_id)
    return Message(message="Workspace deleted")


@router.get("/{workspace_id}/members")
async def list_workspace_members(
    service: WorkspaceServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
    skip: Annotated[int, Query(ge=0, description="Number of records to skip")] = 0,
    limit: Annotated[int, Query(ge=1, le=1000, description="Maximum number of records to return")] = 100,
) -> WorkspaceMembersPublic:
    """List a workspace's members."""
    return await service.list_members(
        user=current_identity,
        workspace_id=workspace_id,
        skip=skip,
        limit=limit,
    )


@router.post(
    "/{workspace_id}/members/{user_id}",
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_404_NOT_FOUND: {
            "model": OrganizationRefusal,
            "description": "The workspace does not exist, or was deleted during the add.",
        },
        status.HTTP_409_CONFLICT: {
            "model": OrganizationRefusal,
            "description": "The user is already a member of the workspace.",
        },
    },
)
async def add_workspace_member(
    service: WorkspaceServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
    user_id: uuid.UUID,
    role: Annotated[WorkspaceMemberRole, Query(description=WORKSPACE_ROLE_DESCRIPTION)] = "member",
) -> WorkspaceMemberPublic:
    """Add an existing organization member to a workspace.

    The 404 for a workspace deleted during the add describes PostgreSQL. SQLite does not name the
    foreign key it enforced, so it surfaces that race as a 500.
    """
    return await service.add_member(
        user=current_identity,
        workspace_id=workspace_id,
        user_id=user_id,
        role=role,
    )


@router.patch(
    "/{workspace_id}/members/{user_id}",
    responses={
        status.HTTP_403_FORBIDDEN: {
            "model": OrganizationRefusal,
            "description": (
                "The caller does not manage the workspace, or the member is an organization owner or admin"
                " the caller does not outrank in the organization."
            ),
        },
    },
)
async def update_workspace_member_role(
    service: WorkspaceServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
    user_id: uuid.UUID,
    role: Annotated[WorkspaceMemberRole, Query(description=WORKSPACE_ROLE_DESCRIPTION)],
) -> WorkspaceMemberPublic:
    """Change a workspace member's role.

    An organization owner's or admin's workspace role is changed only by someone who outranks them in
    the organization: an organization owner for an owner, an organization owner or admin for an admin.
    A workspace owner or admin who is neither is refused.
    """
    return await service.update_member_role(
        user=current_identity,
        workspace_id=workspace_id,
        user_id=user_id,
        role=role,
    )


@router.delete(
    "/{workspace_id}/members/{user_id}",
    responses={
        status.HTTP_403_FORBIDDEN: {
            "model": OrganizationRefusal,
            "description": (
                "The caller does not manage the workspace, or the member is an organization owner or admin"
                " the caller does not outrank in the organization."
            ),
        },
    },
)
async def remove_workspace_member(
    service: WorkspaceServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
    user_id: uuid.UUID,
) -> Message:
    """Remove a member from a workspace. Idempotent.

    An organization owner or admin is removed only by someone who outranks them in the organization:
    an organization owner for an owner, an organization owner or admin for an admin. A workspace
    owner or admin who is neither is refused.
    """
    await service.remove_member(user=current_identity, workspace_id=workspace_id, user_id=user_id)
    return Message(message="Workspace member removed")
