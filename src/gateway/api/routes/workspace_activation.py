import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, status

from gateway.api.deps import (
    CurrentIdentity,
    PersonGrowthSignalPortDep,
    WorkspaceActivationServiceDep,
    verify_master_key,
)
from gateway.api.routes.organizations import Message
from gateway.services.tenancy.workspace_activation_service import (
    ActivationApiKeyPublic,
    WorkspaceActivationPublic,
)

router = APIRouter(
    prefix="/workspaces/{workspace_id}/activation",
    tags=["workspace-activation"],
    dependencies=[Depends(verify_master_key)],
)


@router.get("")
async def get_workspace_activation(
    service: WorkspaceActivationServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
) -> WorkspaceActivationPublic:
    """Where a workspace stands on its first successful request.

    Readable by any member who can see the workspace. Whether the guide should
    actually be offered to this caller is ``experience_eligible``, which also
    answers false when the deployment has the flow turned off
    (``activation_guide``), so a dashboard left open stops offering it without
    needing to be reloaded.
    """
    return await service.get_status(user=current_identity, workspace_id=workspace_id)


@router.post("/key", status_code=status.HTTP_201_CREATED)
async def create_workspace_activation_key(
    service: WorkspaceActivationServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
    growth: PersonGrowthSignalPortDep,
    background_tasks: BackgroundTasks,
) -> ActivationApiKeyPublic:
    """Issue the setup API key, rotating the one the guide already issued.

    The workspace's for its owners and admins, the caller's own for a member who
    does not manage it; a viewer of the workspace or of its organization is
    refused. The plaintext is returned once and never stored, so a second press
    rotates the caller's own working key rather than collecting a second one;
    another manager's key, or one switched off or expired, is left as it is and
    a new one issued. Answers 409 once the guide is finished or was dismissed,
    and to a caller whose user an operator deleted. The key is the caller's own,
    so a demotion to viewer or a deactivation switches it off.
    """
    return await service.issue_api_key(
        user=current_identity, workspace_id=workspace_id, growth=growth, background_tasks=background_tasks
    )


@router.post("/dismiss")
async def dismiss_workspace_activation(
    service: WorkspaceActivationServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
) -> Message:
    """Retire the guide for this workspace. Permanent, and idempotent.

    For a member who does not manage the workspace, for them alone; a viewer is
    refused. It retires the card and nothing else: the key the guide issued
    keeps working, because the operator asked for it and may well have pasted it
    somewhere already. Revoking one is the Keys page's job.
    """
    await service.dismiss(user=current_identity, workspace_id=workspace_id)
    return Message(message="Setup guide dismissed")
