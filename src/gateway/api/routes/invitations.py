from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, Request, status

from gateway.api.deps import (
    GrowthSignalPortDep,
    IdentityServiceDep,
    InvitationAcceptanceDep,
    InvitationClaimSettingsDep,
    MembershipOrganizationServiceDep,
    OrganizationServiceDep,
    get_config,
)
from gateway.api.routes._public_auth import client_origin, throttle_public_auth
from gateway.core.config import GatewayConfig
from gateway.models.tenancy import (
    AcceptInvitationRequest,
    AcceptInvitationResultPublic,
    InvitationPreviewPublic,
    ValidateInvitationRequest,
)
from gateway.schemas.organizations import DeclineInvitationRequest
from gateway.services.tenancy import report_new_account

router = APIRouter(prefix="/invitations", tags=["invitations"])


@router.post("/validate")
async def validate_invitation(
    request: Request,
    service: OrganizationServiceDep,
    claims: InvitationClaimSettingsDep,
    body: ValidateInvitationRequest,
) -> InvitationPreviewPublic:
    """Look up a pending invitation by its token, for the accept page to render before committing.

    A ``POST`` with the token in the body, not a ``GET`` with it in the URL:
    the token is a bearer credential, and a URL path is what an access log or
    an intermediate proxy routinely retains.
    """
    throttle_public_auth(request)
    return await service.get_invitation_preview(body.token, claims=claims)


@router.post("/accept")
async def accept_invitation(
    request: Request,
    background_tasks: BackgroundTasks,
    service: MembershipOrganizationServiceDep,
    claims: InvitationClaimSettingsDep,
    growth: GrowthSignalPortDep,
    identities: IdentityServiceDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
    body: AcceptInvitationRequest,
) -> AcceptInvitationResultPublic:
    """Accept a pending invitation, resolving it to an active membership and optionally setting a first password.

    Setting a first password makes the account usable for the first time, so it
    is reported to ``GrowthSignalPort`` as a signup.
    """
    throttle_public_auth(request)
    acceptance = await service.accept_invitation(
        body.token,
        claims=claims,
        blocked_addresses=identities,
        password=body.password,
        full_name=body.full_name,
        terms_accepted=body.terms_accepted,
        ip_consent=body.ip_consent,
        origin=client_origin(request, config),
    )
    await report_new_account(growth, acceptance.claimed, background_tasks=background_tasks)
    return acceptance.result


@router.post("/decline", status_code=status.HTTP_204_NO_CONTENT)
async def decline_invitation(
    request: Request,
    acceptance: InvitationAcceptanceDep,
    body: DeclineInvitationRequest,
) -> None:
    """Decline an invitation, which stops its link working.

    The inviting organization is not told. Its admins go on seeing the
    invitation as pending until its deadline passes, and may give it a fresh
    link, which the invitee is free to decline again.

    Answers 404 for a link that opens nothing, which is the one answer a link
    that was never valid, has lapsed, was canceled or was already declined all
    get, so its holder learns which from none of them.
    """
    throttle_public_auth(request)
    await acceptance.decline(body.token)
