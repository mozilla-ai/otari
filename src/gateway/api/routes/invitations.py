from fastapi import APIRouter, Request, status

from gateway.api.deps import CurrentIdentity, InvitationAcceptanceDep
from gateway.api.routes._public_auth import throttle_public_auth
from gateway.schemas.organizations import (
    AcceptedInvitationPublic,
    InvitationFactsPublic,
    InvitationTokenRequest,
)
from gateway.services.organizations import AcceptingPerson

router = APIRouter(prefix="/invitations", tags=["invitations"])


@router.post("/validate")
async def validate_invitation(
    request: Request,
    acceptance: InvitationAcceptanceDep,
    body: InvitationTokenRequest,
) -> InvitationFactsPublic:
    """Read what an invitation offers, for the page to render before its holder decides.

    Answers 404 for a link that opens nothing, which is the one answer a link
    that was never valid, has lapsed, was canceled or was declined all get, so
    its holder learns which from none of them.
    """
    throttle_public_auth(request)
    preview = await acceptance.preview(body.token)
    return InvitationFactsPublic(
        invited_email=preview.invited_email,
        inviter_email=preview.facts.inviter_email,
        inviter_name=preview.facts.inviter_name,
        organization_name=preview.facts.organization_name,
        proven_domains=preview.facts.proven_domains,
        role=preview.facts.role,
        workspace_names=preview.facts.workspace_names,
    )


@router.post("/accept")
async def accept_invitation(
    acceptance: InvitationAcceptanceDep,
    current_identity: CurrentIdentity,
    body: InvitationTokenRequest,
) -> AcceptedInvitationPublic:
    """Join the organization this invitation offers, as the signed-in caller.

    The link works once. Answers 403 where the caller does not hold the invited
    address, and where the organization admits members only through its own
    connection. Answers 404 for a link that opens nothing.

    Not throttled with the two public routes: a caller with no session is
    refused before anything here is read, so this is no token oracle, and the
    sign-in budget is not the one to spend on an authenticated request.
    """
    accepted = await acceptance.accept(
        body.token,
        by=AcceptingPerson(email=current_identity.email, user_id=current_identity.id),
    )
    return AcceptedInvitationPublic(
        organization_id=accepted.organization_id,
        organization_name=accepted.organization_name,
        role=accepted.role,
    )


@router.post("/decline", status_code=status.HTTP_204_NO_CONTENT)
async def decline_invitation(
    request: Request,
    acceptance: InvitationAcceptanceDep,
    body: InvitationTokenRequest,
) -> None:
    """Decline an invitation, which stops its link working.

    The inviting organization is not told. Its admins go on seeing the
    invitation as pending until its deadline passes, and may give it a fresh
    link, which the invitee is free to decline again.

    Answers 404 for a link that opens nothing, on the terms the preview does.
    """
    throttle_public_auth(request)
    await acceptance.decline(body.token)
