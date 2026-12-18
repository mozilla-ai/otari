import uuid
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, Query, status
from pydantic import BaseModel, Field

from gateway.api.deps import (
    ActingMemberDep,
    CurrentIdentity,
    InvitationsDep,
    MembershipOrganizationServiceDep,
    OIDCConnectionServiceDep,
    OrganizationDomainServiceDep,
    PersonGrowthSignalPortDep,
    get_config,
    verify_master_key,
)
from gateway.core.config import GatewayConfig
from gateway.core.surface import Surface
from gateway.models.tenancy import (
    MAX_BULK_INVITATIONS,
    ActiveOrganizationMemberPublic,
    ActiveOrganizationMembersPublic,
    ActiveOrganizationMemberUpdateRequest,
    ActiveOrganizationUpdateRequest,
    BulkInviteOrganizationMembersRequest,
    CallerOrganizationMembershipsPublic,
    InviteOrganizationMemberRequest,
    MembershipEndedReason,
    Organization,
    OrganizationCreateRequest,
    OrganizationDomainCreateRequest,
    OrganizationDomainPublic,
    OrganizationDomainsPublic,
    OrganizationDomainUpdateRequest,
    OrganizationMemberRole,
    OrganizationMembershipContextPublic,
    OrganizationPublic,
    PrivateInferenceUpdateRequest,
    SwitchActiveOrganizationRequest,
    WorkspaceAssignmentRequest,
)
from gateway.ports.growth_signal_port import GrowthAction, GrowthSignalPort
from gateway.schemas.organizations import (
    BulkInvitationsPublic,
    InvitationResendPublic,
    InvitationSenderPublic,
    InvitationWorkspacePublic,
    IssuedInvitationPublic,
    OrganizationInvitationPublic,
    OrganizationInvitationsPublic,
    OrganizationRefusal,
    RefusedAddressPublic,
)
from gateway.services.organizations import (
    MAX_INVITATION_PAGE_SIZE,
    ActingMember,
    InvitationEntry,
    InvitationOffer,
    IssuedInvitation,
    OfferedWorkspace,
)

# Auth is declared on the router so a future handler taking no CurrentIdentity is not left
# unauthenticated.
router = APIRouter(
    prefix="/organizations",
    tags=["organizations"],
    dependencies=[Depends(verify_master_key)],
)

SURFACE = Surface("organizations")


class Message(BaseModel):
    """A human-readable acknowledgment for an operation with nothing to return."""

    message: str = Field(description="What happened.")


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_403_FORBIDDEN: {
            "model": OrganizationRefusal,
            "description": "Signup is closed and the caller is not an active member of any organization.",
        }
    },
)
async def create_organization(
    service: MembershipOrganizationServiceDep,
    current_identity: CurrentIdentity,
    body: OrganizationCreateRequest,
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> OrganizationPublic:
    """Create an organization with the caller as its owner.

    Takes a name; the slug is derived from it with a random suffix, so two
    organizations may share a name and a later rename does not move the slug.
    A default workspace is provisioned alongside, because an organization
    without one has nowhere to hold a key, a budget or a usage row.

    The caller is **not** moved into it. Switching is a separate call
    (``POST /me/switch``), so creating an organization does not change what the
    rest of the caller's session is looking at.

    Where signup is closed, the caller must already be an active member of an
    organization; a caller with none is refused with a 403.
    """
    return await service.create_organization_for_user(
        user=current_identity,
        request=body,
        config=config,
    )


@router.get(
    "/me",
    responses={
        status.HTTP_404_NOT_FOUND: {
            "model": OrganizationRefusal,
            "description": "The caller is an active member of no organization.",
        }
    },
)
async def get_active_organization_context(
    service: MembershipOrganizationServiceDep,
    current_identity: CurrentIdentity,
    connections: OIDCConnectionServiceDep,
) -> OrganizationMembershipContextPublic:
    """Get the caller's active organization and their standing in it."""
    return await service.get_active_membership_context_for_user(current_identity, sso_enforcement=connections)


@router.patch("/me")
async def update_active_organization(
    service: MembershipOrganizationServiceDep,
    current_identity: CurrentIdentity,
    body: ActiveOrganizationUpdateRequest,
) -> OrganizationMembershipContextPublic:
    """Rename the caller's active organization."""
    return await service.update_active_organization_for_user(
        user=current_identity,
        organization_name=body.name,
    )


@router.put("/me/private-inference")
async def set_private_inference(
    service: MembershipOrganizationServiceDep,
    current_identity: CurrentIdentity,
    body: PrivateInferenceUpdateRequest,
) -> OrganizationMembershipContextPublic:
    """Choose whether the caller's organization lets its members use private inference.

    Owners and admins only. Private inference relays requests Otari cannot read,
    so the organization's mandated guardrails cannot run on them: it is allowed
    by default unless the organization mandates guardrails, and ``enabled``
    overrides that either way. ``null`` returns to the default.
    """
    return await service.set_private_inference_for_user(user=current_identity, enabled=body.enabled)


@router.delete(
    "/me",
    responses={
        status.HTTP_400_BAD_REQUEST: {
            "model": OrganizationRefusal,
            "description": "It is the deployment's default organization, or the only one the caller belongs to.",
        },
        status.HTTP_403_FORBIDDEN: {
            "model": OrganizationRefusal,
            "description": "The caller is not an owner or admin of the organization.",
        },
        status.HTTP_409_CONFLICT: {
            "model": OrganizationRefusal,
            "description": "The organization still holds usage, API keys, aliases or routing policies.",
        },
    },
)
async def delete_active_organization(
    service: MembershipOrganizationServiceDep,
    current_identity: CurrentIdentity,
    connections: OIDCConnectionServiceDep,
) -> OrganizationMembershipContextPublic:
    """Delete the caller's active organization, if it has no usage, and move the caller out of it.

    Owners and admins only. Its workspaces, memberships, invitations and
    organization-level settings go with it. Refused for the deployment's default
    organization, for the only organization the caller belongs to, and for one
    whose workspaces still hold usage, API keys, aliases or routing policies, so
    a deletion never takes spend history with it.

    Answers with the caller's context in the organization they are moved to: the
    oldest of their other memberships that admits them. One requiring sign-in
    through its own connection admits a member who holds a link to it, and the
    account its enforcement exempts, and nobody else.
    """
    return await service.delete_active_organization_for_user(user=current_identity, sso_enforcement=connections)


@router.get("/me/memberships")
async def list_caller_organization_memberships(
    service: MembershipOrganizationServiceDep,
    connections: OIDCConnectionServiceDep,
    current_identity: CurrentIdentity,
    skip: Annotated[int, Query(ge=0, description="Number of records to skip")] = 0,
    limit: Annotated[int, Query(ge=1, le=1000, description="Maximum number of records to return")] = 100,
) -> CallerOrganizationMembershipsPublic:
    """List the organizations the caller belongs to, and their role in each.

    The caller's own active memberships, not a directory of the deployment's
    organizations: this is what an organization switcher renders, and one row
    carries ``is_active_organization`` so it can mark the current one. Not to be
    confused with ``GET /me/members``, which is the active organization's
    memberships. An organization whose own SSO enforcement refuses the caller is left off.
    """

    async def blocked(organization: Organization) -> bool:
        return await connections.blocks_membership(user=current_identity, organization=organization)

    return await service.list_organization_memberships_for_user(
        user=current_identity,
        skip=skip,
        limit=limit,
        blocked=blocked,
    )


@router.post("/me/switch")
async def switch_active_organization(
    service: MembershipOrganizationServiceDep,
    connections: OIDCConnectionServiceDep,
    current_identity: CurrentIdentity,
    body: SwitchActiveOrganizationRequest,
) -> OrganizationMembershipContextPublic:
    """Point the caller's identity at another organization they belong to.

    Distinct from ``PATCH /me``, which renames the organization already active.
    This changes which organization every later request is scoped to, so
    workspaces, keys, budgets and usage all follow it. Answers 404 for an
    organization the caller holds no active membership in, whether or not it
    exists, and for one whose own SSO enforcement refuses the caller.
    """

    async def blocked(organization: Organization) -> bool:
        return await connections.blocks_membership(user=current_identity, organization=organization)

    return await service.switch_active_organization_for_user(
        user=current_identity,
        organization_id=body.organization_id,
        blocked=blocked,
    )


@router.get("/me/members")
async def list_active_organization_members(
    service: MembershipOrganizationServiceDep,
    current_identity: CurrentIdentity,
    skip: Annotated[int, Query(ge=0, description="Number of records to skip")] = 0,
    limit: Annotated[int, Query(ge=1, le=1000, description="Maximum number of records to return")] = 100,
    search: Annotated[
        str | None,
        Query(
            max_length=200,
            description="Narrow to members whose name or email contains this text, case-insensitively.",
        ),
    ] = None,
    ended: Annotated[
        MembershipEndedReason | None,
        Query(
            description=(
                "List the memberships that ended this way instead of the current ones. "
                "Organization owners and admins only."
            ),
        ),
    ] = None,
) -> ActiveOrganizationMembersPublic:
    """List the members of the caller's active organization.

    ``search`` narrows the page and the count together, so a caller offering
    these members as options can ask for the matches instead of filtering
    whatever page it happened to fetch.

    The views are exclusive: no member is in two of them.
    """
    return await service.list_active_organization_members_for_user(
        user=current_identity,
        skip=skip,
        limit=limit,
        search=search,
        ended=ended,
    )


@router.patch("/me/members/{organization_member_id}")
async def update_active_organization_member(
    service: MembershipOrganizationServiceDep,
    connections: OIDCConnectionServiceDep,
    current_identity: CurrentIdentity,
    organization_member_id: uuid.UUID,
    body: ActiveOrganizationMemberUpdateRequest,
) -> ActiveOrganizationMemberPublic:
    """Change a member's role. Organization owners and admins only."""
    return await service.update_active_organization_member_for_user(
        user=current_identity,
        organization_member_id=organization_member_id,
        request=body,
        sso_enforcement=connections,
    )


@router.post("/me/members/{organization_member_id}/restore")
async def restore_active_organization_member(
    service: MembershipOrganizationServiceDep,
    connections: OIDCConnectionServiceDep,
    current_identity: CurrentIdentity,
    organization_member_id: uuid.UUID,
) -> ActiveOrganizationMemberPublic:
    """Restore a member an owner or admin removed. Organization owners and admins only.

    Refused with 409 for an invited membership, whose holder accepts the invitation themselves,
    and for a membership that anything other than a removal by an owner or admin ended. A
    membership that has not ended is returned unchanged.
    """
    return await service.restore_active_organization_member_for_user(
        user=current_identity,
        organization_member_id=organization_member_id,
        sso_enforcement=connections,
    )


@router.delete("/me/members/{organization_member_id}")
async def remove_active_organization_member(
    service: MembershipOrganizationServiceDep,
    current_identity: CurrentIdentity,
    organization_member_id: uuid.UUID,
) -> Message:
    """Remove a member by suspending their membership, keeping their history resolvable."""
    await service.remove_active_organization_member_for_user(
        user=current_identity,
        organization_member_id=organization_member_id,
    )
    return Message(message="Organization member removed")


def _offer_of(role: OrganizationMemberRole, assignments: list[WorkspaceAssignmentRequest] | None) -> InvitationOffer:
    """The terms a request body asks an invitation to offer."""
    return InvitationOffer(
        role=role,
        workspaces=[
            OfferedWorkspace(role=assignment.role, workspace_id=assignment.workspace_id)
            for assignment in assignments or []
        ],
    )


async def _report_invited(
    growth: GrowthSignalPort | None,
    by: ActingMember,
    *,
    background_tasks: BackgroundTasks,
    inviter_email: str | None,
    role: OrganizationMemberRole,
    count: int,
) -> None:
    """Report ``count`` issued invitations, one per address, where there is anywhere to report them.

    ``inviter_email`` is the one thing ``by`` cannot answer, and it is what a vendor keys a person on.
    """
    if growth is None:
        return
    for _ in range(count):
        await growth.record_action(
            background_tasks=background_tasks,
            action=GrowthAction.MEMBER_INVITED,
            user_id=by.user_id,
            email=inviter_email,
            organization_id=by.organization_id,
            details={"role": role},
        )


def _invitation_public(entry: InvitationEntry) -> OrganizationInvitationPublic:
    """Shape one of the caller's organization's invitations for the wire."""
    return OrganizationInvitationPublic(
        created_at=entry.created_at,
        email=entry.email,
        expires_at=entry.expires_at,
        id=entry.id,
        invited_by=(
            InvitationSenderPublic(
                email=entry.invited_by.email, full_name=entry.invited_by.full_name, user_id=entry.invited_by.user_id
            )
            if entry.invited_by is not None
            else None
        ),
        resend=InvitationResendPublic(available_at=entry.resend.available_at, refusal=entry.resend.refusal),
        role=entry.role,
        state=entry.state,
        workspaces=[
            InvitationWorkspacePublic(role=workspace.role, workspace_id=workspace.workspace_id)
            for workspace in entry.workspaces
        ],
    )


@router.get("/me/member-invitations")
async def list_active_organization_member_invitations(
    invitations: InvitationsDep,
    by: ActingMemberDep,
    skip: Annotated[int, Query(ge=0, description="Number of records to skip")] = 0,
    limit: Annotated[
        int, Query(ge=1, le=MAX_INVITATION_PAGE_SIZE, description="Maximum number of records to return")
    ] = 100,
    workspace_id: Annotated[
        uuid.UUID | None,
        Query(
            description=(
                "Only the invitations whose invitee will be in this workspace once they join: those that offer it, "
                "and those that offer the organization's owner or admin role."
            )
        ),
    ] = None,
    email: Annotated[
        list[str] | None,
        Query(
            max_length=MAX_BULK_INVITATIONS,
            description="Only the invitations to these addresses. Repeat the parameter for several.",
        ),
    ] = None,
) -> OrganizationInvitationsPublic:
    """List the unanswered invitations of the caller's active organization, oldest first.

    Organization owners and admins read every invitation. An owner or admin of
    a workspace who does not manage the organization may read those to their
    workspace by passing ``workspace_id``: each shows that workspace's placement
    alone, and ``resend`` refuses them with ``organization_admins_only``. An
    invitation stays listed once its deadline has passed, so an admin can see
    what lapsed and give it a fresh link.

    ``resend`` answers this caller rather than the organization: the owner-only
    rule reads the caller's role, so one answer does not serve two callers.
    """
    entries, count = await invitations.page(by, skip=skip, limit=limit, workspace_id=workspace_id, emails=email)
    return OrganizationInvitationsPublic(data=[_invitation_public(entry) for entry in entries], count=count)


def _issued_public(issued: IssuedInvitation) -> IssuedInvitationPublic:
    """Shape one just-issued invitation for the wire."""
    return IssuedInvitationPublic(
        accept_link=issued.accept_link,
        email=issued.email,
        invitation=_invitation_public(issued.invitation),
    )


@router.post("/me/member-invitations", status_code=status.HTTP_201_CREATED)
async def invite_active_organization_member(
    invitations: InvitationsDep,
    by: ActingMemberDep,
    current_identity: CurrentIdentity,
    growth: PersonGrowthSignalPortDep,
    background_tasks: BackgroundTasks,
    body: InviteOrganizationMemberRequest,
) -> IssuedInvitationPublic:
    """Invite an address to the caller's active organization. Organization owners and admins only.

    Nothing is recorded against the address until it answers: the invitation is
    the whole record, and the membership is written when the invitee joins
    (``POST /api/v1/invitations/accept``).

    ``accept_link`` is carried only where this deployment cannot send the link
    to the invitee, for the caller to hand over themselves. The response says
    nothing about whether a message arrived, because no sender can.

    An address this organization has already invited is refused. Send that
    invitation again instead.
    """
    issued = await invitations.invite(by, body.email, _offer_of(body.role, body.workspace_assignments))
    await _report_invited(
        growth,
        by,
        background_tasks=background_tasks,
        inviter_email=current_identity.email,
        role=issued.invitation.role,
        count=1,
    )
    return _issued_public(issued)


@router.post("/me/member-invitations/bulk")
async def bulk_invite_active_organization_members(
    invitations: InvitationsDep,
    by: ActingMemberDep,
    current_identity: CurrentIdentity,
    growth: PersonGrowthSignalPortDep,
    background_tasks: BackgroundTasks,
    body: BulkInviteOrganizationMembersRequest,
) -> BulkInvitationsPublic:
    """Invite several addresses to the caller's active organization at once.

    Organization owners and admins only. Every address is offered the same role
    and the same workspaces. An address that is refused lands in ``refused``
    with its reason rather than failing the request, so the answer is 200 even
    where every one of them was refused.
    """
    result = await invitations.invite_many(by, body.emails, _offer_of(body.role, body.workspace_assignments))
    await _report_invited(
        growth,
        by,
        background_tasks=background_tasks,
        inviter_email=current_identity.email,
        role=body.role,
        count=len(result.issued),
    )
    return BulkInvitationsPublic(
        issued=[_issued_public(issued) for issued in result.issued],
        refused=[
            RefusedAddressPublic(code=refused.refusal.error_code, detail=str(refused.refusal), email=refused.email)
            for refused in result.refused
        ],
    )


@router.post("/me/member-invitations/{invitation_id}/resend")
async def resend_active_organization_member_invitation(
    invitations: InvitationsDep,
    by: ActingMemberDep,
    invitation_id: uuid.UUID,
) -> IssuedInvitationPublic:
    """Send an invitation again, with a fresh link and a fresh deadline. Organization owners and admins only.

    The old link stops working. How many times an invitation may be sent again,
    and how long the caller waits between sends, are the organization's own
    limits, and the list says which of them stops a resend before the caller
    asks for one.
    """
    return _issued_public(await invitations.resend(by, invitation_id))


@router.delete("/me/member-invitations/{invitation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def cancel_active_organization_member_invitation(
    invitations: InvitationsDep,
    by: ActingMemberDep,
    invitation_id: uuid.UUID,
) -> None:
    """Cancel an unanswered invitation, within its deadline or past it. Organization owners and admins only.

    The link stops working. Nothing is left behind, so the same address can be
    invited again.
    """
    await invitations.cancel(by, invitation_id)


# A claim's public form carries the TXT value that completes it, so who may read one is the same
# question as who may create one.


@router.get("/me/domains")
async def list_active_organization_domains(
    service: OrganizationDomainServiceDep,
    current_identity: CurrentIdentity,
) -> OrganizationDomainsPublic:
    """List the caller's organization's email-domain claims. Owners and admins only."""
    return await service.list_domains_for_user(user=current_identity)


@router.post("/me/domains", status_code=status.HTTP_201_CREATED)
async def create_active_organization_domain(
    service: OrganizationDomainServiceDep,
    current_identity: CurrentIdentity,
    body: OrganizationDomainCreateRequest,
) -> OrganizationDomainPublic:
    """Claim an email domain for the caller's organization. Owners and admins only.

    The claim starts unverified and does nothing.
    ``POST /me/domains/{id}/verify`` verifies it by finding the record in ``verification_record`` at the domain's apex.
    Verifying is refused while another organization has a current proof of the same domain.
    A public email provider is refused, and so is a domain this organization has already claimed.
    """
    return await service.create_domain_for_user(user=current_identity, request=body)


@router.patch("/me/domains/{organization_domain_id}")
async def update_active_organization_domain(
    service: OrganizationDomainServiceDep,
    current_identity: CurrentIdentity,
    organization_domain_id: uuid.UUID,
    body: OrganizationDomainUpdateRequest,
) -> OrganizationDomainPublic:
    """Change a claim's auto-join role or enabled flag. Owners and admins only.

    The domain itself and its verification state are not editable: a different
    domain is a different claim and needs its own proof.
    """
    return await service.update_domain_for_user(
        user=current_identity,
        organization_domain_id=organization_domain_id,
        request=body,
    )


@router.post("/me/domains/{organization_domain_id}/verify")
async def verify_active_organization_domain(
    service: OrganizationDomainServiceDep,
    current_identity: CurrentIdentity,
    organization_domain_id: uuid.UUID,
) -> OrganizationDomainPublic:
    """Prove control of a claimed domain via its DNS TXT record. Owners and admins only.

    Idempotent, and answers 400 while the record is not visible yet, which is
    the expected answer straight after publishing one.
    """
    return await service.verify_domain_for_user(
        user=current_identity,
        organization_domain_id=organization_domain_id,
    )


@router.delete("/me/domains/{organization_domain_id}")
async def delete_active_organization_domain(
    service: OrganizationDomainServiceDep,
    current_identity: CurrentIdentity,
    organization_domain_id: uuid.UUID,
) -> Message:
    """Drop an email-domain claim. Owners and admins only.

    Members who already joined through it keep their membership: they are
    colleagues by then, not an artifact of the claim.
    """
    await service.delete_domain_for_user(
        user=current_identity,
        organization_domain_id=organization_domain_id,
    )
    return Message(message="Organization email domain removed")
