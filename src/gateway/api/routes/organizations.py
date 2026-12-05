"""Organization context, membership, and switching.

Thin composition over `gateway.services.tenancy.organization_service`: resolve
the caller's identity, call the service, return its typed result. The response
models come from `gateway.models.tenancy` and are the contracts the dashboard's
generated client is built from, so they keep the platform's shapes.

Nearly every path is scoped to ``/me``, the organization the caller's identity
is pointed at, and cannot name an organization at all. ``POST /me/switch`` is
the one that can, because moving that pointer is the one operation that has to
be told where to; it answers 404 for an organization the caller holds no active
membership in, so the boundary holds there too.

**Why create, switch, and the membership list are here.** A deployment
boots one organization and almost always keeps exactly that, but a
second one is already reachable: invite an address that belongs to an
organization elsewhere on this deployment, they accept, and they hold two
memberships with nothing to switch between them. The tables are this
repository's, and so are the invariants a second organization needs (who
becomes its owner, what its slug is, that it has a workspace to work in), so an
overlay contributing no tables could only fork them. See mozilla-ai/otari#715.

``DELETE /me`` removes an organization only while nothing has been recorded
against it, because every historical attribution resolves through rows that
hang off it.
"""

import uuid
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, Query, status
from pydantic import BaseModel, Field

from gateway.api.deps import (
    BudgetServiceDep,
    CurrentIdentity,
    IdentityServiceDep,
    InvitationMailLimitDep,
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
    AcceptedMembershipPublic,
    ActiveOrganizationMemberCreateRequest,
    ActiveOrganizationMemberCreateResultPublic,
    ActiveOrganizationMemberPublic,
    ActiveOrganizationMembersPublic,
    ActiveOrganizationMemberUpdateRequest,
    ActiveOrganizationUpdateRequest,
    BulkInviteOrganizationMembersRequest,
    BulkInviteOrganizationMembersResultPublic,
    CallerOrganizationMembershipsPublic,
    InviteOrganizationMemberRequest,
    InviteOrganizationMemberResultPublic,
    Organization,
    OrganizationCreateRequest,
    OrganizationDomainCreateRequest,
    OrganizationDomainPublic,
    OrganizationDomainsPublic,
    OrganizationDomainUpdateRequest,
    OrganizationMembershipContextPublic,
    OrganizationPublic,
    PendingOrganizationInvitationsPublic,
    PrivateInferenceUpdateRequest,
    ResidencyFloorUpdateRequest,
    SwitchActiveOrganizationRequest,
)
from gateway.schemas.budgets import MyBudgetPublic
from gateway.schemas.organizations import OrganizationRefusal

# Auth is declared on the router, not left to arrive through `CurrentIdentity`:
# every handler here happens to take one today, and a future handler that did
# not would be unauthenticated with nothing to notice.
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


@router.get(
    "/me/my-budget",
    responses={
        status.HTTP_404_NOT_FOUND: {
            "model": OrganizationRefusal,
            "description": "No personal spend ceiling applies to the caller in their active organization.",
        }
    },
)
async def get_caller_organization_budget(
    service: BudgetServiceDep,
    current_identity: CurrentIdentity,
) -> MyBudgetPublic:
    """Get the binding personal spend ceiling for the caller in their active organization."""
    return await service.get_my_organization_budget(user=current_identity)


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


@router.put("/me/residency-floor")
async def set_active_organization_residency_floor(
    service: MembershipOrganizationServiceDep,
    current_identity: CurrentIdentity,
    body: ResidencyFloorUpdateRequest,
) -> OrganizationPublic:
    """Set or clear the caller's organization's residency floor.

    Organization owners and admins only. The floor binds every request made
    with the organization's keys: the effective bar is
    ``max(request_bar, org_floor)``, so a member can raise the requirement
    from a request but never lower the floor, and a key with no
    ``allowed_models`` restriction is not exempt. Pass ``residency_floor:
    null`` to clear it.
    """
    return await service.update_residency_floor_for_user(
        user=current_identity,
        residency_floor=body.residency_floor,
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
) -> ActiveOrganizationMembersPublic:
    """List the members of the caller's active organization.

    ``search`` narrows the page and the count together, so a caller offering
    these members as options can ask for the matches instead of filtering
    whatever page it happened to fetch.
    """
    return await service.list_active_organization_members_for_user(
        user=current_identity,
        skip=skip,
        limit=limit,
        search=search,
    )


@router.post("/me/members", status_code=status.HTTP_201_CREATED)
async def create_active_organization_member(
    service: MembershipOrganizationServiceDep,
    current_identity: CurrentIdentity,
    body: ActiveOrganizationMemberCreateRequest,
    identities: IdentityServiceDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> ActiveOrganizationMemberCreateResultPublic:
    """Add a member to the caller's active organization, by email address.

    Organization owners and admins only. The member is active immediately, with
    no invitation to accept and no email sent, so the person has to be told
    some other way. An address that belongs to no identity yet creates one,
    which gets in by signing up, by "Forgot your password?" or by a Google or
    GitHub sign-in; on a deployment with no mail and no provider it waits for
    an operator's password link, so invite it instead
    (``POST /me/member-invitations``), whose link can set its first password.

    On a deployment with ``open_signup`` on, only a deployment operator may add
    members this way (403 for anyone else, who invites instead). An address at an
    email domain another organization has verified is refused with 409.
    """
    return await service.create_active_organization_member_for_user(
        user=current_identity, request=body, blocked_addresses=identities, open_signup=config.open_signup
    )


@router.patch("/me/members/{organization_member_id}")
async def update_active_organization_member(
    service: MembershipOrganizationServiceDep,
    connections: OIDCConnectionServiceDep,
    current_identity: CurrentIdentity,
    organization_member_id: uuid.UUID,
    body: ActiveOrganizationMemberUpdateRequest,
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> ActiveOrganizationMemberPublic:
    """Change a member's role or status. Organization owners and admins only.

    On a deployment with ``open_signup`` on, only a deployment operator may make
    active a member who never accepted an invitation (403 for anyone else).
    """
    return await service.update_active_organization_member_for_user(
        user=current_identity,
        organization_member_id=organization_member_id,
        request=body,
        sso_enforcement=connections,
        open_signup=config.open_signup,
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


@router.get("/me/pending-memberships")
async def list_caller_pending_memberships(
    service: MembershipOrganizationServiceDep,
    current_identity: CurrentIdentity,
    skip: Annotated[int, Query(ge=0, description="Number of records to skip")] = 0,
    limit: Annotated[int, Query(ge=1, le=1000, description="Maximum number of records to return")] = 100,
) -> PendingOrganizationInvitationsPublic:
    """List the organization invitations still awaiting the caller.

    The invitee's side of the invitation flow, where ``/me/member-invitations``
    is the admin's. Not to be confused with ``GET /me/memberships``, which
    lists the organizations the caller is already an active member of and
    deliberately omits an ``invited`` one.

    Takes no token, unlike ``/api/v1/invitations/*``: those are public because the
    recipient of an emailed link holds nothing else to prove anything with,
    while this caller is authenticated as the addressee and the membership's
    own ``user_id`` is what scopes the answer. An invitation whose deadline has
    passed is omitted rather than listed as unactionable.
    """
    return await service.list_pending_organization_invitations_for_user(
        user=current_identity,
        skip=skip,
        limit=limit,
    )


@router.post("/me/pending-memberships/{organization_member_id}/accept")
async def accept_caller_pending_membership(
    service: MembershipOrganizationServiceDep,
    current_identity: CurrentIdentity,
    organization_member_id: uuid.UUID,
    identities: IdentityServiceDep,
) -> AcceptedMembershipPublic:
    """Accept an invitation addressed to the caller, resolving it to an active membership.

    Does the same work as ``POST /api/v1/invitations/accept``, including the
    workspace assignments parked at invite time. Addressed by membership id
    rather than by token: the caller is already the addressee, so a token would
    add nothing their session does not carry. It answers the membership alone,
    because the next step that route carries is for a visitor whose only
    credential is a link.

    Idempotent for any membership the caller already holds ``active``, which is
    what two clicks before the list refreshes produces: it answers that
    membership's organization and role rather than a 404 for an action that
    worked. Deliberately not narrowed to memberships that got there by
    accepting, which would cost a lookup to tell the two apart and answer a
    caller nothing they cannot already read from ``GET /me/memberships``.

    Answers 404 for a membership that is not the caller's own, whether or not
    it exists, and for one of theirs that is neither ``active`` nor holding an
    invitation. An invitation that has lapsed answers 400.
    """
    return await service.accept_pending_membership_for_user(
        user=current_identity,
        organization_member_id=organization_member_id,
        blocked_addresses=identities,
    )


@router.post("/me/pending-memberships/{organization_member_id}/decline")
async def decline_caller_pending_membership(
    service: MembershipOrganizationServiceDep,
    current_identity: CurrentIdentity,
    organization_member_id: uuid.UUID,
) -> Message:
    """Decline an invitation addressed to the caller.

    Lands the pair where a revoke does: the invitation cancelled and the
    membership suspended rather than deleted, which is what stops the emailed
    link from later reviving a declined invitation. A future invite to the same
    address revives the membership.
    """
    await service.decline_pending_membership_for_user(
        user=current_identity,
        organization_member_id=organization_member_id,
    )
    return Message(message="Invitation declined")


@router.post("/me/member-invitations", status_code=status.HTTP_201_CREATED)
async def invite_active_organization_member(
    service: MembershipOrganizationServiceDep,
    current_identity: CurrentIdentity,
    config: Annotated[GatewayConfig, Depends(get_config)],
    mail_limit: InvitationMailLimitDep,
    body: InviteOrganizationMemberRequest,
    identities: IdentityServiceDep,
    growth: PersonGrowthSignalPortDep,
    background_tasks: BackgroundTasks,
) -> InviteOrganizationMemberResultPublic:
    """Invite an address to the caller's active organization by email.

    Organization owners and admins only. Unlike ``POST /me/members``, the
    membership lands ``invited`` rather than ``active``: it becomes active
    once the recipient accepts (``POST /api/v1/invitations/accept``). When the
    email did not go out (``mail_sent`` is false: mail is not configured, the
    send failed, or the invitation mail limit was reached), the response
    carries the accept link so the caller can share it themselves, except under
    ``open_signup`` to a caller who is not a deployment operator, whose invitee
    accepts from their pending invitations once signed in. An address whose
    invitation is still pending is refused; reissue that invitation to send a
    new link.
    """
    return await service.invite_active_organization_member_for_user(
        user=current_identity,
        request=body,
        config=config,
        mail_limit=mail_limit,
        blocked_addresses=identities,
        growth=growth,
        background_tasks=background_tasks,
    )


@router.post("/me/member-invitations/bulk")
async def bulk_invite_active_organization_members(
    service: MembershipOrganizationServiceDep,
    current_identity: CurrentIdentity,
    config: Annotated[GatewayConfig, Depends(get_config)],
    mail_limit: InvitationMailLimitDep,
    body: BulkInviteOrganizationMembersRequest,
    identities: IdentityServiceDep,
    growth: PersonGrowthSignalPortDep,
    background_tasks: BackgroundTasks,
) -> BulkInviteOrganizationMembersResultPublic:
    """Invite several addresses to the caller's active organization at once.

    Organization owners and admins only. Every address gets the same role and
    workspace assignments. Each one is checked as ``POST /me/member-invitations``
    would check it, and an address that is refused lands in ``failed`` with the
    reason rather than failing the request, so the answer is 200 even when some
    or all were refused. Each invited entry carries its own ``mail_sent``, and
    its accept link when that is false, on the terms ``POST /me/member-invitations``
    returns one.
    """
    return await service.invite_active_organization_members_for_user(
        user=current_identity,
        request=body,
        config=config,
        mail_limit=mail_limit,
        blocked_addresses=identities,
        growth=growth,
        background_tasks=background_tasks,
    )


@router.post("/me/member-invitations/{invitation_id}/reissue")
async def reissue_active_organization_member_invitation(
    service: MembershipOrganizationServiceDep,
    current_identity: CurrentIdentity,
    config: Annotated[GatewayConfig, Depends(get_config)],
    mail_limit: InvitationMailLimitDep,
    invitation_id: uuid.UUID,
    identities: IdentityServiceDep,
) -> InviteOrganizationMemberResultPublic:
    """Give a pending or expired invitation a new accept link. Organization owners and admins only.

    The old link stops working. The new one is emailed as an invitation is, and
    returned in ``accept_link`` when it was not, on the terms
    ``POST /me/member-invitations`` returns one. Where the link was neither emailed
    nor returned, the invitee accepts from their pending invitations once signed in.
    """
    return await service.reissue_organization_member_invitation_for_user(
        user=current_identity,
        invitation_id=invitation_id,
        config=config,
        mail_limit=mail_limit,
        blocked_addresses=identities,
    )


@router.delete("/me/member-invitations/{invitation_id}")
async def revoke_active_organization_member_invitation(
    service: MembershipOrganizationServiceDep,
    current_identity: CurrentIdentity,
    invitation_id: uuid.UUID,
) -> Message:
    """Revoke an unaccepted invitation, pending or expired. Organization owners and admins only.

    Suspends the paired membership rather than deleting it, the same as
    removing an active member: re-inviting the same address later revives it.
    """
    await service.revoke_organization_member_invitation_for_user(
        user=current_identity,
        invitation_id=invitation_id,
    )
    return Message(message="Invitation revoked")


# =============================================================================
# Email-domain auto-join
# =============================================================================
#
# Every path here is management-gated in the service rather than by a router
# dependency, matching the rest of this file. A claim's public form carries the
# TXT value to publish, which is the secret that completes it, so "who may read
# this" is the same question as "who may create one".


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
