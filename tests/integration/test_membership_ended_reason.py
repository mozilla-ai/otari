"""What a membership records about why it is out of force, and what grants it.

The recorded reason decides whether an admin may put a membership back, so these
tests cover the four acts that take one out of force, what each records, and what
happens when several of them land on one membership in turn. The last part is the
point: an invitation offered after a removal must not erase the removal, or the
member it was meant to reach stops being one an admin can restore.
"""

import uuid

import pytest
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from gateway.core.config import GatewayConfig
from gateway.exceptions.organizations_exceptions import (
    InvitedMembershipNeedsAcceptanceError,
    SuspendedMembershipNeedsInvitationError,
)
from gateway.models.tenancy import (
    MEMBERSHIP_GRANT_UNKNOWN,
    MEMBERSHIP_GRANTED_BY_DOMAIN,
    MEMBERSHIP_GRANTED_BY_FOUNDING,
    MEMBERSHIP_GRANTED_BY_INVITATION,
    MEMBERSHIP_INVITATION_DECLINED,
    MEMBERSHIP_INVITATION_REVOKED,
    MEMBERSHIP_REMOVED_BY_ADMIN,
    ActiveOrganizationMemberUpdateRequest,
    InviteOrganizationMemberRequest,
    InviteOrganizationMemberResultPublic,
    Organization,
    OrganizationCreateRequest,
    OrganizationMember,
    User,
)
from gateway.repositories.tenancy import OrganizationMemberRepository, UserRepository
from gateway.services.tenancy import OrganizationService

from .tenancy_helpers import (
    NO_BLOCKED_ADDRESSES,
    NO_MAIL_LIMIT,
    NO_SSO_ENFORCEMENT,
    create_member,
    create_organization,
    membership_writes,
)

_CONFIG = GatewayConfig().model_copy(update={"open_signup": True, "public_base_url": None})

pytestmark = pytest.mark.asyncio


async def _organization_with_owner(db: AsyncSession) -> tuple[Organization, User]:
    organization = await create_organization(db, slug="acme")
    return organization, await create_member(db, organization, role="owner", full_name="Owner")


def _service(db: AsyncSession) -> OrganizationService:
    return OrganizationService(db, **membership_writes(db))


async def _joined_member(db: AsyncSession, organization: Organization, address: str) -> User:
    """A member who holds the membership and no invitation, as auto-join and founding leave one."""
    user = await UserRepository(db).create_local_identity(
        full_name="Ada",
        active_organization_id=organization.id,
        email=address,
    )
    await OrganizationMemberRepository(db).create_membership(
        organization_id=organization.id, user_id=user.id, role="member"
    )
    return user


async def _membership_id(db: AsyncSession, organization: Organization, user: User) -> uuid.UUID:
    membership = await OrganizationMemberRepository(db).get_by_organization_and_user(organization.id, user.id)
    assert membership is not None
    return membership.id


async def _invite(
    service: OrganizationService, owner: User, address: str = "ada@example.com"
) -> InviteOrganizationMemberResultPublic:
    return await service.invite_active_organization_member_for_user(
        user=owner,
        request=InviteOrganizationMemberRequest(email=address),
        config=_CONFIG,
        mail_limit=NO_MAIL_LIMIT,
        blocked_addresses=NO_BLOCKED_ADDRESSES,
    )


async def _state(db: AsyncSession, membership_id: uuid.UUID) -> tuple[str, str | None, str]:
    """The status, recorded reason and recorded grant of one membership, read fresh."""
    membership = await OrganizationMemberRepository(db).get(membership_id)
    assert membership is not None
    db.expire(membership)
    membership = await OrganizationMemberRepository(db).get(membership_id)
    assert membership is not None
    return membership.status, membership.ended_reason, membership.granted_through


async def _make_active(service: OrganizationService, owner: User, membership_id: uuid.UUID) -> None:
    await service.update_active_organization_member_for_user(
        user=owner,
        organization_member_id=membership_id,
        request=ActiveOrganizationMemberUpdateRequest(status="active"),
        sso_enforcement=NO_SSO_ENFORCEMENT,
    )


async def test_removing_a_member_records_that_an_admin_did_it(async_db: AsyncSession) -> None:
    organization, owner = await _organization_with_owner(async_db)
    member = await _joined_member(async_db, organization, "ada@example.com")
    membership_id = await _membership_id(async_db, organization, member)
    service = _service(async_db)

    await service.remove_active_organization_member_for_user(user=owner, organization_member_id=membership_id)

    assert await _state(async_db, membership_id) == (
        "suspended",
        MEMBERSHIP_REMOVED_BY_ADMIN,
        MEMBERSHIP_GRANT_UNKNOWN,
    )


async def test_withdrawing_an_unanswered_offer_records_a_withdrawal(async_db: AsyncSession) -> None:
    _, owner = await _organization_with_owner(async_db)
    service = _service(async_db)
    invited = await _invite(service, owner)

    await service.revoke_organization_member_invitation_for_user(user=owner, invitation_id=invited.invitation_id)

    assert await _state(async_db, invited.organization_member_id) == (
        "suspended",
        MEMBERSHIP_INVITATION_REVOKED,
        MEMBERSHIP_GRANTED_BY_INVITATION,
    )


async def test_removing_an_invited_member_records_a_withdrawal_rather_than_a_removal(
    async_db: AsyncSession,
) -> None:
    """Nothing was taken from somebody who never held the membership."""
    _, owner = await _organization_with_owner(async_db)
    service = _service(async_db)
    invited = await _invite(service, owner)

    await service.remove_active_organization_member_for_user(
        user=owner, organization_member_id=invited.organization_member_id
    )

    status, reason, _ = await _state(async_db, invited.organization_member_id)
    assert (status, reason) == ("suspended", MEMBERSHIP_INVITATION_REVOKED)


async def test_suspending_through_the_member_endpoint_records_the_same_reason_as_removing(
    async_db: AsyncSession,
) -> None:
    """The endpoint that sets a status reaches ``suspended`` too, so it names a reason."""
    organization, owner = await _organization_with_owner(async_db)
    member = await _joined_member(async_db, organization, "ada@example.com")
    membership_id = await _membership_id(async_db, organization, member)
    service = _service(async_db)

    await service.update_active_organization_member_for_user(
        user=owner,
        organization_member_id=membership_id,
        request=ActiveOrganizationMemberUpdateRequest(status="suspended"),
        sso_enforcement=NO_SSO_ENFORCEMENT,
    )

    status, reason, _ = await _state(async_db, membership_id)
    assert (status, reason) == ("suspended", MEMBERSHIP_REMOVED_BY_ADMIN)


async def test_an_offer_withdrawn_after_a_removal_leaves_the_removal_on_record(
    async_db: AsyncSession,
) -> None:
    """A removed member stays one an admin can restore, however many offers follow.

    This is the refusal the change lifts. The row holds one cancelled invitation
    and no accepted one, so the rule that read the invitation history answered
    that nobody had agreed, for a member who had held the membership all along.

    Clearing the reason whenever the status changed would record the withdrawal
    over the removal here and give the same wrong answer by a new route.
    """
    organization, owner = await _organization_with_owner(async_db)
    member = await _joined_member(async_db, organization, "ada@example.com")
    membership_id = await _membership_id(async_db, organization, member)
    service = _service(async_db)
    await service.remove_active_organization_member_for_user(user=owner, organization_member_id=membership_id)

    invited = await _invite(service, owner, address="ada@example.com")
    assert invited.organization_member_id == membership_id
    await service.revoke_organization_member_invitation_for_user(user=owner, invitation_id=invited.invitation_id)

    status, reason, _ = await _state(async_db, membership_id)
    assert (status, reason) == ("suspended", MEMBERSHIP_REMOVED_BY_ADMIN)
    await _make_active(service, owner, membership_id)
    status, reason, _ = await _state(async_db, membership_id)
    assert (status, reason) == ("active", None)


async def test_removing_a_member_who_is_already_ended_changes_nothing(
    async_db: AsyncSession,
) -> None:
    """A second act on a membership already out of force does not restate why."""
    _, owner = await _organization_with_owner(async_db)
    service = _service(async_db)
    invited = await _invite(service, owner)
    await service.revoke_organization_member_invitation_for_user(user=owner, invitation_id=invited.invitation_id)

    await service.remove_active_organization_member_for_user(
        user=owner, organization_member_id=invited.organization_member_id
    )

    status, reason, _ = await _state(async_db, invited.organization_member_id)
    assert (status, reason) == ("suspended", MEMBERSHIP_INVITATION_REVOKED)


async def test_an_admin_can_put_back_a_member_they_removed(async_db: AsyncSession) -> None:
    """A member who joined by their own act and was removed comes back by being made active.

    Their row holds no invitation, which the rule that read the invitation
    history also allowed, so this pins behavior that must not change rather than
    behavior that does.
    """
    organization, owner = await _organization_with_owner(async_db)
    member = await _joined_member(async_db, organization, "ada@example.com")
    membership_id = await _membership_id(async_db, organization, member)
    service = _service(async_db)
    await service.remove_active_organization_member_for_user(user=owner, organization_member_id=membership_id)

    await _make_active(service, owner, membership_id)

    assert await _state(async_db, membership_id) == ("active", None, MEMBERSHIP_GRANT_UNKNOWN)


async def test_founding_an_organization_records_what_granted_the_membership(
    async_db: AsyncSession,
) -> None:
    organization, owner = await _organization_with_owner(async_db)
    service = _service(async_db)
    created = await service.create_organization_for_user(
        user=owner, request=OrganizationCreateRequest(name="Beta Industries"), config=_CONFIG
    )

    membership = await OrganizationMemberRepository(async_db).get_by_organization_and_user(created.id, owner.id)
    assert membership is not None
    assert membership.granted_through == MEMBERSHIP_GRANTED_BY_FOUNDING


async def test_an_invitation_records_itself_as_what_granted_the_membership(
    async_db: AsyncSession,
) -> None:
    _, owner = await _organization_with_owner(async_db)
    service = _service(async_db)
    invited = await _invite(service, owner)

    _, _, granted = await _state(async_db, invited.organization_member_id)
    assert granted == MEMBERSHIP_GRANTED_BY_INVITATION


async def test_an_invitation_to_a_member_who_joined_otherwise_records_the_invitation(
    async_db: AsyncSession,
) -> None:
    """An invitation grants the membership anew, so it replaces what granted it before."""
    organization, owner = await _organization_with_owner(async_db)
    member = await _joined_member(async_db, organization, "ada@example.com")
    membership_id = await _membership_id(async_db, organization, member)
    service = _service(async_db)
    await service.remove_active_organization_member_for_user(user=owner, organization_member_id=membership_id)

    await _invite(service, owner, address="ada@example.com")

    _, _, granted = await _state(async_db, membership_id)
    assert granted == MEMBERSHIP_GRANTED_BY_INVITATION


async def test_a_refusal_replaces_a_removal_on_record(async_db: AsyncSession) -> None:
    """A holder's own refusal outranks an admin's bookkeeping, whatever came before."""
    organization, owner = await _organization_with_owner(async_db)
    member = await _joined_member(async_db, organization, "ada@example.com")
    membership_id = await _membership_id(async_db, organization, member)
    service = _service(async_db)
    await service.remove_active_organization_member_for_user(user=owner, organization_member_id=membership_id)
    invited = await _invite(service, owner, address="ada@example.com")

    await service.decline_pending_membership_for_user(
        user=member, organization_member_id=invited.organization_member_id
    )

    status, reason, _ = await _state(async_db, membership_id)
    assert (status, reason) == ("suspended", MEMBERSHIP_INVITATION_DECLINED)
    with pytest.raises(SuspendedMembershipNeedsInvitationError):
        await _make_active(service, owner, membership_id)


async def test_removing_a_member_twice_leaves_the_first_removal_on_record(
    async_db: AsyncSession,
) -> None:
    """A second removal must not downgrade the first one and take away their way back.

    An admin reaches a membership already out of force by its id, because the
    roster hides it rather than the lookup. The reason an admin's act records
    follows the status it found, so a membership already out of force would
    record a withdrawal and stop being one an admin can restore.
    """
    organization, owner = await _organization_with_owner(async_db)
    member = await _joined_member(async_db, organization, "ada@example.com")
    membership_id = await _membership_id(async_db, organization, member)
    service = _service(async_db)
    await service.remove_active_organization_member_for_user(user=owner, organization_member_id=membership_id)

    await service.remove_active_organization_member_for_user(user=owner, organization_member_id=membership_id)

    status, reason, _ = await _state(async_db, membership_id)
    assert (status, reason) == ("suspended", MEMBERSHIP_REMOVED_BY_ADMIN)
    await _make_active(service, owner, membership_id)
    assert (await _state(async_db, membership_id))[0] == "active"


async def test_suspending_a_member_already_ended_leaves_the_record_alone(
    async_db: AsyncSession,
) -> None:
    """The same rule through the endpoint that sets a status directly."""
    organization, owner = await _organization_with_owner(async_db)
    member = await _joined_member(async_db, organization, "ada@example.com")
    membership_id = await _membership_id(async_db, organization, member)
    service = _service(async_db)
    await service.remove_active_organization_member_for_user(user=owner, organization_member_id=membership_id)

    await service.update_active_organization_member_for_user(
        user=owner,
        organization_member_id=membership_id,
        request=ActiveOrganizationMemberUpdateRequest(status="suspended"),
        sso_enforcement=NO_SSO_ENFORCEMENT,
    )

    status, reason, _ = await _state(async_db, membership_id)
    assert (status, reason) == ("suspended", MEMBERSHIP_REMOVED_BY_ADMIN)


async def test_an_admin_cannot_turn_a_refusal_into_a_removal(async_db: AsyncSession) -> None:
    """A refusal outlives any act an admin makes on the membership afterwards."""
    _, owner = await _organization_with_owner(async_db)
    service = _service(async_db)
    invited = await _invite(service, owner)
    invitee = await UserRepository(async_db).get_by_email("ada@example.com")
    assert invitee is not None
    await service.decline_pending_membership_for_user(
        user=invitee, organization_member_id=invited.organization_member_id
    )

    await service.remove_active_organization_member_for_user(
        user=owner, organization_member_id=invited.organization_member_id
    )

    status, reason, _ = await _state(async_db, invited.organization_member_id)
    assert (status, reason) == ("suspended", MEMBERSHIP_INVITATION_DECLINED)
    with pytest.raises(SuspendedMembershipNeedsInvitationError):
        await _make_active(service, owner, invited.organization_member_id)


async def test_an_admin_cannot_put_back_a_member_who_refused_an_offer_after_joining(
    async_db: AsyncSession,
) -> None:
    """The refusal the change adds, and the only history it newly refuses.

    The holder accepted an invitation, joined, was removed, was offered a place
    again and refused it. Their row holds both an accepted and a cancelled
    invitation, so the rule that read the invitation history found the
    acceptance and let an admin set the membership active over the refusal.
    """
    organization, owner = await _organization_with_owner(async_db)
    service = _service(async_db)
    invited = await _invite(service, owner)
    invitee = await UserRepository(async_db).get_by_email("ada@example.com")
    assert invitee is not None
    await service.accept_pending_membership_for_user(
        user=invitee,
        organization_member_id=invited.organization_member_id,
        blocked_addresses=NO_BLOCKED_ADDRESSES,
    )
    assert (await _state(async_db, invited.organization_member_id))[0] == "active"
    await service.remove_active_organization_member_for_user(
        user=owner, organization_member_id=invited.organization_member_id
    )
    reoffered = await _invite(service, owner)
    assert reoffered.organization_member_id == invited.organization_member_id

    await service.decline_pending_membership_for_user(
        user=invitee, organization_member_id=invited.organization_member_id
    )

    status, reason, _ = await _state(async_db, invited.organization_member_id)
    assert (status, reason) == ("suspended", MEMBERSHIP_INVITATION_DECLINED)
    with pytest.raises(SuspendedMembershipNeedsInvitationError):
        await _make_active(service, owner, invited.organization_member_id)


async def test_a_removed_member_with_a_pending_offer_is_refused_until_it_is_withdrawn(
    async_db: AsyncSession,
) -> None:
    """While an offer stands the membership is invited, so accepting it is the only way in.

    The recorded removal is still there and is read again once the offer goes,
    so the refusal is about the pending offer rather than about the reason.
    """
    organization, owner = await _organization_with_owner(async_db)
    member = await _joined_member(async_db, organization, "ada@example.com")
    membership_id = await _membership_id(async_db, organization, member)
    service = _service(async_db)
    await service.remove_active_organization_member_for_user(user=owner, organization_member_id=membership_id)
    offered = await _invite(service, owner)
    assert offered.organization_member_id == membership_id
    assert (await _state(async_db, membership_id))[0] == "invited"

    with pytest.raises(InvitedMembershipNeedsAcceptanceError):
        await _make_active(service, owner, membership_id)

    await service.revoke_organization_member_invitation_for_user(user=owner, invitation_id=offered.invitation_id)
    await _make_active(service, owner, membership_id)
    assert (await _state(async_db, membership_id))[:2] == ("active", None)


async def test_admitting_a_member_records_the_invitation_that_granted_their_place(
    async_db: AsyncSession,
) -> None:
    """What granted a membership names the most recent grant, not the first one.

    A reader that re-asks the condition behind a grant must see the one in force,
    or it withdraws a place an invitation now holds open.
    """
    organization, owner = await _organization_with_owner(async_db)
    member = await _joined_member(async_db, organization, "ada@example.com")
    membership_id = await _membership_id(async_db, organization, member)
    await async_db.execute(
        update(OrganizationMember)
        .where(col(OrganizationMember.id) == membership_id)
        .values(granted_through=MEMBERSHIP_GRANTED_BY_DOMAIN)
    )
    await async_db.flush()

    await _service(async_db).admit(organization_id=organization.id, role="member", user_id=member.id, workspaces=[])

    assert (await _state(async_db, membership_id))[2] == MEMBERSHIP_GRANTED_BY_INVITATION
