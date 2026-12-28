"""What a membership records about why it ended, and what grants it.

The recorded reason decides whether an admin may put a membership back, so these
tests cover what a removal records, and what happens when a removal lands on a
membership that has already ended, including one ended by the retired invitation flow.
"""

import uuid

import pytest
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from gateway.core.config import GatewayConfig
from gateway.exceptions.organizations_exceptions import SuspendedMembershipNeedsInvitationError
from gateway.models.tenancy import (
    MEMBERSHIP_GRANT_UNKNOWN,
    MEMBERSHIP_GRANTED_BY_DOMAIN,
    MEMBERSHIP_GRANTED_BY_FOUNDING,
    MEMBERSHIP_GRANTED_BY_INVITATION,
    MEMBERSHIP_INVITATION_DECLINED,
    MEMBERSHIP_INVITATION_REVOKED,
    MEMBERSHIP_REMOVED_BY_ADMIN,
    MembershipEndedReason,
    Organization,
    OrganizationCreateRequest,
    OrganizationMember,
    User,
)
from gateway.repositories.tenancy import OrganizationMemberRepository, UserRepository
from gateway.services.tenancy import OrganizationService

from .tenancy_helpers import (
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


async def _ended_member(
    db: AsyncSession, organization: Organization, address: str, reason: MembershipEndedReason
) -> uuid.UUID:
    """A membership that ended for one reason, as rows from the retired invitation flow still carry."""
    member = await _joined_member(db, organization, address)
    membership_id = await _membership_id(db, organization, member)
    await db.execute(
        update(OrganizationMember)
        .where(col(OrganizationMember.id) == membership_id)
        .values(status="suspended", ended_reason=reason)
    )
    await db.flush()
    return membership_id


async def _state(db: AsyncSession, membership_id: uuid.UUID) -> tuple[str, str | None, str]:
    """The status, recorded reason and recorded grant of one membership, read fresh."""
    membership = await OrganizationMemberRepository(db).get(membership_id)
    assert membership is not None
    db.expire(membership)
    membership = await OrganizationMemberRepository(db).get(membership_id)
    assert membership is not None
    return membership.status, membership.ended_reason, membership.granted_through


async def _make_active(service: OrganizationService, owner: User, membership_id: uuid.UUID) -> None:
    await service.restore_active_organization_member_for_user(
        user=owner,
        organization_member_id=membership_id,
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


async def test_removing_a_member_who_is_already_ended_changes_nothing(
    async_db: AsyncSession,
) -> None:
    """A second act on a membership that has already ended does not restate why."""
    organization, owner = await _organization_with_owner(async_db)
    service = _service(async_db)
    membership_id = await _ended_member(async_db, organization, "ada@example.com", MEMBERSHIP_INVITATION_REVOKED)

    await service.remove_active_organization_member_for_user(user=owner, organization_member_id=membership_id)

    status, reason, _ = await _state(async_db, membership_id)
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


async def test_removing_a_member_twice_leaves_the_first_removal_on_record(
    async_db: AsyncSession,
) -> None:
    """A second removal must not downgrade the first one and take away their way back.

    An admin reaches a membership that has already ended by its id, because the
    roster hides it rather than the lookup. The reason an admin's act records
    follows the status it found, so a membership that has already ended would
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


async def test_removing_a_member_already_ended_leaves_the_record_alone(
    async_db: AsyncSession,
) -> None:
    """A second removal does not overwrite what ended the membership the first time."""
    organization, owner = await _organization_with_owner(async_db)
    member = await _joined_member(async_db, organization, "ada@example.com")
    membership_id = await _membership_id(async_db, organization, member)
    service = _service(async_db)
    await service.remove_active_organization_member_for_user(user=owner, organization_member_id=membership_id)

    await service.remove_active_organization_member_for_user(user=owner, organization_member_id=membership_id)

    status, reason, _ = await _state(async_db, membership_id)
    assert (status, reason) == ("suspended", MEMBERSHIP_REMOVED_BY_ADMIN)


async def test_an_admin_cannot_turn_a_refusal_into_a_removal(async_db: AsyncSession) -> None:
    """A refusal outlives any act an admin makes on the membership afterwards."""
    organization, owner = await _organization_with_owner(async_db)
    service = _service(async_db)
    membership_id = await _ended_member(async_db, organization, "ada@example.com", MEMBERSHIP_INVITATION_DECLINED)

    await service.remove_active_organization_member_for_user(user=owner, organization_member_id=membership_id)

    status, reason, _ = await _state(async_db, membership_id)
    assert (status, reason) == ("suspended", MEMBERSHIP_INVITATION_DECLINED)
    with pytest.raises(SuspendedMembershipNeedsInvitationError):
        await _make_active(service, owner, membership_id)


async def test_admitting_a_member_records_the_invitation_that_granted_their_place(
    async_db: AsyncSession,
) -> None:
    """What granted a membership names the most recent grant, not the first one.

    A reader that re-asks the condition behind a grant must see the current one,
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
