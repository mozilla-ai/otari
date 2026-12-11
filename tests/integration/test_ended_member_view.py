"""Who may see that a membership ended, and why it ended.

The member list is readable by any active member, so each view of the memberships that
have ended, and the reason its rows carry, are held to the authority that can act on
them. A reason can name a person who refused an invitation.
"""

import uuid

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.config import GatewayConfig
from gateway.exceptions.organizations_exceptions import NotAuthorizedError
from gateway.models.tenancy import (
    MEMBERSHIP_ENDED_REASONS,
    MEMBERSHIP_INVITATION_DECLINED,
    MEMBERSHIP_INVITATION_REVOKED,
    MEMBERSHIP_REMOVED_BY_ADMIN,
    ActiveOrganizationMembersPublic,
    InviteOrganizationMemberRequest,
    InviteOrganizationMemberResultPublic,
    MembershipEndedReason,
    Organization,
    User,
)
from gateway.repositories.tenancy import OrganizationMemberRepository, UserRepository
from gateway.services.tenancy import OrganizationService

from .tenancy_helpers import (
    NO_BLOCKED_ADDRESSES,
    NO_MAIL_LIMIT,
    create_member,
    create_organization,
    membership_writes,
)

_CONFIG = GatewayConfig().model_copy(update={"open_signup": True, "public_base_url": None})

pytestmark = pytest.mark.asyncio


def _service(db: AsyncSession) -> OrganizationService:
    return OrganizationService(db, **membership_writes(db))


async def _membership_id(db: AsyncSession, organization: Organization, user: User) -> uuid.UUID:
    membership = await OrganizationMemberRepository(db).get_by_organization_and_user(organization.id, user.id)
    assert membership is not None
    return membership.id


async def _invite(service: OrganizationService, owner: User, address: str) -> InviteOrganizationMemberResultPublic:
    return await service.invite_active_organization_member_for_user(
        user=owner,
        request=InviteOrganizationMemberRequest(email=address),
        config=_CONFIG,
        mail_limit=NO_MAIL_LIMIT,
        blocked_addresses=NO_BLOCKED_ADDRESSES,
    )


async def _invitee(db: AsyncSession, membership_id: uuid.UUID) -> User:
    """The identity an invitation created, so a test can act as the person invited."""
    membership = await OrganizationMemberRepository(db).get(membership_id)
    assert membership is not None
    user = await UserRepository(db).get(membership.user_id)
    assert user is not None
    return user


def _names(listed: ActiveOrganizationMembersPublic) -> list[str]:
    return sorted(row.full_name or row.email or "" for row in listed.data)


async def test_a_removed_member_leaves_the_default_view_and_joins_the_removed_one(
    async_db: AsyncSession,
) -> None:
    """A removal takes a membership out of the default view and into the removed one."""
    organization = await create_organization(async_db, slug="acme")
    owner = await create_member(async_db, organization, role="owner", full_name="Owner")
    member = await create_member(async_db, organization, role="member", full_name="Ada")
    service = _service(async_db)
    await service.remove_active_organization_member_for_user(
        user=owner, organization_member_id=await _membership_id(async_db, organization, member)
    )

    current = await service.list_active_organization_members_for_user(user=owner)
    removed = await service.list_active_organization_members_for_user(user=owner, ended=MEMBERSHIP_REMOVED_BY_ADMIN)

    assert _names(current) == ["Owner"]
    assert current.count == 1
    assert _names(removed) == ["Ada"]
    assert removed.count == 1


async def test_each_view_holds_only_the_memberships_that_ended_for_its_reason(
    async_db: AsyncSession,
) -> None:
    """Three memberships end three ways, and each view answers with its own one.

    These views are what the member page's tabs read, so a view returning another
    reason's rows would list a person under something that did not happen to them.
    """
    organization = await create_organization(async_db, slug="acme")
    owner = await create_member(async_db, organization, role="owner", full_name="Owner")
    service = _service(async_db)
    member = await create_member(async_db, organization, role="member", full_name="Ada")
    await service.remove_active_organization_member_for_user(
        user=owner, organization_member_id=await _membership_id(async_db, organization, member)
    )
    revoked = await _invite(service, owner, "bo@example.com")
    await service.revoke_organization_member_invitation_for_user(user=owner, invitation_id=revoked.invitation_id)
    declined = await _invite(service, owner, "cy@example.com")
    await service.decline_pending_membership_for_user(
        user=await _invitee(async_db, declined.organization_member_id),
        organization_member_id=declined.organization_member_id,
    )

    views = {
        reason: await service.list_active_organization_members_for_user(user=owner, ended=reason)
        for reason in MEMBERSHIP_ENDED_REASONS
    }

    assert {reason: _names(view) for reason, view in views.items()} == {
        MEMBERSHIP_INVITATION_DECLINED: ["cy@example.com"],
        MEMBERSHIP_INVITATION_REVOKED: ["bo@example.com"],
        MEMBERSHIP_REMOVED_BY_ADMIN: ["Ada"],
    }
    assert {reason: view.count for reason, view in views.items()} == dict.fromkeys(MEMBERSHIP_ENDED_REASONS, 1)
    assert _names(await service.list_active_organization_members_for_user(user=owner)) == ["Owner"]


async def test_a_manager_reads_why_a_membership_ended(async_db: AsyncSession) -> None:
    organization = await create_organization(async_db, slug="acme")
    owner = await create_member(async_db, organization, role="owner", full_name="Owner")
    member = await create_member(async_db, organization, role="member", full_name="Ada")
    service = _service(async_db)
    await service.remove_active_organization_member_for_user(
        user=owner, organization_member_id=await _membership_id(async_db, organization, member)
    )

    listed = await service.list_active_organization_members_for_user(user=owner, ended=MEMBERSHIP_REMOVED_BY_ADMIN)

    assert [row.ended_reason for row in listed.data] == [MEMBERSHIP_REMOVED_BY_ADMIN]


@pytest.mark.parametrize("reason", MEMBERSHIP_ENDED_REASONS)
async def test_a_plain_member_cannot_read_an_ended_view(async_db: AsyncSession, reason: MembershipEndedReason) -> None:
    """Every view is a manager's to read, not only the one naming a removal."""
    organization = await create_organization(async_db, slug="acme")
    await create_member(async_db, organization, role="owner", full_name="Owner")
    member = await create_member(async_db, organization, role="member", full_name="Ada")
    service = _service(async_db)

    with pytest.raises(NotAuthorizedError):
        await service.list_active_organization_members_for_user(user=member, ended=reason)


async def test_a_re_invited_membership_names_no_reason_to_anybody(async_db: AsyncSession) -> None:
    """A reason is published for a membership that has ended, and a re-invited one has not.

    The row still records why it ended once, so that it is still known if the invitation is
    refused. A caller reading the default view is told nothing by it.
    """
    organization = await create_organization(async_db, slug="acme")
    owner = await create_member(async_db, organization, role="owner", full_name="Owner")
    address = "ada@example.com"
    member = await create_member(async_db, organization, role="member", full_name="Ada", email=address)
    service = _service(async_db)
    await service.remove_active_organization_member_for_user(
        user=owner, organization_member_id=await _membership_id(async_db, organization, member)
    )
    assert (
        _reason_for(
            await service.list_active_organization_members_for_user(user=owner, ended=MEMBERSHIP_REMOVED_BY_ADMIN),
            "Ada",
        )
        == MEMBERSHIP_REMOVED_BY_ADMIN
    )
    await _invite(service, owner, address)

    as_owner = await service.list_active_organization_members_for_user(user=owner)
    removed = await service.list_active_organization_members_for_user(user=owner, ended=MEMBERSHIP_REMOVED_BY_ADMIN)
    stored = await OrganizationMemberRepository(async_db).get_by_organization_and_user(organization.id, member.id)

    assert _names(as_owner) == ["Ada", "Owner"]
    assert _reason_for(as_owner, "Ada") is None
    assert _names(removed) == []
    assert stored is not None
    assert stored.status == "invited"
    assert stored.ended_reason == MEMBERSHIP_REMOVED_BY_ADMIN


def _reason_for(listed: ActiveOrganizationMembersPublic, full_name: str) -> str | None:
    return next(row.ended_reason for row in listed.data if row.full_name == full_name)
