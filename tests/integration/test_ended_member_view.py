"""Who may see that a membership is out of force, and why it is.

The member list is readable by any active member, so the view of the memberships that
grant nothing, and the reason each row carries, are held to the authority that can act
on them. A reason can name a person who refused an invitation.
"""

import pytest
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from gateway.exceptions.organizations_exceptions import NotAuthorizedError
from gateway.models.tenancy import (
    MEMBERSHIP_INVITATION_DECLINED,
    MEMBERSHIP_REMOVED_BY_ADMIN,
    ActiveOrganizationMembersPublic,
    OrganizationMember,
)
from gateway.repositories.tenancy import OrganizationMemberRepository
from gateway.services.tenancy import OrganizationService

from .tenancy_helpers import create_member, create_organization, membership_writes

pytestmark = pytest.mark.asyncio


async def test_a_removed_member_leaves_the_default_view_and_appears_in_the_other(async_db: AsyncSession) -> None:
    """The two views are exclusive, so a membership is in exactly one of them."""
    organization = await create_organization(async_db, slug="acme")
    owner = await create_member(async_db, organization, role="owner", full_name="Owner")
    member = await create_member(async_db, organization, role="member", full_name="Ada")
    membership = await OrganizationMemberRepository(async_db).get_by_organization_and_user(organization.id, member.id)
    assert membership is not None
    service = OrganizationService(async_db, **membership_writes(async_db))
    await service.remove_active_organization_member_for_user(user=owner, organization_member_id=membership.id)

    in_force = await service.list_active_organization_members_for_user(user=owner)
    ended = await service.list_active_organization_members_for_user(user=owner, ended=True)

    assert [row.full_name for row in in_force.data] == ["Owner"]
    assert in_force.count == 1
    assert [row.full_name for row in ended.data] == ["Ada"]
    assert ended.count == 1


async def test_a_manager_reads_why_a_membership_is_ended(async_db: AsyncSession) -> None:
    organization = await create_organization(async_db, slug="acme")
    owner = await create_member(async_db, organization, role="owner", full_name="Owner")
    member = await create_member(async_db, organization, role="member", full_name="Ada")
    membership = await OrganizationMemberRepository(async_db).get_by_organization_and_user(organization.id, member.id)
    assert membership is not None
    service = OrganizationService(async_db, **membership_writes(async_db))
    await service.remove_active_organization_member_for_user(user=owner, organization_member_id=membership.id)

    listed = await service.list_active_organization_members_for_user(user=owner, ended=True)

    assert [row.ended_reason for row in listed.data] == [MEMBERSHIP_REMOVED_BY_ADMIN]


async def test_a_plain_member_cannot_read_the_ended_view(async_db: AsyncSession) -> None:
    organization = await create_organization(async_db, slug="acme")
    await create_member(async_db, organization, role="owner", full_name="Owner")
    member = await create_member(async_db, organization, role="member", full_name="Ada")
    service = OrganizationService(async_db, **membership_writes(async_db))

    with pytest.raises(NotAuthorizedError):
        await service.list_active_organization_members_for_user(user=member, ended=True)


async def test_a_plain_member_reads_no_reason_on_an_invited_row(async_db: AsyncSession) -> None:
    """A re-invited membership keeps the reason that took it out of force, and is in the default view.

    That is where withholding matters: the view every member may read holds a row whose reason says
    a named person refused.
    """
    organization = await create_organization(async_db, slug="acme")
    owner = await create_member(async_db, organization, role="owner", full_name="Owner")
    member = await create_member(async_db, organization, role="member", full_name="Ada")
    invitee = await create_member(async_db, organization, role="member", full_name="Bo")
    members = OrganizationMemberRepository(async_db)
    reoffered = await members.get_by_organization_and_user(organization.id, invitee.id)
    assert reoffered is not None
    await async_db.execute(
        update(OrganizationMember)
        .where(col(OrganizationMember.id) == reoffered.id)
        .values(status="invited", ended_reason=MEMBERSHIP_INVITATION_DECLINED)
    )
    await async_db.flush()
    service = OrganizationService(async_db, **membership_writes(async_db))

    as_owner = await service.list_active_organization_members_for_user(user=owner)
    as_member = await service.list_active_organization_members_for_user(user=member)

    assert _reason_for(as_owner, "Bo") == MEMBERSHIP_INVITATION_DECLINED
    assert _reason_for(as_member, "Bo") is None
    assert sorted(row.full_name or "" for row in as_member.data) == ["Ada", "Bo", "Owner"]


def _reason_for(listed: ActiveOrganizationMembersPublic, full_name: str) -> str | None:
    return next(row.ended_reason for row in listed.data if row.full_name == full_name)
