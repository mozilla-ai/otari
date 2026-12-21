"""Who an organization may restore without the member agreeing again.

At the service layer, where the caller can be an ordinary owner rather than the
deployment operator the API tests act as. A suspended membership is made active
again only where an owner or admin removed it, and restoring grants nothing the
member did not hold before.
"""

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.exceptions.organizations_exceptions import OrganizationMemberDeactivatedError
from gateway.repositories.tenancy import (
    OrganizationMemberRepository,
    UserRepository,
    WorkspaceMemberRepository,
)
from gateway.services.tenancy import OrganizationService

from .tenancy_helpers import (
    NO_SSO_ENFORCEMENT,
    create_member,
    create_organization,
    create_workspace,
    membership_writes,
)

pytestmark = pytest.mark.asyncio


async def test_an_owner_can_restore_a_member_who_had_joined(async_db: AsyncSession) -> None:
    organization = await create_organization(async_db, slug="acme")
    owner = await create_member(async_db, organization, role="owner", full_name="Owner")
    member = await create_member(async_db, organization, role="member", full_name="Ada")
    membership = await OrganizationMemberRepository(async_db).get_by_organization_and_user(organization.id, member.id)
    assert membership is not None
    service = OrganizationService(async_db, **membership_writes(async_db))
    await service.remove_active_organization_member_for_user(user=owner, organization_member_id=membership.id)

    updated = await service.restore_active_organization_member_for_user(
        user=owner,
        organization_member_id=membership.id,
        sso_enforcement=NO_SSO_ENFORCEMENT,
    )

    assert updated.status == "active"


async def test_an_owner_can_restore_a_member_who_accepted_an_invitation(async_db: AsyncSession) -> None:
    organization = await create_organization(async_db, slug="acme")
    owner = await create_member(async_db, organization, role="owner", full_name="Owner")
    invitee = await UserRepository(async_db).create_local_identity(
        full_name="Ada", active_organization_id=organization.id, email="ada@example.com"
    )
    service = OrganizationService(async_db, **membership_writes(async_db))
    admitted = await service.admit(organization_id=organization.id, role="member", user_id=invitee.id, workspaces=[])
    await service.remove_active_organization_member_for_user(user=owner, organization_member_id=admitted.member_id)

    updated = await service.restore_active_organization_member_for_user(
        user=owner,
        organization_member_id=admitted.member_id,
        sso_enforcement=NO_SSO_ENFORCEMENT,
    )

    assert updated.status == "active"


async def test_restoring_a_membership_already_in_force_returns_it_unchanged(async_db: AsyncSession) -> None:
    """A retried request finds the work done, which is not a refusal."""
    organization = await create_organization(async_db, slug="acme")
    owner = await create_member(async_db, organization, role="owner", full_name="Owner")
    member = await create_member(async_db, organization, role="member", full_name="Ada")
    members = OrganizationMemberRepository(async_db)
    membership = await members.get_by_organization_and_user(organization.id, member.id)
    assert membership is not None
    service = OrganizationService(async_db, **membership_writes(async_db))

    restored = await service.restore_active_organization_member_for_user(
        user=owner,
        organization_member_id=membership.id,
        sso_enforcement=NO_SSO_ENFORCEMENT,
    )

    assert restored.status == "active"
    assert restored.role == "member"


async def test_restoring_is_refused_for_a_deactivated_account(async_db: AsyncSession) -> None:
    """An active membership on an account that cannot sign in and whose keys are refused grants nothing."""
    organization = await create_organization(async_db, slug="acme")
    owner = await create_member(async_db, organization, role="owner", full_name="Owner")
    member = await create_member(async_db, organization, role="member", full_name="Ada")
    members = OrganizationMemberRepository(async_db)
    membership = await members.get_by_organization_and_user(organization.id, member.id)
    assert membership is not None
    # Held as plain values: the refusal rolls its block back, and reading an id off an expired row
    # afterwards is a lazy load the async session cannot make.
    membership_id = membership.id
    organization_id = organization.id
    service = OrganizationService(async_db, **membership_writes(async_db))
    await service.remove_active_organization_member_for_user(user=owner, organization_member_id=membership_id)
    await async_db.refresh(member)
    member.is_active = False
    async_db.add(member)
    await async_db.flush()

    with pytest.raises(OrganizationMemberDeactivatedError):
        await service.restore_active_organization_member_for_user(
            user=owner,
            organization_member_id=membership_id,
            sso_enforcement=NO_SSO_ENFORCEMENT,
        )

    refused = await members.get_by_id_and_organization(membership_id, organization_id, refresh=True)
    assert refused is not None
    assert refused.status == "suspended"


async def test_restoring_adds_no_workspace_the_member_did_not_hold(async_db: AsyncSession) -> None:
    """Putting a membership back is not a grant, so it places the member in nothing new.

    Unlike admission from an invitation, which applies the workspaces the invitation offered, and
    unlike email-domain auto-join, which grants the organization's default workspace.
    """
    organization = await create_organization(async_db, slug="acme")
    owner = await create_member(async_db, organization, role="owner", full_name="Owner")
    member = await create_member(async_db, organization, role="member", full_name="Ada")
    await create_workspace(async_db, organization, name="Default workspace", owner=owner)
    members = OrganizationMemberRepository(async_db)
    membership = await members.get_by_organization_and_user(organization.id, member.id)
    assert membership is not None
    service = OrganizationService(async_db, **membership_writes(async_db))
    await service.remove_active_organization_member_for_user(user=owner, organization_member_id=membership.id)

    await service.restore_active_organization_member_for_user(
        user=owner,
        organization_member_id=membership.id,
        sso_enforcement=NO_SSO_ENFORCEMENT,
    )

    placed_in = await WorkspaceMemberRepository(async_db).get_workspace_ids_for_user(
        user_id=member.id, organization_id=organization.id
    )
    assert placed_in == []


async def test_a_restored_member_holds_the_workspaces_they_held_before(async_db: AsyncSession) -> None:
    """A removal takes no workspace row, so the member comes back holding every one of them."""
    organization = await create_organization(async_db, slug="acme")
    owner = await create_member(async_db, organization, role="owner", full_name="Owner")
    member = await create_member(async_db, organization, role="member", full_name="Ada")
    workspace = await create_workspace(async_db, organization, name="Shared", owner=owner)
    workspaces = WorkspaceMemberRepository(async_db)
    await workspaces.create(workspace_id=workspace.id, user_id=member.id, role="member")
    members = OrganizationMemberRepository(async_db)
    membership = await members.get_by_organization_and_user(organization.id, member.id)
    assert membership is not None
    service = OrganizationService(async_db, **membership_writes(async_db))
    await service.remove_active_organization_member_for_user(user=owner, organization_member_id=membership.id)

    await service.restore_active_organization_member_for_user(
        user=owner,
        organization_member_id=membership.id,
        sso_enforcement=NO_SSO_ENFORCEMENT,
    )

    placed_in = await workspaces.get_workspace_ids_for_user(user_id=member.id, organization_id=organization.id)
    assert placed_in == [workspace.id]


async def test_restoring_leaves_the_members_active_organization_where_it_is(async_db: AsyncSession) -> None:
    """The member is not the one asking, so nothing moves their dashboard for them."""
    organization = await create_organization(async_db, slug="acme")
    elsewhere = await create_organization(async_db, slug="other")
    owner = await create_member(async_db, organization, role="owner", full_name="Owner")
    member = await create_member(async_db, organization, role="member", full_name="Ada")
    members = OrganizationMemberRepository(async_db)
    membership = await members.get_by_organization_and_user(organization.id, member.id)
    assert membership is not None
    service = OrganizationService(async_db, **membership_writes(async_db))
    await service.remove_active_organization_member_for_user(user=owner, organization_member_id=membership.id)
    users = UserRepository(async_db)
    await users.move_active_organization([member.id], elsewhere.id)

    await service.restore_active_organization_member_for_user(
        user=owner,
        organization_member_id=membership.id,
        sso_enforcement=NO_SSO_ENFORCEMENT,
    )

    moved = await users.get(member.id)
    assert moved is not None
    assert moved.active_organization_id == elsewhere.id
