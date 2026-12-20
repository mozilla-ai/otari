"""The tenancy authorization rules, exercised at the service layer.

The API tests can only ever act as the one operator identity a standalone
deployment has, and that identity is an owner and a superuser, so the rules that
matter most (what a *non*-owner may do) are unreachable through the routes until
per-identity sign-in lands. They are reachable here, by calling the services with
identities built at whatever role the case needs, which is also the layer that
owns the rules.
"""

import uuid
from collections.abc import Awaitable, Callable

import pytest
from sqlalchemy import Select
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.config import GatewayConfig
from gateway.exceptions.organizations_exceptions import (
    InvitationAlreadyPendingError,
    MembershipUpdateError,
    NoActiveOrganizationError,
    NotAuthorizedError,
    OrganizationNameRequiredError,
    OrganizationNotFoundError,
    WorkspaceNotFoundError,
)
from gateway.models.tenancy import (
    ActiveOrganizationMemberUpdateRequest,
    InviteOrganizationMemberRequest,
    Organization,
    OrganizationCreateRequest,
    OrganizationMember,
    User,
    Workspace,
    WorkspaceCreate,
    WorkspaceMemberUpdate,
    WorkspaceUpdate,
)
from gateway.repositories.tenancy import (
    OrganizationMemberRepository,
    OrganizationRepository,
    UserRepository,
    WorkspaceMemberRepository,
    WorkspaceRepository,
)
from gateway.services.tenancy import OrganizationService, WorkspaceService
from gateway.services.tenancy.authorization import WorkspaceAccess, resolve_visible_workspace_scope
from gateway.services.tenancy.provisioning_service import DEFAULT_WORKSPACE_NAME

from .tenancy_helpers import (
    NO_BLOCKED_ADDRESSES,
    NO_MAIL_LIMIT,
    NO_SSO_ENFORCEMENT,
    NO_TERMS,
    membership_writes,
    no_sso_enforcement,
)

_TEST_CONFIG = GatewayConfig()

pytestmark = pytest.mark.asyncio


async def _organization(db: AsyncSession, *, slug: str = "acme") -> Organization:
    return await OrganizationRepository(db).create_organization(
        name=slug.title(),
        slug=slug,
        created_by_user_id=None,
    )


async def _member(
    db: AsyncSession,
    organization: Organization,
    *,
    role: str,
    full_name: str,
    is_superuser: bool = False,
) -> User:
    user = await UserRepository(db).create_local_identity(
        full_name=full_name,
        active_organization_id=organization.id,
        is_superuser=is_superuser,
    )
    await OrganizationMemberRepository(db).create_membership(
        organization_id=organization.id,
        user_id=user.id,
        role=role,
    )
    return user


async def _workspace(
    db: AsyncSession,
    organization: Organization,
    *,
    name: str,
    owner: User | None = None,
) -> Workspace:
    workspace = await WorkspaceRepository(db).create_workspace(
        name=name,
        organization_id=organization.id,
        created_by_user_id=owner.id if owner else None,
    )
    if owner is not None:
        await WorkspaceMemberRepository(db).create(
            workspace_id=workspace.id,
            user_id=owner.id,
            role="owner",
        )
    return workspace


def _access(db: AsyncSession) -> WorkspaceAccess:
    return WorkspaceAccess(db, OrganizationService(db, membership_listener=None))


# =============================================================================
# Which organization a caller is served
# =============================================================================


async def test_the_served_organization_follows_the_identity_not_its_memberships(
    async_db: AsyncSession,
) -> None:
    """Two rows decide the adopted tenant, and the docs have to say both.

    `docs/access-control.md` tells an operator to adopt an imported tenancy by
    pointing the bootstrap marker at an owner of the organization they want. The
    marker only names the *identity*; the organization served is that identity's
    ``active_organization_id``. An imported platform identity belongs to several
    organizations and that pointer holds whichever it was last active in, so a
    recipe that moved the marker alone adopted the wrong tenant and reported the
    operator's role there rather than their ownership in the one they meant.
    """
    adopted = await _organization(async_db, slug="acme-1a2b3c4d")
    elsewhere = await _organization(async_db, slug="other-9z8y7x6w")

    # Owner of the one to adopt, but currently pointed at the other, which is the
    # shape an import produces.
    operator = await UserRepository(async_db).create_local_identity(
        full_name="Ada",
        active_organization_id=elsewhere.id,
    )
    await OrganizationMemberRepository(async_db).create_membership(
        organization_id=adopted.id, user_id=operator.id, role="owner"
    )
    await OrganizationMemberRepository(async_db).create_membership(
        organization_id=elsewhere.id, user_id=operator.id, role="member"
    )
    service = OrganizationService(async_db, membership_listener=None)

    served = await service.get_active_organization_for_user(operator)
    assert served.slug == elsewhere.slug, "ownership elsewhere does not move the pointer"

    # Step 2 of the documented recipe, and the one that was missing.
    await UserRepository(async_db).set_active_organization(operator, adopted.id)

    served = await service.get_active_organization_for_user(operator)
    assert served.slug == adopted.slug
    membership = await service.members.get_active_by_organization_and_user(adopted.id, operator.id)
    assert membership is not None
    assert membership.role == "owner", "and the operator manages it, rather than only reading it"


# =============================================================================
# Organization-level rules
# =============================================================================


async def test_a_plain_member_cannot_rename_the_organization(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    member = await _member(async_db, organization, role="member", full_name="Member")

    with pytest.raises(NotAuthorizedError):
        await OrganizationService(async_db, membership_listener=None).update_active_organization_for_user(
            user=member,
            organization_name="Renamed",
        )


async def test_a_viewer_cannot_remove_members(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    viewer = await _member(async_db, organization, role="viewer", full_name="Viewer")
    service = OrganizationService(async_db, membership_listener=None)
    owner_membership = await service.members.get_active_by_organization_and_user(organization.id, owner.id)
    assert owner_membership is not None

    with pytest.raises(NotAuthorizedError):
        await service.remove_active_organization_member_for_user(
            user=viewer,
            organization_member_id=owner_membership.id,
        )


async def test_an_admin_cannot_modify_an_owner(async_db: AsyncSession) -> None:
    """Only an owner outranks an owner, whatever the admin's other powers."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    second_owner = await _member(async_db, organization, role="owner", full_name="Second owner")
    admin = await _member(async_db, organization, role="admin", full_name="Admin")
    service = OrganizationService(async_db, **membership_writes(async_db))
    target = await service.members.get_active_by_organization_and_user(organization.id, owner.id)
    assert target is not None
    # A second owner exists, so the last-owner guard is not what refuses this.
    assert await service.members.count_active_owners(organization.id) == 2
    assert second_owner.id != owner.id

    with pytest.raises(MembershipUpdateError, match="owners"):
        await service.update_active_organization_member_for_user(
            user=admin,
            organization_member_id=target.id,
            request=ActiveOrganizationMemberUpdateRequest(role="member"),
            sso_enforcement=NO_SSO_ENFORCEMENT,
        )


async def test_an_admin_cannot_promote_themselves_to_owner(async_db: AsyncSession) -> None:
    """The escalation the rank rule reads past.

    "Only an owner outranks an owner" is checked against the target's *current*
    role, so an admin acting on their own non-owner membership clears it and can
    write `role="owner"`. That buys them a rank the same rule then protects from
    every other admin. Deliberately narrower than the platform, which permits it.
    """
    organization = await _organization(async_db)
    await _member(async_db, organization, role="owner", full_name="Owner")
    admin = await _member(async_db, organization, role="admin", full_name="Admin")
    service = OrganizationService(async_db, **membership_writes(async_db))
    own = await service.members.get_active_by_organization_and_user(organization.id, admin.id)
    assert own is not None

    with pytest.raises(MembershipUpdateError, match="grant the owner role"):
        await service.update_active_organization_member_for_user(
            user=admin,
            organization_member_id=own.id,
            request=ActiveOrganizationMemberUpdateRequest(role="owner"),
            sso_enforcement=NO_SSO_ENFORCEMENT,
        )


async def test_an_admin_cannot_promote_another_member_to_owner(async_db: AsyncSession) -> None:
    """The same rule, reached through someone else's membership rather than their own."""
    organization = await _organization(async_db)
    await _member(async_db, organization, role="owner", full_name="Owner")
    admin = await _member(async_db, organization, role="admin", full_name="Admin")
    member = await _member(async_db, organization, role="member", full_name="Member")
    service = OrganizationService(async_db, **membership_writes(async_db))
    target = await service.members.get_active_by_organization_and_user(organization.id, member.id)
    assert target is not None

    with pytest.raises(MembershipUpdateError, match="grant the owner role"):
        await service.update_active_organization_member_for_user(
            user=admin,
            organization_member_id=target.id,
            request=ActiveOrganizationMemberUpdateRequest(role="owner"),
            sso_enforcement=NO_SSO_ENFORCEMENT,
        )


async def test_an_owner_can_promote_someone_to_owner(async_db: AsyncSession) -> None:
    """The narrowing is on the actor's rank, not on the role itself."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    member = await _member(async_db, organization, role="member", full_name="Member")
    service = OrganizationService(async_db, **membership_writes(async_db))
    target = await service.members.get_active_by_organization_and_user(organization.id, member.id)
    assert target is not None

    updated = await service.update_active_organization_member_for_user(
        user=owner,
        organization_member_id=target.id,
        request=ActiveOrganizationMemberUpdateRequest(role="owner"),
        sso_enforcement=NO_SSO_ENFORCEMENT,
    )

    assert updated.role == "owner"


async def test_an_invited_account_lands_in_the_inviting_organization_only(async_db: AsyncSession) -> None:
    """A new account's active organization is the one that invited it, from the moment the invitation is written.

    Nothing is accepted here. The organization is on the account before anyone
    follows the link, so an account that is never claimed still belongs nowhere
    else.
    """
    organization = await _organization(async_db, slug="acme")
    elsewhere = await _organization(async_db, slug="globex")
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = OrganizationService(async_db, **membership_writes(async_db))

    await service.invite_active_organization_member_for_user(
        user=owner,
        request=InviteOrganizationMemberRequest(email="ada@example.com"),
        config=_TEST_CONFIG,
        mail_limit=NO_MAIL_LIMIT,
        blocked_addresses=NO_BLOCKED_ADDRESSES,
    )

    invited = await UserRepository(async_db).get_by_email("ada@example.com")
    assert invited is not None
    assert invited.active_organization_id == organization.id
    assert not await service.user_has_active_membership(organization_id=elsewhere.id, user_id=invited.id)


async def test_an_owner_can_demote_another_owner(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    other_owner = await _member(async_db, organization, role="owner", full_name="Other owner")
    service = OrganizationService(async_db, **membership_writes(async_db))
    target = await service.members.get_active_by_organization_and_user(organization.id, other_owner.id)
    assert target is not None

    updated = await service.update_active_organization_member_for_user(
        user=owner,
        organization_member_id=target.id,
        request=ActiveOrganizationMemberUpdateRequest(role="admin"),
        sso_enforcement=NO_SSO_ENFORCEMENT,
    )

    assert updated.role == "admin"


async def test_a_suspended_member_has_no_access_at_all(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    member = await _member(async_db, organization, role="admin", full_name="Suspended")
    members = OrganizationMemberRepository(async_db)
    membership = await members.get_active_by_organization_and_user(organization.id, member.id)
    assert membership is not None
    await members.update_membership(membership, {"status": "suspended"})

    with pytest.raises(NotAuthorizedError):
        await OrganizationService(async_db, membership_listener=None).get_active_organization_for_user(member)


async def test_membership_in_another_organization_grants_nothing(async_db: AsyncSession) -> None:
    """An owner of one organization is a stranger to the next.

    A pointer at the other organization resolves to the caller's own, never to
    the one it names.
    """
    organization = await _organization(async_db, slug="acme")
    other_organization = await _organization(async_db, slug="globex")
    outsider = await _member(async_db, other_organization, role="owner", full_name="Outsider")
    await UserRepository(async_db).set_active_organization(outsider, organization.id)

    resolved = await OrganizationService(async_db, membership_listener=None).get_active_organization_for_user(outsider)

    assert resolved.id == other_organization.id
    # A read stages nothing: the pointer is repaired where a session is minted, not by every page.
    assert outsider.active_organization_id == organization.id
    assert not async_db.dirty


async def test_an_identity_with_no_membership_anywhere_is_refused(async_db: AsyncSession) -> None:
    organization = await _organization(async_db, slug="acme")
    other_organization = await _organization(async_db, slug="globex")
    outsider = await _member(async_db, other_organization, role="member", full_name="Outsider")
    members = OrganizationMemberRepository(async_db)
    membership = await members.get_active_by_organization_and_user(other_organization.id, outsider.id)
    assert membership is not None
    await members.update_membership(membership, {"status": "suspended"})
    await UserRepository(async_db).set_active_organization(outsider, organization.id)

    with pytest.raises(NotAuthorizedError):
        await OrganizationService(async_db, membership_listener=None).get_active_organization_for_user(outsider)


async def test_a_suspended_membership_falls_back_to_a_live_one(async_db: AsyncSession) -> None:
    """Losing access to the organization you were pointed at must not 404 every page.

    This is the reachable stale-pointer case. A pointer at a *deleted*
    organization is not: ``active_organization_id`` is a real foreign key, which
    is why the delete path repoints every affected identity first.
    """
    suspended_in = await _organization(async_db, slug="suspended-in")
    live = await _organization(async_db, slug="live")
    user = await _member(async_db, suspended_in, role="owner", full_name="Owner")
    members = OrganizationMemberRepository(async_db)
    await members.create_membership(organization_id=live.id, user_id=user.id, role="member")
    membership = await members.get_active_by_organization_and_user(suspended_in.id, user.id)
    assert membership is not None
    await members.update_membership(membership, {"status": "suspended"})

    context = await OrganizationService(async_db, membership_listener=None).get_active_membership_context_for_user(
        user, sso_enforcement=NO_SSO_ENFORCEMENT
    )

    assert context.organization.id == live.id
    assert user.active_organization_id == live.id


async def test_an_identity_with_no_live_membership_has_no_context(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    user = await _member(async_db, organization, role="member", full_name="Member")
    members = OrganizationMemberRepository(async_db)
    membership = await members.get_active_by_organization_and_user(organization.id, user.id)
    assert membership is not None
    await members.update_membership(membership, {"status": "suspended"})

    with pytest.raises(NoActiveOrganizationError):
        await OrganizationService(async_db, membership_listener=None).get_active_membership_context_for_user(
            user, sso_enforcement=NO_SSO_ENFORCEMENT
        )


# =============================================================================
# Belonging to more than one organization
# =============================================================================


async def test_anyone_may_create_an_organization_and_owns_the_one_they_create(
    async_db: AsyncSession,
) -> None:
    """Creating one is not an action inside a tenant, so no role gates it.

    A viewer in the organization they are currently in becomes the owner of the
    one they create, and their standing in the first is untouched: the two
    memberships are independent rows.
    """
    organization = await _organization(async_db)
    viewer = await _member(async_db, organization, role="viewer", full_name="Viewer")
    service = OrganizationService(async_db, **membership_writes(async_db))

    created = await service.create_organization_for_user(
        user=viewer,
        request=OrganizationCreateRequest(name="Theirs"),
        config=GatewayConfig(),
    )

    memberships, count = await service.members.get_by_user_with_organizations(viewer.id, status="active")
    assert count == 2
    roles = {row_organization.id: membership.role for membership, row_organization in memberships}
    assert roles[created.id] == "owner"
    assert roles[organization.id] == "viewer"
    # And it is usable: an organization with no workspace has nowhere to hold a
    # key, a budget or a usage row, and nothing would provision one later.
    workspaces, _ = await WorkspaceRepository(async_db).get_by_organization(created.id)
    assert [workspace.name for workspace in workspaces] == [DEFAULT_WORKSPACE_NAME]


async def test_switching_is_refused_for_an_organization_the_caller_only_created_for_someone_else(
    async_db: AsyncSession,
) -> None:
    """The membership is what admits a switch, not the organization existing."""
    organization = await _organization(async_db, slug="acme")
    elsewhere = await _organization(async_db, slug="globex")
    user = await _member(async_db, organization, role="owner", full_name="Owner")

    with pytest.raises(OrganizationNotFoundError):
        await OrganizationService(async_db, membership_listener=None).switch_active_organization_for_user(
            user=user,
            organization_id=elsewhere.id,
            blocked=no_sso_enforcement,
        )
    assert user.active_organization_id == organization.id


@pytest.mark.parametrize("status", ["invited", "suspended"])
async def test_switching_is_refused_for_a_membership_that_is_not_active(
    async_db: AsyncSession,
    status: str,
) -> None:
    """An invited membership is not somewhere the caller may act yet; a suspended one no longer is."""
    organization = await _organization(async_db, slug="acme")
    elsewhere = await _organization(async_db, slug="globex")
    user = await _member(async_db, organization, role="owner", full_name="Owner")
    await OrganizationMemberRepository(async_db).create_membership(
        organization_id=elsewhere.id,
        user_id=user.id,
        role="member",
        status=status,
    )

    with pytest.raises(OrganizationNotFoundError):
        await OrganizationService(async_db, membership_listener=None).switch_active_organization_for_user(
            user=user,
            organization_id=elsewhere.id,
            blocked=no_sso_enforcement,
        )
    assert user.active_organization_id == organization.id


async def test_switching_carries_the_caller_workspaces_of_the_organization_moved_to(
    async_db: AsyncSession,
) -> None:
    """The context a switch returns is the destination's, workspace seed included."""
    here = await _organization(async_db, slug="here")
    there = await _organization(async_db, slug="there")
    user = await _member(async_db, here, role="owner", full_name="Owner")
    await OrganizationMemberRepository(async_db).create_membership(
        organization_id=there.id, user_id=user.id, role="member"
    )
    await _workspace(async_db, here, name="Mine here", owner=user)
    await _workspace(async_db, there, name="Mine there", owner=user)

    context = await OrganizationService(async_db, membership_listener=None).switch_active_organization_for_user(
        user=user,
        organization_id=there.id,
        blocked=no_sso_enforcement,
    )

    assert context.organization.id == there.id
    assert context.role == "member"
    assert [membership.name for membership in context.workspace_memberships] == ["Mine there"]


async def test_accepting_an_invitation_into_a_second_organization_is_no_longer_a_dead_end(
    async_db: AsyncSession,
) -> None:
    """The state this slice exists for (mozilla-ai/otari#715).

    Inviting an address that already holds an identity reuses it, and the
    membership check is scoped to the inviting organization, so accepting lands
    a second membership. Before switching existed, that identity could reach
    only whichever organization its pointer happened to hold.
    """
    home = await _organization(async_db, slug="home")
    inviting = await _organization(async_db, slug="inviting")
    admin = await _member(async_db, inviting, role="owner", full_name="Admin")
    invitee = await UserRepository(async_db).create_local_identity(
        full_name="Invitee",
        active_organization_id=home.id,
        email="invitee@example.com",
    )
    await OrganizationMemberRepository(async_db).create_membership(
        organization_id=home.id, user_id=invitee.id, role="owner"
    )
    service = OrganizationService(async_db, **membership_writes(async_db))

    invitation = await service.invite_active_organization_member_for_user(
        user=admin,
        request=InviteOrganizationMemberRequest(email="invitee@example.com"),
        config=_TEST_CONFIG,
        mail_limit=NO_MAIL_LIMIT,
        blocked_addresses=NO_BLOCKED_ADDRESSES,
    )
    assert invitation.accept_link is not None
    await service.accept_invitation(
        invitation.accept_link.split("token=")[1], claims=NO_TERMS, blocked_addresses=NO_BLOCKED_ADDRESSES
    )

    memberships = await service.list_organization_memberships_for_user(user=invitee, blocked=no_sso_enforcement)
    assert memberships.count == 2
    assert {row.organization.slug for row in memberships.data} == {"home", "inviting"}
    assert [row.organization.slug for row in memberships.data if row.is_active_organization] == ["home"]

    context = await service.switch_active_organization_for_user(
        user=invitee, organization_id=inviting.id, blocked=no_sso_enforcement
    )
    assert context.organization.id == inviting.id


# =============================================================================
# Workspace-level rules
# =============================================================================


async def test_a_plain_member_cannot_create_a_workspace(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    member = await _member(async_db, organization, role="member", full_name="Member")

    with pytest.raises(NotAuthorizedError):
        await WorkspaceService(async_db, **membership_writes(async_db)).create_workspace(
            user=member,
            workspace_create=WorkspaceCreate(name="Research"),
        )


async def test_a_member_only_sees_the_workspaces_they_belong_to(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    member = await _member(async_db, organization, role="member", full_name="Member")
    theirs = await _workspace(async_db, organization, name="Theirs", owner=member)
    await _workspace(async_db, organization, name="Not theirs", owner=owner)
    service = WorkspaceService(async_db, **membership_writes(async_db))

    as_member = await service.list_workspaces(user=member)
    as_owner = await service.list_workspaces(user=owner)

    assert [workspace.id for workspace in as_member.data] == [theirs.id]
    assert as_member.count == 1
    assert as_owner.count == 2


async def test_a_workspace_the_member_is_not_in_is_not_found(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    member = await _member(async_db, organization, role="member", full_name="Member")
    private = await _workspace(async_db, organization, name="Private", owner=owner)

    with pytest.raises(WorkspaceNotFoundError):
        await WorkspaceService(async_db, **membership_writes(async_db)).get_workspace(
            user=member, workspace_id=private.id
        )


async def test_a_workspace_owner_can_rename_their_own_workspace(async_db: AsyncSession) -> None:
    """The second half of the two-level model: workspace roles carry management too."""
    organization = await _organization(async_db)
    member = await _member(async_db, organization, role="member", full_name="Member")
    workspace = await _workspace(async_db, organization, name="Theirs", owner=member)

    updated = await WorkspaceService(async_db, **membership_writes(async_db)).update_workspace(
        user=member,
        workspace_id=workspace.id,
        workspace_update=WorkspaceUpdate(name="Renamed"),
    )

    assert updated.name == "Renamed"


async def test_a_plain_workspace_member_cannot_rename_it(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    member = await _member(async_db, organization, role="member", full_name="Member")
    workspace = await _workspace(async_db, organization, name="Shared", owner=owner)
    await WorkspaceMemberRepository(async_db).create(
        workspace_id=workspace.id,
        user_id=member.id,
        role="member",
    )

    with pytest.raises(NotAuthorizedError):
        await WorkspaceService(async_db, **membership_writes(async_db)).update_workspace(
            user=member,
            workspace_id=workspace.id,
            workspace_update=WorkspaceUpdate(name="Renamed"),
        )


async def test_a_workspace_owner_cannot_delete_their_workspace(async_db: AsyncSession) -> None:
    """Deleting is an organization-level action, unlike renaming."""
    organization = await _organization(async_db)
    member = await _member(async_db, organization, role="member", full_name="Member")
    workspace = await _workspace(async_db, organization, name="Theirs", owner=member)

    with pytest.raises(NotAuthorizedError):
        await WorkspaceService(async_db, **membership_writes(async_db)).delete_workspace(
            user=member, workspace_id=workspace.id
        )


async def _workspace_with_everyone(
    db: AsyncSession,
) -> tuple[Workspace, dict[str, User]]:
    """A workspace run by someone who manages it only through their workspace role, with one person
    of each organization role in it as a plain workspace member."""
    organization = await _organization(db)
    people = {
        "workspace admin": await _member(db, organization, role="member", full_name="Workspace admin"),
        "owner": await _member(db, organization, role="owner", full_name="Owner"),
        "second owner": await _member(db, organization, role="owner", full_name="Second owner"),
        "admin": await _member(db, organization, role="admin", full_name="Admin"),
        "second admin": await _member(db, organization, role="admin", full_name="Second admin"),
        "member": await _member(db, organization, role="member", full_name="Member"),
    }
    workspace = await _workspace(db, organization, name="Platform")
    members = WorkspaceMemberRepository(db)
    await members.create(workspace_id=workspace.id, user_id=people["workspace admin"].id, role="admin")
    for name, person in people.items():
        if name != "workspace admin":
            await members.create(workspace_id=workspace.id, user_id=person.id, role="member")
    return workspace, people


_Act = Callable[..., Awaitable[None]]


async def _change_role(db: AsyncSession, workspace: Workspace, *, actor: User, target: User) -> None:
    await WorkspaceService(db, **membership_writes(db)).update_member_role(
        user=actor, workspace_id=workspace.id, user_id=target.id, role="viewer"
    )


async def _remove(db: AsyncSession, workspace: Workspace, *, actor: User, target: User) -> None:
    await WorkspaceService(db, **membership_writes(db)).remove_member(
        user=actor, workspace_id=workspace.id, user_id=target.id
    )


@pytest.mark.parametrize("act", [_change_role, _remove], ids=["role change", "removal"])
@pytest.mark.parametrize("target", ["owner", "admin"])
async def test_a_workspace_role_alone_never_reaches_an_organization_manager(
    async_db: AsyncSession, act: _Act, target: str
) -> None:
    """Demoting one to Viewer turns off the keys they made here, and removing one turns off every key billed to them."""
    workspace, people = await _workspace_with_everyone(async_db)

    with pytest.raises(NotAuthorizedError, match="Only an organization owner"):
        await act(async_db, workspace, actor=people["workspace admin"], target=people[target])


@pytest.mark.parametrize("act", [_change_role, _remove], ids=["role change", "removal"])
async def test_a_workspace_admin_still_manages_a_plain_member(async_db: AsyncSession, act: _Act) -> None:
    workspace, people = await _workspace_with_everyone(async_db)

    await act(async_db, workspace, actor=people["workspace admin"], target=people["member"])


@pytest.mark.parametrize("act", [_change_role, _remove], ids=["role change", "removal"])
@pytest.mark.parametrize(
    ("actor", "target"),
    [
        ("admin", "second admin"),
        ("admin", "member"),
        ("owner", "second owner"),
        ("owner", "admin"),
    ],
)
async def test_an_organization_manager_reaches_whoever_they_outrank(
    async_db: AsyncSession, act: _Act, actor: str, target: str
) -> None:
    workspace, people = await _workspace_with_everyone(async_db)

    await act(async_db, workspace, actor=people[actor], target=people[target])


@pytest.mark.parametrize("act", [_change_role, _remove], ids=["role change", "removal"])
async def test_an_organization_admin_cannot_reach_an_organization_owner(async_db: AsyncSession, act: _Act) -> None:
    """The organization's own order, where only an owner acts on an owner, holds for their workspace membership too."""
    workspace, people = await _workspace_with_everyone(async_db)

    with pytest.raises(NotAuthorizedError, match="Only an organization owner can"):
        await act(async_db, workspace, actor=people["admin"], target=people["owner"])


async def test_a_superuser_with_only_a_member_role_sees_no_more_than_a_member(async_db: AsyncSession) -> None:
    """``is_superuser`` is deployment-wide operator status, not an organization role.

    A plain member who happens to also be a deployment operator sees exactly
    what their membership grants: nothing here, since they belong to no
    workspace. mozilla-ai/otari#1011.
    """
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    operator = await _member(async_db, organization, role="member", full_name="Operator", is_superuser=True)
    workspace = await _workspace(async_db, organization, name="Theirs", owner=owner)
    service = WorkspaceService(async_db, **membership_writes(async_db))

    listed = await service.list_workspaces(user=operator)

    assert listed.count == 0
    with pytest.raises(WorkspaceNotFoundError):
        await service.get_workspace(user=operator, workspace_id=workspace.id)


async def test_a_workspace_id_from_another_organization_is_not_found(async_db: AsyncSession) -> None:
    organization = await _organization(async_db, slug="acme")
    other_organization = await _organization(async_db, slug="globex")
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    elsewhere = await _workspace(async_db, other_organization, name="Elsewhere")

    with pytest.raises(WorkspaceNotFoundError):
        await WorkspaceService(async_db, **membership_writes(async_db)).get_workspace(
            user=owner, workspace_id=elsewhere.id
        )


async def test_an_unknown_workspace_id_is_not_found(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")

    with pytest.raises(WorkspaceNotFoundError):
        await WorkspaceService(async_db, **membership_writes(async_db)).get_workspace(
            user=owner, workspace_id=uuid.uuid4()
        )


async def test_an_organization_admin_manages_workspaces_they_are_not_in(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    admin = await _member(async_db, organization, role="admin", full_name="Admin")
    workspace = await _workspace(async_db, organization, name="Someone else's", owner=owner)

    updated = await WorkspaceService(async_db, **membership_writes(async_db)).update_workspace(
        user=admin,
        workspace_id=workspace.id,
        workspace_update=WorkspaceUpdate(description="Reviewed"),
    )

    assert updated.description == "Reviewed"
    assert not [
        member
        for member in (await WorkspaceMemberRepository(async_db).get_by_workspace(workspace.id))[0]
        if member.user_id == admin.id
    ]


async def test_the_operator_identity_and_organization_member_rows_are_distinct_concepts(
    async_db: AsyncSession,
) -> None:
    """A workspace member row never implies an organization member row, or the reverse."""
    organization = await _organization(async_db)
    member = await _member(async_db, organization, role="member", full_name="Member")
    workspace = await _workspace(async_db, organization, name="Theirs", owner=member)

    organization_rows = await OrganizationMemberRepository(async_db).get_by_user(member.id)
    workspace_rows = await WorkspaceMemberRepository(async_db).get_by_workspace(workspace.id)

    assert [row.role for row in organization_rows] == ["member"]
    assert [row.role for row in workspace_rows[0]] == ["owner"]
    assert isinstance(organization_rows[0], OrganizationMember)


async def test_a_suspended_workspace_membership_grants_no_visibility(async_db: AsyncSession) -> None:
    """Suspended is not a quieter kind of member: it grants nothing.

    The management check has always read the status; the two visibility paths did
    not, so a member removed from a workspace kept reading it and its roster
    while being refused every action in it.
    """
    organization = await _organization(async_db, slug="acme")
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    plain = await _member(async_db, organization, role="member", full_name="Plain")
    workspace = await _workspace(async_db, organization, name="Research", owner=owner)

    members = WorkspaceMemberRepository(async_db)
    membership = await members.create(workspace_id=workspace.id, user_id=plain.id, role="member")
    await members.update(membership, WorkspaceMemberUpdate(status="suspended"))
    await async_db.commit()

    service = WorkspaceService(async_db, **membership_writes(async_db))
    with pytest.raises(WorkspaceNotFoundError):
        await service.get_workspace(user=plain, workspace_id=workspace.id)
    with pytest.raises(WorkspaceNotFoundError):
        await service.list_members(user=plain, workspace_id=workspace.id)

    listed = await service.list_workspaces(user=plain)
    assert listed.count == 0
    assert listed.data == []


async def test_a_blank_organization_name_is_refused_rather_than_substituted(async_db: AsyncSession) -> None:
    """``min_length=1`` admits a single space, which must not rename the organization.

    The fallback this replaced stored the literal "Organization", so a caller who
    submitted whitespace got a rename they never asked for.
    """
    organization = await _organization(async_db, slug="acme")
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    await async_db.commit()

    service = OrganizationService(async_db, membership_listener=None)
    with pytest.raises(OrganizationNameRequiredError):
        await service.update_active_organization_for_user(user=owner, organization_name="   ")

    refreshed = await OrganizationRepository(async_db).get(organization.id)
    assert refreshed is not None
    assert refreshed.name == "Acme"


async def test_a_superuser_with_only_a_member_role_cannot_manage_a_workspace_they_are_not_in(
    async_db: AsyncSession,
) -> None:
    """``is_superuser`` confers deployment-wide operator status, not organization- or
    workspace-scoped management. A plain member cannot even see a workspace they
    hold no membership in, whether or not they separately operate the
    deployment: this is the same 404 an ordinary outsider gets, not the 403 a
    genuine member without management rights would get. mozilla-ai/otari#1011.
    """
    organization = await _organization(async_db, slug="acme")
    outsider = await _member(async_db, organization, role="member", full_name="Root", is_superuser=True)
    workspace = await _workspace(async_db, organization, name="Research")
    await async_db.commit()

    with pytest.raises(WorkspaceNotFoundError):
        await WorkspaceService(async_db, **membership_writes(async_db)).update_workspace(
            user=outsider,
            workspace_id=workspace.id,
            workspace_update=WorkspaceUpdate(name="Renamed"),
        )


async def test_a_superuser_with_only_a_plain_workspace_role_cannot_manage_it(async_db: AsyncSession) -> None:
    """Distinct from the case above: here the superuser *is* a workspace member,
    so ``resolve_visible_workspace`` lets them see it, and it is
    ``has_workspace_management_access``'s own superuser arm that used to wave
    the rename through despite their plain ``member`` role. mozilla-ai/otari#1011.
    """
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    operator = await _member(async_db, organization, role="member", full_name="Operator", is_superuser=True)
    workspace = await _workspace(async_db, organization, name="Shared", owner=owner)
    await WorkspaceMemberRepository(async_db).create(
        workspace_id=workspace.id,
        user_id=operator.id,
        role="member",
    )

    with pytest.raises(NotAuthorizedError):
        await WorkspaceService(async_db, **membership_writes(async_db)).update_workspace(
            user=operator,
            workspace_id=workspace.id,
            workspace_update=WorkspaceUpdate(name="Renamed"),
        )


async def test_a_superuser_with_only_a_member_role_gets_the_members_workspace_scope(
    async_db: AsyncSession,
) -> None:
    """``resolve_visible_workspace_scope`` backs the organization usage and routing
    reads, and no longer widens a plain member's scope to the whole organization
    just because they also operate the deployment. mozilla-ai/otari#1011.
    """
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    operator = await _member(async_db, organization, role="member", full_name="Operator", is_superuser=True)
    workspace = await _workspace(async_db, organization, name="Theirs", owner=owner)
    await WorkspaceMemberRepository(async_db).create(
        workspace_id=workspace.id,
        user_id=operator.id,
        role="member",
    )

    scope = await resolve_visible_workspace_scope(
        async_db,
        user=operator,
        organizations=OrganizationService(async_db, membership_listener=None),
    )

    assert not scope.sees_every_workspace
    assert scope.workspace_ids == [workspace.id]


async def test_an_owner_may_read_every_workspace_in_their_organization(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    first = await _workspace(async_db, organization, name="First")
    second = await _workspace(async_db, organization, name="Second")
    elsewhere = await _workspace(async_db, await _organization(async_db, slug="other"), name="Elsewhere")

    scope = await _access(async_db).readable_usage(user=owner, workspace_id=None)

    assert isinstance(scope.workspaces, Select)
    covered = set((await async_db.execute(scope.workspaces)).scalars())
    assert {first.id, second.id} <= covered
    assert elsewhere.id not in covered


async def test_a_member_may_read_the_workspaces_they_belong_to(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    member = await _member(async_db, organization, role="member", full_name="Member")
    theirs = await _workspace(async_db, organization, name="Theirs", owner=member)
    await _workspace(async_db, organization, name="Not theirs")

    scope = await _access(async_db).readable_usage(user=member, workspace_id=None)

    assert scope.workspaces == [theirs.id]
    assert scope.managed_workspaces == {theirs.id}


async def test_a_member_of_no_workspace_may_read_none_rather_than_being_refused(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    member = await _member(async_db, organization, role="member", full_name="Member")
    await _workspace(async_db, organization, name="Not theirs")

    scope = await _access(async_db).readable_usage(user=member, workspace_id=None)

    assert scope.workspaces == []


async def test_a_readable_workspace_narrows_what_may_be_read(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, name="Narrowed")

    scope = await _access(async_db).readable_usage(user=owner, workspace_id=workspace.id)

    assert scope.workspaces == [workspace.id]


async def test_a_workspace_the_caller_may_not_read_is_not_found(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    member = await _member(async_db, organization, role="member", full_name="Member")
    not_theirs = await _workspace(async_db, organization, name="Not theirs")
    other_organization = await _workspace(async_db, await _organization(async_db, slug="other"), name="Elsewhere")

    for workspace in (not_theirs, other_organization):
        with pytest.raises(WorkspaceNotFoundError):
            await _access(async_db).readable_usage(user=member, workspace_id=workspace.id)


# =============================================================================
# Invitations
# =============================================================================


async def test_a_plain_member_cannot_invite(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    member = await _member(async_db, organization, role="member", full_name="Member")

    with pytest.raises(NotAuthorizedError):
        await OrganizationService(async_db, membership_listener=None).invite_active_organization_member_for_user(
            user=member,
            request=InviteOrganizationMemberRequest(email="ada@example.com"),
            config=_TEST_CONFIG,
            mail_limit=NO_MAIL_LIMIT,
            blocked_addresses=NO_BLOCKED_ADDRESSES,
        )


async def test_an_admin_can_invite(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    admin = await _member(async_db, organization, role="admin", full_name="Admin")

    result = await OrganizationService(
        async_db, **membership_writes(async_db)
    ).invite_active_organization_member_for_user(
        user=admin,
        request=InviteOrganizationMemberRequest(email="ada@example.com", role="member"),
        config=_TEST_CONFIG,
        mail_limit=NO_MAIL_LIMIT,
        blocked_addresses=NO_BLOCKED_ADDRESSES,
    )

    assert result.status == "invited"
    assert result.mail_sent is False  # _TEST_CONFIG has no SMTP configured


async def test_an_admin_cannot_invite_an_owner(async_db: AsyncSession) -> None:
    """Only an owner may grant the owner role, which an admin inviting one would do."""
    organization = await _organization(async_db)
    await _member(async_db, organization, role="owner", full_name="Owner")
    admin = await _member(async_db, organization, role="admin", full_name="Admin")

    with pytest.raises(MembershipUpdateError, match="grant the owner role"):
        await OrganizationService(async_db, **membership_writes(async_db)).invite_active_organization_member_for_user(
            user=admin,
            request=InviteOrganizationMemberRequest(email="ada@example.com", role="owner"),
            config=_TEST_CONFIG,
            mail_limit=NO_MAIL_LIMIT,
            blocked_addresses=NO_BLOCKED_ADDRESSES,
        )


async def test_a_viewer_cannot_revoke_an_invitation(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    admin = await _member(async_db, organization, role="admin", full_name="Admin")
    viewer = await _member(async_db, organization, role="viewer", full_name="Viewer")
    service = OrganizationService(async_db, **membership_writes(async_db))
    invitation = await service.invite_active_organization_member_for_user(
        user=admin,
        request=InviteOrganizationMemberRequest(email="ada@example.com"),
        config=_TEST_CONFIG,
        mail_limit=NO_MAIL_LIMIT,
        blocked_addresses=NO_BLOCKED_ADDRESSES,
    )

    with pytest.raises(NotAuthorizedError):
        await service.revoke_organization_member_invitation_for_user(
            user=viewer,
            invitation_id=invitation.invitation_id,
        )


async def test_an_admin_cannot_revoke_a_pending_owner_invitation(async_db: AsyncSession) -> None:
    """Revoke goes through the same "only an owner outranks an owner" guard as every other write."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    admin = await _member(async_db, organization, role="admin", full_name="Admin")
    service = OrganizationService(async_db, **membership_writes(async_db))
    invitation = await service.invite_active_organization_member_for_user(
        user=owner,
        request=InviteOrganizationMemberRequest(email="ada@example.com", role="owner"),
        config=_TEST_CONFIG,
        mail_limit=NO_MAIL_LIMIT,
        blocked_addresses=NO_BLOCKED_ADDRESSES,
    )

    with pytest.raises(MembershipUpdateError, match="owners"):
        await service.revoke_organization_member_invitation_for_user(
            user=admin,
            invitation_id=invitation.invitation_id,
        )


async def test_inviting_an_address_with_a_pending_invitation_conflicts(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    admin = await _member(async_db, organization, role="admin", full_name="Admin")
    service = OrganizationService(async_db, **membership_writes(async_db))
    await service.invite_active_organization_member_for_user(
        user=admin,
        request=InviteOrganizationMemberRequest(email="ada@example.com"),
        config=_TEST_CONFIG,
        mail_limit=NO_MAIL_LIMIT,
        blocked_addresses=NO_BLOCKED_ADDRESSES,
    )

    with pytest.raises(InvitationAlreadyPendingError):
        await service.invite_active_organization_member_for_user(
            user=admin,
            request=InviteOrganizationMemberRequest(email="ada@example.com"),
            config=_TEST_CONFIG,
            mail_limit=NO_MAIL_LIMIT,
            blocked_addresses=NO_BLOCKED_ADDRESSES,
        )
