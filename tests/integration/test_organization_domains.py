"""Email-domain claims: the management surface, the DNS proof, and auto-join.

Split the way the rest of tenancy is. The API half acts as the one operator
identity a standalone deployment has (owner and superuser), so what a
*non*-manager may not do is exercised at the service layer here rather than
through the routes, matching `test_tenancy_authorization.py`'s reasoning.

Only the resolver is stubbed. It is the single call that leaves the process, and
a test that reached real DNS would pass or fail on somebody else's zone file.
"""

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.config import API_ROOT
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.budget_exceptions import WorkspaceBudgetDefaultBudgetNotFoundError
from gateway.exceptions.organizations_exceptions import (
    NotAuthorizedError,
    OrganizationDomainAlreadyClaimedError,
    OrganizationDomainClaimedHereError,
    OrganizationDomainNotFoundError,
    OrganizationDomainNotVerifiedError,
    PublicEmailDomainError,
    TooManyOrganizationDomainsError,
    UnregistrableDomainError,
)
from gateway.models.tenancy import (
    DOMAIN_PROOF_TTL,
    DOMAIN_VERIFICATION_TXT_PREFIX,
    MAX_ORGANIZATION_DOMAINS,
    MEMBERSHIP_GRANTED_BY_DOMAIN,
    Organization,
    OrganizationDomain,
    OrganizationDomainCreateRequest,
    OrganizationDomainUpdateRequest,
    OrganizationMember,
    User,
    Workspace,
    WorkspaceMember,
)
from gateway.repositories.budgets import BudgetRepositories
from gateway.repositories.tenancy import (
    OrganizationDomainRepository,
    OrganizationMemberRepository,
    OrganizationRepository,
    UserRepository,
    WorkspaceMemberRepository,
    WorkspaceRepository,
)
from gateway.services.budgets import BudgetMembershipListener
from gateway.services.organizations import MembershipListener
from gateway.services.tenancy.organization_domain_service import DomainAutoJoinListener, OrganizationDomainService
from gateway.services.tenancy.organization_service import OrganizationService
from gateway.services.tenancy.provisioning_service import DEFAULT_WORKSPACE_NAME

from .tenancy_helpers import create_workspace, membership_writes

_SERVICE_MODULE = "gateway.services.tenancy.organization_domain_service"


def _resolver(records: dict[str, list[str]]) -> Any:
    """A stand-in resolver answering from a fixed zone."""

    async def _resolve(domain: str) -> list[str]:
        return records.get(domain, [])

    return _resolve


async def _organization(db: AsyncSession, *, slug: str) -> Organization:
    return await OrganizationRepository(db).create_organization(name=slug.title(), slug=slug, created_by_user_id=None)


async def _identity(
    db: AsyncSession,
    organization: Organization,
    *,
    role: str | None,
    email: str | None = None,
    email_verified: bool = True,
    email_proven: bool = True,
    full_name: str = "Someone",
) -> User:
    user = await UserRepository(db).create_local_identity(
        full_name=full_name,
        active_organization_id=organization.id,
        email=email,
    )
    if email is not None and email_verified:
        user.email_verified_at = datetime.now(UTC)
        if email_proven:
            user.email_proven_at = user.email_verified_at
        db.add(user)
        await db.flush()
    if role is not None:
        await OrganizationMemberRepository(db).create_membership(
            organization_id=organization.id,
            user_id=user.id,
            role=role,
        )
    return user


async def _claim(
    db: AsyncSession,
    organization: Organization,
    *,
    domain: str,
    default_role: str = "member",
    enabled: bool = True,
    verified: bool = True,
) -> OrganizationDomain:
    row = await OrganizationDomainRepository(db).create_domain(
        organization_id=organization.id,
        domain=domain,
        default_role=default_role,
        enabled=enabled,
        verification_token="tok" + uuid.uuid4().hex[:16],
    )
    if verified:
        row.verified_at = datetime.now(UTC)
        db.add(row)
        await db.flush()
    return row


async def _auto_join(
    db: AsyncSession, user: User, *, membership_listener: MembershipListener | None = None
) -> OrganizationMember | None:
    """Run the sign-in auto-join over ``db``, inside the block the sign-in that triggers it holds.

    ``membership_listener`` replaces the one the request path builds, for a test about what the
    grant does when announcing the workspace membership fails.
    """
    writes = membership_writes(db)
    uow = writes["uow"]
    if membership_listener is not None:
        writes["membership_listener"] = membership_listener
    listener = DomainAutoJoinListener(
        OrganizationDomainRepository(uow),
        OrganizationMemberRepository(uow),
        OrganizationService(db, **writes),
    )
    async with uow:
        return await listener.join(user)


class _RefusingMembershipListener(BudgetMembershipListener):
    """A listener whose reaction to a new workspace membership fails, as a stale default would."""

    async def member_joined(self, member: WorkspaceMember) -> None:
        raise WorkspaceBudgetDefaultBudgetNotFoundError(uuid.uuid4())


# =============================================================================
# Who may manage a claim
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["member", "viewer"])
async def test_a_plain_member_may_not_read_the_claims(async_db: AsyncSession, role: str) -> None:
    """Reading is gated as tightly as writing: a row carries the record to publish."""
    organization = await _organization(async_db, slug="acme")
    caller = await _identity(async_db, organization, role=role, email="member@acme.example")

    with pytest.raises(NotAuthorizedError):
        await OrganizationDomainService(async_db).list_domains_for_user(user=caller)


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["member", "viewer"])
async def test_a_plain_member_may_not_claim_a_domain(async_db: AsyncSession, role: str) -> None:
    organization = await _organization(async_db, slug="acme")
    caller = await _identity(async_db, organization, role=role, email="member@acme.example")

    with pytest.raises(NotAuthorizedError):
        await OrganizationDomainService(async_db).create_domain_for_user(
            user=caller,
            request=OrganizationDomainCreateRequest(domain="acme.example"),
        )


@pytest.mark.asyncio
async def test_another_organizations_claim_is_not_found_rather_than_forbidden(async_db: AsyncSession) -> None:
    """A neighbour's claim must not be distinguishable from one that never existed."""
    theirs = await _organization(async_db, slug="theirs")
    mine = await _organization(async_db, slug="mine")
    their_claim = await _claim(async_db, theirs, domain="theirs.example")
    admin = await _identity(async_db, mine, role="admin", email="admin@mine.example")

    with pytest.raises(OrganizationDomainNotFoundError):
        await OrganizationDomainService(async_db).delete_domain_for_user(
            user=admin,
            organization_domain_id=their_claim.id,
        )


# =============================================================================
# What may be claimed
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize("domain", ["gmail.com", "mail.gmail.com", "Yahoo.CO.UK"])
async def test_a_public_provider_cannot_be_claimed(async_db: AsyncSession, domain: str) -> None:
    organization = await _organization(async_db, slug="acme")
    admin = await _identity(async_db, organization, role="admin", email="admin@acme.example")

    with pytest.raises(PublicEmailDomainError):
        await OrganizationDomainService(async_db).create_domain_for_user(
            user=admin,
            request=OrganizationDomainCreateRequest(domain=domain),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("domain", ["not-a-domain", "https://acme.example", "acme.example/path"])
async def test_a_value_that_is_not_a_domain_is_refused(async_db: AsyncSession, domain: str) -> None:
    organization = await _organization(async_db, slug="acme")
    admin = await _identity(async_db, organization, role="admin", email="admin@acme.example")

    with pytest.raises(UnregistrableDomainError):
        await OrganizationDomainService(async_db).create_domain_for_user(
            user=admin,
            request=OrganizationDomainCreateRequest(domain=domain),
        )


@pytest.mark.asyncio
async def test_a_claim_lands_unverified_and_carries_the_record_to_publish(async_db: AsyncSession) -> None:
    organization = await _organization(async_db, slug="acme")
    admin = await _identity(async_db, organization, role="admin", email="admin@acme.example")

    created = await OrganizationDomainService(async_db).create_domain_for_user(
        user=admin,
        request=OrganizationDomainCreateRequest(domain="  ADMIN@Acme.Example  "),
    )

    assert created.domain == "acme.example"
    assert created.verified_at is None
    assert created.verification_record.startswith(DOMAIN_VERIFICATION_TXT_PREFIX)
    assert created.default_role == "member"
    assert created.enabled is True


# =============================================================================
# The DNS proof
# =============================================================================


@pytest.mark.asyncio
async def test_verifying_finds_the_published_record(
    async_db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    organization = await _organization(async_db, slug="acme")
    admin = await _identity(async_db, organization, role="admin", email="admin@acme.example")
    claim = await _claim(async_db, organization, domain="acme.example", verified=False)

    monkeypatch.setattr(
        f"{_SERVICE_MODULE}.resolve_txt_records",
        _resolver({"acme.example": ["v=spf1 -all", f"{DOMAIN_VERIFICATION_TXT_PREFIX}{claim.verification_token}"]}),
    )
    verified = await OrganizationDomainService(async_db).verify_domain_for_user(
        user=admin,
        organization_domain_id=claim.id,
    )

    assert verified.verified_at is not None


@pytest.mark.asyncio
async def test_verifying_refuses_when_the_record_is_absent_or_belongs_to_another_claim(
    async_db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A record with the right prefix but the wrong token proves nothing."""
    organization = await _organization(async_db, slug="acme")
    admin = await _identity(async_db, organization, role="admin", email="admin@acme.example")
    claim = await _claim(async_db, organization, domain="acme.example", verified=False)

    monkeypatch.setattr(
        f"{_SERVICE_MODULE}.resolve_txt_records",
        _resolver({"acme.example": [f"{DOMAIN_VERIFICATION_TXT_PREFIX}someone-elses-token"]}),
    )
    with pytest.raises(OrganizationDomainNotVerifiedError):
        await OrganizationDomainService(async_db).verify_domain_for_user(
            user=admin,
            organization_domain_id=claim.id,
        )

    await async_db.refresh(claim)
    assert claim.verified_at is None


@pytest.mark.asyncio
async def test_verifying_an_already_verified_claim_does_not_look_up_again(
    async_db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Idempotent, and the stamp does not move: a double click costs nothing."""
    organization = await _organization(async_db, slug="acme")
    admin = await _identity(async_db, organization, role="admin", email="admin@acme.example")
    claim = await _claim(async_db, organization, domain="acme.example", verified=True)
    first_verified_at = claim.verified_at

    async def _explode(domain: str) -> list[str]:
        raise AssertionError("an already-verified claim must not be looked up again")

    monkeypatch.setattr(f"{_SERVICE_MODULE}.resolve_txt_records", _explode)
    again = await OrganizationDomainService(async_db).verify_domain_for_user(
        user=admin,
        organization_domain_id=claim.id,
    )

    assert again.verified_at == first_verified_at


@pytest.mark.asyncio
async def test_a_resolver_that_cannot_answer_reads_as_proof_not_found(
    async_db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every DNS failure mode is one answer to the caller."""
    organization = await _organization(async_db, slug="acme")
    admin = await _identity(async_db, organization, role="admin", email="admin@acme.example")
    claim = await _claim(async_db, organization, domain="acme.example", verified=False)

    monkeypatch.setattr(f"{_SERVICE_MODULE}.resolve_txt_records", _resolver({}))
    with pytest.raises(OrganizationDomainNotVerifiedError):
        await OrganizationDomainService(async_db).verify_domain_for_user(
            user=admin,
            organization_domain_id=claim.id,
        )


@pytest.mark.asyncio
async def test_the_verification_state_cannot_be_set_through_an_update(async_db: AsyncSession) -> None:
    """The only way to ``verified_at`` is the DNS proof."""
    organization = await _organization(async_db, slug="acme")
    admin = await _identity(async_db, organization, role="admin", email="admin@acme.example")
    claim = await _claim(async_db, organization, domain="acme.example", verified=False)

    updated = await OrganizationDomainService(async_db).update_domain_for_user(
        user=admin,
        organization_domain_id=claim.id,
        request=OrganizationDomainUpdateRequest(default_role="viewer", enabled=False),
    )

    assert updated.default_role == "viewer"
    assert updated.enabled is False
    assert updated.verified_at is None
    assert updated.domain == "acme.example"


# =============================================================================
# Auto-join
# =============================================================================


@pytest.mark.asyncio
async def test_a_verified_address_joins_the_organization_that_proved_its_domain(
    async_db: AsyncSession,
) -> None:
    organization = await _organization(async_db, slug="acme")
    await _claim(async_db, organization, domain="acme.example", default_role="viewer")
    newcomer = await _identity(async_db, organization, role=None, email="new@acme.example")

    membership = await _auto_join(async_db, newcomer)

    assert membership is not None
    assert membership.organization_id == organization.id
    assert membership.role == "viewer"
    assert membership.status == "active"
    assert membership.granted_through == MEMBERSHIP_GRANTED_BY_DOMAIN


@pytest.mark.asyncio
async def test_a_newcomer_joins_the_organizations_default_workspace(async_db: AsyncSession) -> None:
    """Nothing else would give them one, and only a manager can create one."""
    organization = await _organization(async_db, slug="acme")
    admin = await _identity(async_db, organization, role="admin", email="admin@acme.example")
    workspace = await create_workspace(async_db, organization, name=DEFAULT_WORKSPACE_NAME, owner=admin)
    await _claim(async_db, organization, domain="acme.example")
    newcomer = await _identity(async_db, organization, role=None, email="new@acme.example")

    await _auto_join(async_db, newcomer)

    member = await WorkspaceMemberRepository(async_db).get_active_by_workspace_and_user(workspace.id, newcomer.id)
    assert member is not None
    assert member.role == "member"


@pytest.mark.asyncio
async def test_a_refused_grant_leaves_the_membership_and_does_not_fail_the_admission(
    async_db: AsyncSession,
) -> None:
    """The grant is the convenience; the admission it completes is the thing the caller asked for."""
    organization = await _organization(async_db, slug="acme")
    admin = await _identity(async_db, organization, role="admin", email="admin@acme.example")
    workspace = await create_workspace(async_db, organization, name=DEFAULT_WORKSPACE_NAME, owner=admin)
    await _claim(async_db, organization, domain="acme.example")
    newcomer = await _identity(async_db, organization, role=None, email="new@acme.example")
    refusing = _RefusingMembershipListener(BudgetRepositories.on(UnitOfWork(async_db)))

    membership = await _auto_join(async_db, newcomer, membership_listener=refusing)

    assert membership is not None
    assert membership.status == "active"
    members = WorkspaceMemberRepository(async_db)
    assert await members.get_by_workspace_and_user(workspace.id, newcomer.id) is None


@pytest.mark.asyncio
async def test_a_refused_workspace_lookup_does_not_fail_the_admission(
    async_db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The lookup is the grant's first statement, so it is covered by the same savepoint."""
    organization = await _organization(async_db, slug="acme")
    admin = await _identity(async_db, organization, role="admin", email="admin@acme.example")
    workspace = await create_workspace(async_db, organization, name=DEFAULT_WORKSPACE_NAME, owner=admin)
    await _claim(async_db, organization, domain="acme.example")
    newcomer = await _identity(async_db, organization, role=None, email="new@acme.example")

    async def _refuse(self: WorkspaceRepository, organization_id: uuid.UUID, name: str) -> Workspace | None:
        raise OperationalError("statement timed out", None, TimeoutError())

    monkeypatch.setattr(WorkspaceRepository, "get_by_organization_and_name", _refuse)

    membership = await _auto_join(async_db, newcomer)

    assert membership is not None
    assert membership.status == "active"
    monkeypatch.undo()
    assert await WorkspaceMemberRepository(async_db).get_by_workspace_and_user(workspace.id, newcomer.id) is None


@pytest.mark.asyncio
async def test_a_viewer_claim_makes_a_viewer_of_the_default_workspace(async_db: AsyncSession) -> None:
    """A viewer of the organization is a viewer of its workspaces, as the invitation form has it."""
    organization = await _organization(async_db, slug="acme")
    admin = await _identity(async_db, organization, role="admin", email="admin@acme.example")
    workspace = await create_workspace(async_db, organization, name=DEFAULT_WORKSPACE_NAME, owner=admin)
    await _claim(async_db, organization, domain="acme.example", default_role="viewer")
    newcomer = await _identity(async_db, organization, role=None, email="new@acme.example")

    await _auto_join(async_db, newcomer)

    member = await WorkspaceMemberRepository(async_db).get_active_by_workspace_and_user(workspace.id, newcomer.id)
    assert member is not None
    assert member.role == "viewer"


@pytest.mark.asyncio
async def test_a_newcomer_joins_the_renamed_default_workspace(async_db: AsyncSession) -> None:
    """An organization's only workspace is granted whatever it is called."""
    organization = await _organization(async_db, slug="acme")
    admin = await _identity(async_db, organization, role="admin", email="admin@acme.example")
    workspace = await create_workspace(async_db, organization, name="Renamed", owner=admin)
    await _claim(async_db, organization, domain="acme.example")
    newcomer = await _identity(async_db, organization, role=None, email="new@acme.example")

    membership = await _auto_join(async_db, newcomer)

    assert membership is not None
    member = await WorkspaceMemberRepository(async_db).get_active_by_workspace_and_user(workspace.id, newcomer.id)
    assert member is not None
    assert member.role == "member"


@pytest.mark.asyncio
async def test_the_default_name_wins_over_an_older_workspace_without_it(async_db: AsyncSession) -> None:
    """A workspace of the default name is granted beside others, whichever is older."""
    organization = await _organization(async_db, slug="acme")
    admin = await _identity(async_db, organization, role="admin", email="admin@acme.example")
    older = await create_workspace(async_db, organization, name="Platform", owner=admin)
    default = await create_workspace(async_db, organization, name=DEFAULT_WORKSPACE_NAME, owner=admin)
    await _claim(async_db, organization, domain="acme.example")
    newcomer = await _identity(async_db, organization, role=None, email="new@acme.example")

    await _auto_join(async_db, newcomer)

    members = WorkspaceMemberRepository(async_db)
    assert await members.get_active_by_workspace_and_user(default.id, newcomer.id) is not None
    assert await members.get_active_by_workspace_and_user(older.id, newcomer.id) is None


@pytest.mark.asyncio
async def test_no_workspace_is_granted_among_several_none_of_the_default_name(async_db: AsyncSession) -> None:
    """With more than one workspace and none of the default name, nobody chose one, so none is granted."""
    organization = await _organization(async_db, slug="acme")
    admin = await _identity(async_db, organization, role="admin", email="admin@acme.example")
    finance = await create_workspace(async_db, organization, name="Finance", owner=admin)
    engineering = await create_workspace(async_db, organization, name="Engineering", owner=admin)
    await _claim(async_db, organization, domain="acme.example")
    newcomer = await _identity(async_db, organization, role=None, email="new@acme.example")

    membership = await _auto_join(async_db, newcomer)

    assert membership is not None
    members = WorkspaceMemberRepository(async_db)
    assert await members.get_active_by_workspace_and_user(finance.id, newcomer.id) is None
    assert await members.get_active_by_workspace_and_user(engineering.id, newcomer.id) is None


@pytest.mark.asyncio
async def test_a_deleted_default_among_several_workspaces_grants_none(async_db: AsyncSession) -> None:
    """Deleting the unused default does not hand its newcomers to a workspace that is left."""
    organization = await _organization(async_db, slug="acme")
    admin = await _identity(async_db, organization, role="admin", email="admin@acme.example")
    default = await create_workspace(async_db, organization, name=DEFAULT_WORKSPACE_NAME, owner=admin)
    finance = await create_workspace(async_db, organization, name="Finance", owner=admin)
    engineering = await create_workspace(async_db, organization, name="Engineering", owner=admin)
    await WorkspaceRepository(async_db).delete_workspace(default)
    await _claim(async_db, organization, domain="acme.example")
    newcomer = await _identity(async_db, organization, role=None, email="new@acme.example")

    await _auto_join(async_db, newcomer)

    members = WorkspaceMemberRepository(async_db)
    assert await members.get_active_by_workspace_and_user(finance.id, newcomer.id) is None
    assert await members.get_active_by_workspace_and_user(engineering.id, newcomer.id) is None


@pytest.mark.asyncio
async def test_an_organization_with_no_workspace_still_admits_the_newcomer(async_db: AsyncSession) -> None:
    """There is nothing to grant, and the admission is still the thing that was asked for."""
    organization = await _organization(async_db, slug="acme")
    await _claim(async_db, organization, domain="acme.example")
    newcomer = await _identity(async_db, organization, role=None, email="new@acme.example")

    membership = await _auto_join(async_db, newcomer)

    assert membership is not None
    assert membership.status == "active"


@pytest.mark.asyncio
async def test_a_later_sign_in_does_not_restore_a_workspace_membership_an_admin_deleted(
    async_db: AsyncSession,
) -> None:
    """Being dropped from the default workspace is a decision; the next sign-in must not undo it."""
    organization = await _organization(async_db, slug="acme")
    admin = await _identity(async_db, organization, role="admin", email="admin@acme.example")
    workspace = await create_workspace(async_db, organization, name=DEFAULT_WORKSPACE_NAME, owner=admin)
    await _claim(async_db, organization, domain="acme.example")
    newcomer = await _identity(async_db, organization, role=None, email="new@acme.example")
    await _auto_join(async_db, newcomer)
    members = WorkspaceMemberRepository(async_db)
    granted = await members.get_by_workspace_and_user(workspace.id, newcomer.id)
    assert granted is not None
    await members.delete(granted)

    await _auto_join(async_db, newcomer)

    assert await members.get_by_workspace_and_user(workspace.id, newcomer.id) is None


@pytest.mark.asyncio
async def test_an_unverified_address_does_not_join(async_db: AsyncSession) -> None:
    """Otherwise signing up as anyone@theircompany.com would be enough to get in."""
    organization = await _organization(async_db, slug="acme")
    await _claim(async_db, organization, domain="acme.example")
    newcomer = await _identity(async_db, organization, role=None, email="new@acme.example", email_verified=False)

    assert await _auto_join(async_db, newcomer) is None


@pytest.mark.asyncio
async def test_an_address_no_mailbox_proved_does_not_join(async_db: AsyncSession) -> None:
    """An admin of any organization could invite the address, so its own word cannot admit it here."""
    organization = await _organization(async_db, slug="acme")
    await _claim(async_db, organization, domain="acme.example")
    newcomer = await _identity(async_db, organization, role=None, email="new@acme.example", email_proven=False)

    assert await _auto_join(async_db, newcomer) is None


@pytest.mark.asyncio
async def test_an_unproven_claim_sweeps_in_nobody(async_db: AsyncSession) -> None:
    """The whole point of the DNS proof: a claim on someone else's domain is inert."""
    organization = await _organization(async_db, slug="squatter")
    await _claim(async_db, organization, domain="acme.example", verified=False)
    newcomer = await _identity(async_db, organization, role=None, email="new@acme.example")

    assert await _auto_join(async_db, newcomer) is None


@pytest.mark.asyncio
async def test_a_disabled_claim_sweeps_in_nobody(async_db: AsyncSession) -> None:
    organization = await _organization(async_db, slug="acme")
    await _claim(async_db, organization, domain="acme.example", enabled=False)
    newcomer = await _identity(async_db, organization, role=None, email="new@acme.example")

    assert await _auto_join(async_db, newcomer) is None


@pytest.mark.asyncio
async def test_an_unclaimed_domain_is_the_ordinary_no_match(async_db: AsyncSession) -> None:
    organization = await _organization(async_db, slug="acme")
    newcomer = await _identity(async_db, organization, role=None, email="new@elsewhere.example")

    assert await _auto_join(async_db, newcomer) is None


@pytest.mark.asyncio
async def test_an_identity_with_no_address_is_skipped(async_db: AsyncSession) -> None:
    """The deployment's master-key operator signs in through the same route."""
    organization = await _organization(async_db, slug="acme")
    await _claim(async_db, organization, domain="acme.example")
    operator = await _identity(async_db, organization, role=None, email=None)

    assert await _auto_join(async_db, operator) is None


@pytest.mark.asyncio
async def test_a_suspended_member_is_not_re_added_by_signing_in(async_db: AsyncSession) -> None:
    """Somebody was removed on purpose; the next sign-in must not undo that."""
    organization = await _organization(async_db, slug="acme")
    await _claim(async_db, organization, domain="acme.example")
    removed = await _identity(async_db, organization, role=None, email="removed@acme.example")
    members = OrganizationMemberRepository(async_db)
    await members.create_membership(
        organization_id=organization.id,
        user_id=removed.id,
        role="member",
        status="suspended",
    )

    membership = await _auto_join(async_db, removed)

    assert membership is not None
    assert membership.status == "suspended"


@pytest.mark.asyncio
async def test_an_established_role_is_never_overwritten_by_the_claims_default(
    async_db: AsyncSession,
) -> None:
    organization = await _organization(async_db, slug="acme")
    await _claim(async_db, organization, domain="acme.example", default_role="viewer")
    owner = await _identity(async_db, organization, role="owner", email="owner@acme.example")

    membership = await _auto_join(async_db, owner)

    assert membership is not None
    assert membership.role == "owner"


@pytest.mark.asyncio
async def test_auto_join_never_moves_where_the_caller_is_pointed(async_db: AsyncSession) -> None:
    """Adding a membership is one thing; hijacking the active organization is another."""
    home = await _organization(async_db, slug="home")
    claiming = await _organization(async_db, slug="claiming")
    await _claim(async_db, claiming, domain="acme.example")
    person = await _identity(async_db, home, role="member", email="person@acme.example")
    pointed_at = person.active_organization_id

    membership = await _auto_join(async_db, person)

    assert membership is not None
    assert membership.organization_id == claiming.id
    await async_db.refresh(person)
    assert person.active_organization_id == pointed_at


@pytest.mark.asyncio
async def test_verifying_a_domain_later_sweeps_in_the_accounts_that_already_existed(
    async_db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ordinary case: colleagues already use the deployment when the domain is claimed."""
    organization = await _organization(async_db, slug="acme")
    admin = await _identity(async_db, organization, role="admin", email="admin@acme.example")
    existing = await _identity(async_db, organization, role=None, email="already-here@acme.example")
    claim = await _claim(async_db, organization, domain="acme.example", verified=False)
    service = OrganizationDomainService(async_db)

    assert await _auto_join(async_db, existing) is None

    monkeypatch.setattr(
        f"{_SERVICE_MODULE}.resolve_txt_records",
        _resolver({"acme.example": [f"{DOMAIN_VERIFICATION_TXT_PREFIX}{claim.verification_token}"]}),
    )
    await service.verify_domain_for_user(user=admin, organization_domain_id=claim.id)

    assert await _auto_join(async_db, existing) is not None


@pytest.mark.asyncio
async def test_dropping_a_claim_leaves_the_members_it_already_admitted(async_db: AsyncSession) -> None:
    organization = await _organization(async_db, slug="acme")
    claim = await _claim(async_db, organization, domain="acme.example")
    admin = await _identity(async_db, organization, role="admin", email="admin@acme.example")
    joined = await _identity(async_db, organization, role=None, email="joined@acme.example")
    service = OrganizationDomainService(async_db)
    assert await _auto_join(async_db, joined) is not None

    await service.delete_domain_for_user(user=admin, organization_domain_id=claim.id)

    still_there = await OrganizationMemberRepository(async_db).get_by_organization_and_user(
        organization.id,
        joined.id,
    )
    assert still_there is not None
    assert still_there.status == "active"
    # And the claim no longer admits anyone new.
    latecomer = await _identity(async_db, organization, role=None, email="late@acme.example")
    assert await _auto_join(async_db, latecomer) is None


# =============================================================================
# The HTTP surface
# =============================================================================


def test_the_claim_lifecycle_over_http(
    client: TestClient,
    master_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = client.post(
        f"{API_ROOT}/organizations/me/domains",
        json={"domain": "acme.example", "default_role": "viewer"},
        headers=master_key_header,
    )
    assert created.status_code == 201, created.text
    body = created.json()
    assert body["verified_at"] is None
    assert body["default_role"] == "viewer"
    record = body["verification_record"]
    assert record.startswith(DOMAIN_VERIFICATION_TXT_PREFIX)
    # The raw token is never on the wire on its own.
    assert "verification_token" not in body

    listed = client.get(f"{API_ROOT}/organizations/me/domains", headers=master_key_header)
    assert listed.status_code == 200
    assert [row["domain"] for row in listed.json()["data"]] == ["acme.example"]
    assert listed.json()["count"] == 1

    monkeypatch.setattr(f"{_SERVICE_MODULE}.resolve_txt_records", _resolver({"acme.example": [record]}))
    verified = client.post(
        f"{API_ROOT}/organizations/me/domains/{body['id']}/verify",
        headers=master_key_header,
    )
    assert verified.status_code == 200, verified.text
    assert verified.json()["verified_at"] is not None

    patched = client.patch(
        f"{API_ROOT}/organizations/me/domains/{body['id']}",
        json={"enabled": False},
        headers=master_key_header,
    )
    assert patched.status_code == 200, patched.text
    assert patched.json()["enabled"] is False

    removed = client.delete(f"{API_ROOT}/organizations/me/domains/{body['id']}", headers=master_key_header)
    assert removed.status_code == 200, removed.text
    assert client.get(f"{API_ROOT}/organizations/me/domains", headers=master_key_header).json()["count"] == 0


def test_a_public_provider_is_refused_over_http(client: TestClient, master_key_header: dict[str, str]) -> None:
    response = client.post(
        f"{API_ROOT}/organizations/me/domains",
        json={"domain": "gmail.com"},
        headers=master_key_header,
    )
    assert response.status_code == 400, response.text
    assert "public email provider" in response.json()["detail"]


def test_an_unverified_claim_cannot_be_verified_without_the_record(
    client: TestClient,
    master_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = client.post(
        f"{API_ROOT}/organizations/me/domains",
        json={"domain": "acme.example"},
        headers=master_key_header,
    ).json()

    monkeypatch.setattr(f"{_SERVICE_MODULE}.resolve_txt_records", _resolver({}))
    response = client.post(
        f"{API_ROOT}/organizations/me/domains/{created['id']}/verify",
        headers=master_key_header,
    )
    assert response.status_code == 400, response.text
    assert "TXT record" in response.json()["detail"]


def test_a_management_role_a_domain_may_not_hand_out_is_refused_by_the_schema(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """Owner and admin are absent from the request Literal, so this is a 422."""
    response = client.post(
        f"{API_ROOT}/organizations/me/domains",
        json={"domain": "acme.example", "default_role": "admin"},
        headers=master_key_header,
    )
    assert response.status_code == 422, response.text


def test_an_unknown_claim_is_a_404(client: TestClient, master_key_header: dict[str, str]) -> None:
    response = client.delete(
        f"{API_ROOT}/organizations/me/domains/{uuid.uuid4()}",
        headers=master_key_header,
    )
    assert response.status_code == 404, response.text


# =============================================================================
# Who a claim belongs to when two organizations want it
# =============================================================================


@pytest.mark.asyncio
async def test_an_unproven_claim_does_not_lock_out_the_domains_real_owner(
    async_db: AsyncSession,
) -> None:
    """The trap a plain UNIQUE(domain) sets.

    Creating an organization takes no privilege, so making the *claim*
    exclusive would let anyone claim a domain they do not own and shut its real
    owner out for good, behind a 409 that deliberately cannot say who to ask.
    """
    squatter = await _organization(async_db, slug="squatter")
    real = await _organization(async_db, slug="real")
    await _claim(async_db, squatter, domain="contested.example", verified=False)
    owner = await _identity(async_db, real, role="admin", email="admin@real.example")

    mine = await OrganizationDomainService(async_db).create_domain_for_user(
        user=owner,
        request=OrganizationDomainCreateRequest(domain="contested.example"),
    )

    assert mine.organization_id == real.id
    assert mine.verified_at is None


@pytest.mark.asyncio
async def test_proving_a_domain_takes_it_from_a_rival_without_deleting_their_row(
    async_db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The index is what makes a proof exclusive, so a rival is already inert.

    Deleting it as a side effect would be a bigger action than the one asked
    for, and on somebody else's row.
    """
    squatter = await _organization(async_db, slug="squatter")
    real = await _organization(async_db, slug="real")
    beaten = await _claim(async_db, squatter, domain="contested.example", verified=False)
    loser = await _identity(async_db, squatter, role="admin", email="admin@squatter.example")
    owner = await _identity(async_db, real, role="admin", email="admin@real.example")
    service = OrganizationDomainService(async_db)
    mine = await service.create_domain_for_user(
        user=owner,
        request=OrganizationDomainCreateRequest(domain="contested.example"),
    )

    monkeypatch.setattr(
        f"{_SERVICE_MODULE}.resolve_txt_records",
        _resolver({"contested.example": [mine.verification_record]}),
    )
    await service.verify_domain_for_user(user=owner, organization_domain_id=mine.id)

    holder = await OrganizationDomainRepository(async_db).get_verified_by_domain("contested.example")
    assert holder is not None
    assert holder.organization_id == real.id
    # The rival's row survives, still theirs to see and drop, and answers a
    # verify attempt with the conflict rather than a constraint error.
    assert await OrganizationDomainRepository(async_db).get(beaten.id) is not None
    monkeypatch.setattr(
        f"{_SERVICE_MODULE}.resolve_txt_records",
        _resolver({"contested.example": [f"{DOMAIN_VERIFICATION_TXT_PREFIX}{beaten.verification_token}"]}),
    )
    with pytest.raises(OrganizationDomainAlreadyClaimedError):
        await service.verify_domain_for_user(user=loser, organization_domain_id=beaten.id)


@pytest.mark.asyncio
async def test_a_domain_whose_proof_aged_out_can_be_taken_over(
    async_db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An abandoned claim must not hold a domain hostage either.

    Same lockout as the unproven-claim one, wearing a different hat: an
    organization that proved a domain and walked away would otherwise keep it
    forever, admitting nobody, with its old proof refusing every new claim.
    """
    old = await _organization(async_db, slug="oldowner")
    new = await _organization(async_db, slug="newowner")
    stale = await _claim(async_db, old, domain="handover.example", verified=True)
    stale.verified_at = datetime.now(UTC) - DOMAIN_PROOF_TTL - timedelta(days=1)
    async_db.add(stale)
    await async_db.flush()
    successor = await _identity(async_db, new, role="admin", email="admin@newowner.example")
    service = OrganizationDomainService(async_db)

    mine = await service.create_domain_for_user(
        user=successor,
        request=OrganizationDomainCreateRequest(domain="handover.example"),
    )
    monkeypatch.setattr(
        f"{_SERVICE_MODULE}.resolve_txt_records",
        _resolver({"handover.example": [mine.verification_record]}),
    )
    taken = await service.verify_domain_for_user(user=successor, organization_domain_id=mine.id)

    assert taken.verified_at is not None
    holder = await OrganizationDomainRepository(async_db).get_verified_by_domain("handover.example")
    assert holder is not None
    assert holder.organization_id == new.id
    # The old holder is demoted rather than deleted: the row is theirs, and the
    # index only needs it to stop being verified.
    await async_db.refresh(stale)
    assert stale.verified_at is None


@pytest.mark.asyncio
async def test_a_domain_another_organization_proved_can_be_added_and_stays_unproven(
    async_db: AsyncSession,
) -> None:
    proven = await _organization(async_db, slug="proven")
    challenger = await _organization(async_db, slug="challenger")
    await _claim(async_db, proven, domain="contested.example", verified=True)
    admin = await _identity(async_db, challenger, role="admin", email="admin@challenger.example")

    added = await OrganizationDomainService(async_db).create_domain_for_user(
        user=admin,
        request=OrganizationDomainCreateRequest(domain="contested.example"),
    )

    assert added.organization_id == challenger.id
    assert added.verified_at is None


@pytest.mark.asyncio
async def test_verifying_is_refused_once_another_organization_has_proven_the_domain(
    async_db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The loser of the race gets an answer they can read, not a constraint error."""
    winner = await _organization(async_db, slug="winner")
    loser = await _organization(async_db, slug="loser")
    await _claim(async_db, winner, domain="contested.example", verified=True)
    mine = await _claim(async_db, loser, domain="contested.example", verified=False)
    admin = await _identity(async_db, loser, role="admin", email="admin@loser.example")

    monkeypatch.setattr(
        f"{_SERVICE_MODULE}.resolve_txt_records",
        _resolver({"contested.example": [f"{DOMAIN_VERIFICATION_TXT_PREFIX}{mine.verification_token}"]}),
    )
    with pytest.raises(OrganizationDomainAlreadyClaimedError):
        await OrganizationDomainService(async_db).verify_domain_for_user(
            user=admin,
            organization_domain_id=mine.id,
        )


@pytest.mark.asyncio
async def test_the_same_organization_cannot_claim_one_domain_twice(async_db: AsyncSession) -> None:
    """Named plainly, unlike the cross-tenant refusal: this row is the caller's own."""
    organization = await _organization(async_db, slug="acme")
    admin = await _identity(async_db, organization, role="admin", email="admin@acme.example")
    service = OrganizationDomainService(async_db)
    await service.create_domain_for_user(
        user=admin,
        request=OrganizationDomainCreateRequest(domain="acme.example"),
    )

    with pytest.raises(OrganizationDomainClaimedHereError):
        await service.create_domain_for_user(
            user=admin,
            request=OrganizationDomainCreateRequest(domain="acme.example"),
        )


@pytest.mark.asyncio
async def test_an_organization_is_capped_on_how_many_domains_it_may_claim(
    async_db: AsyncSession,
) -> None:
    """Every unverified claim is a name this deployment will resolve on demand."""
    organization = await _organization(async_db, slug="acme")
    admin = await _identity(async_db, organization, role="admin", email="admin@acme.example")
    for index in range(MAX_ORGANIZATION_DOMAINS):
        await _claim(async_db, organization, domain=f"claim{index}.example", verified=False)

    with pytest.raises(TooManyOrganizationDomainsError):
        await OrganizationDomainService(async_db).create_domain_for_user(
            user=admin,
            request=OrganizationDomainCreateRequest(domain="one-too-many.example"),
        )


# =============================================================================
# A proof does not last forever
# =============================================================================


@pytest.mark.asyncio
async def test_a_proof_that_has_aged_out_admits_nobody(async_db: AsyncSession) -> None:
    """Domains change hands; a stamp kept forever would admit whoever owns it next."""
    organization = await _organization(async_db, slug="acme")
    claim = await _claim(async_db, organization, domain="acme.example")
    claim.verified_at = datetime.now(UTC) - DOMAIN_PROOF_TTL - timedelta(days=1)
    async_db.add(claim)
    await async_db.flush()
    newcomer = await _identity(async_db, organization, role=None, email="new@acme.example")

    assert await _auto_join(async_db, newcomer) is None


@pytest.mark.asyncio
async def test_a_proof_inside_its_window_still_admits(async_db: AsyncSession) -> None:
    """The other side of the boundary, so the TTL is not passing by refusing everything."""
    organization = await _organization(async_db, slug="acme")
    claim = await _claim(async_db, organization, domain="acme.example")
    claim.verified_at = datetime.now(UTC) - DOMAIN_PROOF_TTL + timedelta(days=1)
    async_db.add(claim)
    await async_db.flush()
    newcomer = await _identity(async_db, organization, role=None, email="new@acme.example")

    assert await _auto_join(async_db, newcomer) is not None


@pytest.mark.asyncio
async def test_re_verifying_an_aged_out_proof_runs_the_lookup_again(
    async_db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """How a claim is renewed: the short circuit applies to a fresh proof only."""
    organization = await _organization(async_db, slug="acme")
    admin = await _identity(async_db, organization, role="admin", email="admin@acme.example")
    claim = await _claim(async_db, organization, domain="acme.example")
    stale = datetime.now(UTC) - DOMAIN_PROOF_TTL - timedelta(days=1)
    claim.verified_at = stale
    async_db.add(claim)
    await async_db.flush()

    monkeypatch.setattr(
        f"{_SERVICE_MODULE}.resolve_txt_records",
        _resolver({"acme.example": [f"{DOMAIN_VERIFICATION_TXT_PREFIX}{claim.verification_token}"]}),
    )
    renewed = await OrganizationDomainService(async_db).verify_domain_for_user(
        user=admin,
        organization_domain_id=claim.id,
    )

    assert renewed.verified_at is not None
    assert renewed.verified_at > stale
    newcomer = await _identity(async_db, organization, role=None, email="new@acme.example")
    assert await _auto_join(async_db, newcomer) is not None


@pytest.mark.asyncio
async def test_a_record_pulled_after_verification_stops_mattering_only_at_the_ttl(
    async_db: AsyncSession,
) -> None:
    """Stated so the window is a decision on the record rather than an accident.

    Nothing re-reads DNS between verifications, so a domain that changes hands
    keeps admitting people until the proof ages out. That is the exposure the
    TTL bounds, and shortening it is the lever if it is ever judged too long.
    """
    organization = await _organization(async_db, slug="acme")
    claim = await _claim(async_db, organization, domain="acme.example")
    claim.verified_at = datetime.now(UTC) - DOMAIN_PROOF_TTL + timedelta(minutes=1)
    async_db.add(claim)
    await async_db.flush()
    newcomer = await _identity(async_db, organization, role=None, email="new@acme.example")

    assert await _auto_join(async_db, newcomer) is not None
