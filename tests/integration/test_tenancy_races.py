"""The races the tenancy services resolve, driven concurrently.

Every check-then-act path here is decided by a unique constraint rather than by
its own pre-check, and the pre-check only makes the common case a clean 409. The
fixes for that are one ``except IntegrityError`` each, which is the kind of line
a later refactor removes without a test failing, so these drive the real race
with separate sessions rather than asserting the branch in isolation.
"""

import asyncio
import contextlib
import functools
import uuid
from collections.abc import Awaitable, Callable, Collection, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, NamedTuple
from unittest.mock import AsyncMock

import pytest
from fastapi import BackgroundTasks
from sqlalchemy import func, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session
from sqlmodel import col

from _mail_support import MAIL_CONFIGURED
from gateway.adapters.api_key_format_adapter import DefaultApiKeyFormatAdapter
from gateway.adapters.identity_provider_adapter import DeploymentIdentityProviderAdapter
from gateway.adapters.signup_address_adapter import NullSignupAddressAdapter
from gateway.adapters.signup_invite_adapter import NullSignupInviteAdapter
from gateway.api.deps import get_api_key_service, get_membership_listener, get_user_access
from gateway.api.deps.usage_and_telemetry import get_usage_service
from gateway.api.routes.scoped_budgets import create_scoped_budget
from gateway.auth.models import hash_key
from gateway.core.config import GatewayConfig
from gateway.core.tokens import generate_token, hash_token
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.budget_exceptions import OrganizationScopeNotFoundError
from gateway.exceptions.identity_exceptions import (
    CurrentPasswordIncorrectError,
    EmailAlreadyInUseError,
    FirstPasswordNotAcceptedError,
    OAuthAccountSignsInAnotherWayError,
    ResetTokenInvalidError,
    VerificationTokenInvalidError,
)
from gateway.exceptions.organizations_exceptions import (
    ForeignTenancyError,
    InvitationAlreadyPendingError,
    InvitationAlreadyUsedError,
    InvitationClosedError,
    InvitationPasswordNotAcceptedError,
    InvitedMembershipNeedsAcceptanceError,
    LastWorkspaceError,
    MembershipUpdateError,
    NotAuthorizedError,
    SignupRegistrationUnresolvedError,
    WorkspaceActivationSpendIdentityRevokedError,
    WorkspaceAlreadyExistsError,
    WorkspaceMemberAlreadyExistsError,
    WorkspaceNotFoundError,
)
from gateway.models.api_keys import APIKey, DisabledReason
from gateway.models.budgets import SCOPE_WORKSPACE, SCOPE_WORKSPACE_MEMBER, ScopedBudget, ScopeType
from gateway.models.identity import AddressAuthority, EmailAssertion, ProviderIdentity
from gateway.models.tenancy import (
    ActiveOrganizationMemberUpdateRequest,  # noqa: E402
    InviteOrganizationMemberRequest,
    Organization,
    OrganizationCreateRequest,
    OrganizationMember,
    OrganizationMemberRole,
    OrganizationMemberUpdate,
    User,
    Workspace,
    WorkspaceActivationState,
    WorkspaceAssignmentRequest,
    WorkspaceCreate,
    WorkspaceMember,
    WorkspaceMemberActivationState,
    WorkspaceMemberUpdate,
    WorkspacePublic,
)
from gateway.models.usage import UsageLog
from gateway.models.users import User as BillingUser
from gateway.ports.telemetry_storage_port import TelemetryStoragePort
from gateway.repositories.api_keys import ApiKeyRepositories
from gateway.repositories.budgets import BudgetRepositories, EndUserRepository
from gateway.repositories.identity import IdentityRepositories
from gateway.repositories.organizations import OrganizationRepositories, WorkspaceMemberActivationRepository
from gateway.repositories.organizations.organization_invitation_repository import (
    NewInvitation,
    OrganizationInvitationRepository,
)
from gateway.repositories.tenancy import (
    InvitationRepository,
    OrganizationMemberRepository,
    OrganizationRepository,
    UserRepository,
    WorkspaceMemberRepository,
    WorkspaceRepository,
)
from gateway.repositories.users_repository import lock_live_users
from gateway.repositories.vector_stores import VectorStoreRepositories
from gateway.schemas.budgets import (
    CreateScopedBudgetRequest,
    OrganizationBudgetCreate,
    OrganizationScopedBudgetCreate,
    OrganizationScopedBudgetPublic,
    WorkspaceMemberBudgetPolicyCreate,
)
from gateway.services.api_keys import ApiKeyMembershipListener
from gateway.services.budgets import BudgetService
from gateway.services.identity import AccountDeletionService
from gateway.services.organizations import AccountRelease, MembershipListener, ReleasedOrganizations, UserAccess
from gateway.services.password_service import (
    hash_password_async,
    verify_absent_password_async,
    verify_password_async,
)
from gateway.services.tenancy import OrganizationService, WorkspaceService, organization_service, user_service
from gateway.services.tenancy.authorization import WorkspaceAccess
from gateway.services.tenancy.organization_service import SignupRegistration
from gateway.services.tenancy.provisioning_service import (
    BOOTSTRAP_IDENTITY_KEY,
    ensure_bootstrap_identity,
)
from gateway.services.tenancy.user_service import set_password, update_password
from gateway.services.tenancy.workspace_activation_service import (
    ACTIVATION_KEY_NAME,
    ActivationApiKeyPublic,
    WorkspaceActivationService,
)
from gateway.services.traces import TraceService
from gateway.services.vector_stores import VectorStoreCreators

from .tenancy_helpers import (
    NO_BLOCKED_ADDRESSES,
    NO_MAIL_LIMIT,
    NO_SSO_ENFORCEMENT,
    NO_TERMS,
    MembershipWrites,
    budget_service,
    claim_writes,
    create_budget,
    create_member,
    membership_writes,
)

pytestmark = pytest.mark.asyncio

# The open-source format, which is what a service built outside a request would get.
KEY_FORMAT = DefaultApiKeyFormatAdapter(None)

_RACERS = 4

# How long the delete waits for the writer racing it, once that writer has reached its checkpoint.
# Paid in full on every passing run, because the writer blocks on the workspace lock until the delete commits.
# It only has to cover the writer's insert and commit when nothing holds the lock, which is fast.
_WRITER_WINDOW = 0.25

# Bounds a writer that never reaches its checkpoint. A healthy run never waits this long.
_CHECKPOINT_TIMEOUT = 5.0


async def _seed_owner(db: AsyncSession) -> tuple[Organization, User]:
    organization = await OrganizationRepository(db).create_organization(
        name="Acme",
        slug=f"acme-{uuid.uuid4().hex[:8]}",
        created_by_user_id=None,
    )
    owner = await UserRepository(db).create_local_identity(
        full_name="Owner",
        active_organization_id=organization.id,
    )
    await OrganizationMemberRepository(db).create_membership(
        organization_id=organization.id,
        user_id=owner.id,
        role="owner",
    )
    await db.commit()
    return organization, owner


async def _seed_member(
    db: AsyncSession,
    organization: Organization,
    *,
    email: str,
    status: str = "active",
) -> User:
    """Write the rows a member is made of, for a race whose subject is something else."""
    member = await UserRepository(db).create_local_identity(
        full_name=None,
        active_organization_id=organization.id,
        email=email,
    )
    await OrganizationMemberRepository(db).create_membership(
        organization_id=organization.id,
        user_id=member.id,
        role="member",
        status=status,
    )
    await db.commit()
    return member


async def _race(
    session_factory: async_sessionmaker[AsyncSession],
    attempt: Callable[[AsyncSession], object],
) -> list[object]:
    """Run one attempt per racer, each on its own session, and collect outcomes."""

    async def run_one() -> object:
        async with session_factory() as session:
            try:
                return await attempt(session)  # type: ignore[misc]
            except Exception as exc:  # noqa: BLE001 - the outcome is the assertion
                return exc

    return list(await asyncio.gather(*(run_one() for _ in range(_RACERS))))


async def _identities_with_email(db: AsyncSession, email: str) -> list[User]:
    db.expire_all()
    return list((await db.execute(select(User).where(col(User.email) == email))).scalars().all())


async def _organization_count(db: AsyncSession) -> int:
    return (await db.execute(select(func.count()).select_from(Organization))).scalar_one()


def _register_together(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hold each registration until every racer has found the address free."""
    real = OrganizationService.provision_signup_tenancy
    all_looked_up = asyncio.Barrier(_RACERS)

    async def register_after_all_look_up(
        self: OrganizationService, *, email: str, full_name: str | None
    ) -> SignupRegistration:
        async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
            await all_looked_up.wait()
        return await real(self, email=email, full_name=full_name)

    monkeypatch.setattr(OrganizationService, "provision_signup_tenancy", register_after_all_look_up)


@pytest.fixture
def sessions(postgres_url: str) -> async_sessionmaker[AsyncSession]:
    url = postgres_url.replace("postgresql+psycopg2://", "postgresql+asyncpg://").replace(
        "postgresql://", "postgresql+asyncpg://"
    )
    return async_sessionmaker(create_async_engine(url), expire_on_commit=False)


async def test_concurrent_workspace_creates_conflict_rather_than_fail(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    organization, owner = await _seed_owner(async_db)

    async def attempt(session: AsyncSession) -> object:
        user = await UserRepository(session).get(owner.id)
        assert user is not None
        service = WorkspaceService(session, **membership_writes(session))
        return await service.create_workspace(
            user=user,
            workspace_create=WorkspaceCreate(name="Research"),
        )

    outcomes = await _race(sessions, attempt)

    created = [outcome for outcome in outcomes if not isinstance(outcome, Exception)]
    conflicts = [outcome for outcome in outcomes if isinstance(outcome, WorkspaceAlreadyExistsError)]
    assert len(created) == 1
    assert len(conflicts) == _RACERS - 1
    _, count = await WorkspaceRepository(async_db).get_by_organization(organization.id, limit=1)
    assert count == 1


async def test_concurrent_claims_of_one_address_leave_exactly_one_holder(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two identities claiming the same sign-in address at once.

    ``_claimable_email`` is a preflight, not a lock, so both racers can pass it
    and the unique index on ``user.email`` is what actually decides. The loser
    has to report the conflict its preflight would have reported rather than
    surfacing the driver's integrity error as a 500. Postgres is the engine that
    matters here: the unit suite runs on SQLite, whose error text differs, and
    the detector has to recognize both.
    """
    organization, _ = await _seed_owner(async_db)
    # Count how many losers came through the integrity-error mapping. Without
    # this the test passes whether the racers overlapped or not: a serialized
    # run refuses them at the ``_claimable_email`` preflight, which raises the
    # very same ``EmailAlreadyInUseError``, so the outcome assertions below
    # cannot tell the two routes apart.
    mapped: list[bool] = []
    real_detector = user_service._is_email_conflict

    def counting_detector(exc: IntegrityError) -> bool:
        verdict = real_detector(exc)
        mapped.append(verdict)
        return verdict

    monkeypatch.setattr(user_service, "_is_email_conflict", counting_detector)

    # Hold every racer at the end of its preflight until all of them have passed
    # it. Left to the scheduler, a racer slow to open its connection can run the
    # preflight after the winner committed, be refused there, and fail the
    # mapping count above although nothing is wrong.
    real_preflight = user_service._claimable_email
    all_preflighted = asyncio.Barrier(_RACERS)

    async def preflight_then_wait(db: AsyncSession, identity: User, email: str) -> str:
        candidate = await real_preflight(db, identity, email)
        async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
            await all_preflighted.wait()
        return candidate

    monkeypatch.setattr(user_service, "_claimable_email", preflight_then_wait)

    users = UserRepository(async_db)
    racer_ids = [
        (await users.create_local_identity(full_name=f"Claimer {index}", active_organization_id=organization.id)).id
        for index in range(_RACERS)
    ]
    await async_db.commit()
    # One identity per racer, handed out in order. `next` on a plain iterator is
    # safe here because the racers only interleave at their awaits.
    hand_out = iter(racer_ids)

    async def attempt(session: AsyncSession) -> object:
        # Each racer claims *its own* identity, all of them naming one address.
        identity = await UserRepository(session).get(next(hand_out))
        assert identity is not None
        await set_password(
            session,
            identity,
            new_password="a-real-password",
            sso_enforcement=NO_SSO_ENFORCEMENT,
            authority=AddressAuthority.OPERATOR,
            email="contested@example.com",
        )
        # `set_password` returns None, so the racer that got through reports a
        # marker rather than a value indistinguishable from "nothing happened".
        return "claimed"

    outcomes = await _race(sessions, attempt)

    claimed = [outcome for outcome in outcomes if not isinstance(outcome, Exception)]
    refused = [outcome for outcome in outcomes if isinstance(outcome, EmailAlreadyInUseError)]
    escaped = [o for o in outcomes if isinstance(o, Exception) and not isinstance(o, EmailAlreadyInUseError)]
    assert not escaped, f"a raw database error reached the caller: {escaped}"
    assert len(claimed) == 1, outcomes
    assert len(refused) == _RACERS - 1, outcomes
    # Every loser reached the unique index rather than the preflight, which is
    # what makes this a test of the mapping and not of the pre-check.
    assert mapped == [True] * (_RACERS - 1), mapped

    holders = (await async_db.execute(select(User).where(col(User.email) == "contested@example.com"))).scalars().all()
    assert len(holders) == 1


async def test_concurrent_invites_of_one_new_address_create_one_identity(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """One organization inviting one new address at once leaves one invitation and one identity.

    Several organizations inviting one address is a different race, and there
    every racer succeeds, because each is admitting the address somewhere else.

    NOTE: The outcome counts do not say whether the racers overlapped. A
    serialized run refuses each loser at the pending-invitation check and
    produces the same counts, so this holds the outcome and not the mechanism
    that reached it.
    """
    _, owner = await _seed_owner(async_db)
    config = GatewayConfig()

    async def attempt(session: AsyncSession) -> object:
        user = await UserRepository(session).get(owner.id)
        assert user is not None
        return await OrganizationService(
            session, **membership_writes(session)
        ).invite_active_organization_member_for_user(
            user=user,
            request=InviteOrganizationMemberRequest(email="ada@example.com"),
            config=config,
            mail_limit=NO_MAIL_LIMIT,
            blocked_addresses=NO_BLOCKED_ADDRESSES,
        )

    outcomes = await _race(sessions, attempt)

    invited = [outcome for outcome in outcomes if not isinstance(outcome, Exception)]
    conflicts = [outcome for outcome in outcomes if isinstance(outcome, InvitationAlreadyPendingError)]
    assert len(invited) == 1
    assert len(conflicts) == _RACERS - 1
    assert len(await _identities_with_email(async_db, "ada@example.com")) == 1


async def test_concurrent_workspace_member_adds_conflict(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    organization, owner = await _seed_owner(async_db)
    owner_row = await UserRepository(async_db).get(owner.id)
    assert owner_row is not None
    added = await _seed_member(async_db, organization, email="ada@example.com")
    workspace_service = WorkspaceService(async_db, **membership_writes(async_db))
    workspace = await workspace_service.create_workspace(
        user=owner_row,
        workspace_create=WorkspaceCreate(name="Research"),
    )

    async def attempt(session: AsyncSession) -> object:
        user = await UserRepository(session).get(owner.id)
        assert user is not None
        return await WorkspaceService(session, **membership_writes(session)).add_member(
            user=user,
            workspace_id=workspace.id,
            user_id=added.id,
        )

    outcomes = await _race(sessions, attempt)

    joined = [outcome for outcome in outcomes if not isinstance(outcome, Exception)]
    conflicts = [outcome for outcome in outcomes if isinstance(outcome, WorkspaceMemberAlreadyExistsError)]
    assert len(joined) == 1
    assert len(conflicts) == _RACERS - 1


async def test_a_member_added_to_a_workspace_deleted_mid_join_gets_not_found(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The membership insert is refused by the workspace foreign key, which is not a duplicate."""
    organization, owner = await _seed_owner(async_db)
    service = WorkspaceService(async_db, **membership_writes(async_db))
    target = await service.create_workspace(user=owner, workspace_create=WorkspaceCreate(name="Target"))
    await service.create_workspace(user=owner, workspace_create=WorkspaceCreate(name="Survivor"))
    joiner = await create_member(async_db, organization, role="member", full_name="Joiner")
    await async_db.commit()

    async with sessions() as session:
        actor = await UserRepository(session).get(owner.id)
        assert actor is not None
        adder = WorkspaceService(session, **membership_writes(session))
        take_lock = adder.workspaces.lock

        # Pins the interleaving: the delete commits after the adder's pre-checks and before its insert.
        async def delete_then_lock(workspace_id: uuid.UUID) -> None:
            async with sessions() as other:
                deleter = await UserRepository(other).get(owner.id)
                assert deleter is not None
                await WorkspaceService(other, **membership_writes(other)).delete_workspace(
                    user=deleter, workspace_id=workspace_id
                )
            await take_lock(workspace_id)

        monkeypatch.setattr(adder.workspaces, "lock", delete_then_lock)
        with pytest.raises(WorkspaceNotFoundError):
            await adder.add_member(user=actor, workspace_id=target.id, user_id=joiner.id)

    joined = await async_db.execute(select(col(WorkspaceMember.id)).where(col(WorkspaceMember.user_id) == joiner.id))
    assert joined.all() == []


async def test_provisioning_refuses_to_shadow_an_organization_it_did_not_create(
    test_db: Session,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """A restored or imported tenancy must not be silently made unreachable.

    Provisioning adopts an organization slugged ``default``, which is the one it
    would have made itself. Anything else it would ignore, create its own beside,
    and point the marker at that; every route is scoped to the marked identity's
    organization, so the restored rows become invisible with no list, no switch
    and no by-id route to find them. The platform slugs organizations
    ``{name}-{prefix}``, so a restored hosted organization always lands here.
    """
    async with sessions() as db:
        await _seed_owner(db)

        with pytest.raises(ForeignTenancyError) as raised:
            await ensure_bootstrap_identity(db, **membership_writes(db))

        # The message has to name the organization and the way out, because the
        # marker is not a settable key and nothing else can repoint it.
        assert "Acme" in str(raised.value)
        assert BOOTSTRAP_IDENTITY_KEY in str(raised.value)


async def test_provisioning_still_runs_on_an_empty_database(
    test_db: Session,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """The guard must not break first boot, which is the ordinary path."""
    async with sessions() as db:
        operator = await ensure_bootstrap_identity(db, **membership_writes(db))

        assert operator.full_name == "Operator"


async def test_concurrent_demotions_cannot_strip_the_last_owner(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """Two owners, each demoted by a different concurrent request.

    Unlike the three races above there is no unique index to lose to, so the
    ``IntegrityError`` guards never fire and only the row lock in
    ``OrganizationRepository.lock`` keeps the count the guard read still true when
    it writes. Without it both requests count two owners and both commit.
    """
    organization = await OrganizationRepository(async_db).create_organization(
        name="Acme",
        slug=f"acme-{uuid.uuid4().hex[:8]}",
        created_by_user_id=None,
    )
    members = OrganizationMemberRepository(async_db)
    users = UserRepository(async_db)
    owners = []
    for index in range(2):
        owner = await users.create_local_identity(
            full_name=f"Owner {index}",
            active_organization_id=organization.id,
            email=f"owner{index}@example.com",
        )
        membership = await members.create_membership(
            organization_id=organization.id,
            user_id=owner.id,
            role="owner",
        )
        owners.append((owner.id, membership.id))
    await async_db.commit()

    def demote(actor_id: uuid.UUID, target_membership_id: uuid.UUID) -> Callable[[AsyncSession], object]:
        async def attempt(session: AsyncSession) -> object:
            actor = await UserRepository(session).get(actor_id)
            assert actor is not None
            service = OrganizationService(session, **membership_writes(session))
            return await service.update_active_organization_member_for_user(
                user=actor,
                organization_member_id=target_membership_id,
                request=ActiveOrganizationMemberUpdateRequest(role="member"),
                sso_enforcement=NO_SSO_ENFORCEMENT,
            )

        return attempt

    attempts = [
        demote(owners[0][0], owners[1][1]),
        demote(owners[1][0], owners[0][1]),
    ]

    async def run_one(attempt: Callable[[AsyncSession], object]) -> object:
        async with sessions() as session:
            try:
                return await attempt(session)  # type: ignore[misc]
            except Exception as exc:  # noqa: BLE001 - the outcome is the assertion
                return exc

    outcomes = list(await asyncio.gather(*(run_one(attempt) for attempt in attempts)))

    # Which refusal the loser gets depends on where it was when the winner
    # committed: still inside its own pre-lock reads, so its actor is an owner
    # and the last-owner guard turns it away, or not yet started, so its actor
    # is already a member and the management-role check turns it away first.
    # Both are the same invariant holding, which is what the owner count asserts.
    refused = [outcome for outcome in outcomes if isinstance(outcome, MembershipUpdateError | NotAuthorizedError)]
    assert len(refused) == 1
    assert await OrganizationMemberRepository(async_db).count_active_owners(organization.id) == 1


async def test_a_restore_sees_an_invitation_that_arrives_while_it_waits(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Restoring a suspended member must not run on the status it read before the lock.

    The membership here was never invited, which counts as its holder's own act
    and leaves the restore allowed. Reinviting the address revives the same
    membership as ``invited`` with a fresh link, and deciding on the earlier read
    would write ``active`` over that, cancelling the new invitation and losing the
    workspaces it offers.
    """
    organization, owner = await _seed_owner(async_db)
    organization_id, owner_id = organization.id, owner.id
    member = await _seed_member(async_db, organization, email="grace@example.com", status="suspended")
    membership = await OrganizationMemberRepository(async_db).get_by_organization_and_user(organization_id, member.id)
    assert membership is not None
    membership_id = membership.id
    reached_lock, resume = asyncio.Event(), asyncio.Event()
    original_lock = OrganizationRepository.lock

    async def restore(db: AsyncSession) -> object:
        actor = await UserRepository(db).get(owner_id)
        assert actor is not None
        return await OrganizationService(db, **membership_writes(db)).restore_active_organization_member_for_user(
            user=actor,
            organization_member_id=membership_id,
            sso_enforcement=NO_SSO_ENFORCEMENT,
        )

    async def reinvite(db: AsyncSession) -> object:
        actor = await UserRepository(db).get(owner_id)
        assert actor is not None
        return await OrganizationService(db, **membership_writes(db)).invite_active_organization_member_for_user(
            user=actor,
            request=InviteOrganizationMemberRequest(email="grace@example.com"),
            config=GatewayConfig(),
            mail_limit=NO_MAIL_LIMIT,
            blocked_addresses=NO_BLOCKED_ADDRESSES,
        )

    async with sessions() as delayed:

        async def hold_before_lock(repository: OrganizationRepository, organization_id: uuid.UUID) -> None:
            if repository.db is delayed:
                reached_lock.set()
                async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                    await resume.wait()
            await original_lock(repository, organization_id)

        monkeypatch.setattr(OrganizationRepository, "lock", hold_before_lock)
        pending_restore = asyncio.create_task(restore(delayed))
        try:
            async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                await reached_lock.wait()
            async with sessions() as inviter:
                await reinvite(inviter)
            resume.set()
            with pytest.raises(InvitedMembershipNeedsAcceptanceError):
                await pending_restore
        finally:
            # Reached unfinished only when the body raised, and that failure is the one to report.
            resume.set()
            if not pending_restore.done():
                pending_restore.cancel()
                with contextlib.suppress(BaseException):
                    await pending_restore

    async_db.expire_all()
    reread = await OrganizationMemberRepository(async_db).get(membership_id)
    assert reread is not None
    assert reread.status == "invited"
    assert len(await InvitationRepository(async_db).get_pending_by_organization_members([membership_id])) == 1


@pytest.mark.parametrize("stale_snapshot", [False, True], ids=["fresh-read", "concurrent-promotion"])
@pytest.mark.parametrize("initial_role", ["viewer", "member"])
async def test_a_role_update_uses_the_membership_committed_before_its_lock(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    stale_snapshot: bool,
    initial_role: OrganizationMemberRole,
) -> None:
    """A promotion while an update waits must not hide the resulting loss of inherited workspaces."""
    organization, owner = await _seed_owner(async_db)
    organization_id, owner_id = organization.id, owner.id
    workspace = await WorkspaceRepository(async_db).create_workspace(
        name="Inherited only", organization_id=organization_id, created_by_user_id=owner_id
    )
    workspace_id = workspace.id
    target = await UserRepository(async_db).create_local_identity(
        full_name="Target", active_organization_id=organization_id
    )
    target_id = target.id
    membership = await OrganizationMemberRepository(async_db).create_membership(
        organization_id=organization_id, user_id=target_id, role=initial_role
    )
    membership_id = membership.id
    await async_db.commit()
    target_read, resume = asyncio.Event(), asyncio.Event()
    original_lock = OrganizationRepository.lock

    async def update(db: AsyncSession, role: OrganizationMemberRole) -> object:
        actor = await UserRepository(db).get(owner_id)
        assert actor is not None
        uow = UnitOfWork(db)
        service = OrganizationService(
            db, uow=uow, membership_listener=ApiKeyMembershipListener(ApiKeyRepositories.on(uow))
        )
        return await service.update_active_organization_member_for_user(
            user=actor,
            organization_member_id=membership_id,
            request=ActiveOrganizationMemberUpdateRequest(role=role),
            sso_enforcement=NO_SSO_ENFORCEMENT,
        )

    async with sessions() as delayed:

        async def hold_before_lock(repository: OrganizationRepository, organization_id: uuid.UUID) -> None:
            if repository.db is delayed:
                target_read.set()
                async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                    await resume.wait()
            await original_lock(repository, organization_id)

        monkeypatch.setattr(OrganizationRepository, "lock", hold_before_lock)
        pending = asyncio.create_task(update(delayed, "member")) if stale_snapshot else None
        try:
            if pending is not None:
                async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                    await target_read.wait()
            async with sessions() as promoter:
                await update(promoter, "admin")
                user = await UserRepository(promoter).get(target_id)
                assert user is not None
                issued = await WorkspaceActivationService(promoter, GatewayConfig(), KEY_FORMAT).issue_api_key(
                    user=user, workspace_id=workspace_id
                )
            resume.set()
            if pending is not None:
                await pending
            else:
                await update(delayed, "member")
        finally:
            # Reached unfinished only when the body raised, and that failure is the one to report.
            resume.set()
            if pending is not None and not pending.done():
                pending.cancel()
                with contextlib.suppress(BaseException):
                    await pending

    async_db.expire_all()
    updated_membership = await OrganizationMemberRepository(async_db).get_by_id_and_organization(
        membership_id, organization_id
    )
    assert updated_membership is not None
    assert updated_membership.role == "member"
    key = await async_db.get(APIKey, issued.key_id)
    assert key is not None
    assert key.is_active is False
    assert key.disabled_reason == DisabledReason.OPERATOR


@pytest.mark.parametrize(
    ("actor_role", "revocation", "change"),
    [
        ("owner", {"role": "member"}, {"role": "owner"}),
        # None is a removal rather than a role change: taking a membership out of
        # force is its own act now, and it takes the same organization lock.
        ("owner", None, {"role": "owner"}),
        ("admin", {"role": "member"}, {"role": "admin"}),
        ("admin", {"role": "viewer"}, None),
    ],
    ids=["demoted-owner", "removed-owner", "demoted-admin", "admin-removes-target"],
)
async def test_a_member_update_is_refused_once_its_actor_stops_managing_before_the_lock(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    actor_role: OrganizationMemberRole,
    revocation: dict[str, str] | None,
    change: dict[str, str] | None,
) -> None:
    """A manager who loses the role while their update waits must not act on the authority they held."""
    organization, owner = await _seed_owner(async_db)
    organization_id, owner_id = organization.id, owner.id
    users, members = UserRepository(async_db), OrganizationMemberRepository(async_db)
    actor = await users.create_local_identity(full_name="Actor", active_organization_id=organization_id)
    actor_id = actor.id
    actor_membership_id = (
        await members.create_membership(organization_id=organization_id, user_id=actor_id, role=actor_role)
    ).id
    target = await users.create_local_identity(full_name="Target", active_organization_id=organization_id)
    target_membership_id = (
        await members.create_membership(organization_id=organization_id, user_id=target.id, role="member")
    ).id
    await async_db.commit()
    actor_read, resume = asyncio.Event(), asyncio.Event()
    original_lock = OrganizationRepository.lock

    async def change_membership(
        db: AsyncSession, by: uuid.UUID, membership_id: uuid.UUID, data: dict[str, str] | None
    ) -> object:
        user = await UserRepository(db).get(by)
        assert user is not None
        service = OrganizationService(db, **membership_writes(db))
        if data is None:
            await service.remove_active_organization_member_for_user(user=user, organization_member_id=membership_id)
            return None
        return await service.update_active_organization_member_for_user(
            user=user,
            organization_member_id=membership_id,
            request=ActiveOrganizationMemberUpdateRequest.model_validate(data),
            sso_enforcement=NO_SSO_ENFORCEMENT,
        )

    async with sessions() as delayed:

        async def hold_before_lock(repository: OrganizationRepository, organization_id: uuid.UUID) -> None:
            if repository.db is delayed:
                actor_read.set()
                async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                    await resume.wait()
            await original_lock(repository, organization_id)

        monkeypatch.setattr(OrganizationRepository, "lock", hold_before_lock)
        pending = asyncio.create_task(change_membership(delayed, actor_id, target_membership_id, change))
        try:
            async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                await actor_read.wait()
            async with sessions() as revoker:
                await change_membership(revoker, owner_id, actor_membership_id, revocation)
            resume.set()
            with pytest.raises(NotAuthorizedError):
                await pending
        finally:
            # Reached unfinished only when the body raised, and that failure is the one to report.
            resume.set()
            if not pending.done():
                pending.cancel()
                with contextlib.suppress(BaseException):
                    await pending

    async_db.expire_all()
    unchanged = await members.get_by_id_and_organization(target_membership_id, organization_id)
    assert unchanged is not None
    assert (unchanged.role, unchanged.status) == ("member", "active")


async def test_concurrent_deletes_cannot_remove_the_last_workspace(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """Two workspaces, deleted concurrently. One has to survive."""
    organization, owner = await _seed_owner(async_db)
    service = WorkspaceService(async_db, **membership_writes(async_db))
    workspace_ids = [
        (await service.create_workspace(user=owner, workspace_create=WorkspaceCreate(name=name))).id
        for name in ("One", "Two")
    ]

    async def run_one(workspace_id: uuid.UUID) -> object:
        async with sessions() as session:
            user = await UserRepository(session).get(owner.id)
            assert user is not None
            try:
                service = WorkspaceService(session, **membership_writes(session))
                await service.delete_workspace(user=user, workspace_id=workspace_id)
            except Exception as exc:  # noqa: BLE001 - the outcome is the assertion
                return exc
            return None

    outcomes = list(await asyncio.gather(*(run_one(workspace_id) for workspace_id in workspace_ids)))

    refused = [outcome for outcome in outcomes if isinstance(outcome, LastWorkspaceError)]
    assert len(refused) == 1
    _, remaining = await WorkspaceRepository(async_db).get_by_organization(organization.id, limit=1)
    assert remaining == 1


async def test_a_workspace_delete_is_refused_once_its_actor_stops_managing_before_the_lock(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A manager demoted while their delete waits must not act on the authority they held."""
    organization, owner = await _seed_owner(async_db)
    users = UserRepository(async_db)
    actor = await users.create_local_identity(full_name="Actor", active_organization_id=organization.id)
    actor_id = actor.id
    actor_membership_id = (
        await OrganizationMemberRepository(async_db).create_membership(
            organization_id=organization.id, user_id=actor_id, role="admin"
        )
    ).id
    await async_db.commit()
    creator = WorkspaceService(async_db, **membership_writes(async_db))
    kept = await creator.create_workspace(user=owner, workspace_create=WorkspaceCreate(name="Kept"))
    target = await creator.create_workspace(user=owner, workspace_create=WorkspaceCreate(name="Target"))
    actor_read, resume = asyncio.Event(), asyncio.Event()
    original_lock = OrganizationRepository.lock

    async def delete(db: AsyncSession) -> None:
        user = await UserRepository(db).get(actor_id)
        assert user is not None
        await WorkspaceService(db, **membership_writes(db)).delete_workspace(user=user, workspace_id=target.id)

    async with sessions() as delayed:

        async def hold_before_lock(repository: OrganizationRepository, organization_id: uuid.UUID) -> None:
            if repository.db is delayed:
                actor_read.set()
                async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                    await resume.wait()
            await original_lock(repository, organization_id)

        monkeypatch.setattr(OrganizationRepository, "lock", hold_before_lock)
        pending = asyncio.create_task(delete(delayed))
        try:
            async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                await actor_read.wait()
            async with sessions() as demoter:
                demoted = await OrganizationMemberRepository(demoter).get_by_id_and_organization(
                    actor_membership_id, organization.id, refresh=True
                )
                assert demoted is not None
                await OrganizationMemberRepository(demoter).update(demoted, OrganizationMemberUpdate(role="member"))
                await demoter.commit()
            resume.set()
            with pytest.raises(NotAuthorizedError):
                await pending
        finally:
            # Reached unfinished only when the body raised, and that failure is the one to report.
            resume.set()
            if not pending.done():
                pending.cancel()
                with contextlib.suppress(BaseException):
                    await pending

    async_db.expire_all()
    surviving = await WorkspaceRepository(async_db).get(target.id)
    assert surviving is not None and surviving.id == target.id
    untouched = await WorkspaceRepository(async_db).get(kept.id)
    assert untouched is not None


async def test_a_creator_cannot_finish_deleting_a_workspace_once_demoted_from_the_organization(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Creating a workspace makes its creator its owner, and that role must not carry the delete past a demotion.

    Deleting is an organization action, so the workspace role the creator still holds is not
    authority for it.
    """
    organization, owner = await _seed_owner(async_db)
    users = UserRepository(async_db)
    actor = await users.create_local_identity(full_name="Actor", active_organization_id=organization.id)
    actor_id = actor.id
    actor_membership_id = (
        await OrganizationMemberRepository(async_db).create_membership(
            organization_id=organization.id, user_id=actor_id, role="admin"
        )
    ).id
    await async_db.commit()
    creator = WorkspaceService(async_db, **membership_writes(async_db))
    await creator.create_workspace(user=owner, workspace_create=WorkspaceCreate(name="Kept"))
    target = await creator.create_workspace(user=actor, workspace_create=WorkspaceCreate(name="Target"))
    own_role = await WorkspaceMemberRepository(async_db).get_by_workspace_and_user(target.id, actor_id)
    assert own_role is not None and own_role.role == "owner"
    actor_read, resume = asyncio.Event(), asyncio.Event()
    original_lock = OrganizationRepository.lock

    async def delete(db: AsyncSession) -> None:
        user = await UserRepository(db).get(actor_id)
        assert user is not None
        await WorkspaceService(db, **membership_writes(db)).delete_workspace(user=user, workspace_id=target.id)

    async with sessions() as delayed:

        async def hold_before_lock(repository: OrganizationRepository, organization_id: uuid.UUID) -> None:
            if repository.db is delayed:
                actor_read.set()
                async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                    await resume.wait()
            await original_lock(repository, organization_id)

        monkeypatch.setattr(OrganizationRepository, "lock", hold_before_lock)
        pending = asyncio.create_task(delete(delayed))
        try:
            async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                await actor_read.wait()
            async with sessions() as demoter:
                demoted = await OrganizationMemberRepository(demoter).get_by_id_and_organization(
                    actor_membership_id, organization.id, refresh=True
                )
                assert demoted is not None
                await OrganizationMemberRepository(demoter).update(demoted, OrganizationMemberUpdate(role="member"))
                await demoter.commit()
            resume.set()
            with pytest.raises(NotAuthorizedError):
                await pending
        finally:
            # Reached unfinished only when the body raised, and that failure is the one to report.
            resume.set()
            if not pending.done():
                pending.cancel()
                with contextlib.suppress(BaseException):
                    await pending

    async_db.expire_all()
    surviving = await WorkspaceRepository(async_db).get(target.id)
    assert surviving is not None and surviving.id == target.id


# The ways an actor loses the authority these writes were authorized by, and the role it rested on.
# A suspension ends their place in the organization, so it refuses even where their own workspace row
# still manages the workspace. A demotion leaves that place, and the workspace row it keeps still
# admits them. Demoting that workspace row too leaves an organization member with no managed
# workspace, which refuses as well.
_REVOCATIONS = pytest.mark.parametrize(
    ("actor_organization_role", "revocation", "refused"),
    [
        ("admin", {"role": "member"}, False),
        ("admin", {"status": "suspended"}, True),
        # Managing through the workspace role alone: demoted there, the actor is refused.
        ("member", None, True),
    ],
    ids=["demoted-to-member", "suspended", "workspace-role-revoked"],
)


async def _end_the_actor(
    db: AsyncSession,
    organization_id: uuid.UUID,
    actor_membership_id: uuid.UUID,
    revocation: dict[str, str],
) -> None:
    """Take the actor's management away by demoting them or by suspending them. Staged, not committed.

    A suspension ends their place in the organization and leaves their workspace rows active, which
    is where a read of the workspace role alone would still admit them.
    """
    membership = await OrganizationMemberRepository(db).get_by_id_and_organization(
        actor_membership_id, organization_id, refresh=True
    )
    assert membership is not None
    await OrganizationMemberRepository(db).update_membership(membership, revocation)
    # What the real path tells the other domains, which leaves the workspace rows themselves alone.
    listener = membership_writes(db)["membership_listener"]
    await listener.organization_member_changed(
        membership, await WorkspaceRepository(db).get_ids_by_organization(organization_id)
    )


@_REVOCATIONS
async def test_a_workspace_member_add_is_refused_once_its_actor_stops_managing_before_the_lock(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    actor_organization_role: OrganizationMemberRole,
    revocation: dict[str, str] | None,
    refused: bool,
) -> None:
    """An actor who lost the role their add rested on must be refused, while a demoted admin still manages."""
    organization, owner = await _seed_owner(async_db)
    users = UserRepository(async_db)
    actor = await users.create_local_identity(full_name="Actor", active_organization_id=organization.id)
    joiner = await users.create_local_identity(full_name="Joiner", active_organization_id=organization.id)
    actor_id, joiner_id = actor.id, joiner.id
    actor_membership_id = (
        await OrganizationMemberRepository(async_db).create_membership(
            organization_id=organization.id, user_id=actor_id, role=actor_organization_role
        )
    ).id
    await OrganizationMemberRepository(async_db).create_membership(
        organization_id=organization.id, user_id=joiner_id, role="member"
    )
    await async_db.commit()
    service = WorkspaceService(async_db, **membership_writes(async_db))
    workspace = await service.create_workspace(user=owner, workspace_create=WorkspaceCreate(name="Research"))
    await service.add_member(user=owner, workspace_id=workspace.id, user_id=actor_id, role="admin")
    workspace_id = workspace.id
    actor_read, resume = asyncio.Event(), asyncio.Event()
    original_lock = WorkspaceRepository.lock

    async def add(db: AsyncSession) -> None:
        user = await UserRepository(db).get(actor_id)
        assert user is not None
        await WorkspaceService(db, **membership_writes(db)).add_member(
            user=user, workspace_id=workspace_id, user_id=joiner_id, role="owner"
        )

    async with sessions() as delayed:

        async def hold_before_lock(repository: WorkspaceRepository, workspace_id: uuid.UUID) -> None:
            if repository.db is delayed:
                actor_read.set()
                async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                    await resume.wait()
            await original_lock(repository, workspace_id)

        monkeypatch.setattr(WorkspaceRepository, "lock", hold_before_lock)
        pending = asyncio.create_task(add(delayed))
        try:
            async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                await actor_read.wait()
            async with sessions() as demoter:
                if revocation is None:
                    # Taken away at the workspace instead: the actor manages through that role alone.
                    demoters = WorkspaceMemberRepository(demoter)
                    acting = await demoters.get_by_workspace_and_user(workspace_id, actor_id)
                    assert acting is not None
                    await demoters.update(acting, WorkspaceMemberUpdate(role="member"))
                else:
                    await _end_the_actor(demoter, organization.id, actor_membership_id, revocation)
                await demoter.commit()
            resume.set()
            if refused:
                with pytest.raises(NotAuthorizedError):
                    await pending
            else:
                await pending
        finally:
            # Reached unfinished only when the body raised, and that failure is the one to report.
            resume.set()
            if not pending.done():
                pending.cancel()
                with contextlib.suppress(BaseException):
                    await pending

    async_db.expire_all()
    granted = await WorkspaceMemberRepository(async_db).get_by_workspace_and_user(workspace_id, joiner_id)
    if refused:
        assert granted is None
    else:
        assert granted is not None and granted.role == "owner"


@_REVOCATIONS
async def test_a_workspace_member_role_change_is_refused_once_its_actor_stops_managing_before_the_lock(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    actor_organization_role: OrganizationMemberRole,
    revocation: dict[str, str] | None,
    refused: bool,
) -> None:
    """An actor who lost the role their change rested on must be refused, while a demoted admin may still make it."""
    organization, owner = await _seed_owner(async_db)
    users = UserRepository(async_db)
    actor = await users.create_local_identity(full_name="Actor", active_organization_id=organization.id)
    target = await users.create_local_identity(full_name="Target", active_organization_id=organization.id)
    actor_id, target_id = actor.id, target.id
    actor_membership_id = (
        await OrganizationMemberRepository(async_db).create_membership(
            organization_id=organization.id, user_id=actor_id, role=actor_organization_role
        )
    ).id
    await OrganizationMemberRepository(async_db).create_membership(
        organization_id=organization.id, user_id=target_id, role="member"
    )
    await async_db.commit()
    service = WorkspaceService(async_db, **membership_writes(async_db))
    workspace = await service.create_workspace(user=owner, workspace_create=WorkspaceCreate(name="Research"))
    await service.add_member(user=owner, workspace_id=workspace.id, user_id=actor_id, role="admin")
    await service.add_member(user=owner, workspace_id=workspace.id, user_id=target_id, role="member")
    workspace_id = workspace.id
    actor_read, resume = asyncio.Event(), asyncio.Event()
    original_lock = WorkspaceRepository.lock

    async def change_role(db: AsyncSession) -> None:
        user = await UserRepository(db).get(actor_id)
        assert user is not None
        await WorkspaceService(db, **membership_writes(db)).update_member_role(
            user=user, workspace_id=workspace_id, user_id=target_id, role="owner"
        )

    async with sessions() as delayed:

        async def hold_before_lock(repository: WorkspaceRepository, workspace_id: uuid.UUID) -> None:
            if repository.db is delayed:
                actor_read.set()
                async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                    await resume.wait()
            await original_lock(repository, workspace_id)

        monkeypatch.setattr(WorkspaceRepository, "lock", hold_before_lock)
        pending = asyncio.create_task(change_role(delayed))
        try:
            async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                await actor_read.wait()
            async with sessions() as demoter:
                if revocation is None:
                    # Taken away at the workspace instead: the actor manages through that role alone.
                    demoters = WorkspaceMemberRepository(demoter)
                    acting = await demoters.get_by_workspace_and_user(workspace_id, actor_id)
                    assert acting is not None
                    await demoters.update(acting, WorkspaceMemberUpdate(role="member"))
                else:
                    await _end_the_actor(demoter, organization.id, actor_membership_id, revocation)
                await demoter.commit()
            resume.set()
            if refused:
                with pytest.raises(NotAuthorizedError):
                    await pending
            else:
                await pending
        finally:
            # Reached unfinished only when the body raised, and that failure is the one to report.
            resume.set()
            if not pending.done():
                pending.cancel()
                with contextlib.suppress(BaseException):
                    await pending

    async_db.expire_all()
    changed = await WorkspaceMemberRepository(async_db).get_by_workspace_and_user(workspace_id, target_id)
    assert changed is not None and changed.role == ("member" if refused else "owner")


@_REVOCATIONS
async def test_a_workspace_member_removal_is_refused_once_its_actor_stops_managing_before_the_lock(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    actor_organization_role: OrganizationMemberRole,
    revocation: dict[str, str] | None,
    refused: bool,
) -> None:
    """An actor who lost the role their removal rested on must be refused, while a demoted admin may still make it."""
    organization, owner = await _seed_owner(async_db)
    users = UserRepository(async_db)
    actor = await users.create_local_identity(full_name="Actor", active_organization_id=organization.id)
    target = await users.create_local_identity(full_name="Target", active_organization_id=organization.id)
    actor_id, target_id = actor.id, target.id
    actor_membership_id = (
        await OrganizationMemberRepository(async_db).create_membership(
            organization_id=organization.id, user_id=actor_id, role=actor_organization_role
        )
    ).id
    await OrganizationMemberRepository(async_db).create_membership(
        organization_id=organization.id, user_id=target_id, role="member"
    )
    await async_db.commit()
    service = WorkspaceService(async_db, **membership_writes(async_db))
    workspace = await service.create_workspace(user=owner, workspace_create=WorkspaceCreate(name="Research"))
    await service.add_member(user=owner, workspace_id=workspace.id, user_id=actor_id, role="admin")
    await service.add_member(user=owner, workspace_id=workspace.id, user_id=target_id, role="member")
    workspace_id = workspace.id
    actor_read, resume = asyncio.Event(), asyncio.Event()
    original_lock = WorkspaceRepository.lock

    async def remove(db: AsyncSession) -> None:
        user = await UserRepository(db).get(actor_id)
        assert user is not None
        await WorkspaceService(db, **membership_writes(db)).remove_member(
            user=user, workspace_id=workspace_id, user_id=target_id
        )

    async with sessions() as delayed:

        async def hold_before_lock(repository: WorkspaceRepository, workspace_id: uuid.UUID) -> None:
            if repository.db is delayed:
                actor_read.set()
                async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                    await resume.wait()
            await original_lock(repository, workspace_id)

        monkeypatch.setattr(WorkspaceRepository, "lock", hold_before_lock)
        pending = asyncio.create_task(remove(delayed))
        try:
            async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                await actor_read.wait()
            async with sessions() as demoter:
                if revocation is None:
                    # Taken away at the workspace instead: the actor manages through that role alone.
                    demoters = WorkspaceMemberRepository(demoter)
                    acting = await demoters.get_by_workspace_and_user(workspace_id, actor_id)
                    assert acting is not None
                    await demoters.update(acting, WorkspaceMemberUpdate(role="member"))
                else:
                    await _end_the_actor(demoter, organization.id, actor_membership_id, revocation)
                await demoter.commit()
            resume.set()
            if refused:
                with pytest.raises(NotAuthorizedError):
                    await pending
            else:
                await pending
        finally:
            # Reached unfinished only when the body raised, and that failure is the one to report.
            resume.set()
            if not pending.done():
                pending.cancel()
                with contextlib.suppress(BaseException):
                    await pending

    async_db.expire_all()
    kept = await WorkspaceMemberRepository(async_db).get_by_workspace_and_user(workspace_id, target_id)
    assert (kept is not None) is refused


class _PausingListener:
    """Delegates to the real listener, then holds the delete open until the racing writer settles.

    The orphan only appears when that writer commits between the delete's ceiling
    sweep and the row delete, so that interleaving is pinned rather than raced for.
    """

    def __init__(self, inner: MembershipListener, let_the_writer_run: Callable[[], Awaitable[None]]) -> None:
        self._inner = inner
        self._let_the_writer_run = let_the_writer_run

    async def member_joined(self, member: WorkspaceMember) -> None:
        await self._inner.member_joined(member)

    async def member_removed(self, member: WorkspaceMember) -> None:
        await self._inner.member_removed(member)

    async def member_role_changed(self, member: WorkspaceMember) -> None:
        await self._inner.member_role_changed(member)

    async def organization_member_changed(
        self, membership: OrganizationMember, workspace_ids: Sequence[uuid.UUID]
    ) -> None:
        await self._inner.organization_member_changed(membership, workspace_ids)

    async def workspace_deleted(self, workspace_id: uuid.UUID, member_ids: Sequence[uuid.UUID]) -> None:
        await self._inner.workspace_deleted(workspace_id, member_ids)
        await self._let_the_writer_run()

    async def member_lost_workspaces(self, user_id: uuid.UUID, workspace_ids: Sequence[uuid.UUID]) -> None:
        await self._inner.member_lost_workspaces(user_id, workspace_ids)

    async def account_deleted(self, member_ids: Sequence[uuid.UUID]) -> None:
        await self._inner.account_deleted(member_ids)


def _pausing(session: AsyncSession, let_the_writer_run: Callable[[], Awaitable[None]]) -> MembershipWrites:
    """The real Unit of Work and budget listener for ``session``, with the listener paused after a sweep."""
    writes = membership_writes(session)
    return {
        "uow": writes["uow"],
        "membership_listener": _PausingListener(writes["membership_listener"], let_the_writer_run),
    }


async def test_a_join_during_a_workspace_delete_leaves_no_orphaned_ceiling(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ceiling must not outlive the membership it caps.

    ``scoped_budgets.scope_id`` is not a foreign key, so nothing cascades an
    orphan away, it holds a RESTRICT reference that refuses its budget's
    deletion, and no page lists it.
    """
    organization, owner = await _seed_owner(async_db)
    service = WorkspaceService(async_db, **membership_writes(async_db))
    target = await service.create_workspace(user=owner, workspace_create=WorkspaceCreate(name="Target"))
    await service.create_workspace(user=owner, workspace_create=WorkspaceCreate(name="Survivor"))
    joiner = await create_member(async_db, organization, role="member", full_name="Joiner")
    await budget_service(async_db).create_member_policy(
        user=owner,
        workspace_id=target.id,
        request=WorkspaceMemberBudgetPolicyCreate(budget_id=await create_budget(async_db, max_budget=10.0)),
    )
    await async_db.commit()

    # A positive control: the final assertion is a negative, and would pass on nothing at all.
    materialized = (
        (await async_db.execute(select(ScopedBudget).where(ScopedBudget.scope_type == "workspace_member")))
        .scalars()
        .all()
    )
    assert len(materialized) == 1, "the default must have given the owner a ceiling before the delete"

    swept = asyncio.Event()
    at_lock = asyncio.Event()

    async def join() -> object:
        await swept.wait()
        async with sessions() as session:
            actor = await UserRepository(session).get(owner.id)
            assert actor is not None
            adder = WorkspaceService(session, **membership_writes(session))
            take_lock = adder.workspaces.lock

            async def signal_then_lock(workspace_id: uuid.UUID) -> None:
                at_lock.set()
                await take_lock(workspace_id)

            monkeypatch.setattr(adder.workspaces, "lock", signal_then_lock)
            try:
                return await adder.add_member(user=actor, workspace_id=target.id, user_id=joiner.id)
            except Exception as exc:  # noqa: BLE001 - the outcome is the assertion
                return exc

    joining = asyncio.create_task(join())

    async def let_the_join_run() -> None:
        swept.set()
        # The window opens only once the join is at the lock, so its setup time cannot use it up.
        await asyncio.wait_for(at_lock.wait(), timeout=_CHECKPOINT_TIMEOUT)
        await asyncio.wait({joining}, timeout=_WRITER_WINDOW)

    async with sessions() as session:
        actor = await UserRepository(session).get(owner.id)
        assert actor is not None
        deleter = WorkspaceService(
            session,
            **_pausing(session, let_the_join_run),
        )
        await deleter.delete_workspace(user=actor, workspace_id=target.id)
    await joining

    ceilings = (
        (await async_db.execute(select(ScopedBudget).where(ScopedBudget.scope_type == "workspace_member")))
        .scalars()
        .all()
    )
    memberships = {
        str(member_id) for member_id in (await async_db.execute(select(col(WorkspaceMember.id)))).scalars().all()
    }
    assert [ceiling.scope_id for ceiling in ceilings if ceiling.scope_id not in memberships] == []


def _budget_service(db: AsyncSession, organizations: OrganizationService | None = None) -> BudgetService:
    uow = UnitOfWork(db)
    organizations = organizations or OrganizationService(db, membership_listener=None)
    return BudgetService(
        uow,
        BudgetRepositories.on(uow),
        organizations,
        get_api_key_service(uow),
        WorkspaceAccess(db, organizations),
        users=get_user_access(uow),
    )


class _RaceOutcome(NamedTuple):
    """What the producer returned, and whether it was still running when the delete's window closed."""

    produced: object
    contended: bool


async def _race_a_workspace_delete(
    *,
    owner: User,
    workspace_id: uuid.UUID,
    sessions: async_sessionmaker[AsyncSession],
    produce: Callable[[AsyncSession, asyncio.Event], Awaitable[object]],
) -> _RaceOutcome:
    """Delete the workspace while ``produce`` runs on a session of its own.

    The delete pauses after its ceiling sweep, which is the window an orphan needs.
    ``produce`` sets the event it is passed immediately before the call under test, so the
    pause covers that call alone and not the setup around it.
    ``contended`` is false when the producer finished inside the pause, which is what a
    producer that takes no lock does.
    """
    swept = asyncio.Event()
    at_checkpoint = asyncio.Event()
    finished_early = False

    async def race() -> object:
        await swept.wait()
        async with sessions() as session:
            # The first statement pays the connection cost, which must not come out of the window.
            await session.execute(select(1))
            try:
                return await produce(session, at_checkpoint)
            except Exception as exc:  # noqa: BLE001 - the outcome is the assertion
                return exc

    racing = asyncio.create_task(race())

    async def let_the_producer_run() -> None:
        nonlocal finished_early
        swept.set()
        await asyncio.wait_for(at_checkpoint.wait(), timeout=_CHECKPOINT_TIMEOUT)
        done, _ = await asyncio.wait({racing}, timeout=_WRITER_WINDOW)
        finished_early = bool(done)

    try:
        async with sessions() as session:
            actor = await UserRepository(session).get(owner.id)
            assert actor is not None
            deleter = WorkspaceService(
                session,
                **_pausing(session, let_the_producer_run),
            )
            await deleter.delete_workspace(user=actor, workspace_id=workspace_id)
    finally:
        # Awaited even when the delete raised, so a real failure is not buried under a
        # task whose exception was never retrieved.
        produced = await racing
    return _RaceOutcome(produced=produced, contended=not finished_early)


async def _seed_a_workspace_to_delete(db: AsyncSession) -> tuple[User, WorkspacePublic, WorkspaceMember]:
    """An owner, the workspace a test deletes, a second one so the delete is allowed, and the owner's membership."""
    _, owner = await _seed_owner(db)
    workspaces = WorkspaceService(db, **membership_writes(db))
    target = await workspaces.create_workspace(user=owner, workspace_create=WorkspaceCreate(name="Target"))
    await workspaces.create_workspace(user=owner, workspace_create=WorkspaceCreate(name="Survivor"))
    membership = await WorkspaceMemberRepository(db).get_by_workspace_and_user(target.id, owner.id)
    assert membership is not None
    return owner, target, membership


@pytest.mark.parametrize("scope_type", [SCOPE_WORKSPACE, SCOPE_WORKSPACE_MEMBER])
async def test_an_organization_ceiling_created_during_a_workspace_delete_leaves_no_orphan(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    scope_type: ScopeType,
) -> None:
    """A ceiling must not outlive the workspace or membership it caps.

    Creating one checks the scope exists and then inserts, so a deletion committing
    between the two leaves a ceiling that nothing sweeps and no page lists.
    """
    owner, target, membership = await _seed_a_workspace_to_delete(async_db)
    budget = await _budget_service(async_db).create_organization_budget(
        user=owner,
        request=OrganizationBudgetCreate(name="Cap", max_budget=10.0),
    )
    await async_db.commit()

    scope_id = str(target.id if scope_type == SCOPE_WORKSPACE else membership.id)

    async def create(session: AsyncSession, ready: asyncio.Event) -> object:
        actor = await UserRepository(session).get(owner.id)
        assert actor is not None
        creator = _budget_service(session)
        ready.set()
        return await creator.create_organization_ceiling(
            user=actor,
            request=OrganizationScopedBudgetCreate(
                scope_type=scope_type,
                scope_id=scope_id,
                budget_id=budget.budget_id,
            ),
        )

    race = await _race_a_workspace_delete(
        owner=owner,
        workspace_id=target.id,
        sessions=sessions,
        produce=create,
    )

    gone = {str(target.id), str(membership.id)}
    ceilings = (await async_db.execute(select(ScopedBudget))).scalars().all()
    assert [ceiling.scope_id for ceiling in ceilings if ceiling.scope_id in gone] == []
    # The negative above would pass on a create that never contended. These say it did.
    assert race.contended
    assert isinstance(race.produced, OrganizationScopeNotFoundError)


@pytest.mark.parametrize("scope_type", [SCOPE_WORKSPACE, SCOPE_WORKSPACE_MEMBER])
async def test_a_deployment_ceiling_created_during_a_workspace_delete_leaves_no_orphan(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    scope_type: ScopeType,
) -> None:
    """A ceiling created through the operator's route must not outlive its scope either.

    The route hands the write to the service, which takes the workspace lock before it
    checks the scope and inserts. Called directly here, so the refusal arrives as the
    domain error the HTTP layer turns into a 404.
    """
    owner, target, membership = await _seed_a_workspace_to_delete(async_db)
    budget_id = await create_budget(async_db, max_budget=10.0)
    await async_db.commit()

    scope_id = str(target.id if scope_type == SCOPE_WORKSPACE else membership.id)

    async def create(session: AsyncSession, ready: asyncio.Event) -> object:
        ready.set()
        return await create_scoped_budget(
            CreateScopedBudgetRequest(scope_type=scope_type, scope_id=scope_id, budget_id=budget_id),
            target.organization_id,
            _budget_service(session),
        )

    race = await _race_a_workspace_delete(
        owner=owner,
        workspace_id=target.id,
        sessions=sessions,
        produce=create,
    )

    gone = {str(target.id), str(membership.id)}
    ceilings = (await async_db.execute(select(ScopedBudget))).scalars().all()
    assert [ceiling.scope_id for ceiling in ceilings if ceiling.scope_id in gone] == []
    # The negative above would pass on a create that never contended. These say it did.
    assert race.contended
    assert isinstance(race.produced, OrganizationScopeNotFoundError)


async def test_a_workspace_delete_sweeps_a_ceiling_that_won_the_lock(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The other order the lock allows: the create wins it, and the delete sweeps what it left.

    That only holds while the delete takes the lock before it reads the memberships it
    sweeps. Reverse those two and this is the ordering that strands a ceiling.
    """
    owner, target, _ = await _seed_a_workspace_to_delete(async_db)
    budget = await _budget_service(async_db).create_organization_budget(
        user=owner,
        request=OrganizationBudgetCreate(name="Cap", max_budget=10.0),
    )
    await async_db.commit()

    holding = asyncio.Event()
    may_finish = asyncio.Event()

    async def create() -> object:
        async with sessions() as session:
            actor = await UserRepository(session).get(owner.id)
            assert actor is not None
            organizations = OrganizationService(session, membership_listener=None)
            creator = _budget_service(session, organizations)
            take_lock = organizations.lock_workspace

            async def hold_then_continue(workspace_id: uuid.UUID) -> None:
                await take_lock(workspace_id)
                holding.set()
                await may_finish.wait()

            monkeypatch.setattr(organizations, "lock_workspace", hold_then_continue)
            return await creator.create_organization_ceiling(
                user=actor,
                request=OrganizationScopedBudgetCreate(
                    scope_type=SCOPE_WORKSPACE,
                    scope_id=str(target.id),
                    budget_id=budget.budget_id,
                ),
            )

    creating = asyncio.create_task(create())
    await asyncio.wait_for(holding.wait(), timeout=_CHECKPOINT_TIMEOUT)

    async def delete() -> None:
        async with sessions() as session:
            actor = await UserRepository(session).get(owner.id)
            assert actor is not None
            deleter = WorkspaceService(session, **membership_writes(session))
            await deleter.delete_workspace(user=actor, workspace_id=target.id)

    deleting = asyncio.create_task(delete())
    try:
        blocked, _ = await asyncio.wait({deleting}, timeout=_WRITER_WINDOW)
        assert not blocked, "the delete must wait on the lock the create holds"
        may_finish.set()
        created = await creating
        await deleting
    finally:
        may_finish.set()

    assert isinstance(created, OrganizationScopedBudgetPublic)
    ceilings = (await async_db.execute(select(ScopedBudget))).scalars().all()
    assert [ceiling.scope_id for ceiling in ceilings if ceiling.scope_id == str(target.id)] == []


async def test_concurrent_invites_to_a_suspended_membership_produce_one_pending_invitation(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """A suspended membership has no unique index to lose to either.

    `organization_member_id` on `Invitation` carries no uniqueness (a
    membership can be invited, revoked, and re-invited more than once over its
    life), so nothing catches two concurrent invites to the same suspended
    membership as an `IntegrityError`. Without locking the organization before
    the status check that decides create/revive/refuse, both racers can read
    "suspended", both revive it, and both mint their own live pending
    invitation for the one membership.
    """
    organization, owner = await _seed_owner(async_db)
    invitee = await _seed_member(async_db, organization, email="grace@example.com", status="suspended")
    config = GatewayConfig()

    async def attempt(session: AsyncSession) -> object:
        user = await UserRepository(session).get(owner.id)
        assert user is not None
        return await OrganizationService(
            session, **membership_writes(session)
        ).invite_active_organization_member_for_user(
            user=user,
            request=InviteOrganizationMemberRequest(email="grace@example.com"),
            config=config,
            mail_limit=NO_MAIL_LIMIT,
            blocked_addresses=NO_BLOCKED_ADDRESSES,
        )

    outcomes = await _race(sessions, attempt)

    invited = [outcome for outcome in outcomes if not isinstance(outcome, Exception)]
    # Whichever racer wins the lock leaves the membership `invited` with a
    # fresh, unexpired invitation, so every loser re-reads that and raises
    # InvitationAlreadyPendingError, not OrganizationMemberAlreadyExistsError
    # (that one is for an *active* membership, which none of the racers here
    # ever produce: the starting status is `suspended`).
    conflicts = [outcome for outcome in outcomes if isinstance(outcome, InvitationAlreadyPendingError)]
    assert len(invited) == 1
    assert len(conflicts) == _RACERS - 1

    membership = await OrganizationMemberRepository(async_db).get_by_organization_and_user(organization.id, invitee.id)
    assert membership is not None
    pending = await InvitationRepository(async_db).get_pending_by_organization_members([membership.id])
    assert len(pending) == 1


async def test_organizations_inviting_one_new_address_at_once_all_succeed(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """Each invite creates the address's identity if it is missing; the losers find the winner's."""
    owners = [owner.id for _, owner in [await _seed_owner(async_db) for _ in range(_RACERS)]]

    async def invite(owner_id: uuid.UUID) -> object:
        async with sessions() as session:
            try:
                owner = await UserRepository(session).get(owner_id)
                assert owner is not None
                return await OrganizationService(
                    session, **membership_writes(session)
                ).invite_active_organization_member_for_user(
                    user=owner,
                    request=InviteOrganizationMemberRequest(email="nova@example.com"),
                    config=GatewayConfig(),
                    mail_limit=NO_MAIL_LIMIT,
                    blocked_addresses=NO_BLOCKED_ADDRESSES,
                )
            except Exception as exc:  # noqa: BLE001 - the outcome is the assertion
                return exc

    outcomes = await asyncio.gather(*(invite(owner_id) for owner_id in owners))

    assert [outcome for outcome in outcomes if isinstance(outcome, Exception)] == []
    assert len(await _identities_with_email(async_db, "nova@example.com")) == 1


async def test_concurrent_accepts_of_one_invitation_produce_one_active_membership(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """accept_invitation's pending check is check-then-act too, with a worse failure mode.

    Without locking before the re-check, two concurrent accepts of the same
    token both see `pending`, both flip the membership, and both reach
    `_apply_workspace_assignments`, whose existing-then-create shape lets the
    second racer's insert violate `uq_workspace_member_workspace_user` as an
    uncaught `IntegrityError` on a public, unauthenticated endpoint, rather
    than the mapped `InvitationAlreadyUsedError` every other double-use path
    already answers with.
    """
    organization, owner = await _seed_owner(async_db)
    owner_row = await UserRepository(async_db).get(owner.id)
    assert owner_row is not None
    service = WorkspaceService(async_db, **membership_writes(async_db))
    workspace = await service.create_workspace(
        user=owner_row,
        workspace_create=WorkspaceCreate(name="Research"),
    )
    config = GatewayConfig(mail_transport="none")
    invited = await OrganizationService(
        async_db, **membership_writes(async_db)
    ).invite_active_organization_member_for_user(
        user=owner_row,
        request=InviteOrganizationMemberRequest(
            email="hank@example.com",
            workspace_assignments=[WorkspaceAssignmentRequest(workspace_id=workspace.id, role="viewer")],
        ),
        config=config,
        mail_limit=NO_MAIL_LIMIT,
        blocked_addresses=NO_BLOCKED_ADDRESSES,
    )
    assert invited.accept_link is not None
    token = invited.accept_link.split("token=")[1]

    async def attempt(session: AsyncSession) -> object:
        return await OrganizationService(session, **membership_writes(session)).accept_invitation(
            token,
            claims=NO_TERMS,
            blocked_addresses=NO_BLOCKED_ADDRESSES,
        )

    outcomes = await _race(sessions, attempt)

    accepted = [outcome for outcome in outcomes if not isinstance(outcome, Exception)]
    already_used = [outcome for outcome in outcomes if isinstance(outcome, InvitationAlreadyUsedError)]
    assert len(accepted) == 1
    assert len(already_used) == _RACERS - 1

    # async_db's own invite call above left the membership row resident in this
    # session's identity map with status "invited"; with expire_on_commit=False,
    # a plain get() would return that unexpired cached instance rather than
    # querying the row the race committed through separate sessions.
    async_db.expire_all()
    membership = await OrganizationMemberRepository(async_db).get(invited.organization_member_id)
    assert membership is not None
    assert membership.status == "active"
    # Exactly one workspace_member row, not one per racer that reached
    # _apply_workspace_assignments before the lock closed this off.
    workspace_members = await WorkspaceMemberRepository(async_db).get_by_workspaces_and_user(
        {workspace.id: "viewer"}, membership.user_id
    )
    assert len(workspace_members) == 1


async def test_a_signup_racing_a_password_accept_never_overwrites_the_winner(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """Both paths set a first password on the same unclaimed identity; exactly one may.

    Each checks "no password yet" and then hashes, which takes long enough for
    the other to pass its own check meanwhile. Written as plain assignments, the
    later commit replaced the earlier password, and when the accept went first
    that left a verified address signing in with the signup caller's password.
    """
    _, owner = await _seed_owner(async_db)
    owner_row = await UserRepository(async_db).get(owner.id)
    assert owner_row is not None
    config = GatewayConfig(**MAIL_CONFIGURED, public_base_url="https://gw.example.com")  # type: ignore[arg-type]
    invited = await OrganizationService(
        async_db, **membership_writes(async_db)
    ).invite_active_organization_member_for_user(
        user=owner_row,
        request=InviteOrganizationMemberRequest(email="iris@example.com"),
        # No mail for the invite itself, so the link comes back to share.
        config=GatewayConfig(mail_transport="none"),
        mail_limit=NO_MAIL_LIMIT,
        blocked_addresses=NO_BLOCKED_ADDRESSES,
    )
    assert invited.accept_link is not None
    token = invited.accept_link.split("token=")[1]

    async def accept() -> object:
        async with sessions() as session:
            try:
                return await claim_writes(session)["organizations"].accept_invitation(
                    token, claims=NO_TERMS, blocked_addresses=NO_BLOCKED_ADDRESSES, password="accepted-password"
                )
            except Exception as exc:  # noqa: BLE001 - the outcome is the assertion
                return exc

    async def signup(index: int) -> object:
        async with sessions() as session:
            try:
                return await user_service.create_user_for_signup(
                    session,
                    config,
                    background_tasks=BackgroundTasks(),
                    blocked_addresses=NO_BLOCKED_ADDRESSES,
                    invites=NullSignupInviteAdapter(),
                    signup_addresses=NullSignupAddressAdapter(),
                    submission=user_service.SignupSubmission(
                        email="iris@example.com", password=f"signup-password-{index}"
                    ),
                    **claim_writes(session),
                )
            except Exception as exc:  # noqa: BLE001 - the outcome is the assertion
                return exc

    accepted, *signed_up = await asyncio.gather(accept(), *(signup(index) for index in range(_RACERS)))

    signup_winners = [index for index, outcome in enumerate(signed_up) if isinstance(outcome, User)]
    assert all(outcome is None or isinstance(outcome, User) for outcome in signed_up), signed_up
    async_db.expire_all()
    membership = await OrganizationMemberRepository(async_db).get(invited.organization_member_id)
    assert membership is not None
    row = await UserRepository(async_db).get(membership.user_id)
    assert row is not None and row.hashed_password is not None
    if isinstance(accepted, InvitationPasswordNotAcceptedError):
        # A signup got there first: one of them holds the password, and the
        # address is still waiting on its verification link.
        assert len(signup_winners) == 1
        assert row.email_verified_at is None
        assert await verify_password_async(f"signup-password-{signup_winners[0]}", row.hashed_password)
        assert membership.status == "invited"
    else:
        assert not isinstance(accepted, Exception), accepted
        assert signup_winners == []
        assert row.email_verified_at is not None
        assert await verify_password_async("accepted-password", row.hashed_password)
        assert membership.status == "active"


async def test_an_accept_claims_an_address_a_signup_is_still_hashing_for(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An accept that lands while a signup is still hashing claims the address first.

    A signup hashes before it opens the transaction that locks the identity, so an accept
    arriving mid-hash is not held off. The accept carries a link the mailbox received and the
    signup carries no proof of the address, so the accept is the right winner. Neither side
    deadlocks, because the slow work sits outside both transactions.
    """
    _, owner = await _seed_owner(async_db)
    owner_row = await UserRepository(async_db).get(owner.id)
    assert owner_row is not None
    invited = await OrganizationService(
        async_db, **membership_writes(async_db)
    ).invite_active_organization_member_for_user(
        user=owner_row,
        request=InviteOrganizationMemberRequest(email="iris@example.com"),
        config=GatewayConfig(mail_transport="none"),
        mail_limit=NO_MAIL_LIMIT,
        blocked_addresses=NO_BLOCKED_ADDRESSES,
    )
    assert invited.accept_link is not None
    token = invited.accept_link.split("token=")[1]

    hashing = asyncio.Event()
    may_finish = asyncio.Event()

    async def hold_then_hash(password: str) -> str:
        hashing.set()
        await may_finish.wait()
        return await hash_password_async(password)

    # Signup's own reference only, so the accept still hashes without waiting.
    monkeypatch.setattr(user_service, "hash_password_async", hold_then_hash)

    async def signup() -> object:
        async with sessions() as session:
            try:
                return await user_service.create_user_for_signup(
                    session,
                    GatewayConfig(**MAIL_CONFIGURED, public_base_url="https://gw.example.com"),  # type: ignore[arg-type]
                    background_tasks=BackgroundTasks(),
                    blocked_addresses=NO_BLOCKED_ADDRESSES,
                    invites=NullSignupInviteAdapter(),
                    signup_addresses=NullSignupAddressAdapter(),
                    submission=user_service.SignupSubmission(email="iris@example.com", password="signup-password"),
                    **claim_writes(session),
                )
            except Exception as exc:  # noqa: BLE001 - the outcome is the assertion
                return exc

    async def accept() -> object:
        async with sessions() as session:
            try:
                return await claim_writes(session)["organizations"].accept_invitation(
                    token, claims=NO_TERMS, blocked_addresses=NO_BLOCKED_ADDRESSES, password="accepted-password"
                )
            except Exception as exc:  # noqa: BLE001 - the outcome is the assertion
                return exc

    signing_up = asyncio.create_task(signup())
    await asyncio.wait_for(hashing.wait(), timeout=_CHECKPOINT_TIMEOUT)
    accepting = asyncio.create_task(accept())
    try:
        # The accept hashes its own password before committing, which can outlast the window on a loaded runner.
        settled, _ = await asyncio.wait({accepting}, timeout=_CHECKPOINT_TIMEOUT)
        assert settled, "a signup that is only hashing must hold no lock the accept needs"
    finally:
        may_finish.set()
    signed_up, accepted = await signing_up, await accepting

    assert not isinstance(accepted, Exception), accepted
    assert signed_up is None, signed_up
    async_db.expire_all()
    membership = await OrganizationMemberRepository(async_db).get(invited.organization_member_id)
    assert membership is not None
    assert membership.status == "active"
    row = await UserRepository(async_db).get(membership.user_id)
    assert row is not None and row.hashed_password is not None
    assert row.email_verified_at is not None
    assert await verify_password_async("accepted-password", row.hashed_password)


async def test_accepting_hashes_the_password_before_it_locks_the_organization(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Accepting must not derive a key while it holds the organization's row lock.

    A key derivation is slow by design, and on SQLite that lock is the engine's one write lock, so a
    derivation under it stops every other writer in the deployment for the length of a derivation.
    """
    _, owner = await _seed_owner(async_db)
    owner_row = await UserRepository(async_db).get(owner.id)
    assert owner_row is not None
    invited = await OrganizationService(
        async_db, **membership_writes(async_db)
    ).invite_active_organization_member_for_user(
        user=owner_row,
        request=InviteOrganizationMemberRequest(email="iris@example.com"),
        config=GatewayConfig(mail_transport="none"),
        mail_limit=NO_MAIL_LIMIT,
        blocked_addresses=NO_BLOCKED_ADDRESSES,
    )
    assert invited.accept_link is not None
    token = invited.accept_link.split("token=")[1]

    order: list[str] = []
    take_the_lock = OrganizationRepository.lock

    async def record_the_hash(password: str) -> str:
        order.append("hash")
        return await hash_password_async(password)

    async def record_the_lock(self: OrganizationRepository, organization_id: uuid.UUID) -> None:
        order.append("lock")
        await take_the_lock(self, organization_id)

    # After the invite, which takes the same lock.
    monkeypatch.setattr(organization_service, "hash_password_async", record_the_hash)
    monkeypatch.setattr(OrganizationRepository, "lock", record_the_lock)

    async with sessions() as session:
        await claim_writes(session)["organizations"].accept_invitation(
            token, claims=NO_TERMS, blocked_addresses=NO_BLOCKED_ADDRESSES, password="accepted-password"
        )

    assert "hash" in order, f"accepting derived no key: {order}"
    assert "lock" in order, f"accepting took no organization lock: {order}"
    assert order.index("hash") < order.index("lock"), (
        f"the password was derived while the organization's lock was held: {order}"
    )


async def test_accepting_refuses_a_password_once_enforcement_commits_before_its_lock(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enforcement committed while the accept derives its key must still refuse the password.

    The accept resolves the organization before the derivation, and a session does not expire an
    instance another session committed over, so the decision has to read the switch under the lock.
    """
    organization, owner = await _seed_owner(async_db)
    organization_id = organization.id
    owner_row = await UserRepository(async_db).get(owner.id)
    assert owner_row is not None
    invited = await OrganizationService(
        async_db, **membership_writes(async_db)
    ).invite_active_organization_member_for_user(
        user=owner_row,
        request=InviteOrganizationMemberRequest(email="iris@example.com"),
        config=GatewayConfig(mail_transport="none"),
        mail_limit=NO_MAIL_LIMIT,
        blocked_addresses=NO_BLOCKED_ADDRESSES,
    )
    assert invited.accept_link is not None
    token = invited.accept_link.split("token=")[1]
    await async_db.commit()

    reached_the_lock, enforced = asyncio.Event(), asyncio.Event()
    take_the_lock = OrganizationRepository.lock

    async with sessions() as accepting:

        async def hold_before_the_lock(self: OrganizationRepository, organization_id: uuid.UUID) -> None:
            if self.db is accepting:
                reached_the_lock.set()
                async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                    await enforced.wait()
            await take_the_lock(self, organization_id)

        # After the invite, which takes the same lock.
        monkeypatch.setattr(OrganizationRepository, "lock", hold_before_the_lock)

        async def accept() -> object:
            try:
                return await claim_writes(accepting)["organizations"].accept_invitation(
                    token, claims=NO_TERMS, blocked_addresses=NO_BLOCKED_ADDRESSES, password="accepted-password"
                )
            except Exception as exc:  # noqa: BLE001 - the outcome is the assertion
                return exc

        pending = asyncio.create_task(accept())
        try:
            async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                await reached_the_lock.wait()
            async with sessions() as enforcer:
                # Written directly, because turning enforcement on through its own route needs a
                # connection this race does not.
                await enforcer.execute(
                    update(Organization).where(col(Organization.id) == organization_id).values(sso_required=True)
                )
                await enforcer.commit()
        finally:
            enforced.set()
        outcome = await pending

    assert isinstance(outcome, InvitationPasswordNotAcceptedError), outcome
    async_db.expire_all()
    membership = await OrganizationMemberRepository(async_db).get(invited.organization_member_id)
    assert membership is not None
    invitee = await UserRepository(async_db).get(membership.user_id)
    assert invitee is not None
    assert invitee.hashed_password is None


async def test_a_cancellation_waits_for_the_transaction_an_invitation_check_admitted(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """A cancellation after the check blocks until the checked write commits, rather than slipping between."""
    organization, owner = await _seed_owner(async_db)
    invitation = await OrganizationInvitationRepository(async_db).add(
        NewInvitation(
            created_at=datetime.now(UTC),
            email="juno@example.com",
            expires_at=datetime.now(UTC) + timedelta(days=7),
            invited_by_user_id=owner.id,
            next_send_at=None,
            organization_id=organization.id,
            role="member",
            token_hash=hash_token(generate_token()),
            workspace_assignments=[],
        )
    )
    assert invitation is not None
    await async_db.commit()

    async def cancel() -> None:
        async with sessions() as session:
            await OrganizationInvitationRepository(session).delete_in_organization(invitation.id, organization.id)
            await session.commit()

    async with sessions() as checking:
        reader = OrganizationService(checking, membership_listener=None)
        assert await reader.is_invited_anywhere("juno@example.com")
        cancellation = asyncio.create_task(cancel())
        done, _ = await asyncio.wait({cancellation}, timeout=_WRITER_WINDOW)
        assert not done
        await checking.commit()
    await cancellation

    async with sessions() as after:
        reader = OrganizationService(after, membership_listener=None)
        assert not await reader.is_invited_anywhere("juno@example.com")


async def test_a_claim_passes_over_an_invitation_another_writer_holds(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """Reading an invite and accepting one both take the invitation before the identity, and a claim the other way.

    So the claim passes over an invitation another writer holds rather than waiting behind it, and the
    two orders cannot close a cycle. Passing over the only live invitation refuses the claim.
    """
    organization, owner = await _seed_owner(async_db)
    invitee = await UserRepository(async_db).create_local_identity(
        full_name=None, active_organization_id=organization.id, email="juno@example.com"
    )
    invitation = await OrganizationInvitationRepository(async_db).add(
        NewInvitation(
            created_at=datetime.now(UTC),
            email="juno@example.com",
            expires_at=datetime.now(UTC) + timedelta(days=7),
            invited_by_user_id=owner.id,
            next_send_at=None,
            organization_id=organization.id,
            role="member",
            token_hash=hash_token(generate_token()),
            workspace_assignments=[],
        )
    )
    assert invitation is not None
    await async_db.commit()

    holds_the_invitation = asyncio.Event()
    holds_the_identity = asyncio.Event()

    async def invitation_then_identity() -> object:
        async with sessions() as session:
            try:
                assert await OrganizationInvitationRepository(session).lock_live_addressed_to(
                    "juno@example.com", now=datetime.now(UTC)
                )
                holds_the_invitation.set()
                await asyncio.wait_for(holds_the_identity.wait(), timeout=_WRITER_WINDOW * 10)
                await UserRepository(session).lock(invitee.id)
                await session.commit()
            except Exception as exc:  # noqa: BLE001 - the outcome is the assertion
                return exc
            return "committed"

    async def identity_then_invitation() -> object:
        async with sessions() as session:
            try:
                await asyncio.wait_for(holds_the_invitation.wait(), timeout=_WRITER_WINDOW * 10)
                await UserRepository(session).lock(invitee.id)
                holds_the_identity.set()
                answered = await OrganizationService(session, membership_listener=None).is_invited_anywhere(
                    "juno@example.com"
                )
                await session.commit()
            except Exception as exc:  # noqa: BLE001 - the outcome is the assertion
                return exc
            return answered

    first, second = await asyncio.gather(invitation_then_identity(), identity_then_invitation())

    assert first == "committed"
    assert second is False


async def test_concurrent_open_signups_of_one_address_register_one_identity(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One signup of an address registers it, and every concurrent loser is refused like any other."""
    _register_together(monkeypatch)
    derivations = 0

    async def counting_hash(password: str) -> str:
        nonlocal derivations
        derivations += 1
        return await hash_password_async(password)

    async def counting_absent_password_check(password: str) -> bool:
        nonlocal derivations
        derivations += 1
        return await verify_absent_password_async(password)

    monkeypatch.setattr(user_service, "hash_password_async", counting_hash)
    monkeypatch.setattr(user_service, "verify_absent_password_async", counting_absent_password_check)
    config = GatewayConfig(**MAIL_CONFIGURED, public_base_url="https://gw.example.com", open_signup=True)  # type: ignore[arg-type]
    organizations_before = await _organization_count(async_db)

    async def signup(session: AsyncSession) -> User | None:
        return await user_service.create_user_for_signup(
            session,
            config,
            background_tasks=BackgroundTasks(),
            blocked_addresses=NO_BLOCKED_ADDRESSES,
            invites=NullSignupInviteAdapter(),
            signup_addresses=NullSignupAddressAdapter(),
            submission=user_service.SignupSubmission(email="nova@example.com", password="signup-password"),
            **claim_writes(session),
        )

    outcomes = await _race(sessions, signup)

    registered = [outcome for outcome in outcomes if isinstance(outcome, User)]
    assert len(registered) == 1, outcomes
    assert all(outcome is None for outcome in outcomes if outcome is not registered[0]), outcomes
    assert [identity.id for identity in await _identities_with_email(async_db, "nova@example.com")] == [
        registered[0].id
    ]
    assert await _organization_count(async_db) == organizations_before + 1
    # Every racer pays one key derivation, winner and loser alike, so a refusal cannot be timed.
    assert derivations == _RACERS


async def test_concurrent_first_oauth_sign_ins_of_one_address_share_one_identity(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent first sign-ins of one address resolve to one identity.

    Every racer commits, so an organization a lost registration left behind would show in the count.
    """
    _register_together(monkeypatch)
    organizations_before = await _organization_count(async_db)

    async def sign_in(session: AsyncSession) -> uuid.UUID:
        resolution = await DeploymentIdentityProviderAdapter(
            UserRepository(session),
            OrganizationService(session, **membership_writes(session)),
            functools.partial(user_service.forget_unproven_access, session),
            open_signup=True,
        ).resolve(
            ProviderIdentity(
                provider="google",
                subject="nova-subject",
                email="nova@example.com",
                full_name=None,
                email_verified=EmailAssertion.VERIFIED,
            )
        )
        await session.commit()
        return resolution.identity.id

    outcomes = await _race(sessions, sign_in)

    identities = await _identities_with_email(async_db, "nova@example.com")
    assert len(identities) == 1
    assert outcomes == [identities[0].id] * _RACERS
    assert await _organization_count(async_db) == organizations_before + 1


async def _unwanted_identity(db: AsyncSession) -> uuid.UUID:
    """An address an organization once put on its roster and no longer wants: no membership anywhere."""
    organization, _ = await _seed_owner(db)
    identity = await UserRepository(db).create_local_identity(
        full_name=None, active_organization_id=organization.id, email="nova@example.com"
    )
    await db.commit()
    return identity.id


def _claim_together(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hold each claim's provisioning until every racer has decided to provision."""
    real = OrganizationService.provision_tenancy_for_claim
    all_decided = asyncio.Barrier(_RACERS)

    async def provision_after_all_decide(self: OrganizationService, identity: User, **claim: Any) -> bool:
        async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
            await all_decided.wait()
        return await real(self, identity, **claim)

    monkeypatch.setattr(OrganizationService, "provision_tenancy_for_claim", provision_after_all_decide)


async def test_concurrent_open_signup_claims_of_an_unwanted_identity_found_one_organization(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The losers roll back, so no organization is left behind without an owner who can sign in."""
    identity_id = await _unwanted_identity(async_db)
    _claim_together(monkeypatch)
    config = GatewayConfig(**MAIL_CONFIGURED, public_base_url="https://gw.example.com", open_signup=True)  # type: ignore[arg-type]
    organizations_before = await _organization_count(async_db)

    async def signup(session: AsyncSession) -> User | None:
        return await user_service.create_user_for_signup(
            session,
            config,
            background_tasks=BackgroundTasks(),
            blocked_addresses=NO_BLOCKED_ADDRESSES,
            invites=NullSignupInviteAdapter(),
            signup_addresses=NullSignupAddressAdapter(),
            submission=user_service.SignupSubmission(email="nova@example.com", password="signup-password"),
            **claim_writes(session),
        )

    outcomes = await _race(sessions, signup)

    claimed = [outcome for outcome in outcomes if isinstance(outcome, User)]
    assert [identity.id for identity in claimed] == [identity_id], outcomes
    assert all(outcome is None for outcome in outcomes if outcome is not claimed[0]), outcomes
    assert await _organization_count(async_db) == organizations_before + 1


async def test_concurrent_oauth_claims_of_an_unwanted_identity_found_one_organization(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """The first claim founds the organization; the others find its membership and found nothing.

    No barrier: each racer holds the account's row lock from its first read, so they queue there.
    """
    identity_id = await _unwanted_identity(async_db)
    organizations_before = await _organization_count(async_db)

    async def sign_in(session: AsyncSession) -> uuid.UUID:
        resolution = await DeploymentIdentityProviderAdapter(
            UserRepository(session),
            OrganizationService(session, **membership_writes(session)),
            functools.partial(user_service.forget_unproven_access, session),
            open_signup=True,
        ).resolve(
            ProviderIdentity(
                provider="google",
                subject="nova-subject",
                email="nova@example.com",
                full_name=None,
                email_verified=EmailAssertion.VERIFIED,
            )
        )
        await session.commit()
        return resolution.identity.id

    outcomes = await _race(sessions, sign_in)

    assert outcomes == [identity_id] * _RACERS
    assert await _organization_count(async_db) == organizations_before + 1


async def _claimable_member(db: AsyncSession) -> uuid.UUID:
    """An account an organization still wants, holding an address nobody has verified and no way in."""
    organization, _ = await _seed_owner(db)
    account = await UserRepository(db).create_local_identity(
        email="ada@example.com", full_name=None, active_organization_id=organization.id
    )
    await OrganizationMemberRepository(db).create_membership(
        organization_id=organization.id, user_id=account.id, role="member"
    )
    await db.commit()
    return account.id


async def test_a_provider_sign_in_refuses_a_password_that_lands_while_it_settles_a_tenancy(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rule is asked again on the account read after the tenancy is settled.

    Settling it commits wherever the caller holds no block of its own, which releases the account's
    row lock, so a first password can land before the sign-in reads the account again. Asked only
    once, the sign-in admitted the account on the row it read before that and then destroyed the
    password, reporting ``password_removed``.
    """
    account_id = await _claimable_member(async_db)

    async with sessions() as session:
        organizations = OrganizationService(session, **membership_writes(session))
        settle = organizations.provision_tenancy_for_claim

        async def settle_then_let_a_password_land(identity: User, **kwargs: object) -> bool:
            """Settle the tenancy, which commits, and set a first password in the window that opens."""
            settled = await settle(identity, **kwargs)  # type: ignore[arg-type]
            async with sessions() as other:
                holder = await UserRepository(other).get(account_id)
                assert holder is not None
                await set_password(
                    other,
                    holder,
                    new_password="a-first-password",  # noqa: S106 - the password under test
                    sso_enforcement=NO_SSO_ENFORCEMENT,
                    authority=AddressAuthority.SESSION,
                )
            return settled

        monkeypatch.setattr(organizations, "provision_tenancy_for_claim", settle_then_let_a_password_land)
        adapter = DeploymentIdentityProviderAdapter(
            UserRepository(session),
            organizations,
            functools.partial(user_service.forget_unproven_access, session),
            open_signup=False,
        )

        with pytest.raises(OAuthAccountSignsInAnotherWayError):
            await adapter.resolve(
                ProviderIdentity(
                    provider="google",
                    subject="ada-subject",
                    email="ada@example.com",
                    full_name=None,
                    email_verified=EmailAssertion.VERIFIED,
                )
            )

    async_db.expire_all()
    account = await UserRepository(async_db).get(account_id)
    assert account is not None
    assert account.hashed_password is not None
    assert account.oauth_provider is None


async def test_a_password_change_cannot_undo_a_recovery_it_proved_itself_against(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """The password a caller proves must be the one the account holds when the change is written.

    A session opened before a recovery can prove the password the recovery replaced. Proved against
    a copy read earlier, that change passed and its write landed after the recovery, so whoever held
    the old password took the account back.
    """
    account_id = await _claimable_member(async_db)
    async with sessions() as session:
        identity = await UserRepository(session).get(account_id)
        assert identity is not None
        await set_password(
            session,
            identity,
            new_password="the-first-password",  # noqa: S106 - the password under test
            sso_enforcement=NO_SSO_ENFORCEMENT,
            authority=AddressAuthority.SESSION,
        )

    async with sessions() as stale, sessions() as operator:
        # The copy a caller resolved before the recovery, holding the password it is about to prove.
        stale_copy = await UserRepository(stale).get(account_id)
        assert stale_copy is not None
        recovering = await UserRepository(operator).get(account_id)
        assert recovering is not None
        await set_password(
            operator,
            recovering,
            new_password="the-recovered-password",  # noqa: S106 - the password under test
            sso_enforcement=NO_SSO_ENFORCEMENT,
            authority=AddressAuthority.OPERATOR,
        )

        with pytest.raises(CurrentPasswordIncorrectError):
            await update_password(
                stale,
                stale_copy,
                current_password="the-first-password",  # noqa: S106 - the password under test
                new_password="the-attackers-password",  # noqa: S106 - the password under test
                sso_enforcement=NO_SSO_ENFORCEMENT,
            )

    async_db.expire_all()
    account = await UserRepository(async_db).get(account_id)
    assert account is not None
    assert await verify_password_async("the-recovered-password", account.hashed_password or "")


class _CommittingEnforcement:
    """An ``SsoEnforcement`` whose check commits, the way the real one's Unit of Work block does.

    `OIDCConnectionService.refuses_every_membership` opens a block on the caller's own session, which
    commits wherever no caller holds one, and a commit drops every row lock the transaction holds.
    ``NO_SSO_ENFORCEMENT`` refuses nothing and commits nothing, so it hides the window this models.
    """

    def __init__(self, session: AsyncSession, inside_the_window: Callable[[], Awaitable[None]]) -> None:
        self._session = session
        self._inside_the_window = inside_the_window

    async def refuses_every_membership(self, *, user: User) -> bool:
        del user
        await self._session.commit()
        await self._inside_the_window()
        return False

    async def blocks_membership(self, *, user: User, organization: Organization) -> bool:
        return await NO_SSO_ENFORCEMENT.blocks_membership(user=user, organization=organization)

    async def blocks_joining(
        self, *, organization_id: uuid.UUID, role: OrganizationMemberRole, user_id: uuid.UUID
    ) -> bool:
        return await NO_SSO_ENFORCEMENT.blocks_joining(organization_id=organization_id, role=role, user_id=user_id)

    async def revoke_refused_sessions(self, *, organization: Organization) -> None:
        await NO_SSO_ENFORCEMENT.revoke_refused_sessions(organization=organization)


async def test_a_password_change_refuses_a_recovery_that_landed_after_its_proof(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """The hash a caller proved must still be the one the row holds when the new one is written.

    The lock taken before the proof does not reach the write. The sign-in enforcement check commits,
    which drops that lock, and the new password is hashed after it, so a recovery can land between
    the proof and the write while nothing asks the proof again.
    """
    account_id = await _claimable_member(async_db)
    async with sessions() as seed:
        first = await UserRepository(seed).get(account_id)
        assert first is not None
        await set_password(
            seed,
            first,
            new_password="the-first-password",  # noqa: S106 - the password under test
            sso_enforcement=NO_SSO_ENFORCEMENT,
            authority=AddressAuthority.SESSION,
        )

    async def recover() -> None:
        """What a deployment operator's recovery commits, in the window the enforcement check opens."""
        async with sessions() as operator:
            recovering = await UserRepository(operator).get(account_id)
            assert recovering is not None
            await set_password(
                operator,
                recovering,
                new_password="the-recovered-password",  # noqa: S106 - the password under test
                sso_enforcement=NO_SSO_ENFORCEMENT,
                authority=AddressAuthority.OPERATOR,
            )

    async with sessions() as caller:
        copy = await UserRepository(caller).get(account_id)
        assert copy is not None

        with pytest.raises(CurrentPasswordIncorrectError):
            await update_password(
                caller,
                copy,
                current_password="the-first-password",  # noqa: S106 - the password under test
                new_password="the-attackers-password",  # noqa: S106 - the password under test
                sso_enforcement=_CommittingEnforcement(caller, recover),
            )

    async_db.expire_all()
    account = await UserRepository(async_db).get(account_id)
    assert account is not None
    assert await verify_password_async("the-recovered-password", account.hashed_password or "")


async def test_a_provider_sign_in_and_a_first_password_leave_one_kind_either_way_round(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """Whichever of the two commits first, the account comes out with one kind of credential.

    The sign-in refuses an account that holds a password and the password path refuses one that
    names a provider, so each order is caught by the other's door. The lock is what makes the
    second read see the first writer: the password path re-reads under it, and the sign-in holds it
    across its own checks.

    This drives the order the lock alone cannot settle. The sign-in commits inside the window the
    enforcement check opens, so the password path's own pre-lock read saw no provider, and only the
    read under the lock can refuse it.
    """
    account_id = await _claimable_member(async_db)

    async def sign_in() -> None:
        """A first provider sign-in, committed in the window the enforcement check opens."""
        async with sessions() as signing_in:
            await DeploymentIdentityProviderAdapter(
                UserRepository(signing_in),
                OrganizationService(signing_in, **membership_writes(signing_in)),
                functools.partial(user_service.forget_unproven_access, signing_in),
                open_signup=False,
            ).resolve(
                ProviderIdentity(
                    provider="google",
                    subject="ada-subject",
                    email="ada@example.com",
                    full_name=None,
                    email_verified=EmailAssertion.VERIFIED,
                )
            )
            await signing_in.commit()

    async with sessions() as caller:
        copy = await UserRepository(caller).get(account_id)
        assert copy is not None

        with pytest.raises(FirstPasswordNotAcceptedError):
            await set_password(
                caller,
                copy,
                new_password="a-first-password",  # noqa: S106 - the password under test
                sso_enforcement=_CommittingEnforcement(caller, sign_in),
                authority=AddressAuthority.SESSION,
            )

    async_db.expire_all()
    account = await UserRepository(async_db).get(account_id)
    assert account is not None
    assert account.oauth_provider == "google"
    assert account.hashed_password is None


async def test_a_first_password_decides_from_the_account_and_not_from_its_callers_copy(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """The password path decides from the row under its lock, not from the copy its caller resolved.

    A route resolves the account before calling, so anything that commits between that read and the
    lock is invisible to the copy. Re-reading under the lock is what stops a date already recorded
    being read as absent and stamped again.
    """
    account_id = await _claimable_member(async_db)
    verified_at = datetime.now(UTC) - timedelta(days=30)
    async with sessions() as holder, sessions() as writer:
        caller_copy = await UserRepository(writer).get(account_id)
        assert caller_copy is not None
        already_verified = await UserRepository(holder).get(account_id)
        assert already_verified is not None
        already_verified.email_verified_at = verified_at
        holder.add(already_verified)
        await holder.commit()

        await set_password(
            writer,
            caller_copy,
            new_password="a-first-password",  # noqa: S106 - the password under test
            sso_enforcement=NO_SSO_ENFORCEMENT,
            authority=AddressAuthority.SESSION,
        )

    async_db.expire_all()
    account = await UserRepository(async_db).get(account_id)
    assert account is not None
    assert account.hashed_password is not None
    assert account.email_verified_at == verified_at


async def test_a_lost_registration_whose_winner_cannot_be_read_is_unresolved(
    async_db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A registration that loses to an identity it then cannot find fails, and leaves no organization behind."""
    organization, _ = await _seed_owner(async_db)
    await UserRepository(async_db).create_local_identity(
        full_name=None,
        email="nova@example.com",
        active_organization_id=organization.id,
    )
    await async_db.commit()
    organizations_before = await _organization_count(async_db)

    async def find_nobody(self: UserRepository, email: str) -> User | None:
        return None

    monkeypatch.setattr(UserRepository, "get_by_email", find_nobody)

    with pytest.raises(SignupRegistrationUnresolvedError):
        await OrganizationService(async_db, **membership_writes(async_db)).provision_signup_tenancy(
            email="nova@example.com", full_name=None
        )
    assert await _organization_count(async_db) == organizations_before


async def test_concurrent_accept_and_revoke_of_one_invitation_produce_one_consistent_outcome(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """revoke_organization_member_invitation_for_user races accept_invitation too.

    Both are check-then-act on the same invitation's `pending` status, and
    until revoke's organization lock moved ahead of its own reads, this had a
    worse failure mode than the accept-vs-accept race above: revoke's read of
    the invitation and membership happened before it took any lock, so a
    revoke that started just ahead of a winning accept could sit on the lock
    call inside `_validate_membership_update`, wake up once that accept had
    fully committed, and then unconditionally overwrite the accept's
    `active`/`accepted` state with its own stale, pre-lock `suspended`/
    `cancelled` write. Both operations would report success, and the invitee
    who just accepted would silently lose the membership they were told they
    had.
    """
    organization, owner = await _seed_owner(async_db)
    owner_row = await UserRepository(async_db).get(owner.id)
    assert owner_row is not None
    invited = await OrganizationService(
        async_db, **membership_writes(async_db)
    ).invite_active_organization_member_for_user(
        user=owner_row,
        request=InviteOrganizationMemberRequest(email="ivy@example.com"),
        config=GatewayConfig(mail_transport="none"),
        mail_limit=NO_MAIL_LIMIT,
        blocked_addresses=NO_BLOCKED_ADDRESSES,
    )
    assert invited.accept_link is not None
    token = invited.accept_link.split("token=")[1]
    assert invited.invitation_id is not None

    async def accept(session: AsyncSession) -> object:
        return await OrganizationService(session, **membership_writes(session)).accept_invitation(
            token,
            claims=NO_TERMS,
            blocked_addresses=NO_BLOCKED_ADDRESSES,
        )

    async def revoke(session: AsyncSession) -> object:
        user = await UserRepository(session).get(owner.id)
        assert user is not None
        assert invited.invitation_id is not None
        await OrganizationService(session, **membership_writes(session)).revoke_organization_member_invitation_for_user(
            user=user,
            invitation_id=invited.invitation_id,
        )
        return None

    async def run_one(attempt: Callable[[AsyncSession], object]) -> object:
        async with sessions() as session:
            try:
                return await attempt(session)  # type: ignore[misc]
            except Exception as exc:  # noqa: BLE001 - the outcome is the assertion
                return exc

    outcomes = list(await asyncio.gather(*(run_one(attempt) for attempt in (accept, revoke))))

    # Exactly one side has to lose, and lose with the mapped error: accept and
    # revoke are different operations, but they are still racing the same
    # pending-to-something-else transition, so only one may win it. Each loses
    # in its own caller's words.
    losses = [
        outcome for outcome in outcomes if isinstance(outcome, InvitationAlreadyUsedError | InvitationClosedError)
    ]
    assert len(losses) == 1

    async_db.expire_all()
    invitation = await InvitationRepository(async_db).get(invited.invitation_id)
    membership = await OrganizationMemberRepository(async_db).get(invited.organization_member_id)
    assert invitation is not None
    assert membership is not None
    # The invitation and its paired membership have to agree on which
    # operation won, never a mix showing one operation's write and the other's
    # leftover state.
    assert (invitation.status, membership.status) in {
        ("accepted", "active"),
        ("cancelled", "suspended"),
    }


async def test_concurrent_verifications_of_one_token_verify_exactly_once(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """verify_email's token lookup is check-then-act too, same shape as accept_invitation.

    Without locking before the re-check, two concurrent verifications of the
    same token both read a live, unexpired hash (nothing has committed yet to
    see) and both proceed, so the loser's write silently re-runs the same
    columns the winner already cleared instead of raising the mapped
    ``VerificationTokenInvalidError`` every other double-use path answers with.
    """
    organization, _ = await _seed_owner(async_db)
    hashed_password = await hash_password_async("vera-password")
    users = UserRepository(async_db)
    identity = await users.create_local_identity(
        full_name="Vera", active_organization_id=organization.id, email="vera@example.com"
    )
    identity_id = identity.id
    token = generate_token()
    identity.hashed_password = hashed_password
    identity.email_verification_token_hash = hash_token(token)
    identity.email_verification_token_expires_at = datetime.now(UTC) + timedelta(hours=1)
    await async_db.commit()

    async def attempt(session: AsyncSession) -> object:
        return await user_service.verify_email(
            session,
            organizations=OrganizationService(session, **membership_writes(session)),
            token=token,
            password="vera-password",
            open_signup=True,
            blocked_addresses=NO_BLOCKED_ADDRESSES,
        )

    outcomes = await _race(sessions, attempt)

    verified = [outcome for outcome in outcomes if not isinstance(outcome, Exception)]
    invalid = [outcome for outcome in outcomes if isinstance(outcome, VerificationTokenInvalidError)]
    assert len(verified) == 1
    assert len(invalid) == _RACERS - 1

    async_db.expire_all()
    row = await users.get(identity_id)
    assert row is not None
    assert row.email_verified_at is not None
    assert row.email_verification_token_hash is None
    assert row.email_verification_token_expires_at is None


async def test_concurrent_resets_of_one_token_change_the_password_exactly_once(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """reset_password's token lookup races the same way, with a worse failure mode.

    Under READ COMMITTED, two concurrent resets of the same token both read a
    live, unexpired hash and both proceed, each hashing a different new
    password and each receiving success: the last write wins, and the caller
    who reset it first has no way to know their password did not stick.
    """
    organization, _ = await _seed_owner(async_db)
    users = UserRepository(async_db)
    identity = await users.create_local_identity(
        full_name="Rex", active_organization_id=organization.id, email="rex@example.com"
    )
    identity_id = identity.id
    await OrganizationMemberRepository(async_db).create_membership(
        organization_id=organization.id, user_id=identity_id, role="member"
    )
    token = generate_token()
    identity.password_reset_token_hash = hash_token(token)
    identity.password_reset_token_expires_at = datetime.now(UTC) + timedelta(hours=1)
    await async_db.commit()

    async def run_one(index: int) -> object:
        async with sessions() as session:
            try:
                await user_service.reset_password(
                    session,
                    GatewayConfig(open_signup=True),
                    organizations=claim_writes(session)["organizations"],
                    token=token,
                    new_password=f"racer-password-{index}",
                    blocked_addresses=NO_BLOCKED_ADDRESSES,
                    sso_enforcement=NO_SSO_ENFORCEMENT,
                )
                return index
            except Exception as exc:  # noqa: BLE001 - the outcome is the assertion
                return exc

    outcomes = list(await asyncio.gather(*(run_one(index) for index in range(_RACERS))))

    won = [outcome for outcome in outcomes if isinstance(outcome, int)]
    invalid = [outcome for outcome in outcomes if isinstance(outcome, ResetTokenInvalidError)]
    assert len(won) == 1
    assert len(invalid) == _RACERS - 1

    async_db.expire_all()
    row = await users.get(identity_id)
    assert row is not None
    assert row.password_reset_token_hash is None
    assert row.password_reset_token_expires_at is None
    assert row.hashed_password is not None
    assert await verify_password_async(f"racer-password-{won[0]}", row.hashed_password)


async def test_concurrent_first_issuance_leaves_one_setup_key(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """Every racer asking a fresh workspace for its setup key gets the same one.

    The guide's promise is one "Setup guide" key per manager, rotated in place,
    and on a first call there is no state row to lock, so the serialization point
    is the insert of that row rather than a pre-check. Minting the key before
    creating it (which is what this used to do) let each racer commit a key of
    its own, leaving a workspace with several live credentials nobody asked for
    and a state row naming whichever committed last.
    """
    organization, owner = await _seed_owner(async_db)
    workspace = await WorkspaceRepository(async_db).create_workspace(
        name="Engineering",
        organization_id=organization.id,
        created_by_user_id=owner.id,
    )
    await WorkspaceMemberRepository(async_db).create(
        workspace_id=workspace.id,
        user_id=owner.id,
        role="owner",
    )
    await async_db.commit()

    async def attempt(session: AsyncSession) -> object:
        user = await UserRepository(session).get(owner.id)
        assert user is not None
        return await WorkspaceActivationService(session, GatewayConfig(), KEY_FORMAT).issue_api_key(
            user=user,
            workspace_id=workspace.id,
        )

    workspace_id = workspace.id
    owner_id = owner.id
    outcomes = await _race(sessions, attempt)

    # Every racer, not merely one: a losing call has to come back with a key
    # rather than with the integrity error it hit on the way, which is the half
    # of this a "one row survived" assertion cannot see.
    issued = [outcome for outcome in outcomes if not isinstance(outcome, Exception)]
    assert len(issued) == _RACERS, f"some racers failed: {outcomes}"

    # Expired first, and every value read out into a local before the next
    # await: this session predates the racers' commits, and a lazily refreshed
    # attribute on an ``AsyncSession`` raises ``MissingGreenlet`` rather than
    # reloading.
    async_db.expire_all()
    keys = (await async_db.execute(select(APIKey).where(col(APIKey.workspace_id) == workspace_id))).scalars().all()
    key_ids = [key.id for key in keys]
    key_names = [key.key_name for key in keys]
    key_hash = keys[0].key_hash
    state = await async_db.get(WorkspaceActivationState, workspace_id)
    assert state is not None
    named_key = state.api_key_id
    own = await async_db.get(WorkspaceMemberActivationState, (workspace_id, owner_id))
    assert own is not None
    owners_key = own.api_key_id

    # One row, and every racer that got a key got that row's, so no plaintext was
    # handed out for a credential the workspace does not carry.
    assert key_names == [ACTIVATION_KEY_NAME]
    assert {issue.key_id for issue in issued} == set(key_ids)  # type: ignore[attr-defined]
    assert named_key == owners_key == key_ids[0]

    # Exactly one of the plaintexts authenticates, and that is the design rather
    # than a gap in it: each call rotates the row, so the last writer's key is
    # the live one and the earlier ones are invalidated exactly as a page reload
    # invalidates the key before it. Asserting it here keeps that a stated
    # property, so a future change that quietly handed out several live keys for
    # one row would fail rather than look like an improvement.
    live = [issue for issue in issued if hash_key(issue.key) == key_hash]  # type: ignore[attr-defined]
    assert len(live) == 1


@pytest.mark.parametrize("owner_had_switched_it_off", [False, True])
async def test_an_operator_switching_the_setup_key_off_meanwhile_is_not_undone_by_the_guide(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    owner_had_switched_it_off: bool,
) -> None:
    """A reopened guide reads the key under its lock before deciding to rotate it and switch it on.

    Read without it, the guide saw no operator's reason on the key, and its rotation landed after the
    operator's commit: a key its owner had switched off came back on despite the operator, and one that
    was on was handed out again, rotated, while switched off.
    """
    organization, owner = await _seed_owner(async_db)
    workspace = await WorkspaceRepository(async_db).create_workspace(
        name="Engineering",
        organization_id=organization.id,
        created_by_user_id=owner.id,
    )
    await WorkspaceMemberRepository(async_db).create(workspace_id=workspace.id, user_id=owner.id, role="owner")
    await async_db.commit()
    workspace_id, owner_id = workspace.id, owner.id
    issued = await WorkspaceActivationService(async_db, GatewayConfig(), KEY_FORMAT).issue_api_key(
        user=owner, workspace_id=workspace_id
    )
    if owner_had_switched_it_off:
        record = await async_db.get(APIKey, issued.key_id)
        assert record is not None
        record.is_active = False
        await async_db.commit()

    async def reopen() -> str:
        async with sessions() as session:
            user = await UserRepository(session).get(owner_id)
            assert user is not None
            service = WorkspaceActivationService(session, GatewayConfig(), KEY_FORMAT)
            return (await service.issue_api_key(user=user, workspace_id=workspace_id)).key_id

    async with sessions() as operator, sessions() as observer:
        key = (
            await operator.execute(select(APIKey).where(col(APIKey.id) == issued.key_id).with_for_update())
        ).scalar_one()
        key.is_active = False
        key.disabled_reason = DisabledReason.OPERATOR
        await operator.flush()

        guide = asyncio.create_task(reopen())
        # Committed only once the guide is waiting on a lock, so the two really overlap.
        waiting = text(
            "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() AND wait_event_type = 'Lock'"
        )
        for _ in range(200):
            if (await observer.execute(waiting)).scalar_one() > 0 or guide.done():
                break
            await observer.rollback()
            await asyncio.sleep(0.02)
        assert not guide.done(), guide.result()
        await operator.commit()
        reissued = await guide

    async_db.expire_all()
    switched_off = await async_db.get(APIKey, issued.key_id)
    assert switched_off is not None
    assert (switched_off.is_active, switched_off.disabled_reason) == (False, DisabledReason.OPERATOR)
    assert reissued != issued.key_id


async def test_a_user_deleted_meanwhile_is_refused_the_setup_key(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """The guide takes the lock ``DELETE /api/v1/users`` takes, so a deletion committing meanwhile is seen.

    Read without it, the guide found the user live, rotated the key the deletion had just switched off,
    and switched it back on.
    """
    organization, owner = await _seed_owner(async_db)
    workspace = await WorkspaceRepository(async_db).create_workspace(
        name="Engineering",
        organization_id=organization.id,
        created_by_user_id=owner.id,
    )
    await WorkspaceMemberRepository(async_db).create(workspace_id=workspace.id, user_id=owner.id, role="owner")
    await async_db.commit()
    workspace_id, owner_id = workspace.id, owner.id
    issued = await WorkspaceActivationService(async_db, GatewayConfig(), KEY_FORMAT).issue_api_key(
        user=owner, workspace_id=workspace_id
    )

    async def reopen() -> object:
        async with sessions() as session:
            user = await UserRepository(session).get(owner_id)
            assert user is not None
            service = WorkspaceActivationService(session, GatewayConfig(), KEY_FORMAT)
            try:
                return await service.issue_api_key(user=user, workspace_id=workspace_id)
            except Exception as exc:  # noqa: BLE001 - the outcome is the assertion
                return exc

    async with sessions() as operator, sessions() as observer:
        # What ``DELETE /api/v1/users`` does, held open: lock the user, switch its keys off, mark it deleted.
        assert await lock_live_users(operator, [str(owner_id)]) == {str(owner_id)}
        await operator.execute(text("UPDATE api_keys SET is_active = false WHERE user_id = :id"), {"id": str(owner_id)})
        await operator.execute(text("UPDATE users SET deleted_at = now() WHERE user_id = :id"), {"id": str(owner_id)})

        guide = asyncio.create_task(reopen())
        waiting = text(
            "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() AND wait_event_type = 'Lock'"
        )
        for _ in range(200):
            if (await observer.execute(waiting)).scalar_one() > 0 or guide.done():
                break
            await observer.rollback()
            await asyncio.sleep(0.02)
        assert not guide.done(), guide.result()
        await operator.commit()
        outcome = await guide

    assert isinstance(outcome, WorkspaceActivationSpendIdentityRevokedError), outcome
    async_db.expire_all()
    switched_off = await async_db.get(APIKey, issued.key_id)
    assert switched_off is not None
    assert switched_off.is_active is False


async def _wait_until_blocked(sessions: async_sessionmaker[AsyncSession], task: asyncio.Task[object]) -> None:
    """Return once some session of this database waits on a lock, or ``task`` has finished."""
    waiting = text(
        "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() AND wait_event_type = 'Lock'"
    )
    async with sessions() as observer:
        for _ in range(200):
            if (await observer.execute(waiting)).scalar_one() > 0 or task.done():
                return
            await observer.rollback()
            await asyncio.sleep(0.02)


async def _workspace_held_by(
    db: AsyncSession, *, organization_role: str, workspace_role: str
) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID]:
    """An organization, one of its workspaces, and a holder with these roles: their ids."""
    organization, owner = await _seed_owner(db)
    workspace = await WorkspaceRepository(db).create_workspace(
        name="Engineering", organization_id=organization.id, created_by_user_id=owner.id
    )
    holder = await UserRepository(db).create_local_identity(full_name="Holder", active_organization_id=organization.id)
    await OrganizationMemberRepository(db).create_membership(
        organization_id=organization.id, user_id=holder.id, role=organization_role
    )
    await WorkspaceMemberRepository(db).create(workspace_id=workspace.id, user_id=holder.id, role=workspace_role)
    await db.commit()
    return organization.id, workspace.id, holder.id


@pytest.mark.parametrize("workspace_role", ["admin", "member"], ids=["workspace's key", "member's own key"])
@pytest.mark.parametrize("change", ["workspace viewer", "organization viewer", "deactivated"])
async def test_a_holder_demoted_or_deactivated_meanwhile_is_refused_the_setup_key(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    change: str,
    workspace_role: str,
) -> None:
    """The guide checks the caller again under the locks a role change and a deactivation take.

    Checked only before them, a press queued behind such a change found the key the change had
    switched off, with no reason, and switched it back on for someone who may no longer hold it.
    """
    organization_id, workspace_id, holder_id = await _workspace_held_by(
        async_db, organization_role="member", workspace_role=workspace_role
    )
    holder = await UserRepository(async_db).get(holder_id)
    assert holder is not None
    issued = await WorkspaceActivationService(async_db, GatewayConfig(), KEY_FORMAT).issue_api_key(
        user=holder, workspace_id=workspace_id
    )

    async def reopen() -> object:
        async with sessions() as session:
            user = await UserRepository(session).get(holder_id)
            assert user is not None
            try:
                return await WorkspaceActivationService(session, GatewayConfig(), KEY_FORMAT).issue_api_key(
                    user=user, workspace_id=workspace_id
                )
            except Exception as exc:  # noqa: BLE001 - the outcome is the assertion
                return exc

    async with sessions() as operator:
        # The change as its path makes it, held open: the lock it takes, the row it changes, and
        # the listener switching off the keys the holder made.
        if change == "workspace viewer":
            await WorkspaceRepository(operator).lock(workspace_id)
            await operator.execute(
                text("UPDATE workspace_member SET role = 'viewer' WHERE workspace_id = :w AND user_id = :u"),
                {"w": workspace_id, "u": holder_id},
            )
        elif change == "organization viewer":
            assert await UserRepository(operator).get_locked(holder_id) is not None
            await operator.execute(
                text("UPDATE organization_member SET role = 'viewer' WHERE organization_id = :o AND user_id = :u"),
                {"o": organization_id, "u": holder_id},
            )
        else:
            assert await UserRepository(operator).get_locked(holder_id) is not None
            await operator.execute(text('UPDATE "user" SET is_active = false WHERE id = :u'), {"u": holder_id})
        await operator.execute(
            text("UPDATE api_keys SET is_active = false WHERE user_id = :u AND self_service IS TRUE"),
            {"u": str(holder_id)},
        )

        guide = asyncio.create_task(reopen())
        await _wait_until_blocked(sessions, guide)
        assert not guide.done(), guide.result()
        await operator.commit()
        outcome = await guide

    assert isinstance(outcome, NotAuthorizedError), outcome
    async_db.expire_all()
    key = await async_db.get(APIKey, issued.key_id)
    assert key is not None
    assert key.is_active is False


@pytest.mark.parametrize("workspace_role", ["admin", "member"], ids=["workspace's guide", "member's own guide"])
async def test_a_dismissal_meanwhile_does_not_deadlock_with_the_guide(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    workspace_role: str,
) -> None:
    """Both take the workspace's lock before the state row, so neither holds one while waiting on the other.

    Inserting the state row reads the workspace's row, which a guide holds. Taken in the other order, a
    dismissal inserting the row waited on that guide while the guide, inserting the same row, waited on it.
    """
    _, workspace_id, holder_id = await _workspace_held_by(
        async_db, organization_role="member", workspace_role=workspace_role
    )
    held, release = asyncio.Event(), asyncio.Event()

    class _HeldAfterItsLocks(WorkspaceActivationService):
        async def _hold_issuance(self, *, user: User, workspace: Workspace, manages: bool) -> None:
            await super()._hold_issuance(user=user, workspace=workspace, manages=manages)
            held.set()
            async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                await release.wait()

    async def act(service_class: type[WorkspaceActivationService], dismiss: bool) -> object:
        async with sessions() as session:
            user = await UserRepository(session).get(holder_id)
            assert user is not None
            service = service_class(session, GatewayConfig(), KEY_FORMAT)
            try:
                if dismiss:
                    await service.dismiss(user=user, workspace_id=workspace_id)
                    return None
                return await service.issue_api_key(user=user, workspace_id=workspace_id)
            except Exception as exc:  # noqa: BLE001 - the outcome is the assertion
                return exc

    guide = asyncio.create_task(act(_HeldAfterItsLocks, dismiss=False))
    async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
        await held.wait()
    dismissal = asyncio.create_task(act(WorkspaceActivationService, dismiss=True))
    await _wait_until_blocked(sessions, dismissal)
    release.set()
    issued, dismissed = await asyncio.gather(guide, dismissal)

    assert not isinstance(issued, Exception), issued
    assert dismissed is None
    async_db.expire_all()
    state = (
        await async_db.get(WorkspaceActivationState, workspace_id)
        if workspace_role == "admin"
        else await WorkspaceMemberActivationRepository(async_db).get(workspace_id, holder_id)
    )
    assert state is not None
    assert state.dismissed_at is not None


def _account_deletion_on(db: AsyncSession, user_access_type: type[UserAccess] = UserAccess) -> AccountDeletionService:
    """Use real deletion writes, with only the out-of-process erasure mocked."""
    uow = UnitOfWork(db)
    return AccountDeletionService(
        uow,
        IdentityRepositories.on(uow),
        bootstrap_operator_id=None,
        organizations=AccountRelease(OrganizationRepositories.on(uow), get_membership_listener(uow)),
        users=user_access_type(OrganizationRepositories.on(uow)),
        keys=get_api_key_service(uow),
        usage=get_usage_service(uow),
        files=None,
        traces=AsyncMock(spec=TraceService),
        trace_writer=None,
        telemetry=AsyncMock(spec=TelemetryStoragePort),
        secrets=(),
        created=VectorStoreCreators(VectorStoreRepositories.on(uow)),
    )


async def _wait_for_blocker(sessions: async_sessionmaker[AsyncSession], *, blocker: int) -> None:
    """Wait for the competing transaction, whose PID may change after preflight, to block."""
    async with sessions() as observer, asyncio.timeout(_CHECKPOINT_TIMEOUT):
        while not (
            await observer.execute(
                text(
                    "SELECT EXISTS (SELECT 1 FROM pg_stat_activity "
                    "WHERE datname = current_database() AND :blocker = ANY(pg_blocking_pids(pid)))"
                ),
                {"blocker": blocker},
            )
        ).scalar_one():
            await observer.rollback()
            await asyncio.sleep(0.02)


@pytest.mark.parametrize("workspace_role", ["admin", "member"])
@pytest.mark.parametrize("existing_key", [False, True], ids=["first-key", "rotation"])
@pytest.mark.parametrize("same_person", [True, False], ids=["same-person", "another-person"])
async def test_account_deletion_does_not_deadlock_with_setup_key_issuance(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    workspace_role: str,
    existing_key: bool,
    same_person: bool,
) -> None:
    """Deletion and issuance must agree on identity, billing and guide-state lock order."""
    organization_id, workspace_id, holder_id = await _workspace_held_by(
        async_db, organization_role="member", workspace_role=workspace_role
    )
    holder = await UserRepository(async_db).get(holder_id)
    assert holder is not None
    holder.email = "leaving@example.com"
    async_db.add(holder)
    async_db.add(BillingUser(user_id=str(holder_id)))
    await async_db.commit()
    if existing_key:
        await WorkspaceActivationService(async_db, GatewayConfig(), KEY_FORMAT).issue_api_key(
            user=holder, workspace_id=workspace_id
        )

    guide_user_id = holder_id
    if not same_person:
        other = await UserRepository(async_db).create_local_identity(
            full_name="Another holder", active_organization_id=organization_id
        )
        guide_user_id = other.id
        await OrganizationMemberRepository(async_db).create_membership(
            organization_id=organization_id, user_id=guide_user_id, role="member"
        )
        await WorkspaceMemberRepository(async_db).create(
            workspace_id=workspace_id, user_id=guide_user_id, role=workspace_role
        )
        await async_db.commit()

    billing_held, resume_deletion = asyncio.Event(), asyncio.Event()
    guide_started = asyncio.Event()
    deletion_pid = 0

    class HeldUserAccess(UserAccess):
        calls = 0

        async def lock_with_end_users(self, user_id: str) -> list[str]:
            nonlocal deletion_pid
            locked = await super().lock_with_end_users(user_id)
            self.calls += 1
            if self.calls == 2:
                deletion_pid = (await self._users.db.execute(text("SELECT pg_backend_pid()"))).scalar_one()
                billing_held.set()
                async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                    await resume_deletion.wait()
            return locked

    async def delete() -> object:
        async with sessions() as session:
            user = await UserRepository(session).get(holder_id)
            assert user is not None
            service = _account_deletion_on(session, HeldUserAccess)
            return await service.delete(user, confirm_email="leaving@example.com", current_password=None)

    async def issue() -> object:
        async with sessions() as session:
            user = await UserRepository(session).get(guide_user_id)
            assert user is not None
            guide_started.set()
            return await WorkspaceActivationService(session, GatewayConfig(), KEY_FORMAT).issue_api_key(
                user=user, workspace_id=workspace_id
            )

    deletion = asyncio.create_task(delete())
    guide: asyncio.Task[object] | None = None
    try:
        async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
            await billing_held.wait()
        guide = asyncio.create_task(issue())
        async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
            await guide_started.wait()
        await _wait_for_blocker(sessions, blocker=deletion_pid)
    finally:
        resume_deletion.set()
        tasks = [deletion] if guide is None else [deletion, guide]
        async with asyncio.timeout(15):
            outcomes = await asyncio.gather(*tasks, return_exceptions=True)

    assert not isinstance(outcomes[0], BaseException), str(outcomes[0])
    if same_person:
        assert isinstance(outcomes[1], NotAuthorizedError), outcomes[1]
    else:
        assert isinstance(outcomes[1], ActivationApiKeyPublic), outcomes[1]
    async_db.expire_all()
    assert await UserRepository(async_db).get(holder_id) is None


async def test_account_deletion_waits_for_another_managers_setup_guide(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """A key's SET NULL cascade must not invert the guide's state-before-key lock order."""
    organization_id, workspace_id, holder_id = await _workspace_held_by(
        async_db, organization_role="member", workspace_role="admin"
    )
    holder = await UserRepository(async_db).get(holder_id)
    assert holder is not None
    holder.email = "leaving@example.com"
    async_db.add(holder)
    await async_db.commit()
    await WorkspaceActivationService(async_db, GatewayConfig(), KEY_FORMAT).issue_api_key(
        user=holder, workspace_id=workspace_id
    )
    other = await UserRepository(async_db).create_local_identity(
        full_name="Another manager", active_organization_id=organization_id
    )
    other_id = other.id
    await OrganizationMemberRepository(async_db).create_membership(
        organization_id=organization_id, user_id=other_id, role="member"
    )
    await WorkspaceMemberRepository(async_db).create(workspace_id=workspace_id, user_id=other_id, role="admin")
    await async_db.commit()
    guide_held, resume_guide, deletion_started = asyncio.Event(), asyncio.Event(), asyncio.Event()
    guide_pid = 0

    class HeldGuide(WorkspaceActivationService):
        async def _live_spend_identity(self, user: User) -> str:
            owner_id = await super()._live_spend_identity(user)
            guide_held.set()
            async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                await resume_guide.wait()
            return owner_id

    async def issue() -> object:
        nonlocal guide_pid
        async with sessions() as session:
            guide_pid = (await session.execute(text("SELECT pg_backend_pid()"))).scalar_one()
            user = await UserRepository(session).get(other_id)
            assert user is not None
            return await HeldGuide(session, GatewayConfig(), KEY_FORMAT).issue_api_key(
                user=user, workspace_id=workspace_id
            )

    async def delete() -> object:
        async with sessions() as session:
            user = await UserRepository(session).get(holder_id)
            assert user is not None
            deletion_started.set()
            return await _account_deletion_on(session).delete(
                user, confirm_email="leaving@example.com", current_password=None
            )

    guide = asyncio.create_task(issue())
    deletion: asyncio.Task[object] | None = None
    try:
        async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
            await guide_held.wait()
        deletion = asyncio.create_task(delete())
        async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
            await deletion_started.wait()
        await _wait_for_blocker(sessions, blocker=guide_pid)
    finally:
        resume_guide.set()
        tasks = [guide] if deletion is None else [guide, deletion]
        async with asyncio.timeout(15):
            outcomes = await asyncio.gather(*tasks, return_exceptions=True)

    assert not isinstance(outcomes[0], BaseException), str(outcomes[0])
    assert not isinstance(outcomes[1], BaseException), str(outcomes[1])
    async_db.expire_all()
    assert await UserRepository(async_db).get(holder_id) is None
    assert await UserRepository(async_db).get(other_id) is not None
    state = await async_db.get(WorkspaceActivationState, workspace_id)
    assert state is not None
    key = await async_db.get(APIKey, state.api_key_id)
    assert key is not None
    assert key.user_id == str(other_id)
    assert key.is_active


async def test_account_deletion_does_not_deadlock_with_membership_admission(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An admission holding the organization may finish before deletion takes the identity."""
    organization_id, _, holder_id = await _workspace_held_by(
        async_db, organization_role="member", workspace_role="member"
    )
    holder = await UserRepository(async_db).get(holder_id)
    assert holder is not None
    holder.email = "leaving@example.com"
    async_db.add(holder)
    async_db.add(BillingUser(user_id=str(holder_id)))
    await async_db.commit()
    organization_held, resume_admission, deletion_started = asyncio.Event(), asyncio.Event(), asyncio.Event()
    admission_pid = 0
    original_lock = OrganizationRepository.lock

    async with sessions() as admission_session:

        async def hold_organization(repository: OrganizationRepository, organization_id: uuid.UUID) -> None:
            await original_lock(repository, organization_id)
            if repository.db is admission_session:
                organization_held.set()
                async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                    await resume_admission.wait()

        monkeypatch.setattr(OrganizationRepository, "lock", hold_organization)

        async def admit() -> object:
            nonlocal admission_pid
            admission_pid = (await admission_session.execute(text("SELECT pg_backend_pid()"))).scalar_one()
            service = OrganizationService(admission_session, **membership_writes(admission_session))
            return await service.admit(organization_id=organization_id, role="member", user_id=holder_id, workspaces=[])

        async def delete() -> object:
            async with sessions() as session:
                user = await UserRepository(session).get(holder_id)
                assert user is not None
                deletion_started.set()
                return await _account_deletion_on(session).delete(
                    user, confirm_email="leaving@example.com", current_password=None
                )

        admission = asyncio.create_task(admit())
        deletion: asyncio.Task[object] | None = None
        try:
            async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                await organization_held.wait()
            deletion = asyncio.create_task(delete())
            async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                await deletion_started.wait()
            await _wait_for_blocker(sessions, blocker=admission_pid)
        finally:
            resume_admission.set()
            tasks = [admission] if deletion is None else [admission, deletion]
            async with asyncio.timeout(15):
                outcomes = await asyncio.gather(*tasks, return_exceptions=True)

    failures = [outcome for outcome in outcomes if isinstance(outcome, BaseException)]
    assert not failures, failures
    async_db.expire_all()
    assert await UserRepository(async_db).get(holder_id) is None


@pytest.mark.parametrize("open_signup", [True, False], ids=["open-signup", "closed-signup"])
@pytest.mark.parametrize("create_first", [True, False], ids=["retry-discovery", "wait-for-deletion"])
async def test_account_deletion_races_with_organization_creation(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    create_first: bool,
    open_signup: bool,
) -> None:
    """A concurrently created organization must be released or its creation refused."""
    organization_id, _, holder_id = await _workspace_held_by(
        async_db, organization_role="member", workspace_role="member"
    )
    holder = await UserRepository(async_db).get(holder_id)
    assert holder is not None
    holder.email = "leaving@example.com"
    async_db.add(holder)
    await async_db.commit()

    checkpoint, resume_deletion = asyncio.Event(), asyncio.Event()
    new_name = "Created during account deletion"

    async def create() -> uuid.UUID:
        async with sessions() as session:
            user = await UserRepository(session).get(holder_id)
            assert user is not None
            service = OrganizationService(session, **membership_writes(session))
            organization = await service.create_organization_for_user(
                user=user,
                request=OrganizationCreateRequest(name=new_name),
                config=GatewayConfig(open_signup=open_signup),
            )
            return organization.id

    async with sessions() as deletion_session:
        original_lock = OrganizationRepository.lock
        original_release = AccountRelease.release
        deletion_pid = 0

        async def hold_after_discovery(repository: OrganizationRepository, target_id: uuid.UUID) -> None:
            if target_id == organization_id and not checkpoint.is_set():
                checkpoint.set()
                async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                    await resume_deletion.wait()
            await original_lock(repository, target_id)

        async def hold_after_release(
            release: AccountRelease, identity_id: uuid.UUID, *, locked_organization_ids: Collection[uuid.UUID]
        ) -> ReleasedOrganizations:
            nonlocal deletion_pid
            released = await original_release(release, identity_id, locked_organization_ids=locked_organization_ids)
            deletion_pid = (await deletion_session.execute(text("SELECT pg_backend_pid()"))).scalar_one()
            checkpoint.set()
            async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                await resume_deletion.wait()
            return released

        if create_first:
            monkeypatch.setattr(OrganizationRepository, "lock", hold_after_discovery)
        else:
            monkeypatch.setattr(AccountRelease, "release", hold_after_release)

        user = await UserRepository(deletion_session).get(holder_id)
        assert user is not None
        deletion = asyncio.create_task(
            _account_deletion_on(deletion_session).delete(
                user, confirm_email="leaving@example.com", current_password=None
            )
        )
        creation: asyncio.Task[uuid.UUID] | None = None
        try:
            async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                await checkpoint.wait()
                creation = asyncio.create_task(create())
                if create_first:
                    await asyncio.shield(creation)
                else:
                    await _wait_for_blocker(sessions, blocker=deletion_pid)
        finally:
            resume_deletion.set()
            tasks = [deletion] if creation is None else [deletion, creation]
            async with asyncio.timeout(15):
                outcomes = await asyncio.gather(*tasks, return_exceptions=True)

    assert not isinstance(outcomes[0], BaseException), outcomes[0]
    async_db.expire_all()
    assert await UserRepository(async_db).get(holder_id) is None
    if create_first:
        created_id = outcomes[1]
        assert isinstance(created_id, uuid.UUID), created_id
        organization = await OrganizationRepository(async_db).get(created_id)
        assert organization is not None
        assert organization.name == "Deleted organization"
    else:
        assert isinstance(outcomes[1], NotAuthorizedError), outcomes[1]
        assert (
            await async_db.execute(select(col(Organization.id)).where(col(Organization.name) == new_name))
        ).first() is None


@pytest.mark.parametrize("row", ["usage", "api_key"])
async def test_a_row_written_for_the_account_does_not_wait_for_its_deletion(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    row: str,
) -> None:
    """A row referencing the billing user and a workspace must not block on the deletion's workspace locks.

    Its insert takes the billing user's row first, which the deletion locks after the workspaces.
    """
    _, workspace_id, holder_id = await _workspace_held_by(async_db, organization_role="member", workspace_role="member")
    holder = await UserRepository(async_db).get(holder_id)
    assert holder is not None
    holder.email = "leaving@example.com"
    async_db.add(holder)
    async_db.add(BillingUser(user_id=str(holder_id)))
    await async_db.commit()
    workspaces_held, resume_deletion = asyncio.Event(), asyncio.Event()
    original_lock = AccountRelease.lock_workspaces

    async def hold_workspaces(release: AccountRelease, organization_ids: Collection[uuid.UUID]) -> None:
        await original_lock(release, organization_ids)
        workspaces_held.set()
        async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
            await resume_deletion.wait()

    monkeypatch.setattr(AccountRelease, "lock_workspaces", hold_workspaces)

    async def delete() -> object:
        async with sessions() as session:
            user = await UserRepository(session).get(holder_id)
            assert user is not None
            return await _account_deletion_on(session).delete(
                user, confirm_email="leaving@example.com", current_password=None
            )

    async def write() -> None:
        async with sessions() as session:
            if row == "usage":
                session.add(
                    UsageLog(
                        workspace_id=workspace_id,
                        user_id=str(holder_id),
                        model="gpt-4o",
                        endpoint="/chat/completions",
                        status="success",
                    )
                )
            else:
                session.add(
                    APIKey(
                        id=str(uuid.uuid4()),
                        key_hash=hash_key(uuid.uuid4().hex),
                        workspace_id=workspace_id,
                        user_id=str(holder_id),
                    )
                )
            await session.commit()

    deletion = asyncio.create_task(delete())
    try:
        async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
            await workspaces_held.wait()
        # Bounded well inside the hold, so a writer that waits for the deletion fails here.
        async with asyncio.timeout(_CHECKPOINT_TIMEOUT / 2):
            await write()
    finally:
        resume_deletion.set()
        async with asyncio.timeout(15):
            outcome = (await asyncio.gather(deletion, return_exceptions=True))[0]

    assert not isinstance(outcome, BaseException), str(outcome)
    async_db.expire_all()
    assert await UserRepository(async_db).get(holder_id) is None


@pytest.mark.parametrize("entrypoint", ["resolve", "put"])
async def test_racers_naming_one_new_end_user_under_a_full_cap_all_get_it(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    entrypoint: str,
) -> None:
    """With one place left, every racer for the same new id gets the end user the first one created.

    Each racer has found no end user before any takes the owner's lock, so the
    ones that wait behind the first would count it and refuse a 403 for their
    own end user unless they look it up again under the lock.
    """
    owner_id = f"mlpa-{uuid.uuid4().hex[:8]}"
    async_db.add(BillingUser(user_id=owner_id))
    budget_id = await create_budget(async_db, name=f"eu-{owner_id}")
    await async_db.commit()

    real_lock = EndUserRepository.lock_owner
    all_looked_up = asyncio.Barrier(_RACERS)

    async def lock_after_all_look_up(self: EndUserRepository, owner_user_id: str) -> None:
        async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
            await all_looked_up.wait()
        await real_lock(self, owner_user_id)

    monkeypatch.setattr(EndUserRepository, "lock_owner", lock_after_all_look_up)

    async def attempt(session: AsyncSession) -> object:
        api_key = APIKey(
            user_id=owner_id,
            is_service_key=True,
            end_user_budget_ids=[budget_id],
            end_user_budget_id=budget_id,
            max_end_users=1,
        )
        service = budget_service(session)
        if entrypoint == "resolve":
            return (await service.resolve_end_user(api_key=api_key, external_id="fxa1")).user_id
        return (await service.put_end_user(api_key=api_key, external_id="fxa1", budget_id=budget_id))[0].user_id

    outcomes = await _race(sessions, attempt)

    assert not [outcome for outcome in outcomes if isinstance(outcome, Exception)], outcomes
    assert len(set(outcomes)) == 1
    async_db.expire_all()
    end_users = (await async_db.execute(select(BillingUser).where(BillingUser.parent_user_id == owner_id))).scalars()
    assert [user.user_id for user in end_users] == outcomes[:1]


class _PausingOnMembershipChange(_PausingListener):
    """Holds a membership change open, after the listener has acted, until the racing key write settles."""

    async def member_role_changed(self, member: WorkspaceMember) -> None:
        await self._inner.member_role_changed(member)
        await self._let_the_writer_run()

    async def organization_member_changed(
        self, membership: OrganizationMember, workspace_ids: Sequence[uuid.UUID]
    ) -> None:
        await self._inner.organization_member_changed(membership, workspace_ids)
        await self._let_the_writer_run()

    async def workspace_deleted(self, workspace_id: uuid.UUID, member_ids: Sequence[uuid.UUID]) -> None:
        await self._inner.workspace_deleted(workspace_id, member_ids)


@pytest.mark.parametrize("change", ["organization_removal", "organization_demotion", "workspace_demotion"])
async def test_a_key_write_during_a_membership_change_waits_for_it_and_is_refused(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    change: str,
) -> None:
    """A key write that runs while its author is removed or made a viewer must see the change.

    The change switches off the keys it finds, so a write admitted on the old
    membership and committed after that switch-off would leave a key on.
    """
    organization, owner = await _seed_owner(async_db)
    workspace = await WorkspaceRepository(async_db).create_workspace(
        name="Shared", organization_id=organization.id, created_by_user_id=owner.id
    )
    member = await create_member(async_db, organization, role="member", full_name="Member")
    await WorkspaceMemberRepository(async_db).create(workspace_id=workspace.id, user_id=member.id, role="member")
    membership = await OrganizationMemberRepository(async_db).get_active_by_organization_and_user(
        organization.id, member.id
    )
    assert membership is not None
    await async_db.commit()

    changing = asyncio.Event()

    async def write() -> object:
        await changing.wait()
        async with sessions() as session:
            writer = await UserRepository(session).get(member.id)
            assert writer is not None
            try:
                await OrganizationService(session, membership_listener=None).hold_workspace_write_access(
                    user=writer, organization_id=organization.id, workspace_id=workspace.id, revoking=False
                )
            except Exception as exc:  # noqa: BLE001 - the outcome is the assertion
                return exc
            return None

    writing = asyncio.create_task(write())

    async def let_the_write_run() -> None:
        changing.set()
        await asyncio.wait({writing}, timeout=_WRITER_WINDOW)

    async with sessions() as session:
        actor = await UserRepository(session).get(owner.id)
        assert actor is not None
        writes = membership_writes(session)
        listener = _PausingOnMembershipChange(writes["membership_listener"], let_the_write_run)
        if change == "workspace_demotion":
            await WorkspaceService(session, uow=writes["uow"], membership_listener=listener).update_member_role(
                user=actor, workspace_id=workspace.id, user_id=member.id, role="viewer"
            )
        else:
            organizations = OrganizationService(session, uow=writes["uow"], membership_listener=listener)
            if change == "organization_removal":
                await organizations.remove_active_organization_member_for_user(
                    user=actor, organization_member_id=membership.id
                )
            else:
                await organizations.update_active_organization_member_for_user(
                    user=actor,
                    organization_member_id=membership.id,
                    request=ActiveOrganizationMemberUpdateRequest(role="viewer"),
                    sso_enforcement=NO_SSO_ENFORCEMENT,
                )

    assert isinstance(await writing, NotAuthorizedError)


async def test_restoring_a_membership_already_in_force_holds_no_lock_afterwards(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """The step that writes nothing still ends its transaction, so the next writer is not blocked.

    Every membership write serializes on the organization row, so a restore that returned
    while still holding that lock would block each of them for as long as the request lived.
    """
    organization, owner = await _seed_owner(async_db)
    member = await _seed_member(async_db, organization, email="ada@example.com")
    membership = await OrganizationMemberRepository(async_db).get_by_organization_and_user(organization.id, member.id)
    assert membership is not None
    owner_row = await UserRepository(async_db).get(owner.id)
    assert owner_row is not None

    restored = await OrganizationService(
        async_db, **membership_writes(async_db)
    ).restore_active_organization_member_for_user(
        user=owner_row,
        organization_member_id=membership.id,
        sso_enforcement=NO_SSO_ENFORCEMENT,
    )
    assert restored.status == "active"

    async with sessions() as other:
        await other.execute(text("SET LOCAL lock_timeout = '2s'"))
        await other.execute(
            text("SELECT id FROM organization FOR UPDATE"),
        )


async def test_an_owner_invitation_accepted_mid_demotion_waits_for_it(
    async_db: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An organization admin may change the workspace role of someone whose owner invitation is still
    pending, but not of an owner. Accepting must wait for a change that already read the invitee as
    not yet a manager, so the change never commits over someone who became an owner after the check."""
    organization, owner = await _seed_owner(async_db)
    organization_id, owner_id = organization.id, owner.id
    users, members = UserRepository(async_db), OrganizationMemberRepository(async_db)
    admin = await users.create_local_identity(full_name="Admin", active_organization_id=organization_id)
    admin_id = admin.id
    await members.create_membership(organization_id=organization_id, user_id=admin_id, role="admin")
    invitee = await _seed_member(async_db, organization, email="grace@example.com", status="suspended")
    invitee_id = invitee.id
    workspace = await WorkspaceRepository(async_db).create_workspace(
        name="Platform", organization_id=organization_id, created_by_user_id=owner_id
    )
    workspace_id = workspace.id
    await WorkspaceMemberRepository(async_db).create(workspace_id=workspace_id, user_id=invitee_id, role="member")
    await async_db.commit()
    issued = await OrganizationService(
        async_db, **membership_writes(async_db)
    ).invite_active_organization_member_for_user(
        user=owner,
        request=InviteOrganizationMemberRequest(email="grace@example.com", role="owner"),
        config=GatewayConfig(),
        mail_limit=NO_MAIL_LIMIT,
        blocked_addresses=NO_BLOCKED_ADDRESSES,
    )
    assert issued.accept_link is not None
    token = issued.accept_link.split("token=")[1]
    checked, resume = asyncio.Event(), asyncio.Event()
    original_check = WorkspaceService._require_outranks_organization_manager

    async def hold_after_check(service: WorkspaceService, **kwargs: Any) -> None:
        await original_check(service, **kwargs)
        checked.set()
        async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
            await resume.wait()

    monkeypatch.setattr(WorkspaceService, "_require_outranks_organization_manager", hold_after_check)

    async def demote(db: AsyncSession) -> object:
        actor = await UserRepository(db).get(admin_id)
        assert actor is not None
        return await WorkspaceService(db, **membership_writes(db)).update_member_role(
            user=actor, workspace_id=workspace_id, user_id=invitee_id, role="viewer"
        )

    async def accept(db: AsyncSession) -> object:
        return await OrganizationService(db, **membership_writes(db)).accept_invitation(
            token, claims=NO_TERMS, blocked_addresses=NO_BLOCKED_ADDRESSES
        )

    async def waiting_on_a_lock() -> bool:
        async with sessions() as probe:
            waiting = await probe.execute(
                text("SELECT count(*) FROM pg_stat_activity WHERE wait_event_type = 'Lock' AND pid <> pg_backend_pid()")
            )
            return bool(waiting.scalar_one())

    async with sessions() as demoter, sessions() as accepter:
        pending_demotion = asyncio.create_task(demote(demoter))
        pending_acceptance: asyncio.Task[object] | None = None
        try:
            async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                await checked.wait()
            pending_acceptance = asyncio.create_task(accept(accepter))
            async with asyncio.timeout(_CHECKPOINT_TIMEOUT):
                while not pending_acceptance.done() and not await waiting_on_a_lock():
                    await asyncio.sleep(0.05)
            assert not pending_acceptance.done(), "the acceptance committed under a demotion that already checked"
            resume.set()
            await pending_demotion
            await pending_acceptance
        finally:
            # Reached unfinished only when the body raised, and that failure is the one to report.
            resume.set()
            for task in (pending_demotion, pending_acceptance):
                if task is not None and not task.done():
                    task.cancel()
                    with contextlib.suppress(BaseException):
                        await task
