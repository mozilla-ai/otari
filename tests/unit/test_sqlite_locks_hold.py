"""Each of these locks must hold on SQLite, which has neither row locks nor advisory locks.

A lock here protects a read-then-write: the caller reads, decides, and writes, and the lock is what
keeps the decision true at the write. SQLite admits one writer at a time, which serializes the write
halves and does nothing for the reads, because the driver opens no transaction for a bare ``SELECT``.
A lock that compiles to nothing there therefore leaves open the window it exists to close. What each
test proves is the behavior rather than the intent: while the lock is held, no other session commits.

Each assertion matches on "database is locked" rather than the exception class alone. The fixture
runs production's pragmas, so a write that reaches the database can also be refused for its foreign
keys, and the class alone would not say which refusal happened.
"""

import asyncio
import contextlib
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

import pytest
import pytest_asyncio
from sqlalchemy import event, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the metadata)
from gateway.adapters.api_key_format_adapter import DefaultApiKeyFormatAdapter
from gateway.core.config import GatewayConfig
from gateway.core.database import _begin_sqlite_transactions, _configure_sqlite_pragmas
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.identity_exceptions import CurrentPasswordIncorrectError
from gateway.models.api_keys import APIKey
from gateway.models.identity import BlockedEmail
from gateway.models.tenancy import User as Identity
from gateway.models.tenancy import Workspace, WorkspaceActivationState, WorkspaceMemberActivationState
from gateway.models.traces import TraceGuardrailDefinition
from gateway.models.users import User
from gateway.repositories.budgets import EndUserRepository
from gateway.repositories.identity import BlockedEmailRepository
from gateway.repositories.organizations.workspace_member_activation_repository import (
    WorkspaceMemberActivationRepository,
)
from gateway.repositories.tenancy import (
    OrganizationMemberRepository,
    OrganizationRepository,
    UserRepository,
    WorkspaceMemberRepository,
    WorkspaceRepository,
)
from gateway.repositories.traces.definition_repository import GuardrailDefinitionRepository
from gateway.services.organizations import SsoEnforcement
from gateway.services.tenancy import user_service
from gateway.services.tenancy.workspace_activation_service import WorkspaceActivationService

# Longer than the fixture's busy timeout, so the wait ends only where the lock refused the second
# press, and the first press is never the one that times out while the lock is missing.
_SECOND_PRESS_GRACE_SECONDS = 2.0

# The open-source format, which is what a service built outside a request gets.
_KEY_FORMAT = DefaultApiKeyFormatAdapter(session=None)

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def sessions(tmp_path: Path) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """Two sessions on one SQLite file, set up as the deployment's own engine is.

    The pragmas and the savepoint hook are production's, because the journal mode decides how a
    blocked writer fails and whether a savepoint nests, and a lock proved under other settings is
    proved against an engine nobody runs. Only the busy timeout is shortened, from the five seconds
    production waits: it decides how long a blocked writer waits, not whether it is blocked.
    """
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'locks.db'}")
    _configure_sqlite_pragmas(engine)
    _begin_sqlite_transactions(engine)

    @event.listens_for(engine.sync_engine, "connect")
    def _shorten_the_wait(dbapi_connection: Any, _: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA busy_timeout=500")
        cursor.close()

    try:
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


def _activation_config() -> GatewayConfig:
    return GatewayConfig(activation_guide=True, master_key="test-master-key", auto_migrate=False)


async def _a_workspace_whose_guide_names_no_key(
    sessions: async_sessionmaker[AsyncSession],
) -> tuple[uuid.UUID, uuid.UUID]:
    """The owner and the workspace, with an activation row whose key was deleted from the Keys page."""
    async with sessions() as db:
        organization = await OrganizationRepository(db).create_organization(
            name="Acme", slug="acme", created_by_user_id=None
        )
        owner = await UserRepository(db).create_local_identity(
            full_name="Owner", active_organization_id=organization.id
        )
        await OrganizationMemberRepository(db).create_membership(
            organization_id=organization.id, user_id=owner.id, role="owner"
        )
        workspace = await WorkspaceRepository(db).create_workspace(
            name="Engineering", organization_id=organization.id, created_by_user_id=owner.id
        )
        await WorkspaceMemberRepository(db).create(workspace_id=workspace.id, user_id=owner.id, role="owner")
        await db.commit()
        owner_id, workspace_id = owner.id, workspace.id

    issued = await _press_the_guide(sessions, user_id=owner_id, workspace_id=workspace_id)
    async with sessions() as db:
        key = await db.get(APIKey, issued)
        assert key is not None
        await db.delete(key)
        await db.commit()
    return owner_id, workspace_id


async def _a_member_whose_guide_names_no_key(
    sessions: async_sessionmaker[AsyncSession],
) -> tuple[uuid.UUID, uuid.UUID]:
    """A contributor who does not manage the workspace, with their own key deleted from the Keys page."""
    _, workspace_id = await _a_workspace_whose_guide_names_no_key(sessions)
    async with sessions() as db:
        workspace = await db.get(Workspace, workspace_id)
        assert workspace is not None
        member = await UserRepository(db).create_local_identity(
            full_name="Member", active_organization_id=workspace.organization_id
        )
        await OrganizationMemberRepository(db).create_membership(
            organization_id=workspace.organization_id, user_id=member.id, role="member"
        )
        await WorkspaceMemberRepository(db).create(workspace_id=workspace_id, user_id=member.id, role="member")
        await db.commit()
        member_id = member.id

    issued = await _press_the_guide(sessions, user_id=member_id, workspace_id=workspace_id)
    async with sessions() as db:
        key = await db.get(APIKey, issued)
        assert key is not None
        await db.delete(key)
        await db.commit()
    return member_id, workspace_id


async def _press_the_guide(
    sessions: async_sessionmaker[AsyncSession], *, user_id: uuid.UUID, workspace_id: uuid.UUID
) -> str:
    """Take the setup key as the dashboard does, on a session of this press's own."""
    async with sessions() as db:
        user = await db.get(Identity, user_id)
        assert user is not None
        service = WorkspaceActivationService(db, _activation_config(), _KEY_FORMAT)
        return (await service.issue_api_key(user=user, workspace_id=workspace_id)).key_id


def _hold_the_first_press_until_the_second_has_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Make the first press wait, after its locking read, for the second press to make its own.

    Without this the interleaving is luck: measured over 20 runs on the deployment's own SQLite
    settings, two presses raced into separate keys once. A test that reproduces a defect one time in
    twenty reads as cover and is not, so the order is forced rather than hoped for.

    ``_live_spend_identity`` is the first step both the workspace press and the member press take
    after their locking read, and the wait is bounded because a taken lock is what stops the second
    press reaching it at all.
    """
    reached = asyncio.Event()
    arrivals: list[None] = []
    live_spend_identity = WorkspaceActivationService._live_spend_identity

    async def wait_for_the_other(self: WorkspaceActivationService, user: Identity) -> str:
        arrivals.append(None)
        if len(arrivals) > 1:
            reached.set()
        else:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(reached.wait(), timeout=_SECOND_PRESS_GRACE_SECONDS)
        return await live_spend_identity(self, user)

    monkeypatch.setattr(WorkspaceActivationService, "_live_spend_identity", wait_for_the_other)


async def test_the_blocklist_lock_holds_off_a_block(sessions: async_sessionmaker[AsyncSession]) -> None:
    """A block committed between the blocklist read and the caller's write would outrun the decision."""
    async with sessions() as holder, sessions() as blocking:
        uow = UnitOfWork(holder)
        async with uow:
            await BlockedEmailRepository(uow).lock_shared()

            blocking.add(BlockedEmail(pattern="ada@example.com", reason=None, created_by_user_id=None))
            with pytest.raises(OperationalError, match="database is locked"):
                await blocking.commit()


async def test_the_guardrail_version_lock_holds_off_a_version(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """Two versions must not both pass the count, which is what this lock serializes."""
    workspace_id = uuid.uuid4()
    async with sessions() as holder, sessions() as storing:
        uow = UnitOfWork(holder)
        async with uow:
            await GuardrailDefinitionRepository(uow).lock_workspace(workspace_id)

            storing.add(TraceGuardrailDefinition(workspace_id=workspace_id, digest="a" * 64, gates=[]))
            with pytest.raises(OperationalError, match="database is locked"):
                await storing.commit()


async def test_the_end_user_lock_holds_off_an_admission(sessions: async_sessionmaker[AsyncSession]) -> None:
    """Two admissions must not both pass the cap, which is this lock's whole subject."""
    async with sessions() as holder, sessions() as admitting:
        uow = UnitOfWork(holder)
        async with uow:
            await EndUserRepository(uow).lock_owner("owner-1")

            admitting.add(User(user_id="end-1", parent_user_id="owner-1", external_id="ada"))
            with pytest.raises(OperationalError, match="database is locked"):
                await admitting.commit()


async def test_the_identity_lock_holds_off_an_identity_write(sessions: async_sessionmaker[AsyncSession]) -> None:
    """A caller decides a credential or token write from what the identity row holds, which a racing write moves."""
    async with sessions() as holder, sessions() as writing:
        uow = UnitOfWork(holder)
        async with uow:
            await UserRepository(uow).lock(uuid.uuid4())

            writing.add(Identity(email="ada@example.com", full_name="Ada"))
            with pytest.raises(OperationalError, match="database is locked"):
                await writing.commit()


async def test_the_activation_state_lock_holds_off_a_state_write(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """The setup guide decides whether to rotate a key or mint one from this row.

    NOTE: Reaches the private method deliberately, so this says the lock holds whatever a caller
    does around it. What it buys over the press is the family's own assertion, that a second writer
    cannot commit while the lock is held.
    """
    async with sessions() as holder, sessions() as pressing:
        service = WorkspaceActivationService(holder, _activation_config(), _KEY_FORMAT)
        await service._state_for_update(uuid.uuid4())

        pressing.add(WorkspaceActivationState(workspace_id=uuid.uuid4()))
        with pytest.raises(OperationalError, match="database is locked"):
            await pressing.commit()


async def test_two_presses_of_the_setup_guide_leave_one_key(
    sessions: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second key row would be a live credential the guide cannot account for.

    The activation row names one key, so a row minted beside it is offered back to nobody and
    retired by no later press, while it still authenticates and bills the workspace. Reached where
    the row names no key, which is every workspace whose setup key was deleted from the Keys page.
    """
    user_id, workspace_id = await _a_workspace_whose_guide_names_no_key(sessions)
    _hold_the_first_press_until_the_second_has_read(monkeypatch)

    pressed = await asyncio.gather(
        _press_the_guide(sessions, user_id=user_id, workspace_id=workspace_id),
        _press_the_guide(sessions, user_id=user_id, workspace_id=workspace_id),
        return_exceptions=True,
    )
    # Collected rather than raised: a press that waits out the driver's busy timeout is refused, which
    # is a legitimate outcome of the lock. Any other failure is not, and would otherwise read the same.
    assert [type(outcome) for outcome in pressed if isinstance(outcome, BaseException)] in (
        [],
        [OperationalError],
    )

    async with sessions() as reading:
        keys = (await reading.execute(select(APIKey).where(APIKey.workspace_id == workspace_id))).scalars().all()
        state = await reading.get(WorkspaceActivationState, workspace_id)
    assert len(keys) == 1
    assert state is not None
    assert state.api_key_id == keys[0].id


async def test_the_member_activation_lock_holds_off_a_member_state_write(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """A member's own row carries the same decision the workspace's does, for their own key."""
    async with sessions() as holder, sessions() as pressing:
        await WorkspaceMemberActivationRepository(holder).get_for_update(uuid.uuid4(), uuid.uuid4())

        pressing.add(WorkspaceMemberActivationState(workspace_id=uuid.uuid4(), user_id=uuid.uuid4()))
        with pytest.raises(OperationalError, match="database is locked"):
            await pressing.commit()


async def test_two_presses_by_one_member_leave_one_key(
    sessions: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The member half of the guide owes the same accounting the workspace half does.

    A member who does not manage the workspace is issued a key against their own row, so a second
    row minted beside it is the same unaccounted live credential, reached the same way.
    """
    member_id, workspace_id = await _a_member_whose_guide_names_no_key(sessions)
    _hold_the_first_press_until_the_second_has_read(monkeypatch)

    pressed = await asyncio.gather(
        _press_the_guide(sessions, user_id=member_id, workspace_id=workspace_id),
        _press_the_guide(sessions, user_id=member_id, workspace_id=workspace_id),
        return_exceptions=True,
    )
    assert [type(outcome) for outcome in pressed if isinstance(outcome, BaseException)] in (
        [],
        [OperationalError],
    )

    async with sessions() as reading:
        keys = (await reading.execute(select(APIKey).where(APIKey.user_id == str(member_id)))).scalars().all()
        state = await reading.get(WorkspaceMemberActivationState, (workspace_id, member_id))
    assert len(keys) == 1
    assert state is not None
    assert state.api_key_id == keys[0].id


class _EnforcementTheProofNeverReaches:
    """Stands in for ``SsoEnforcement``, which a refused proof returns before asking."""

    async def refuses_every_membership(self, *, user: Identity) -> bool:
        raise AssertionError("a refused proof returns before any enforcement is asked")


async def test_the_password_proof_holds_no_write_lock(
    sessions: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The complement of the locks above: this one must not be held, because the KDF is slow.

    On SQLite a row lock is the engine's one write lock, so proving a password under one holds
    every other writer in the deployment off for the proof's duration and refuses them once their
    busy timeout elapses. A failed-password storm would then cost the deployment its writes.

    The proof is made to refuse, so the call returns at the refusal and the write that follows it
    is never reached. What this asserts is that the second session committed while the proof ran.
    """
    async with sessions() as proving, sessions() as writing:
        identity = Identity(
            email="ada@example.com",
            full_name="Ada",
            hashed_password="a-stored-hash",  # noqa: S106 - stands in for a hash, never proved
        )
        proving.add(identity)
        await proving.commit()

        committed: list[bool] = []

        async def probe_a_write_then_refuse(_password: str, _hashed: str) -> bool:
            writing.add(Identity(email="grace@example.com", full_name="Grace"))
            try:
                await writing.commit()
            except OperationalError:
                committed.append(False)
            else:
                committed.append(True)
            return False

        monkeypatch.setattr(user_service, "verify_password_async", probe_a_write_then_refuse)
        with pytest.raises(CurrentPasswordIncorrectError):
            await user_service.update_password(
                proving,
                identity,
                current_password="whatever-the-row-holds",  # noqa: S106 - the password under test
                new_password="whatever-would-replace-it",  # noqa: S106 - the password under test
                sso_enforcement=cast("SsoEnforcement", _EnforcementTheProofNeverReaches()),
            )

    assert committed == [True], "a second session could not write while the password was being proved"
