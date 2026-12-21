"""Key derivation is refused while this task's transaction holds a database lock.

A write holds locks until the transaction ends, and on SQLite that is the engine's one write
lock. Deriving a key under it stops every other writer for the length of a derivation and for
however long the derivation waits for a worker thread.
"""

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import Select, create_engine, delete, false, func, insert, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlmodel import SQLModel, col

import gateway.models  # noqa: F401  (registers every table on the metadata)
from gateway.core.lock_tracking import (
    LockHeldError,
    _takes_a_lock,
    install_lock_tracking,
    is_lock_held,
    refuse_work_under_a_lock,
)
from gateway.models.tenancy import Organization
from gateway.services.password_service import (
    hash_password_async,
    verify_absent_password_async,
    verify_password_async,
)

_PASSWORD = "a-password-of-her-own"
_LOCK_CLASS = 0x6F74_626C


@pytest_asyncio.fixture
async def session() -> AsyncIterator[AsyncSession]:
    install_lock_tracking()
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(SQLModel.metadata.create_all)
        async with AsyncSession(engine, expire_on_commit=False) as session:
            yield session
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_a_read_holds_no_lock(session: AsyncSession) -> None:
    await session.execute(select(Organization))

    assert not is_lock_held()


@pytest.mark.asyncio
async def test_a_write_holds_a_lock_until_the_transaction_commits(session: AsyncSession) -> None:
    await session.execute(delete(Organization).where(false()))
    assert is_lock_held()

    await session.commit()

    assert not is_lock_held()


@pytest.mark.asyncio
async def test_a_write_holds_a_lock_until_the_transaction_rolls_back(session: AsyncSession) -> None:
    session.add(Organization(name="Acme", slug=uuid.uuid4().hex))
    await session.flush()
    assert is_lock_held()

    await session.rollback()

    assert not is_lock_held()


@pytest.mark.asyncio
async def test_a_commit_on_another_engine_leaves_this_transaction_marked() -> None:
    """The deployment runs a metering pool beside the request pool, and one task can write on both."""
    install_lock_tracking()
    requests = create_async_engine("sqlite+aiosqlite:///:memory:")
    metering = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        for engine in (requests, metering):
            async with engine.begin() as connection:
                await connection.run_sync(SQLModel.metadata.create_all)
        async with AsyncSession(requests, expire_on_commit=False) as session:
            await session.execute(delete(Organization).where(false()))
            assert is_lock_held()

            async with AsyncSession(metering, expire_on_commit=False) as usage:
                await usage.execute(delete(Organization).where(false()))
                await usage.commit()

            assert is_lock_held()
    finally:
        await requests.dispose()
        await metering.dispose()


@pytest.mark.asyncio
async def test_a_session_closed_without_a_commit_holds_no_lock() -> None:
    """SQLAlchemy runs a session's close in a context of its own, which a naive mark does not reach."""
    install_lock_tracking()
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(SQLModel.metadata.create_all)
        async with AsyncSession(engine, expire_on_commit=False) as session:
            await session.execute(delete(Organization).where(false()))
            assert is_lock_held()

        assert not is_lock_held()
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_a_lock_a_child_task_holds_is_not_this_tasks_lock() -> None:
    """A task inherits a copy of this context, and the transactions it opens are its own."""
    install_lock_tracking()
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    holding = asyncio.Event()
    may_finish = asyncio.Event()

    async def hold_a_lock() -> None:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            await session.execute(delete(Organization).where(false()))
            holding.set()
            await may_finish.wait()
            await session.rollback()

    try:
        async with engine.begin() as connection:
            await connection.run_sync(SQLModel.metadata.create_all)
        child = asyncio.create_task(hold_a_lock())
        await asyncio.wait_for(holding.wait(), timeout=5.0)
        try:
            assert not is_lock_held()
        finally:
            may_finish.set()
            await child
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_a_child_task_is_refused_while_its_parent_holds_a_lock() -> None:
    """The harm is the time a lock stays held, so whichever task derives the key is refused.

    A child inherits a copy of this context. Letting it derive a key under a lock its parent still
    holds would stop every other writer for the length of a derivation, which is the refusal's whole
    purpose.
    """
    install_lock_tracking()
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    async def derive_a_key() -> Exception | None:
        try:
            await hash_password_async(_PASSWORD)
        except LockHeldError as error:
            return error
        return None

    try:
        async with engine.begin() as connection:
            await connection.run_sync(SQLModel.metadata.create_all)
        async with AsyncSession(engine, expire_on_commit=False) as session:
            await session.execute(delete(Organization).where(false()))

            refusal = await asyncio.create_task(derive_a_key())

            assert isinstance(refusal, LockHeldError), "a child derived a key under its parent's lock"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_a_child_task_is_refused_after_its_own_transaction_ends(session: AsyncSession) -> None:
    """A child's own write must not displace the lock it inherited from its parent."""
    install_lock_tracking()
    child_engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    async def write_then_derive() -> Exception | None:
        async with AsyncSession(child_engine, expire_on_commit=False) as child:
            await child.execute(delete(Organization).where(false()))
            await child.commit()
        try:
            await hash_password_async(_PASSWORD)
        except LockHeldError as error:
            return error
        return None

    try:
        async with child_engine.begin() as connection:
            await connection.run_sync(SQLModel.metadata.create_all)
        await session.execute(delete(Organization).where(false()))

        refusal = await asyncio.create_task(write_then_derive())

        assert isinstance(refusal, LockHeldError), "a child's own commit cleared its parent's lock"
        assert is_lock_held(), "the parent's lock outlives the child's transaction"
    finally:
        await child_engine.dispose()


@pytest.mark.asyncio
async def test_a_deployment_reports_a_derivation_under_a_lock_rather_than_failing(
    session: AsyncSession, caplog: pytest.LogCaptureFixture
) -> None:
    """Failing the request is worse than the delay it prevents, so only a test suite refuses."""
    refuse_work_under_a_lock(False)
    try:
        await session.execute(delete(Organization).where(false()))
        with caplog.at_level(logging.WARNING):
            hashed = await hash_password_async(_PASSWORD)
    finally:
        refuse_work_under_a_lock()

    assert hashed
    assert [record for record in caplog.records if record.levelno == logging.WARNING]


def test_a_statement_outside_an_event_loop_holds_no_lock() -> None:
    """Migrations and other synchronous callers run no task to attribute a lock to."""
    install_lock_tracking()
    engine = create_engine("sqlite://")
    try:
        SQLModel.metadata.create_all(engine)
        with engine.begin() as connection:
            connection.execute(delete(Organization).where(false()))
    finally:
        engine.dispose()

    assert not is_lock_held()


@pytest.mark.asyncio
async def test_deriving_a_key_is_refused_while_a_lock_is_held(session: AsyncSession) -> None:
    await session.execute(delete(Organization).where(false()))

    with pytest.raises(LockHeldError):
        await hash_password_async(_PASSWORD)
    with pytest.raises(LockHeldError):
        await verify_password_async(_PASSWORD, "$2b$12$not-a-hash")
    with pytest.raises(LockHeldError):
        await verify_absent_password_async(_PASSWORD)


@pytest.mark.asyncio
async def test_deriving_a_key_is_allowed_once_the_transaction_has_ended(session: AsyncSession) -> None:
    await session.execute(delete(Organization).where(false()))
    await session.commit()

    assert await verify_password_async(_PASSWORD, await hash_password_async(_PASSWORD))


def test_a_locking_read_holds_a_lock_on_postgresql_and_takes_none_on_sqlite() -> None:
    """SQLite has no row locks, so a locking read there takes nothing to refuse work under."""
    statement: Select[Any] = select(col(Organization.id)).with_for_update()

    assert _takes_a_lock(statement, "postgresql")
    assert not _takes_a_lock(statement, "sqlite")


@pytest.mark.parametrize(
    "function",
    [
        func.pg_advisory_xact_lock(_LOCK_CLASS, 0),
        func.pg_advisory_xact_lock_shared(_LOCK_CLASS, 0),
        func.pg_try_advisory_xact_lock(_LOCK_CLASS, 0),
    ],
    ids=["exclusive", "shared", "try-exclusive"],
)
def test_an_advisory_transaction_lock_holds_a_lock(function: Any) -> None:
    """These hold a transaction-level lock without a locking clause to recognize."""
    assert _takes_a_lock(select(function), "postgresql")


def test_an_advisory_lock_nested_in_a_predicate_holds_a_lock() -> None:
    statement = select(col(Organization.id)).where(func.pg_advisory_xact_lock(_LOCK_CLASS, 0) == 0)

    assert _takes_a_lock(statement, "postgresql")


def test_an_ordinary_function_call_holds_no_lock() -> None:
    assert not _takes_a_lock(select(func.count()).select_from(Organization), "postgresql")


def test_a_read_that_names_a_column_like_the_clause_holds_no_lock() -> None:
    assert not _takes_a_lock(select(col(Organization.id)).where(col(Organization.slug) == "for update"), "postgresql")


@pytest.mark.parametrize(
    "statement",
    [
        insert(Organization).values(name="Acme", slug="acme"),
        update(Organization).values(name="Acme"),
        delete(Organization).where(false()),
    ],
    ids=["insert", "update", "delete"],
)
def test_every_write_holds_a_lock_on_either_dialect(statement: Any) -> None:
    assert _takes_a_lock(statement, "postgresql")
    assert _takes_a_lock(statement, "sqlite")


@pytest.mark.parametrize("verb", ["INSERT", "UPDATE", "DELETE", "REPLACE", "insert", "delete"])
def test_a_raw_text_write_holds_a_lock(verb: str) -> None:
    """Raw text carries no structure to ask, so its leading verb is all there is to read."""
    assert _takes_a_lock(text(f"{verb} INTO organization (id) VALUES (1)"), "sqlite")


def test_raw_text_that_writes_nothing_holds_no_lock() -> None:
    assert not _takes_a_lock(text("SET LOCAL lock_timeout = 5000"), "postgresql")
