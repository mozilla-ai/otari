"""Key derivation is refused while this task's transaction holds a database lock.

A write holds locks until the transaction ends, and on SQLite that is the engine's one write
lock. Deriving a key under it stops every other writer for the length of a derivation and for
however long the derivation waits for a worker thread.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import Select, create_engine, delete, false, select
from sqlalchemy.dialects.postgresql.base import PGDialect
from sqlalchemy.dialects.sqlite.base import SQLiteDialect
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlmodel import SQLModel, col

import gateway.models  # noqa: F401  (registers every table on the metadata)
from gateway.core.lock_tracking import LockHeldError, _takes_a_lock, install_lock_tracking, is_lock_held
from gateway.models.tenancy import Organization
from gateway.services.password_service import (
    hash_password_async,
    verify_absent_password_async,
    verify_password_async,
)

_PASSWORD = "a-password-of-her-own"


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
    """SQLite has no row locks, so its dialect renders no locking clause to recognize."""
    statement: Select[Any] = select(col(Organization.id)).with_for_update()

    assert _takes_a_lock(str(statement.compile(dialect=PGDialect())))  # type: ignore[no-untyped-call]
    assert not _takes_a_lock(str(statement.compile(dialect=SQLiteDialect())))


def test_a_read_that_names_a_column_like_the_clause_holds_no_lock() -> None:
    assert not _takes_a_lock("SELECT for_update FROM audit")


@pytest.mark.parametrize("verb", ["INSERT", "UPDATE", "DELETE", "REPLACE"])
def test_every_write_verb_holds_a_lock(verb: str) -> None:
    assert _takes_a_lock(f"{verb} INTO organization (id) VALUES (1)")
