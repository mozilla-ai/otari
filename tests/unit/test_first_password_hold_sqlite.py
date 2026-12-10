"""The one-kind rule must bind on SQLite, where there are no row locks.

The rule is a condition on the write rather than a check before one, so it binds on a caller
holding no lock at all. What this proves is the consequence: the answer comes from the row as the
database holds it, not from the copy the caller read.
"""

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
import pytest_asyncio
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel, col

import gateway.models  # noqa: F401  (registers every table on the metadata)
from gateway.models.tenancy import User
from gateway.repositories.tenancy import UserRepository

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def sessions(tmp_path: Path) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """Two sessions on one SQLite file, so one can commit while the other holds a copy."""
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'hold.db'}")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


async def _account(session: AsyncSession, *, provider: str | None) -> uuid.UUID:
    account = User(email="ada@example.com", full_name=None, hashed_password=None, oauth_provider=provider)
    session.add(account)
    await session.commit()
    return account.id


async def test_the_hold_refuses_an_account_that_names_a_provider(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    async with sessions() as session:
        account_id = await _account(session, provider="google")

        assert await UserRepository(session).lock_for_a_first_password(account_id) is False


async def test_the_hold_allows_an_account_that_names_none(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    async with sessions() as session:
        account_id = await _account(session, provider=None)

        assert await UserRepository(session).lock_for_a_first_password(account_id) is True


async def test_the_hold_answers_from_the_row_and_not_from_the_callers_copy(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """A provider recorded after the caller read the account still refuses the password.

    This is the order no lock settles here. Read first and decided in Python, the caller sees no
    provider and writes anyway, so the account comes out holding both.
    """
    async with sessions() as caller, sessions() as signing_in:
        account_id = await _account(caller, provider=None)
        copy = await UserRepository(caller).get(account_id)
        assert copy is not None
        assert copy.oauth_provider is None

        await signing_in.execute(update(User).where(col(User.id) == account_id).values(oauth_provider="google"))
        await signing_in.commit()

        assert await UserRepository(caller).lock_for_a_first_password(account_id) is False


async def test_the_hold_refuses_an_account_a_password_reached_first(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """A password committed after the caller read the account still refuses a first password.

    The same order as the test above, with the other credential. Without this the caller replaces
    a password it never proved, because it decided on a copy that held none.
    """
    async with sessions() as caller, sessions() as resetting:
        account_id = await _account(caller, provider=None)
        copy = await UserRepository(caller).get(account_id)
        assert copy is not None
        assert copy.hashed_password is None

        await resetting.execute(update(User).where(col(User.id) == account_id).values(hashed_password="already-set"))
        await resetting.commit()

        assert await UserRepository(caller).lock_for_a_first_password(account_id) is False


async def test_the_claim_refuses_an_account_a_provider_verified_first(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """A proved address committed after the caller read the account still refuses signup's claim.

    Signup asks for the stricter condition, that the address is unproved as well as uncredentialed,
    because an address a provider has proved belongs to whoever reads that mailbox.
    """
    async with sessions() as caller, sessions() as signing_in:
        account_id = await _account(caller, provider=None)
        copy = await UserRepository(caller).get(account_id)
        assert copy is not None
        assert copy.email_verified_at is None

        await signing_in.execute(
            update(User).where(col(User.id) == account_id).values(email_verified_at=datetime.now(UTC))
        )
        await signing_in.commit()

        claimed = await UserRepository(caller).claim_first_password(
            account_id, hashed_password="a-hash", require_unverified=True, values={}
        )
        assert claimed is False


async def test_the_claim_allows_an_unproved_account(sessions: async_sessionmaker[AsyncSession]) -> None:
    """The stricter condition still admits the state signup is for: no credential and no proved address."""
    async with sessions() as caller:
        account_id = await _account(caller, provider=None)

        claimed = await UserRepository(caller).claim_first_password(
            account_id, hashed_password="a-hash", require_unverified=True, values={}
        )
        assert claimed is True
