"""A retried settle for a served pass-through request records its spend once.

A client that hangs up cancels the request task, so the settle after the provider
answered can be interrupted, and a settle that fails outright is retried at what
the request owed. Each retry has to find the request already settled rather than
bill it again.

These run on the PostgreSQL the suite is configured for, because that is where
the bug shows: a settle that failed after its commit committed left the session's
identity map holding a row it read before the commit, and the retry saw the
request still active and charged it a second time.
"""

from __future__ import annotations

import asyncio
from decimal import Decimal

import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from gateway.models.users import User
from gateway.services.budgets import reconcile_reservation, reserve_budget

from .conftest import _to_async_url
from .test_scoped_budgets import Fixture, _build_tenancy

_DOLLARS = Decimal("0.75")


@pytest_asyncio.fixture
async def tenancy(async_db: AsyncSession) -> Fixture:
    return await _build_tenancy(async_db, "unledgered-settle")


async def _spend(db: AsyncSession, user_id: str) -> Decimal:
    """The user's recorded spend, read from the database rather than from whatever the session holds."""
    db.expire_all()
    return (await db.execute(select(User.spend).where(User.user_id == user_id))).scalar_one()


@pytest.mark.asyncio
async def test_a_request_that_holds_nothing_settles_its_spend_once(async_db: AsyncSession, tenancy: Fixture) -> None:
    """A user with no budget and no ceiling holds nothing, so its settle is only the spend it records.

    This is the fallback ``_record_what_was_owed`` runs for a served pass-through
    request whose own settle failed: it settles the reservation again at what the
    request owed. With no row to claim, the second settle added the same cost to
    the user's spend a second time.
    """
    handle = await reserve_budget(async_db, tenancy.user_id, 1.0)
    assert handle.reserved is False
    assert handle.scoped_budgets == ()

    await reconcile_reservation(async_db, handle, _DOLLARS)
    await reconcile_reservation(async_db, handle, _DOLLARS)

    assert await _spend(async_db, tenancy.user_id) == _DOLLARS


@pytest.mark.asyncio
async def test_a_settle_that_committed_then_failed_bills_no_retry(
    async_db: AsyncSession, tenancy: Fixture, postgres_url: str
) -> None:
    """The commit lands, then the settle raises, and the fallback's own settle finds the request settled.

    A commit can land and still report failure, a lost connection say. The
    pass-through path rolls back and, under a shield, settles once more at what
    the request owed. A rollback expires only what this session loaded, and the
    reservation row was read as absent before the claim wrote it, so the retry's
    claim found the row it already terminated: without a row of its own to
    read, the unledgered settle could not tell and wrote the spend again.
    """
    handle = await reserve_budget(async_db, tenancy.user_id, 1.0)
    assert handle.reserved is False

    commits = 0
    landing_commit = async_db.commit

    async def commit_then_fail() -> None:
        nonlocal commits
        commits += 1
        await landing_commit()
        if commits == 1:
            raise OperationalError("COMMIT", None, Exception("connection lost"))

    async_db.commit = commit_then_fail  # type: ignore[method-assign]
    with pytest.raises(OperationalError):
        await reconcile_reservation(async_db, handle, _DOLLARS)

    async_db.commit = landing_commit  # type: ignore[method-assign]
    await async_db.rollback()
    await reconcile_reservation(async_db, handle, _DOLLARS)

    assert await _spend(async_db, tenancy.user_id) == _DOLLARS


@pytest.mark.asyncio
async def test_two_settles_of_a_request_that_holds_nothing_land_one_spend(
    async_db: AsyncSession, tenancy: Fixture, postgres_url: str
) -> None:
    """Two sessions settling the one request, as a retry running beside the first would, record it once."""
    handle = await reserve_budget(async_db, tenancy.user_id, 1.0)
    engine = create_async_engine(_to_async_url(postgres_url), pool_pre_ping=True)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with factory() as other:
            await asyncio.gather(
                reconcile_reservation(async_db, handle, _DOLLARS),
                reconcile_reservation(other, handle, _DOLLARS),
            )
    finally:
        await engine.dispose()

    assert await _spend(async_db, tenancy.user_id) == _DOLLARS
