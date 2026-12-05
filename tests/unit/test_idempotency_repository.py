"""Taking over and releasing idempotency keys against SQLite, the default database."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.base import Base
from gateway.models.inference import IdempotencyRecord, IdempotencyState
from gateway.models.users import User
from gateway.repositories.inference import InferenceRepositories

_TTL = timedelta(minutes=1)


@pytest_asyncio.fixture
async def db() -> AsyncIterator[AsyncSession]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with async_sessionmaker(engine, expire_on_commit=False)() as session:
            session.add(User(user_id="u"))
            await session.commit()
            yield session
    finally:
        await engine.dispose()


async def _claim(db: AsyncSession, *, locked_until: datetime, token: str) -> None:
    db.add(
        IdempotencyRecord(
            scope="master:u",
            idempotency_key="k",
            request_hash="0" * 64,
            claim_token=token,
            state=IdempotencyState.IN_PROGRESS,
            user_id="u",
            created_at=locked_until - _TTL,
            locked_until=locked_until,
            expires_at=locked_until + _TTL,
        )
    )
    await db.commit()


def _values(now: datetime, *, token: str) -> dict[str, Any]:
    return {
        "request_hash": "0" * 64,
        "claim_token": token,
        "state": IdempotencyState.IN_PROGRESS,
        "user_id": "u",
        "api_key_id": None,
        "status_code": None,
        "response_body": None,
        "response_headers": None,
        "created_at": now,
        "locked_until": now + _TTL,
        "expires_at": now + _TTL,
    }


@pytest.mark.asyncio
async def test_a_lapsed_claim_can_be_taken_over(db: AsyncSession) -> None:
    """A retry takes over a claim whose lease lapsed, and the row it loaded is updated in place."""
    now = datetime.now(UTC)
    await _claim(db, locked_until=now - _TTL, token="old")
    uow = UnitOfWork(db)
    keys = InferenceRepositories.on(uow).idempotency

    async with uow:
        seen = await keys.find("master:u", "k")
        assert seen is not None

        assert await keys.take_over(seen, now=now, values=_values(now, token="new")) is True

    await db.refresh(seen)
    assert seen.claim_token == "new"


@pytest.mark.asyncio
async def test_a_live_claim_is_left_alone(db: AsyncSession) -> None:
    now = datetime.now(UTC)
    await _claim(db, locked_until=now + _TTL, token="live")
    uow = UnitOfWork(db)
    keys = InferenceRepositories.on(uow).idempotency

    async with uow:
        seen = await keys.find("master:u", "k")
        assert seen is not None

        assert await keys.take_over(seen, now=now, values=_values(now, token="new")) is False

    stored = (await db.execute(select(IdempotencyRecord.claim_token))).scalar_one()
    assert stored == "live"
