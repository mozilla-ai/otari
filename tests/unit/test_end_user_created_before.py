from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta, timezone

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the metadata)
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.users import User
from gateway.repositories.budgets.end_user_repository import EndUserRepository

_NOON = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)


@pytest_asyncio.fixture
async def session() -> AsyncIterator[AsyncSession]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    async with async_sessionmaker(engine, expire_on_commit=False)() as db:
        yield db
    await engine.dispose()


@pytest.mark.asyncio
async def test_an_offset_cutoff_is_read_as_an_instant(session: AsyncSession) -> None:
    for user_id, hour in (("before", 11), ("after", 14)):
        session.add(
            User(user_id=user_id, parent_user_id="owner", external_id=user_id, created_at=_NOON.replace(hour=hour))
        )
    await session.commit()
    # 17:00 five hours ahead of UTC is noon.
    cutoff = datetime(2026, 6, 1, 17, 0, tzinfo=timezone(timedelta(hours=5)))

    uow = UnitOfWork(session)
    async with uow:
        found = await EndUserRepository(uow).page(
            "owner", external_id=None, budget_id=None, blocked=None, skip=0, limit=10, created_before=cutoff
        )
        assert [user.user_id for user in found] == ["before"]
