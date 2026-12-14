"""Claiming ingestion jobs on SQLite, which ignores ``FOR UPDATE SKIP LOCKED``: the conditional update alone holds.

The Postgres side is covered by ``tests/integration/test_vector_store_ingestion.py``.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import VectorStoreJob
from gateway.repositories.vector_stores.vector_store_job_repository import VectorStoreJobRepository

_NOW = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)
_LEASE = timedelta(minutes=5)


@pytest_asyncio.fixture
async def engine(tmp_path: Path) -> AsyncIterator[AsyncEngine]:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'jobs.db'}", connect_args={"timeout": 30})
    async with engine.begin() as connection:
        await connection.run_sync(lambda sync: VectorStoreJob.__table__.create(sync))  # type: ignore[attr-defined]
    yield engine
    await engine.dispose()


async def _add(engine: AsyncEngine, **values: object) -> uuid.UUID:
    job_id = uuid.uuid4()
    async with AsyncSession(engine) as session, session.begin():
        session.add(VectorStoreJob(id=job_id, vector_store_id="vs_1", file_id=f"file-{job_id.hex}", **values))
    return job_id


async def _claim(engine: AsyncEngine, worker: str) -> uuid.UUID | None:
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with sessions() as session:
        uow = UnitOfWork(session)
        async with uow:
            job = await VectorStoreJobRepository(uow).claim_next(
                worker=worker, now=_NOW, lease_expired_before=_NOW - _LEASE
            )
            return None if job is None else job.id


@pytest.mark.asyncio
async def test_two_workers_competing_for_one_job_on_sqlite_claim_it_once(engine: AsyncEngine) -> None:
    job_id = await _add(engine, run_after=_NOW - timedelta(seconds=1))

    claims = await asyncio.gather(*(_claim(engine, f"worker-{n}") for n in range(4)))

    assert sorted(claims, key=str) == sorted([job_id, None, None, None], key=str)
    async with AsyncSession(engine) as session:
        job = (await session.execute(select(VectorStoreJob))).scalar_one()
    assert (job.status, job.attempts) == ("running", 1)


@pytest.mark.asyncio
async def test_the_longest_ready_job_is_claimed_first_on_sqlite(engine: AsyncEngine) -> None:
    long_ago = _NOW - timedelta(hours=2)
    await _add(engine, run_after=_NOW - timedelta(hours=1))
    stale = await _add(
        engine, status="running", attempts=1, claimed_by="dead", claimed_at=long_ago, heartbeat_at=long_ago
    )

    assert await _claim(engine, "worker") == stale
