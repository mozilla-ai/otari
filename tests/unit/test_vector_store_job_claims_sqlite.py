"""Ingestion's job claims and row locks on SQLite, which has no row locks.

``FOR UPDATE`` compiles to nothing there, so each locking read writes first,
which takes the engine's one write lock: a second transaction waits for the
first to commit and reads what it wrote. The Postgres side is covered by
``tests/integration/test_vector_store_ingestion.py``.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the shared metadata)
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import (
    VectorStore,
    VectorStoreChunk,
    VectorStoreFile,
    VectorStoreJob,
    VectorStoreJobStatus,
    VectorStoreLeftover,
    VectorStoreReindex,
)
from gateway.repositories.vector_stores import RemovalDatabase
from gateway.repositories.vector_stores.vector_store_chunk_repository import VectorStoreChunkRepository
from gateway.repositories.vector_stores.vector_store_file_repository import VectorStoreFileRepository
from gateway.repositories.vector_stores.vector_store_job_repository import VectorStoreJobRepository
from gateway.repositories.vector_stores.vector_store_leftover_repository import VectorStoreLeftoverRepository
from gateway.repositories.vector_stores.vector_store_repository import VectorStoreRepository

_NOW = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)
_LEASE = timedelta(minutes=5)


@pytest_asyncio.fixture
async def engine(tmp_path: Path) -> AsyncIterator[AsyncEngine]:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'jobs.db'}", connect_args={"timeout": 30})
    async with engine.begin() as connection:
        for table in (VectorStoreJob.__table__, VectorStoreReindex.__table__):
            await connection.run_sync(table.create)  # type: ignore[attr-defined]
    yield engine
    await engine.dispose()


async def _add(engine: AsyncEngine, **values: object) -> uuid.UUID:
    job_id = uuid.uuid4()
    async with AsyncSession(engine) as session, session.begin():
        session.add(VectorStoreJob(id=job_id, vector_store_id="vs_1", file_id=f"file-{job_id.hex}", **values))
    return job_id


async def _claim(engine: AsyncEngine, worker: str, cap: int = 0) -> uuid.UUID | None:
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with sessions() as session:
        uow = UnitOfWork(session)
        async with uow:
            job = await VectorStoreJobRepository(uow).claim_next(
                worker=worker, now=_NOW, lease_expired_before=_NOW - _LEASE, workspace_cap=cap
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


@pytest.mark.parametrize(
    ("status", "attempts", "checkpoint", "carries_on"),
    [
        pytest.param("running", 2, {"next_ordinal": 1, "claim": 2}, True, id="its worker died"),
        pytest.param("running", 2, {"next_ordinal": 1, "claim": 1}, False, id="an older version took it and died"),
        pytest.param("running", 2, {"next_ordinal": 1}, False, id="an older version wrote to it and died"),
        pytest.param("running", 1, None, False, id="an older version died before writing"),
        pytest.param("queued", 1, {"next_ordinal": 1}, True, id="an older version put it back"),
        pytest.param("queued", 0, None, True, id="nobody took it yet"),
    ],
)
@pytest.mark.asyncio
async def test_a_job_whose_worker_died_on_an_older_version_starts_over_on_sqlite(
    engine: AsyncEngine, status: str, attempts: int, checkpoint: dict[str, int] | None, carries_on: bool
) -> None:
    generation, long_ago = uuid.uuid4(), _NOW - timedelta(hours=2)
    await _add(
        engine,
        status=status,
        attempts=attempts,
        checkpoint=checkpoint,
        generation=generation,
        run_after=long_ago,
        heartbeat_at=long_ago if status == "running" else None,
    )
    assert await _claim(engine, "worker") is not None
    async with AsyncSession(engine) as session:
        job = (await session.execute(select(VectorStoreJob))).scalar_one()
    kept = (checkpoint or {}).get("next_ordinal") if carries_on else None
    assert job.checkpoint is not None
    assert (job.generation == generation, job.checkpoint.get("next_ordinal")) == (carries_on, kept)
    assert job.checkpoint["claim"] == job.attempts


@pytest.mark.parametrize("below_cap", [0, 1])
@pytest.mark.parametrize("status", [VectorStoreJobStatus.QUEUED, VectorStoreJobStatus.RUNNING])
@pytest.mark.asyncio
async def test_a_claim_reads_its_partial_index_on_sqlite(
    engine: AsyncEngine, status: VectorStoreJobStatus, below_cap: int
) -> None:
    query = VectorStoreJobRepository.claim_probe(
        status, now=_NOW, lease_expired_before=_NOW - _LEASE, below_cap=below_cap
    )
    compiled = query.compile(dialect=engine.dialect)
    async with engine.connect() as connection:
        # Compiled as it is sent, so a status passed as a parameter, which no partial index serves, would show.
        values = tuple(str(compiled.params[name]) for name in compiled.positiontup or [])
        rows = await connection.exec_driver_sql(f"EXPLAIN QUERY PLAN {compiled}", values)
        plan = [row.detail for row in rows]
    assert f"SEARCH vector_store_jobs USING INDEX ix_vector_store_jobs_{status.value}" in plan[0], plan
    assert "USE TEMP B-TREE FOR ORDER BY" not in plan, plan


@pytest.mark.asyncio
async def test_a_workspace_at_its_cap_waits_behind_the_others_on_sqlite(engine: AsyncEngine) -> None:
    """A job with no workspace is under no cap, and one at its cap is still taken once nothing else waits."""
    full, other = uuid.uuid4(), uuid.uuid4()
    await _add(engine, workspace_id=full, status="running", attempts=1, heartbeat_at=_NOW)
    capped = await _add(engine, workspace_id=full, run_after=_NOW - timedelta(hours=3))
    without = await _add(engine, run_after=_NOW - timedelta(hours=2))
    below = await _add(engine, workspace_id=other, run_after=_NOW - timedelta(hours=1))

    assert [await _claim(engine, "w", cap=1) for _ in range(4)] == [without, below, capped, None]


async def _second_waits(engine: AsyncEngine, read: Any, change: Any) -> Any:
    """Hold ``read`` in one transaction, start it in a second, then ``change`` and commit the first.

    Returns what the second read, which must come after the first's commit.
    """
    sessions = async_sessionmaker(engine, expire_on_commit=False)

    async def second() -> Any:
        async with sessions() as session:
            uow = UnitOfWork(session)
            async with uow:
                return await read(uow)

    async with sessions() as session:
        first = UnitOfWork(session)
        async with first:
            assert await read(first) is not None
            waiting = asyncio.create_task(second())
            await asyncio.sleep(0.3)
            assert not waiting.done()
            await change(first)
    return await asyncio.wait_for(waiting, 10)


@pytest.mark.asyncio
async def test_a_held_job_is_not_read_by_a_second_worker_until_the_first_commits_on_sqlite(
    engine: AsyncEngine,
) -> None:
    job_id = await _add(engine, status="running", attempts=1, run_after=_NOW)

    async def read(uow: UnitOfWork) -> VectorStoreJob | None:
        return await VectorStoreJobRepository(uow).held(job_id, 1)

    async def finish(uow: UnitOfWork) -> None:
        assert await VectorStoreJobRepository(uow).settle(job_id, 1, {"status": "succeeded"})

    # The second sees the job finished, so no longer held by attempt 1, rather than the state it had before.
    assert await _second_waits(engine, read, finish) is None


@pytest.mark.asyncio
async def test_a_worker_whose_lease_was_taken_cannot_settle_the_job_on_sqlite(engine: AsyncEngine) -> None:
    long_ago = _NOW - timedelta(hours=1)
    job_id = await _add(
        engine, status="running", attempts=1, claimed_by="slow", claimed_at=long_ago, heartbeat_at=long_ago
    )
    assert await _claim(engine, "taker") == job_id

    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with sessions() as session:
        uow = UnitOfWork(session)
        async with uow:
            settled = await VectorStoreJobRepository(uow).settle(job_id, 1, {"status": "failed", "last_error": "late"})
    assert settled is False
    async with AsyncSession(engine) as session:
        job = (await session.execute(select(VectorStoreJob))).scalar_one()
    assert (job.status, job.attempts, job.claimed_by, job.last_error) == ("running", 2, "taker", None)


@pytest.mark.asyncio
async def test_the_store_and_attachment_locks_hold_on_sqlite(tmp_path: Path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'stores.db'}", connect_args={"timeout": 30})
    try:
        async with engine.begin() as connection:
            await connection.run_sync(SQLModel.metadata.create_all)
        async with AsyncSession(engine) as session, session.begin():
            session.add(
                VectorStore(id="vs_1", workspace_id=uuid.uuid4(), name="n", collection_name="c", embedding_model="m")
            )
            session.add(
                VectorStoreFile(vector_store_id="vs_1", file_id="file-1", status="in_progress", chunking_strategy={})
            )

        async def read_file(uow: UnitOfWork) -> str | None:
            row = await VectorStoreFileRepository(uow).in_store_locked("vs_1", "file-1")
            return None if row is None else row.status

        async def fail_file(uow: UnitOfWork) -> None:
            row = await VectorStoreFileRepository(uow).in_store_locked("vs_1", "file-1")
            assert row is not None
            row.status = "failed"

        assert await _second_waits(engine, read_file, fail_file) == "failed"

        async def read_store(uow: UnitOfWork) -> str | None:
            store = await VectorStoreRepository(uow).by_id_held("vs_1")
            return None if store is None else store.name

        async def rename(uow: UnitOfWork) -> None:
            store = await VectorStoreRepository(uow).by_id_held("vs_1")
            assert store is not None
            store.name = "renamed"

        assert await _second_waits(engine, read_store, rename) == "renamed"
    finally:
        await engine.dispose()


@pytest_asyncio.fixture
async def workspaces(engine: AsyncEngine) -> tuple[AsyncEngine, uuid.UUID, uuid.UUID]:
    """Two workspaces, whose stores ``vs_a`` and ``vs_b`` the jobs below name, for the per-workspace cap."""
    return engine, uuid.uuid4(), uuid.uuid4()


async def _add_to(engine: AsyncEngine, workspace_id: uuid.UUID, **values: object) -> uuid.UUID:
    job_id = uuid.uuid4()
    async with AsyncSession(engine) as session, session.begin():
        session.add(
            VectorStoreJob(
                id=job_id,
                vector_store_id=f"vs_{workspace_id.hex[:8]}",
                workspace_id=workspace_id,
                file_id=f"file-{job_id.hex}",
                **values,
            )
        )
    return job_id


async def _claim_capped(engine: AsyncEngine, worker: str, cap: int) -> uuid.UUID | None:
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with sessions() as session:
        uow = UnitOfWork(session)
        async with uow:
            job = await VectorStoreJobRepository(uow).claim_next(
                worker=worker, now=_NOW, lease_expired_before=_NOW - _LEASE, workspace_cap=cap
            )
            return None if job is None else job.id


def _running(heartbeat_at: datetime = _NOW) -> dict[str, object]:
    return {
        "status": "running",
        "attempts": 1,
        "claimed_by": "busy",
        "claimed_at": heartbeat_at,
        "heartbeat_at": heartbeat_at,
    }


@pytest.mark.asyncio
async def test_a_workspace_at_its_cap_is_skipped_for_another_workspaces_younger_job_on_sqlite(
    workspaces: tuple[AsyncEngine, uuid.UUID, uuid.UUID],
) -> None:
    engine, first, second = workspaces
    await _add_to(engine, first, **_running())
    older = await _add_to(engine, first, run_after=_NOW - timedelta(hours=1))
    younger = await _add_to(engine, second, run_after=_NOW - timedelta(minutes=1))

    assert await _claim_capped(engine, "worker", cap=1) == younger
    # Nothing else waits now, so a free worker takes the capped workspace's job rather than sit idle.
    assert await _claim_capped(engine, "worker", cap=1) == older


@pytest.mark.asyncio
async def test_a_lone_workspace_uses_every_worker_on_sqlite(
    workspaces: tuple[AsyncEngine, uuid.UUID, uuid.UUID],
) -> None:
    engine, first, _second = workspaces
    waiting = [await _add_to(engine, first, run_after=_NOW - timedelta(minutes=m)) for m in (3, 2, 1)]

    claims = await asyncio.gather(*(_claim_capped(engine, f"worker-{n}", cap=1) for n in range(3)))

    assert sorted(claims, key=str) == sorted(waiting, key=str)


@pytest.mark.asyncio
async def test_once_another_workspace_queues_a_file_it_is_claimed_next_on_sqlite(
    workspaces: tuple[AsyncEngine, uuid.UUID, uuid.UUID],
) -> None:
    """It waits for no more than a worker coming free, not for the busy workspace's backlog."""
    engine, first, second = workspaces
    for minutes in (50, 40, 30, 20):
        await _add_to(engine, first, run_after=_NOW - timedelta(minutes=minutes))
    assert await _claim_capped(engine, "worker-1", cap=1) is not None
    assert await _claim_capped(engine, "worker-2", cap=1) is not None
    arrived = await _add_to(engine, second, run_after=_NOW - timedelta(seconds=1))

    assert await _claim_capped(engine, "worker-3", cap=1) == arrived


@pytest.mark.asyncio
async def test_a_job_whose_lease_ran_out_does_not_count_against_the_cap_on_sqlite(
    workspaces: tuple[AsyncEngine, uuid.UUID, uuid.UUID],
) -> None:
    engine, first, second = workspaces
    await _add_to(engine, first, **_running(_NOW - timedelta(hours=1)))
    mine = await _add_to(engine, first, run_after=_NOW - timedelta(hours=2))
    theirs = await _add_to(engine, second, run_after=_NOW - timedelta(minutes=1))

    # The dead worker's job holds no place, so the first workspace's older job still comes before the second's.
    assert await _claim_capped(engine, "worker", cap=1) == mine
    assert await _claim_capped(engine, "worker", cap=1) == theirs


@pytest.mark.asyncio
async def test_no_cap_claims_as_before_on_sqlite(workspaces: tuple[AsyncEngine, uuid.UUID, uuid.UUID]) -> None:
    engine, first, second = workspaces
    await _add_to(engine, first, **_running())
    older = await _add_to(engine, first, run_after=_NOW - timedelta(hours=1))
    younger = await _add_to(engine, second, run_after=_NOW - timedelta(minutes=1))

    assert await _claim_capped(engine, "worker", cap=0) == older
    assert await _claim_capped(engine, "worker", cap=0) == younger


@pytest.mark.asyncio
async def test_workers_claiming_at_once_never_pass_the_cap_while_others_wait_on_sqlite(
    workspaces: tuple[AsyncEngine, uuid.UUID, uuid.UUID],
) -> None:
    """Claims take turns on SQLite's one write lock, so each sees the last one's claim."""
    engine, first, second = workspaces
    busy = {await _add_to(engine, first, run_after=_NOW - timedelta(hours=1, minutes=m)) for m in range(4)}
    other = {await _add_to(engine, second, run_after=_NOW - timedelta(minutes=m + 1)) for m in range(4)}

    claims = await asyncio.gather(*(_claim_capped(engine, f"worker-{n}", cap=2) for n in range(4)))

    assert len(busy & set(claims)) == 2
    assert len(other & set(claims)) == 2


@pytest.mark.asyncio
async def test_kept_chunks_due_on_a_database_passed_over_wait_behind_the_others_on_sqlite(tmp_path: Path) -> None:
    connected = uuid.uuid4()
    stores: list[tuple[str, uuid.UUID | None]] = [
        ("vs_connected", connected),
        ("vs_deployment", None),
        ("vs_other", uuid.uuid4()),
    ]
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'kept.db'}")
    async with engine.begin() as connection:
        await connection.run_sync(SQLModel.metadata.create_all)
    async with AsyncSession(engine) as session, session.begin():
        for minutes, (store_id, connection_id) in enumerate(stores):
            session.add(
                VectorStore(
                    id=store_id,
                    workspace_id=uuid.uuid4(),
                    name=store_id,
                    embedding_model="m",
                    collection_name=store_id,
                    connection_id=connection_id,
                )
            )
            session.add(
                VectorStoreJob(
                    vector_store_id=store_id,
                    file_id="file-1",
                    status=VectorStoreJobStatus.FAILED,
                    kept_until=_NOW - timedelta(hours=1) + timedelta(minutes=minutes),
                )
            )
    found: list[str | None] = []
    try:
        for passing_over in ([], [connected], [None], [connected, None]):
            async with AsyncSession(engine) as session:
                uow = UnitOfWork(session)
                async with uow:
                    due = await VectorStoreJobRepository(uow).next_kept_due(_NOW, passing_over=passing_over)
                    found.append(None if due is None else due[1])
    finally:
        await engine.dispose()

    assert found == ["vs_connected", "vs_deployment", "vs_connected", "vs_other"]


@pytest.mark.asyncio
async def test_recording_more_chunk_ids_than_sqlite_binds_in_one_statement_replaces_them(tmp_path: Path) -> None:
    """SQLite takes at most 32766 bound values in one statement, so a long ``IN`` list is sent in slices."""
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'chunks.db'}")
    async with engine.begin() as connection:
        await connection.run_sync(lambda sync: VectorStoreChunk.__table__.create(sync))  # type: ignore[attr-defined]
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    ids = [(f"chunk-{n}", n) for n in range(40_000)]
    first, second = uuid.uuid4(), uuid.uuid4()
    try:
        for generation in (first, second):
            async with sessions() as session:
                uow = UnitOfWork(session)
                async with uow:
                    await VectorStoreChunkRepository(uow).record("vs_1", "file-1", 1, generation, ids)
        async with AsyncSession(engine) as session:
            rows = (await session.execute(select(VectorStoreChunk.generation))).scalars().all()
    finally:
        await engine.dispose()

    assert len(rows) == len(ids)
    assert set(rows) == {second}


_CONNECTION, _OTHER_CONNECTION, _COPY = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
_AT = {"provider": "qdrant", "api_base": "https://qdrant.example.com:6333"}
_ELSEWHERE = {"provider": "qdrant", "api_base": "https://other.example.com:6333"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("working", "waiting", "claimed"),
    [
        pytest.param(
            {"connection_id": _CONNECTION, **_AT},
            {"connection_id": _CONNECTION, "kept_database_id": _COPY, **_AT},
            False,
            id="its kept copy, once the connection is deleted",
        ),
        pytest.param(
            {"connection_id": _CONNECTION, **_AT},
            {"connection_id": _OTHER_CONNECTION, **_AT},
            False,
            id="another connection to the same address",
        ),
        pytest.param(
            {"connection_id": _CONNECTION, **_AT},
            {"connection_id": _CONNECTION},
            False,
            id="an older record of it with no address",
        ),
        pytest.param(
            {"connection_id": _CONNECTION},
            {"connection_id": _CONNECTION, **_AT},
            False,
            id="its address, while an older record is worked",
        ),
        pytest.param(
            {"connection_id": _CONNECTION, **_AT},
            {"connection_id": _CONNECTION, **_ELSEWHERE},
            True,
            id="the address the connection moved to",
        ),
        pytest.param(
            {"connection_id": _CONNECTION},
            {"connection_id": _OTHER_CONNECTION},
            True,
            id="another connection, neither address known",
        ),
        pytest.param(
            {"connection_id": _CONNECTION, **_AT},
            {"operator_database": "qdrant:name=main", "provider": "qdrant"},
            True,
            id="the deployment's",
        ),
        pytest.param(
            {"operator_database": "qdrant:name=main", "provider": "qdrant"},
            {"connection_id": _CONNECTION, **_AT},
            True,
            id="a connection's, while the deployment's is worked",
        ),
        pytest.param(
            {"operator_database": "qdrant:name=main", "provider": "qdrant"},
            {"operator_database": "qdrant:0123abcd", "provider": "qdrant"},
            False,
            id="the deployment's under its earlier name",
        ),
    ],
)
async def test_a_removal_on_a_server_being_worked_is_passed_over_on_sqlite(
    tmp_path: Path, working: dict[str, Any], waiting: dict[str, Any], claimed: bool
) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'leftovers.db'}")
    async with engine.begin() as connection:
        await connection.run_sync(lambda sync: VectorStoreLeftover.__table__.create(sync))  # type: ignore[attr-defined]
    async with AsyncSession(engine) as session, session.begin():
        session.add(
            VectorStoreLeftover(
                workspace_id=uuid.uuid4(),
                vector_store_id="vs_waiting",
                collection_names=[],
                run_after=_NOW - timedelta(hours=1),
                **waiting,
            )
        )
    fields = ("connection_id", "operator_database", "kept_database_id", "provider", "api_base")
    busy = [RemovalDatabase(**{field: working.get(field) for field in fields})]
    try:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            uow = UnitOfWork(session)
            async with uow:
                leftovers = VectorStoreLeftoverRepository(uow)
                assert await leftovers.any_due(_NOW)
                assert await leftovers.any_due(_NOW, busy=busy) is claimed
                rows = await leftovers.claim_due(_NOW, held_until=lambda _: _NOW, busy=busy)
    finally:
        await engine.dispose()

    assert [row.vector_store_id for row in rows] == (["vs_waiting"] if claimed else [])


@pytest.mark.asyncio
async def test_a_removal_brings_along_no_record_of_its_store_on_a_busy_server_on_sqlite(tmp_path: Path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'leftovers.db'}")
    async with engine.begin() as connection:
        await connection.run_sync(lambda sync: VectorStoreLeftover.__table__.create(sync))  # type: ignore[attr-defined]
    async with AsyncSession(engine) as session, session.begin():
        for file_id, where in (("free", _ELSEWHERE), ("busy", _AT), ("free-too", _ELSEWHERE)):
            session.add(
                VectorStoreLeftover(
                    workspace_id=uuid.uuid4(),
                    vector_store_id="vs_1",
                    file_id=file_id,
                    connection_id=_CONNECTION,
                    collection_names=[],
                    run_after=_NOW - timedelta(hours=1 if file_id == "free" else 0),
                    **where,
                )
            )
    busy = [RemovalDatabase(_OTHER_CONNECTION, None, None, **_AT)]
    try:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            uow = UnitOfWork(session)
            async with uow:
                rows = await VectorStoreLeftoverRepository(uow).claim_due(
                    _NOW, held_until=lambda _: _NOW, batch=10, busy=busy
                )
    finally:
        await engine.dispose()

    assert {row.file_id for row in rows} == {"free", "free-too"}
