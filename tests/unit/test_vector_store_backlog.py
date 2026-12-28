import asyncio
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import event
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import VectorStoreJob, VectorStoreLeftover, VectorStoreReindex
from gateway.services.vector_stores import _backlog
from gateway.services.vector_stores._backlog import Backlog, VectorStoreBacklog, _BacklogCollector

_NOW = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)
_LEASE = timedelta(minutes=5)


def _ago(**since: float) -> datetime:
    return _NOW - timedelta(**since)


async def _read(tmp_path: Path, *rows: Any) -> Backlog:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'backlog.db'}")
    async with engine.begin() as connection:
        for table in (VectorStoreJob.__table__, VectorStoreLeftover.__table__, VectorStoreReindex.__table__):
            await connection.run_sync(table.create)  # type: ignore[attr-defined]
    async with AsyncSession(engine) as session, session.begin():
        session.add_all(rows)

    @asynccontextmanager
    async def units() -> AsyncIterator[UnitOfWork]:
        async with AsyncSession(engine) as session:
            yield UnitOfWork(session)

    try:
        return await VectorStoreBacklog(units, lease=_LEASE, clock=lambda: _NOW).read()
    finally:
        await engine.dispose()


def _job(status: str, *, store: str = "vs_1", **values: Any) -> VectorStoreJob:
    return VectorStoreJob(vector_store_id=store, file_id=f"file-{uuid.uuid4().hex}", status=status, **values)


def _removal(run_after: datetime) -> VectorStoreLeftover:
    return VectorStoreLeftover(
        workspace_id=uuid.uuid4(), vector_store_id="vs_1", collection_names=[], run_after=run_after
    )


@pytest.mark.asyncio
async def test_only_work_a_worker_could_take_now_is_waiting(tmp_path: Path) -> None:
    backlog = await _read(
        tmp_path,
        _job("queued", run_after=_ago(seconds=30)),
        _job("queued", run_after=_ago(seconds=90)),
        _job("queued", run_after=_NOW + timedelta(minutes=1)),
        _job("running", run_after=_ago(hours=3), heartbeat_at=_ago(seconds=10)),
        _job("succeeded", run_after=_ago(hours=5)),
        _job("failed", run_after=_ago(hours=5)),
        _removal(_ago(seconds=20)),
        _removal(_NOW + timedelta(minutes=30)),
    )

    assert backlog == Backlog(
        files_waiting=2,
        files_running=1,
        files_oldest_seconds=90,
        reindex_waiting=0,
        reindex_running=0,
        reindex_oldest_seconds=0,
        removals_waiting=1,
        removals_oldest_seconds=20,
    )


def _run_of(store_id: str, status: str, **values: Any) -> VectorStoreReindex:
    return VectorStoreReindex(
        id=f"vsri_{store_id}",
        vector_store_id=store_id,
        workspace_id=uuid.uuid4(),
        status=status,
        from_index_version=1,
        from_collection="old",
        from_embedding_model="m",
        to_index_version=2,
        to_collection="new",
        to_embedding_model="m2",
        **values,
    )


@pytest.mark.asyncio
async def test_what_a_re_index_keeps_workers_from_taking_is_not_waiting(tmp_path: Path) -> None:
    abandoned: dict[str, Any] = {"run_after": _ago(hours=3), "heartbeat_at": _ago(minutes=7)}
    backlog = await _read(
        tmp_path,
        _run_of("vs_1", "paused"),
        _run_of("vs_2", "in_progress", closing_since=_ago(seconds=10)),
        _job("running", kind="reindex_file", reindex_id="vsri_vs_1", **abandoned),
        _job("running", kind="reindex_file", reindex_id="vsri_vs_1", heartbeat_at=_ago(seconds=10)),
        _job("queued", run_after=_ago(seconds=30), store="vs_2"),
        _job("running", store="vs_2", **abandoned),
        _job("running", heartbeat_at=_ago(seconds=10), store="vs_2"),
    )

    assert backlog == Backlog(0, 1, 0.0, 0, 1, 0.0, 0, 0.0)


@pytest.mark.asyncio
async def test_a_file_whose_worker_died_waits_from_the_end_of_its_lease(tmp_path: Path) -> None:
    backlog = await _read(tmp_path, _job("running", run_after=_ago(hours=3), heartbeat_at=_ago(minutes=7)))

    assert (backlog.files_waiting, backlog.files_running, backlog.files_oldest_seconds) == (1, 0, 120)


@pytest.mark.asyncio
async def test_the_counts_of_one_kind_come_from_one_statement(tmp_path: Path) -> None:
    """Under READ COMMITTED each statement has its own snapshot, so a file claimed between two would count twice."""
    statements: list[str] = []

    def record(_connection: Any, _cursor: Any, statement: str, *_args: Any) -> None:
        if "FROM vector_store_jobs" in statement:
            statements.append(statement)

    event.listen(Engine, "before_cursor_execute", record)
    try:
        await _read(tmp_path, _job("queued", run_after=_ago(seconds=1)))
    finally:
        event.remove(Engine, "before_cursor_execute", record)

    assert len(statements) == 2


@pytest.mark.asyncio
async def test_nothing_waiting_reads_as_zero(tmp_path: Path) -> None:
    assert await _read(tmp_path) == Backlog(0, 0, 0.0, 0, 0, 0.0, 0, 0.0)


def _samples(collector: _BacklogCollector) -> dict[str, float]:
    return {sample.name: sample.value for family in collector.collect() for sample in family.samples}


def test_the_counts_disappear_once_they_are_too_old_to_act_on() -> None:
    now = 1000.0
    collector = _BacklogCollector(lambda: now)
    assert _samples(collector) == {}

    collector.report(Backlog(5, 2, 90.0, 4, 1, 60.0, 3, 20.0), read_at=now)
    now += 60
    assert _samples(collector) == {
        "gateway_vector_store_ingestion_waiting": 5,
        "gateway_vector_store_ingestion_running": 2,
        "gateway_vector_store_ingestion_oldest_waiting_seconds": 90,
        "gateway_vector_store_reindex_waiting": 4,
        "gateway_vector_store_reindex_running": 1,
        "gateway_vector_store_reindex_oldest_waiting_seconds": 60,
        "gateway_vector_store_removals_waiting": 3,
        "gateway_vector_store_removals_oldest_waiting_seconds": 20,
    }

    now += 1
    assert _samples(collector) == {}


@pytest.mark.asyncio
async def test_a_slow_count_is_as_old_as_its_start(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 1000.0
    collector = _BacklogCollector(lambda: now)
    monkeypatch.setattr(_backlog, "BACKLOG_COLLECTOR", collector)
    reported = asyncio.Event()

    async def read(_self: VectorStoreBacklog) -> Backlog:
        nonlocal now
        now += 50
        return Backlog(1, 0, 0.0, 0, 0, 0.0, 0, 0.0)

    async def pause(_seconds: float) -> None:
        reported.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(VectorStoreBacklog, "read", read)
    monkeypatch.setattr(_backlog, "asyncio", SimpleNamespace(sleep=pause))
    backlog = VectorStoreBacklog(lambda: UnitOfWork(None), lease=_LEASE, monotonic=lambda: now)  # type: ignore[arg-type]
    refresher = asyncio.create_task(backlog.refresh())
    async with asyncio.timeout(10):
        await reported.wait()
    refresher.cancel()
    await asyncio.wait({refresher})

    now += 10
    assert _samples(collector)["gateway_vector_store_ingestion_waiting"] == 1
    now += 1
    assert _samples(collector) == {}


@pytest.mark.asyncio
async def test_a_failed_count_is_tried_again(monkeypatch: pytest.MonkeyPatch) -> None:
    collector = _BacklogCollector()
    monkeypatch.setattr(_backlog, "BACKLOG_COLLECTOR", collector)
    monkeypatch.setattr(_backlog, "REFRESH_SECONDS", 0)
    outcomes: list[Any] = [OperationalError("", {}, Exception()), RuntimeError(), Backlog(1, 0, 0.0, 0, 0, 0.0, 0, 0.0)]
    counted = asyncio.Event()

    async def read(_self: VectorStoreBacklog) -> Backlog:
        if not outcomes:
            counted.set()
            await asyncio.Event().wait()
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        assert isinstance(outcome, Backlog)
        return outcome

    monkeypatch.setattr(VectorStoreBacklog, "read", read)
    refresher = asyncio.create_task(VectorStoreBacklog(lambda: UnitOfWork(None), lease=_LEASE).refresh())  # type: ignore[arg-type]
    async with asyncio.timeout(10):
        await counted.wait()
    refresher.cancel()
    await asyncio.wait({refresher})

    assert _samples(collector)["gateway_vector_store_ingestion_waiting"] == 1
