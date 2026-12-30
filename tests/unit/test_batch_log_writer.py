"""The batch writer keeps rows it could not write the first time, and drains on stop."""

import asyncio
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the metadata)
from gateway.metrics import REGISTRY
from gateway.models.usage import UsageLog
from gateway.services import log_writer as log_writer_module
from gateway.services.log_writer import BatchLogWriter, SingleLogWriter

_RESET = OperationalError("INSERT", None, Exception("connection reset"))
# asyncpg's refused and reset connections reach the caller unwrapped.
_REFUSED = ConnectionRefusedError("connection refused")
_UNREACHABLE = pytest.mark.parametrize("error", [_RESET, _REFUSED], ids=["wrapped", "bare"])


class _FlakySession:
    """Fails the first ``failures`` commits, and any commit holding a row in ``poison``."""

    def __init__(self, store: "_Store") -> None:
        self._store = store
        self._pending: list[Any] = []

    def add_all(self, rows: Any) -> None:
        self._pending.extend(rows)

    async def rollback(self) -> None:
        self._pending.clear()

    async def scalars(self, statement: Any) -> list[str]:
        return []

    def add(self, row: Any) -> None:
        self._pending.append(row)

    async def commit(self) -> None:
        self._store.commits += 1
        if self._store.hold_first_commit:
            self._store.hold_first_commit = False
            self._store.entered.set()
            await self._store.release.wait()
        if self._store.failures > 0 and self._store.commits > self._store.after:
            self._store.failures -= 1
            raise self._store.error
        if any(row in self._store.poison for row in self._pending):
            raise IntegrityError("INSERT", None, Exception("violates a constraint"))
        self._store.written.extend(self._pending)


class _Store:
    def __init__(
        self, failures: int = 0, poison: tuple[Any, ...] = (), error: Exception = _RESET, after: int = 0
    ) -> None:
        self.failures = failures
        # Commits that go through before the failures start.
        self.after = after
        self.error = error
        self.poison = poison
        self.commits = 0
        self.written: list[Any] = []
        # Holds the first commit open, so a row can be handed over while it runs.
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.hold_first_commit = False


def _install(monkeypatch: pytest.MonkeyPatch, store: _Store) -> None:
    @asynccontextmanager
    async def _session() -> AsyncIterator[_FlakySession]:
        yield _FlakySession(store)

    monkeypatch.setattr(log_writer_module, "create_log_session", _session)


def _rows(n: int) -> list[UsageLog]:
    return [UsageLog(endpoint="/v1/chat/completions", model="m", provider="p") for _ in range(n)]


@pytest.mark.asyncio
@_UNREACHABLE
async def test_a_failed_flush_is_retried(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    store = _Store(failures=2, error=error)
    _install(monkeypatch, store)
    rows = _rows(3)

    await BatchLogWriter(retries=3, retry_backoff=0)._flush(rows)

    assert store.written == rows


@pytest.mark.asyncio
async def test_a_row_the_database_refuses_does_not_take_its_batch_with_it(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _rows(3)
    store = _Store(poison=(rows[1],))
    _install(monkeypatch, store)

    await BatchLogWriter(retries=1, retry_backoff=0)._flush(rows)

    assert store.written == [rows[0], rows[2]]


@pytest.mark.asyncio
async def test_stop_writes_everything_queued(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _Store()
    _install(monkeypatch, store)
    writer = BatchLogWriter(max_batch=2, flush_interval=60)
    rows = _rows(5)

    await writer.start()
    for row in rows:
        await writer.put(row)
    await writer.stop()

    assert sorted(map(id, store.written)) == sorted(map(id, rows))


@pytest.mark.asyncio
async def test_an_unreachable_database_drops_the_batch_after_its_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """No row-by-row attempts against a database that is down: that would only back the queue up."""
    store = _Store(failures=100)
    _install(monkeypatch, store)

    await BatchLogWriter(retries=2, retry_backoff=0)._flush(_rows(10))

    assert store.commits == 3
    assert store.written == []


@pytest.mark.asyncio
async def test_a_full_queue_drops_the_row_rather_than_blocking_the_request() -> None:
    writer = BatchLogWriter(max_queue=1)
    kept, dropped = _rows(2)
    await writer.put(kept)

    await asyncio.wait_for(writer.put(dropped), timeout=1)

    assert writer._queue.qsize() == 1


@pytest.mark.asyncio
async def test_a_row_accepted_while_stop_flushes_is_written(monkeypatch: pytest.MonkeyPatch) -> None:
    """A request still finishing hands the writer its row mid-drain; accepted means written."""
    store = _Store()
    store.hold_first_commit = True
    _install(monkeypatch, store)
    writer = BatchLogWriter(flush_interval=60, stop_timeout=5)
    first, second = _rows(2)
    await writer.put(first)

    stopping = asyncio.create_task(writer.stop())
    await asyncio.wait_for(store.entered.wait(), timeout=5)
    assert await writer.put(second)
    store.release.set()
    await asyncio.wait_for(stopping, timeout=5)

    assert store.written == [first, second]


async def _until(condition: Callable[[], bool]) -> None:
    while not condition():
        await asyncio.sleep(0.001)


def _written(writer: str = "batch") -> float:
    return REGISTRY.get_sample_value("gateway_usage_log_rows_total", {"writer": writer, "result": "written"}) or 0.0


def _dropped(writer: str = "batch") -> float:
    return REGISTRY.get_sample_value("gateway_usage_log_rows_total", {"writer": writer, "result": "dropped"}) or 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize("started", [False, True])
async def test_stop_gives_up_after_its_timeout_and_counts_what_it_was_flushing(
    monkeypatch: pytest.MonkeyPatch, started: bool
) -> None:
    """Rows already off the queue when the timeout hits are dropped too, so the metric counts them."""
    store = _Store(failures=100)
    _install(monkeypatch, store)
    writer = BatchLogWriter(flush_interval=0.01, retries=50, retry_backoff=1, stop_timeout=0.2)
    await writer.put(_rows(1)[0])
    if started:
        await writer.start()
        # Until the loop has tried the row and is backing off: a fixed sleep that
        # ran short would leave it on the queue, the unstarted case over again.
        await asyncio.wait_for(_until(lambda: store.commits >= 1), timeout=5)
    before = _dropped()

    await asyncio.wait_for(writer.stop(), timeout=5)

    assert store.written == []
    assert _dropped() - before == 1


@pytest.mark.asyncio
async def test_a_row_put_after_stop_is_refused_rather_than_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stopped writer has no drain left, so it must refuse the row instead of accepting it and losing it."""
    store = _Store()
    _install(monkeypatch, store)
    writer = BatchLogWriter(flush_interval=60)
    await writer.start()

    await asyncio.wait_for(writer.stop(), timeout=5)
    before = _dropped()
    late = _rows(1)[0]

    accepted = await writer.put(late)

    assert accepted is False
    assert store.written == []
    assert _dropped() - before == 1


@pytest.mark.asyncio
async def test_a_writer_that_stopped_without_starting_refuses_a_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """A writer with no drain left to run, which is every writer stop returns, refuses the row."""
    store = _Store()
    _install(monkeypatch, store)
    writer = BatchLogWriter(flush_interval=60)
    await asyncio.wait_for(writer.stop(), timeout=5)
    before = _dropped()

    assert await writer.put(_rows(1)[0]) is False
    assert store.written == []
    assert _dropped() - before == 1


@pytest.mark.asyncio
async def test_a_restarted_writer_accepts_rows_again(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _Store()
    _install(monkeypatch, store)
    writer = BatchLogWriter(flush_interval=60)
    await writer.start()
    await writer.stop()

    await writer.start()
    row = _rows(1)[0]
    assert await writer.put(row) is True
    await writer.stop()

    assert store.written == [row]


@pytest.mark.asyncio
async def test_stop_does_not_wait_out_an_idle_flush_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _Store()
    _install(monkeypatch, store)
    writer = BatchLogWriter(flush_interval=60)
    await writer.start()
    await asyncio.sleep(0)  # let the loop start waiting on the empty queue
    row = _rows(1)[0]
    await writer.put(row)
    await asyncio.sleep(0)

    await asyncio.wait_for(writer.stop(), timeout=5)

    assert store.written == [row]


@pytest.mark.asyncio
async def test_a_deadline_that_lands_mid_flush_also_ends_the_drain(monkeypatch: pytest.MonkeyPatch) -> None:
    """The loop swallows the deadline's cancellation, so the drain must not carry on writing the queue."""
    store = _Store(failures=100)
    _install(monkeypatch, store)
    writer = BatchLogWriter(flush_interval=0.01, max_batch=1, retries=50, retry_backoff=1, stop_timeout=0.2)
    first, second = _rows(2)
    await writer.put(first)
    await writer.start()
    await asyncio.wait_for(_until(lambda: store.commits >= 1), timeout=5)
    await writer.put(second)
    before = _dropped()

    await asyncio.wait_for(writer.stop(), timeout=5)

    assert store.written == []
    assert _dropped() - before == 2


@pytest.mark.asyncio
async def test_a_connection_lost_while_salvaging_drops_that_row_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _rows(3)
    # The first row's write and each retry of it.
    store = _Store(failures=4, error=_REFUSED)
    _install(monkeypatch, store)
    before = _dropped()

    await BatchLogWriter(retries=3, retry_backoff=0)._salvage(rows)

    assert store.written == rows[1:]
    assert _dropped() - before == 1


@pytest.mark.asyncio
@_UNREACHABLE
async def test_an_inline_write_retries_transient_database_errors(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    store = _Store(failures=2, error=error)
    _install(monkeypatch, store)
    row = _rows(1)[0]
    written = _written("single")
    dropped = _dropped("single")

    assert await SingleLogWriter(retries=3, retry_backoff=0).put(row) is True
    assert store.commits == 3
    assert store.written == [row]
    assert _written("single") - written == 1
    assert _dropped("single") - dropped == 0


@pytest.mark.asyncio
async def test_an_inline_write_does_not_retry_a_refused_row(monkeypatch: pytest.MonkeyPatch) -> None:
    row = _rows(1)[0]
    store = _Store(poison=(row,))
    _install(monkeypatch, store)
    dropped = _dropped("single")

    assert await SingleLogWriter(retries=3, retry_backoff=0).put(row) is False
    assert store.commits == 1
    assert store.written == []
    assert _dropped("single") - dropped == 1


@pytest.mark.asyncio
@_UNREACHABLE
async def test_an_inline_write_the_database_cannot_take_is_reported_as_dropped(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    store = _Store(failures=100, error=error)
    _install(monkeypatch, store)
    before = _dropped("single")

    assert await SingleLogWriter(retries=2, retry_backoff=0).put(_rows(1)[0]) is False
    assert store.commits == 3
    assert _dropped("single") - before == 1


class _LosingSession(AsyncSession):
    """Fails its first ``failures`` commits after the rows are flushed, keeping them first when ``lands``."""

    failures = 0
    lands = False
    error: Exception = _RESET

    async def commit(self) -> None:
        cls = type(self)
        if not cls.failures:
            await super().commit()
            return
        cls.failures -= 1
        await (super().commit() if cls.lands else self.flush())
        raise cls.error


@pytest.mark.asyncio
@_UNREACHABLE
@pytest.mark.parametrize("lands", [False, True], ids=["lost", "landed"])
async def test_rows_of_a_failed_commit_are_stored_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: Exception, lands: bool
) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'writer.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    monkeypatch.setattr(_LosingSession, "failures", 1)
    monkeypatch.setattr(_LosingSession, "lands", lands)
    monkeypatch.setattr(_LosingSession, "error", error)
    factory = async_sessionmaker(engine, class_=_LosingSession, expire_on_commit=False)

    @asynccontextmanager
    async def _session() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            yield session

    monkeypatch.setattr(log_writer_module, "create_log_session", _session)
    written = _written()

    rows = _rows(3)
    for row in rows:
        row.workspace_id, row.status = uuid.uuid4(), "success"

    await BatchLogWriter(retry_backoff=0)._flush(rows)

    async with async_sessionmaker(engine)() as db:
        stored = await db.scalar(select(func.count()).select_from(UsageLog))
    await engine.dispose()
    assert (stored, _written() - written) == (3, 3)


@pytest.mark.asyncio
@_UNREACHABLE
async def test_rows_written_one_at_a_time_are_retried_through_a_short_outage(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    refused, first, second = _rows(3)
    # The batch is refused and so is the first row; the outage starts on the next one.
    store = _Store(poison=(refused,), failures=2, after=2, error=error)
    _install(monkeypatch, store)

    await BatchLogWriter(retry_backoff=0)._flush([refused, first, second])

    assert store.written == [first, second]


@pytest.mark.asyncio
async def test_a_lasting_outage_is_waited_out_once_and_not_once_per_row(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _rows(5)
    store = _Store(poison=(rows[0],), failures=100, after=2)
    _install(monkeypatch, store)

    await BatchLogWriter(retries=3, retry_backoff=0)._flush(rows)

    assert store.written == []
    # The batch, the refused row, four tries of the next one and one of each after it.
    assert store.commits == 2 + 4 + 3


@pytest.mark.asyncio
@_UNREACHABLE
async def test_the_single_writer_drops_a_row_when_its_rollback_fails_too(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    store = _Store(failures=100, error=error)
    _install(monkeypatch, store)
    monkeypatch.setattr(_FlakySession, "rollback", AsyncMock(side_effect=error))

    assert await SingleLogWriter(retries=1, retry_backoff=0).put(_rows(1)[0]) is False
    assert store.commits == 2


@pytest.mark.asyncio
@_UNREACHABLE
@pytest.mark.parametrize("lands", [False, True], ids=["lost", "landed"])
async def test_an_inline_write_of_a_failed_commit_stores_the_row_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: Exception, lands: bool
) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'single_writer.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    monkeypatch.setattr(_LosingSession, "failures", 1)
    monkeypatch.setattr(_LosingSession, "lands", lands)
    monkeypatch.setattr(_LosingSession, "error", error)
    factory = async_sessionmaker(engine, class_=_LosingSession, expire_on_commit=False)

    @asynccontextmanager
    async def _session() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            yield session

    monkeypatch.setattr(log_writer_module, "create_log_session", _session)
    written = _written("single")

    row = _rows(1)[0]
    row.workspace_id, row.status = uuid.uuid4(), "success"

    assert await SingleLogWriter(retry_backoff=0).put(row) is True

    async with async_sessionmaker(engine)() as db:
        stored = await db.scalar(select(func.count()).select_from(UsageLog))
    await engine.dispose()
    assert (stored, _written("single") - written) == (1, 1)
