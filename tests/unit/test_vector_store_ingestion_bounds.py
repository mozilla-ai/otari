"""Ingestion's bounds that need no database: its settings, the attributes it stores, and its shutdown timing."""

import asyncio
import concurrent.futures
import logging
import math
import threading
import time
import uuid
import weakref
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, suppress
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import ValidationError

from gateway import main
from gateway.core.settings.vector_stores import VectorStoreSettings
from gateway.log_config import logger as gateway_logger
from gateway.services import file_extractors
from gateway.services.vector_stores import _ingestion
from gateway.services.vector_stores._chunking import Chunk
from gateway.services.vector_stores._reindexing import _content_of


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("vector_store_ingestion_poll_interval_sec", math.inf),
        ("vector_store_ingestion_poll_interval_sec", math.nan),
        ("vector_store_ingestion_poll_interval_sec", 301),
        ("vector_store_ingestion_poll_interval_sec", 0.05),
        ("vector_store_ingestion_max_file_bytes", 1024 * 1024 * 1024 + 1),
        ("vector_store_ingestion_max_chunks_per_file", 200_001),
        ("vector_store_ingestion_lease_sec", 59),
        ("vector_store_ingestion_max_running_per_workspace", -1),
        ("vector_store_ingestion_max_running_per_workspace", 1025),
        ("vector_store_ingestion_lease_sec", 86_401),
        ("vector_store_ingestion_job_timeout_sec", 86_401),
        ("vector_store_ingestion_job_timeout_sec", 59),
        ("vector_store_ingestion_embedding_batch", 0),
        ("vector_store_ingestion_embedding_batch", 2049),
        ("vector_store_ingestion_concurrency", 0),
        ("vector_store_ingestion_concurrency", 33),
        ("vector_store_ingestion_max_file_bytes", 0),
        ("vector_store_ingestion_max_chunks_per_file", 0),
        ("vector_store_ingestion_kept_chunks_days", 0),
        ("vector_store_ingestion_kept_chunks_days", 366),
        ("vector_store_reindex_kept_index_days", 0),
        ("vector_store_reindex_kept_index_days", 366),
        ("vector_store_ingestion_max_attempts", 0),
        ("vector_store_ingestion_max_attempts", 51),
    ],
)
def test_ingestion_durations_are_refused_out_of_bounds(name: str, value: float) -> None:
    with pytest.raises(ValidationError):
        VectorStoreSettings.model_validate({name: value})


@pytest.mark.parametrize(
    ("name", "lowest", "highest"),
    [
        ("poll_interval_sec", 0.1, 300),
        ("lease_sec", 60, 86_400),
        ("job_timeout_sec", 60, 86_400),
        ("max_running_per_workspace", 0, 1024),
        ("max_attempts", 1, 50),
        ("concurrency", 1, 32),
        ("embedding_batch", 1, 2048),
        ("kept_chunks_days", 1, 365),
        ("max_file_bytes", 1, 1024 * 1024 * 1024),
        ("max_chunks_per_file", 1, 200_000),
    ],
)
def test_each_ingestion_setting_takes_its_lowest_and_highest_value(name: str, lowest: float, highest: float) -> None:
    for value in (lowest, highest):
        settings = VectorStoreSettings.model_validate({f"vector_store_ingestion_{name}": value})
        assert getattr(settings, f"vector_store_ingestion_{name}") == value


def test_non_finite_floats_are_not_stored_as_chunk_metadata() -> None:
    stored = _ingestion._storable_attributes({"a": math.nan, "b": math.inf, "c": -math.inf, "d": 1.5, "e": 2})

    assert stored == {"d": 1.5, "e": 2}


def test_a_stopped_worker_settles_and_hands_back_within_the_apps_shutdown_bound() -> None:
    """A write let finish, the hand-back and the heartbeat, one after the other, fit inside what shutdown waits for."""
    total = (
        _ingestion._SETTLE_SECONDS
        + _ingestion._RELEASE_SECONDS
        + 3 * _ingestion._UNWIND_SECONDS
        + _ingestion._DRAIN_SECONDS
    )
    assert total < main._REFRESHER_STOP_TIMEOUT_SECONDS


def test_every_allowed_attempt_count_waits_a_bounded_time_between_tries() -> None:
    """The wait grows by four each try; past the cap it must stay there rather than overflow a timedelta."""
    from datetime import UTC, datetime

    most = VectorStoreSettings.model_fields["vector_store_ingestion_max_attempts"].metadata
    allowed = max(bound.le for bound in most if hasattr(bound, "le"))
    waits = [_ingestion._backoff(attempt) for attempt in range(allowed + 2)]

    assert waits[0] == waits[1] == _ingestion._FIRST_BACKOFF
    assert waits == sorted(waits)
    assert waits[-1] == _ingestion._MAX_BACKOFF
    assert _ingestion._backoff(10**9) == _ingestion._MAX_BACKOFF
    assert datetime(2026, 1, 1, tzinfo=UTC) + waits[-1] > datetime(2026, 1, 1, tzinfo=UTC)


class _NothingToCleanUp:
    async def remove_once(self) -> bool:
        return False

    async def sweep_kept(self) -> bool:
        return False

    async def any_unfinished(self) -> bool:
        return False

    async def any_unremoved(self) -> bool:
        return False


@pytest.mark.asyncio
@pytest.mark.parametrize("hangs", ["remove_once", "sweep_kept"])
async def test_a_cleanup_that_never_returns_holds_up_no_file(hangs: str) -> None:
    hanging, ingested = asyncio.Event(), asyncio.Event()

    class Loop(_NothingToCleanUp):
        async def run_once(self) -> bool:
            await hanging.wait()
            ingested.set()
            return False

    async def hang() -> bool:
        hanging.set()
        await asyncio.sleep(3600)
        return True

    worker = Loop()
    setattr(worker, hangs, hang)
    workers = asyncio.create_task(
        _ingestion.VectorStoreIngestion.run_workers(
            lambda: cast(_ingestion.VectorStoreIngestion, worker), concurrency=1, poll_interval=0.001
        )
    )
    try:
        await asyncio.wait_for(ingested.wait(), timeout=10)
    finally:
        workers.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(workers, timeout=10)


@pytest.mark.asyncio
async def test_two_removals_run_at_once_on_one_worker_that_knows_what_both_work_on() -> None:
    removing: list[object] = []
    both = asyncio.Event()

    class Loop(_NothingToCleanUp):
        async def run_once(self) -> bool:
            return False

        async def remove_once(self) -> bool:
            removing.append(self)
            if len(removing) == 2:
                both.set()
            await asyncio.Event().wait()
            return True

    workers = asyncio.create_task(
        _ingestion.VectorStoreIngestion.run_workers(
            lambda: cast(_ingestion.VectorStoreIngestion, Loop()), concurrency=1, poll_interval=0.001
        )
    )
    try:
        await asyncio.wait_for(both.wait(), timeout=10)
    finally:
        workers.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(workers, timeout=10)

    assert len(removing) == 2
    assert removing[0] is removing[1]


@pytest.mark.asyncio
async def test_kept_chunks_are_looked_for_seldom_and_a_backlog_is_cleared_at_once() -> None:
    looks = {"ingestion": 0, "kept": 0}
    polled = asyncio.Event()

    class Loop(_NothingToCleanUp):
        async def run_once(self) -> bool:
            looks["ingestion"] += 1
            if looks["ingestion"] == 50:
                polled.set()
            return False

        async def sweep_kept(self) -> bool:
            looks["kept"] += 1
            return looks["kept"] < 4

    workers = asyncio.create_task(
        _ingestion.VectorStoreIngestion.run_workers(
            lambda: cast(_ingestion.VectorStoreIngestion, Loop()), concurrency=1, poll_interval=0.001
        )
    )
    try:
        await asyncio.wait_for(polled.wait(), timeout=10)
    finally:
        workers.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(workers, timeout=10)

    assert looks["kept"] == 4


@pytest.mark.asyncio
async def test_stopping_the_workers_waits_for_every_loop_to_unwind() -> None:
    """Shutdown goes on to close the engine once this returns, so no loop may still be inside a transaction then.

    One loop takes a moment to unwind, as closing a database connection does; the other unwinds at once.
    """
    import asyncio

    entered: list[str] = []
    unwound: list[str] = []
    all_in = asyncio.Event()

    class Loop(_NothingToCleanUp):
        def __init__(self, name: str, unwinding: float) -> None:
            self.name, self.unwinding = name, unwinding

        async def run_once(self) -> bool:
            entered.append(self.name)
            if len(entered) == 2:
                all_in.set()
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                await asyncio.sleep(self.unwinding)
                unwound.append(self.name)
                raise
            return True

    loops = iter([Loop("slow", 0.2), Loop("fast", 0), Loop("cleanup", 0)])
    workers = asyncio.create_task(
        _ingestion.VectorStoreIngestion.run_workers(
            lambda: cast(_ingestion.VectorStoreIngestion, next(loops)), concurrency=2, poll_interval=0.001
        )
    )
    await asyncio.wait_for(all_in.wait(), timeout=10)

    workers.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(workers, timeout=10)

    assert sorted(unwound) == ["fast", "slow"]


@pytest.mark.asyncio
async def test_a_step_stopped_past_its_settle_time_has_unwound_when_the_caller_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A write or ending still running when its settle time is up is stopped, and given time to close its
    transaction before the caller goes on, as shutdown then closes the engine."""
    monkeypatch.setattr(_ingestion, "_SETTLE_SECONDS", 0.01)
    started = asyncio.Event()
    unwound: list[bool] = []

    async def step() -> None:
        started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            await asyncio.sleep(0.05)  # as closing a connection takes a moment
            unwound.append(True)
            raise

    caller = asyncio.ensure_future(_ingestion._settled(step()))
    await asyncio.wait_for(started.wait(), 10)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller

    assert unwound == [True]


@pytest.mark.asyncio
async def test_a_step_left_unwinding_finishes_before_the_workers_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shutdown closes the engine and the database clients once the workers stop, so a step the loop stopped
    and left unwinding past its settle time must be done by then, not still using them."""
    monkeypatch.setattr(_ingestion, "_SETTLE_SECONDS", 0.01)
    monkeypatch.setattr(_ingestion, "_UNWIND_SECONDS", 0.01)
    started = asyncio.Event()
    engine = {"closed": False}
    used_after_close: list[str] = []
    finished: list[str] = []

    async def ending() -> None:
        started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            await asyncio.sleep(0.2)  # rolling back and closing its connection
            if engine["closed"]:
                used_after_close.append("ending")
            finished.append("ending")
            raise

    class Loop(_NothingToCleanUp):
        async def run_once(self) -> bool:
            await _ingestion._settled(ending())
            return True

    workers = asyncio.create_task(
        _ingestion.VectorStoreIngestion.run_workers(
            lambda: cast(_ingestion.VectorStoreIngestion, Loop()), concurrency=1, poll_interval=0.001
        )
    )
    await asyncio.wait_for(started.wait(), timeout=10)
    workers.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(workers, timeout=10)
    engine["closed"] = True
    await asyncio.sleep(0.3)

    assert finished == ["ending"]
    assert used_after_close == []


@pytest.fixture
def gateway_logs(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    """The gateway logger does not propagate, so caplog sees it only with its handler attached."""
    gateway_logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger="gateway")
    try:
        yield caplog
    finally:
        gateway_logger.removeHandler(caplog.handler)


def _blocked_pool(unblock: asyncio.Event, started: asyncio.Event) -> "asyncio.Task[None]":
    """A pool of one worker whose step, once stopped, stays blocked unwinding until ``unblock`` is set."""

    async def ending() -> None:
        started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            await unblock.wait()
            raise

    class Loop(_NothingToCleanUp):
        async def run_once(self) -> bool:
            await _ingestion._settled(ending())
            return True

    return asyncio.create_task(
        _ingestion.VectorStoreIngestion.run_workers(
            lambda: cast(_ingestion.VectorStoreIngestion, Loop()), concurrency=1, poll_interval=0.001
        )
    )


@pytest.mark.asyncio
async def test_a_step_still_unwinding_when_shutdown_gives_up_is_reported(
    monkeypatch: pytest.MonkeyPatch, gateway_logs: pytest.LogCaptureFixture
) -> None:
    """Its cleanup is blocked well past ``_UNWIND_SECONDS``: one cancellation is enough for the pool to stop
    waiting at its own bound and say how many steps it leaves."""
    monkeypatch.setattr(_ingestion, "_SETTLE_SECONDS", 0.01)
    monkeypatch.setattr(_ingestion, "_UNWIND_SECONDS", 0.01)
    monkeypatch.setattr(_ingestion, "_DRAIN_SECONDS", 0.05)
    started, unblock = asyncio.Event(), asyncio.Event()
    workers = _blocked_pool(unblock, started)
    await asyncio.wait_for(started.wait(), timeout=10)

    workers.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(workers, timeout=10)
    unblock.set()

    assert "abandoned 1 vector store ingestion step(s)" in gateway_logs.text


@pytest.mark.asyncio
async def test_the_lifespan_stop_hears_the_abandoned_steps_from_the_pool(
    monkeypatch: pytest.MonkeyPatch, gateway_logs: pytest.LogCaptureFixture
) -> None:
    """Through the app's own stop, unchanged: the pool reports its abandoned step and returns inside the
    shutdown bound, so the app never has to abandon the pool itself."""
    monkeypatch.setattr(_ingestion, "_SETTLE_SECONDS", 0.01)
    monkeypatch.setattr(_ingestion, "_UNWIND_SECONDS", 0.01)
    started, unblock = asyncio.Event(), asyncio.Event()
    workers = _blocked_pool(unblock, started)
    await asyncio.wait_for(started.wait(), timeout=10)

    began = asyncio.get_running_loop().time()
    await main._stop_refreshers([(workers, "vector store ingestion")])
    elapsed = asyncio.get_running_loop().time() - began
    unblock.set()

    assert workers.done()
    assert elapsed < main._REFRESHER_STOP_TIMEOUT_SECONDS
    assert "abandoned 1 vector store ingestion step(s)" in gateway_logs.text
    assert "did not stop within" not in gateway_logs.text


@pytest.fixture
def extraction_pools(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Extraction pools of the test's own, shut down after it."""
    pools: dict[int, concurrent.futures.ThreadPoolExecutor] = {}
    monkeypatch.setattr(_ingestion, "_EXTRACTION_POOLS", pools)
    yield
    for pool in pools.values():
        pool.shutdown()


async def _let_others_run() -> None:
    """Give every task that can go on its turn, and what those turns wake theirs."""
    for _ in range(10):
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_the_second_of_two_waiting_attempts_waits_for_the_extraction_the_first_starts(
    monkeypatch: pytest.MonkeyPatch, extraction_pools: None
) -> None:
    """Both wait for the extraction an earlier attempt left running. Once it ends one starts its own, held here
    while it runs, and the other starts none until that one ends."""
    release, started = threading.Event(), threading.Event()
    starts: list[concurrent.futures.Future[Any]] = []
    start = _ingestion._start_extraction

    def extract(*_args: object) -> str:
        started.set()
        release.wait()
        return "text"

    def counted(*args: Any) -> concurrent.futures.Future[Any]:
        starts.append(start(*args))
        return starts[-1]

    monkeypatch.setattr(file_extractors, "extract_text_sync", extract)
    monkeypatch.setattr(_ingestion, "_start_extraction", counted)
    key = ("vs_x", "file-x")
    earlier: concurrent.futures.Future[str] = concurrent.futures.Future()
    monkeypatch.setitem(_ingestion._EXTRACTING, key, earlier)
    worker = cast(Any, SimpleNamespace(_limits=SimpleNamespace(concurrency=4)))
    claim = cast(Any, SimpleNamespace(store_id=key[0], file_id=key[1]))
    extract_for = _ingestion.VectorStoreIngestion._extract

    waiting = [asyncio.create_task(extract_for(worker, claim, b"", "text/plain", None)) for _ in range(2)]
    try:
        await asyncio.sleep(0)
        earlier.set_result("done")
        assert await asyncio.to_thread(started.wait, 10)
        # Both were woken by the same future.
        await _let_others_run()
        assert len(starts) == 1
        assert _ingestion._EXTRACTING[key] is starts[0]
        assert not any(task.done() for task in waiting)
    finally:
        release.set()
    assert cast(list[Any], await asyncio.wait_for(asyncio.gather(*waiting), timeout=10)) == ["text", "text"]


def test_an_extraction_given_up_while_queued_lets_go_of_its_file(
    monkeypatch: pytest.MonkeyPatch, extraction_pools: None
) -> None:
    """Behind a stuck thread, a cancelled extraction stays in the executor's queue, but its bytes do not."""

    class Payload:
        """Stands for a file's bytes, which cannot be weakly referenced."""

    release, started = threading.Event(), threading.Event()

    def stuck(*_args: object) -> None:
        started.set()
        release.wait()

    monkeypatch.setattr(file_extractors, "extract_text_sync", stuck)
    running = _ingestion._start_extraction(1, ("vs_x", "file-stuck"), b"", "text/plain", None)
    try:
        assert started.wait(10)
        payload = Payload()
        held = weakref.ref(payload)
        queued = _ingestion._start_extraction(1, ("vs_x", "file-queued"), cast(Any, payload), "text/plain", None)
        del payload
        assert held() is not None
        assert queued.cancel()
        assert held() is None
        assert _ingestion._EXTRACTION_POOLS[1]._work_queue.qsize() == 1
        assert ("vs_x", "file-queued") not in _ingestion._EXTRACTING
    finally:
        release.set()
    running.result(10)


def test_an_extraction_that_ends_never_drops_a_newer_ones_entry(
    monkeypatch: pytest.MonkeyPatch, extraction_pools: None
) -> None:
    """Another attempt registers its extraction just as the ended one, on its pool thread, looks itself up."""
    key = ("vs_x", "file-x")
    newer: list[concurrent.futures.Future[Any]] = []
    release = threading.Event()
    contended = threading.Event()

    class Contended:
        """A lock that says when someone had to wait for it."""

        def __init__(self) -> None:
            self._lock = threading.Lock()

        def __enter__(self) -> None:
            if not self._lock.acquire(blocking=False):
                contended.set()
                self._lock.acquire()

        def __exit__(self, *_args: object) -> None:
            self._lock.release()

    class Interleaved(dict[tuple[str, str], concurrent.futures.Future[Any]]):
        registering: threading.Thread | None = None

        def get(self, *args: Any) -> Any:
            found = super().get(*args)
            if self.registering is None:
                self.registering = threading.Thread(
                    target=lambda: newer.append(_ingestion._start_extraction(2, key, b"newer", "text/plain", None))
                )
                self.registering.start()
                # Until it has registered, when nothing holds it off, or waits for the lock, when this look holds it.
                while self.registering.is_alive() and not contended.is_set():
                    time.sleep(0.001)
            return found

    entries = Interleaved()
    monkeypatch.setattr(_ingestion, "_EXTRACTING", entries)
    monkeypatch.setattr(_ingestion, "_EXTRACTING_LOCK", Contended())
    monkeypatch.setattr(
        file_extractors, "extract_text_sync", lambda data, *_args: release.wait() if data == b"newer" else None
    )
    try:
        _ingestion._start_extraction(2, key, b"earlier", "text/plain", None).result(10)
        deadline = time.monotonic() + 10
        while not newer and time.monotonic() < deadline:
            time.sleep(0.01)
        _ingestion._EXTRACTION_POOLS[2].submit(lambda: None).result(10)
        assert dict(entries) == {key: newer[0]}
    finally:
        release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("stopped", ["owner", "waiter"])
async def test_stopping_one_of_two_attempts_on_an_extraction_leaves_the_other_alone(
    monkeypatch: pytest.MonkeyPatch, extraction_pools: None, stopped: str
) -> None:
    """One attempt's extraction is queued behind a stuck thread and another waits for it. The owner stopped, the
    waiter goes on to its own; the waiter stopped, the owner's still runs."""
    release, started = threading.Event(), threading.Event()

    def extract(data: bytes, *_args: object) -> str:
        if data == b"stuck":
            started.set()
            release.wait()
        return data.decode()

    monkeypatch.setattr(file_extractors, "extract_text_sync", extract)
    worker = cast(Any, SimpleNamespace(_limits=SimpleNamespace(concurrency=1)))
    claim = cast(Any, SimpleNamespace(store_id="vs_x", file_id="file-x"))
    extract_for = _ingestion.VectorStoreIngestion._extract
    _ingestion._start_extraction(1, ("vs_x", "file-stuck"), b"stuck", "text/plain", None)
    try:
        assert await asyncio.to_thread(started.wait, 10)
        owner = asyncio.create_task(extract_for(worker, claim, b"owner", "text/plain", None))
        await asyncio.sleep(0)
        waiter = asyncio.create_task(extract_for(worker, claim, b"waiter", "text/plain", None))
        await asyncio.sleep(0)
        target, other = (owner, waiter) if stopped == "owner" else (waiter, owner)
        target.cancel()
        with pytest.raises(asyncio.CancelledError):
            await target
        await _let_others_run()
        assert not other.done()
    finally:
        release.set()
    assert cast(Any, await asyncio.wait_for(other, timeout=10)) == ("waiter" if stopped == "owner" else "owner")


@pytest.mark.asyncio
async def test_a_cancelled_step_does_not_end_the_worker_that_awaited_it(
    gateway_logs: pytest.LogCaptureFixture,
) -> None:
    """Only its own stop ends a worker loop; nothing would start another in its place."""
    went_on = asyncio.Event()
    runs = {"n": 0}

    class Loop(_NothingToCleanUp):
        async def run_once(self) -> bool:
            runs["n"] += 1
            if runs["n"] == 1:
                cancelled: asyncio.Future[None] = asyncio.get_running_loop().create_future()
                cancelled.cancel()
                await cancelled
            went_on.set()
            return False

    workers = asyncio.create_task(
        _ingestion.VectorStoreIngestion.run_workers(
            lambda: cast(_ingestion.VectorStoreIngestion, Loop()), concurrency=1, poll_interval=0.001
        )
    )
    try:
        await asyncio.wait_for(went_on.wait(), timeout=5)
        assert "was interrupted" in gateway_logs.text
    finally:
        workers.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(workers, timeout=5)


@pytest.mark.asyncio
@pytest.mark.parametrize("ends", ["as-a-job-done", "with-an-error"])
async def test_a_worker_whose_stop_was_swallowed_takes_no_other_job(ends: str) -> None:
    """A step can take the stop for a failure of its own (a budget refund does), so the loop asks for itself."""
    started = asyncio.Event()
    runs = {"n": 0}

    class Loop(_NothingToCleanUp):
        async def run_once(self) -> bool:
            runs["n"] += 1
            if runs["n"] == 1:
                started.set()
                with suppress(asyncio.CancelledError):
                    await asyncio.sleep(3600)
                if ends == "with-an-error":
                    raise RuntimeError("the refund was interrupted")
                return True
            raise asyncio.CancelledError  # ends the loop, so a job taken after the stop fails this at once

    workers = asyncio.create_task(
        _ingestion.VectorStoreIngestion.run_workers(
            lambda: cast(_ingestion.VectorStoreIngestion, Loop()), concurrency=1, poll_interval=0.001
        )
    )
    await asyncio.wait_for(started.wait(), timeout=5)
    workers.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(workers, timeout=5)

    assert runs["n"] == 1


@pytest.mark.asyncio
async def test_a_stop_that_lands_while_the_heartbeat_unwinds_is_not_lost() -> None:
    """Swallowed, the job would end as if nothing happened and the loop claim another while the app shuts down."""
    unwinding, unwound = asyncio.Event(), asyncio.Event()

    class Worker:
        async def _heartbeat(self, *_args: object) -> None:
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                unwinding.set()
                await unwound.wait()
                raise

        async def _target(self, _claim: object) -> None:
            await asyncio.sleep(0)  # the heartbeat starts

    run = asyncio.create_task(_ingestion.VectorStoreIngestion._run(cast(Any, Worker()), cast(Any, object())))
    try:
        await asyncio.wait_for(unwinding.wait(), timeout=10)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(run, timeout=10)
    finally:
        unwound.set()
        await _let_others_run()


@pytest.mark.asyncio
async def test_a_heartbeat_that_does_not_stop_holds_up_no_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    """As one whose rollback waits on a database that stopped answering."""
    monkeypatch.setattr(_ingestion, "_UNWIND_SECONDS", 0.01)
    working, answered = asyncio.Event(), asyncio.Event()
    released: list[object] = []

    class Worker:
        async def _heartbeat(self, *_args: object) -> None:
            while not answered.is_set():
                try:
                    await answered.wait()
                except asyncio.CancelledError:
                    continue

        async def _target(self, _claim: object) -> None:
            await asyncio.sleep(0)  # the heartbeat starts
            working.set()
            await asyncio.Event().wait()

        async def _release(self, claim: object) -> None:
            released.append(claim)

    claim, stragglers = object(), set[asyncio.Future[Any]]()
    token = _ingestion._STRAGGLERS.set(stragglers)
    run = asyncio.create_task(_ingestion.VectorStoreIngestion._run(cast(Any, Worker()), cast(Any, claim)))
    _ingestion._STRAGGLERS.reset(token)
    try:
        await asyncio.wait_for(working.wait(), timeout=10)
        run.cancel()
        await asyncio.wait({run}, timeout=10)
        assert run.cancelled()
        assert (released, len(stragglers)) == ([claim], 1)
    finally:
        answered.set()
        await _let_others_run()


@pytest.mark.asyncio
@pytest.mark.parametrize("committed", [True, False])
async def test_a_hand_back_a_stop_overtakes_counts_as_failed_only_if_it_did_not_finish(
    monkeypatch: pytest.MonkeyPatch, committed: bool
) -> None:
    ingestion = _ingestion.VectorStoreIngestion.__new__(_ingestion.VectorStoreIngestion)
    ingestion._clock = _ingestion._now
    claim = cast(_ingestion._Claim, SimpleNamespace(job_id=uuid.uuid4(), attempt=1))

    async def release(*_args: Any) -> bool:
        return True

    @asynccontextmanager
    async def transaction() -> AsyncIterator[Any]:
        yield SimpleNamespace(jobs=SimpleNamespace(release=release))
        # The commit: the stop lands on it, and it either ends in that same step or is still going.
        releasing.cancel()
        if not committed:
            await asyncio.Event().wait()

    monkeypatch.setattr(ingestion, "_tx", transaction)
    not_handed_back: list[uuid.UUID] = []
    token = _ingestion._NOT_HANDED_BACK.set(not_handed_back)
    try:
        releasing = asyncio.create_task(ingestion._release(claim))
        async with asyncio.timeout(10):
            await releasing
    finally:
        _ingestion._NOT_HANDED_BACK.reset(token)

    assert not_handed_back == ([] if committed else [claim.job_id])


def test_a_file_cut_otherwise_is_not_the_same_content() -> None:
    whole = _ingestion._Piece.whole(Chunk(0, "harbor " * 40, 0, 280, 40))
    halves = whole.halves()
    assert halves is not None
    assert _content_of([whole]) == _content_of([_ingestion._Piece.whole(whole.chunk)])
    assert _content_of(halves) != _content_of([whole])
