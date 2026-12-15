"""Ingestion's bounds that need no database: its settings, the attributes it stores, and its shutdown timing."""

import asyncio
import concurrent.futures
import math
from typing import Any, cast

import pytest
from pydantic import ValidationError

from gateway import main
from gateway.core.settings.vector_stores import VectorStoreSettings
from gateway.services import file_extractors
from gateway.services.vector_stores import _ingestion


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("vector_store_ingestion_poll_interval_sec", math.inf),
        ("vector_store_ingestion_poll_interval_sec", math.nan),
        ("vector_store_ingestion_poll_interval_sec", 301),
        ("vector_store_ingestion_lease_sec", 59),
        ("vector_store_ingestion_max_running_per_workspace", -1),
        ("vector_store_ingestion_max_running_per_workspace", 1025),
        ("vector_store_ingestion_lease_sec", 86_401),
        ("vector_store_ingestion_job_timeout_sec", 86_401),
    ],
)
def test_ingestion_durations_are_refused_out_of_bounds(name: str, value: float) -> None:
    with pytest.raises(ValidationError):
        VectorStoreSettings.model_validate({name: value})


def test_non_finite_floats_are_not_stored_as_chunk_metadata() -> None:
    stored = _ingestion._storable_attributes({"a": math.nan, "b": math.inf, "c": -math.inf, "d": 1.5, "e": 2})

    assert stored == {"d": 1.5, "e": 2}


def test_a_stopped_worker_settles_and_hands_back_within_the_apps_shutdown_bound() -> None:
    """A write let finish and then the hand-back, one after the other, fit inside what shutdown waits for."""
    total = (
        _ingestion._SETTLE_SECONDS
        + _ingestion._RELEASE_SECONDS
        + 2 * _ingestion._UNWIND_SECONDS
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


@pytest.mark.asyncio
async def test_stopping_the_workers_waits_for_every_loop_to_unwind() -> None:
    """Shutdown goes on to close the engine once this returns, so no loop may still be inside a transaction then.

    One loop takes a moment to unwind, as closing a database connection does; the other unwinds at once.
    """
    import asyncio

    entered: list[str] = []
    unwound: list[str] = []
    all_in = asyncio.Event()

    class Loop:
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

    loops = iter([Loop("slow", 0.2), Loop("fast", 0)])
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

    class Loop:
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


def _blocked_pool(unblock: asyncio.Event, started: asyncio.Event) -> "asyncio.Task[None]":
    """A pool of one worker whose step, once stopped, stays blocked unwinding until ``unblock`` is set."""

    async def ending() -> None:
        started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            await unblock.wait()
            raise

    class Loop:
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
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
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

    assert "abandoned 1 vector store ingestion step(s)" in caplog.text


@pytest.mark.asyncio
async def test_the_lifespan_stop_hears_the_abandoned_steps_from_the_pool(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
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
    assert "abandoned 1 vector store ingestion step(s)" in caplog.text
    assert "did not stop within" not in caplog.text


@pytest.mark.asyncio
async def test_two_attempts_waiting_on_one_extraction_do_not_both_start_their_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both wait for the extraction an earlier attempt left running; once it ends, one starts its own and the
    other waits for that one too, so no two extractions of a file ever run at once."""
    import threading
    import time
    from types import SimpleNamespace

    running, most = 0, 0
    lock = threading.Lock()

    def extract(*_args: object) -> str:
        nonlocal running, most
        with lock:
            running += 1
            most = max(most, running)
        time.sleep(0.05)
        with lock:
            running -= 1
        return "text"

    monkeypatch.setattr(file_extractors, "extract_text_sync", extract)
    key = ("vs_x", "file-x")
    earlier: concurrent.futures.Future[str] = concurrent.futures.Future()
    monkeypatch.setitem(_ingestion._EXTRACTING, key, earlier)
    worker = cast(Any, SimpleNamespace(_limits=SimpleNamespace(concurrency=4)))
    claim = cast(Any, SimpleNamespace(store_id=key[0], file_id=key[1]))
    extract_for = _ingestion.VectorStoreIngestion._extract

    waiting = [asyncio.create_task(extract_for(worker, claim, b"", "text/plain", None)) for _ in range(2)]
    await asyncio.sleep(0.01)
    earlier.set_result("done")

    assert cast(list[Any], await asyncio.wait_for(asyncio.gather(*waiting), timeout=10)) == ["text", "text"]
    assert most == 1
