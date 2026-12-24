"""An idle ingestion loop looks less and less often, and looks again soon once work is queued."""

from __future__ import annotations

import asyncio
from typing import cast
from unittest.mock import AsyncMock

import pytest
from starlette.applications import Starlette

from gateway.api.routes._vector_store_ingestion import run_vector_store_ingestion
from gateway.core.config import GatewayConfig
from gateway.services.vector_stores import VectorStoreIngestion
from gateway.services.vector_stores._idle import IdlePoll, work_queued


@pytest.mark.asyncio
async def test_waits_double_to_the_longest_and_start_over_once_work_is_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits: list[float] = []

    async def wait(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(work_queued, "wait", wait)
    poll = IdlePoll(2.0, 30.0)
    for _ in range(6):
        await poll.rest(work_queued.raised)
    poll.start_over()
    await poll.rest(work_queued.raised)

    assert waits == [2.0, 4.0, 8.0, 16.0, 30.0, 30.0, 2.0]


@pytest.mark.asyncio
async def test_queued_work_ends_a_long_wait_and_puts_the_loop_back_on_the_short_poll(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    poll = IdlePoll(1.0, 3600.0)
    poll._wait = 3600.0
    entered = asyncio.Event()
    real_wait = work_queued.wait

    async def wait(seconds: float) -> None:
        entered.set()
        await real_wait(seconds)

    monkeypatch.setattr(work_queued, "wait", wait)
    resting = asyncio.create_task(poll.rest(work_queued.raised))
    await asyncio.wait_for(entered.wait(), timeout=5)
    assert not resting.done()

    work_queued.raise_()

    await asyncio.wait_for(resting, timeout=5)
    assert poll._wait == 1.0


@pytest.mark.asyncio
async def test_work_queued_while_a_loop_looks_makes_it_look_again_at_once() -> None:
    poll = IdlePoll(60.0, 3600.0)
    poll._wait = 3600.0
    seen = work_queued.raised

    work_queued.raise_()

    await asyncio.wait_for(poll.rest(seen), timeout=5)
    assert poll._wait == 60.0


@pytest.mark.asyncio
async def test_work_queued_just_as_a_wait_runs_out_still_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    poll = IdlePoll(1.0, 3600.0)

    async def runs_out(_seconds: float) -> None:
        work_queued.raise_()

    monkeypatch.setattr(work_queued, "wait", runs_out)
    await poll.rest(work_queued.raised)

    assert poll._wait == 1.0


class _Queue:
    """Workers over one job, not due while ``due`` is false; cleanup blocks so only ingestion's waits are seen."""

    def __init__(self) -> None:
        self.unfinished = self.due = False
        self.looks = 0
        self.ingested = asyncio.Event()

    async def run_once(self) -> bool:
        self.looks += 1
        if not self.due:
            return False
        self.unfinished = self.due = False
        self.ingested.set()
        return True

    async def any_unfinished(self) -> bool:
        return self.unfinished

    async def remove_once(self) -> bool:
        await asyncio.Event().wait()
        return False

    async def any_unremoved(self) -> bool:
        return False

    async def sweep_kept(self) -> bool:
        await asyncio.Event().wait()
        return False


@pytest.mark.asyncio
async def test_workers_look_less_often_only_while_nothing_is_unfinished(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = _Queue()
    waits: list[float] = []
    paused_growing = asyncio.Event()
    resume_growing = asyncio.Event()
    paused_unfinished = asyncio.Event()
    resume_unfinished = asyncio.Event()

    async def wait(seconds: float) -> None:
        waits.append(seconds)
        if len(waits) == 5:
            paused_growing.set()
            await resume_growing.wait()
        elif len(waits) == 8:
            paused_unfinished.set()
            await resume_unfinished.wait()
        else:
            await asyncio.sleep(0)

    monkeypatch.setattr(work_queued, "wait", wait)
    workers = asyncio.create_task(
        VectorStoreIngestion.run_workers(
            lambda: cast(VectorStoreIngestion, queue), concurrency=1, poll_interval=0.001, longest_wait=3600.0
        )
    )
    try:
        async with asyncio.timeout(10):
            await paused_growing.wait()
        assert waits == [0.001, 0.002, 0.004, 0.008, 0.016]

        # A job waiting for its next try, which raises no signal when it comes due.
        queue.unfinished = True
        resume_growing.set()
        async with asyncio.timeout(10):
            await paused_unfinished.wait()
        assert waits == [0.001, 0.002, 0.004, 0.008, 0.016, 0.001, 0.001, 0.001]

        queue.due = True
        resume_unfinished.set()
        await asyncio.wait_for(queue.ingested.wait(), timeout=10)
    finally:
        workers.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(workers, timeout=10)


@pytest.mark.asyncio
async def test_queued_work_does_not_shorten_a_wait_that_never_grows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[float] = []

    async def wait(seconds: float) -> None:
        asked.append(seconds)

    monkeypatch.setattr(work_queued, "wait", wait)
    poll = IdlePoll(3600.0, 3600.0)
    resting = asyncio.create_task(poll.rest(work_queued.raised))
    await asyncio.sleep(0)

    work_queued.raise_()
    await asyncio.sleep(0)

    assert asked == []
    assert not resting.done()
    resting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await resting


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("serves_api", "poll_interval", "longest_wait"),
    [(True, 2.0, 30.0), (True, 300.0, 300.0), (False, 2.0, None)],
)
async def test_only_a_process_serving_the_api_looks_less_often(
    monkeypatch: pytest.MonkeyPatch, serves_api: bool, poll_interval: float, longest_wait: float | None
) -> None:
    run_workers = AsyncMock()
    monkeypatch.setattr(VectorStoreIngestion, "run_workers", run_workers)
    app = Starlette()
    app.state.serves_api = serves_api

    await run_vector_store_ingestion(GatewayConfig(vector_store_ingestion_poll_interval_sec=poll_interval), app)

    assert run_workers.await_args is not None
    assert run_workers.await_args.kwargs["poll_interval"] == poll_interval
    assert run_workers.await_args.kwargs["longest_wait"] == longest_wait
