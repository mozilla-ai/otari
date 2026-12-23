"""An idle ingestion loop looks less and less often, and looks again soon once work is queued."""

from __future__ import annotations

import asyncio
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

    async def wait(seconds: float) -> bool:
        waits.append(seconds)
        return False

    monkeypatch.setattr(work_queued, "wait", wait)
    poll = IdlePoll(2.0, 30.0)
    for _ in range(6):
        await poll.rest()
    poll.start_over()
    await poll.rest()

    assert waits == [2.0, 4.0, 8.0, 16.0, 30.0, 30.0, 2.0]


@pytest.mark.asyncio
async def test_queued_work_ends_a_long_wait_and_puts_the_loop_back_on_the_short_poll() -> None:
    poll = IdlePoll(1.0, 3600.0)
    poll._wait = 3600.0
    resting = asyncio.create_task(poll.rest())
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    work_queued.raise_()

    await asyncio.wait_for(resting, timeout=5)
    assert poll._wait == 1.0


@pytest.mark.asyncio
async def test_queued_work_does_not_shorten_a_wait_that_never_grows() -> None:
    poll = IdlePoll(3600.0, 3600.0)
    resting = asyncio.create_task(poll.rest())
    await asyncio.sleep(0)

    work_queued.raise_()
    done, _pending = await asyncio.wait([resting], timeout=0.05)

    assert not done
    resting.cancel()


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
