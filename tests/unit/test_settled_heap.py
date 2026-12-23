"""While an app serves, what it holds for its whole life is out of the collector's full passes."""

import asyncio
import gc
from collections.abc import Iterator

import pytest

from gateway.core import heap


@pytest.fixture(autouse=True)
def _nothing_exempt() -> Iterator[None]:
    gc.unfreeze()
    yield
    gc.unfreeze()


async def _stop(task: asyncio.Task[None]) -> None:
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_nothing_is_exempt_outside_a_serving_app() -> None:
    heap.settle_heap()

    assert gc.get_freeze_count() == 0


@pytest.mark.asyncio
async def test_live_objects_are_exempt_until_the_app_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(heap, "SETTLE_AFTER_SECONDS", (0.0,))
    serving = asyncio.create_task(heap.keep_heap_settled())
    async with asyncio.timeout(30):
        while gc.get_freeze_count() == 0:
            await asyncio.sleep(0)

    await _stop(serving)

    assert gc.get_freeze_count() == 0


@pytest.mark.asyncio
async def test_an_app_stopped_during_startup_never_runs_a_full_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    passes: list[None] = []
    monkeypatch.setattr(heap, "settle_heap", lambda: passes.append(None))
    serving = asyncio.create_task(heap.keep_heap_settled())
    await asyncio.sleep(0)

    await _stop(serving)

    assert passes == []
