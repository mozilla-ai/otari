"""While an app serves, what it holds for its whole life is out of the collector's full passes."""

import asyncio
import gc
import weakref
from collections.abc import Iterator

import pytest

from gateway.core import heap
from gateway.core.config import GatewayConfig
from gateway.services import pricing_refresh_service


class _Cycle:
    def __init__(self) -> None:
        self.itself = self


@pytest.fixture(autouse=True)
def _nothing_exempt() -> Iterator[None]:
    gc.unfreeze()
    yield
    gc.unfreeze()


async def _settled() -> None:
    async with asyncio.timeout(30):
        while gc.get_freeze_count() == 0:
            await asyncio.sleep(0)


async def _stop(task: asyncio.Task[None]) -> None:
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_nothing_is_exempt_outside_a_serving_app() -> None:
    heap.settle_heap()

    assert gc.get_freeze_count() == 0


@pytest.mark.asyncio
async def test_live_objects_are_exempt_until_the_last_app_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(heap, "EXEMPT_AFTER_SECONDS", (0.0,))
    first = asyncio.create_task(heap.keep_heap_settled())
    second = asyncio.create_task(heap.keep_heap_settled())
    await _settled()

    await _stop(first)
    assert gc.get_freeze_count() > 0

    await _stop(second)
    assert gc.get_freeze_count() == 0


@pytest.mark.asyncio
async def test_a_cycle_alive_at_one_settle_is_freed_by_the_next(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(heap, "EXEMPT_AFTER_SECONDS", (0.0,))
    cycle = _Cycle()
    freed = weakref.ref(cycle)
    serving = asyncio.create_task(heap.keep_heap_settled())
    await _settled()
    del cycle

    heap.settle_heap()

    assert freed() is None
    await _stop(serving)


@pytest.mark.asyncio
async def test_an_app_stopped_during_startup_never_runs_a_full_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    passes: list[None] = []
    monkeypatch.setattr(heap, "_exempt_what_is_left", lambda: passes.append(None))
    serving = asyncio.create_task(heap.keep_heap_settled())
    await asyncio.sleep(0)

    await _stop(serving)

    assert passes == []


@pytest.mark.parametrize(
    ("stored", "downloaded", "settles"), [(False, False, 0), (True, False, 1), (False, True, 1), (True, True, 1)]
)
@pytest.mark.asyncio
async def test_the_catalog_refresher_settles_only_after_it_replaced_the_catalog(
    monkeypatch: pytest.MonkeyPatch, stored: bool, downloaded: bool, settles: int
) -> None:
    passes: list[None] = []
    ticked = asyncio.Event()

    class _Session:
        async def __aenter__(self) -> None: ...

        async def __aexit__(self, *_exc: object) -> None: ...

    async def _load(_session: object) -> bool:
        return stored

    async def _download(_config: GatewayConfig) -> bool:
        ticked.set()
        return downloaded

    monkeypatch.setattr(pricing_refresh_service, "create_session", _Session)
    monkeypatch.setattr(pricing_refresh_service, "load_stored_models_dev_catalog", _load)
    monkeypatch.setattr(pricing_refresh_service, "download_models_dev_catalog_if_due", _download)
    monkeypatch.setattr(pricing_refresh_service, "settle_heap", lambda: passes.append(None))
    refresher = asyncio.create_task(pricing_refresh_service.run_catalog_refresher(GatewayConfig(), interval=3600))
    async with asyncio.timeout(30):
        await ticked.wait()
        await asyncio.sleep(0)

    await _stop(refresher)

    assert len(passes) == settles
