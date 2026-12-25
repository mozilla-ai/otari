"""Callers of one key share a build, and its result is kept for a short while."""

import asyncio
from collections.abc import Awaitable, Callable

import pytest

from gateway.core.single_flight import SingleFlightCache


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _cache(clock: _Clock, *, max_entries: int = 8, ttl: float = 5.0, turns: int = 8) -> SingleFlightCache[str, str]:
    return SingleFlightCache(
        ttl_seconds=ttl, max_entries=max_entries, max_concurrent_builds=turns, timeout_seconds=60.0, clock=clock
    )


def _grouped(*, turns: int = 1) -> SingleFlightCache[tuple[str, int], str]:
    return SingleFlightCache(
        ttl_seconds=5.0,
        max_entries=1000,
        max_concurrent_builds=turns,
        timeout_seconds=60.0,
        group_of=lambda key: key[0],
        clock=_Clock(),
    )


class _Builds:
    """Counts builds and holds each open until released."""

    def __init__(self) -> None:
        self.started = 0
        self.release = asyncio.Event()

    async def build(self, value: str = "built") -> str:
        self.started += 1
        number = self.started
        await self.release.wait()
        return f"{value}-{number}"


@pytest.mark.asyncio
async def test_callers_in_flight_share_one_build() -> None:
    builds = _Builds()
    cache = _cache(_Clock())

    waiting = [asyncio.create_task(cache.get("k", builds.build)) for _ in range(20)]
    await asyncio.sleep(0)
    builds.release.set()

    assert set(await asyncio.gather(*waiting)) == {"built-1"}
    assert builds.started == 1


@pytest.mark.asyncio
async def test_a_result_is_kept_until_its_build_is_older_than_the_ttl() -> None:
    clock = _Clock()
    builds = _Builds()
    builds.release.set()
    cache = _cache(clock)

    assert await cache.get("k", builds.build) == "built-1"
    clock.now += 4.9
    assert await cache.get("k", builds.build) == "built-1"
    clock.now += 0.2
    assert await cache.get("k", builds.build) == "built-2"


@pytest.mark.asyncio
async def test_a_slow_build_is_as_old_as_the_moment_it_began() -> None:
    clock = _Clock()
    release = asyncio.Event()

    async def slow() -> str:
        await release.wait()
        return "slow"

    cache = _cache(clock)
    waiting = asyncio.create_task(cache.get("k", slow))
    await asyncio.sleep(0.01)
    clock.now += 4.0
    release.set()
    await waiting
    clock.now += 1.5

    builds = _Builds()
    builds.release.set()
    assert await cache.get("k", builds.build) == "built-1"


@pytest.mark.asyncio
async def test_keys_do_not_share_builds_or_results() -> None:
    builds = _Builds()
    builds.release.set()
    cache = _cache(_Clock())

    first = await cache.get("a", lambda: builds.build("a"))
    second = await cache.get("b", lambda: builds.build("b"))

    assert (first, second) == ("a-1", "b-2")
    assert await cache.get("a", lambda: builds.build("a")) == "a-1"


@pytest.mark.asyncio
async def test_a_caller_that_is_cancelled_leaves_the_build_to_the_others() -> None:
    builds = _Builds()
    cache = _cache(_Clock())

    first = asyncio.create_task(cache.get("k", builds.build))
    others = [asyncio.create_task(cache.get("k", builds.build)) for _ in range(3)]
    await asyncio.sleep(0)
    first.cancel()
    await asyncio.sleep(0)
    builds.release.set()

    assert set(await asyncio.gather(*others)) == {"built-1"}
    assert first.cancelled()
    assert builds.started == 1


@pytest.mark.asyncio
async def test_a_build_nobody_waits_for_still_finishes_and_is_kept() -> None:
    builds = _Builds()
    cache = _cache(_Clock())

    only = asyncio.create_task(cache.get("k", builds.build))
    await asyncio.sleep(0)
    only.cancel()
    builds.release.set()
    await asyncio.sleep(0.01)

    assert await cache.get("k", builds.build) == "built-1"
    assert builds.started == 1


@pytest.mark.asyncio
async def test_a_failed_build_reaches_everyone_waiting_and_is_not_kept() -> None:
    cache = _cache(_Clock())
    started = 0
    release = asyncio.Event()

    async def fails() -> str:
        nonlocal started
        started += 1
        await release.wait()
        msg = "database went away"
        raise RuntimeError(msg)

    waiting = [asyncio.create_task(cache.get("k", fails)) for _ in range(3)]
    await asyncio.sleep(0)
    release.set()
    results = await asyncio.gather(*waiting, return_exceptions=True)

    assert all(isinstance(result, RuntimeError) for result in results)
    assert started == 1

    builds = _Builds()
    builds.release.set()
    assert await cache.get("k", builds.build) == "built-1"


@pytest.mark.asyncio
async def test_the_oldest_entries_go_when_the_cache_is_full() -> None:
    builds = _Builds()
    builds.release.set()
    cache = _cache(_Clock(), max_entries=2)

    await cache.get("a", builds.build)
    await cache.get("b", builds.build)
    await cache.get("a", builds.build)
    await cache.get("c", builds.build)

    assert builds.started == 3
    await cache.get("a", builds.build)
    assert builds.started == 3
    await cache.get("b", builds.build)
    assert builds.started == 4


@pytest.mark.asyncio
async def test_builds_beyond_the_limit_wait_without_starting() -> None:
    cache = _cache(_Clock(), turns=2)
    running = 0
    peak = 0
    entered: list[str] = []
    release = asyncio.Event()

    def build(name: str) -> "Callable[[], Awaitable[str]]":
        async def run() -> str:
            nonlocal running, peak
            entered.append(name)
            running += 1
            peak = max(peak, running)
            await release.wait()
            running -= 1
            return name

        return run

    waiting = [asyncio.create_task(cache.get(f"k{n}", build(f"k{n}"))) for n in range(6)]
    await asyncio.sleep(0.01)

    assert entered == ["k0", "k1"]

    release.set()
    assert await asyncio.gather(*waiting) == [f"k{n}" for n in range(6)]
    assert peak == 2


@pytest.mark.asyncio
async def test_a_waiting_build_is_as_old_as_the_moment_it_got_its_turn() -> None:
    clock = _Clock()
    cache = _cache(clock, turns=1)
    first_release = asyncio.Event()

    async def first() -> str:
        await first_release.wait()
        return "first"

    holding = asyncio.create_task(cache.get("a", first))
    await asyncio.sleep(0.01)
    queued_builds = _Builds()
    queued_builds.release.set()
    queued = asyncio.create_task(cache.get("b", queued_builds.build))
    await asyncio.sleep(0.01)
    clock.now += 4.0
    first_release.set()
    await asyncio.gather(holding, queued)
    clock.now += 4.0

    assert await cache.get("b", queued_builds.build) == "built-1"
    assert queued_builds.started == 1


@pytest.mark.asyncio
async def test_a_zero_ttl_shares_a_build_between_callers_in_flight_and_keeps_nothing() -> None:
    builds = _Builds()
    cache = _cache(_Clock(), ttl=0.0)

    waiting = [asyncio.create_task(cache.get("k", builds.build)) for _ in range(5)]
    await asyncio.sleep(0)
    builds.release.set()

    assert set(await asyncio.gather(*waiting)) == {"built-1"}
    assert await cache.get("k", builds.build) == "built-2"


@pytest.mark.asyncio
async def test_expired_entries_are_dropped_when_another_is_stored() -> None:
    clock = _Clock()
    builds = _Builds()
    builds.release.set()
    cache = _cache(clock)

    for key in ("a", "b", "c"):
        await cache.get(key, builds.build)
    assert cache.size == 3
    clock.now += 6.0
    await cache.get("d", builds.build)

    assert cache.size == 1


@pytest.mark.asyncio
async def test_a_group_with_many_builds_does_not_make_another_group_wait_for_them_all() -> None:
    cache = _grouped()
    order: list[str] = []

    def build_for(key: tuple[str, int]) -> Callable[[], Awaitable[str]]:
        async def build() -> str:
            order.append(key[0])
            await asyncio.sleep(0.001)
            return "built"

        return build

    noisy = [asyncio.create_task(cache.get(("noisy", n), build_for(("noisy", n)))) for n in range(500)]
    await asyncio.sleep(0)
    quiet = asyncio.create_task(cache.get(("quiet", 0), build_for(("quiet", 0))))
    await asyncio.gather(quiet, *noisy)

    assert order.index("quiet") <= 2
    assert order.count("noisy") == 500


@pytest.mark.asyncio
async def test_the_builds_of_one_group_never_overlap_even_with_turns_to_spare() -> None:
    cache = _grouped(turns=4)
    running = 0
    peak = 0

    async def build() -> str:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.005)
        running -= 1
        return "built"

    await asyncio.gather(*(cache.get(("one", n), build) for n in range(10)), cache.get(("two", 0), build))

    assert peak == 2
    assert cache._groups == {}


@pytest.mark.asyncio
async def test_a_caller_canceled_while_its_group_waits_leaves_the_group_able_to_build() -> None:
    cache = _grouped()
    builds = _Builds()

    first = asyncio.create_task(cache.get(("g", 1), builds.build))
    await asyncio.sleep(0)
    second = asyncio.create_task(cache.get(("g", 2), builds.build))
    await asyncio.sleep(0)
    second.cancel()
    builds.release.set()
    await first
    await asyncio.sleep(0.01)

    assert await cache.get(("g", 3), builds.build) == "built-3"
    assert cache._groups == {}


@pytest.mark.asyncio
async def test_what_a_build_reads_first_is_read_before_it_takes_a_turn() -> None:
    cache = _cache(_Clock(), turns=1)
    slow_read = asyncio.Event()
    holding_turn = asyncio.Event()
    finished = asyncio.Event()

    async def slow_prepare() -> None:
        await slow_read.wait()

    async def holds_the_turn() -> str:
        holding_turn.set()
        await finished.wait()
        return "slow"

    async def quick() -> str:
        return "quick"

    slow = asyncio.create_task(cache.get("slow", holds_the_turn, prepare=slow_prepare))
    await asyncio.sleep(0)

    assert await asyncio.wait_for(cache.get("quick", quick), timeout=1) == "quick"
    assert not holding_turn.is_set()

    slow_read.set()
    await holding_turn.wait()
    finished.set()
    assert await slow == "slow"


@pytest.mark.asyncio
async def test_a_slow_prepare_does_not_hold_up_the_same_groups_other_builds() -> None:
    cache = _grouped()
    read_ends = asyncio.Event()

    async def slow_prepare() -> None:
        await read_ends.wait()

    async def build() -> str:
        return "built"

    slow = asyncio.create_task(cache.get(("g", 1), build, prepare=slow_prepare))
    await asyncio.sleep(0)

    assert await asyncio.wait_for(cache.get(("g", 2), build), timeout=1) == "built"

    read_ends.set()
    assert await slow == "built"


@pytest.mark.asyncio
async def test_a_build_that_never_finishes_fails_everyone_waiting_and_releases_what_it_held() -> None:
    cache: SingleFlightCache[tuple[str, int], str] = SingleFlightCache(
        ttl_seconds=5.0,
        max_entries=8,
        max_concurrent_builds=1,
        timeout_seconds=0.05,
        group_of=lambda key: key[0],
        clock=_Clock(),
    )
    cleaned_up = asyncio.Event()

    async def never_finishes() -> str:
        try:
            await asyncio.Event().wait()
        finally:
            cleaned_up.set()
        return "unreachable"

    async def finishes() -> str:
        return "built"

    stuck = [asyncio.create_task(cache.get(("g", 1), never_finishes)) for _ in range(3)]
    results = await asyncio.gather(*stuck, return_exceptions=True)

    assert all(isinstance(result, TimeoutError) for result in results)
    assert cleaned_up.is_set()
    assert await cache.get(("g", 2), finishes) == "built"
    assert cache._groups == {}
