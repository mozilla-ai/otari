"""Concurrent callers of one key share a single build, and a finished build is kept for a short while."""

import asyncio
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable, Hashable
from contextlib import asynccontextmanager
from typing import Generic, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


class SingleFlightCache(Generic[K, V]):
    """A caller that is canceled does not stop the build; a failed or timed-out one is raised to
    everyone waiting on it and never kept.

    ``prepare`` runs before the build waits for its group and its turn, so what it read can be older
    than the entry's age says. ``timeout_seconds`` covers the waiting and the build together. A
    ``ttl_seconds`` of zero shares builds in flight and keeps nothing.
    """

    def __init__(
        self,
        *,
        ttl_seconds: float,
        max_entries: int,
        max_concurrent_builds: int,
        timeout_seconds: float,
        group_of: Callable[[K], Hashable] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_seconds = ttl_seconds
        self._max_entries = max_entries
        self._clock = clock
        self._timeout_seconds = timeout_seconds
        self._turns = asyncio.Semaphore(max_concurrent_builds)
        self._group_of = group_of
        self._groups: dict[Hashable, tuple[asyncio.Lock, int]] = {}
        self._entries: OrderedDict[K, tuple[float, V]] = OrderedDict()
        self._in_flight: dict[K, asyncio.Task[V]] = {}

    @property
    def size(self) -> int:
        return len(self._entries)

    async def get(
        self, key: K, build: Callable[[], Awaitable[V]], *, prepare: Callable[[], Awaitable[object]] | None = None
    ) -> V:
        kept = self._entries.get(key)
        if kept is not None:
            if kept[0] > self._clock():
                self._entries.move_to_end(key)
                return kept[1]
            del self._entries[key]
        task = self._in_flight.get(key)
        if task is None:
            task = asyncio.create_task(self._run(key, build, prepare))
            task.add_done_callback(_consume_exception)
            self._in_flight[key] = task
        return await asyncio.shield(task)

    async def _run(
        self, key: K, build: Callable[[], Awaitable[V]], prepare: Callable[[], Awaitable[object]] | None
    ) -> V:
        try:
            if prepare is not None:
                await prepare()
            async with asyncio.timeout(self._timeout_seconds), self._group_turn(key), self._turns:
                started = self._clock()
                value = await build()
        finally:
            del self._in_flight[key]
        self._keep(key, started + self._ttl_seconds, value)
        return value

    @asynccontextmanager
    async def _group_turn(self, key: K) -> AsyncIterator[None]:
        if self._group_of is None:
            yield
            return
        group = self._group_of(key)
        lock, users = self._groups.get(group) or (asyncio.Lock(), 0)
        self._groups[group] = (lock, users + 1)
        try:
            async with lock:
                yield
        finally:
            lock, users = self._groups[group]
            if users == 1:
                del self._groups[group]
            else:
                self._groups[group] = (lock, users - 1)

    def _keep(self, key: K, expires: float, value: V) -> None:
        now = self._clock()
        for stale in [k for k, (until, _) in self._entries.items() if until <= now]:
            del self._entries[stale]
        if expires <= now:
            return
        self._entries[key] = (expires, value)
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)


def _consume_exception(task: "asyncio.Task[object]") -> None:
    if not task.cancelled():
        task.exception()
