"""Concurrent callers of one key share a single build, and a finished build is kept for a short while."""

import asyncio
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Hashable
from typing import Generic, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


class SingleFlightCache(Generic[K, V]):
    """The build runs in a task of its own, so a caller that is canceled leaves it running for the
    others. A failed build is raised to everyone waiting on it and never kept.

    At most ``max_concurrent_builds`` builds run at once. A build waits for its turn before it calls
    ``build``, so the waiting holds nothing the builder would open, such as a database connection.

    An entry is as old as the moment its build began, since that is when it read what it holds. A
    ``ttl_seconds`` of zero shares a build between callers in flight and keeps nothing.
    """

    def __init__(
        self,
        *,
        ttl_seconds: float,
        max_entries: int,
        max_concurrent_builds: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_seconds = ttl_seconds
        self._max_entries = max_entries
        self._clock = clock
        self._turns = asyncio.Semaphore(max_concurrent_builds)
        self._entries: OrderedDict[K, tuple[float, V]] = OrderedDict()
        self._in_flight: dict[K, asyncio.Task[V]] = {}
        self._generation = 0

    @property
    def size(self) -> int:
        return len(self._entries)

    async def get(self, key: K, build: Callable[[], Awaitable[V]]) -> V:
        kept = self._entries.get(key)
        if kept is not None:
            if kept[0] > self._clock():
                self._entries.move_to_end(key)
                return kept[1]
            del self._entries[key]
        task = self._in_flight.get(key)
        if task is None:
            task = asyncio.create_task(self._run(key, build, generation=self._generation))
            task.add_done_callback(_consume_exception)
            self._in_flight[key] = task
        return await asyncio.shield(task)

    async def _run(self, key: K, build: Callable[[], Awaitable[V]], *, generation: int) -> V:
        try:
            async with self._turns:
                started = self._clock()
                value = await build()
        finally:
            if self._in_flight.get(key) is asyncio.current_task():
                del self._in_flight[key]
        if generation == self._generation:
            self._keep(key, started + self._ttl_seconds, value)
        return value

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

    def clear(self) -> None:
        """A build already running finishes for those waiting on it but is not kept, and nobody new joins it."""
        self._generation += 1
        self._entries.clear()
        self._in_flight.clear()


def _consume_exception(task: "asyncio.Task[object]") -> None:
    if not task.cancelled():
        task.exception()
