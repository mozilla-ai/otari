"""How long an ingestion or removal loop waits after finding nothing to do."""

from __future__ import annotations

import asyncio


class WorkSignal:
    """Work queued in this process puts its idle loops back on the short poll.

    It may be raised before the queuing transaction commits: a loop that looks too early is on the short poll by
    then, so it looks again after one ``poll_interval``.
    """

    def __init__(self) -> None:
        self._waiting: set[asyncio.Event] = set()

    def raise_(self) -> None:
        for event in self._waiting:
            event.set()

    async def wait(self, seconds: float) -> bool:
        """Whether work was queued before ``seconds`` ran out."""
        event = asyncio.Event()
        self._waiting.add(event)
        try:
            async with asyncio.timeout(seconds):
                await event.wait()
        except TimeoutError:
            return False
        finally:
            self._waiting.discard(event)
        return True


work_queued = WorkSignal()


class IdlePoll:
    """Doubles one loop's wait from ``first`` to ``longest`` while nothing turns up.

    With ``longest`` no more than ``first``, every wait is ``first`` and queued work does not end it.
    """

    def __init__(self, first: float, longest: float) -> None:
        self._first = first
        self._longest = longest
        self._wait = first

    def start_over(self) -> None:
        self._wait = self._first

    async def rest(self) -> None:
        if self._longest <= self._first:
            await asyncio.sleep(self._first)
            return
        wait = self._wait
        self._wait = min(wait * 2, self._longest)
        if await work_queued.wait(wait):
            self._wait = self._first
