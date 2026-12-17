import asyncio
from collections.abc import Iterator
from contextlib import contextmanager


class SessionSignals:
    """Wakes this process's event streams as soon as their session records events.

    A stream in another gateway process is not woken, and finds the events at its next check.
    """

    def __init__(self) -> None:
        self._watchers: dict[str, set[asyncio.Event]] = {}

    def notify(self, session_id: str) -> None:
        for watcher in self._watchers.get(session_id, ()):
            watcher.set()

    @contextmanager
    def watch(self, session_id: str) -> Iterator[asyncio.Event]:
        watcher = asyncio.Event()
        self._watchers.setdefault(session_id, set()).add(watcher)
        try:
            yield watcher
        finally:
            watchers = self._watchers.get(session_id)
            if watchers is not None:
                watchers.discard(watcher)
                if not watchers:
                    del self._watchers[session_id]


SESSION_SIGNALS = SessionSignals()
