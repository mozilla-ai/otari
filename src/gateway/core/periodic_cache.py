"""Generic async periodic-refresh cache holding an immutable snapshot."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Generic, TypeVar

from gateway.log_config import logger

S = TypeVar("S")


async def run_periodic_refresher(
    interval_seconds: float,
    refresh: Callable[[], Awaitable[object]],
    *,
    name: str,
    on_error: Callable[[Exception], str | None] | None = None,
) -> None:
    """Reload a cache forever on ``interval_seconds``; propagates cancellation."""
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            await refresh()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            detail = on_error(exc) if on_error is not None else None
            if detail is not None:
                logger.warning("%s refresh failed (%s); retrying in %ss", name, detail, interval_seconds)
            else:
                logger.warning("%s refresh failed; retrying in %ss", name, interval_seconds, exc_info=True)


class PeriodicCache(Generic[S]):
    """In-memory cache holding an immutable snapshot refreshed on a timer."""

    def __init__(
        self,
        *,
        empty: S | Callable[[], S],
        loader: Callable[[], Awaitable[S]],
        name: str,
        on_error: Callable[[Exception], str | None] | None = None,
    ) -> None:
        self._empty_factory: Callable[[], S] = empty if callable(empty) else (lambda: empty)
        self._loader = loader
        self._name = name
        self._on_error = on_error
        self._snapshot: S = self._empty_factory()
        self._version: int = 0

    @property
    def snapshot(self) -> S:
        """Current immutable snapshot."""
        return self._snapshot

    def replace(self, snapshot: S) -> None:
        """Atomically replace the current snapshot and bump the version."""
        self._version += 1
        self._snapshot = snapshot

    def reset(self) -> None:
        """Reset to the empty snapshot."""
        self._snapshot = self._empty_factory()

    async def refresh_with(self, loader: Callable[[], Awaitable[S]]) -> S:
        """Invoke ``loader`` and store its result unless a concurrent write landed."""
        version = self._version
        fresh = await loader()
        if self._version == version:
            self._version += 1
            self._snapshot = fresh
        return self._snapshot

    async def refresh(self) -> S:
        """Invoke the configured loader and store its result unless a concurrent write landed."""
        return await self.refresh_with(self._loader)

    async def load_at_startup(self, *, failure_message: str | None = None) -> S | None:
        """Reset and prime the cache at startup, logging errors without raising."""
        self.reset()
        try:
            return await self.refresh()
        except Exception as exc:
            detail = self._on_error(exc) if self._on_error is not None else None
            message = failure_message or f"Failed to load {self._name}"
            if detail is not None:
                logger.error("%s (%s)", message, detail)
            else:
                logger.exception("%s", message)
            return None

    async def run_refresher(self, interval_seconds: float, *, name: str | None = None) -> None:
        """Reload the cache forever on ``interval_seconds``; propagates cancellation."""
        await run_periodic_refresher(
            interval_seconds,
            self.refresh,
            name=name or self._name,
            on_error=self._on_error,
        )
