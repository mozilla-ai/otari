"""One store counts per process, so each replica admits the full limit; another counts where all
replicas read.
"""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class RateLimitWindow:
    allowed: bool
    """Whether the entry fit, in which case it is now counted."""
    count: int
    """What the entries in the window cost, this one included when it was allowed."""
    reset_after: float
    """Seconds until the oldest counted entry leaves the window."""
    handle: str | None = None
    """The admitted entry, for :meth:`RateLimitStorePort.settle`; ``None`` when refused."""


class RateLimitStorePort(Protocol):
    async def hit(self, key: str, limit: int, window_sec: float, cost: int = 1) -> RateLimitWindow:
        """Checking and counting are one step, so two callers cannot both take the last of the
        limit.
        """
        ...

    async def settle(self, key: str, handle: str, cost: int) -> None:
        """Admitted on an estimate and settled on actual use; never refuses and does nothing once
        the entry has left the window.
        """
        ...

    async def acquire(self, key: str, limit: int, lease_sec: float) -> str | None:
        """Held until :meth:`release` or until ``lease_sec`` passes, so a process that dies holding
        a slot does not keep it forever.
        """
        ...

    async def release(self, key: str, lease: str) -> None:
        """Give back a slot :meth:`acquire` returned; a no-op once its lease has run out."""
        ...

    async def aclose(self) -> None: ...


__all__ = ["RateLimitStorePort", "RateLimitWindow"]
