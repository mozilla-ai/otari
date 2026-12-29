"""An adapter owns transport only; policy, allow-list, usage, staging and outputs belong to
``SandboxBackend``. Not frozen pre-1.0.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Protocol

from gateway.types.code_execution import ResultBlock

__all__ = [
    "CodeExecutionPort",
    "CodeExecutionSession",
    "OutputOverBudget",
    "SandboxFileEntry",
    "SandboxNotReachableError",
    "SandboxSessionGoneError",
    "SandboxUnavailableError",
]


class SandboxNotReachableError(RuntimeError):
    """Adapters raise this for every terminal transport failure, including a backend whose response
    does not match the contract.
    """


class SandboxUnavailableError(SandboxNotReachableError):
    def __init__(self, retry_after: str | None = None) -> None:
        super().__init__("sandbox temporarily unavailable")
        # Forward only validated delay-seconds.
        self.retry_after = (
            retry_after
            if retry_after and retry_after.isascii() and retry_after.isdigit() and len(retry_after) <= 6
            else None
        )


class SandboxSessionGoneError(SandboxNotReachableError):
    """The provider answered that the lease has lapsed, so the container the caller named is gone
    rather than the backend being down.
    """


class OutputOverBudget(Exception): ...


@dataclass(frozen=True)
class SandboxFileEntry:
    """``modified_at`` is ``None`` where the provider does not say. Directories are not entries:
    nothing above the port can fetch one.
    """

    path: str
    size_bytes: int
    modified_at: float | None = None


class CodeExecutionSession(Protocol):
    @property
    def session_id(self) -> str: ...

    @property
    def holds_across_requests(self) -> bool:
        """``keep_alive_s`` asks; this answers: the caller records a resumable lease only where
        true, so a container id is never handed out for a sandbox gone by the next request.
        """
        ...

    def discard(self) -> None:
        """Idempotent and never raises; holding a leased but unused sandbox would bill the
        deployment.
        """
        ...

    async def execute(self, code: str, *, language: str, timeout_s: float) -> ResultBlock:
        """A failing program is a successful execution reported via ``return_code`` and ``stderr``;
        only a sandbox that could not run it raises :class:`SandboxNotReachableError`.
        """
        ...

    async def put_file(self, path: str, data: bytes, *, mime_type: str) -> None: ...

    async def list_files(self) -> list[SandboxFileEntry]: ...

    def read_file(self, path: str, *, budget_bytes: int) -> AsyncGenerator[bytes, None]:
        """Run output is untrusted and unbounded, so an adapter must establish size before holding
        bytes and raise :class:`OutputOverBudget`.
        """
        ...


class CodeExecutionPort(Protocol):
    @property
    def label(self) -> str:
        """Never a credential."""
        ...

    @property
    def languages(self) -> tuple[str, ...]:
        """Lowercase names such as ``python``; a call naming any other is refused before it reaches
        a session.
        """
        ...

    def open_session(
        self,
        *,
        image: str | None = None,
        timeout_s: float,
        session_ttl_s: float,
        resume: str | None = None,
        keep_alive_s: float | None = None,
    ) -> AbstractAsyncContextManager[CodeExecutionSession]:
        """``session_ttl_s`` is the whole lease's lifetime, ``timeout_s`` one execute; ``resume``
        raises :class:`SandboxSessionGoneError` if gone.
        """
        ...
