"""What the runner asks of an agent. Each adapter reports only what its agent really does."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

Emit = Callable[[dict[str, Any]], Awaitable[None]]
"""Takes one runner event (``contract.runner_event``), in the order the agent produced them."""

OnExit = Callable[[int], Awaitable[None]]
"""Called once with the exit code when the agent process ends on its own."""


@dataclass(frozen=True)
class Capabilities:
    interrupt: bool
    steer: bool
    resume: bool
    approvals: bool

    def as_dict(self) -> dict[str, bool]:
        return asdict(self)


class AgentSession(Protocol):
    @property
    def native_session_id(self) -> str | None: ...

    async def send_message(self, text: str, *, turn_id: str) -> None:
        """Starts the turn; the agent's output arrives through ``Emit`` and ends with a turn event."""
        ...

    async def interrupt(self) -> None: ...

    async def close(self) -> None: ...


class AgentAdapter(Protocol):
    name: str
    label: str
    capabilities: Capabilities

    async def start(self, *, cwd: Path, model: str | None, emit: Emit, on_exit: OnExit) -> AgentSession: ...
