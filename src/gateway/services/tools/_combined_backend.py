from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gateway.services._tool_loop import ToolBackend


class CombinedToolBackend:
    """A call runs on the first backend that owns its name, so put the gateway's own backends ahead
    of MCP.
    """

    def __init__(self, backends: Sequence[ToolBackend]) -> None:
        self._backends = tuple(backends)

    @property
    def openai_tools(self) -> list[dict[str, Any]]:
        return [tool for backend in self._backends for tool in backend.openai_tools]

    def owns_tool(self, name: str) -> bool:
        return self.backend_for(name) is not None

    def backend_for(self, name: str) -> ToolBackend | None:
        return next((backend for backend in self._backends if backend.owns_tool(name)), None)

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        backend = self.backend_for(name)
        if backend is None:
            raise KeyError(f"No tool backend owns tool {name!r}")
        return await backend.call_tool(name, arguments)

    def purpose_hints(self) -> list[tuple[str, str]]:
        return [hint for backend in self._backends for hint in backend.purpose_hints()]


def owning_backend(pool: ToolBackend, name: str) -> ToolBackend:
    if isinstance(pool, CombinedToolBackend):
        return pool.backend_for(name) or pool
    return pool
