"""A gateway-run call is billed, so the cap applies in every wire format and only the refusal's
shape differs. ``web_search_max_calls`` bounds Search and Fetch together.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gateway.services.tool_usage import is_tool_error

if TYPE_CHECKING:
    from collections.abc import Mapping

    from gateway.services._tool_loop import ToolBackend
    from gateway.services.tools._web_call_cap import WebToolCallCap

MAX_USES_EXCEEDED_ERROR = "[tool error] max_uses_exceeded"


class ToolUseBudget:
    """A cap of ``0`` is a cap; one budget spends across every routing attempt of a request, and
    mutation is unsynchronized because rounds run sequentially.
    """

    def __init__(
        self,
        max_uses: Mapping[str, int],
        *,
        call_cap: WebToolCallCap | None = None,
        call_capped: frozenset[str] = frozenset(),
        own_caps: Mapping[str, WebToolCallCap] | None = None,
    ) -> None:
        self._remaining = dict(max_uses)
        self._call_cap = call_cap
        # Tools with an allowance apart from the one Search and Fetch share (file search).
        self._own_caps = dict(own_caps or {})
        # The request's own Search and Fetch, which ``call_cap`` bounds; an MCP tool of
        # the same name, possible when the request runs only the other one, is not.
        self._call_capped = call_capped

    def caps(self, pool: ToolBackend, name: str) -> bool:
        """Ownership alone cannot tell the gateway's tool from an MCP tool of the same name; a
        request whose MCP servers expose a tool named like a declared built-in is refused.
        """
        return name in self._remaining and pool.owns_tool(name)

    def exhausted(self, name: str) -> bool:
        return name in self._remaining and self._remaining[name] <= 0

    def used_up(self, name: str) -> bool:
        if self.exhausted(name):
            return True
        if (own := self._own_caps.get(name)) is not None and own.reached:
            return True
        return name in self._call_capped and self._call_cap is not None and self._call_cap.reached

    def record(self, name: str, result: str) -> None:
        """Failure is read off the ``[tool error]`` sentinel rather than an exception, because the
        sentinel is what decides billable, and the cap and the bill have to agree.
        """
        if name in self._remaining and not is_tool_error(result):
            self._remaining[name] -= 1


def is_capped_call(budget: ToolUseBudget | None, pool: ToolBackend, name: str) -> bool:
    return budget is not None and budget.caps(pool, name)
