from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from openai.types.responses import ResponseFunctionWebSearch
from openai.types.responses.response_function_web_search import ActionSearch

if TYPE_CHECKING:
    from collections.abc import Mapping

    from gateway.services._tool_loop import ToolBackend
    from gateway.services.tools._native import NativeCall, Refusal

# OpenAI issues ``ws_`` ids, so a reserved prefix tells an echoed item apart from one describing a
# search OpenAI's own tool ran.
WEB_SEARCH_CALL_ID_PREFIX = "otari_ws_"


def _field(value: Any, name: str) -> Any:
    """``value[name]`` or ``value.name``: an extra arrives as a dict, a declared field as a model."""
    return value.get(name) if isinstance(value, dict) else getattr(value, name, None)


def _reported_searches(usage: Any) -> int | None:
    extras = getattr(usage, "model_extra", None) or {}
    count = _field(_field(extras.get("tool_usage"), "web_search"), "num_requests")
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        return None
    return count


def provider_web_searches(response: Any) -> int:
    """OpenAI reports them as ``usage.tool_usage.web_search.num_requests``, which its SDK does not
    declare. Without it, each provider ``web_search_call`` item counts as one.
    """
    reported = _reported_searches(getattr(response, "usage", None))
    if reported is not None:
        return reported
    return sum(
        1
        for item in getattr(response, "output", None) or []
        if _field(item, "type") == "web_search_call"
        and not str(_field(item, "id") or "").startswith(WEB_SEARCH_CALL_ID_PREFIX)
    )


def with_provider_web_searches(usage: Any, searches: int) -> Any:
    extras = dict(getattr(usage, "model_extra", None) or {})
    tool_usage = extras.get("tool_usage")
    if not isinstance(tool_usage, dict):
        tool_usage = {}
    web_search = tool_usage.get("web_search")
    if not isinstance(web_search, dict):
        web_search = {}
    counted = {**tool_usage, "web_search": {**web_search, "num_requests": searches}}
    return usage.model_copy(update={**extras, "tool_usage": counted}, deep=True)


class ResponsesWebSearchRendering:
    """The item needs only an id, action and status, so it expresses gateway tool work natively
    without forging signed content.
    """

    def declared(self, tool_entry: Mapping[str, Any] | None) -> bool:
        del tool_entry
        return True

    def started(self, call: NativeCall) -> list[Any]:
        return []

    def ran(self, call: NativeCall, pool: ToolBackend) -> list[Any]:
        """This vocabulary reports that a search happened rather than what it found, so a search
        that returned no hits is still completed.
        """
        return [
            ResponseFunctionWebSearch(
                id=f"{WEB_SEARCH_CALL_ID_PREFIX}{uuid.uuid4().hex}",
                action=ActionSearch(type="search", query=str(call.arguments.get("query") or "")),
                status="failed" if call.failed else "completed",
                type="web_search_call",
            )
        ]

    def refused(self, call: NativeCall, reason: Refusal) -> list[Any]:
        return []


RENDERING = ResponsesWebSearchRendering()
