"""A chunk's ``delta`` is not used: the OpenAI Python SDK's stream helper merges a list there by
each item's ``index`` and raises on an item without one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from gateway.schemas.tools import OtariToolCall, OtariToolCallError
from gateway.services.tools._native import Refusal
from gateway.services.tools._search_trace import OTARI_SEARCH_TRACE_FIELD
from gateway.services.tools._web_tool_failure import (
    CALL_LIMIT_TAG,
    INTERNAL_ERROR_TAG,
    INVALID_INPUT_TAG,
    WebToolFailure,
)

if TYPE_CHECKING:
    from gateway.services._tool_loop import ToolBackend
    from gateway.services.tools._native import NativeCall

OTARI_TOOL_CALLS_FIELD = "otari_tool_calls"
_REPORT_FIELDS = (OTARI_TOOL_CALLS_FIELD, OTARI_SEARCH_TRACE_FIELD)

MCP_CALL_ID_PREFIX = "otari_mcp_"

# A tool's text can be a whole page or a long log; an entry carries at most this many UTF-8 bytes of
# it, while the model reads it whole.
REPORTED_TEXT_MAX_BYTES = 64 * 1024


def chat_entry(
    call: NativeCall,
    *,
    id_prefix: str,
    kind: Literal["web_search", "web_fetch", "code_execution", "mcp"],
    status: Literal["in_progress", "completed", "failed"],
    **fields: Any,
) -> dict[str, Any]:
    present = {name: value for name, value in fields.items() if value is not None}
    entry = OtariToolCall(id=f"{id_prefix}{call.token}", type=kind, status=status, **present)
    return entry.model_dump(mode="json", exclude_unset=True)


def capped(text: str) -> tuple[str, bool]:
    encoded = text.encode()
    if len(encoded) <= REPORTED_TEXT_MAX_BYTES:
        return text, False
    return encoded[:REPORTED_TEXT_MAX_BYTES].decode(errors="ignore"), True


def mcp_entry(
    call: NativeCall,
    server: str,
    status: Literal["in_progress", "completed", "failed"],
    output: str | None = None,
) -> dict[str, Any]:
    text, truncated = capped(output) if output is not None else (None, None)
    return chat_entry(
        call,
        id_prefix=MCP_CALL_ID_PREFIX,
        kind="mcp",
        status=status,
        server=server,
        name=call.name,
        output=text,
        truncated=truncated or None,
    )


def ran_error(call: NativeCall, pool: ToolBackend) -> OtariToolCallError | None:
    take_last_failure = getattr(pool, "take_last_failure", None)
    failure = take_last_failure() if take_last_failure is not None else None
    if failure is None and call.raised:
        failure = WebToolFailure.of(None, None, INTERNAL_ERROR_TAG)
    return OtariToolCallError.model_validate(failure.as_dict()) if failure is not None else None


def refusal_error(reason: Refusal) -> OtariToolCallError:
    tag = CALL_LIMIT_TAG if reason is Refusal.CALL_LIMIT else INVALID_INPUT_TAG
    return OtariToolCallError.model_validate(WebToolFailure.of(None, None, tag).as_dict())


def without_otari_reports(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A provider rejects a field it does not know, so the tool call entries and the search trace are
    taken off the assistant messages a client sends back.
    """
    return [
        {key: value for key, value in message.items() if key not in _REPORT_FIELDS}
        if message.get("role") == "assistant" and any(name in message for name in _REPORT_FIELDS)
        else message
        for message in messages
    ]
