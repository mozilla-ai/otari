from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from gateway.schemas.tools import OtariToolCallError
from gateway.services.tools._chat_tool_calls import chat_entry, ran_error, refusal_error
from gateway.services.tools._web_display import fetch_display_url, keep_last_read

if TYPE_CHECKING:
    from collections.abc import Mapping

    from gateway.services._tool_loop import ToolBackend
    from gateway.services.tools._native import NativeCall, Refusal

WEB_FETCH_CALL_ID_PREFIX = "otari_wf_"


class ChatWebFetchRendering:
    """An entry names the URL the model asked for, without its query string and fragment, and never
    carries the page.
    """

    def declared(self, tool_entry: Mapping[str, Any] | None) -> bool:
        del tool_entry
        return True

    def started(self, call: NativeCall) -> list[Any]:
        return [_entry(call, "in_progress")]

    def ran(self, call: NativeCall, pool: ToolBackend) -> list[Any]:
        error = ran_error(call, pool)
        if not call.failed:
            entry = _entry(call, "completed")
            keep_last_read(pool, entry["id"])
            return [entry]
        return [_entry(call, "failed", error=error)]

    def refused(self, call: NativeCall, reason: Refusal) -> list[Any]:
        return [_entry(call, "failed", error=refusal_error(reason))]


def _entry(
    call: NativeCall,
    status: Literal["in_progress", "completed", "failed"],
    *,
    error: OtariToolCallError | None = None,
) -> dict[str, Any]:
    return chat_entry(
        call,
        id_prefix=WEB_FETCH_CALL_ID_PREFIX,
        kind="web_fetch",
        status=status,
        url=fetch_display_url(call.arguments.get("url")),
        error=error,
    )


RENDERING = ChatWebFetchRendering()
