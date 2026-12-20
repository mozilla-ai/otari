from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from gateway.schemas.tools import OtariToolCallError, OtariToolCallSource
from gateway.services.tools._chat_tool_calls import chat_entry, ran_error, refusal_error
from gateway.services.tools._web_display import hits_to_show, search_query, take_last_hits
from gateway.services.tools._web_names import WEB_RETRIEVAL_RESULT_MAX_BYTES
from gateway.services.tools._web_search_responses import WEB_SEARCH_CALL_ID_PREFIX

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from any_search import SearchHit
    from gateway.services._tool_loop import ToolBackend
    from gateway.services.tools._native import NativeCall, Refusal


class ChatWebSearchRendering:
    """Both carry the same ``id``, in the Responses rendering's ``otari_ws_`` form, so a client
    replaces the started entry with the ended one.
    """

    def declared(self, tool_entry: Mapping[str, Any] | None) -> bool:
        del tool_entry
        return True

    def started(self, call: NativeCall) -> list[Any]:
        return [_entry(call, "in_progress")]

    def ran(self, call: NativeCall, pool: ToolBackend) -> list[Any]:
        if call.failed:
            return [_entry(call, "failed", error=ran_error(call, pool))]
        return [_entry(call, "completed", sources=_sources(take_last_hits(pool) or []))]

    def refused(self, call: NativeCall, reason: Refusal) -> list[Any]:
        return [_entry(call, "failed", error=refusal_error(reason))]


def _entry(
    call: NativeCall,
    status: Literal["in_progress", "completed", "failed"],
    *,
    sources: list[OtariToolCallSource] | None = None,
    error: OtariToolCallError | None = None,
) -> dict[str, Any]:
    return chat_entry(
        call,
        id_prefix=WEB_SEARCH_CALL_ID_PREFIX,
        kind="web_search",
        status=status,
        query=search_query(call.arguments),
        sources=sources,
        error=error,
    )


def _sources(results: Iterable[SearchHit]) -> list[OtariToolCallSource]:
    """The title and date are capped already; the byte limit is the backstop for the URL, which
    nothing else bounds.
    """
    sources: list[OtariToolCallSource] = []
    size = 0
    for url, title, date in hits_to_show(results):
        source = OtariToolCallSource(url=url, title=title, published_date=date)
        source_size = len(source.model_dump_json().encode())
        if size + source_size > WEB_RETRIEVAL_RESULT_MAX_BYTES:
            continue
        size += source_size
        sources.append(source)
    return sources


RENDERING = ChatWebSearchRendering()
