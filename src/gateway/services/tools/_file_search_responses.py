"""File search in the OpenAI Responses server-tool vocabulary: the ``file_search_call`` output item."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from openai.types.responses import ResponseFileSearchToolCall
from openai.types.responses.response_file_search_tool_call import Result

from gateway.services.tools._file_search_citations import FileSearchCitations

if TYPE_CHECKING:
    from collections.abc import Mapping

    from gateway.services._tool_loop import ToolBackend
    from gateway.services.tools._file_search_backend import FileSearchCall
    from gateway.services.tools._native import NativeCall, Refusal

# The gateway's own ``file_search_call`` item ids. OpenAI issues ``fs_`` ids, so a reserved
# prefix is what lets an echoed item be told apart from one OpenAI's own tool ran.
FILE_SEARCH_CALL_ID_PREFIX = "otari_fs_"


def _attributes(value: Mapping[str, Any] | None) -> dict[str, str | float | bool] | None:
    """The attributes OpenAI's result carries: strings, numbers and booleans only."""
    if not value:
        return None
    return {key: item for key, item in value.items() if isinstance(item, str | int | float | bool)}


class ResponsesFileSearchRendering:
    """Gateway-run file searches as ``file_search_call`` items, with their results only where ``include`` asked."""

    CALL_ID_PREFIX = FILE_SEARCH_CALL_ID_PREFIX

    def declared(self, tool_entry: Mapping[str, Any] | None) -> bool:
        """Every caller: the item forges nothing, and it is how a Responses client learns a search ran."""
        del tool_entry
        return True

    def started(self, call: NativeCall) -> list[Any]:
        """Nothing: the item is announced once the search has ended, with its status."""
        return []

    def ran(self, call: NativeCall, pool: ToolBackend) -> list[Any]:
        """The item for one call: ``failed`` where no store was searched, ``incomplete`` where only some were.

        The passages of a call that did not fail become citable in the answer.
        """
        take: Any = getattr(pool, "take_last_call", None)
        last: FileSearchCall | None = take() if callable(take) else None
        query = last.query if last is not None else str(call.arguments.get("query") or "")
        failed = call.failed or call.raised or (last is not None and last.failure_tag is not None)
        partial = last is not None and last.partial
        citations = getattr(pool, "citations", None)
        if not failed and last is not None and isinstance(citations, FileSearchCitations):
            # Only now: a guardrail that withheld the passages from the model fails the call.
            citations.keep(last.shown)
        results = None
        if not failed and last is not None and getattr(pool, "include_results", False):
            results = [
                Result(
                    file_id=hit.file_id,
                    filename=hit.filename,
                    score=hit.score,
                    text=hit.text,
                    attributes=_attributes(hit.attributes),
                )
                for hit in last.hits
            ]
        return [
            ResponseFileSearchToolCall(
                id=f"{FILE_SEARCH_CALL_ID_PREFIX}{uuid.uuid4().hex}",
                queries=[query] if query else [],
                status="failed" if failed else "incomplete" if partial else "completed",
                type="file_search_call",
                results=results,
            )
        ]

    def refused(self, call: NativeCall, reason: Refusal) -> list[Any]:
        """Nothing: no search ran, so there is nothing to announce."""
        return []


RENDERING = ResponsesFileSearchRendering()
