from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any, Literal, cast

from anthropic.types import (
    ServerToolUseBlock,
    WebSearchResultBlock,
    WebSearchToolResultBlock,
    WebSearchToolResultError,
)

from gateway.services.tools._native import SERVER_TOOL_USE_ID_PREFIX, NativeCall, Refusal
from gateway.services.tools._web_display import hits_to_show, search_query, take_last_hits
from gateway.services.tools._web_names import (
    WEB_RETRIEVAL_RESULT_MAX_BYTES,
    WEB_SEARCH_NATIVE_TYPE_PREFIX,
    WEB_SEARCH_TOOL_NAME,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from gateway.services._tool_loop import ToolBackend


def _result_block(tool_use_id: str, citations: list[WebSearchResultBlock]) -> WebSearchToolResultBlock:
    return WebSearchToolResultBlock(
        tool_use_id=tool_use_id,
        type="web_search_tool_result",
        content=citations,
    )


def _result_size(tool_use_id: str, citations: list[WebSearchResultBlock]) -> int:
    block = _result_block(tool_use_id, citations)
    return len(block.model_dump_json(exclude_none=True).encode("utf-8"))


def _append_bounded_citation(
    citations: list[WebSearchResultBlock],
    *,
    tool_use_id: str,
    url: str,
    title: str,
    page_age: str | None,
) -> None:
    """The size check is the backstop for the one unbounded field, the URL."""
    candidate = WebSearchResultBlock(
        type="web_search_result",
        url=url,
        title=title,
        page_age=page_age,
        encrypted_content="",
    )
    if _result_size(tool_use_id, [*citations, candidate]) > WEB_RETRIEVAL_RESULT_MAX_BYTES:
        return
    citations.append(candidate)


def _server_tool_use(tool_use_id: str, query: str) -> ServerToolUseBlock:
    return ServerToolUseBlock(
        id=tool_use_id,
        # Anthropic types this field as a Literal of its own server-tool names, but the shared
        # constant is a plain ``str``, so it is narrowed here.
        name=cast('Literal["web_search"]', WEB_SEARCH_TOOL_NAME),
        input={"query": query},
        type="server_tool_use",
    )


class MessagesWebSearchRendering:
    """``encrypted_content`` is required by the schema but is an Anthropic-signed blob, so it is
    sent empty rather than forged; a block echoed back to Anthropic is rejected.
    """

    def declared(self, tool_entry: Mapping[str, Any] | None) -> bool:
        """A dated or preview keyword is what Anthropic clients send and makes them expect blocks
        and citations; other names get plain text.
        """
        type_value = (tool_entry or {}).get("type")
        return isinstance(type_value, str) and type_value.startswith(WEB_SEARCH_NATIVE_TYPE_PREFIX)

    def started(self, call: NativeCall) -> list[Any]:
        return []

    def ran(self, call: NativeCall, pool: ToolBackend) -> list[Any]:
        """The hits come from the buffer only the gateway's own search backends keep, which tells a
        gateway-run search apart from an MCP server's tool of the same name.
        """
        hits = None if call.failed else take_last_hits(pool)
        if hits is None:
            return []
        tool_use_id = f"{SERVER_TOOL_USE_ID_PREFIX}{uuid.uuid4().hex}"
        citations: list[WebSearchResultBlock] = []
        for url, title, page_age in hits_to_show(hits):
            _append_bounded_citation(citations, tool_use_id=tool_use_id, url=url, title=title, page_age=page_age)
        return [_server_tool_use(tool_use_id, search_query(call.arguments)), _result_block(tool_use_id, citations)]

    def refused(self, call: NativeCall, reason: Refusal) -> list[Any]:
        tool_use_id = f"{SERVER_TOOL_USE_ID_PREFIX}{uuid.uuid4().hex}"
        return [
            _server_tool_use(tool_use_id, search_query(call.arguments)),
            WebSearchToolResultBlock(
                tool_use_id=tool_use_id,
                type="web_search_tool_result",
                content=WebSearchToolResultError(
                    type="web_search_tool_result_error",
                    error_code="max_uses_exceeded" if reason is Refusal.CALL_LIMIT else "invalid_tool_input",
                ),
            ),
        ]


RENDERING = MessagesWebSearchRendering()
