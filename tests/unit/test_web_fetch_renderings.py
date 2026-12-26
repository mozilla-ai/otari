"""Web fetch's renderings: the server-tool pair on Messages and the ``otari_tool_calls`` entries on Chat Completions."""

from __future__ import annotations

from typing import Any

import pytest

from any_fetch import FetchedPage
from gateway.services.tools import (
    SERVER_TOOL_USE_ID_PREFIX,
    WEB_FETCH_TOOL_NAME,
    WEB_RETRIEVAL_RESULT_MAX_BYTES,
    Dialect,
    NativeCall,
    Refusal,
    WebToolFailure,
    native_rendering,
)


def _page(text: str = "page text", url: str = "https://example.com/a?token=secret#frag") -> FetchedPage:
    return FetchedPage(url=url, final_url=url, text=text, content_type="text/html", cost_source="none", raw={})


class _FetchBackendLike:
    """The gateway's own retrieval backend, as a rendering reads it."""

    def __init__(self, page: FetchedPage | None = None, failure: WebToolFailure | None = None) -> None:
        self._page = page
        self._failure = failure

    def take_last_fetch(self) -> FetchedPage | None:
        page, self._page = self._page, None
        return page

    def take_last_failure(self) -> WebToolFailure | None:
        failure, self._failure = self._failure, None
        return failure


class _ReadKeepingBackend(_FetchBackendLike):
    """A backend that is told which call's read to keep."""

    def __init__(self, page: FetchedPage | None = None, failure: WebToolFailure | None = None) -> None:
        super().__init__(page, failure)
        self.kept: list[str] = []

    def keep_last_read(self, key: str) -> None:
        self.kept.append(key)


class _McpPoolLike:
    """An MCP pool, which keeps no fetched page."""


def _rendering() -> Any:
    rendering = native_rendering(WEB_FETCH_TOOL_NAME, Dialect.MESSAGES)
    assert rendering is not None
    return rendering


def _call(*, failed: bool = False, raised: bool = False) -> NativeCall:
    return NativeCall(
        WEB_FETCH_TOOL_NAME, "toolu_1", {"url": "https://example.com/a?token=secret"}, failed=failed, raised=raised
    )


@pytest.mark.parametrize(
    ("tool_entry", "expected"),
    [
        ({"type": "web_fetch_20250910"}, True),
        ({"type": "web_fetch_preview"}, False),
        ({"type": "web_fetch_2025091"}, False),
        ({"type": "otari_web_fetch"}, False),
        ({}, False),
        (None, False),
    ],
)
def test_only_the_dated_keyword_asks_for_the_anthropic_pair(tool_entry: dict[str, Any] | None, expected: bool) -> None:
    assert _rendering().declared(tool_entry) is expected


def test_responses_does_not_announce_a_fetch() -> None:
    assert native_rendering(WEB_FETCH_TOOL_NAME, Dialect.RESPONSES) is None


def test_the_pair_carries_the_page_the_backend_kept_without_its_query() -> None:
    use, result = _rendering().ran(_call(), _FetchBackendLike(_page()))

    assert use.type == "server_tool_use"
    assert use.name == WEB_FETCH_TOOL_NAME
    assert use.id.startswith(SERVER_TOOL_USE_ID_PREFIX)
    assert use.input == {"url": "https://example.com/a"}
    assert result.type == "web_fetch_tool_result"
    assert result.tool_use_id == use.id
    assert result.content.type == "web_fetch_result"
    assert result.content.url == "https://example.com/a"
    assert result.content.content.source.data == "page text"


def test_the_document_is_bounded_like_the_model_facing_result() -> None:
    _, result = _rendering().ran(_call(), _FetchBackendLike(_page("x" * (WEB_RETRIEVAL_RESULT_MAX_BYTES * 2))))

    assert len(result.content.content.source.data.encode()) <= WEB_RETRIEVAL_RESULT_MAX_BYTES


def test_a_failed_fetch_is_reported_in_the_error_shape() -> None:
    use, result = _rendering().ran(_call(failed=True), _FetchBackendLike())

    assert result.tool_use_id == use.id
    assert result.content.type == "web_fetch_tool_result_error"
    assert result.content.error_code == "unavailable"


def test_an_mcp_tool_named_web_fetch_is_not_announced() -> None:
    assert _rendering().ran(_call(), _McpPoolLike()) == []


@pytest.mark.parametrize(
    ("reason", "error_code"),
    [(Refusal.CALL_LIMIT, "max_uses_exceeded"), (Refusal.INVALID_INPUT, "invalid_tool_input")],
)
def test_a_refused_fetch_reports_why_it_was_refused(reason: Refusal, error_code: str) -> None:
    use, result = _rendering().refused(_call(), reason)

    assert result.tool_use_id == use.id
    assert result.content.error_code == error_code


def _chat_rendering() -> Any:
    rendering = native_rendering(WEB_FETCH_TOOL_NAME, Dialect.CHAT)
    assert rendering is not None
    return rendering


@pytest.mark.parametrize("tool_entry", [{"type": "otari_web_fetch"}, {"type": "web_fetch_20250910"}, None])
def test_chat_reports_every_declaration_of_the_fetch(tool_entry: dict[str, Any] | None) -> None:
    assert _chat_rendering().declared(tool_entry) is True


def test_a_chat_fetch_is_announced_with_its_url_and_ended_under_the_same_id() -> None:
    call = _call()

    [started] = _chat_rendering().started(call)
    [ended] = _chat_rendering().ran(call, _FetchBackendLike(_page()))

    assert started == {
        "id": started["id"],
        "type": "web_fetch",
        "status": "in_progress",
        "url": "https://example.com/a",
    }
    assert started["id"].startswith("otari_wf_")
    assert ended == {**started, "status": "completed"}


def test_a_completed_chat_fetch_has_the_backend_keep_its_read_under_the_entrys_id() -> None:
    backend = _ReadKeepingBackend(_page())

    [ended] = _chat_rendering().ran(_call(), backend)

    assert backend.kept == [ended["id"]]


def test_a_failed_chat_fetch_has_the_backend_keep_no_read() -> None:
    """A fetch a guardrail withheld from the model ends as failed after the backend read the page."""
    backend = _ReadKeepingBackend(_page())

    _chat_rendering().ran(_call(failed=True), backend)

    assert backend.kept == []


def test_a_chat_fetch_entry_never_carries_the_page() -> None:
    [ended] = _chat_rendering().ran(_call(), _FetchBackendLike(_page("page text only the model reads")))

    assert "page text" not in str(ended)


def test_a_failed_chat_fetch_carries_the_failure_the_backend_kept() -> None:
    failure = WebToolFailure.of("builtin", 503, "http_status")
    backend = _FetchBackendLike(failure=failure)

    [ended] = _chat_rendering().ran(_call(failed=True), backend)

    assert ended["status"] == "failed"
    assert ended["error"] == {"provider": "builtin", "status": 503, "tag": "http_status", "retryable": True}
    assert backend.take_last_failure() is None, "the rendering takes the failure, so no later call shows it"


def test_a_failed_chat_fetch_on_a_pool_that_keeps_no_failure_has_no_error() -> None:
    [ended] = _chat_rendering().ran(_call(failed=True), _McpPoolLike())

    assert ended["status"] == "failed"
    assert "error" not in ended


def test_a_chat_fetch_that_raised_on_a_pool_that_keeps_no_failure_is_an_internal_error() -> None:
    [ended] = _chat_rendering().ran(_call(failed=True, raised=True), _McpPoolLike())

    assert ended["status"] == "failed"
    assert ended["error"] == {"provider": None, "status": None, "tag": "internal_error", "retryable": False}


def test_a_chat_fetch_that_raised_carries_the_failure_the_backend_kept_over_internal_error() -> None:
    backend = _FetchBackendLike(failure=WebToolFailure.of("builtin", 404, "http_status"))

    [ended] = _chat_rendering().ran(_call(failed=True, raised=True), backend)

    assert ended["error"] == {"provider": "builtin", "status": 404, "tag": "http_status", "retryable": False}
    assert backend.take_last_failure() is None


def test_a_completed_chat_fetch_takes_the_failure_the_backend_kept() -> None:
    """Otherwise a later failed fetch on a pool keeping nothing new would show this call's failure."""
    backend = _FetchBackendLike(_page(), failure=WebToolFailure.of("builtin", 503, "http_status"))

    [ended] = _chat_rendering().ran(_call(), backend)

    assert ended["status"] == "completed"
    assert "error" not in ended
    assert backend.take_last_failure() is None


@pytest.mark.parametrize(
    ("reason", "tag"), [(Refusal.CALL_LIMIT, "call_limit"), (Refusal.INVALID_INPUT, "invalid_input")]
)
def test_a_refused_chat_fetch_fails_with_the_refusal_tag(reason: Refusal, tag: str) -> None:
    [ended] = _chat_rendering().refused(_call(), reason)

    assert ended["status"] == "failed"
    assert ended["error"] == {"provider": None, "status": None, "tag": tag, "retryable": False}
