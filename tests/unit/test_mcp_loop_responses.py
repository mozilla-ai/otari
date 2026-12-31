"""Unit tests for the Responses API MCP tool-use loop and tool-format helpers.

Mirrors :mod:`tests.unit.test_mcp_loop` and
:mod:`tests.unit.test_mcp_loop_messages` semantically — same scenarios
expressed in the Responses API ``output`` items + ``function_call_output``
input items shape.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any, cast

import pytest
from any_llm.types.responses import Response, ResponseStreamEvent
from openai.types.responses import (
    ResponseCompactionItem,
    ResponseCompletedEvent,
    ResponseCustomToolCall,
    ResponseFailedEvent,
    ResponseFunctionCallArgumentsDeltaEvent,
    ResponseFunctionCallArgumentsDoneEvent,
    ResponseFunctionShellToolCall,
    ResponseFunctionToolCall,
    ResponseFunctionWebSearch,
    ResponseIncompleteEvent,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseReasoningItem,
    ResponseTextDeltaEvent,
    ResponseToolSearchCall,
    ResponseUsage,
)
from openai.types.responses.response import IncompleteDetails, ToolUsage, ToolUsageWebSearch
from openai.types.responses.response_output_item import McpApprovalRequest
from openai.types.responses.response_usage import InputTokensDetails, OutputTokensDetails
from openresponses_types.types import InputTokensDetails as BridgedInputTokensDetails

from any_search import SearchHit
from gateway.api.routes.responses import _response_usage
from gateway.core.config import GatewayConfig
from gateway.core.usage import provider_code_executions_of
from gateway.log_config import logger
from gateway.services import mcp_loop_responses as responses_loop_module
from gateway.services._tool_loop import FINAL_ROUND_NOTE, INVALID_ARGUMENTS_ERROR
from gateway.services.mcp_loop_responses import (
    responses_tool_loop,
    responses_tool_loop_stream,
)
from gateway.services.sandbox_backend import CODE_EXECUTION_TOOL_NAME, CodeExecution
from gateway.services.tool_format import (
    inject_purpose_hints_responses,
    openai_to_responses_tools,
)
from gateway.services.tools import (
    CODE_INTERPRETER_CALL_ID_PREFIX,
    WEB_SEARCH_CALL_ID_PREFIX,
    WEB_SEARCH_TOOL_NAME,
    ToolUseBudget,
    WebSearchBackend,
    WebToolCallCap,
    provider_web_searches,
    resolve_in_loop_search,
    with_provider_web_searches,
)
from gateway.types.code_execution import ResultBlock

_SEARCH = frozenset({WEB_SEARCH_TOOL_NAME})


def _use_budget(max_uses: int) -> ToolUseBudget:
    """A cap on the gateway's own searches, which is the tool these loops run."""
    return ToolUseBudget({WEB_SEARCH_TOOL_NAME: max_uses})


class _FakePool:
    """Stand-in for MCPClientPool — same duck-typed surface as the other tests' _FakePool."""

    def __init__(
        self,
        tool_names: list[str],
        purpose_hints: list[tuple[str, str]] | None = None,
        results: dict[str, str] | None = None,
    ):
        self._tool_names = set(tool_names)
        self._hints = purpose_hints or []
        self._results = results or {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    @property
    def openai_tools(self) -> list[dict[str, Any]]:
        return [
            {"type": "function", "function": {"name": n, "description": "", "parameters": {}}}
            for n in sorted(self._tool_names)
        ]

    def owns_tool(self, name: str) -> bool:
        return name in self._tool_names

    def purpose_hints(self) -> list[tuple[str, str]]:
        return list(self._hints)

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        self.calls.append((name, arguments))
        if name not in self._results:
            return f"ran {name}"
        return self._results[name]


def _function_call(
    call_id: str,
    name: str,
    arguments: str,
) -> ResponseFunctionToolCall:
    return ResponseFunctionToolCall(
        type="function_call",
        call_id=call_id,
        name=name,
        arguments=arguments,
    )


def _compaction(item_id: str = "cmp_1") -> ResponseCompactionItem:
    return ResponseCompactionItem(
        id=item_id,
        type="compaction",
        encrypted_content=f"opaque-{item_id}",
    )


def _response(
    *,
    output: list[Any] | None = None,
    status: str = "completed",
    input_tokens: int = 1,
    output_tokens: int = 1,
    cached_tokens: int = 0,
    reasoning_tokens: int = 0,
) -> Response:
    """Build a minimal Response. Many required fields are filled with neutral defaults."""
    return Response(
        id="resp_test",
        created_at=0.0,
        model="fake",
        object="response",
        status=cast(Any, status),
        output=output or [],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
        usage=ResponseUsage(
            input_tokens=input_tokens,
            input_tokens_details=InputTokensDetails(cached_tokens=cached_tokens, cache_write_tokens=0),
            output_tokens=output_tokens,
            output_tokens_details=OutputTokensDetails(reasoning_tokens=reasoning_tokens),
            total_tokens=input_tokens + output_tokens,
        ),
        error=None,
        incomplete_details=None,
        instructions=None,
        metadata=None,
        temperature=None,
        top_p=None,
    )


# ---------- pure helpers ----------


def test_openai_to_responses_tools_flattens_function_shape() -> None:
    out = openai_to_responses_tools(
        [{"type": "function", "function": {"name": "fetch", "description": "d", "parameters": {"type": "object"}}}]
    )
    assert out == [{"type": "function", "name": "fetch", "description": "d", "parameters": {"type": "object"}}]


def test_openai_to_responses_tools_omits_missing_optional_fields() -> None:
    out = openai_to_responses_tools([{"type": "function", "function": {"name": "noop"}}])
    assert out == [{"type": "function", "name": "noop"}]


def test_openai_to_responses_tools_passes_already_flat_shapes_through() -> None:
    flat = {"type": "function", "name": "lookup", "parameters": {"type": "object"}}
    out = openai_to_responses_tools([flat])
    assert out == [flat]


def test_inject_purpose_hints_responses_no_hints_returns_unchanged() -> None:
    kwargs: dict[str, Any] = {"instructions": "be helpful"}
    assert inject_purpose_hints_responses(kwargs, [])["instructions"] == "be helpful"


def test_inject_purpose_hints_responses_inserts_when_no_instructions() -> None:
    kwargs: dict[str, Any] = {}
    out = inject_purpose_hints_responses(kwargs, [("calendar", "for scheduling")])
    assert "calendar" in out["instructions"]
    assert "for scheduling" in out["instructions"]


def test_inject_purpose_hints_responses_prepends_existing_instructions() -> None:
    kwargs: dict[str, Any] = {"instructions": "be helpful"}
    out = inject_purpose_hints_responses(kwargs, [("cal", "use it")])
    assert "cal" in out["instructions"]
    assert "be helpful" in out["instructions"]
    assert out["instructions"].index("cal") < out["instructions"].index("be helpful")


# ---------- non-streaming loop ----------


@pytest.mark.asyncio
async def test_loop_returns_immediately_when_no_function_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    async def fake_aresponses(**kwargs: Any) -> Response:
        calls.append(kwargs)
        return _response(output=[], status="completed")

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    pool = _FakePool(tool_names=["fetch_url"])
    out = await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": [{"role": "user", "content": "hi"}]},
        pool=cast(Any, pool),
        max_iterations=5,
    )
    assert out.status == "completed"
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_loop_executes_owned_function_call_and_completes(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter(
        [
            _response(output=[_function_call("call_1", "fetch_url", '{"u":"x"}')]),
            _response(output=[], status="completed"),
        ]
    )
    captured_inputs: list[Any] = []

    async def fake_aresponses(**kwargs: Any) -> Response:
        # Snapshot the input list — the loop mutates it across iterations.
        captured_inputs.append(list(kwargs["input_data"]))
        return next(responses)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})
    out = await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": [{"role": "user", "content": "fetch x"}]},
        pool=cast(Any, pool),
        max_iterations=5,
    )

    assert pool.calls == [("fetch_url", {"u": "x"})]
    # Second call's input must include the function_call item + the
    # matching function_call_output item appended to the running list.
    second_input = captured_inputs[1]
    types = [item.get("type") for item in second_input if isinstance(item, dict)]
    assert "function_call" in types
    assert "function_call_output" in types
    output_item = next(
        item for item in second_input if isinstance(item, dict) and item.get("type") == "function_call_output"
    )
    assert output_item["call_id"] == "call_1"
    assert output_item["output"] == "ok"
    assert out.status == "completed"


class _FakeSearchPool(_FakePool):
    """A pool that owns ``web_search`` and buffers hits like the real search backend.

    ``take_last_hits`` is what marks it as the gateway's own search rather than
    an MCP server that happens to expose the same tool name.
    """

    def __init__(self) -> None:
        super().__init__(tool_names=["web_search"], results={"web_search": "[1] Result\nhttps://a"})

    def take_last_hits(self) -> list[SearchHit]:
        return [SearchHit(url="https://a", title="A", raw={})]


@pytest.mark.asyncio
async def test_max_uses_refuses_a_search_past_the_cap_and_announces_only_the_one_that_ran(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two searches in one round with one left.

    The refused one is a tool error, and no ``web_search_call`` claims it happened.
    """
    responses = iter(
        [
            _response(
                output=[
                    _function_call("c1", "web_search", '{"query": "first"}'),
                    _function_call("c2", "web_search", '{"query": "second"}'),
                ]
            ),
            _response(output=[], status="completed"),
        ]
    )
    captured_inputs: list[Any] = []

    async def fake_aresponses(**kwargs: Any) -> Response:
        captured_inputs.append(list(kwargs["input_data"]))
        return next(responses)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)
    pool = _FakeSearchPool()

    out = await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": [{"role": "user", "content": "hi"}]},
        pool=cast(Any, pool),
        max_iterations=5,
        use_budget=_use_budget(1),
        native_tools=_SEARCH,
    )

    assert pool.calls == [("web_search", {"query": "first"})]
    refused = next(
        item
        for item in captured_inputs[1]
        if isinstance(item, dict) and item.get("type") == "function_call_output" and item.get("call_id") == "c2"
    )
    assert refused["output"] == "[tool error] max_uses_exceeded"
    announced = [item for item in (out.output or []) if getattr(item, "type", None) == "web_search_call"]
    assert len(announced) == 1, "a refused search must not be announced as a completed one"
    item = cast(Any, announced[0])
    assert item.action.query == "first"
    assert item.id.startswith(WEB_SEARCH_CALL_ID_PREFIX)


@pytest.mark.asyncio
async def test_loop_replays_the_reasoning_a_function_call_came_from(monkeypatch: pytest.MonkeyPatch) -> None:
    """OpenAI refuses a reasoning model's replayed function call without the reasoning item before it."""
    reasoning = ResponseReasoningItem(id="rs_1", type="reasoning", summary=[])
    responses = iter(
        [
            _response(output=[reasoning, _function_call("call_1", "fetch_url", "{}")]),
            _response(output=[], status="completed"),
        ]
    )
    captured_inputs: list[list[Any]] = []

    async def fake_aresponses(**kwargs: Any) -> Response:
        captured_inputs.append(list(kwargs["input_data"]))
        return next(responses)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})),
        max_iterations=5,
    )

    replay = captured_inputs[1][-3:]
    assert [item["type"] for item in replay] == ["reasoning", "function_call", "function_call_output"]
    assert replay[0]["id"] == "rs_1"


@pytest.mark.asyncio
async def test_loop_replays_and_returns_compaction_from_hidden_iteration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compaction = _compaction()
    responses = iter(
        [
            _response(output=[compaction, _function_call("call_1", "fetch_url", "{}")]),
            _response(output=[], status="completed"),
        ]
    )
    captured_inputs: list[list[Any]] = []

    async def fake_aresponses(**kwargs: Any) -> Response:
        captured_inputs.append(list(kwargs["input_data"]))
        return next(responses)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    out = await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})),
        max_iterations=5,
    )

    replay = captured_inputs[1][-3:]
    assert [item["type"] for item in replay] == [
        "compaction",
        "function_call",
        "function_call_output",
    ]
    assert replay[0]["encrypted_content"] == "opaque-cmp_1"
    assert [getattr(item, "type", None) for item in out.output] == ["compaction"]
    assert isinstance(out.output[0], ResponseCompactionItem)
    assert out.output[0].encrypted_content == "opaque-cmp_1"


@pytest.mark.asyncio
async def test_loop_accumulates_usage_across_iterations(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter(
        [
            _response(
                output=[_function_call("c1", "fetch_url", "{}")],
                input_tokens=10,
                output_tokens=2,
                cached_tokens=6,
                reasoning_tokens=1,
            ),
            _response(output=[], input_tokens=12, output_tokens=3, cached_tokens=9, reasoning_tokens=2),
        ]
    )
    rounds = list(responses)
    for writes, response in zip((4, 2), rounds, strict=True):
        assert response.usage is not None
        response.usage.input_tokens_details = InputTokensDetails.model_validate(
            {
                "cached_tokens": response.usage.input_tokens_details.cached_tokens,
                "cache_write_tokens": writes,
                "cache_write_tokens_details": {"ttl_12h_tokens": 0, "ttl_30m_tokens": writes},
            }
        )
    assert rounds[0].usage is not None
    rounds[0].usage.output_tokens_details = OutputTokensDetails.model_validate(
        {"reasoning_tokens": 1, "image_tokens": 2}
    )
    responses = iter(rounds)

    async def fake_aresponses(**kwargs: Any) -> Response:
        return next(responses)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    out = await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, _FakePool(tool_names=["fetch_url"])),
        max_iterations=5,
    )
    assert out.usage is not None
    assert getattr(out.usage.output_tokens_details, "image_tokens", None) == 2
    assert out.usage.input_tokens == 22
    assert out.usage.input_tokens_details.cached_tokens == 15
    assert out.usage.input_tokens_details.cache_write_tokens == 6
    # The final round's breakdown alone would not add up to the summed writes.
    assert out.usage.input_tokens_details.cache_write_tokens_details is None
    assert out.usage.output_tokens == 5
    assert out.usage.output_tokens_details.reasoning_tokens == 3
    assert out.usage.total_tokens == 27


@pytest.mark.asyncio
async def test_a_single_round_keeps_its_cache_write_breakdown(monkeypatch: pytest.MonkeyPatch) -> None:
    response = _response(output=[], input_tokens=12, output_tokens=3)
    assert response.usage is not None
    response.usage.input_tokens_details = InputTokensDetails.model_validate(
        {
            "cached_tokens": 0,
            "cache_write_tokens": 5,
            "cache_write_tokens_details": {"ttl_12h_tokens": 5, "ttl_30m_tokens": 0},
        }
    )

    async def fake_aresponses(**kwargs: Any) -> Response:
        return response

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    out = await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, _FakePool(tool_names=["fetch_url"])),
        max_iterations=5,
    )
    assert out.usage is not None
    details = out.usage.input_tokens_details.cache_write_tokens_details
    assert details is not None
    assert details.ttl_12h_tokens == 5


@pytest.mark.asyncio
async def test_usage_without_cache_write_fields_is_accumulated(monkeypatch: pytest.MonkeyPatch) -> None:
    """any-llm bridges a provider with no Responses API (DeepSeek) with openresponses-types usage."""
    response = _response(output=[], input_tokens=12, output_tokens=3)
    assert response.usage is not None
    response.usage.input_tokens_details = cast(Any, BridgedInputTokensDetails(cached_tokens=4))

    async def fake_aresponses(**kwargs: Any) -> Response:
        return response

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    out = await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, _FakePool(tool_names=["fetch_url"])),
        max_iterations=5,
    )
    assert out.usage is not None
    assert out.usage.input_tokens_details.cached_tokens == 4
    assert out.usage.input_tokens_details.cache_write_tokens == 0


def _provider_search(item_id: str) -> ResponseFunctionWebSearch:
    """A ``web_search_call`` OpenAI's own tool ran."""
    return ResponseFunctionWebSearch.model_validate(
        {"id": item_id, "type": "web_search_call", "status": "completed", "action": {"type": "search", "query": "q"}}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
async def test_native_capture_observes_each_responses_round_before_folding(
    monkeypatch: pytest.MonkeyPatch, streamed: bool
) -> None:
    from test_native_tool_hooks import collector

    from gateway.services.traces import NativeToolCapture

    native = NativeToolCapture.for_provider("openai", trace=collector())
    assert native is not None
    first = _response(
        output=[_provider_search("first-search"), _function_call("gateway-call", "fetch_url", '{"u":"x"}')]
    )
    last = _response(output=[_provider_search("last-search")])
    replies = iter([first, last])
    streams = iter(
        [
            _async_iter(
                _output_item_added(0, first.output[0]),
                _output_item_done(0, first.output[0]),
                _output_item_added(1, first.output[1]),
                _output_item_done(1, first.output[1]),
                _response_completed(output=first.output),
            ),
            _async_iter(
                _output_item_done(0, last.output[0]),
                _text_delta("message", 1, "done"),
                _response_completed(output=last.output),
            ),
        ]
    )
    calls: list[dict[str, Any]] = []

    async def provider(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return next(streams) if streamed else next(replies)

    monkeypatch.setattr(responses_loop_module, "aresponses", provider)
    pool = _FakePool(tool_names=["fetch_url"])
    options: dict[str, Any] = dict(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, pool),
        max_iterations=3,
        native_capture=native,
    )
    if streamed:
        _ = [event async for event in responses_tool_loop_stream(**options)]
    else:
        await responses_tool_loop(**options)
    assert [(item.identity, item.ordinal, item.loop_round) for item in native._pending] == [
        ("first-search", 0, 1),
        ("last-search", 1, 2),
    ]
    assert pool.calls == [("fetch_url", {"u": "x"})]
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_loop_adds_every_rounds_provider_searches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each round reports its own searches, one in its usage and one only as an item, so the final carries both."""
    first = _response(output=[_provider_search("ws_1"), _function_call("c1", "fetch_url", "{}")])
    first.usage = with_provider_web_searches(first.usage, 1)
    responses = iter([first, _response(output=[_provider_search("ws_2")])])

    async def fake_aresponses(**kwargs: Any) -> Response:
        return next(responses)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    out = await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, _FakePool(tool_names=["fetch_url"])),
        max_iterations=5,
    )

    assert provider_web_searches(out) == 2


@pytest.mark.asyncio
async def test_loop_adds_every_rounds_top_level_provider_searches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each round reports its count beside usage, and a final round reporting none still carries earlier rounds."""
    first = _response(output=[_function_call("c1", "fetch_url", "{}")])
    first.tool_usage = ToolUsage.model_construct(web_search=ToolUsageWebSearch(num_requests=2))
    final = _response(output=[])
    final.tool_usage = ToolUsage.model_construct(web_search=ToolUsageWebSearch(num_requests=0))
    responses = iter([first, final])

    async def fake_aresponses(**kwargs: Any) -> Response:
        return next(responses)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    out = await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, _FakePool(tool_names=["fetch_url"])),
        max_iterations=5,
    )

    assert provider_web_searches(out) == 2


def _with_tool_usage(usage: Any, tool_usage: Any) -> Any:
    """``usage`` as it arrives from an upstream that sent a ``tool_usage`` extra, which the SDK does not declare."""
    return ResponseUsage.model_validate({**usage.model_dump(), "tool_usage": tool_usage})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_usage",
    ["two", 2, ["two"], {"web_search": 2}, {"web_search": "two"}],
    ids=["string", "int", "list", "count", "count_string"],
)
async def test_loop_records_every_rounds_searches_over_a_tool_usage_it_cannot_read(
    monkeypatch: pytest.MonkeyPatch, tool_usage: Any
) -> None:
    """The round being folded reports a ``tool_usage`` this cannot read, and still counts its searches."""
    final = _response(output=[_provider_search("ws_2")])
    assert final.usage is not None
    final.usage = _with_tool_usage(final.usage, tool_usage)
    first = _response(output=[_provider_search("ws_1"), _function_call("c1", "fetch_url", "{}")])
    responses = iter([first, final])

    async def fake_aresponses(**kwargs: Any) -> Response:
        return next(responses)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    out = await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, _FakePool(tool_names=["fetch_url"])),
        max_iterations=5,
    )

    assert out is final
    assert provider_web_searches(out) == 2


@pytest.mark.asyncio
async def test_loop_records_every_rounds_searches_after_the_providers_own_wrote_tool_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The final round already reports its own searches; the hidden rounds still have to join the total."""
    first = _response(output=[_provider_search("ws_1"), _function_call("c1", "fetch_url", "{}")])
    assert first.usage is not None
    first.usage = with_provider_web_searches(first.usage, 1)
    second = _response(output=[_provider_search("ws_2"), _function_call("c2", "fetch_url", "{}")])
    assert second.usage is not None
    second.usage = with_provider_web_searches(second.usage, 1)
    responses = iter([first, second, _response(output=[])])

    async def fake_aresponses(**kwargs: Any) -> Response:
        return next(responses)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    out = await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, _FakePool(tool_names=["fetch_url"])),
        max_iterations=5,
    )

    assert provider_web_searches(out) == 2


@pytest.mark.asyncio
async def test_loop_keeps_earlier_rounds_usage_when_the_final_round_omits_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """The final round is the only usage report, so a round that omits it must not drop the rounds before."""
    first = _response(
        output=[_provider_search("ws_1"), _function_call("c1", "fetch_url", "{}")],
        input_tokens=10,
        output_tokens=2,
        cached_tokens=6,
        reasoning_tokens=1,
    )
    assert first.usage is not None
    first.usage.output_tokens_details = OutputTokensDetails.model_validate({"reasoning_tokens": 1, "image_tokens": 2})
    final = _response(output=[])
    final.usage = None
    responses = iter([first, final])

    async def fake_aresponses(**kwargs: Any) -> Response:
        return next(responses)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    out = await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, _FakePool(tool_names=["fetch_url"])),
        max_iterations=5,
    )

    assert isinstance(out.usage, ResponseUsage)
    assert out.usage.input_tokens == 10
    assert out.usage.input_tokens_details.cached_tokens == 6
    assert out.usage.output_tokens == 2
    assert out.usage.output_tokens_details.reasoning_tokens == 1
    assert getattr(out.usage.output_tokens_details, "image_tokens", None) == 2
    assert out.usage.total_tokens == 12
    assert provider_web_searches(out) == 1


@pytest.mark.asyncio
async def test_loop_keeps_the_searches_of_rounds_that_report_no_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Searches are billed apart from tokens, so rounds that report no usage at all still carry them."""
    first = _response(output=[_provider_search("ws_1"), _function_call("c1", "fetch_url", "{}")])
    first.usage = None
    final = _response(output=[_provider_search("ws_2")])
    final.usage = None
    responses = iter([first, final])

    async def fake_aresponses(**kwargs: Any) -> Response:
        return next(responses)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    out = await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, _FakePool(tool_names=["fetch_url"])),
        max_iterations=5,
    )

    assert provider_web_searches(out) == 2


@pytest.mark.asyncio
async def test_loop_adds_the_searches_of_hidden_rounds_that_reported_no_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hidden round can run a provider search without reporting any usage of its own."""
    first = _response(output=[_provider_search("ws_1"), _function_call("c1", "fetch_url", "{}")])
    first.usage = None
    final = _response(output=[], input_tokens=4, output_tokens=2)
    responses = iter([first, final])

    async def fake_aresponses(**kwargs: Any) -> Response:
        return next(responses)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    out = await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, _FakePool(tool_names=["fetch_url"])),
        max_iterations=5,
    )

    assert out.usage is not None
    assert out.usage.input_tokens == 4
    assert out.usage.output_tokens == 2
    assert provider_web_searches(out) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["completed", "incomplete"])
async def test_a_tool_call_on_the_last_round_ends_as_the_answer(monkeypatch: pytest.MonkeyPatch, status: str) -> None:
    """A provider that declares the conversation's tools anyway (Bedrock) lets the model call one on the last round.

    Gemini reports a round that calls a function as ``incomplete`` with no reason, which the answer must not keep.
    """

    async def fake_aresponses(**kwargs: Any) -> Response:
        return _response(output=[_function_call("c", "fetch_url", "{}")], status=status)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    out = await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, _FakePool(tool_names=["fetch_url"])),
        max_iterations=2,
    )

    assert not any(getattr(item, "type", None) == "function_call" for item in out.output or [])
    assert out.status == "completed"


@pytest.mark.asyncio
async def test_loop_foreign_function_call_returns_to_caller_without_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_aresponses(**kwargs: Any) -> Response:
        return _response(output=[_function_call("c", "user_tool", "{}")])

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    pool = _FakePool(tool_names=["fetch_url"])  # doesn't own user_tool
    out = await responses_tool_loop(
        completion_kwargs={
            "model": "fake",
            "input_data": "go",
            "tools": [{"type": "function", "name": "user_tool", "parameters": {}}],
        },
        pool=cast(Any, pool),
        max_iterations=5,
    )
    assert pool.calls == []
    types = [getattr(item, "type", None) for item in out.output]
    assert "function_call" in types


@pytest.mark.asyncio
async def test_loop_runs_no_gateway_call_from_a_round_cut_off_by_the_token_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A round that ran out of tokens mid-call returns as it ended, without running or returning the call."""

    async def fake_aresponses(**kwargs: Any) -> Response:
        out = _response(status="incomplete", output=[_function_call("c", "fetch_url", '{"u": "ht')])
        out.incomplete_details = IncompleteDetails(reason="max_output_tokens")
        return out

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    pool = _FakePool(tool_names=["fetch_url"])
    out = await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, pool),
        max_iterations=3,
    )
    assert out.status == "incomplete"
    assert out.output == []
    assert pool.calls == []


@pytest.mark.asyncio
async def test_loop_runs_no_gateway_call_from_a_cut_off_round_beside_a_foreign_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cut-off mixed batch runs none of the gateway's calls and returns only the caller's."""

    async def fake_aresponses(**kwargs: Any) -> Response:
        out = _response(
            status="incomplete",
            output=[
                _function_call("foreign_id", "user_tool", "{}"),
                _function_call("owned_id", "fetch_url", '{"u": "ht'),
            ],
        )
        out.incomplete_details = IncompleteDetails(reason="max_output_tokens")
        return out

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    pool = _FakePool(tool_names=["fetch_url"])
    out = await responses_tool_loop(
        completion_kwargs={
            "model": "fake",
            "input_data": "go",
            "tools": [{"type": "function", "name": "user_tool", "parameters": {}}],
        },
        pool=cast(Any, pool),
        max_iterations=3,
    )
    assert pool.calls == []
    assert [getattr(item, "call_id", None) for item in out.output] == ["foreign_id"]


@pytest.mark.asyncio
async def test_loop_mixed_calls_executes_owned_and_returns_only_foreign(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_aresponses(**kwargs: Any) -> Response:
        return _response(
            output=[
                _function_call("owned_id", "fetch_url", "{}"),
                _function_call("foreign_id", "user_tool", "{}"),
            ],
        )

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})
    out = await responses_tool_loop(
        completion_kwargs={
            "model": "fake",
            "input_data": "go",
            "tools": [{"type": "function", "name": "user_tool", "parameters": {}}],
        },
        pool=cast(Any, pool),
        max_iterations=5,
    )
    assert pool.calls == [("fetch_url", {})]
    remaining_call_ids = [
        getattr(item, "call_id", None) for item in out.output if getattr(item, "type", None) == "function_call"
    ]
    assert remaining_call_ids == ["foreign_id"]


@pytest.mark.asyncio
async def test_loop_mixed_capped_search_hides_refusal_and_returns_foreign_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_aresponses(**kwargs: Any) -> Response:
        return _response(
            output=[
                _function_call("search_id", "web_search", '{"query": "x"}'),
                _function_call("foreign_id", "user_tool", "{}"),
            ],
        )

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)
    pool = _FakeSearchPool()
    out = await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, pool),
        max_iterations=5,
        use_budget=_use_budget(0),
    )

    assert pool.calls == []
    assert [getattr(item, "call_id", None) for item in out.output or []] == ["foreign_id"]


_LEAKY_ERROR = "GET https://search.internal/v1?api_key=sk-live-secret failed"


def _capture_warnings(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    """Record each warning the tool loop logs, with the ``extra`` it carries."""
    logged: list[tuple[Any, ...]] = []

    def capture(message: str, *args: Any, extra: dict[str, Any] | None = None) -> None:
        logged.append((message % args, extra))

    monkeypatch.setattr(logger, "warning", capture)
    return logged


@pytest.mark.asyncio
async def test_loop_tool_failure_appears_as_function_call_output(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter(
        [
            _response(output=[_function_call("c", "fetch_url", "{}")]),
            _response(output=[], status="completed"),
        ]
    )
    captured_inputs: list[Any] = []

    async def fake_aresponses(**kwargs: Any) -> Response:
        # Snapshot the input list — the loop mutates it across iterations.
        captured_inputs.append(list(kwargs["input_data"]))
        return next(responses)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)
    logged = _capture_warnings(monkeypatch)
    raised = RuntimeError(_LEAKY_ERROR)

    class FailingPool(_FakePool):
        async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
            raise raised

    pool = FailingPool(tool_names=["fetch_url"])
    await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, pool),
        max_iterations=5,
    )
    second_input = captured_inputs[1]
    output_item = next(
        item for item in second_input if isinstance(item, dict) and item.get("type") == "function_call_output"
    )
    assert output_item["output"] == "[tool error] Gateway tool execution failed"
    assert logged == [("Gateway tool execution failed: fetch_url", {"error_type": type(raised).__name__})]
    assert "sk-live-secret" not in str(captured_inputs) + str(logged)


@pytest.mark.asyncio
async def test_stream_tool_failure_keeps_the_exception_out_of_the_output_and_the_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_inputs: list[Any] = []
    iter_streams = iter(
        [
            _async_iter(
                _output_item_added(0, _function_call("c", "fetch_url", "")),
                _function_call_args_done(0, "fc_item_1", "{}"),
                _output_item_done(0, _function_call("c", "fetch_url", "{}")),
                _response_completed(),
            ),
            _async_iter(_text_delta("msg_1", 0, "recovered"), _response_completed()),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        captured_inputs.append(list(kwargs["input_data"]))
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)
    logged = _capture_warnings(monkeypatch)
    raised = RuntimeError(_LEAKY_ERROR)

    class FailingPool(_FakePool):
        async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
            raise raised

    events = [
        event
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, FailingPool(tool_names=["fetch_url"])),
            max_iterations=5,
        )
    ]

    output_item = next(
        item for item in captured_inputs[1] if isinstance(item, dict) and item.get("type") == "function_call_output"
    )
    assert output_item["output"] == "[tool error] Gateway tool execution failed"
    assert logged == [("Gateway tool execution failed: fetch_url", {"error_type": type(raised).__name__})]
    assert "sk-live-secret" not in str(captured_inputs) + str(logged) + str(events)


@pytest.mark.asyncio
async def test_loop_refuses_a_call_whose_arguments_are_not_a_json_object(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter(
        [
            _response(output=[_function_call("c", "fetch_url", '{"u": ')]),
            _response(output=[], status="completed"),
        ]
    )
    captured_inputs: list[Any] = []

    async def fake_aresponses(**kwargs: Any) -> Response:
        captured_inputs.append(list(kwargs["input_data"]))
        return next(responses)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)
    logged = _capture_warnings(monkeypatch)

    pool = _FakePool(tool_names=["fetch_url"])
    await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, pool),
        max_iterations=5,
    )

    output_item = next(
        item for item in captured_inputs[1] if isinstance(item, dict) and item.get("type") == "function_call_output"
    )
    assert pool.calls == []
    assert output_item["output"] == INVALID_ARGUMENTS_ERROR
    assert logged == [("Tool call arguments are not a JSON object; not running fetch_url", None)]


@pytest.mark.asyncio
async def test_stream_refuses_a_call_whose_arguments_are_not_a_json_object(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_inputs: list[Any] = []
    iter_streams = iter(
        [
            _async_iter(
                _output_item_added(0, _function_call("c", "fetch_url", "")),
                _function_call_args_done(0, "fc_item_1", '["x"]'),
                _output_item_done(0, _function_call("c", "fetch_url", '["x"]')),
                _response_completed(),
            ),
            _async_iter(_text_delta("msg_1", 0, "recovered"), _response_completed()),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        captured_inputs.append(list(kwargs["input_data"]))
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    pool = _FakePool(tool_names=["fetch_url"])
    async for _ in responses_tool_loop_stream(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, pool),
        max_iterations=5,
    ):
        pass

    output_item = next(
        item for item in captured_inputs[1] if isinstance(item, dict) and item.get("type") == "function_call_output"
    )
    assert pool.calls == []
    assert output_item["output"] == INVALID_ARGUMENTS_ERROR


@pytest.mark.asyncio
async def test_loop_coerces_string_input_into_list(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Responses API accepts a string as ``input`` (treated as a single user
    message). To continue past a tool round we need a list; the loop must
    normalise on entry so the next call sees the full appended transcript.
    """
    responses = iter(
        [
            _response(output=[_function_call("c1", "fetch_url", "{}")]),
            _response(output=[], status="completed"),
        ]
    )
    captured_inputs: list[Any] = []

    async def fake_aresponses(**kwargs: Any) -> Response:
        # Snapshot via list() — the loop reuses the same input_items list
        # across iterations, so capturing the reference would show only the
        # final state.
        captured_inputs.append(list(kwargs["input_data"]))
        return next(responses)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    pool = _FakePool(tool_names=["fetch_url"])
    await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": "hi"},
        pool=cast(Any, pool),
        max_iterations=5,
    )
    # First call was normalised to a list with just the user message.
    assert isinstance(captured_inputs[0], list)
    assert len(captured_inputs[0]) == 1
    assert captured_inputs[0][0]["role"] == "user"
    # Second call has the function_call + function_call_output appended.
    assert len(captured_inputs[1]) > len(captured_inputs[0])


# ---------- on_first_response (lock-in callback) ----------


@pytest.mark.asyncio
async def test_loop_fires_on_first_response_after_first_aresponses_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``on_first_response`` is invoked exactly once, right after the first
    upstream call returns successfully.
    """
    responses = iter(
        [
            _response(output=[_function_call("c1", "fetch_url", "{}")]),
            _response(output=[], status="completed"),
        ]
    )
    fire_order: list[str] = []

    async def fake_aresponses(**kwargs: Any) -> Response:
        fire_order.append("aresponses")
        return next(responses)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    def _on_first() -> None:
        fire_order.append("on_first_response")

    await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, _FakePool(tool_names=["fetch_url"])),
        max_iterations=5,
        on_first_response=_on_first,
    )
    assert fire_order[0] == "aresponses"
    assert fire_order[1] == "on_first_response"
    assert fire_order.count("on_first_response") == 1


@pytest.mark.asyncio
async def test_loop_does_not_fire_on_first_response_when_initial_call_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fired = False

    async def fake_aresponses(**kwargs: Any) -> Response:
        raise RuntimeError("upstream 500")

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    def _on_first() -> None:
        nonlocal fired
        fired = True

    with pytest.raises(RuntimeError, match="upstream 500"):
        await responses_tool_loop(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, _FakePool(tool_names=["fetch_url"])),
            max_iterations=5,
            on_first_response=_on_first,
        )
    assert fired is False


@pytest.mark.asyncio
async def test_loop_is_backward_compatible_without_on_first_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The callback is optional — callers that don't need lock-in (standalone
    mode) can omit it without changing behavior.
    """

    async def fake_aresponses(**kwargs: Any) -> Response:
        return _response(output=[], status="completed")

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    out = await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": "hi"},
        pool=cast(Any, _FakePool(tool_names=[])),
        max_iterations=5,
    )
    assert out.status == "completed"


# ---------- streaming loop ----------


async def _async_iter(*events: ResponseStreamEvent) -> AsyncIterator[ResponseStreamEvent]:
    for e in events:
        yield e


def _output_item_added(output_index: int, item: Any, seq: int = 0) -> ResponseOutputItemAddedEvent:
    return ResponseOutputItemAddedEvent(
        type="response.output_item.added",
        item=item,
        output_index=output_index,
        sequence_number=seq,
    )


def _output_item_done(output_index: int, item: Any, seq: int = 0) -> ResponseOutputItemDoneEvent:
    return ResponseOutputItemDoneEvent(
        type="response.output_item.done",
        item=item,
        output_index=output_index,
        sequence_number=seq,
    )


def _function_call_args_delta(
    output_index: int, item_id: str, delta: str, seq: int = 0
) -> ResponseFunctionCallArgumentsDeltaEvent:
    return ResponseFunctionCallArgumentsDeltaEvent(
        type="response.function_call_arguments.delta",
        item_id=item_id,
        output_index=output_index,
        delta=delta,
        sequence_number=seq,
    )


def _function_call_args_done(
    output_index: int, item_id: str, arguments: str, seq: int = 0
) -> ResponseFunctionCallArgumentsDoneEvent:
    return ResponseFunctionCallArgumentsDoneEvent(
        type="response.function_call_arguments.done",
        item_id=item_id,
        output_index=output_index,
        arguments=arguments,
        sequence_number=seq,
    )


def _text_delta(item_id: str, output_index: int, delta: str, seq: int = 0) -> ResponseTextDeltaEvent:
    return ResponseTextDeltaEvent(
        type="response.output_text.delta",
        item_id=item_id,
        output_index=output_index,
        content_index=0,
        delta=delta,
        sequence_number=seq,
        logprobs=[],
    )


def _response_completed(seq: int = 0, output: list[Any] | None = None) -> ResponseCompletedEvent:
    return ResponseCompletedEvent(
        type="response.completed",
        response=_response(output=output or [], status="completed"),
        sequence_number=seq,
    )


_TERMINAL_EVENT_TYPES = {
    "completed": ResponseCompletedEvent,
    "incomplete": ResponseIncompleteEvent,
    "failed": ResponseFailedEvent,
}


def _response_terminal(
    status: str, *, output_tokens: int, seq: int = 0, input_tokens: int = 1, cached_tokens: int = 0
) -> ResponseStreamEvent:
    """The event a response of ``status`` ends with, reporting that usage."""
    event_class = _TERMINAL_EVENT_TYPES[status]
    return cast(
        ResponseStreamEvent,
        event_class(
            type=cast(Any, f"response.{status}"),
            response=_response(
                status=status, input_tokens=input_tokens, cached_tokens=cached_tokens, output_tokens=output_tokens
            ),
            sequence_number=seq,
        ),
    )


def _message(item_id: str, text: str) -> ResponseOutputMessage:
    return ResponseOutputMessage(
        id=item_id,
        type="message",
        role="assistant",
        status="completed",
        content=[ResponseOutputText(type="output_text", text=text, annotations=[])],
    )


@pytest.mark.asyncio
async def test_the_terminal_response_lists_items_where_the_stream_showed_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A client accumulating item events and one reading ``get_final_response()`` see one order.

    The first round forwards a message and asks for a gateway search, whose native item
    is announced after it. The second round forwards the answer. The terminal response
    lists all three at the indices the stream showed them under.
    """
    before = _message("msg_before", "let me look that up")
    search = _function_call("call_1", "web_search", '{"query": "otari gateway"}')
    answer = _message("msg_answer", "here you go")
    iter_streams = iter(
        [
            _async_iter(
                _output_item_added(0, before),
                _output_item_done(0, before),
                _output_item_added(1, _function_call("call_1", "web_search", "")),
                _function_call_args_done(1, "fc_item_1", '{"query": "otari gateway"}'),
                _output_item_done(1, search),
                _response_completed(output=[before, search]),
            ),
            _async_iter(
                _output_item_added(0, answer),
                _output_item_done(0, answer),
                _response_completed(output=[answer]),
            ),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    events = [
        event
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, _FakePool(tool_names=["web_search"], results={"web_search": "results"})),
            max_iterations=5,
            native_tools=_SEARCH,
        )
    ]

    shown = {event.output_index: cast(Any, event).item for event in events if event.type == "response.output_item.done"}
    completed = next(event for event in events if event.type == "response.completed")
    final = cast(Any, completed).response.output
    assert [item.type for item in final] == ["message", "web_search_call", "message"]
    assert sorted(shown) == list(range(len(final)))
    for index, item in shown.items():
        assert (final[index].type, final[index].id) == (item.type, item.id)


@pytest.mark.asyncio
async def test_stream_passes_text_events_through_and_terminates(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        return _async_iter(
            _text_delta("msg_1", 0, "hi"),
            _text_delta("msg_1", 0, " there"),
            _response_completed(),
        )

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    types = [
        event.type
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "hi"},
            pool=cast(Any, _FakePool(tool_names=[])),
            max_iterations=3,
        )
    ]
    assert types == [
        "response.output_text.delta",
        "response.output_text.delta",
        "response.completed",
    ]


def _offers_search(kwargs: dict[str, Any]) -> bool:
    return any(tool.get("name") == "web_search" for tool in kwargs.get("tools") or [])


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non-streaming", "streaming"])
async def test_max_uses_withholds_the_search_once_used_up(monkeypatch: pytest.MonkeyPatch, stream: bool) -> None:
    """A model that keeps searching past ``max_uses`` gets one more round, without the search (#3183)."""
    sent: list[dict[str, Any]] = []

    async def fake_aresponses(**kwargs: Any) -> Any:
        sent.append(kwargs)
        call_id = f"c{len(sent)}"
        arguments = '{"query": "q"}'
        if stream:
            return _async_iter(
                _output_item_added(0, _function_call(call_id, "web_search", "")),
                _function_call_args_delta(0, f"fc_{len(sent)}", arguments),
                _function_call_args_done(0, f"fc_{len(sent)}", arguments),
                _output_item_done(0, _function_call(call_id, "web_search", arguments)),
                _response_completed(),
            )
        return _response(output=[_function_call(call_id, "web_search", arguments)])

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)
    pool = _FakeSearchPool()
    completion_kwargs = {"model": "fake", "input_data": [{"role": "user", "content": "hi"}]}

    if stream:
        async for _ in responses_tool_loop_stream(
            completion_kwargs=completion_kwargs,
            pool=cast(Any, pool),
            max_iterations=10,
            use_budget=_use_budget(1),
            native_tools=_SEARCH,
        ):
            pass
    else:
        out = await responses_tool_loop(
            completion_kwargs=completion_kwargs,
            pool=cast(Any, pool),
            max_iterations=10,
            use_budget=_use_budget(1),
            native_tools=_SEARCH,
        )
        assert not [item for item in out.output or [] if getattr(item, "type", None) == "function_call"]

    assert [_offers_search(kwargs) for kwargs in sent] == [True, False]
    assert sent[1]["input_data"][-1] == {"role": "user", "content": FINAL_ROUND_NOTE}
    assert pool.calls == [("web_search", {"query": "q"})]


@pytest.mark.asyncio
async def test_stream_max_uses_announces_only_the_search_that_ran(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refused search gets no ``web_search_call`` item on the wire.

    ``synthetic_events`` runs after ``advance_stream_transcript``, so the refusal
    has to be recorded on the per-iteration state for it to be skipped there.
    Without that, the stream would announce a search the cap stopped.
    """

    def _search(index: int, call_id: str, item_id: str, query: str) -> list[ResponseStreamEvent]:
        arguments = json.dumps({"query": query})
        return [
            _output_item_added(index, _function_call(call_id, "web_search", "")),
            _function_call_args_delta(index, item_id, arguments),
            _function_call_args_done(index, item_id, arguments),
            _output_item_done(index, _function_call(call_id, "web_search", arguments)),
        ]

    iter_streams = iter(
        [
            _async_iter(*_search(0, "c1", "fc_1", "first"), *_search(1, "c2", "fc_2", "second"), _response_completed()),
            _async_iter(_text_delta("msg_1", 0, "done"), _response_completed()),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)
    pool = _FakeSearchPool()

    events = [
        event
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, pool),
            max_iterations=5,
            use_budget=_use_budget(1),
            native_tools=_SEARCH,
        )
    ]

    assert pool.calls == [("web_search", {"query": "first"})]
    announced = [
        event
        for event in events
        if event.type == "response.output_item.added" and getattr(event.item, "type", None) == "web_search_call"
    ]
    assert len(announced) == 1, "a refused search must not be announced as a completed one"
    item = cast(Any, announced[0].item)
    assert item.action.query == "first"
    assert item.id.startswith(WEB_SEARCH_CALL_ID_PREFIX)


@pytest.mark.asyncio
async def test_stream_runs_owned_function_call_and_continues(monkeypatch: pytest.MonkeyPatch) -> None:
    """Iteration 1 emits a function_call output item; the loop executes it and
    drops the intermediate response.completed. Iteration 2 runs and its
    terminal response.completed IS forwarded.
    """
    fc = _function_call("call_1", "fetch_url", "")
    iter_streams = iter(
        [
            _async_iter(
                _output_item_added(0, fc),
                _function_call_args_delta(0, "fc_item_1", '{"u":'),
                _function_call_args_delta(0, "fc_item_1", ' "x"}'),
                _function_call_args_done(0, "fc_item_1", '{"u": "x"}'),
                _output_item_done(0, _function_call("call_1", "fetch_url", '{"u": "x"}')),
                _response_completed(),
            ),
            _async_iter(
                _text_delta("msg_1", 0, "done"),
                _response_completed(),
            ),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})
    events = [
        event
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, pool),
            max_iterations=5,
        )
    ]

    # Only the final iteration's response.completed is forwarded; the
    # intermediate one is dropped because the loop kept iterating.
    assert [e.type for e in events].count("response.completed") == 1
    # The gateway's own function_call never reaches the client: it could never be
    # sent the matching function_call_output, because the loop consumed it.
    assert not any(e.type.startswith("response.function_call_arguments") for e in events)
    assert not any(
        e.type == "response.output_item.added" and getattr(e.item, "type", None) == "function_call" for e in events
    )
    # Sequence numbers are continuous across the round trip, so the SDK's stream
    # helper sees one well-ordered response rather than two restarts.
    seqs = [e.sequence_number for e in events if getattr(e, "sequence_number", None) is not None]
    assert seqs == list(range(len(seqs)))
    assert pool.calls == [("fetch_url", {"u": "x"})]


@pytest.mark.asyncio
async def test_stream_a_tool_call_on_the_last_round_ends_as_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        call = _function_call("call_1", "fetch_url", "{}")
        return _async_iter(
            _output_item_added(0, _function_call("call_1", "fetch_url", "")),
            _function_call_args_done(0, "fc_item_1", "{}"),
            _output_item_done(0, call),
            _response_completed(output=[call]),
        )

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)
    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})

    events = [
        event
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, pool),
            max_iterations=2,
        )
    ]

    assert pool.calls == [("fetch_url", {})]
    [completed] = [e for e in events if e.type == "response.completed"]
    assert not any(getattr(item, "type", None) == "function_call" for item in completed.response.output)


@pytest.mark.asyncio
async def test_stream_fires_on_first_response_before_running_the_first_rounds_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The lock-in fires once the first round ends, before a tool it hid from the stream runs."""
    iter_streams = iter(
        [
            _async_iter(
                _output_item_added(0, _function_call("call_1", "fetch_url", "")),
                _function_call_args_done(0, "fc_item_1", '{"u": "x"}'),
                _output_item_done(0, _function_call("call_1", "fetch_url", '{"u": "x"}')),
                _response_completed(),
            ),
            _async_iter(_text_delta("msg_1", 0, "done"), _response_completed()),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)
    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})
    tools_run_at_lock_in: list[int] = []

    async for _ in responses_tool_loop_stream(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, pool),
        max_iterations=5,
        on_first_response=lambda: tools_run_at_lock_in.append(len(pool.calls)),
    ):
        pass

    assert tools_run_at_lock_in == [0]
    assert len(pool.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["incomplete", "failed"])
async def test_stream_runs_no_gateway_call_from_a_round_that_ended_unfinished(
    monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    """A round that stopped partway through the gateway's call ends the stream with its own terminal event.

    The call's arguments may be cut, so the loop runs nothing and does not ask for
    another round, and the client is handed the unfinished response.
    """
    iter_streams = iter(
        [
            _async_iter(
                _output_item_added(0, _function_call("call_1", "fetch_url", "")),
                _function_call_args_delta(0, "fc_item_1", '{"u": "ht'),
                _response_terminal(status, output_tokens=5),
            ),
            _async_iter(_text_delta("msg_1", 0, "done"), _response_terminal("completed", output_tokens=3)),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)
    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})

    events = [
        event
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, pool),
            max_iterations=5,
        )
    ]

    assert [e.type for e in events] == [f"response.{status}"]
    assert cast(Any, events[-1]).response.usage.output_tokens == 5
    assert pool.calls == []


@pytest.mark.asyncio
async def test_stream_runs_no_gateway_call_from_a_round_cut_before_its_terminal_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A round the provider cut partway through the gateway's call ends the stream without a terminal event."""
    iter_streams = iter(
        [
            _async_iter(
                _output_item_added(0, _function_call("call_1", "fetch_url", "")),
                _function_call_args_delta(0, "fc_item_1", '{"u": "ht'),
            ),
            _async_iter(_text_delta("msg_1", 0, "done"), _response_terminal("completed", output_tokens=3)),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)
    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})

    events = [
        event
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, pool),
            max_iterations=5,
        )
    ]

    assert events == []
    assert pool.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["incomplete", "failed"])
async def test_stream_counts_earlier_rounds_output_on_a_final_round_that_ended_unfinished(
    monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    fc = _function_call("call_1", "fetch_url", '{"u": "x"}')
    iter_streams = iter(
        [
            _async_iter(
                _output_item_added(0, fc),
                _function_call_args_done(0, "fc_item_1", '{"u": "x"}'),
                _response_terminal("completed", output_tokens=5),
            ),
            _async_iter(_text_delta("msg_1", 0, "cut"), _response_terminal(status, output_tokens=3)),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    events = [
        event
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})),
            max_iterations=5,
        )
    ]

    assert events[-1].type == f"response.{status}"
    assert cast(Any, events[-1]).response.usage.output_tokens == 8


@pytest.mark.asyncio
async def test_stream_counts_every_rounds_input(monkeypatch: pytest.MonkeyPatch) -> None:
    """The final event is the stream's only usage report, so it carries every round's input, not the last round's."""
    fc = _function_call("call_1", "fetch_url", '{"u": "x"}')
    iter_streams = iter(
        [
            _async_iter(
                _output_item_added(0, fc),
                _function_call_args_done(0, "fc_item_1", '{"u": "x"}'),
                _response_terminal("completed", input_tokens=2000, cached_tokens=1800, output_tokens=5),
            ),
            _async_iter(
                _text_delta("msg_1", 0, "done"),
                _response_terminal("completed", input_tokens=2100, cached_tokens=2000, output_tokens=3),
            ),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    events = [
        event
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})),
            max_iterations=5,
        )
    ]

    usage = cast(Any, events[-1]).response.usage
    assert usage.input_tokens == 4100
    assert usage.input_tokens_details.cached_tokens == 3800
    assert usage.total_tokens == 4108


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("last", "expected"), [(None, 1), ("cntr_a", 1), ("cntr_b", 2)])
async def test_responses_counts_distinct_containers_across_rounds(
    monkeypatch: pytest.MonkeyPatch, stream: bool, last: str | None, expected: int
) -> None:
    def code(container: str) -> dict[str, Any]:
        return {"type": "code_interpreter_call", "id": "ci_1", "container_id": container, "status": "completed"}

    fc = _function_call("c1", "fetch_url", "{}")
    first = _response(output=[fc, code("cntr_a")])
    final = _response(output=[code(last)] if last else [])
    options: dict[str, Any] = {
        "completion_kwargs": {"model": "fake", "input_data": "go"},
        "pool": _FakePool(tool_names=["fetch_url"]),
        "max_iterations": 5,
    }
    if stream:
        hidden = _response_terminal("completed", output_tokens=1).model_copy(update={"response": first})
        terminal = _response_terminal("completed", output_tokens=1).model_copy(update={"response": final})
        rounds: Any = iter(
            [
                _async_iter(_output_item_added(0, fc), _function_call_args_done(0, "fc_item_1", "{}"), hidden),
                _async_iter(terminal),
            ]
        )
    else:
        rounds = iter([first, final])

    async def respond(**kwargs: Any) -> Any:
        return next(rounds)

    monkeypatch.setattr(responses_loop_module, "aresponses", respond)
    if stream:
        events = [event async for event in responses_tool_loop_stream(**options)]
        out = cast(Any, events[-1]).response
    else:
        out = await responses_tool_loop(**options)
    usage = _response_usage(out)
    assert usage is not None and provider_code_executions_of(usage) == expected
    assert "_otari_code_sessions" not in out.usage.model_dump()


def _searched_terminal(searches: int) -> ResponseStreamEvent:
    """A completed event whose usage says OpenAI ran ``searches`` searches that round."""
    event = cast(Any, _response_terminal("completed", output_tokens=1))
    event.response.usage = with_provider_web_searches(event.response.usage, searches)
    return cast(ResponseStreamEvent, event)


@pytest.mark.asyncio
async def test_stream_adds_the_provider_searches_of_hidden_rounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """The terminal event reports the searches of every round, not just the final one's."""
    fc = _function_call("call_1", "fetch_url", '{"u": "x"}')
    iter_streams = iter(
        [
            _async_iter(
                _output_item_added(0, fc),
                _function_call_args_done(0, "fc_item_1", '{"u": "x"}'),
                _searched_terminal(2),
            ),
            _async_iter(_text_delta("msg_1", 0, "done"), _searched_terminal(1)),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    events = [
        event
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})),
            max_iterations=5,
        )
    ]

    assert provider_web_searches(cast(Any, events[-1]).response) == 3


@pytest.mark.asyncio
async def test_stream_leaves_usage_unset_when_the_final_round_reports_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The terminal event is the stream's only usage report; a final round with none keeps it, so settlement decides."""
    fc = _function_call("call_1", "fetch_url", '{"u": "x"}')
    hidden = _response_terminal("completed", input_tokens=2000, cached_tokens=1800, output_tokens=5)
    cast(Any, hidden).response.usage = with_provider_web_searches(cast(Any, hidden).response.usage, 2)
    final = _response_terminal("completed", output_tokens=1)
    cast(Any, final).response.usage = None
    iter_streams = iter(
        [
            _async_iter(
                _output_item_added(0, fc),
                _function_call_args_done(0, "fc_item_1", '{"u": "x"}'),
                hidden,
            ),
            _async_iter(_text_delta("msg_1", 0, "done"), final),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    events = [
        event
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})),
            max_iterations=5,
        )
    ]

    assert cast(Any, events[-1]).response.usage is None


@pytest.mark.asyncio
async def test_stream_leaves_usage_unset_for_a_search_only_loop_that_reports_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every round of a search-only stream reports no usage; none may be invented for the terminal event."""
    fc = _function_call("call_1", "fetch_url", '{"u": "x"}')
    hidden = cast(Any, _response_terminal("completed", output_tokens=1))
    hidden.response.usage = None
    hidden.response.output = [_provider_search("ws_1")]
    final = cast(Any, _response_terminal("completed", output_tokens=1))
    final.response.usage = None
    final.response.output = [_provider_search("ws_2")]
    assert provider_web_searches(hidden.response) == provider_web_searches(final.response) == 1
    iter_streams = iter(
        [
            _async_iter(
                _output_item_added(0, fc),
                _function_call_args_done(0, "fc_item_1", '{"u": "x"}'),
                hidden,
            ),
            _async_iter(_text_delta("msg_1", 0, "done"), final),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    events = [
        event
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})),
            max_iterations=5,
        )
    ]

    assert cast(Any, events[-1]).response.usage is None


@pytest.mark.asyncio
async def test_stream_adds_the_searches_of_hidden_rounds_that_reported_no_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hidden round can run a provider search without reporting any usage of its own."""
    fc = _function_call("call_1", "fetch_url", '{"u": "x"}')
    hidden = cast(Any, _response_terminal("completed", output_tokens=5))
    hidden.response.usage = None
    hidden.response.output = [_provider_search("ws_1")]
    iter_streams = iter(
        [
            _async_iter(
                _output_item_added(0, fc),
                _function_call_args_done(0, "fc_item_1", '{"u": "x"}'),
                hidden,
            ),
            _async_iter(_text_delta("msg_1", 0, "done"), _searched_terminal(1)),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    events = [
        event
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})),
            max_iterations=5,
        )
    ]

    terminal = cast(Any, events[-1]).response
    assert terminal.usage is not None
    assert provider_web_searches(terminal) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["incomplete", "failed"])
async def test_stream_mixed_batch_that_ended_unfinished_runs_no_gateway_call(
    monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    """The caller is handed its own call and the unfinished response; the gateway's search does not run."""
    search = _function_call("call_search", "web_search", '{"query": "otari"}')
    foreign = _function_call("call_foreign", "user_tool", "{}")
    iter_streams = iter(
        [
            _async_iter(
                _output_item_added(0, search),
                _output_item_added(1, foreign),
                _response_terminal(status, output_tokens=4),
            ),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)
    pool = _FakeSearchPool()

    events = [
        event
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, pool),
            max_iterations=5,
            native_tools=_SEARCH,
        )
    ]

    assert [(e.type, getattr(getattr(e, "item", None), "type", None)) for e in events] == [
        ("response.output_item.added", "function_call"),
        (f"response.{status}", None),
    ]
    assert pool.calls == []


@pytest.mark.asyncio
async def test_stream_replays_and_returns_compaction_from_hidden_iteration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compaction = _compaction()
    function_call = _function_call("call_1", "fetch_url", "{}")
    iter_streams = iter(
        [
            _async_iter(
                _output_item_added(0, compaction),
                _output_item_done(0, compaction),
                _output_item_added(1, function_call),
                _function_call_args_done(1, "fc_item_1", "{}"),
                _output_item_done(1, function_call),
                _response_completed(output=[compaction, function_call]),
            ),
            _async_iter(
                _text_delta("msg_1", 0, "done"),
                _response_completed(),
            ),
        ]
    )
    captured_inputs: list[list[Any]] = []

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        captured_inputs.append(list(kwargs["input_data"]))
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    events = [
        event
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})),
            max_iterations=5,
        )
    ]

    replay = captured_inputs[1][-3:]
    assert [item["type"] for item in replay] == [
        "compaction",
        "function_call",
        "function_call_output",
    ]
    assert replay[0]["encrypted_content"] == "opaque-cmp_1"
    assert [event.type for event in events if getattr(getattr(event, "item", None), "type", None) == "compaction"] == [
        "response.output_item.added",
        "response.output_item.done",
    ]
    completed = next(event for event in events if event.type == "response.completed")
    assert [getattr(item, "type", None) for item in completed.response.output] == ["compaction"]
    assert isinstance(completed.response.output[0], ResponseCompactionItem)
    assert completed.response.output[0].encrypted_content == "opaque-cmp_1"


@pytest.mark.asyncio
async def test_stream_replays_the_reasoning_a_function_call_came_from(monkeypatch: pytest.MonkeyPatch) -> None:
    """A streamed round keeps the reasoning item the function call was issued from, as a finished response does."""
    reasoning = ResponseReasoningItem(id="rs_1", type="reasoning", summary=[])
    function_call = _function_call("call_1", "fetch_url", "{}").model_copy(update={"id": "fc_1"})
    iter_streams = iter(
        [
            _async_iter(
                _output_item_added(0, reasoning),
                _output_item_done(0, reasoning),
                _output_item_added(1, function_call),
                _function_call_args_done(1, "fc_item_1", "{}"),
                _output_item_done(1, function_call),
                _response_completed(output=[reasoning, function_call]),
            ),
            _async_iter(_text_delta("msg_1", 0, "done"), _response_completed()),
        ]
    )
    captured_inputs: list[list[Any]] = []

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        captured_inputs.append(list(kwargs["input_data"]))
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    events = [
        event
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})),
            max_iterations=5,
        )
    ]

    assert events
    replay = captured_inputs[1][1:]
    assert [item.get("type") for item in replay] == ["reasoning", "function_call", "function_call_output"]
    assert replay[0]["id"] == "rs_1"
    assert replay[1]["id"] == "fc_1"


@pytest.mark.asyncio
async def test_stream_foreign_function_call_forwards_terminal_and_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the model emits a function_call for a foreign tool, the loop must
    forward response.completed so the client knows to dispatch.
    """
    fc = _function_call("call_1", "user_tool", "")
    iter_streams = iter(
        [
            _async_iter(
                _output_item_added(0, fc),
                _function_call_args_done(0, "fc_item_1", "{}"),
                _response_completed(),
            ),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    pool = _FakePool(tool_names=["fetch_url"])  # doesn't own user_tool
    types = [
        event.type
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, pool),
            max_iterations=5,
        )
    ]
    assert "response.completed" in types
    assert pool.calls == []


@pytest.mark.asyncio
async def test_stream_function_call_arguments_accumulate_across_deltas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial ``arguments`` deltas across multiple events must concatenate
    before the tool input is parsed.
    """
    fc = _function_call("call_1", "fetch_url", "")
    iter_streams = iter(
        [
            _async_iter(
                _output_item_added(0, fc),
                _function_call_args_delta(0, "fc_item_1", '{"u":'),
                _function_call_args_delta(0, "fc_item_1", ' "x",'),
                _function_call_args_delta(0, "fc_item_1", ' "n": 3}'),
                # Deliberately omit the done event to confirm the loop can
                # work off the accumulated deltas alone.
                _response_completed(),
            ),
            _async_iter(
                _text_delta("msg_1", 0, "done"),
                _response_completed(),
            ),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})
    async for _event in responses_tool_loop_stream(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, pool),
        max_iterations=5,
    ):
        pass
    assert pool.calls == [("fetch_url", {"u": "x", "n": 3})]


_FAILED_SEARCH = "[tool error] web_search backend unreachable"


@pytest.mark.asyncio
async def test_a_failed_search_is_announced_as_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The model saw the tool error, so the caller is not told the search completed."""
    responses = iter(
        [
            _response(output=[_function_call("call_1", "web_search", '{"query": "otari gateway"}')]),
            _response(output=[], status="completed"),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> Response:
        return next(responses)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    out = await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, _FakePool(tool_names=["web_search"], results={"web_search": _FAILED_SEARCH})),
        max_iterations=5,
        native_tools=_SEARCH,
    )

    announced = [item for item in (out.output or []) if getattr(item, "type", None) == "web_search_call"]
    assert [cast(Any, item).status for item in announced] == ["failed"]


@pytest.mark.asyncio
async def test_a_failed_search_on_the_libraries_is_announced_as_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The search backend on any-search returns its failure as a tool error, which marks the item failed."""
    responses = iter(
        [
            _response(output=[_function_call("call_1", "web_search", '{"query": "otari gateway"}')]),
            _response(output=[], status="completed"),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> Response:
        return next(responses)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)
    config = GatewayConfig(search_tools={"exa": {"provider": "fake", "options": {"error": "timeout"}}})
    search = resolve_in_loop_search(config, None)
    assert search is not None

    async with WebSearchBackend(search, cap=WebToolCallCap(10), max_results=5) as backend:
        out = await responses_tool_loop(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=backend,
            max_iterations=5,
            native_tools=_SEARCH,
        )

    announced = [item for item in (out.output or []) if getattr(item, "type", None) == "web_search_call"]
    assert [cast(Any, item).status for item in announced] == ["failed"]


@pytest.mark.asyncio
async def test_stream_announces_a_failed_search_as_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    args = '{"query": "otari gateway"}'
    iter_streams = iter(
        [
            _async_iter(
                _output_item_added(0, _function_call("call_1", "web_search", "")),
                _function_call_args_done(0, "fc_item_1", args),
                _output_item_done(0, _function_call("call_1", "web_search", args)),
                _response_completed(),
            ),
            _async_iter(_text_delta("msg_1", 0, "no luck"), _response_completed()),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    events = [
        event
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, _FakePool(tool_names=["web_search"], results={"web_search": _FAILED_SEARCH})),
            max_iterations=5,
            native_tools=_SEARCH,
        )
    ]

    statuses = [
        getattr(e, "item").status
        for e in events
        if getattr(getattr(e, "item", None), "type", None) == "web_search_call"
    ]
    # One added and one done event, both carrying the item.
    assert statuses == ["failed", "failed"]


@pytest.mark.asyncio
async def test_stream_announces_gateway_search_as_native_web_search_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A gateway-run search reaches the client as the Responses API's own item.

    The raw ``function_call`` events are swallowed (the client can never be sent
    their output), so a ``web_search_call`` output item takes their place. That is
    what an OpenAI-hosted search would have emitted, and unlike the Anthropic
    equivalent it needs no provider-signed content.
    """
    fc = _function_call("call_1", "web_search", "")
    iter_streams = iter(
        [
            _async_iter(
                _output_item_added(0, fc),
                _function_call_args_done(0, "fc_item_1", '{"query": "otari gateway"}'),
                _output_item_done(0, _function_call("call_1", "web_search", '{"query": "otari gateway"}')),
                _response_completed(),
            ),
            _async_iter(
                _text_delta("msg_1", 0, "here you go"),
                _response_completed(),
            ),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    pool = _FakePool(tool_names=["web_search"], results={"web_search": "results"})
    events = [
        event
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, pool),
            max_iterations=5,
            native_tools=_SEARCH,
        )
    ]

    web_search_items = [
        getattr(e, "item") for e in events if getattr(getattr(e, "item", None), "type", None) == "web_search_call"
    ]
    # One added + one done event, carrying the same item.
    assert len(web_search_items) == 2
    item = web_search_items[0]
    assert item.status == "completed"
    assert item.action.query == "otari gateway"
    # The raw function_call is not shown; the native item is what the client sees.
    assert not any(getattr(getattr(e, "item", None), "type", None) == "function_call" for e in events)
    # Sequence numbers stay continuous once the synthetic events are spliced in.
    seqs = [e.sequence_number for e in events if getattr(e, "sequence_number", None) is not None]
    assert seqs == list(range(len(seqs)))
    assert pool.calls == [("web_search", {"query": "otari gateway"})]


@pytest.mark.asyncio
async def test_stream_mixed_batch_hides_runs_and_strips_the_gateway_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mixed batch shows only the caller's call, runs the gateway's, and strips it
    from the terminal response.

    ``response.completed`` carries the whole response, so leaving the gateway's
    function_call in ``output`` would make ``get_final_response()`` contradict the
    stream the client just accumulated and hand it a call it cannot dispatch.
    """
    owned = _function_call("call_owned", "fetch_url", '{"u": "x"}')
    foreign = _function_call("call_foreign", "user_tool", "{}")
    iter_streams = iter(
        [
            _async_iter(
                _output_item_added(0, owned),
                _function_call_args_done(0, "fc_owned", '{"u": "x"}'),
                _output_item_added(1, foreign),
                _function_call_args_done(1, "fc_foreign", "{}"),
                _response_completed(output=[owned, foreign]),
            ),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})
    events = [
        event
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, pool),
            max_iterations=5,
        )
    ]

    shown = [
        getattr(getattr(e, "item", None), "name", None)
        for e in events
        if getattr(getattr(e, "item", None), "type", None) == "function_call"
    ]
    assert shown == ["user_tool"]

    completed = next(e for e in events if e.type == "response.completed")
    names = [getattr(item, "name", None) for item in completed.response.output]
    assert names == ["user_tool"]

    assert pool.calls == [("fetch_url", {"u": "x"})]


@pytest.mark.asyncio
async def test_stream_mixed_capped_search_hides_refusal_and_returns_foreign_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owned = _function_call("call_owned", "web_search", '{"query": "x"}')
    foreign = _function_call("call_foreign", "user_tool", "{}")
    iter_streams = iter(
        [
            _async_iter(
                _output_item_added(0, owned),
                _function_call_args_done(0, "fc_owned", '{"query": "x"}'),
                _output_item_added(1, foreign),
                _function_call_args_done(1, "fc_foreign", "{}"),
                _response_completed(output=[owned, foreign]),
            ),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)
    pool = _FakeSearchPool()
    events = [
        event
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, pool),
            max_iterations=5,
            use_budget=_use_budget(0),
        )
    ]

    completed = next(e for e in events if e.type == "response.completed")
    assert [getattr(item, "call_id", None) for item in completed.response.output] == ["call_foreign"]
    assert pool.calls == []


# --- native code_interpreter_call items -------------------------------------------------


def _exec_result(stdout: str = "42\n", stderr: str = "", return_code: int = 0) -> ResultBlock:
    return ResultBlock.model_validate(
        {
            "type": "code_execution_tool_result",
            "content": {
                "type": "code_execution_result",
                "stdout": stdout,
                "stderr": stderr,
                "return_code": return_code,
                "content": [],
            },
        }
    )


class _FakeSandboxPool(_FakePool):
    """A pool that owns ``code_execution`` and keeps executions like the real backend."""

    container_id = "otari_cntr_test"

    def __init__(self, *, result: ResultBlock | None = _exec_result()) -> None:
        super().__init__(tool_names=["code_execution"], results={"code_execution": "stdout:\n42"})
        self._result = result
        self._executions: list[CodeExecution] = []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        self.calls.append((name, arguments))
        self._executions.append(CodeExecution(code=str(arguments.get("code") or ""), result=self._result))
        return self._results["code_execution"]

    def take_executions(self) -> list[CodeExecution]:
        taken, self._executions = self._executions, []
        return taken


@pytest.mark.asyncio
async def test_a_gateway_execution_is_announced_as_a_code_interpreter_call(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter(
        [
            _response(output=[_function_call("call_1", "code_execution", '{"code": "print(6 * 7)"}')]),
            _response(output=[], status="completed"),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> Response:
        return next(responses)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    out = await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": [{"role": "user", "content": "compute"}]},
        pool=cast(Any, _FakeSandboxPool()),
        max_iterations=5,
        native_tools=frozenset({CODE_EXECUTION_TOOL_NAME}),
    )

    items = [item for item in (out.output or []) if getattr(item, "type", None) == "code_interpreter_call"]
    assert len(items) == 1
    item = cast(Any, items[0])
    assert item.id.startswith(CODE_INTERPRETER_CALL_ID_PREFIX)
    assert item.code == "print(6 * 7)"
    assert item.container_id == "otari_cntr_test"
    assert item.status == "completed"
    assert [(output.type, output.logs) for output in item.outputs] == [("logs", "42\n")]


@pytest.mark.asyncio
async def test_a_mixed_batch_still_announces_the_gateway_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    # The round exits for the caller to dispatch its own tool, but the code the
    # gateway ran is announced alongside, as it is on the all-owned path.
    async def fake_aresponses(**kwargs: Any) -> Response:
        return _response(
            output=[
                _function_call("call_1", "code_execution", '{"code": "print(1)"}'),
                _function_call("foreign_id", "user_tool", "{}"),
            ],
        )

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    pool = _FakeSandboxPool()
    out = await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, pool),
        max_iterations=5,
        native_tools=frozenset({CODE_EXECUTION_TOOL_NAME}),
    )

    assert pool.calls == [("code_execution", {"code": "print(1)"})]
    types = [getattr(item, "type", None) for item in (out.output or [])]
    assert types == ["code_interpreter_call", "function_call"]
    assert cast(Any, out.output[1]).call_id == "foreign_id"


@pytest.mark.asyncio
async def test_a_streamed_mixed_batch_announces_the_execution_and_the_terminal_lists_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owned = _function_call("call_1", "code_execution", '{"code": "print(1)"}')
    foreign = _function_call("call_foreign", "user_tool", "{}")
    iter_streams = iter(
        [
            _async_iter(
                _output_item_added(0, owned),
                _function_call_args_done(0, "fc_owned", '{"code": "print(1)"}'),
                _output_item_added(1, foreign),
                _function_call_args_done(1, "fc_foreign", "{}"),
                _response_completed(output=[owned, foreign]),
            ),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    pool = _FakeSandboxPool()
    events = [
        event
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, pool),
            max_iterations=5,
            native_tools=frozenset({CODE_EXECUTION_TOOL_NAME}),
        )
    ]

    assert pool.calls == [("code_execution", {"code": "print(1)"})]
    announced = [e for e in events if getattr(getattr(e, "item", None), "type", None) == "code_interpreter_call"]
    assert len(announced) == 2  # added and done, before the terminal event
    completed = next(e for e in events if e.type == "response.completed")
    # ``get_final_response()`` agrees with the stream: the run it announced is in the
    # terminal output at the index it was announced under, the gateway's consumed call is not.
    assert [getattr(item, "type", None) for item in completed.response.output] == [
        "function_call",
        "code_interpreter_call",
    ]
    last = cast(Any, announced[-1])
    assert completed.response.output.index(last.item) == last.output_index
    assert events.index(announced[-1]) < events.index(completed)


@pytest.mark.asyncio
async def test_a_failed_program_is_a_failed_interpreter_call(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter(
        [
            _response(output=[_function_call("call_1", "code_execution", '{"code": "1/0"}')]),
            _response(output=[], status="completed"),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> Response:
        return next(responses)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    out = await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": [{"role": "user", "content": "compute"}]},
        pool=cast(Any, _FakeSandboxPool(result=_exec_result(stdout="", stderr="boom", return_code=1))),
        max_iterations=5,
        native_tools=frozenset({CODE_EXECUTION_TOOL_NAME}),
    )

    item = cast(Any, next(i for i in (out.output or []) if getattr(i, "type", None) == "code_interpreter_call"))
    assert item.status == "failed"
    assert item.outputs[0].logs == "boom"


@pytest.mark.asyncio
async def test_no_interpreter_call_without_the_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter(
        [
            _response(output=[_function_call("call_1", "code_execution", '{"code": "print(1)"}')]),
            _response(output=[], status="completed"),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> Response:
        return next(responses)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    out = await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": [{"role": "user", "content": "compute"}]},
        pool=cast(Any, _FakeSandboxPool()),
        max_iterations=5,
    )

    assert [getattr(item, "type", None) for item in (out.output or [])] == []


@pytest.mark.asyncio
async def test_stream_announces_the_execution_as_a_code_interpreter_call(monkeypatch: pytest.MonkeyPatch) -> None:
    fc = _function_call("call_1", "code_execution", "")
    iter_streams = iter(
        [
            _async_iter(
                _output_item_added(0, fc),
                _function_call_args_done(0, "fc_item_1", '{"code": "print(1)"}'),
                _output_item_done(0, _function_call("call_1", "code_execution", '{"code": "print(1)"}')),
                _response_completed(),
            ),
            _async_iter(
                _text_delta("msg_1", 0, "1"),
                _response_completed(),
            ),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    pool = _FakeSandboxPool()
    events = [
        event
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, pool),
            max_iterations=5,
            native_tools=frozenset({CODE_EXECUTION_TOOL_NAME}),
        )
    ]

    assert pool.calls == [("code_execution", {"code": "print(1)"})]
    items = [
        getattr(e, "item") for e in events if getattr(getattr(e, "item", None), "type", None) == "code_interpreter_call"
    ]
    # One added and one done event, both carrying the complete item.
    assert len(items) == 2
    assert items[0].code == "print(1)"
    assert items[0].status == "completed"


class _FakeSearchAndSandboxPool(_FakeSandboxPool):
    """A pool that owns both ``web_search`` and ``code_execution``, keeping executions like the real backend."""

    def __init__(self) -> None:
        super().__init__()
        self._tool_names = {"web_search", "code_execution"}
        self._results["web_search"] = "[1] Result\nhttps://a"

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        if name == "code_execution":
            return await super().call_tool(name, arguments)
        self.calls.append((name, arguments))
        return self._results[name]


_MIXED_BATCH = [
    ("c1", "web_search", '{"query": "first"}'),
    ("c2", "code_execution", '{"code": "print(1)"}'),
    ("c3", "web_search", '{"query": "second"}'),
    ("c4", "code_execution", '{"code": "print(2)"}'),
]
# Each call's native item sits where the call ran, not with the batch's other items of its kind.
_MIXED_BATCH_ITEMS = [
    ("web_search_call", "first"),
    ("code_interpreter_call", "print(1)"),
    ("web_search_call", "second"),
    ("code_interpreter_call", "print(2)"),
]


def _native_item_summary(item: Any) -> tuple[str, str]:
    if item.type == "web_search_call":
        return (item.type, item.action.query)
    return (item.type, item.code)


@pytest.mark.asyncio
async def test_native_items_keep_the_order_their_calls_ran_in(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter(
        [
            _response(output=[_function_call(call_id, name, args) for call_id, name, args in _MIXED_BATCH]),
            _response(output=[], status="completed"),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> Response:
        return next(responses)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    out = await responses_tool_loop(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, _FakeSearchAndSandboxPool()),
        max_iterations=5,
        native_tools=frozenset({"web_search", CODE_EXECUTION_TOOL_NAME}),
    )

    native = [item for item in (out.output or []) if item.type in {"web_search_call", "code_interpreter_call"}]
    assert [_native_item_summary(item) for item in native] == _MIXED_BATCH_ITEMS


@pytest.mark.asyncio
async def test_stream_native_items_keep_the_order_their_calls_ran_in(monkeypatch: pytest.MonkeyPatch) -> None:
    events_in: list[ResponseStreamEvent] = []
    for index, (call_id, name, args) in enumerate(_MIXED_BATCH):
        events_in += [
            _output_item_added(index, _function_call(call_id, name, "")),
            _function_call_args_done(index, f"fc_item_{index}", args),
            _output_item_done(index, _function_call(call_id, name, args)),
        ]
    iter_streams = iter(
        [
            _async_iter(*events_in, _response_completed()),
            _async_iter(_text_delta("msg_1", 0, "done"), _response_completed()),
        ]
    )

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)

    events = [
        event
        async for event in responses_tool_loop_stream(
            completion_kwargs={"model": "fake", "input_data": "go"},
            pool=cast(Any, _FakeSearchAndSandboxPool()),
            max_iterations=5,
            native_tools=frozenset({"web_search", CODE_EXECUTION_TOOL_NAME}),
        )
    ]

    done = [
        getattr(event, "item")
        for event in events
        if getattr(event, "type", None) == "response.output_item.done"
        and getattr(getattr(event, "item", None), "type", None) in {"web_search_call", "code_interpreter_call"}
    ]
    assert [_native_item_summary(item) for item in done] == _MIXED_BATCH_ITEMS


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_callers_custom_tool_call_beside_a_gateway_call_ends_the_loop(
    monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    custom = ResponseCustomToolCall(type="custom_tool_call", call_id="c1", name="apply_patch", input="patch")
    search = _function_call("c2", "fetch_url", "{}")
    rounds: list[dict[str, Any]] = []

    async def fake_aresponses(**kwargs: Any) -> Any:
        rounds.append(kwargs)
        assert len(rounds) == 1, "the loop went on without the caller's tool output"
        if not stream:
            return _response(output=[custom, search])
        return _async_iter(
            _output_item_added(0, custom),
            _output_item_done(0, custom),
            _output_item_added(1, search),
            _output_item_done(1, search),
            _response_completed(output=[custom, search]),
        )

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)
    pool = _FakePool(tool_names=["fetch_url"])
    kwargs = {"model": "fake", "input_data": "go", "tools": [{"type": "custom", "name": "apply_patch"}]}

    if stream:
        events = [
            event
            async for event in responses_tool_loop_stream(
                completion_kwargs=kwargs, pool=cast(Any, pool), max_iterations=5
            )
        ]
        response = cast(Any, events[-1]).response
    else:
        response = await responses_tool_loop(completion_kwargs=kwargs, pool=cast(Any, pool), max_iterations=5)

    assert [item.type for item in response.output] == ["custom_tool_call"]
    assert pool.calls == [("fetch_url", {})]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_an_input_in_extra_body_grows_with_the_transcript(monkeypatch: pytest.MonkeyPatch, stream: bool) -> None:
    call = _function_call("c1", "fetch_url", "{}")
    original = [{"role": "user", "content": "go", "internal_chat_message_metadata_passthrough": {"turn": 1}}]
    extra_body = {"input": original, "client_metadata": {"a": "b"}}
    rounds: list[dict[str, Any]] = []

    async def fake_aresponses(**kwargs: Any) -> Any:
        rounds.append(kwargs)
        output: list[Any] = [call] if len(rounds) == 1 else []
        if not stream:
            return _response(output=output)
        events: list[ResponseStreamEvent] = [_response_completed(output=output)]
        if output:
            events = [_output_item_added(0, call), _output_item_done(0, call), *events]
        return _async_iter(*events)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)
    pool = _FakePool(tool_names=["fetch_url"])
    kwargs = {"model": "fake", "input_data": [{"role": "user", "content": "go"}], "extra_body": extra_body}

    if stream:
        async for _ in responses_tool_loop_stream(completion_kwargs=kwargs, pool=cast(Any, pool), max_iterations=5):
            pass
    else:
        await responses_tool_loop(completion_kwargs=kwargs, pool=cast(Any, pool), max_iterations=5)

    sent = rounds[1]["extra_body"]
    assert sent["input"] == [*original, *rounds[1]["input_data"][1:]]
    assert sent["input"][-1]["type"] == "function_call_output"
    assert sent["client_metadata"] == {"a": "b"}
    assert extra_body["input"] == original


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("added", "done", "expected_rounds"),
    [
        (None, ["container_reference"], 2),
        (None, [None], 1),
        ("local", [], 1),
    ],
    ids=["provider_named_when_done", "caller_when_done", "caller_never_done"],
)
async def test_a_streamed_shell_call_is_read_once_its_environment_is_known(
    monkeypatch: pytest.MonkeyPatch, added: str | None, done: list[str | None], expected_rounds: int
) -> None:
    def shell(env: str | None) -> ResponseFunctionShellToolCall:
        return ResponseFunctionShellToolCall.model_validate(
            {
                "id": "sh_1",
                "type": "shell_call",
                "call_id": "c_shell",
                "action": {"commands": ["ls"]},
                "environment": None if env is None else {"type": env, "container_id": "cntr_1"},
                "status": "completed",
            }
        )

    call = _function_call("c1", "fetch_url", "{}")
    rounds: list[dict[str, Any]] = []

    async def fake_aresponses(**kwargs: Any) -> Any:
        rounds.append(kwargs)
        if len(rounds) > 1:
            return _async_iter(_response_completed(output=[]))
        return _async_iter(
            _output_item_added(0, shell(added)),
            *(_output_item_done(0, shell(environment)) for environment in done),
            _output_item_added(1, call),
            _output_item_done(1, call),
            _response_completed(output=[shell(next(iter(done), added)), call]),
        )

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)
    pool = _FakePool(tool_names=["fetch_url"])

    async for _ in responses_tool_loop_stream(
        completion_kwargs={"model": "fake", "input_data": "go"}, pool=cast(Any, pool), max_iterations=5
    ):
        pass

    assert len(rounds) == expected_rounds
    assert pool.calls == [("fetch_url", {})]


_TOOL_SEARCH = {"id": "ts_1", "type": "tool_search_call", "call_id": "c_ts", "arguments": {}, "status": "completed"}
_MCP_APPROVAL = McpApprovalRequest(
    id="mcpr_1", type="mcp_approval_request", name="delete", arguments="{}", server_label="docs"
)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("item", "expected_rounds"),
    [
        (ResponseToolSearchCall.model_validate({**_TOOL_SEARCH, "execution": "client"}), 1),
        (ResponseToolSearchCall.model_validate({**_TOOL_SEARCH, "execution": "server"}), 2),
        (_MCP_APPROVAL, 1),
    ],
    ids=["client_tool_search", "server_tool_search", "mcp_approval"],
)
async def test_an_item_awaiting_the_caller_ends_the_loop(
    monkeypatch: pytest.MonkeyPatch, stream: bool, item: Any, expected_rounds: int
) -> None:
    call = _function_call("c1", "fetch_url", "{}")
    rounds: list[dict[str, Any]] = []

    async def fake_aresponses(**kwargs: Any) -> Any:
        rounds.append(kwargs)
        output = [item, call] if len(rounds) == 1 else []
        if not stream:
            return _response(output=output)
        events: list[ResponseStreamEvent] = [_response_completed(output=output)]
        if output:
            events = [
                _output_item_added(0, item),
                _output_item_done(0, item),
                _output_item_added(1, call),
                _output_item_done(1, call),
                *events,
            ]
        return _async_iter(*events)

    monkeypatch.setattr(responses_loop_module, "aresponses", fake_aresponses)
    pool = _FakePool(tool_names=["fetch_url"])
    kwargs = {"model": "fake", "input_data": "go"}

    if stream:
        events = [
            event
            async for event in responses_tool_loop_stream(
                completion_kwargs=kwargs, pool=cast(Any, pool), max_iterations=5
            )
        ]
        response = cast(Any, events[-1]).response
    else:
        response = await responses_tool_loop(completion_kwargs=kwargs, pool=cast(Any, pool), max_iterations=5)

    assert len(rounds) == expected_rounds
    assert pool.calls == [("fetch_url", {})]
    if expected_rounds == 1:
        assert [entry.type for entry in response.output] == [item.type]
