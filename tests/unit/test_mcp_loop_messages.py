"""Unit tests for the Anthropic-shaped MCP tool-use loop and tool-format helpers.

Mirrors :mod:`tests.unit.test_mcp_loop` semantically: same scenarios, expressed
in Anthropic content-block / streaming-event shape.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any, cast

import pytest
from anthropic.types.beta import BetaServerToolUseBlock
from anthropic.types.beta.beta_container import BetaContainer
from anthropic.types.cache_creation import CacheCreation
from anthropic.types.container import Container
from any_llm.types.completion import CompletionUsage
from any_llm.types.messages import (
    CompactionBlock,
    CompactionDelta,
    ContentBlockDeltaEvent,
    ContentBlockStartEvent,
    ContentBlockStopEvent,
    InputJSONDelta,
    MessageDeltaEvent,
    MessageResponse,
    MessageStartEvent,
    MessageStopEvent,
    MessageStreamEvent,
    MessageUsage,
    TextBlock,
    TextDelta,
    ToolUseBlock,
)

from any_search import SearchHit
from gateway.api.routes.messages import _billable_messages_usage, _messages_stream_usage, _MessagesAdapter
from gateway.core.metered_pricing import billable_usage_of
from gateway.core.usage import (
    cache_read_tokens_of,
    cache_write_1h_tokens_of,
    cache_write_tokens_of,
    provider_code_executions_of,
    reported_cache_read_tokens_of,
)
from gateway.log_config import logger
from gateway.services import mcp_loop_messages as messages_loop_module
from gateway.services._tool_loop import FINAL_ROUND_NOTE, INVALID_ARGUMENTS_ERROR, AnsweredRounds
from gateway.services.mcp_client import MCPToolCallOutcome
from gateway.services.mcp_loop_messages import (
    anthropic_tool_loop,
    anthropic_tool_loop_stream,
)
from gateway.services.sandbox_backend import CODE_EXECUTION_TOOL_NAME, CodeExecution
from gateway.services.tool_format import (
    inject_purpose_hints_anthropic,
    openai_to_anthropic_tools,
)
from gateway.services.tools import (
    SERVER_TOOL_USE_ID_PREFIX,
    WEB_RETRIEVAL_RESULT_MAX_BYTES,
    WEB_SEARCH_TOOL_NAME,
    ToolUseBudget,
)
from gateway.streaming import merge_stream_usage
from gateway.types.code_execution import ResultBlock


def _use_budget(max_uses: int) -> ToolUseBudget:
    """A cap on the gateway's own searches, which is the tool these loops run."""
    return ToolUseBudget({WEB_SEARCH_TOOL_NAME: max_uses})


class _FakePool:
    """Stand-in for MCPClientPool that satisfies the loop's protocol.

    Duck-types the same surface as :class:`tests.unit.test_mcp_loop._FakePool`
    so the same scenarios apply.
    """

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


class _ActivityPool(_FakePool):
    """MCP pool stand-in with server metadata and controllable execution."""

    def __init__(
        self,
        *,
        content: str = "ok",
        activity_content: str | None = None,
        is_error: bool = False,
    ) -> None:
        super().__init__(["fetch_url"])
        self.content = content
        self.activity_content = activity_content if activity_content is not None else content
        self.is_error = is_error
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    def server_name_for_tool(self, name: str) -> str | None:
        return "fixture-server" if self.owns_tool(name) else None

    async def call_tool_outcome(self, name: str, arguments: dict[str, Any]) -> MCPToolCallOutcome:
        self.calls.append((name, arguments))
        self.started.set()
        await self.release.wait()
        return MCPToolCallOutcome(
            content=self.content,
            activity_content=self.activity_content,
            is_error=self.is_error,
        )


def _text_block(text: str) -> TextBlock:
    return TextBlock(type="text", text=text, citations=None)


def _tool_use(id: str, name: str, input: dict[str, Any]) -> ToolUseBlock:
    return ToolUseBlock(type="tool_use", id=id, name=name, input=input)


def _message_response(
    *,
    stop_reason: str,
    content: list[Any] | None = None,
    input_tokens: int = 1,
    output_tokens: int = 1,
    iterations: list[dict[str, Any]] | None = None,
    web_search_requests: int | None = None,
    cache_creation: CacheCreation | None = None,
    cache_creation_input_tokens: int | None = None,
) -> MessageResponse:
    if cache_creation_input_tokens is None and cache_creation is not None:
        cache_creation_input_tokens = (cache_creation.ephemeral_5m_input_tokens or 0) + (
            cache_creation.ephemeral_1h_input_tokens or 0
        )
    return MessageResponse(
        id="msg_1",
        type="message",
        role="assistant",
        model="fake",
        content=content or [],
        stop_reason=cast(Any, stop_reason),
        stop_sequence=None,
        usage=MessageUsage.model_validate(
            {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cache_creation_input_tokens": cache_creation_input_tokens,
                "cache_read_input_tokens": None,
                "cache_creation": cache_creation.model_dump() if cache_creation is not None else None,
                "iterations": iterations,
                "server_tool_use": (
                    {"web_search_requests": web_search_requests, "web_fetch_requests": 0}
                    if web_search_requests is not None
                    else None
                ),
            }
        ),
        container=None,
    )


# ---------- pure helpers ----------


def test_openai_to_anthropic_tools_converts_function_shape() -> None:
    out = openai_to_anthropic_tools(
        [{"type": "function", "function": {"name": "fetch", "description": "d", "parameters": {"type": "object"}}}]
    )
    assert out == [{"name": "fetch", "description": "d", "input_schema": {"type": "object"}}]


def test_openai_to_anthropic_tools_supplies_empty_schema_when_parameters_missing() -> None:
    out = openai_to_anthropic_tools([{"type": "function", "function": {"name": "noop"}}])
    assert out == [{"name": "noop", "input_schema": {"type": "object", "properties": {}}}]


def test_openai_to_anthropic_tools_passes_unknown_shapes_through() -> None:
    odd = {"type": "custom", "spec": {"foo": "bar"}}
    out = openai_to_anthropic_tools([odd])
    assert out == [odd]


def test_inject_purpose_hints_anthropic_no_hints_returns_unchanged() -> None:
    kwargs: dict[str, Any] = {"system": "be helpful"}
    out = inject_purpose_hints_anthropic(kwargs, [])
    assert out["system"] == "be helpful"


def test_inject_purpose_hints_anthropic_inserts_when_no_system() -> None:
    kwargs: dict[str, Any] = {}
    out = inject_purpose_hints_anthropic(kwargs, [("calendar", "for scheduling")])
    assert "calendar" in out["system"]
    assert "for scheduling" in out["system"]


def test_inject_purpose_hints_anthropic_prepends_existing_string_system() -> None:
    kwargs: dict[str, Any] = {"system": "be helpful"}
    out = inject_purpose_hints_anthropic(kwargs, [("cal", "use it")])
    assert "cal" in out["system"]
    assert "be helpful" in out["system"]
    assert out["system"].index("cal") < out["system"].index("be helpful")


def test_inject_purpose_hints_anthropic_prepends_existing_list_system() -> None:
    kwargs: dict[str, Any] = {
        "system": [{"type": "text", "text": "be helpful", "cache_control": {"type": "ephemeral"}}]
    }
    out = inject_purpose_hints_anthropic(kwargs, [("cal", "use it")])
    assert isinstance(out["system"], list)
    assert out["system"][0]["type"] == "text"
    assert "cal" in out["system"][0]["text"]
    # The original list entry is preserved after the prepended hint block.
    assert out["system"][1]["cache_control"] == {"type": "ephemeral"}


class _RoundGate:
    """Admits every round and records how long each round's request was."""

    def __init__(self) -> None:
        self.asked: list[int] = []

    async def admit(self, prompt_chars: int, output_tokens: int | None) -> bool:
        self.asked.append(prompt_chars)
        return True


@pytest.mark.asyncio
async def test_a_round_is_held_on_its_whole_request_its_system_prompt_included(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every round resends the system prompt as well as the conversation, and is held for both."""
    responses = iter(
        [
            _message_response(stop_reason="tool_use", content=[_tool_use("tu_1", "fetch_url", {})]),
            _message_response(stop_reason="end_turn", content=[_text_block("done")]),
        ]
    )

    async def fake_amessages(**kwargs: Any) -> MessageResponse:
        return next(responses)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    gate = _RoundGate()
    system = "S" * 40_000

    await anthropic_tool_loop(
        completion_kwargs={
            "model": "fake",
            "max_tokens": 10,
            "system": system,
            "messages": [{"role": "user", "content": "go"}],
        },
        pool=cast(Any, _FakePool(tool_names=["fetch_url"])),
        max_iterations=5,
        round_gate=gate,
    )

    assert len(gate.asked) == 1
    assert gate.asked[0] > len(system)


# ---------- non-streaming loop ----------


@pytest.mark.asyncio
async def test_loop_returns_immediately_when_model_returns_text(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    async def fake_amessages(**kwargs: Any) -> MessageResponse:
        calls.append(kwargs)
        return _message_response(stop_reason="end_turn", content=[_text_block("hi there")])

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    pool = _FakePool(tool_names=["fetch_url"])
    out = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
        pool=cast(Any, pool),
        max_iterations=5,
    )
    assert isinstance(out.content[0], TextBlock)
    assert out.content[0].text == "hi there"
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_loop_executes_owned_tool_and_completes(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter(
        [
            _message_response(
                stop_reason="tool_use",
                content=[_tool_use("tu_1", "fetch_url", {"u": "x"})],
            ),
            _message_response(stop_reason="end_turn", content=[_text_block("fetched: ok")]),
        ]
    )
    captured_messages: list[list[dict[str, Any]]] = []

    async def fake_amessages(**kwargs: Any) -> MessageResponse:
        captured_messages.append(kwargs["messages"])
        return next(responses)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})
    out = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "fetch x"}], "max_tokens": 100},
        pool=cast(Any, pool),
        max_iterations=5,
    )

    assert out.stop_reason == "end_turn"
    assert pool.calls == [("fetch_url", {"u": "x"})]
    # second call should have assistant tool_use msg and user tool_result msg appended
    second_msgs = captured_messages[1]
    assert second_msgs[-2]["role"] == "assistant"
    assert any(block.get("type") == "tool_use" for block in second_msgs[-2]["content"])
    assert second_msgs[-1]["role"] == "user"
    assert second_msgs[-1]["content"][0]["type"] == "tool_result"
    assert second_msgs[-1]["content"][0]["tool_use_id"] == "tu_1"
    assert second_msgs[-1]["content"][0]["content"] == "ok"


@pytest.mark.asyncio
async def test_loop_replays_compaction_block_with_context_management(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context_management = {"edits": [{"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 50_000}}]}
    responses = iter(
        [
            MessageResponse.model_validate(
                {
                    "id": "msg_compaction_tool",
                    "type": "message",
                    "role": "assistant",
                    "model": "fake",
                    "content": [
                        {"type": "compaction", "content": "Conversation summary"},
                        {"type": "tool_use", "id": "tu_1", "name": "fetch_url", "input": {"u": "x"}},
                    ],
                    "stop_reason": "tool_use",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 10, "output_tokens": 2},
                }
            ),
            _message_response(stop_reason="end_turn", content=[_text_block("done")]),
        ]
    )
    calls: list[dict[str, Any]] = []

    async def fake_amessages(**kwargs: Any) -> MessageResponse:
        calls.append(kwargs)
        return next(responses)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    out = await anthropic_tool_loop(
        completion_kwargs={
            "model": "fake",
            "messages": [{"role": "user", "content": "fetch x"}],
            "max_tokens": 100,
            "context_management": context_management,
            "betas": ["compact-2026-01-12"],
        },
        pool=cast(Any, _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})),
        max_iterations=5,
    )

    assert out.stop_reason == "end_turn"
    assert calls[1]["context_management"] == context_management
    assert calls[1]["betas"] == ["compact-2026-01-12"]
    assistant_content = calls[1]["messages"][-2]["content"]
    assert assistant_content[0] == {"type": "compaction", "content": "Conversation summary"}
    assert assistant_content[1]["type"] == "tool_use"


@pytest.mark.asyncio
async def test_loop_accumulates_usage_across_iterations(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter(
        [
            _message_response(
                stop_reason="tool_use",
                content=[_tool_use("tu_1", "fetch_url", {})],
                input_tokens=10,
                output_tokens=2,
                iterations=[
                    {
                        "type": "compaction",
                        "input_tokens": 100,
                        "output_tokens": 20,
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": 0,
                    },
                    {
                        "type": "message",
                        "model": "fake",
                        "input_tokens": 10,
                        "output_tokens": 2,
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": 0,
                    },
                ],
            ),
            _message_response(
                stop_reason="end_turn",
                content=[_text_block("done")],
                input_tokens=12,
                output_tokens=3,
                iterations=[
                    {
                        "type": "message",
                        "model": "fake",
                        "input_tokens": 12,
                        "output_tokens": 3,
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": 0,
                    }
                ],
            ),
        ]
    )

    async def fake_amessages(**kwargs: Any) -> MessageResponse:
        return next(responses)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    out = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
        pool=cast(Any, _FakePool(tool_names=["fetch_url"])),
        max_iterations=5,
    )
    assert out.usage is not None
    assert out.usage.input_tokens == 22
    assert out.usage.output_tokens == 5
    assert [iteration.type for iteration in out.usage.iterations or []] == [
        "compaction",
        "message",
        "message",
    ]


def _compaction_round(input_tokens: int, output_tokens: int) -> dict[str, Any]:
    return {
        "type": "compaction",
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }


def _message_iteration(input_tokens: int, output_tokens: int) -> dict[str, Any]:
    return {
        "type": "message",
        "model": "fake",
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }


async def _two_rounds_billed(monkeypatch: pytest.MonkeyPatch, first: MessageResponse, second: MessageResponse) -> Any:
    """Run a fetch round and an answering round, and return what the Messages route bills for them."""
    responses = iter([first, second])

    async def fake_amessages(**kwargs: Any) -> MessageResponse:
        return next(responses)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    out = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
        pool=cast(Any, _FakePool(tool_names=["fetch_url"])),
        max_iterations=5,
    )
    assert out.usage is not None
    return _billable_messages_usage(out.usage)


@pytest.mark.asyncio
async def test_loop_bills_a_round_without_iterations_beside_a_compacting_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settlement prices a usage's iterations in place of its totals, so every round has to be in them.

    A compacting round's iterations list only that round, so the plain round
    before it is owed for through an entry of its own rather than vanishing
    from the charge.
    """
    compacting, compacted = 100, 12
    billed = await _two_rounds_billed(
        monkeypatch,
        _message_response(
            stop_reason="tool_use", content=[_tool_use("tu_1", "fetch_url", {})], input_tokens=10, output_tokens=4
        ),
        _message_response(
            stop_reason="end_turn",
            content=[_text_block("done")],
            input_tokens=compacted,
            output_tokens=5,
            iterations=[_compaction_round(compacting, 20), _message_iteration(compacted, 5)],
        ),
    )

    assert billed.prompt_tokens == 10 + compacting + compacted
    assert billed.completion_tokens == 4 + 20 + 5


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_read", [None, 0, 7])
@pytest.mark.parametrize("one_hour", [False, True])
async def test_loop_preserves_reported_cache_reads(
    monkeypatch: pytest.MonkeyPatch, cache_read: int | None, one_hour: bool
) -> None:
    first = _message_response(
        stop_reason="tool_use",
        content=[_tool_use("tu_1", "fetch_url", {})],
        cache_creation=CacheCreation(ephemeral_5m_input_tokens=0, ephemeral_1h_input_tokens=5) if one_hour else None,
    )
    first.usage.cache_read_input_tokens = cache_read
    final = _message_response(stop_reason="end_turn", content=[_text_block("done")])
    billed = await _two_rounds_billed(monkeypatch, first, final)
    assert reported_cache_read_tokens_of(billed) == cache_read


@pytest.mark.asyncio
async def test_loop_bills_rounds_that_sent_no_iterations_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """No round sent iterations, so there are none to add: the folded totals are the charge."""
    billed = await _two_rounds_billed(
        monkeypatch,
        _message_response(
            stop_reason="tool_use", content=[_tool_use("tu_1", "fetch_url", {})], input_tokens=10, output_tokens=4
        ),
        _message_response(stop_reason="end_turn", content=[_text_block("done")], input_tokens=12, output_tokens=5),
    )

    assert (billed.prompt_tokens, billed.completion_tokens) == (22, 9)


@pytest.mark.asyncio
async def test_loop_bills_one_hour_cache_writes_from_an_earlier_round(monkeypatch: pytest.MonkeyPatch) -> None:
    """A round's one-hour cache writes bill at the one-hour rate, and only the round that wrote them says so.

    Settlement prices the usage's iterations in place of its totals, so an
    earlier round's writes have to be in them with their one-hour split, or
    they bill at the five-minute rate.
    """
    one_hour, five_minute = 400, 100
    billed = await _two_rounds_billed(
        monkeypatch,
        _message_response(
            stop_reason="tool_use",
            content=[_tool_use("tu_1", "fetch_url", {})],
            input_tokens=10,
            output_tokens=4,
            cache_creation=CacheCreation(ephemeral_5m_input_tokens=five_minute, ephemeral_1h_input_tokens=one_hour),
        ),
        _message_response(stop_reason="end_turn", content=[_text_block("done")], input_tokens=12, output_tokens=5),
    )

    assert billable_usage_of(billed).cache_write_1h_tokens == one_hour


@pytest.mark.asyncio
async def test_a_tool_call_on_the_last_round_ends_as_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """A provider that declares the conversation's tools anyway (Bedrock) lets the model call one on the last round."""

    async def fake_amessages(**kwargs: Any) -> MessageResponse:
        return _message_response(stop_reason="tool_use", content=[_tool_use("tu", "fetch_url", {})])

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    out = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
        pool=cast(Any, _FakePool(tool_names=["fetch_url"])),
        max_iterations=2,
    )

    assert out.content == []
    assert out.stop_reason == "end_turn"


_CALLER_TOOL = {"name": "get_weather", "description": "", "input_schema": {"type": "object"}}


def _offers_gateway_tool(kwargs: dict[str, Any]) -> bool:
    return any(tool.get("name") == "fetch_url" for tool in kwargs.get("tools") or [])


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_tools", [[], [_CALLER_TOOL]])
async def test_the_last_round_withholds_the_gateways_tools_so_the_model_answers(
    monkeypatch: pytest.MonkeyPatch, caller_tools: list[dict[str, Any]]
) -> None:
    """A model that would keep calling the gateway's tool answers on the last round instead of failing the request."""
    rounds: list[dict[str, Any]] = []

    async def fake_amessages(**kwargs: Any) -> MessageResponse:
        rounds.append(kwargs)
        if _offers_gateway_tool(kwargs):
            return _message_response(stop_reason="tool_use", content=[_tool_use(f"tu_{len(rounds)}", "fetch_url", {})])
        return _message_response(stop_reason="end_turn", content=[_text_block("answer")])

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    pool = _FakePool(tool_names=["fetch_url"])

    out = await anthropic_tool_loop(
        completion_kwargs={
            "model": "fake",
            "messages": [{"role": "user", "content": "go"}],
            "max_tokens": 100,
            "tools": caller_tools,
            "tool_choice": {"type": "tool", "name": "fetch_url"},
        },
        pool=cast(Any, pool),
        max_iterations=2,
    )

    assert out.stop_reason == "end_turn"
    assert pool.calls == [("fetch_url", {})]
    first, last = rounds
    assert _offers_gateway_tool(first)
    assert last.get("tools") == (caller_tools or None)
    assert "tool_choice" not in last
    assert last["messages"][-1] == {"role": "user", "content": FINAL_ROUND_NOTE}
    # The note is the provider's alone; the next round never inherits it.
    assert FINAL_ROUND_NOTE not in str(first["messages"])


@pytest.mark.asyncio
async def test_an_any_tool_choice_holds_until_the_model_calls_one_of_the_callers_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rounds: list[dict[str, Any]] = []

    async def fake_amessages(**kwargs: Any) -> MessageResponse:
        rounds.append(kwargs)
        if len(rounds) == 1:
            return _message_response(stop_reason="tool_use", content=[_tool_use("tu_1", "fetch_url", {})])
        if kwargs.get("tool_choice") == {"type": "any"}:
            return _message_response(stop_reason="tool_use", content=[_tool_use("tu_2", "get_weather", {})])
        return _message_response(stop_reason="end_turn", content=[_text_block("answer")])

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    out = await anthropic_tool_loop(
        completion_kwargs={
            "model": "fake",
            "messages": [{"role": "user", "content": "go"}],
            "max_tokens": 100,
            "tools": [_CALLER_TOOL],
            "tool_choice": {"type": "any"},
        },
        pool=cast(Any, _FakePool(tool_names=["fetch_url"])),
        max_iterations=5,
    )

    assert [getattr(block, "name", None) for block in out.content] == ["get_weather"]
    assert [r.get("tool_choice") for r in rounds] == [{"type": "any"}, {"type": "any"}]


@pytest.mark.asyncio
async def test_the_last_streamed_round_withholds_the_gateways_tools_so_the_model_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rounds: list[dict[str, Any]] = []

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        rounds.append(kwargs)
        if _offers_gateway_tool(kwargs):
            return _async_iter(
                _msg_start_event(),
                _tool_use_block_start(0, f"tu_{len(rounds)}", "fetch_url"),
                _input_json_delta(0, "{}"),
                _content_block_stop(0),
                _msg_delta_event("tool_use"),
                _msg_stop_event(),
            )
        return _async_iter(
            _msg_start_event(),
            _text_block_start(0),
            _text_delta(0, "answer"),
            _content_block_stop(0),
            _msg_delta_event("end_turn"),
            _msg_stop_event(),
        )

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    pool = _FakePool(tool_names=["fetch_url"])

    events = [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
            pool=cast(Any, pool),
            max_iterations=2,
        )
    ]

    assert [e.type for e in events][-2:] == ["message_delta", "message_stop"]
    assert pool.calls == [("fetch_url", {})]
    assert "tools" not in rounds[-1]
    assert rounds[-1]["messages"][-1] == {"role": "user", "content": FINAL_ROUND_NOTE}


@pytest.mark.asyncio
async def test_loop_foreign_tool_returns_to_caller_without_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_amessages(**kwargs: Any) -> MessageResponse:
        return _message_response(stop_reason="tool_use", content=[_tool_use("tu", "user_tool", {})])

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    pool = _FakePool(tool_names=["fetch_url"])  # doesn't own user_tool
    out = await anthropic_tool_loop(
        completion_kwargs={
            "model": "fake",
            "messages": [{"role": "user", "content": "go"}],
            "max_tokens": 100,
            "tools": [{"name": "user_tool", "input_schema": {"type": "object"}}],
        },
        pool=cast(Any, pool),
        max_iterations=5,
    )
    assert out.stop_reason == "tool_use"
    assert pool.calls == []
    assert any(getattr(block, "type", None) == "tool_use" for block in out.content)


@pytest.mark.asyncio
async def test_loop_mixed_tools_executes_owned_and_returns_only_foreign(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mixed batch: gateway executes the owned subset and filters it from the
    returned content. The client only sees what it can dispatch itself.
    """

    async def fake_amessages(**kwargs: Any) -> MessageResponse:
        return _message_response(
            stop_reason="tool_use",
            content=[
                _tool_use("owned_id", "fetch_url", {}),
                _tool_use("foreign_id", "user_tool", {}),
            ],
        )

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})
    out = await anthropic_tool_loop(
        completion_kwargs={
            "model": "fake",
            "messages": [{"role": "user", "content": "go"}],
            "max_tokens": 100,
            "tools": [{"name": "user_tool", "input_schema": {"type": "object"}}],
        },
        pool=cast(Any, pool),
        max_iterations=5,
    )
    # Owned tool was executed internally.
    assert pool.calls == [("fetch_url", {})]
    # Returned content only carries the foreign tool_use.
    tool_use_blocks = [b for b in out.content if getattr(b, "type", None) == "tool_use"]
    tool_use_ids = [getattr(b, "id", None) for b in tool_use_blocks]
    assert tool_use_ids == ["foreign_id"]


_LEAKY_ERROR = "GET https://search.internal/v1?api_key=sk-live-secret failed"


def _capture_warnings(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    """Record each warning the tool loop logs, with the ``extra`` it carries."""
    logged: list[tuple[Any, ...]] = []

    def capture(message: str, *args: Any, extra: dict[str, Any] | None = None) -> None:
        logged.append((message % args, extra))

    monkeypatch.setattr(logger, "warning", capture)
    return logged


@pytest.mark.asyncio
async def test_loop_tool_execution_failure_appears_as_tool_result_message(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter(
        [
            _message_response(stop_reason="tool_use", content=[_tool_use("tu", "fetch_url", {})]),
            _message_response(stop_reason="end_turn", content=[_text_block("recovered")]),
        ]
    )
    captured: list[list[dict[str, Any]]] = []

    async def fake_amessages(**kwargs: Any) -> MessageResponse:
        captured.append(kwargs["messages"])
        return next(responses)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    logged = _capture_warnings(monkeypatch)
    raised = RuntimeError(_LEAKY_ERROR)

    class FailingPool(_FakePool):
        async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
            raise raised

    pool = FailingPool(tool_names=["fetch_url"])
    out = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
        pool=cast(Any, pool),
        max_iterations=5,
    )
    assert isinstance(out.content[0], TextBlock)
    assert out.content[0].text == "recovered"
    tool_result_msg = captured[1][-1]
    assert tool_result_msg["role"] == "user"
    assert tool_result_msg["content"][0]["type"] == "tool_result"
    assert tool_result_msg["content"][0]["content"] == "[tool error] Gateway tool execution failed"
    assert logged == [("Gateway tool execution failed: fetch_url", {"error_type": type(raised).__name__})]
    assert "sk-live-secret" not in str(captured) + str(logged)


@pytest.mark.asyncio
async def test_loop_exits_when_stop_reason_isnt_tool_use_even_with_tool_use_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the model emits tool_use blocks but stops with a non-``tool_use`` reason
    (e.g. ``end_turn`` because ``max_tokens`` was hit mid-tool-call), the loop
    must exit rather than try to execute them, and must not hand the caller a
    call to a tool it never declared.
    """

    async def fake_amessages(**kwargs: Any) -> MessageResponse:
        return _message_response(stop_reason="end_turn", content=[_tool_use("tu", "fetch_url", {})])

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    pool = _FakePool(tool_names=["fetch_url"])
    out = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
        pool=cast(Any, pool),
        max_iterations=5,
    )
    assert out.stop_reason == "end_turn"
    assert out.content == []
    assert pool.calls == []  # never executed


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal", "end_turn"])
async def test_loop_runs_no_gateway_call_from_a_cut_off_round_beside_a_foreign_call(
    monkeypatch: pytest.MonkeyPatch, stop_reason: str
) -> None:
    """A mixed batch that stopped for any reason but ``tool_use`` runs no gateway call and returns the caller's."""

    async def fake_amessages(**kwargs: Any) -> MessageResponse:
        return _message_response(
            stop_reason=stop_reason,
            content=[
                _tool_use("foreign_id", "user_tool", {}),
                _tool_use("owned_id", "fetch_url", {}),
            ],
        )

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    pool = _FakePool(tool_names=["fetch_url"])
    out = await anthropic_tool_loop(
        completion_kwargs={
            "model": "fake",
            "messages": [{"role": "user", "content": "go"}],
            "max_tokens": 100,
            "tools": [{"name": "user_tool", "input_schema": {"type": "object"}}],
        },
        pool=cast(Any, pool),
        max_iterations=5,
    )
    assert out.stop_reason == stop_reason
    assert pool.calls == []
    assert [getattr(b, "id", None) for b in out.content] == ["foreign_id"]


# ---------- on_first_response (lock-in callback) ----------


@pytest.mark.asyncio
async def test_loop_fires_on_first_response_after_first_amessages_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``on_first_response`` is invoked exactly once, right after the first
    upstream call returns successfully.
    """
    responses = iter(
        [
            _message_response(stop_reason="tool_use", content=[_tool_use("tu_1", "fetch_url", {})]),
            _message_response(stop_reason="end_turn", content=[_text_block("done")]),
        ]
    )
    fire_order: list[str] = []

    async def fake_amessages(**kwargs: Any) -> MessageResponse:
        fire_order.append("amessages")
        return next(responses)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    def _on_first() -> None:
        fire_order.append("on_first_response")

    await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
        pool=cast(Any, _FakePool(tool_names=["fetch_url"])),
        max_iterations=5,
        on_first_response=_on_first,
    )
    # Fires after the first amessages but before any tool-loop continuation.
    assert fire_order[0] == "amessages"
    assert fire_order[1] == "on_first_response"
    # Only ever fires once, even across multiple iterations.
    assert fire_order.count("on_first_response") == 1


@pytest.mark.asyncio
async def test_loop_does_not_fire_on_first_response_when_initial_call_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the first ``amessages`` call raises before returning, the callback
    must not fire — callers depend on that to know whether the attempt locked
    in (and therefore can or can't fall through to a fallback provider).
    """
    fired = False

    async def fake_amessages(**kwargs: Any) -> MessageResponse:
        raise RuntimeError("upstream 500")

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    def _on_first() -> None:
        nonlocal fired
        fired = True

    with pytest.raises(RuntimeError, match="upstream 500"):
        await anthropic_tool_loop(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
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

    async def fake_amessages(**kwargs: Any) -> MessageResponse:
        return _message_response(stop_reason="end_turn", content=[_text_block("hi")])

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    out = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
        pool=cast(Any, _FakePool(tool_names=["fetch_url"])),
        max_iterations=5,
    )
    assert isinstance(out.content[0], TextBlock)
    assert out.content[0].text == "hi"


# ---------- streaming loop ----------


async def _async_iter(*events: MessageStreamEvent) -> AsyncIterator[MessageStreamEvent]:
    for e in events:
        yield e


def _msg_start_event() -> MessageStartEvent:
    return MessageStartEvent(
        type="message_start",
        message=cast(
            Any,
            _message_response(stop_reason="end_turn", content=[], input_tokens=1, output_tokens=0),
        ),
    )


def _msg_delta_event(
    stop_reason: str,
    output_tokens: int = 1,
    *,
    iterations: list[dict[str, Any]] | None = None,
    applied_edits: list[dict[str, Any]] | None = None,
    web_search_requests: int | None = None,
) -> MessageDeltaEvent:
    return MessageDeltaEvent.model_validate(
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {
                "input_tokens": None,
                "output_tokens": output_tokens,
                "cache_creation_input_tokens": None,
                "cache_read_input_tokens": None,
                "server_tool_use": (
                    {"web_search_requests": web_search_requests, "web_fetch_requests": 0}
                    if web_search_requests is not None
                    else None
                ),
                "iterations": iterations,
            },
            "context_management": {"applied_edits": applied_edits} if applied_edits is not None else None,
        }
    )


def _msg_stop_event() -> MessageStopEvent:
    return MessageStopEvent(type="message_stop")


def _text_block_start(index: int, text: str = "") -> ContentBlockStartEvent:
    return ContentBlockStartEvent(
        type="content_block_start",
        index=index,
        content_block=cast(Any, TextBlock(type="text", text=text, citations=None)),
    )


def _text_delta(index: int, text: str) -> ContentBlockDeltaEvent:
    return ContentBlockDeltaEvent(
        type="content_block_delta",
        index=index,
        delta=cast(Any, TextDelta(type="text_delta", text=text)),
    )


def _compaction_block_start(index: int) -> ContentBlockStartEvent:
    return ContentBlockStartEvent(
        type="content_block_start",
        index=index,
        content_block=cast(Any, CompactionBlock(type="compaction", content=None)),
    )


def _compaction_delta(index: int, content: str) -> ContentBlockDeltaEvent:
    return ContentBlockDeltaEvent(
        type="content_block_delta",
        index=index,
        delta=cast(Any, CompactionDelta(type="compaction_delta", content=content)),
    )


def _content_block_stop(index: int) -> ContentBlockStopEvent:
    return ContentBlockStopEvent(type="content_block_stop", index=index)


def _tool_use_block_start(index: int, tool_id: str, name: str) -> ContentBlockStartEvent:
    return ContentBlockStartEvent(
        type="content_block_start",
        index=index,
        content_block=cast(Any, ToolUseBlock(type="tool_use", id=tool_id, name=name, input={})),
    )


def _web_search_block_start(index: int, tool_id: str, content: dict[str, Any] | None = None) -> ContentBlockStartEvent:
    return ContentBlockStartEvent(
        type="content_block_start",
        index=index,
        content_block=cast(
            Any,
            BetaServerToolUseBlock(
                type="server_tool_use", id=tool_id, name="web_search", input=content or {}, caller=None
            ),
        ),
    )


def _input_json_delta(index: int, partial: str) -> ContentBlockDeltaEvent:
    return ContentBlockDeltaEvent(
        type="content_block_delta",
        index=index,
        delta=cast(Any, InputJSONDelta(type="input_json_delta", partial_json=partial)),
    )


@pytest.mark.asyncio
async def test_stream_passes_text_events_through_and_terminates(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        return _async_iter(
            _msg_start_event(),
            _text_block_start(0),
            _text_delta(0, "hi"),
            _text_delta(0, " there"),
            _content_block_stop(0),
            _msg_delta_event("end_turn"),
            _msg_stop_event(),
        )

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    types = [
        event.type
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
            pool=cast(Any, _FakePool(tool_names=[])),
            max_iterations=3,
        )
    ]
    # All events forwarded — single-iteration path, terminal events included.
    assert types == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", ['{"u":', "[" * 100_000], ids=["cut_off", "nested"])
async def test_stream_refuses_a_tool_use_whose_input_does_not_parse(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    captured: list[list[dict[str, Any]]] = []
    iter_streams = iter(
        [
            _async_iter(
                _msg_start_event(),
                _tool_use_block_start(0, "tu_1", "fetch_url"),
                _input_json_delta(0, raw),
                _content_block_stop(0),
                _msg_delta_event("tool_use"),
                _msg_stop_event(),
            ),
            _async_iter(
                _msg_start_event(),
                _text_block_start(0),
                _text_delta(0, "done"),
                _content_block_stop(0),
                _msg_delta_event("end_turn"),
                _msg_stop_event(),
            ),
        ]
    )

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        captured.append(list(kwargs["messages"]))
        return next(iter_streams)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    logged = _capture_warnings(monkeypatch)

    pool = _FakePool(tool_names=["fetch_url"])
    async for _event in anthropic_tool_loop_stream(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
        pool=cast(Any, pool),
        max_iterations=5,
    ):
        pass

    assert pool.calls == []
    assert captured[1][-1] == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": INVALID_ARGUMENTS_ERROR}],
    }
    assert logged == [("Tool call arguments are not a JSON object; not running fetch_url", None)]


@pytest.mark.asyncio
async def test_stream_runs_owned_tool_and_continues(monkeypatch: pytest.MonkeyPatch) -> None:
    """Iteration 1 emits a tool_use block; the loop executes it server-side and
    drops the intermediate ``message_delta`` / ``message_stop``. Iteration 2 runs
    and its terminal events ARE forwarded.
    """
    iter_streams = iter(
        [
            _async_iter(
                _msg_start_event(),
                _tool_use_block_start(0, "tu_1", "fetch_url"),
                _input_json_delta(0, '{"u":'),
                _input_json_delta(0, ' "x"}'),
                _content_block_stop(0),
                _msg_delta_event("tool_use"),
                _msg_stop_event(),
            ),
            _async_iter(
                _msg_start_event(),
                _text_block_start(0),
                _text_delta(0, "done"),
                _content_block_stop(0),
                _msg_delta_event("end_turn"),
                _msg_stop_event(),
            ),
        ]
    )

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})
    events = [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
            pool=cast(Any, pool),
            max_iterations=5,
        )
    ]

    # The FULL sequence, not just the terminal events: a client accumulating this
    # stream must see one well-formed message. Asserting only the terminal events
    # is what let a duplicated ``message_start`` and a reused block index ship.
    assert [e.type for e in events] == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    # Exactly one envelope, even though the loop consumed two upstream messages.
    assert [e.type for e in events].count("message_start") == 1
    # The gateway's own tool_use block never reaches the client: it could never be
    # sent the matching tool_result, because the loop consumed it.
    assert not any(getattr(getattr(e, "content_block", None), "type", None) == "tool_use" for e in events)
    assert pool.calls == [("fetch_url", {"u": "x"})]


@pytest.mark.asyncio
async def test_stream_a_tool_call_on_the_last_round_ends_as_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        return _async_iter(
            _msg_start_event(),
            _tool_use_block_start(0, "tu_1", "fetch_url"),
            _input_json_delta(0, "{}"),
            _content_block_stop(0),
            _msg_delta_event("tool_use"),
            _msg_stop_event(),
        )

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})

    events = [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
            pool=cast(Any, pool),
            max_iterations=2,
        )
    ]

    assert pool.calls == [("fetch_url", {})]
    assert [e.type for e in events] == ["message_start", "message_delta", "message_stop"]
    assert cast(Any, events[1]).delta.stop_reason == "end_turn"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "activity_content", "is_error"),
    [
        ("fixture result", "fixture result", False),
        ("[tool error] fixture error", "fixture error", True),
    ],
)
async def test_stream_emits_live_mcp_activity_around_execution(
    monkeypatch: pytest.MonkeyPatch,
    content: str,
    activity_content: str,
    is_error: bool,
) -> None:
    """The MCP start reaches the client before execution, then a paired completion follows."""
    iter_streams = iter(
        [
            _async_iter(
                _msg_start_event(),
                _tool_use_block_start(0, "tu_internal", "fetch_url"),
                _input_json_delta(0, '{"url": "https://example.test"}'),
                _content_block_stop(0),
                _msg_delta_event("tool_use"),
                _msg_stop_event(),
            ),
            _async_iter(
                _msg_start_event(),
                _text_block_start(0),
                _text_delta(0, "done"),
                _content_block_stop(0),
                _msg_delta_event("end_turn"),
                _msg_stop_event(),
            ),
        ]
    )

    provider_calls: list[dict[str, Any]] = []

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        provider_calls.append(kwargs)
        return next(iter_streams)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    pool = _ActivityPool(
        content=content,
        activity_content=activity_content,
        is_error=is_error,
    )
    stream = anthropic_tool_loop_stream(
        completion_kwargs={
            "model": "fake",
            "messages": [{"role": "user", "content": "go"}],
        },
        pool=cast(Any, pool),
        max_iterations=5,
        emit_native_mcp=True,
    )

    assert (await anext(stream)).type == "message_start"
    activity_start = await anext(stream)
    assert activity_start.type == "content_block_start"
    use = cast(Any, activity_start).content_block
    assert use.type == "mcp_tool_use"
    assert use.id.startswith("otari_mcptoolu_")
    assert use.name == "fetch_url"
    assert use.server_name == "fixture-server"
    assert use.input == {"url": "https://example.test"}
    assert not pool.started.is_set(), "execution must not precede the client-visible start"

    assert (await anext(stream)).type == "content_block_stop"
    pending_completion = asyncio.create_task(anext(stream))
    await asyncio.wait_for(pool.started.wait(), timeout=1)
    assert not pending_completion.done(), "the completion must wait for the MCP call"
    pool.release.set()

    completion_start = await pending_completion
    assert completion_start.type == "content_block_start"
    result = cast(Any, completion_start).content_block
    assert result.type == "mcp_tool_result"
    assert result.tool_use_id == use.id
    assert result.content == activity_content
    assert result.is_error is is_error
    assert cast(Any, completion_start).index == cast(Any, activity_start).index + 1

    remaining = [event async for event in stream]
    assert [event.type for event in remaining] == [
        "content_block_stop",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert cast(Any, remaining[1]).index == cast(Any, completion_start).index + 1
    assert provider_calls[1]["messages"][-1]["content"][0]["content"] == content
    assert pool.calls == [("fetch_url", {"url": "https://example.test"})]


@pytest.mark.asyncio
async def test_stream_hides_mcp_activity_without_beta_but_still_executes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    iter_streams = iter(
        [
            _async_iter(
                _msg_start_event(),
                _tool_use_block_start(0, "tu_internal", "fetch_url"),
                _input_json_delta(0, '{"url": "https://example.test"}'),
                _content_block_stop(0),
                _msg_delta_event("tool_use"),
                _msg_stop_event(),
            ),
            _async_iter(
                _msg_start_event(),
                _text_block_start(0),
                _text_delta(0, "done"),
                _content_block_stop(0),
                _msg_delta_event("end_turn"),
                _msg_stop_event(),
            ),
        ]
    )

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    pool = _ActivityPool()
    pool.release.set()
    events = [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
            pool=cast(Any, pool),
            max_iterations=5,
        )
    ]

    starts = [cast(Any, event).content_block for event in events if event.type == "content_block_start"]
    assert [block.type for block in starts] == ["text"]
    assert pool.calls == [("fetch_url", {"url": "https://example.test"})]


@pytest.mark.asyncio
async def test_stream_mcp_exception_emits_error_without_logging_detail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    iter_streams = iter(
        [
            _async_iter(
                _msg_start_event(),
                _tool_use_block_start(0, "tu_internal", "fetch_url"),
                _input_json_delta(0, '{"secret_input": "do-not-log"}'),
                _content_block_stop(0),
                _msg_delta_event("tool_use"),
                _msg_stop_event(),
            ),
            _async_iter(
                _msg_start_event(),
                _text_block_start(0),
                _text_delta(0, "recovered"),
                _content_block_stop(0),
                _msg_delta_event("end_turn"),
                _msg_stop_event(),
            ),
        ]
    )

    provider_calls: list[dict[str, Any]] = []

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        provider_calls.append(kwargs)
        return next(iter_streams)

    class FailingActivityPool(_ActivityPool):
        async def call_tool_outcome(self, name: str, arguments: dict[str, Any]) -> MCPToolCallOutcome:
            self.calls.append((name, arguments))
            raise RuntimeError("credential-detail-do-not-log")

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    logged_warnings = _capture_warnings(monkeypatch)
    pool = FailingActivityPool()
    events = [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={
                "model": "fake",
                "messages": [{"role": "user", "content": "go"}],
            },
            pool=cast(Any, pool),
            max_iterations=5,
            emit_native_mcp=True,
        )
    ]

    result = next(
        cast(Any, event).content_block
        for event in events
        if event.type == "content_block_start"
        and getattr(cast(Any, event).content_block, "type", None) == "mcp_tool_result"
    )
    assert result.is_error is True
    assert result.content == "MCP tool execution failed"
    assert len(provider_calls) == 2
    model_result = provider_calls[1]["messages"][-1]["content"][0]
    assert model_result["content"] == "[tool error] MCP tool execution failed"
    assert "credential-detail-do-not-log" not in str(provider_calls[1]["messages"])
    assert logged_warnings == [("MCP tool execution failed: fetch_url", {"error_type": "RuntimeError"})]
    assert "credential-detail-do-not-log" not in str(logged_warnings)
    assert "do-not-log" not in str(logged_warnings)


@pytest.mark.asyncio
async def test_stream_replays_compaction_content_when_tool_loop_continues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context_management = {"edits": [{"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 50_000}}]}
    iter_streams = iter(
        [
            _async_iter(
                _msg_start_event(),
                _compaction_block_start(0),
                _compaction_delta(0, "Conversation "),
                _compaction_delta(0, "summary"),
                _content_block_stop(0),
                _tool_use_block_start(1, "tu_1", "fetch_url"),
                _input_json_delta(1, '{"u": "x"}'),
                _content_block_stop(1),
                _msg_delta_event(
                    "tool_use",
                    output_tokens=3,
                    iterations=[
                        {
                            "type": "compaction",
                            "input_tokens": 100,
                            "output_tokens": 20,
                            "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": 0,
                        }
                    ],
                    applied_edits=[
                        {
                            "type": "clear_tool_uses_20250919",
                            "cleared_input_tokens": 42,
                            "cleared_tool_uses": 2,
                        }
                    ],
                ),
                _msg_stop_event(),
            ),
            _async_iter(
                _msg_start_event(),
                _text_block_start(0),
                _text_delta(0, "done"),
                _content_block_stop(0),
                _msg_delta_event(
                    "end_turn",
                    output_tokens=5,
                    iterations=[
                        {
                            "type": "message",
                            "model": "fake",
                            "input_tokens": 10,
                            "output_tokens": 5,
                            "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": 0,
                        }
                    ],
                    applied_edits=[
                        {
                            "type": "clear_thinking_20251015",
                            "cleared_input_tokens": 21,
                            "cleared_thinking_turns": 1,
                        }
                    ],
                ),
                _msg_stop_event(),
            ),
        ]
    )
    calls: list[dict[str, Any]] = []

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        calls.append(kwargs)
        return next(iter_streams)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    events = [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={
                "model": "fake",
                "messages": [{"role": "user", "content": "go"}],
                "max_tokens": 100,
                "context_management": context_management,
                "betas": ["compact-2026-01-12"],
            },
            pool=cast(Any, _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})),
            max_iterations=5,
        )
    ]

    assistant_content = calls[1]["messages"][-2]["content"]
    assert assistant_content[0] == {"type": "compaction", "content": "Conversation summary"}
    assert assistant_content[1]["type"] == "tool_use"
    assert calls[1]["context_management"] == context_management
    assert calls[1]["betas"] == ["compact-2026-01-12"]

    final_delta = next(event for event in events if event.type == "message_delta")
    assert final_delta.usage.output_tokens == 8
    assert [iteration.type for iteration in final_delta.usage.iterations or []] == ["compaction", "message"]
    assert final_delta.context_management is not None
    assert [edit.type for edit in final_delta.context_management.applied_edits] == [
        "clear_tool_uses_20250919",
        "clear_thinking_20251015",
    ]


@pytest.mark.asyncio
async def test_stream_renumbers_blocks_across_iterations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Content-block indices are continuous across a tool-loop round trip.

    The model speaks before it calls the tool ("let me look that up"), so
    iteration 1 forwards a text block at upstream index 0 and iteration 2 opens
    its own text block, also at upstream index 0. The client sees one message, so
    the second block has to arrive as index 1; reusing 0 would make an accumulator
    overwrite the first block.
    """
    iter_streams = iter(
        [
            _async_iter(
                _msg_start_event(),
                _text_block_start(0),
                _text_delta(0, "let me look"),
                _content_block_stop(0),
                _tool_use_block_start(1, "tu_1", "fetch_url"),
                _input_json_delta(1, '{"u": "x"}'),
                _content_block_stop(1),
                _msg_delta_event("tool_use"),
                _msg_stop_event(),
            ),
            _async_iter(
                _msg_start_event(),
                _text_block_start(0),
                _text_delta(0, "done"),
                _content_block_stop(0),
                _msg_delta_event("end_turn"),
                _msg_stop_event(),
            ),
        ]
    )

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})
    events = [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
            pool=cast(Any, pool),
            max_iterations=5,
        )
    ]

    # The stream event type is a union; only the content_block_* members carry an
    # index, so read it positionally rather than narrowing 6 variants per element.
    indexed = [(e.type, getattr(e, "index")) for e in events if getattr(e, "index", None) is not None]
    assert indexed == [
        ("content_block_start", 0),
        ("content_block_delta", 0),
        ("content_block_stop", 0),
        # Iteration 2's block arrives at 1, not at its upstream index of 0.
        ("content_block_start", 1),
        ("content_block_delta", 1),
        ("content_block_stop", 1),
    ]
    assert [e.type for e in events].count("message_start") == 1
    assert pool.calls == [("fetch_url", {"u": "x"})]


def _settled_stream_usage(events: list[MessageStreamEvent]) -> CompletionUsage:
    """The usage a stream settles on, as the Messages route reads the events it sends."""
    usage = CompletionUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    for event in events:
        chunk_usage = _messages_stream_usage(event)
        if chunk_usage is not None:
            usage = merge_stream_usage(usage, chunk_usage)
    return usage


def _round_start(
    input_tokens: int, cache_read: int | None, cache_write: int, cache_write_1h: int | None = None
) -> MessageStartEvent:
    message = _message_response(stop_reason="end_turn", content=[], input_tokens=input_tokens, output_tokens=0)
    return _start_of(message, cache_read, cache_write, cache_write_1h)


def _start_of(
    message: MessageResponse, cache_read: int | None, cache_write: int, cache_write_1h: int | None
) -> MessageStartEvent:
    """A ``message_start`` for ``message``, with its round's cache figures and optional one-hour split."""
    assert message.usage is not None
    message.usage.cache_read_input_tokens = cache_read
    message.usage.cache_creation_input_tokens = cache_write
    if cache_write_1h is not None:
        message.usage.cache_creation = CacheCreation(
            ephemeral_5m_input_tokens=cache_write - cache_write_1h, ephemeral_1h_input_tokens=cache_write_1h
        )
    return MessageStartEvent(type="message_start", message=cast(Any, message))


def _delta_with_input(
    stop_reason: str,
    output_tokens: int,
    input_tokens: int,
    cache_read: int,
    cache_write: int,
    cache_write_1h: int = 0,
) -> MessageDeltaEvent:
    """A delta reporting the round's input and cache figures itself, as the Responses bridge does."""
    return MessageDeltaEvent.model_validate(
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cache_creation_input_tokens": cache_write,
                "cache_read_input_tokens": cache_read,
                "cache_creation": {
                    "ephemeral_5m_input_tokens": cache_write - cache_write_1h,
                    "ephemeral_1h_input_tokens": cache_write_1h,
                },
            },
        }
    )


async def _stream_two_fetch_rounds(
    monkeypatch: pytest.MonkeyPatch, first: Any, final_start: Any, final_delta: MessageDeltaEvent
) -> list[MessageStreamEvent]:
    """Run a fetch round and an answering round through the loop, and return what the client sees."""
    iter_streams = iter(
        [
            _async_iter(
                first,
                _tool_use_block_start(0, "tu_1", "fetch_url"),
                _input_json_delta(0, "{}"),
                _content_block_stop(0),
                _msg_delta_event("tool_use", output_tokens=15),
                _msg_stop_event(),
            ),
            _async_iter(
                final_start,
                _text_block_start(0),
                _text_delta(0, "done"),
                _content_block_stop(0),
                final_delta,
                _msg_stop_event(),
            ),
        ]
    )

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})
    events = [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
            pool=cast(Any, pool),
            max_iterations=5,
        )
    ]
    assert pool.calls == [("fetch_url", {})]
    return events


def _settled_prompt_cache(events: list[MessageStreamEvent]) -> tuple[int, int, int]:
    usage = _settled_stream_usage(events)
    return usage.prompt_tokens, cache_read_tokens_of(usage), cache_write_tokens_of(usage)


@pytest.mark.asyncio
async def test_streamed_tool_rounds_settle_every_rounds_input_and_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each round is a provider call, and settlement owes for every one of them.

    Anthropic reports a round's input and cache tokens on its ``message_start``
    and leaves them unset on the ``message_delta`` that ends it. The loop shows
    the client one envelope, so only the first round's start is forwarded and
    the later one never reaches settlement. Settlement merges the events it
    receives keeping the last non-zero figure per field, so a delta carrying
    only the later rounds would replace the first round's count rather than add
    to it.
    """
    events = await _stream_two_fetch_rounds(
        monkeypatch,
        _round_start(1_000, cache_read=100, cache_write=40),
        _round_start(2_500, cache_read=800, cache_write=10),
        _msg_delta_event("end_turn", output_tokens=25),
    )

    final_delta = next(event for event in events if event.type == "message_delta")
    assert final_delta.usage is not None
    assert final_delta.usage.output_tokens == 40
    assert _settled_prompt_cache(events) == (3_500, 900, 50)


@pytest.mark.asyncio
async def test_streamed_tool_rounds_settle_a_delta_repeating_the_start_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A round that reports the same figures on its start and its delta is owed for them once."""
    events = await _stream_two_fetch_rounds(
        monkeypatch,
        _round_start(1_000, cache_read=100, cache_write=40),
        _round_start(2_500, cache_read=800, cache_write=10),
        _delta_with_input("end_turn", output_tokens=25, input_tokens=2_500, cache_read=800, cache_write=10),
    )

    final_delta = next(event for event in events if event.type == "message_delta")
    assert final_delta.usage is not None
    assert final_delta.usage.output_tokens == 40
    assert _settled_prompt_cache(events) == (3_500, 900, 50)


@pytest.mark.asyncio
async def test_streamed_tool_round_settles_input_reported_only_on_its_delta(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Responses bridge reports a round's input on its delta and leaves the start unset.

    That figure is the round's whole count, so it is billed once, added to the
    first round's start.
    """
    events = await _stream_two_fetch_rounds(
        monkeypatch,
        _round_start(1_000, cache_read=100, cache_write=40),
        _round_start(0, cache_read=0, cache_write=0),
        _delta_with_input("end_turn", output_tokens=25, input_tokens=2_500, cache_read=800, cache_write=10),
    )

    final_delta = next(event for event in events if event.type == "message_delta")
    assert final_delta.usage is not None
    assert final_delta.usage.input_tokens == 3_500
    assert final_delta.usage.cache_read_input_tokens == 900
    assert final_delta.usage.cache_creation_input_tokens == 50
    assert _settled_prompt_cache(events) == (3_500, 900, 50)


def _settled_cache_write_1h(events: list[MessageStreamEvent]) -> int:
    return cache_write_1h_tokens_of(_settled_stream_usage(events))


def _folded_cache_write_1h(event: MessageStreamEvent) -> int:
    """The one-hour cache writes the loop folded onto a settled ``message_delta``."""
    usage = getattr(event, "usage", None)
    iterations = [part for part in getattr(usage, "iterations", None) or [] if part.type == "message"]
    if iterations:
        total = 0
        for iteration in iterations:
            cache_creation = getattr(iteration, "cache_creation", None)
            if cache_creation is not None:
                total += getattr(cache_creation, "ephemeral_1h_input_tokens", 0) or 0
        return total
    cache_creation = getattr(usage, "cache_creation", None)
    if isinstance(cache_creation, dict):
        return cache_creation.get("ephemeral_1h_input_tokens", 0) or 0
    return getattr(cache_creation, "ephemeral_1h_input_tokens", 0) or 0


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_read", [None, 0, 7])
@pytest.mark.parametrize("one_hour", [0, 5])
async def test_streamed_loop_preserves_reported_cache_reads(
    monkeypatch: pytest.MonkeyPatch, cache_read: int | None, one_hour: int
) -> None:
    events = await _stream_two_fetch_rounds(
        monkeypatch,
        _round_start(100, cache_read=None, cache_write=10, cache_write_1h=one_hour),
        _round_start(200, cache_read=cache_read, cache_write=0),
        _msg_delta_event("end_turn", output_tokens=25),
    )
    assert reported_cache_read_tokens_of(_settled_stream_usage(events)) == cache_read


@pytest.mark.asyncio
async def test_streamed_tool_rounds_settle_every_rounds_1h_cache_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A round writing one-hour cache is billed at that rate, which is dearer than five minutes.

    Anthropic breaks the round's cache writes out under its ``message_start`` usage,
    and settlement bills the one-hour slice from the figure the delta ends the stream
    on. The folded delta carried the aggregate alone, so every earlier round's
    one-hour writes settled as ordinary ones and were undercharged.
    """
    events = await _stream_two_fetch_rounds(
        monkeypatch,
        _round_start(1_000, cache_read=100, cache_write=40, cache_write_1h=30),
        _round_start(2_500, cache_read=800, cache_write=10, cache_write_1h=4),
        _msg_delta_event("end_turn", output_tokens=25),
    )

    final_delta = next(event for event in events if event.type == "message_delta")
    assert _folded_cache_write_1h(final_delta) == 34
    assert _settled_cache_write_1h(events) == 34
    assert _settled_prompt_cache(events) == (3_500, 900, 50)


@pytest.mark.asyncio
async def test_streamed_tool_round_settles_its_delta_1h_cache_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A round's one-hour slice is its delta's where that splits some off, its start's otherwise.

    The delta's figures are cumulative within the round, so it is the round's own
    count, and it replaces the start's rather than adding to it.
    """
    events = await _stream_two_fetch_rounds(
        monkeypatch,
        _round_start(1_000, cache_read=100, cache_write=40, cache_write_1h=30),
        _round_start(2_500, cache_read=800, cache_write=10),
        _delta_with_input(
            "end_turn", output_tokens=25, input_tokens=2_500, cache_read=800, cache_write=10, cache_write_1h=10
        ),
    )

    final_delta = next(event for event in events if event.type == "message_delta")
    assert _folded_cache_write_1h(final_delta) == 40
    assert _settled_cache_write_1h(events) == 40


@pytest.mark.asyncio
async def test_streamed_tool_rounds_leave_a_plain_rounds_1h_split_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rounds that report no one-hour breakdown settle as five-minute writes, as one round does."""
    events = await _stream_two_fetch_rounds(
        monkeypatch,
        _round_start(1_000, cache_read=100, cache_write=40),
        _round_start(2_500, cache_read=800, cache_write=10),
        _msg_delta_event("end_turn", output_tokens=25),
    )

    final_delta = next(event for event in events if event.type == "message_delta")
    assert getattr(final_delta, "usage", None) is not None
    assert getattr(final_delta.usage, "cache_creation", None) is None
    assert _settled_cache_write_1h(events) == 0
    assert _settled_prompt_cache(events) == (3_500, 900, 50)


async def _stream_one_round(
    monkeypatch: pytest.MonkeyPatch, start: MessageStartEvent, delta: MessageDeltaEvent
) -> list[MessageStreamEvent]:
    """Run one round that answers, so the loop settles on it, and return what the client sees."""

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        return _async_iter(
            start, _text_block_start(0), _text_delta(0, "done"), _content_block_stop(0), delta, _msg_stop_event()
        )

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    return [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
            pool=cast(Any, _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})),
            max_iterations=5,
        )
    ]


@pytest.mark.asyncio
async def test_streamed_tool_round_settles_the_delta_it_grows_past_its_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A round's delta figure is cumulative within the round and settles alone, as it does without a tool loop.

    Anthropic grows the delta past the start when the provider runs a native
    server tool mid-round, and a single round settles at the delta's figure.
    """
    events = await _stream_one_round(
        monkeypatch,
        _round_start(1_000, cache_read=100, cache_write=0),
        _delta_with_input("end_turn", output_tokens=25, input_tokens=1_800, cache_read=300, cache_write=0),
    )

    assert _settled_prompt_cache(events) == (1_800, 300, 0)


@pytest.mark.asyncio
async def test_streamed_tool_round_settles_its_latest_delta(monkeypatch: pytest.MonkeyPatch) -> None:
    """A round may send more than one ``message_delta``, each cumulative, and settles at the latest one."""
    start = _round_start(100, cache_read=0, cache_write=0)
    first = _delta_with_input("end_turn", output_tokens=10, input_tokens=120, cache_read=0, cache_write=0)
    last = _delta_with_input("end_turn", output_tokens=25, input_tokens=180, cache_read=30, cache_write=0)

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        return _async_iter(
            start, _text_block_start(0), _text_delta(0, "done"), _content_block_stop(0), first, last, _msg_stop_event()
        )

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    events = [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
            pool=cast(Any, _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})),
            max_iterations=5,
        )
    ]

    assert _settled_prompt_cache(events) == (180, 30, 0)
    assert _settled_stream_usage(events).completion_tokens == 25


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_read", [0, 30])
async def test_streamed_tool_round_keeps_a_figure_its_latest_delta_leaves_out(
    monkeypatch: pytest.MonkeyPatch, cache_read: int
) -> None:
    """A later delta that omits a figure keeps what an earlier delta of the round reported."""
    start = _round_start(100, cache_read=None, cache_write=0)
    first = _delta_with_input("end_turn", output_tokens=10, input_tokens=180, cache_read=cache_read, cache_write=0)
    last = _msg_delta_event("end_turn", output_tokens=25)

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        return _async_iter(
            start, _text_block_start(0), _text_delta(0, "done"), _content_block_stop(0), first, last, _msg_stop_event()
        )

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    events = [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
            pool=cast(Any, _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})),
            max_iterations=5,
        )
    ]

    assert _settled_prompt_cache(events) == (180, cache_read, 0)
    assert reported_cache_read_tokens_of(_settled_stream_usage(events)) == cache_read
    assert _settled_stream_usage(events).completion_tokens == 25


@pytest.mark.asyncio
async def test_streamed_tool_rounds_settle_a_hidden_rounds_latest_delta_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """A hidden round's deltas are cumulative, so its output counts once, at its latest delta."""
    iter_streams = iter(
        [
            _async_iter(
                _round_start(100, cache_read=0, cache_write=0),
                _tool_use_block_start(0, "tu_1", "fetch_url"),
                _input_json_delta(0, "{}"),
                _content_block_stop(0),
                _msg_delta_event("tool_use", output_tokens=10),
                _msg_delta_event("tool_use", output_tokens=15),
                _msg_stop_event(),
            ),
            _async_iter(
                _round_start(200, cache_read=0, cache_write=0),
                _text_block_start(0),
                _text_delta(0, "done"),
                _content_block_stop(0),
                _msg_delta_event("end_turn", output_tokens=25),
                _msg_stop_event(),
            ),
        ]
    )

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    events = [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
            pool=cast(Any, _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})),
            max_iterations=5,
        )
    ]

    assert _settled_stream_usage(events).completion_tokens == 40
    assert _settled_prompt_cache(events)[0] == 300


@pytest.mark.asyncio
async def test_streamed_tool_rounds_settle_the_sum_of_each_rounds_delta(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each round settles at its own delta figure where it reports one, and the rounds add up."""
    events = await _stream_two_fetch_rounds(
        monkeypatch,
        _round_start(1_000, cache_read=100, cache_write=0),
        _round_start(1_000, cache_read=100, cache_write=0),
        _delta_with_input("end_turn", output_tokens=25, input_tokens=1_800, cache_read=300, cache_write=0),
    )

    final_delta = next(event for event in events if event.type == "message_delta")
    assert final_delta.usage is not None
    assert final_delta.usage.input_tokens == 2_800
    assert final_delta.usage.cache_read_input_tokens == 400
    assert _settled_prompt_cache(events) == (2_800, 400, 0)


@pytest.mark.asyncio
async def test_streamed_tool_round_settles_a_delta_repeating_its_start_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A round whose delta repeats its start figure settles that figure once, not twice."""
    events = await _stream_one_round(
        monkeypatch,
        _round_start(1_000, cache_read=100, cache_write=40),
        _delta_with_input("end_turn", output_tokens=25, input_tokens=1_000, cache_read=100, cache_write=40),
    )

    assert _settled_prompt_cache(events) == (1_000, 100, 40)


@pytest.mark.asyncio
async def test_streamed_tool_round_settles_an_unbroken_start_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A round whose delta leaves its input unset settles at the start's figure, once."""
    events = await _stream_one_round(
        monkeypatch,
        _round_start(1_000, cache_read=100, cache_write=40),
        _msg_delta_event("end_turn", output_tokens=25),
    )

    assert _settled_prompt_cache(events) == (1_000, 100, 40)


@pytest.mark.asyncio
async def test_streamed_one_round_bridge_stream_settles_its_delta_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Responses bridge reports a single round's input on its delta with no start figure, and it settles as-is."""
    events = await _stream_one_round(
        monkeypatch,
        _round_start(0, cache_read=0, cache_write=0),
        _delta_with_input("end_turn", output_tokens=25, input_tokens=1_800, cache_read=300, cache_write=0),
    )

    assert _settled_prompt_cache(events) == (1_800, 300, 0)


@pytest.mark.asyncio
async def test_streamed_tool_round_settles_the_deltas_1h_split_of_a_start_without_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A round whose start aggregates its cache writes and whose delta splits off one-hour ones settles that split."""
    events = await _stream_one_round(
        monkeypatch,
        _round_start(1_000, cache_read=100, cache_write=40),
        _delta_with_input(
            "end_turn", output_tokens=25, input_tokens=1_000, cache_read=100, cache_write=40, cache_write_1h=10
        ),
    )

    final_delta = next(event for event in events if event.type == "message_delta")
    assert _folded_cache_write_1h(final_delta) == 10
    assert _settled_cache_write_1h(events) == 10
    assert _settled_prompt_cache(events) == (1_000, 100, 40)


@pytest.mark.asyncio
async def test_streamed_tool_round_settles_its_searches_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A round that reports the same searches on its start and its delta is charged for them once."""
    start_message = _message_response(
        stop_reason="end_turn", content=[], input_tokens=1_000, output_tokens=0, web_search_requests=1
    )
    events = await _stream_one_round(
        monkeypatch,
        _start_of(start_message, cache_read=100, cache_write=0, cache_write_1h=None),
        _msg_delta_event("end_turn", output_tokens=25, web_search_requests=1),
    )

    final_delta = next(event for event in events if event.type == "message_delta")
    assert final_delta.usage is not None
    assert final_delta.usage.server_tool_use is not None
    assert final_delta.usage.server_tool_use.web_search_requests == 1


@pytest.mark.asyncio
async def test_streamed_tool_round_settles_the_searches_only_its_start_reports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A round whose delta counts no searches is still owed the ones its start counted."""
    start_message = _message_response(
        stop_reason="end_turn", content=[], input_tokens=1_000, output_tokens=0, web_search_requests=2
    )
    events = await _stream_one_round(
        monkeypatch,
        _start_of(start_message, cache_read=100, cache_write=0, cache_write_1h=None),
        _msg_delta_event("end_turn", output_tokens=25),
    )

    final_delta = next(event for event in events if event.type == "message_delta")
    assert final_delta.usage is not None
    assert final_delta.usage.server_tool_use is not None
    assert final_delta.usage.server_tool_use.web_search_requests == 2


@pytest.mark.asyncio
async def test_streamed_tool_round_settles_its_iterations_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A round that reports the same iteration on its start and its delta is counted once."""
    iteration = {
        "type": "message",
        "model": "fake",
        "input_tokens": 1_000,
        "output_tokens": 25,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }
    start_message = _message_response(
        stop_reason="end_turn", content=[], input_tokens=1_000, output_tokens=0, iterations=[iteration]
    )
    events = await _stream_one_round(
        monkeypatch,
        _start_of(start_message, cache_read=0, cache_write=0, cache_write_1h=None),
        _msg_delta_event("end_turn", output_tokens=25, iterations=[iteration]),
    )

    final_delta = next(event for event in events if event.type == "message_delta")
    assert final_delta.usage is not None
    assert final_delta.usage.iterations is not None
    assert len(final_delta.usage.iterations) == 1


def _settled_figures(events: list[MessageStreamEvent]) -> tuple[int, int, int]:
    usage = _settled_stream_usage(events)
    return usage.prompt_tokens, usage.completion_tokens, cache_write_tokens_of(usage)


def _settled_all(events: list[MessageStreamEvent]) -> tuple[int, int, int, int, int]:
    usage = _settled_stream_usage(events)
    return (
        usage.prompt_tokens,
        usage.completion_tokens,
        cache_read_tokens_of(usage),
        cache_write_tokens_of(usage),
        cache_write_1h_tokens_of(usage),
    )


def _iteration(input_tokens: int, output_tokens: int, cache_read: int = 0, cache_write: int = 0) -> dict[str, Any]:
    return {
        "type": "message",
        "model": "fake",
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_creation_input_tokens": cache_write,
        "cache_read_input_tokens": cache_read,
        "cache_creation": {"ephemeral_5m_input_tokens": cache_write, "ephemeral_1h_input_tokens": 0},
    }


def _tool_use_round(start: MessageStartEvent, delta: MessageDeltaEvent) -> AsyncIterator[MessageStreamEvent]:
    """A round that calls the gateway's fetch, from its start through its terminal events."""
    return _async_iter(
        start,
        _tool_use_block_start(0, "tu", "fetch_url"),
        _input_json_delta(0, "{}"),
        _content_block_stop(0),
        delta,
        _msg_stop_event(),
    )


def _answer_round(start: MessageStartEvent, delta: MessageDeltaEvent) -> AsyncIterator[MessageStreamEvent]:
    """A round that answers, from its start through its terminal events."""
    return _async_iter(
        start, _text_block_start(0), _text_delta(0, "done"), _content_block_stop(0), delta, _msg_stop_event()
    )


async def _stream_rounds(
    monkeypatch: pytest.MonkeyPatch, *rounds: AsyncIterator[MessageStreamEvent]
) -> list[MessageStreamEvent]:
    """Run ``rounds`` through the loop, calling the gateway's fetch by default, and return what the client sees."""
    streams = iter(rounds)

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        return next(streams)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})
    return [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
            pool=cast(Any, pool),
            max_iterations=5,
        )
    ]


async def _stream_answering_after_one_fetch_round(
    monkeypatch: pytest.MonkeyPatch, start: MessageStartEvent, delta: MessageDeltaEvent
) -> list[MessageStreamEvent]:
    """A fetch round whose delta carries no input, and an answering round that does."""
    return await _stream_two_fetch_rounds(monkeypatch, start, _round_start(0, cache_read=0, cache_write=0), delta)


@pytest.mark.asyncio
async def test_streamed_tool_rounds_settle_their_cache_writes_with_real_iterations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A round of a loop that sends real iterations settles at what the rounds spent, not more.

    Settlement prices a usage's iterations in place of its totals, so a total
    carried as an extra iteration beside the real ones is billed twice over.
    """
    events = await _stream_one_round(
        monkeypatch,
        _round_start(1_000, cache_read=0, cache_write=200),
        _msg_delta_event("end_turn", output_tokens=25, iterations=[_iteration(1_000, 25, cache_write=200)]),
    )

    assert _settled_figures(events) == (1_000, 25, 200)


@pytest.mark.asyncio
async def test_streamed_tool_rounds_settle_each_cache_writing_rounds_own_iterations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two rounds that each write 200 and each send their own iteration settle at 400 cache writes."""
    events = await _stream_rounds(
        monkeypatch,
        _tool_use_round(
            _round_start(1_000, cache_read=0, cache_write=200),
            _msg_delta_event("tool_use", output_tokens=15, iterations=[_iteration(1_000, 15, cache_write=200)]),
        ),
        _answer_round(
            _round_start(1_000, cache_read=0, cache_write=200),
            _msg_delta_event("end_turn", output_tokens=25, iterations=[_iteration(1_000, 25, cache_write=200)]),
        ),
    )

    assert _settled_all(events) == (2_000, 40, 0, 400, 0)


@pytest.mark.asyncio
async def test_streamed_tool_round_settles_real_iterations_without_cache_as_one_round(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One round that sends real iterations and writes no cache settles wherever it reports its figures."""
    events = await _stream_one_round(
        monkeypatch,
        _round_start(1_000, cache_read=0, cache_write=0),
        _msg_delta_event("end_turn", output_tokens=25, iterations=[_iteration(1_000, 25)]),
    )

    assert _settled_figures(events) == (1_000, 25, 0)


@pytest.mark.asyncio
async def test_streamed_tool_rounds_settle_every_round_when_only_the_last_sends_iterations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every round is owed for, whether or not it sent iterations: the list holds each round's contribution."""
    events = await _stream_answering_after_one_fetch_round(
        monkeypatch,
        _round_start(1_000, cache_read=0, cache_write=0),
        _msg_delta_event("end_turn", output_tokens=25, iterations=[_iteration(1_000, 25)]),
    )

    assert _settled_figures(events) == (2_000, 40, 0)


@pytest.mark.asyncio
async def test_streamed_tool_rounds_settle_every_rounds_own_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two rounds of 15 and 25 output settle at 40, each entry at its own round's output rather than the sum."""
    events = await _stream_rounds(
        monkeypatch,
        _tool_use_round(
            _round_start(1_000, cache_read=100, cache_write=40), _msg_delta_event("tool_use", output_tokens=15)
        ),
        _answer_round(
            _round_start(2_500, cache_read=800, cache_write=10), _msg_delta_event("end_turn", output_tokens=25)
        ),
    )

    assert _settled_all(events) == (3_500, 40, 900, 50, 0)


@pytest.mark.asyncio
async def test_streamed_tool_rounds_settle_three_rounds_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rounds of 15, 7 and 25 output settle at 47, not the sum of the rounds before the last."""
    events = await _stream_rounds(
        monkeypatch,
        _tool_use_round(
            _round_start(1_000, cache_read=100, cache_write=40), _msg_delta_event("tool_use", output_tokens=15)
        ),
        _tool_use_round(
            _round_start(2_000, cache_read=300, cache_write=20), _msg_delta_event("tool_use", output_tokens=7)
        ),
        _answer_round(
            _round_start(2_500, cache_read=800, cache_write=10), _msg_delta_event("end_turn", output_tokens=25)
        ),
    )

    assert _settled_all(events) == (5_500, 47, 1_200, 70, 0)


@pytest.mark.asyncio
async def test_streamed_tool_rounds_settle_a_last_round_that_sent_no_iterations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An earlier round's iterations do not overwrite the last round's share, which is owed in full."""
    events = await _stream_rounds(
        monkeypatch,
        _tool_use_round(
            _round_start(1_000, cache_read=100, cache_write=40),
            _msg_delta_event("tool_use", output_tokens=15, iterations=[_iteration(1_000, 15, 100, 40)]),
        ),
        _answer_round(
            _round_start(2_500, cache_read=800, cache_write=10), _msg_delta_event("end_turn", output_tokens=25)
        ),
    )

    assert _settled_all(events) == (3_500, 40, 900, 50, 0)


@pytest.mark.asyncio
async def test_streamed_tool_rounds_settle_a_compaction_round_beside_a_plain_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A first round whose iterations include a compaction is owed for both, and the plain round after it too."""
    compaction = {
        "type": "compaction",
        "input_tokens": 5_000,
        "output_tokens": 300,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }
    events = await _stream_rounds(
        monkeypatch,
        _tool_use_round(
            _round_start(1_000, cache_read=0, cache_write=0),
            _msg_delta_event("tool_use", output_tokens=15, iterations=[compaction, _iteration(1_000, 15)]),
        ),
        _answer_round(_round_start(2_500, cache_read=0, cache_write=0), _msg_delta_event("end_turn", output_tokens=25)),
    )

    settled = _settled_all(events)
    assert settled[:2] == (8_500, 340)


@pytest.mark.asyncio
async def test_streamed_tool_rounds_settle_the_output_of_a_failed_loops_answered_rounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A loop that fails after two answered rounds bills their own outputs, 22, not the earlier round alone."""
    answered: AnsweredRounds | None = None

    async def upstream_fails() -> AsyncIterator[MessageStreamEvent]:
        raise RuntimeError("upstream died")
        yield  # pragma: no cover

    streams = iter(
        [
            _tool_use_round(
                _round_start(1_000, cache_read=0, cache_write=0), _msg_delta_event("tool_use", output_tokens=15)
            ),
            _tool_use_round(
                _round_start(2_000, cache_read=0, cache_write=0), _msg_delta_event("tool_use", output_tokens=7)
            ),
            upstream_fails(),
        ]
    )

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        return next(streams)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})
    try:
        async for _ in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
            pool=cast(Any, pool),
            max_iterations=5,
        ):
            pass
    except RuntimeError as exc:
        answered = AnsweredRounds.of(exc)

    assert answered is not None
    settled = next(usage for usage in (_messages_stream_usage(event) for event in reversed(answered.events)) if usage)
    assert settled.completion_tokens == 22


def _settled_without_loop(start: MessageStartEvent, delta: MessageDeltaEvent) -> CompletionUsage:
    """The usage one round settles on with nothing rewriting it between the provider and the route."""
    usage = CompletionUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    start_usage = _messages_stream_usage(start)
    if start_usage is not None:
        usage = merge_stream_usage(usage, start_usage)
    delta_usage = _messages_stream_usage(delta)
    assert delta_usage is not None
    return merge_stream_usage(usage, delta_usage)


@pytest.mark.asyncio
async def test_streamed_one_round_stream_settles_exactly_as_without_a_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """A single round that sends no iterations settles byte-identically with and without the loop."""
    start = _round_start(1_000, cache_read=100, cache_write=40)
    delta = _msg_delta_event("end_turn", output_tokens=25)
    events = await _stream_one_round(monkeypatch, start, delta)

    # The route's own reading of the round, with no loop between it and the provider.
    expected = _settled_without_loop(start, delta)

    # Every figure settlement prices, which a stream with no iterations leaves the loop untouched.
    billed = ("prompt_tokens", "completion_tokens", "cache_read_tokens", "cache_write_tokens", "cache_write_1h_tokens")
    settled = _settled_stream_usage(events)
    assert {field: getattr(settled, field) for field in billed} == {field: getattr(expected, field) for field in billed}
    # And the delta carries no iteration it did not receive, which settlement would price instead.
    final_delta = next(event for event in events if event.type == "message_delta")
    assert getattr(final_delta.usage, "iterations", None) is None


@pytest.mark.asyncio
async def test_stream_forwards_terminal_when_model_emits_foreign_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    """When the model asks for a foreign tool, the loop terminates and the
    terminal events MUST reach the client so it knows to dispatch.
    """
    iter_streams = iter(
        [
            _async_iter(
                _msg_start_event(),
                _tool_use_block_start(0, "tu", "user_tool"),
                _content_block_stop(0),
                _msg_delta_event("tool_use"),
                _msg_stop_event(),
            ),
        ]
    )

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    pool = _FakePool(tool_names=["fetch_url"])  # doesn't own user_tool
    terminal_types = [
        event.type
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
            pool=cast(Any, pool),
            max_iterations=5,
        )
        if event.type in {"message_delta", "message_stop"}
    ]
    assert terminal_types == ["message_delta", "message_stop"]
    assert pool.calls == []


@pytest.mark.asyncio
async def test_stream_input_json_delta_accumulates_across_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """The streaming loop must concatenate partial_json across multiple
    input_json_delta events before parsing the tool input.
    """
    iter_streams = iter(
        [
            _async_iter(
                _msg_start_event(),
                _tool_use_block_start(0, "tu_1", "fetch_url"),
                _input_json_delta(0, '{"u":'),
                _input_json_delta(0, ' "x",'),
                _input_json_delta(0, ' "n": 3}'),
                _content_block_stop(0),
                _msg_delta_event("tool_use"),
                _msg_stop_event(),
            ),
            _async_iter(
                _msg_start_event(),
                _text_block_start(0),
                _text_delta(0, "done"),
                _content_block_stop(0),
                _msg_delta_event("end_turn"),
                _msg_stop_event(),
            ),
        ]
    )

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})
    async for _event in anthropic_tool_loop_stream(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
        pool=cast(Any, pool),
        max_iterations=5,
    ):
        pass
    assert pool.calls == [("fetch_url", {"u": "x", "n": 3})]


@pytest.mark.asyncio
async def test_stream_replays_a_server_tool_input_that_arrived_as_json_deltas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A provider server tool's input is streamed as deltas, and the next round must see the object they built."""
    iter_streams = iter(
        [
            _async_iter(
                _msg_start_event(),
                _web_search_block_start(0, "srvtoolu_1"),
                _input_json_delta(0, '{"query": '),
                _input_json_delta(0, '"otari"}'),
                _content_block_stop(0),
                _tool_use_block_start(1, "tu_1", "fetch_url"),
                _input_json_delta(1, "{}"),
                _content_block_stop(1),
                _msg_delta_event("tool_use", output_tokens=5),
                _msg_stop_event(),
            ),
            _async_iter(
                _msg_start_event(),
                _text_block_start(0),
                _text_delta(0, "done"),
                _content_block_stop(0),
                _msg_delta_event("end_turn", output_tokens=3),
                _msg_stop_event(),
            ),
        ]
    )
    captured_messages: list[list[dict[str, Any]]] = []

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        captured_messages.append(list(kwargs["messages"]))
        return next(iter_streams)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    events = [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
            pool=cast(Any, _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})),
            max_iterations=5,
        )
    ]

    assert events
    assistant = captured_messages[1][1]
    assert assistant["role"] == "assistant"
    replayed = next(block for block in assistant["content"] if block.get("type") == "server_tool_use")
    assert replayed["input"] == {"query": "otari"}


@pytest.mark.asyncio
async def test_stream_replays_a_server_tool_input_carried_on_its_start_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A server tool with no input deltas keeps the input object its start block carried."""
    iter_streams = iter(
        [
            _async_iter(
                _msg_start_event(),
                _web_search_block_start(0, "srvtoolu_1", content={"query": "otari"}),
                _content_block_stop(0),
                _tool_use_block_start(1, "tu_1", "fetch_url"),
                _input_json_delta(1, "{}"),
                _content_block_stop(1),
                _msg_delta_event("tool_use", output_tokens=5),
                _msg_stop_event(),
            ),
            _async_iter(
                _msg_start_event(),
                _text_block_start(0),
                _text_delta(0, "done"),
                _content_block_stop(0),
                _msg_delta_event("end_turn", output_tokens=3),
                _msg_stop_event(),
            ),
        ]
    )
    captured_messages: list[list[dict[str, Any]]] = []

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        captured_messages.append(list(kwargs["messages"]))
        return next(iter_streams)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    events = [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
            pool=cast(Any, _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})),
            max_iterations=5,
        )
    ]

    assert events
    assistant = captured_messages[1][1]
    assert assistant["role"] == "assistant"
    replayed = next(block for block in assistant["content"] if block.get("type") == "server_tool_use")
    assert replayed["input"] == {"query": "otari"}


@pytest.mark.asyncio
async def test_stream_mixed_batch_hides_and_still_runs_the_gateway_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mixed batch shows only the caller's tool, and still runs the gateway's.

    The loop exits so the caller can dispatch its own tool. The gateway's ordinary
    tool block is withheld, but the client receives the server-owned MCP activity
    pair while Otari executes it.
    """
    iter_streams = iter(
        [
            _async_iter(
                _msg_start_event(),
                _tool_use_block_start(0, "tu_owned", "fetch_url"),
                _input_json_delta(0, '{"u": "x"}'),
                _content_block_stop(0),
                _tool_use_block_start(1, "tu_foreign", "user_tool"),
                _input_json_delta(1, "{}"),
                _content_block_stop(1),
                _msg_delta_event("tool_use"),
                _msg_stop_event(),
            ),
        ]
    )

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    pool = _ActivityPool(content="ok")
    pool.release.set()
    events = [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={
                "model": "fake",
                "messages": [{"role": "user", "content": "go"}],
                "max_tokens": 100,
            },
            pool=cast(Any, pool),
            max_iterations=5,
            emit_native_mcp=True,
        )
    ]

    shown = [
        getattr(getattr(e, "content_block", None), "name", None)
        for e in events
        if getattr(getattr(e, "content_block", None), "type", None) == "tool_use"
    ]
    assert shown == ["user_tool"]
    # Renumbered so the caller's block is index 0, with no hole where the hidden
    # raw call was. Server-owned MCP activity follows at indices 1 and 2.
    starts = [getattr(e, "index") for e in events if e.type == "content_block_start"]
    assert starts == [0, 1, 2]
    activity_types = [
        getattr(getattr(e, "content_block", None), "type", None) for e in events if e.type == "content_block_start"
    ]
    assert activity_types == ["tool_use", "mcp_tool_use", "mcp_tool_result"]
    assert pool.calls == [("fetch_url", {"u": "x"})]


# ---------- native web-search blocks ----------
#
# A caller that declared web search in Anthropic's native vocabulary gets
# ``server_tool_use`` / ``web_search_tool_result`` blocks describing the searches
# the gateway ran, so a citations panel has something to render. Every other
# caller keeps the historical behavior (the gateway's calls stay invisible).


def _hit(url: str, title: str, published: datetime | None = None) -> SearchHit:
    return SearchHit(url=url, title=title, published=published, raw={})


class _FakeSearchPool(_FakePool):
    """A pool that owns ``web_search`` and exposes structured hits like the real backend."""

    def __init__(
        self,
        *,
        results: list[SearchHit] | None = None,
        fail: bool = False,
        error: bool = False,
    ) -> None:
        super().__init__(tool_names=["web_search"], results={"web_search": "[1] Result\nhttps://a"})
        self._structured = results if results is not None else [_hit("https://a", "A")]
        self._fail = fail
        self._error = error
        self._taken = False

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        if self._fail:
            self.calls.append((name, arguments))
            raise RuntimeError("backend down")
        if self._error:
            self.calls.append((name, arguments))
            return "[tool error] empty query"
        return await super().call_tool(name, arguments)

    def take_last_hits(self) -> list[SearchHit]:
        self._taken = True
        return list(self._structured)


def _search_use(block_id: str = "tu_1", query: str = "python release") -> ToolUseBlock:
    return _tool_use(block_id, "web_search", {"query": query})


def _two_round_responses(query: str = "python release") -> list[MessageResponse]:
    return [
        _message_response(stop_reason="tool_use", content=[_search_use(query=query)]),
        _message_response(stop_reason="end_turn", content=[_text_block("Python 3.14.")]),
    ]


def _fake_amessages_for(responses: list[MessageResponse]) -> Any:
    it = iter(responses)

    async def fake_amessages(**kwargs: Any) -> MessageResponse:
        return next(it)

    return fake_amessages


@pytest.mark.asyncio
async def test_native_blocks_prepended_to_final_content(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(messages_loop_module, "amessages", _fake_amessages_for(_two_round_responses()))
    pool = _FakeSearchPool(results=[_hit("https://python.org", "Python", published=datetime(2026, 1, 2, tzinfo=UTC))])

    result = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
        pool=cast(Any, pool),
        max_iterations=5,
        native_tools=frozenset({WEB_SEARCH_TOOL_NAME}),
    )

    # The pair comes before the model's answer, because the search happened first.
    assert [b.type for b in result.content] == ["server_tool_use", "web_search_tool_result", "text"]
    server_use, tool_result, _text = (cast(Any, block) for block in result.content)
    assert server_use.name == "web_search"
    assert server_use.input == {"query": "python release"}
    # The result block is paired to its server_tool_use by id, as a client expects.
    assert tool_result.tool_use_id == server_use.id
    # Reserved prefix: this is what tells an echoed pair from a provider's own.
    assert server_use.id.startswith(SERVER_TOOL_USE_ID_PREFIX)
    citation = tool_result.content[0]
    assert citation.url == "https://python.org"
    assert citation.title == "Python"
    assert citation.page_age == "2026-01-02"
    # Empty rather than forged: only Anthropic can sign this blob.
    assert citation.encrypted_content == ""


@pytest.mark.asyncio
async def test_nonstream_native_search_results_respect_the_result_byte_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(messages_loop_module, "amessages", _fake_amessages_for(_two_round_responses()))
    oversized_title = "line\n" * WEB_RETRIEVAL_RESULT_MAX_BYTES
    pool = _FakeSearchPool(results=[_hit("https://python.org", oversized_title)])

    result = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
        pool=cast(Any, pool),
        max_iterations=5,
        native_tools=frozenset({WEB_SEARCH_TOOL_NAME}),
    )

    tool_result = cast(Any, result.content[1])
    assert len(tool_result.model_dump_json(exclude_none=True).encode("utf-8")) <= WEB_RETRIEVAL_RESULT_MAX_BYTES
    assert tool_result.content[0].title.endswith("…")


@pytest.mark.asyncio
async def test_no_native_blocks_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """The historical shape: the gateway's search is invisible in the response."""
    monkeypatch.setattr(messages_loop_module, "amessages", _fake_amessages_for(_two_round_responses()))
    pool = _FakeSearchPool()

    result = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
        pool=cast(Any, pool),
        max_iterations=5,
    )

    assert [b.type for b in result.content] == ["text"]


@pytest.mark.asyncio
async def test_failed_search_contributes_no_native_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """A search that never returned results has nothing to cite."""
    monkeypatch.setattr(messages_loop_module, "amessages", _fake_amessages_for(_two_round_responses()))
    pool = _FakeSearchPool(fail=True)

    result = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
        pool=cast(Any, pool),
        max_iterations=5,
        native_tools=frozenset({WEB_SEARCH_TOOL_NAME}),
    )

    assert [b.type for b in result.content] == ["text"]


@pytest.mark.asyncio
async def test_tool_error_search_contributes_no_native_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sentinel tool error must not be represented as a completed search."""
    monkeypatch.setattr(messages_loop_module, "amessages", _fake_amessages_for(_two_round_responses()))
    pool = _FakeSearchPool(error=True)

    result = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
        pool=cast(Any, pool),
        max_iterations=5,
        native_tools=frozenset({WEB_SEARCH_TOOL_NAME}),
    )

    assert [b.type for b in result.content] == ["text"]
    assert not pool._taken


@pytest.mark.asyncio
async def test_hits_without_a_url_are_dropped_from_citations(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(messages_loop_module, "amessages", _fake_amessages_for(_two_round_responses()))
    pool = _FakeSearchPool(results=[_hit("", "no url"), _hit("https://ok", "ok")])

    result = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
        pool=cast(Any, pool),
        max_iterations=5,
        native_tools=frozenset({WEB_SEARCH_TOOL_NAME}),
    )

    citations = cast(Any, result.content[1]).content
    assert [c.url for c in citations] == ["https://ok"]


@pytest.mark.asyncio
async def test_non_web_search_tool_gets_no_native_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """An MCP or sandbox call has no Anthropic block that would be honest to emit."""
    responses = [
        _message_response(stop_reason="tool_use", content=[_tool_use("tu_1", "fetch_url", {"u": "x"})]),
        _message_response(stop_reason="end_turn", content=[_text_block("done")]),
    ]
    monkeypatch.setattr(messages_loop_module, "amessages", _fake_amessages_for(responses))
    pool = _FakePool(tool_names=["fetch_url"])

    result = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
        pool=cast(Any, pool),
        max_iterations=5,
        native_tools=frozenset({WEB_SEARCH_TOOL_NAME}),
    )

    assert [b.type for b in result.content] == ["text"]


@pytest.mark.asyncio
async def test_native_blocks_for_each_of_several_searches(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = [
        _message_response(stop_reason="tool_use", content=[_search_use("tu_1", "first")]),
        _message_response(stop_reason="tool_use", content=[_search_use("tu_2", "second")]),
        _message_response(stop_reason="end_turn", content=[_text_block("both")]),
    ]
    monkeypatch.setattr(messages_loop_module, "amessages", _fake_amessages_for(responses))

    result = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
        pool=cast(Any, _FakeSearchPool()),
        max_iterations=5,
        native_tools=frozenset({WEB_SEARCH_TOOL_NAME}),
    )

    assert [b.type for b in result.content] == [
        "server_tool_use",
        "web_search_tool_result",
        "server_tool_use",
        "web_search_tool_result",
        "text",
    ]
    assert [b.input["query"] for b in result.content if b.type == "server_tool_use"] == ["first", "second"]
    # Each pair is independently addressable.
    ids = [b.id for b in result.content if b.type == "server_tool_use"]
    assert len(set(ids)) == 2


@pytest.mark.asyncio
async def test_native_max_uses_refuses_a_search_past_the_cap_with_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two searches in one round with one left: the second is answered in Anthropic's vocabulary."""
    responses = [
        _message_response(
            stop_reason="tool_use", content=[_search_use("tu_1", "first"), _search_use("tu_2", "second")]
        ),
        _message_response(stop_reason="end_turn", content=[_text_block("done")]),
    ]
    calls: list[list[dict[str, Any]]] = []

    async def fake_amessages(**kwargs: Any) -> MessageResponse:
        calls.append(kwargs["messages"])
        return responses.pop(0)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    pool = _FakeSearchPool()

    result = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
        pool=cast(Any, pool),
        max_iterations=5,
        native_tools=frozenset({WEB_SEARCH_TOOL_NAME}),
        use_budget=_use_budget(1),
    )

    assert pool.calls == [("web_search", {"query": "first"})]
    assert [block.type for block in result.content] == [
        "server_tool_use",
        "web_search_tool_result",
        "server_tool_use",
        "web_search_tool_result",
        "text",
    ]
    error_result = cast(Any, result.content[3])
    error_content = cast(Any, error_result.content)
    assert error_content.type == "web_search_tool_result_error"
    assert error_content.error_code == "max_uses_exceeded"
    # The round after the cap is the last, so its note follows the tool results.
    blocked_tool_result = calls[1][-2]["content"][1]
    assert blocked_tool_result["content"] == "[tool error] max_uses_exceeded"


@pytest.mark.asyncio
async def test_stream_native_max_uses_refuses_a_search_past_the_cap_with_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    streams = iter(
        [
            _async_iter(
                _msg_start_event(),
                _tool_use_block_start(0, "tu_1", "web_search"),
                _input_json_delta(0, '{"query": "first"}'),
                _content_block_stop(0),
                _tool_use_block_start(1, "tu_2", "web_search"),
                _input_json_delta(1, '{"query": "second"}'),
                _content_block_stop(1),
                _msg_delta_event("tool_use"),
                _msg_stop_event(),
            ),
            _async_iter(
                _msg_start_event(),
                _text_block_start(0),
                _text_delta(0, "done"),
                _content_block_stop(0),
                _msg_delta_event("end_turn"),
                _msg_stop_event(),
            ),
        ]
    )

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        return next(streams)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    pool = _FakeSearchPool()
    events = [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
            pool=cast(Any, pool),
            max_iterations=5,
            native_tools=frozenset({WEB_SEARCH_TOOL_NAME}),
            use_budget=_use_budget(1),
        )
    ]

    assert pool.calls == [("web_search", {"query": "first"})]
    native_starts = [event.content_block for event in events if event.type == "content_block_start"]
    assert [block.type for block in native_starts[:4]] == [
        "server_tool_use",
        "web_search_tool_result",
        "server_tool_use",
        "web_search_tool_result",
    ]
    error_content = cast(Any, native_starts[3]).content
    assert error_content.type == "web_search_tool_result_error"
    assert error_content.error_code == "max_uses_exceeded"


@pytest.mark.asyncio
async def test_stream_native_search_whose_input_is_cut_off_reports_invalid_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    streams = iter(
        [
            _async_iter(
                _msg_start_event(),
                _tool_use_block_start(0, "tu_1", "web_search"),
                _input_json_delta(0, '{"query": "fir'),
                _content_block_stop(0),
                _msg_delta_event("tool_use"),
                _msg_stop_event(),
            ),
            _async_iter(
                _msg_start_event(),
                _tool_use_block_start(0, "tu_2", "web_search"),
                _input_json_delta(0, '{"query": "first"}'),
                _content_block_stop(0),
                _msg_delta_event("tool_use"),
                _msg_stop_event(),
            ),
            _async_iter(
                _msg_start_event(),
                _text_block_start(0),
                _text_delta(0, "done"),
                _content_block_stop(0),
                _msg_delta_event("end_turn"),
                _msg_stop_event(),
            ),
        ]
    )

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        return next(streams)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    pool = _FakeSearchPool()
    events = [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
            pool=cast(Any, pool),
            max_iterations=5,
            native_tools=frozenset({WEB_SEARCH_TOOL_NAME}),
            use_budget=_use_budget(1),
        )
    ]

    assert pool.calls == [("web_search", {"query": "first"})], "the refused call spent none of the allowance"
    native_starts = [event.content_block for event in events if event.type == "content_block_start"]
    assert [block.type for block in native_starts[:4]] == [
        "server_tool_use",
        "web_search_tool_result",
        "server_tool_use",
        "web_search_tool_result",
    ]
    error_content = cast(Any, native_starts[1]).content
    assert error_content.type == "web_search_tool_result_error"
    assert error_content.error_code == "invalid_tool_input"


def _offers_search(kwargs: dict[str, Any]) -> bool:
    return any(tool.get("name") == "web_search" for tool in kwargs.get("tools") or [])


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non-streaming", "streaming"])
async def test_native_max_uses_withholds_the_search_once_used_up(monkeypatch: pytest.MonkeyPatch, stream: bool) -> None:
    """A model that keeps searching past ``max_uses`` gets one more round, without the search (#3183).

    The round ends as the answer, so no ``max_uses_exceeded`` block is minted for the
    search the model asked for anyway.
    """
    sent: list[dict[str, Any]] = []

    async def fake_amessages(**kwargs: Any) -> Any:
        sent.append(kwargs)
        block_id = f"tu_{len(sent)}"
        if stream:
            return _async_iter(
                _msg_start_event(),
                _tool_use_block_start(0, block_id, "web_search"),
                _input_json_delta(0, '{"query": "q"}'),
                _content_block_stop(0),
                _msg_delta_event("tool_use"),
                _msg_stop_event(),
            )
        return _message_response(stop_reason="tool_use", content=[_search_use(block_id, "q")])

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    pool = _FakeSearchPool()
    completion_kwargs = {"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100}
    native = frozenset({WEB_SEARCH_TOOL_NAME})

    if stream:
        events = [
            event
            async for event in anthropic_tool_loop_stream(
                completion_kwargs=completion_kwargs,
                pool=cast(Any, pool),
                max_iterations=10,
                native_tools=native,
                use_budget=_use_budget(1),
            )
        ]
        blocks = [event.content_block for event in events if event.type == "content_block_start"]
    else:
        result = await anthropic_tool_loop(
            completion_kwargs=completion_kwargs,
            pool=cast(Any, pool),
            max_iterations=10,
            native_tools=native,
            use_budget=_use_budget(1),
        )
        assert result.stop_reason == "end_turn"
        blocks = list(result.content)

    assert [_offers_search(kwargs) for kwargs in sent] == [True, False]
    assert sent[1]["messages"][-1] == {"role": "user", "content": FINAL_ROUND_NOTE}
    assert pool.calls == [("web_search", {"query": "q"})]
    assert [block.type for block in blocks] == ["server_tool_use", "web_search_tool_result"]


@pytest.mark.asyncio
async def test_native_max_uses_error_block_is_anthropic_schema_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nothing gateway-internal rides out on the wire beside the error.

    The inbound scrubber recognizes the block from its ``error_code``, so it needs
    no marker field, and a client parsing the response sees Anthropic's schema and
    nothing else.
    """
    responses = [
        _message_response(
            stop_reason="tool_use", content=[_search_use("tu_1", "first"), _search_use("tu_2", "second")]
        ),
        _message_response(stop_reason="end_turn", content=[_text_block("done")]),
    ]

    async def fake_amessages(**kwargs: Any) -> MessageResponse:
        return responses.pop(0)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    result = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
        pool=cast(Any, _FakeSearchPool()),
        max_iterations=5,
        native_tools=frozenset({WEB_SEARCH_TOOL_NAME}),
        use_budget=_use_budget(1),
    )

    error_content = cast(Any, cast(Any, result.content[3]).content)
    assert error_content.model_dump() == {
        "type": "web_search_tool_result_error",
        "error_code": "max_uses_exceeded",
    }


@pytest.mark.asyncio
async def test_native_max_uses_is_not_spent_by_a_failed_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A search that errored was never billed, so it does not consume the cap."""
    responses = [
        _message_response(stop_reason="tool_use", content=[_search_use("tu_1", "first")]),
        _message_response(stop_reason="tool_use", content=[_search_use("tu_2", "second")]),
        _message_response(stop_reason="end_turn", content=[_text_block("done")]),
    ]

    async def fake_amessages(**kwargs: Any) -> MessageResponse:
        return responses.pop(0)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    pool = _FakeSearchPool(fail=True)

    await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
        pool=cast(Any, pool),
        max_iterations=5,
        native_tools=frozenset({WEB_SEARCH_TOOL_NAME}),
        use_budget=_use_budget(1),
    )

    assert pool.calls == [("web_search", {"query": "first"}), ("web_search", {"query": "second"})]


@pytest.mark.asyncio
async def test_native_max_uses_leaves_no_state_on_the_shared_strategy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The module-level strategy holds no count, after an uncapped request or a capped one.

    A per-request counter on the shared instance would accumulate across every
    request the process ever serves, and a later capped request reaching it would
    be refused on someone else's searches.
    """
    responses = [
        _message_response(stop_reason="tool_use", content=[_search_use("tu_1", "first")]),
        _message_response(stop_reason="end_turn", content=[_text_block("done")]),
    ]

    async def fake_amessages(**kwargs: Any) -> MessageResponse:
        return responses.pop(0)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    pool = _FakeSearchPool()

    await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
        pool=cast(Any, pool),
        max_iterations=5,
    )

    assert pool.calls == [("web_search", {"query": "first"})]

    for query in ("second", "third"):
        responses.extend(
            [
                _message_response(stop_reason="tool_use", content=[_search_use(f"tu_{query}", query)]),
                _message_response(stop_reason="end_turn", content=[_text_block("done")]),
            ]
        )
        await anthropic_tool_loop(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
            pool=cast(Any, pool),
            max_iterations=5,
            use_budget=_use_budget(1),
        )

    assert [call[1]["query"] for call in pool.calls] == ["first", "second", "third"]
    assert messages_loop_module._MESSAGES_STRATEGY._budget is None


@pytest.mark.asyncio
async def test_stream_emits_native_blocks_with_gapless_indices(monkeypatch: pytest.MonkeyPatch) -> None:
    """The synthetic blocks take the swallowed tool_use events' place on the wire.

    Indices must continue the client-visible sequence: an SDK accumulator indexes
    its snapshot array by the index it is handed.
    """
    iter_streams = iter(
        [
            _async_iter(
                _msg_start_event(),
                _tool_use_block_start(0, "tu_1", "web_search"),
                _input_json_delta(0, '{"query": "python"}'),
                _content_block_stop(0),
                _msg_delta_event("tool_use"),
                _msg_stop_event(),
            ),
            _async_iter(
                _msg_start_event(),
                _text_block_start(0),
                _text_delta(0, "Python 3.14."),
                _content_block_stop(0),
                _msg_delta_event("end_turn"),
                _msg_stop_event(),
            ),
        ]
    )

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    oversized_title = "line\n" * WEB_RETRIEVAL_RESULT_MAX_BYTES
    pool = _FakeSearchPool(results=[_hit("https://python.org", oversized_title)])

    events = [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
            pool=cast(Any, pool),
            max_iterations=5,
            native_tools=frozenset({WEB_SEARCH_TOOL_NAME}),
        )
    ]

    assert [e.type for e in events] == [
        "message_start",
        # The synthetic pair, in place of the tool_use events the loop swallowed.
        "content_block_start",
        "content_block_stop",
        "content_block_start",
        "content_block_stop",
        # Then the second iteration's real text block.
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    starts = [e for e in events if e.type == "content_block_start"]
    assert [e.content_block.type for e in starts] == ["server_tool_use", "web_search_tool_result", "text"]
    # Gapless and in order, so an accumulator can index straight into its array.
    assert [e.index for e in events if e.type == "content_block_start"] == [0, 1, 2]
    assert [e.index for e in events if e.type == "content_block_stop"] == [0, 1, 2]
    # The query survives without any input_json_delta: the start event carries the
    # complete block, and the SDK only overwrites ``input`` when a delta arrives.
    assert cast(Any, starts[0].content_block).input == {"query": "python"}
    tool_result = cast(Any, starts[1].content_block)
    assert len(tool_result.model_dump_json(exclude_none=True).encode("utf-8")) <= WEB_RETRIEVAL_RESULT_MAX_BYTES
    assert tool_result.content[0].title.endswith("…")
    # The gateway's own tool_use block still never reaches the client.
    assert not any(getattr(getattr(e, "content_block", None), "type", None) == "tool_use" for e in events)


@pytest.mark.asyncio
async def test_stream_emits_no_native_blocks_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    iter_streams = iter(
        [
            _async_iter(
                _msg_start_event(),
                _tool_use_block_start(0, "tu_1", "web_search"),
                _input_json_delta(0, '{"query": "python"}'),
                _content_block_stop(0),
                _msg_delta_event("tool_use"),
                _msg_stop_event(),
            ),
            _async_iter(
                _msg_start_event(),
                _text_block_start(0),
                _text_delta(0, "Python 3.14."),
                _content_block_stop(0),
                _msg_delta_event("end_turn"),
                _msg_stop_event(),
            ),
        ]
    )

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    events = [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
            pool=cast(Any, _FakeSearchPool()),
            max_iterations=5,
        )
    ]

    assert [e.type for e in events] == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]


@pytest.mark.asyncio
async def test_stream_tool_error_search_contributes_no_native_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """A streaming sentinel tool error must not be represented as a search."""
    iter_streams = iter(
        [
            _async_iter(
                _msg_start_event(),
                _tool_use_block_start(0, "tu_1", "web_search"),
                _input_json_delta(0, '{"query": "python"}'),
                _content_block_stop(0),
                _msg_delta_event("tool_use"),
                _msg_stop_event(),
            ),
            _async_iter(
                _msg_start_event(),
                _text_block_start(0),
                _text_delta(0, "done"),
                _content_block_stop(0),
                _msg_delta_event("end_turn"),
                _msg_stop_event(),
            ),
        ]
    )

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        return next(iter_streams)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    pool = _FakeSearchPool(error=True)

    events = [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
            pool=cast(Any, pool),
            max_iterations=5,
            native_tools=frozenset({WEB_SEARCH_TOOL_NAME}),
        )
    ]

    starts = [event for event in events if event.type == "content_block_start"]
    assert [event.content_block.type for event in starts] == ["text"]
    assert not pool._taken


@pytest.mark.asyncio
async def test_mixed_batch_still_emits_native_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """A search alongside a caller's tool still gets its pair.

    The round exits so the caller can dispatch its own tool, but the gateway did run
    the search, so a native client is owed the blocks describing it.
    """
    mixed = _message_response(
        stop_reason="tool_use",
        content=[_search_use("tu_1", "python"), _tool_use("tu_2", "get_weather", {"city": "Lisbon"})],
    )
    monkeypatch.setattr(messages_loop_module, "amessages", _fake_amessages_for([mixed]))
    pool = _FakeSearchPool(results=[_hit("https://python.org", "Python")])

    result = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
        pool=cast(Any, pool),
        max_iterations=5,
        native_tools=frozenset({WEB_SEARCH_TOOL_NAME}),
    )

    types = [b.type for b in result.content]
    # The pair is prepended; the caller's tool_use survives so it can dispatch it.
    assert types == ["server_tool_use", "web_search_tool_result", "tool_use"]
    assert cast(Any, result.content[2]).name == "get_weather"
    # The gateway's own tool_use was filtered out: the client can never answer it.
    assert not any(getattr(b, "name", None) == "web_search" and b.type == "tool_use" for b in result.content)
    assert pool.calls == [("web_search", {"query": "python"})]


@pytest.mark.asyncio
async def test_mixed_batch_emits_no_native_blocks_when_not_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mixed = _message_response(
        stop_reason="tool_use",
        content=[_search_use("tu_1", "python"), _tool_use("tu_2", "get_weather", {})],
    )
    monkeypatch.setattr(messages_loop_module, "amessages", _fake_amessages_for([mixed]))

    result = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
        pool=cast(Any, _FakeSearchPool()),
        max_iterations=5,
    )

    assert [b.type for b in result.content] == ["tool_use"]


@pytest.mark.asyncio
async def test_stream_mixed_batch_exit_still_honors_the_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The mixed-batch exit runs owned calls for their side effects, cap included.

    That path executes the gateway's search outside the continue loop, so it needs
    the same budget: without it a caller could spend the cap and then exceed it on
    the round that hands a foreign tool back.
    """
    streams = iter(
        [
            _async_iter(
                _msg_start_event(),
                _tool_use_block_start(0, "tu_1", "web_search"),
                _input_json_delta(0, '{"query": "first"}'),
                _content_block_stop(0),
                _msg_delta_event("tool_use"),
                _msg_stop_event(),
            ),
            _async_iter(
                _msg_start_event(),
                _tool_use_block_start(0, "tu_2", "web_search"),
                _input_json_delta(0, '{"query": "second"}'),
                _content_block_stop(0),
                _tool_use_block_start(1, "tu_3", "get_weather"),
                _input_json_delta(1, "{}"),
                _content_block_stop(1),
                _msg_delta_event("tool_use"),
                _msg_stop_event(),
            ),
        ]
    )

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        return next(streams)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    pool = _FakeSearchPool()

    events = [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
            pool=cast(Any, pool),
            max_iterations=5,
            native_tools=frozenset({WEB_SEARCH_TOOL_NAME}),
            use_budget=_use_budget(1),
        )
    ]

    assert pool.calls == [("web_search", {"query": "first"})]
    results = [
        cast(Any, event.content_block).content
        for event in events
        if event.type == "content_block_start"
        and getattr(cast(Any, event.content_block), "type", None) == "web_search_tool_result"
    ]
    assert isinstance(results[0], list), "the first search ran, so it carries citations"
    assert results[1].error_code == "max_uses_exceeded"


@pytest.mark.asyncio
async def test_stream_mixed_batch_emits_native_blocks_before_the_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streaming mixed batch: the pair goes out before message_delta / message_stop."""

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        return _async_iter(
            _msg_start_event(),
            _tool_use_block_start(0, "tu_1", "web_search"),
            _input_json_delta(0, '{"query": "python"}'),
            _content_block_stop(0),
            _tool_use_block_start(1, "tu_2", "get_weather"),
            _input_json_delta(1, "{}"),
            _content_block_stop(1),
            _msg_delta_event("tool_use"),
            _msg_stop_event(),
        )

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    pool = _FakeSearchPool(results=[_hit("https://python.org", "Python")])

    events = [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
            pool=cast(Any, pool),
            max_iterations=5,
            native_tools=frozenset({WEB_SEARCH_TOOL_NAME}),
        )
    ]

    types = [e.type for e in events]
    # The caller's tool_use is forwarded (renumbered to 0), then the gateway's pair,
    # then the terminal events.
    assert types == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "content_block_start",
        "content_block_stop",
        "content_block_start",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    starts = [e for e in events if e.type == "content_block_start"]
    assert [cast(Any, e.content_block).type for e in starts] == [
        "tool_use",
        "server_tool_use",
        "web_search_tool_result",
    ]
    # Gapless indices, and the terminal events stay last.
    assert [e.index for e in starts] == [0, 1, 2]
    assert types[-2:] == ["message_delta", "message_stop"]
    # The search really ran.
    assert pool.calls == [("web_search", {"query": "python"})]


# --- native code-execution blocks -----------------------------------------------------


def _exec_result(stdout: str = "42\n", stderr: str = "", return_code: int = 0) -> ResultBlock:
    return ResultBlock.model_validate(
        {
            "type": "code_execution_tool_result",
            "content": {
                "type": "code_execution_result",
                "stdout": stdout,
                "stderr": stderr,
                "return_code": return_code,
                "content": [{"type": "code_execution_output", "file_id": "file_1", "filename": "chart.png"}],
            },
        }
    )


class _FakeSandboxPool(_FakePool):
    """A pool that owns ``code_execution`` and keeps executions like the real backend.

    ``take_executions`` is what marks it as the gateway's sandbox rather than an
    MCP server that happens to expose the same tool name.
    """

    def __init__(self, *, result: ResultBlock | None = _exec_result(), fail: bool = False) -> None:
        text = "[tool error] boom" if result is not None and result.content.return_code else "stdout:\n42"
        super().__init__(tool_names=["code_execution"], results={"code_execution": text})
        self._result = result
        self._fail = fail
        self._executions: list[CodeExecution] = []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        self.calls.append((name, arguments))
        code = str(arguments.get("code") or "")
        if self._fail:
            self._executions.append(CodeExecution(code=code, result=None))
            raise RuntimeError("sandbox down")
        self._executions.append(CodeExecution(code=code, result=self._result, file_ids={"chart.png": "file-stored-1"}))
        return self._results["code_execution"]

    def take_executions(self) -> list[CodeExecution]:
        taken, self._executions = self._executions, []
        return taken


def _code_use(block_id: str = "tu_1", code: str = "print(6 * 7)") -> ToolUseBlock:
    return _tool_use(block_id, "code_execution", {"code": code})


@pytest.mark.asyncio
async def test_native_code_execution_pair_is_prepended_to_the_final_content(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = [
        _message_response(stop_reason="tool_use", content=[_code_use()]),
        _message_response(stop_reason="end_turn", content=[_text_block("42")]),
    ]
    monkeypatch.setattr(messages_loop_module, "amessages", _fake_amessages_for(responses))

    result = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
        pool=cast(Any, _FakeSandboxPool()),
        max_iterations=5,
        native_tools=frozenset({CODE_EXECUTION_TOOL_NAME}),
    )

    assert [b.type for b in result.content] == ["server_tool_use", "code_execution_tool_result", "text"]
    server_use, tool_result, _text = (cast(Any, block) for block in result.content)
    assert server_use.name == "code_execution"
    assert server_use.input == {"code": "print(6 * 7)"}
    assert server_use.id.startswith(SERVER_TOOL_USE_ID_PREFIX)
    assert tool_result.tool_use_id == server_use.id
    assert tool_result.content.type == "code_execution_result"
    assert tool_result.content.stdout == "42\n"
    assert tool_result.content.return_code == 0
    # The stored id a caller can download, not the sandbox-internal ``file_1``.
    assert [ref.file_id for ref in tool_result.content.content] == ["file-stored-1"]


@pytest.mark.asyncio
async def test_a_program_that_failed_is_still_reported_natively(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unlike a failed search, a non-zero exit is a result the vocabulary carries."""
    responses = [
        _message_response(stop_reason="tool_use", content=[_code_use(code="1/0")]),
        _message_response(stop_reason="end_turn", content=[_text_block("oops")]),
    ]
    monkeypatch.setattr(messages_loop_module, "amessages", _fake_amessages_for(responses))

    result = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
        pool=cast(Any, _FakeSandboxPool(result=_exec_result(stdout="", stderr="ZeroDivisionError", return_code=1))),
        max_iterations=5,
        native_tools=frozenset({CODE_EXECUTION_TOOL_NAME}),
    )

    tool_result = cast(Any, result.content[1])
    assert tool_result.type == "code_execution_tool_result"
    assert tool_result.content.return_code == 1
    assert tool_result.content.stderr == "ZeroDivisionError"


@pytest.mark.asyncio
async def test_an_unreachable_sandbox_is_reported_as_the_native_error_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = [
        _message_response(stop_reason="tool_use", content=[_code_use()]),
        _message_response(stop_reason="end_turn", content=[_text_block("sorry")]),
    ]
    monkeypatch.setattr(messages_loop_module, "amessages", _fake_amessages_for(responses))

    result = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
        pool=cast(Any, _FakeSandboxPool(fail=True)),
        max_iterations=5,
        native_tools=frozenset({CODE_EXECUTION_TOOL_NAME}),
    )

    tool_result = cast(Any, result.content[1])
    assert tool_result.content.model_dump() == {"type": "code_execution_tool_result_error", "error_code": "unavailable"}


@pytest.mark.asyncio
async def test_no_native_code_execution_blocks_without_the_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """A caller who said ``otari_code_execution`` keeps the plain result it always had."""
    responses = [
        _message_response(stop_reason="tool_use", content=[_code_use()]),
        _message_response(stop_reason="end_turn", content=[_text_block("42")]),
    ]
    monkeypatch.setattr(messages_loop_module, "amessages", _fake_amessages_for(responses))

    result = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
        pool=cast(Any, _FakeSandboxPool()),
        max_iterations=5,
    )

    assert [b.type for b in result.content] == ["text"]


@pytest.mark.asyncio
async def test_stream_announces_the_execution_as_native_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    streams = iter(
        [
            _async_iter(
                _msg_start_event(),
                _tool_use_block_start(0, "tu_1", "code_execution"),
                _input_json_delta(0, '{"code": "print(1)"}'),
                _content_block_stop(0),
                _msg_delta_event("tool_use"),
                _msg_stop_event(),
            ),
            _async_iter(
                _msg_start_event(),
                _text_block_start(0),
                _text_delta(0, "1"),
                _content_block_stop(0),
                _msg_delta_event("end_turn"),
                _msg_stop_event(),
            ),
        ]
    )

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        return next(streams)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)
    pool = _FakeSandboxPool()
    events = [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
            pool=cast(Any, pool),
            max_iterations=5,
            native_tools=frozenset({CODE_EXECUTION_TOOL_NAME}),
        )
    ]

    assert pool.calls == [("code_execution", {"code": "print(1)"})]
    starts = [event.content_block for event in events if event.type == "content_block_start"]
    assert [block.type for block in starts] == ["server_tool_use", "code_execution_tool_result", "text"]
    assert cast(Any, starts[0]).input == {"code": "print(1)"}
    # Renumbered continuously: the client sees one message.
    assert [event.index for event in events if event.type == "content_block_start"] == [0, 1, 2]


class _FakeSearchAndSandboxPool(_FakeSandboxPool):
    """A pool that owns both ``web_search`` and ``code_execution``, buffering each like the real backends."""

    def __init__(self) -> None:
        super().__init__()
        self._tool_names = {"web_search", "code_execution"}
        self._results["web_search"] = "[1] Result\nhttps://a"

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        if name == "code_execution":
            return await super().call_tool(name, arguments)
        self.calls.append((name, arguments))
        return self._results[name]

    def take_last_hits(self) -> list[SearchHit]:
        return [_hit("https://a", "A")]


@pytest.mark.asyncio
async def test_native_blocks_keep_the_order_their_calls_ran_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each code execution's pair sits where its call ran, which holds only while the buffer is read per call."""
    responses = [
        _message_response(
            stop_reason="tool_use",
            content=[
                _search_use("tu_1", "first"),
                _code_use("tu_2", "print(1)"),
                _search_use("tu_3", "second"),
                _code_use("tu_4", "print(2)"),
            ],
        ),
        _message_response(stop_reason="end_turn", content=[_text_block("done")]),
    ]
    monkeypatch.setattr(messages_loop_module, "amessages", _fake_amessages_for(responses))

    result = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
        pool=cast(Any, _FakeSearchAndSandboxPool()),
        max_iterations=5,
        native_tools=frozenset({WEB_SEARCH_TOOL_NAME, CODE_EXECUTION_TOOL_NAME}),
    )

    uses = [cast(Any, block).input for block in result.content if block.type == "server_tool_use"]
    assert uses == [{"query": "first"}, {"code": "print(1)"}, {"query": "second"}, {"code": "print(2)"}]


@pytest.mark.asyncio
async def test_native_result_announces_a_stored_file_the_block_did_not_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """The ``code_execution_output`` entries come from what was stored, not from the block's own list."""

    class _DiffPool(_FakeSandboxPool):
        async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
            self.calls.append((name, arguments))
            block = _exec_result()
            block.content.content = []  # the backend named nothing; the workspace diff found out.txt
            self._executions.append(
                CodeExecution(code=str(arguments.get("code") or ""), result=block, file_ids={"out.txt": "file-9"})
            )
            return "stdout:\n42"

    responses = [
        _message_response(stop_reason="tool_use", content=[_code_use()]),
        _message_response(stop_reason="end_turn", content=[_text_block("done")]),
    ]
    monkeypatch.setattr(messages_loop_module, "amessages", _fake_amessages_for(responses))

    result = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
        pool=cast(Any, _DiffPool()),
        max_iterations=5,
        native_tools=frozenset({CODE_EXECUTION_TOOL_NAME}),
    )

    tool_result = cast(Any, result.content[1])
    assert [o.file_id for o in tool_result.content.content] == ["file-9"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("last", "expected"), [(None, 1), ("cntr_a", 1), ("cntr_b", 2)])
async def test_messages_counts_distinct_containers_across_rounds(
    monkeypatch: pytest.MonkeyPatch, stream: bool, last: str | None, expected: int
) -> None:
    def container(name: str) -> dict[str, str]:
        return {"id": name, "expires_at": "2026-12-16T14:00:00Z"}

    options: dict[str, Any] = {
        "completion_kwargs": {"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
        "pool": _FakePool(tool_names=["fetch_url"]),
        "max_iterations": 5,
    }
    if stream:
        hidden = _msg_delta_event("tool_use")
        terminal = _msg_delta_event("end_turn")
        hidden.delta.container = Container.model_validate(container("cntr_a"))
        terminal.delta.container = Container.model_validate(container(last)) if last else None
        rounds: Any = iter(
            [
                _async_iter(
                    _msg_start_event(),
                    _tool_use_block_start(0, "tu_1", "fetch_url"),
                    _input_json_delta(0, "{}"),
                    _content_block_stop(0),
                    hidden,
                    _msg_stop_event(),
                ),
                _async_iter(_msg_start_event(), terminal, _msg_stop_event()),
            ]
        )
    else:
        first = _message_response(stop_reason="tool_use", content=[_tool_use("tu_1", "fetch_url", {})])
        final = _message_response(stop_reason="end_turn", content=[_text_block("done")])
        first.container = BetaContainer.model_validate(container("cntr_a"))
        final.container = BetaContainer.model_validate(container(last)) if last else None
        rounds = iter([first, final])

    async def respond(**kwargs: Any) -> Any:
        return next(rounds)

    monkeypatch.setattr(messages_loop_module, "amessages", respond)
    if stream:
        events = [event async for event in anthropic_tool_loop_stream(**options)]
        delta = next(event for event in events if event.type == "message_delta")
        usage = _messages_stream_usage(delta)
        wire = delta.model_dump()
    else:
        out = await anthropic_tool_loop(**options)
        usage = _MessagesAdapter().extract_usage(out)
        wire = out.model_dump()
    assert usage is not None and provider_code_executions_of(usage) == expected
    assert "_otari_code_sessions" not in wire["usage"]


@pytest.mark.asyncio
async def test_loop_sums_the_providers_own_searches_across_iterations(monkeypatch: pytest.MonkeyPatch) -> None:
    """A round's usage counts its own searches only, so the loop adds them up, as it adds up tokens."""
    responses = iter(
        [
            _message_response(
                stop_reason="tool_use", content=[_tool_use("tu_1", "fetch_url", {})], web_search_requests=2
            ),
            _message_response(stop_reason="end_turn", content=[_text_block("done")], web_search_requests=1),
        ]
    )

    async def fake_amessages(**kwargs: Any) -> MessageResponse:
        return next(responses)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    out = await anthropic_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
        pool=cast(Any, _FakePool(tool_names=["fetch_url"])),
        max_iterations=5,
    )

    assert out.usage is not None
    assert out.usage.server_tool_use is not None
    assert out.usage.server_tool_use.web_search_requests == 3


@pytest.mark.asyncio
async def test_stream_adds_hidden_rounds_searches_to_the_final_delta(monkeypatch: pytest.MonkeyPatch) -> None:
    streams = iter(
        [
            _async_iter(
                _msg_start_event(),
                _tool_use_block_start(0, "tu_1", "fetch_url"),
                _input_json_delta(0, "{}"),
                _content_block_stop(0),
                _msg_delta_event("tool_use", web_search_requests=2),
                _msg_stop_event(),
            ),
            _async_iter(
                _msg_start_event(),
                _text_block_start(0),
                _text_delta(0, "done"),
                _content_block_stop(0),
                _msg_delta_event("end_turn", web_search_requests=1),
                _msg_stop_event(),
            ),
        ]
    )

    async def fake_amessages(**kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        return next(streams)

    monkeypatch.setattr(messages_loop_module, "amessages", fake_amessages)

    events = [
        event
        async for event in anthropic_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "max_tokens": 100},
            pool=cast(Any, _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})),
            max_iterations=5,
        )
    ]

    final_delta = next(event for event in events if event.type == "message_delta")
    assert final_delta.usage.server_tool_use is not None
    assert final_delta.usage.server_tool_use.web_search_requests == 3


@pytest.mark.parametrize(("invalid_input", "error_code"), [(True, "invalid_tool_input"), (False, "unavailable")])
def test_a_run_with_no_result_names_why_in_its_error_code(invalid_input: bool, error_code: str) -> None:
    """A call refused for having no code is a bad input, not an unreachable sandbox (#2954)."""
    from gateway.services.tools._code_execution_messages import _execution_blocks

    _, result_block = _execution_blocks(CodeExecution(code="", result=None, invalid_input=invalid_input))

    assert result_block.content.type == "code_execution_tool_result_error"
    assert result_block.content.error_code == error_code
