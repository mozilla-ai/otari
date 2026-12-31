"""Unit tests for the MCP tool-use loop and its pure helpers."""

from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any, Literal, cast

import pytest
from any_llm.types.completion import (
    CacheCreationTokenDetails,
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall,
    Choice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChunkChoice,
    CompletionTokensDetails,
    CompletionUsage,
    Function,
    PromptTokensDetails,
    ServerToolUsage,
)
from any_llm.types.completion import (
    ChoiceDeltaToolCallFunction as DeltaFn,
)
from openai.types.chat.chat_completion_message_custom_tool_call import ChatCompletionMessageCustomToolCall, Custom

from any_search import SearchHit
from gateway.core.usage import (
    cache_write_1h_tokens_of,
    image_output_tokens_of,
    provider_web_searches_of,
    reasoning_tokens_of,
    reported_cache_read_tokens_of,
)
from gateway.log_config import logger
from gateway.services import mcp_loop as mcp_loop_module
from gateway.services._tool_loop import (
    FINAL_ROUND_NOTE,
    FORCED_FINAL_ROUND_NOTE,
    INVALID_ARGUMENTS_ERROR,
    _forces_caller_tool,
    _released_tool_choice,
    _request_chars,
    _without_withheld,
    parse_tool_arguments,
    prompt_chars,
    spent_tools_note,
)
from gateway.services.inference import EmptyCompletionError
from gateway.services.mcp_loop import (
    AnsweredRounds,
    _accumulate_tool_call_deltas,
    _finalize_tool_calls,
    inject_purpose_hints,
    mcp_tool_loop,
    mcp_tool_loop_stream,
)
from gateway.services.sandbox_backend import CODE_EXECUTION_TOOL_NAME, CodeExecution
from gateway.services.tools import (
    OTARI_SEARCH_TRACE_FIELD,
    OTARI_TOOL_CALLS_FIELD,
    WEB_FETCH_TOOL_NAME,
    WEB_SEARCH_TOOL_NAME,
    NativeCall,
    ToolUseBudget,
)
from gateway.services.tools._chat_tool_calls import REPORTED_TEXT_MAX_BYTES
from gateway.services.tools._code_execution_chat import RENDERING as CHAT_CODE_EXECUTION
from gateway.services.tools._web_fetch._backend import PageRead
from gateway.types.code_execution import CodeExecutionResult, ResultBlock


def _use_budget(max_uses: int) -> ToolUseBudget:
    """A cap on the gateway's own searches, which is the tool these loops run."""
    return ToolUseBudget({WEB_SEARCH_TOOL_NAME: max_uses})


_FinishReason = Literal["stop", "length", "tool_calls", "content_filter", "function_call"]


class _FakePool:
    """Stand-in for MCPClientPool that satisfies the loop's protocol."""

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


def _completion(
    *,
    finish: _FinishReason,
    content: str | None = None,
    tool_calls: list[tuple[str, str, str]] | None = None,
    prompt: int = 1,
    completion_tokens: int = 1,
    cached: int | None = None,
) -> ChatCompletion:
    """Build a ChatCompletion. tool_calls items are (id, name, arguments_json)."""
    sdk_calls = (
        [
            ChatCompletionMessageFunctionToolCall(
                id=tc[0], type="function", function=Function(name=tc[1], arguments=tc[2])
            )
            for tc in tool_calls
        ]
        if tool_calls
        else None
    )
    message = ChatCompletionMessage(role="assistant", content=content, tool_calls=cast(Any, sdk_calls))
    return ChatCompletion(
        id="cmpl-1",
        choices=[Choice(finish_reason=finish, index=0, message=message)],
        created=0,
        model="fake",
        object="chat.completion",
        usage=CompletionUsage(
            prompt_tokens=prompt,
            completion_tokens=completion_tokens,
            total_tokens=prompt + completion_tokens,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=cached) if cached is not None else None,
        ),
    )


def _chunk(
    *,
    finish: _FinishReason | None = None,
    content: str | None = None,
    tool_calls: list[tuple[int, str | None, str | None, str | None]] | None = None,
    usage: CompletionUsage | None = None,
) -> ChatCompletionChunk:
    """Build a streaming chunk. tool_calls items are (index, id, name_delta, args_delta)."""
    delta_tool_calls = (
        [
            ChoiceDeltaToolCall(
                index=tc[0],
                id=tc[1],
                type="function" if tc[1] is not None else None,
                function=DeltaFn(name=tc[2], arguments=tc[3]) if (tc[2] or tc[3]) else None,
            )
            for tc in tool_calls
        ]
        if tool_calls
        else None
    )
    delta = ChoiceDelta(role="assistant", content=content, tool_calls=delta_tool_calls)
    return ChatCompletionChunk(
        id="cmpl-1",
        choices=[ChunkChoice(delta=delta, finish_reason=finish, index=0)],
        created=0,
        model="fake",
        object="chat.completion.chunk",
        usage=usage,
    )


# ---------- pure helpers ----------


def test_inject_purpose_hints_no_hints_returns_unchanged() -> None:
    msgs = [{"role": "user", "content": "hi"}]
    assert inject_purpose_hints(msgs, []) == msgs


def test_inject_purpose_hints_prepends_when_no_system() -> None:
    msgs = [{"role": "user", "content": "hi"}]
    out = inject_purpose_hints(msgs, [("calendar", "for scheduling")])
    assert out[0]["role"] == "system"
    assert "calendar" in out[0]["content"]
    assert out[1] == {"role": "user", "content": "hi"}


def test_inject_purpose_hints_extends_existing_system() -> None:
    msgs = [{"role": "system", "content": "be helpful"}, {"role": "user", "content": "hi"}]
    out = inject_purpose_hints(msgs, [("cal", "use it")])
    assert out[0]["role"] == "system"
    assert "be helpful" in out[0]["content"]
    assert "cal" in out[0]["content"]
    # regression: string content behaves exactly as today (existing text kept ahead of the hint block)
    assert out[0]["content"] == "be helpful\n\nYou have access to the following tools:\n- cal: use it"


def test_inject_purpose_hints_no_system_inserts_at_front() -> None:
    """Regression: with no system message present, one is still inserted at index 0."""
    msgs = [{"role": "user", "content": "hi"}]
    out = inject_purpose_hints(msgs, [("cal", "for scheduling")])
    assert len(out) == 2
    assert out[0] == {"role": "system", "content": "You have access to the following tools:\n- cal: for scheduling"}
    assert out[1] == {"role": "user", "content": "hi"}


def test_inject_purpose_hints_preserves_list_shaped_system_content() -> None:
    """List-shaped system content (Anthropic-style cache_control parts) must not be stringified into a repr."""
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": "be helpful"}]},
        {"role": "user", "content": "hi"},
    ]
    out = inject_purpose_hints(msgs, [("cal", "for scheduling")])
    assert out[0]["role"] == "system"
    content = out[0]["content"]
    assert isinstance(content, list)
    # the hint block is prepended as its own text part; the original part survives untouched.
    assert content[0] == {"type": "text", "text": "You have access to the following tools:\n- cal: for scheduling"}
    assert content[1] == {"type": "text", "text": "be helpful"}
    # no repr() debris anywhere in the output.
    assert "{'type'" not in str(content[0]["text"])
    assert "{'type'" not in str(content[1]["text"])
    assert len([m for m in out if m.get("role") == "system"]) == 1


def test_inject_purpose_hints_developer_then_system_extends_the_system_message() -> None:
    """A developer message ahead of system must not cause a second system message to be inserted."""
    msgs = [
        {"role": "developer", "content": "dev preamble"},
        {"role": "system", "content": "be helpful"},
        {"role": "user", "content": "hi"},
    ]
    out = inject_purpose_hints(msgs, [("cal", "for scheduling")])
    system_messages = [m for m in out if m.get("role") == "system"]
    assert len(system_messages) == 1
    assert [m["role"] for m in out] == ["developer", "system", "user"]
    assert "be helpful" in out[1]["content"]
    assert "cal" in out[1]["content"]


def test_finalize_tool_calls_orders_by_index() -> None:
    slots: dict[int, dict[str, Any]] = {}
    _accumulate_tool_call_deltas(
        slots,
        [
            ChoiceDeltaToolCall(index=1, id="b", type="function", function=DeltaFn(name="t2", arguments="{}")),
            ChoiceDeltaToolCall(index=0, id="a", type="function", function=DeltaFn(name="t1", arguments="{}")),
        ],
    )
    out = _finalize_tool_calls(slots)
    assert [c["id"] for c in out] == ["a", "b"]


def test_accumulate_concatenates_argument_chunks() -> None:
    slots: dict[int, dict[str, Any]] = {}
    _accumulate_tool_call_deltas(
        slots,
        [ChoiceDeltaToolCall(index=0, id="a", type="function", function=DeltaFn(name="t", arguments='{"x":'))],
    )
    _accumulate_tool_call_deltas(
        slots,
        [ChoiceDeltaToolCall(index=0, id=None, type=None, function=DeltaFn(name=None, arguments=' "y"}'))],
    )
    out = _finalize_tool_calls(slots)
    assert json.loads(out[0]["function"]["arguments"]) == {"x": "y"}


# ---------- non-streaming loop ----------


@pytest.mark.asyncio
async def test_loop_returns_immediately_when_model_returns_text(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        calls.append(kwargs)
        return _completion(finish="stop", content="hi there")

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    pool = _FakePool(tool_names=["fetch_url"])
    out = await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}]},
        pool=pool,
        max_iterations=5,
    )
    assert out.choices[0].message.content == "hi there"
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_loop_executes_mcp_tool_and_completes(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter(
        [
            _completion(finish="tool_calls", tool_calls=[("call_1", "fetch_url", '{"u":"x"}')]),
            _completion(finish="stop", content="fetched: ok"),
        ]
    )
    captured_messages: list[list[dict[str, Any]]] = []

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        captured_messages.append(kwargs["messages"])
        return next(responses)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})
    out = await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "fetch x"}]},
        pool=pool,
        max_iterations=5,
    )

    assert out.choices[0].finish_reason == "stop"
    assert pool.calls == [("fetch_url", {"u": "x"})]
    # second call should have assistant tool_calls msg and tool result msg appended
    second_msgs = captured_messages[1]
    assert second_msgs[-2]["role"] == "assistant"
    assert second_msgs[-2]["tool_calls"][0]["function"]["name"] == "fetch_url"
    assert second_msgs[-1] == {"role": "tool", "tool_call_id": "call_1", "content": "ok"}


class _FakeSearchPool(_FakePool):
    """A pool that owns ``web_search`` and buffers hits like the real search backend.

    ``take_last_hits`` is what marks it as the gateway's own search rather than
    an MCP server that happens to expose the same tool name.
    """

    def __init__(self, *, fail: bool = False) -> None:
        super().__init__(tool_names=["web_search"], results={"web_search": "[1] Result\nhttps://a"})
        self._fail = fail

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        if self._fail:
            self.calls.append((name, arguments))
            raise RuntimeError("backend down")
        return await super().call_tool(name, arguments)

    def take_last_hits(self) -> list[SearchHit]:
        return [SearchHit(url="https://a", title="A", raw={})]


def _search_call(call_id: str, query: str) -> tuple[str, str, str]:
    return (call_id, "web_search", json.dumps({"query": query}))


def _tool_message(messages: list[dict[str, Any]], call_id: str) -> dict[str, Any]:
    return next(m for m in messages if m.get("role") == "tool" and m.get("tool_call_id") == call_id)


@pytest.mark.asyncio
async def test_max_uses_refuses_a_search_past_the_cap_with_a_tool_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cap is a spend control, so it applies to a format with no native error shape.

    Two searches in one round with one left: the second is refused, and the refusal
    reaches the model as the ``[tool error]`` string this format already uses for a
    failed tool, since there is no ``web_search_tool_result`` to send.
    """
    responses = iter(
        [
            _completion(finish="tool_calls", tool_calls=[_search_call("c1", "first"), _search_call("c2", "second")]),
            _completion(finish="stop", content="done"),
        ]
    )
    captured_messages: list[list[dict[str, Any]]] = []

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        captured_messages.append(kwargs["messages"])
        return next(responses)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    pool = _FakeSearchPool()

    await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}]},
        pool=cast(Any, pool),
        max_iterations=5,
        use_budget=_use_budget(1),
    )

    assert pool.calls == [("web_search", {"query": "first"})]
    assert _tool_message(captured_messages[1], "c2")["content"] == "[tool error] max_uses_exceeded"


@pytest.mark.asyncio
async def test_stream_max_uses_refuses_a_search_past_the_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_messages: list[list[dict[str, Any]]] = []
    streams = iter(
        [
            [
                _chunk(tool_calls=[(0, "c1", "web_search", '{"query": "first"}')]),
                _chunk(tool_calls=[(1, "c2", "web_search", '{"query": "second"}')]),
                _chunk(finish="tool_calls"),
            ],
            [_chunk(content="done"), _chunk(finish="stop")],
        ]
    )

    async def fake_acompletion(**kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        captured_messages.append(kwargs["messages"])

        async def gen() -> AsyncIterator[ChatCompletionChunk]:
            for chunk in next(streams):
                yield chunk

        return gen()

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    pool = _FakeSearchPool()

    async for _ in mcp_tool_loop_stream(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}]},
        pool=cast(Any, pool),
        max_iterations=5,
        use_budget=_use_budget(1),
    ):
        pass

    assert pool.calls == [("web_search", {"query": "first"})]
    assert _tool_message(captured_messages[1], "c2")["content"] == "[tool error] max_uses_exceeded"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non-streaming", "streaming"])
async def test_a_search_past_max_uses_is_no_longer_offered_while_other_tools_are(
    monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    """Once its cap is used up, later rounds leave the search out; the other gateway tool and the caller's stay."""
    sent: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any) -> Any:
        sent.append(kwargs)
        if len(sent) == 1:
            call = (0, "c1", "web_search", '{"query": "first"}')
        elif len(sent) == 2:
            call = (0, "c2", "fetch_url", "{}")
        else:
            return _async_iter(_chunk(content="done", finish="stop")) if stream else _completion(finish="stop")
        if stream:
            return _async_iter(_chunk(tool_calls=[call]), _chunk(finish="tool_calls"))
        return _completion(finish="tool_calls", tool_calls=[(call[1], call[2], call[3])])

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    caller_tool = {"type": "function", "function": {"name": "lookup", "parameters": {}}}
    completion_kwargs = {"model": "fake", "messages": [{"role": "user", "content": "go"}], "tools": [caller_tool]}
    pool = _FakePool(tool_names=["web_search", "fetch_url"])

    if stream:
        async for _ in mcp_tool_loop_stream(
            completion_kwargs=completion_kwargs, pool=pool, max_iterations=10, use_budget=_use_budget(1)
        ):
            pass
    else:
        await mcp_tool_loop(
            completion_kwargs=completion_kwargs, pool=pool, max_iterations=10, use_budget=_use_budget(1)
        )

    assert [_offers(kwargs, "web_search") for kwargs in sent] == [True, False, False]
    assert all(_offers(kwargs, "fetch_url") and _offers(kwargs, "lookup") for kwargs in sent)
    assert all(kwargs["messages"][-1].get("content") != FINAL_ROUND_NOTE for kwargs in sent), "no round is the last"
    note = {"role": "user", "content": spent_tools_note(frozenset({"web_search"}))}
    assert [kwargs["messages"][-1] == note for kwargs in sent] == [False, True, True]


@pytest.mark.asyncio
async def test_a_round_after_every_gateway_tool_used_up_its_cap_keeps_the_callers_tools_going(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the caller's own tools on offer, the round after the cap is not the last: only the search is gone."""
    sent: list[dict[str, Any]] = []
    responses = iter(
        [
            _completion(finish="tool_calls", tool_calls=[_search_call("c1", "q")]),
            _completion(finish="tool_calls", tool_calls=[("c2", "lookup", "{}")]),
        ]
    )

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        sent.append(kwargs)
        return next(responses)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    caller_tool = {"type": "function", "function": {"name": "lookup", "parameters": {}}}
    result = await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}], "tools": [caller_tool]},
        pool=cast(Any, _FakeSearchPool()),
        max_iterations=10,
        use_budget=_use_budget(1),
    )

    assert [_offers(kwargs, "web_search") for kwargs in sent] == [True, False]
    assert _offers(sent[1], "lookup")
    assert sent[1]["messages"][-1] == {"role": "user", "content": spent_tools_note(frozenset({"web_search"}))}
    assert [cast(Any, call).function.name for call in result.choices[0].message.tool_calls or []] == ["lookup"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non-streaming", "streaming"])
async def test_a_round_after_every_gateway_tool_used_up_its_cap_is_the_last(
    monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    """A model that keeps searching past ``max_uses`` gets one more round, which ends as the answer (#3183)."""
    sent: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any) -> Any:
        sent.append(kwargs)
        call_id = f"c{len(sent)}"
        if stream:
            return _async_iter(
                _chunk(tool_calls=[(0, call_id, "web_search", '{"query": "q"}')]), _chunk(finish="tool_calls")
            )
        return _completion(finish="tool_calls", tool_calls=[_search_call(call_id, "q")])

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    completion_kwargs = {"model": "fake", "messages": [{"role": "user", "content": "go"}]}
    pool = _FakeSearchPool()

    if stream:
        async for _ in mcp_tool_loop_stream(
            completion_kwargs=completion_kwargs, pool=cast(Any, pool), max_iterations=10, use_budget=_use_budget(2)
        ):
            pass
    else:
        result = await mcp_tool_loop(
            completion_kwargs=completion_kwargs, pool=cast(Any, pool), max_iterations=10, use_budget=_use_budget(2)
        )
        assert result.choices[0].finish_reason == "stop"
        assert not result.choices[0].message.tool_calls

    assert [_offers(kwargs, "web_search") for kwargs in sent] == [True, True, False]
    assert sent[2]["messages"][-1] == {"role": "user", "content": FINAL_ROUND_NOTE}
    assert len(pool.calls) == 2


@pytest.mark.asyncio
async def test_a_round_that_declares_no_tools_drops_parallel_tool_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """OpenAI answers 400 to ``parallel_tool_calls`` without ``tools``, which the round after the cap would send."""
    sent: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        sent.append(kwargs)
        if len(sent) == 1:
            return _completion(finish="tool_calls", tool_calls=[_search_call("c1", "q")])
        return _completion(finish="stop", content="done")

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    await mcp_tool_loop(
        completion_kwargs={
            "model": "fake",
            "messages": [{"role": "user", "content": "go"}],
            "parallel_tool_calls": False,
        },
        pool=cast(Any, _FakeSearchPool()),
        max_iterations=5,
        use_budget=_use_budget(1),
    )

    assert sent[0]["parallel_tool_calls"] is False
    assert "tools" not in sent[1]
    assert "parallel_tool_calls" not in sent[1]


@pytest.mark.asyncio
async def test_a_tool_choice_naming_a_used_up_search_is_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    """``max_uses: 0`` leaves the search out of the first round, and a choice naming it would force a missing tool."""
    sent: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        sent.append(kwargs)
        return _completion(finish="stop", content="done")

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    await mcp_tool_loop(
        completion_kwargs={
            "model": "fake",
            "messages": [{"role": "user", "content": "go"}],
            "tool_choice": {"type": "function", "function": {"name": "web_search"}},
        },
        pool=_FakePool(tool_names=["web_search", "fetch_url"]),
        max_iterations=5,
        use_budget=_use_budget(0),
    )

    [kwargs] = sent
    assert not _offers(kwargs, "web_search")
    assert _offers(kwargs, "fetch_url")
    assert "tool_choice" not in kwargs


@pytest.mark.parametrize(
    ("choice", "expected"),
    [
        (
            {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "required",
                    "tools": [
                        {"type": "function", "function": {"name": "web_search"}},
                        {"type": "function", "function": {"name": "fetch_url"}},
                    ],
                },
            },
            {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "required",
                    "tools": [
                        {"type": "function", "function": {"name": "fetch_url"}},
                    ],
                },
            },
        ),
        (
            {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "web_search"}]},
            "none",
        ),
        (
            {"type": "tool", "name": "web_search", "disable_parallel_tool_use": True},
            {"type": "auto", "disable_parallel_tool_use": True},
        ),
        ({"type": "function", "function": {"name": "web_search"}}, None),
        (
            {"type": "function", "function": {"name": "fetch_url"}},
            {"type": "function", "function": {"name": "fetch_url"}},
        ),
        ("required", "required"),
    ],
    ids=["chat-allowed-tools", "responses-allowed-tools", "messages-named", "chat-named", "other-tool", "required"],
)
def test_a_tool_choice_loses_the_tools_its_round_withholds(choice: Any, expected: Any) -> None:
    assert _without_withheld(choice, lambda name: name == "web_search") == expected


@pytest.mark.asyncio
async def test_max_uses_is_not_spent_by_a_failed_search(monkeypatch: pytest.MonkeyPatch) -> None:
    """A search that errored was never billed, so it does not consume the cap.

    ``max_tool_iterations`` is what bounds a model that keeps retrying a broken
    backend; charging the spend cap for an unbilled call would answer a different
    question than the caller asked.
    """
    responses = iter(
        [
            _completion(finish="tool_calls", tool_calls=[_search_call("c1", "first")]),
            _completion(finish="tool_calls", tool_calls=[_search_call("c2", "second")]),
            _completion(finish="stop", content="done"),
        ]
    )

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        return next(responses)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    pool = _FakeSearchPool(fail=True)

    await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}]},
        pool=cast(Any, pool),
        max_iterations=5,
        use_budget=_use_budget(1),
    )

    assert pool.calls == [("web_search", {"query": "first"}), ("web_search", {"query": "second"})]


@pytest.mark.asyncio
async def test_loop_accumulates_usage_across_iterations(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter(
        [
            _completion(finish="tool_calls", tool_calls=[("c1", "fetch_url", "{}")], prompt=10, completion_tokens=2),
            _completion(finish="stop", content="done", prompt=12, completion_tokens=3),
        ]
    )

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        return next(responses)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    out = await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
        pool=_FakePool(tool_names=["fetch_url"]),
        max_iterations=5,
    )
    assert out.usage is not None
    assert out.usage.prompt_tokens == 22
    assert out.usage.completion_tokens == 5
    assert out.usage.total_tokens == 27


@pytest.mark.asyncio
@pytest.mark.parametrize(("first", "last", "expected"), [(4, 6, 10), (0, None, 0), (None, None, None)])
async def test_loop_accumulates_cached_tokens_across_iterations(
    monkeypatch: pytest.MonkeyPatch, first: int | None, last: int | None, expected: int | None
) -> None:
    responses = iter(
        [
            _completion(
                finish="tool_calls",
                tool_calls=[("c1", "fetch_url", "{}")],
                prompt=10,
                completion_tokens=2,
                cached=first,
            ),
            _completion(finish="stop", content="done", prompt=12, completion_tokens=3, cached=last),
        ]
    )

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        return next(responses)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    out = await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
        pool=_FakePool(tool_names=["fetch_url"]),
        max_iterations=5,
    )
    assert out.usage is not None
    assert reported_cache_read_tokens_of(out.usage) == expected


@pytest.mark.asyncio
async def test_loop_keeps_the_hidden_rounds_usage_when_the_final_round_reports_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unreported = _completion(finish="stop", content="done").model_copy(update={"usage": None})
    responses = iter(
        [
            _completion(
                finish="tool_calls", tool_calls=[("c1", "fetch_url", "{}")], prompt=10, completion_tokens=2, cached=4
            ),
            unreported,
        ]
    )

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        return next(responses)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    out = await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
        pool=_FakePool(tool_names=["fetch_url"]),
        max_iterations=5,
    )
    assert out.usage is not None
    assert (out.usage.prompt_tokens, out.usage.completion_tokens, out.usage.total_tokens) == (10, 2, 12)
    assert out.usage.prompt_tokens_details is not None
    assert out.usage.prompt_tokens_details.cached_tokens == 4


@pytest.mark.asyncio
async def test_loop_adds_every_rounds_provider_searches(monkeypatch: pytest.MonkeyPatch) -> None:
    """A grounded round the loop hid still bills its searches, though the final round ran none."""
    searched = _completion(finish="tool_calls", tool_calls=[("c1", "fetch_url", "{}")], prompt=10, completion_tokens=2)
    assert searched.usage is not None
    searched.usage.server_tool_use = ServerToolUsage(web_search_requests=2)
    responses = iter([searched, _completion(finish="stop", content="done", prompt=12, completion_tokens=3)])

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        return next(responses)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    out = await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
        pool=_FakePool(tool_names=["fetch_url"]),
        max_iterations=5,
    )
    assert out.usage is not None
    assert provider_web_searches_of(out.usage) == 2


@pytest.mark.asyncio
async def test_loop_folds_usage_when_final_completion_has_empty_choices(monkeypatch: pytest.MonkeyPatch) -> None:
    """Accumulated usage must survive a final completion that carries no choices."""
    empty = ChatCompletion(
        id="cmpl-empty",
        choices=[],
        created=0,
        model="fake",
        object="chat.completion",
        usage=CompletionUsage(
            prompt_tokens=12,
            completion_tokens=3,
            total_tokens=15,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=6),
        ),
    )
    responses = iter(
        [
            _completion(
                finish="tool_calls",
                tool_calls=[("c1", "fetch_url", "{}")],
                prompt=10,
                completion_tokens=2,
                cached=4,
            ),
            empty,
        ]
    )

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        return next(responses)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    out = await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
        pool=_FakePool(tool_names=["fetch_url"]),
        max_iterations=5,
    )
    assert out.usage is not None
    assert out.usage.prompt_tokens == 22
    assert out.usage.completion_tokens == 5
    assert out.usage.total_tokens == 27
    assert out.usage.prompt_tokens_details is not None
    assert out.usage.prompt_tokens_details.cached_tokens == 10


@pytest.mark.asyncio
async def test_loop_refuses_an_empty_first_completion_before_locking_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing ran yet, so an empty first answer is a provider failure the attempt walker can fall over on."""
    empty = ChatCompletion(id="cmpl-empty", choices=[], created=0, model="fake", object="chat.completion")

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        return empty

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    locked_in: list[bool] = []

    with pytest.raises(EmptyCompletionError):
        await mcp_tool_loop(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
            pool=_FakePool(tool_names=["fetch_url"]),
            max_iterations=5,
            on_first_response=lambda: locked_in.append(True),
        )
    assert locked_in == []


@pytest.mark.asyncio
async def test_loop_returns_an_empty_completion_after_a_tool_round(monkeypatch: pytest.MonkeyPatch) -> None:
    """Past lock-in an empty answer is returned, carrying the usage of the rounds before it."""
    empty = ChatCompletion(
        id="cmpl-empty",
        choices=[],
        created=0,
        model="fake",
        object="chat.completion",
        usage=CompletionUsage(prompt_tokens=7, completion_tokens=0, total_tokens=7),
    )
    responses = iter(
        [
            _completion(finish="tool_calls", tool_calls=[("c1", "fetch_url", "{}")], prompt=10, completion_tokens=2),
            empty,
        ]
    )

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        return next(responses)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    pool = _FakePool(tool_names=["fetch_url"])
    locked_in: list[bool] = []

    out = await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
        pool=pool,
        max_iterations=5,
        on_first_response=lambda: locked_in.append(True),
    )

    assert out.choices == []
    assert pool.calls == [("fetch_url", {})]
    assert locked_in == [True]
    assert out.usage is not None
    assert (out.usage.prompt_tokens, out.usage.completion_tokens, out.usage.total_tokens) == (17, 2, 19)


@pytest.mark.asyncio
async def test_loop_preserves_cached_tokens_when_final_iteration_lacks_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cached tokens from earlier iterations survive even if the last completion
    carries no prompt_tokens_details: _fold_usage creates the sub-object."""
    responses = iter(
        [
            _completion(
                finish="tool_calls",
                tool_calls=[("c1", "fetch_url", "{}")],
                prompt=10,
                completion_tokens=2,
                cached=4,
            ),
            # Final iteration has usage but no prompt_tokens_details (cached=0).
            _completion(finish="stop", content="done", prompt=12, completion_tokens=3, cached=0),
        ]
    )

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        return next(responses)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    out = await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
        pool=_FakePool(tool_names=["fetch_url"]),
        max_iterations=5,
    )
    assert out.usage is not None
    assert out.usage.prompt_tokens_details is not None
    assert out.usage.prompt_tokens_details.cached_tokens == 4


@pytest.mark.asyncio
async def test_a_tool_call_on_the_last_round_ends_as_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """A provider that declares the conversation's tools anyway (Bedrock) lets the model call one on the last round."""

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        return _completion(finish="tool_calls", content="So far: 4.", tool_calls=[("c", "fetch_url", "{}")])

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    pool = _FakePool(tool_names=["fetch_url"])

    out = await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
        pool=pool,
        max_iterations=2,
    )

    assert len(pool.calls) == 1
    assert out.choices[0].message.content == "So far: 4."
    assert out.choices[0].message.tool_calls is None
    assert out.choices[0].finish_reason == "stop"


@pytest.mark.asyncio
async def test_loop_foreign_tool_returns_to_caller_without_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        return _completion(finish="tool_calls", tool_calls=[("c", "user_tool", "{}")])

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    pool = _FakePool(tool_names=["fetch_url"])  # doesn't own user_tool
    out = await mcp_tool_loop(
        completion_kwargs={
            "model": "fake",
            "messages": [{"role": "user", "content": "go"}],
            "tools": [{"type": "function", "function": {"name": "user_tool", "parameters": {}}}],
        },
        pool=pool,
        max_iterations=5,
    )
    assert out.choices[0].finish_reason == "tool_calls"
    assert pool.calls == []


@pytest.mark.asyncio
async def test_loop_hides_a_gateway_tool_call_cut_off_by_the_token_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A round cut off mid-call returns the caller's own calls, without the gateway's, which it never declared."""

    client_call = ChatCompletionMessageCustomToolCall(
        id="u", type="custom", custom=Custom(name="apply_patch", input="x")
    )

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        out = _completion(finish="length", tool_calls=[("c", CODE_EXECUTION_TOOL_NAME, '{"code": "prices = [19.1')])
        out.choices[0].message.tool_calls = [client_call, *(out.choices[0].message.tool_calls or [])]
        return out

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    pool = _FakePool(tool_names=[CODE_EXECUTION_TOOL_NAME])
    out = await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
        pool=pool,
        max_iterations=3,
    )
    assert out.choices[0].finish_reason == "length"
    assert out.choices[0].message.tool_calls == [client_call]
    assert pool.calls == []


@pytest.mark.asyncio
async def test_loop_returns_a_custom_call_beside_a_gateway_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """A custom call is the caller's, so a round that also calls a gateway tool runs it and returns the custom call."""

    client_call = ChatCompletionMessageCustomToolCall(
        id="u", type="custom", custom=Custom(name="apply_patch", input="x")
    )

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        out = _completion(finish="tool_calls", tool_calls=[("c", "fetch_url", "{}")])
        out.choices[0].message.tool_calls = [client_call, *(out.choices[0].message.tool_calls or [])]
        return out

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})
    out = await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
        pool=pool,
        max_iterations=3,
    )
    assert out.choices[0].finish_reason == "tool_calls"
    assert out.choices[0].message.tool_calls == [client_call]
    assert pool.calls == [("fetch_url", {})]


@pytest.mark.asyncio
async def test_loop_handles_duck_typed_tool_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: ensure the loop dispatches tool_calls produced by *any* SDK whose
    function-tool-call class isn't the one any_llm aliases. The OpenAI SDK returns
    its own class; an isinstance check against any_llm's class would silently skip
    every call. The loop must duck-type."""

    from types import SimpleNamespace

    sdk_tool_call = SimpleNamespace(
        id="call_alien",
        type="function",
        function=SimpleNamespace(name="fetch_url", arguments='{"u":"x"}'),
    )
    first = _completion(finish="tool_calls")
    # Replace the test helper's any_llm-typed tool_calls with a foreign-class duck-typed object.
    first.choices[0].message.tool_calls = cast(Any, [sdk_tool_call])

    responses = iter([first, _completion(finish="stop", content="done")])

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        return next(responses)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})
    out = await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "fetch"}]},
        pool=pool,
        max_iterations=5,
    )
    assert out.choices[0].finish_reason == "stop"
    assert pool.calls == [("fetch_url", {"u": "x"})], "loop must execute duck-typed function tool_calls"


_LEAKY_ERROR = "GET https://search.internal/v1?api_key=sk-live-secret failed"


def _capture_warnings(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    """Record each warning the tool loop logs, with the ``extra`` it carries."""
    logged: list[tuple[Any, ...]] = []

    def capture(message: str, *args: Any, extra: dict[str, Any] | None = None) -> None:
        logged.append((message % args, extra))

    monkeypatch.setattr(logger, "warning", capture)
    return logged


@pytest.mark.asyncio
async def test_loop_tool_execution_failure_appears_as_tool_message(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter(
        [
            _completion(finish="tool_calls", tool_calls=[("c", "fetch_url", "{}")]),
            _completion(finish="stop", content="recovered"),
        ]
    )
    captured: list[list[dict[str, Any]]] = []

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        captured.append(kwargs["messages"])
        return next(responses)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    logged = _capture_warnings(monkeypatch)
    raised = RuntimeError(_LEAKY_ERROR)

    class FailingPool(_FakePool):
        async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
            raise raised

    pool = FailingPool(tool_names=["fetch_url"])
    out = await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
        pool=pool,
        max_iterations=5,
    )
    assert out.choices[0].message.content == "recovered"
    tool_msg = captured[1][-1]
    assert tool_msg["role"] == "tool"
    # The exception's text can carry a credential, so neither the model nor the log sees it.
    assert tool_msg["content"] == "[tool error] Gateway tool execution failed"
    assert logged == [("Gateway tool execution failed: fetch_url", {"error_type": type(raised).__name__})]
    assert "sk-live-secret" not in str(captured) + str(logged)


@pytest.mark.parametrize(("raw", "expected"), [(None, {}), ("", {}), ("  \n", {}), ('{"u": "x"}', {"u": "x"})])
def test_empty_or_object_arguments_parse(raw: str | None, expected: dict[str, Any]) -> None:
    assert parse_tool_arguments("fetch_url", raw) == expected


@pytest.mark.parametrize("raw", ['{"u": "x"', '["x"]', "null", '"x"', "1", "true"])
def test_arguments_that_are_not_a_json_object_do_not_parse(raw: str) -> None:
    assert parse_tool_arguments("fetch_url", raw) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", ['{"u": "x"', '["x"]', "null"])
async def test_loop_refuses_a_call_whose_arguments_are_not_a_json_object(
    monkeypatch: pytest.MonkeyPatch, arguments: str
) -> None:
    responses = iter(
        [
            _completion(finish="tool_calls", tool_calls=[("c", "fetch_url", arguments)]),
            _completion(finish="stop", content="recovered"),
        ]
    )
    captured: list[list[dict[str, Any]]] = []

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        captured.append(kwargs["messages"])
        return next(responses)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    logged = _capture_warnings(monkeypatch)

    pool = _FakePool(tool_names=["fetch_url"])
    out = await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
        pool=pool,
        max_iterations=5,
    )

    assert out.choices[0].message.content == "recovered"
    assert pool.calls == []
    assert captured[1][-1] == {"role": "tool", "tool_call_id": "c", "content": INVALID_ARGUMENTS_ERROR}
    assert logged == [("Tool call arguments are not a JSON object; not running fetch_url", None)]


@pytest.mark.asyncio
async def test_stream_loop_refuses_a_call_whose_arguments_are_cut_off(monkeypatch: pytest.MonkeyPatch) -> None:
    iter_streams = iter(
        [
            _async_iter(
                _chunk(tool_calls=[(0, "call_1", "fetch_url", '{"u": ')]),
                _chunk(finish="tool_calls"),
            ),
            _async_iter(_chunk(content="all done", finish="stop")),
        ]
    )
    captured: list[list[dict[str, Any]]] = []

    async def fake_acompletion(**kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        captured.append(kwargs["messages"])
        return next(iter_streams)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    pool = _FakePool(tool_names=["fetch_url"])
    async for _ in mcp_tool_loop_stream(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
        pool=pool,
        max_iterations=5,
    ):
        pass

    assert pool.calls == []
    assert captured[1][-1] == {"role": "tool", "tool_call_id": "call_1", "content": INVALID_ARGUMENTS_ERROR}


# ---------- streaming loop ----------


async def _async_iter(*chunks: ChatCompletionChunk) -> AsyncIterator[ChatCompletionChunk]:
    for c in chunks:
        yield c


@pytest.mark.asyncio
async def test_stream_loop_passes_chunks_through_and_terminates(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_acompletion(**kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        return _async_iter(_chunk(content="hi"), _chunk(content=" there", finish="stop"))

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    pieces = [
        c.choices[0].delta.content if c.choices else None
        async for c in mcp_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}]},
            pool=_FakePool(tool_names=[]),
            max_iterations=3,
        )
    ]
    assert pieces == ["hi", " there"]


@pytest.mark.asyncio
async def test_stream_loop_runs_mcp_tool_and_continues(monkeypatch: pytest.MonkeyPatch) -> None:
    """Intermediate ``tool_calls`` terminal chunks are dropped — forwarding them
    would make OpenAI-compatible clients stop reading before the final answer.

    See ``mcp_tool_loop_stream`` docstring for the rationale.
    """
    iter_streams = iter(
        [
            _async_iter(
                _chunk(tool_calls=[(0, "call_1", "fetch_url", "{}")]),
                _chunk(finish="tool_calls"),
            ),
            _async_iter(_chunk(content="all done", finish="stop")),
        ]
    )

    async def fake_acompletion(**kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        return next(iter_streams)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})
    finishes = [
        c.choices[0].finish_reason
        async for c in mcp_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
            pool=pool,
            max_iterations=5,
        )
        if c.choices and c.choices[0].finish_reason
    ]
    # Only the final iteration's `stop` is forwarded; the intermediate
    # `tool_calls` terminal is suppressed.
    assert finishes == ["stop"]
    assert pool.calls == [("fetch_url", {})]


@pytest.mark.asyncio
async def test_stream_a_tool_call_on_the_last_round_ends_as_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_acompletion(**kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        return _async_iter(
            _chunk(content="So far: 4."),
            _chunk(tool_calls=[(0, "call_1", "fetch_url", "{}")]),
            _chunk(finish="tool_calls"),
        )

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})

    chunks = [
        c
        async for c in mcp_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
            pool=pool,
            max_iterations=2,
        )
    ]

    assert pool.calls == [("fetch_url", {})]
    assert [c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason] == ["stop"]
    assert not any(c.choices and c.choices[0].delta.tool_calls for c in chunks)


def _activity_of(chunks: list[ChatCompletionChunk]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for c in chunks:
        extra = getattr(c, mcp_loop_module.TOOL_ACTIVITY_FIELD, None)
        if extra is not None:
            out.append(extra)
    return out


def _two_round_acompletion(monkeypatch: pytest.MonkeyPatch) -> None:
    iter_streams = iter(
        [
            _async_iter(
                _chunk(tool_calls=[(0, "call_1", "fetch_url", '{"u": 1}')]),
                _chunk(finish="tool_calls"),
            ),
            _async_iter(_chunk(content="all done", finish="stop")),
        ]
    )

    async def fake_acompletion(**kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        return next(iter_streams)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)


@pytest.mark.asyncio
async def test_stream_loop_reports_gateway_tool_activity_when_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    _two_round_acompletion(monkeypatch)
    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})

    chunks = [
        c
        async for c in mcp_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
            pool=pool,
            max_iterations=5,
            emit_activity=True,
        )
    ]

    assert _activity_of(chunks) == [
        {"type": "tool_call", "id": "call_1", "name": "fetch_url", "arguments": '{"u": 1}'},
        {
            "type": "tool_result",
            "id": "call_1",
            "name": "fetch_url",
            "content": "ok",
            "truncated": False,
            "is_error": False,
        },
    ]
    # Activity chunks carry no text and no finish reason, so the answer is unchanged.
    assert [c.choices[0].delta.content for c in chunks if c.choices and c.choices[0].delta.content] == ["all done"]
    assert [c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason] == ["stop"]


@pytest.mark.asyncio
async def test_stream_loop_reports_each_result_before_the_next_call_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    iter_streams = iter(
        [
            _async_iter(
                _chunk(tool_calls=[(0, "call_1", "fetch_url", "{}"), (1, "call_2", "fetch_url", "{}")]),
                _chunk(finish="tool_calls"),
            ),
            _async_iter(_chunk(content="all done", finish="stop")),
        ]
    )

    async def fake_acompletion(**kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        return next(iter_streams)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    chunks = [
        c
        async for c in mcp_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
            pool=_FakePool(tool_names=["fetch_url"]),
            max_iterations=5,
            emit_activity=True,
        )
    ]

    assert [(a["type"], a["id"]) for a in _activity_of(chunks)] == [
        ("tool_call", "call_1"),
        ("tool_result", "call_1"),
        ("tool_call", "call_2"),
        ("tool_result", "call_2"),
    ]


@pytest.mark.asyncio
async def test_stream_loop_flags_a_failed_gateway_tool_in_its_activity(monkeypatch: pytest.MonkeyPatch) -> None:
    _two_round_acompletion(monkeypatch)
    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "[tool error] boom"})

    chunks = [
        c
        async for c in mcp_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
            pool=pool,
            max_iterations=5,
            emit_activity=True,
        )
    ]

    assert _activity_of(chunks)[1]["is_error"] is True


@pytest.mark.asyncio
async def test_stream_loop_truncates_a_long_tool_result_in_its_activity(monkeypatch: pytest.MonkeyPatch) -> None:
    _two_round_acompletion(monkeypatch)
    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "x" * 20_000})

    chunks = [
        c
        async for c in mcp_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
            pool=pool,
            max_iterations=5,
            emit_activity=True,
        )
    ]

    result = _activity_of(chunks)[1]
    assert len(result["content"]) == 8_000
    assert result["truncated"] is True


@pytest.mark.asyncio
async def test_stream_loop_keeps_gateway_tool_activity_off_the_wire_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _two_round_acompletion(monkeypatch)
    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})

    chunks = [
        c
        async for c in mcp_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
            pool=pool,
            max_iterations=5,
        )
    ]

    assert _activity_of(chunks) == []


def _usage_only_chunk(usage: CompletionUsage) -> ChatCompletionChunk:
    """The ``include_usage`` chunk OpenAI sends after the finish chunk: usage, no choices."""
    return ChatCompletionChunk(id="x", choices=[], created=0, model="fake", object="chat.completion.chunk", usage=usage)


def _round_end(finish: _FinishReason, usage: CompletionUsage, *, trailing: bool) -> list[ChatCompletionChunk]:
    if trailing:
        return [_chunk(finish=finish), _usage_only_chunk(usage)]
    return [_chunk(finish=finish, usage=usage)]


@pytest.mark.asyncio
@pytest.mark.parametrize("trailing", [True, False], ids=["usage-only-chunk", "usage-on-finish-chunk"])
@pytest.mark.parametrize("cached_tokens", [30, 0, None])
async def test_stream_loop_accumulates_usage_across_rounds(
    monkeypatch: pytest.MonkeyPatch, trailing: bool, cached_tokens: int | None
) -> None:
    """Each round reports its own usage, but the client sees one report for the loop:
    the last chunk, carrying the sum across rounds, so a multi-round tool call is not
    billed for the last round alone (otari#1772), cache writes included. OpenAI and
    any-llm's Anthropic adapter report usage on a trailing chunk with no choices;
    some providers put it on the finish chunk itself."""
    round_one = CompletionUsage(
        prompt_tokens=100,
        completion_tokens=20,
        total_tokens=120,
        prompt_tokens_details=PromptTokensDetails(
            cached_tokens=cached_tokens,
            cache_write_tokens=40,
            cache_creation_token_details=CacheCreationTokenDetails(ephemeral_1h_input_tokens=40),
        ),
        completion_tokens_details=CompletionTokensDetails(reasoning_tokens=12, image_tokens=6),
        server_tool_use=ServerToolUsage(web_search_requests=2),
    )
    round_two = CompletionUsage(
        prompt_tokens=140,
        completion_tokens=5,
        total_tokens=145,
        server_tool_use=ServerToolUsage(web_search_requests=1),
    )
    iter_streams = iter(
        [
            _async_iter(
                _chunk(tool_calls=[(0, "call_1", "fetch_url", "{}")]),
                *_round_end("tool_calls", round_one, trailing=trailing),
            ),
            _async_iter(
                _chunk(content="all done"),
                *_round_end("stop", round_two, trailing=trailing),
            ),
        ]
    )

    async def fake_acompletion(**kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        return next(iter_streams)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})
    chunks = [
        c
        async for c in mcp_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
            pool=pool,
            max_iterations=5,
        )
    ]

    usages = [c.usage for c in chunks if c.usage is not None]
    assert len(usages) == 1, "one usage report reaches the client for the whole loop"
    assert chunks[-1].usage is usages[0]
    assert [c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason] == ["stop"]
    assert usages[0].prompt_tokens == 240
    assert usages[0].completion_tokens == 25
    assert usages[0].total_tokens == 265
    assert usages[0].prompt_tokens_details is not None
    assert reported_cache_read_tokens_of(usages[0]) == cached_tokens
    assert usages[0].prompt_tokens_details.cache_write_tokens == 40
    assert cache_write_1h_tokens_of(usages[0]) == 40
    assert reasoning_tokens_of(usages[0]) == 12
    assert image_output_tokens_of(usages[0]) == 6
    assert provider_web_searches_of(usages[0]) == 3


@pytest.mark.asyncio
async def test_stream_loop_forwards_terminal_when_model_emits_foreign_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the model asks for a *foreign* tool, the loop terminates and the
    terminal ``tool_calls`` chunk MUST reach the client so they know to dispatch.
    """
    iter_streams = iter(
        [
            _async_iter(
                _chunk(tool_calls=[(0, "call_1", "user_tool", "{}")]),
                _chunk(finish="tool_calls"),
            ),
        ]
    )

    async def fake_acompletion(**kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        return next(iter_streams)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    pool = _FakePool(tool_names=["fetch_url"])  # doesn't own user_tool
    finishes = [
        c.choices[0].finish_reason
        async for c in mcp_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
            pool=pool,
            max_iterations=5,
        )
        if c.choices and c.choices[0].finish_reason
    ]
    assert finishes == ["tool_calls"]
    assert pool.calls == []


@pytest.mark.asyncio
async def test_loop_mixed_tools_executes_mcp_and_returns_only_foreign(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-streaming variant: if the model emits a mix of MCP and foreign
    tool_calls, the loop executes the MCP subset internally and filters those
    out of the returned completion. The caller only sees what they can
    themselves dispatch.
    """
    only_completion = _completion(
        finish="tool_calls",
        tool_calls=[
            ("mcp_id", "fetch_url", "{}"),
            ("user_id", "user_tool", "{}"),
        ],
    )

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        return only_completion

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})
    out = await mcp_tool_loop(
        completion_kwargs={
            "model": "fake",
            "messages": [{"role": "user", "content": "go"}],
            "tools": [{"type": "function", "function": {"name": "user_tool", "parameters": {}}}],
        },
        pool=pool,
        max_iterations=5,
    )
    # MCP subset was executed internally.
    assert pool.calls == [("fetch_url", {})]
    # Returned completion only carries the foreign call for the client.
    remaining = out.choices[0].message.tool_calls or []
    remaining_names = [tc.function.name for tc in remaining if hasattr(tc, "function")]
    assert remaining_names == ["user_tool"]


# ---------- on_first_response lock-in signal ----------
#
# These tests pin the contract the attempt walker uses to decide when a
# tool-loop attempt has "committed" to a provider.
# The route handler MUST be able to tell apart:
#   * the first upstream acompletion raised → free to fall back to the next
#     attempt with a clean conversation slate
#   * the first upstream acompletion returned → request is locked in;
#     downstream failures must surface, not swap providers


@pytest.mark.asyncio
async def test_loop_on_first_response_fires_once_after_first_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """Callback fires exactly once, immediately after the first acompletion
    returns — before MCP execution, before later rounds. Multi-round loops
    must not double-fire."""
    responses = iter(
        [
            _completion(finish="tool_calls", tool_calls=[("c1", "fetch_url", "{}")]),
            _completion(finish="stop", content="done"),
        ]
    )

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        return next(responses)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    invocations: list[int] = []

    def _on_first() -> None:
        invocations.append(1)

    await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
        pool=_FakePool(tool_names=["fetch_url"]),
        max_iterations=5,
        on_first_response=_on_first,
    )
    # Two rounds (tool_calls then stop) — callback must still only fire on round 1.
    assert invocations == [1]


@pytest.mark.asyncio
async def test_loop_on_first_response_not_called_when_first_acompletion_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the first acompletion raises (auth, billing, network), the callback
    must NOT fire — the route handler relies on this to decide whether
    fallback to the next attempt is safe."""

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        raise RuntimeError("simulated upstream auth error")

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    invocations: list[int] = []

    def _on_first() -> None:
        invocations.append(1)

    with pytest.raises(RuntimeError):
        await mcp_tool_loop(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
            pool=_FakePool(tool_names=["fetch_url"]),
            max_iterations=5,
            on_first_response=_on_first,
        )
    assert invocations == []


@pytest.mark.asyncio
async def test_loop_on_first_response_fires_before_second_round_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If round 1 succeeds and round 2 raises, callback fired on round 1.
    The route handler sees ``locked_in=True`` and surfaces the round-2
    failure as an error rather than falling back — that's the "no silent
    swap mid-loop" guarantee."""
    state = {"round": 0}

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        state["round"] += 1
        if state["round"] == 1:
            return _completion(finish="tool_calls", tool_calls=[("c1", "fetch_url", "{}")])
        raise RuntimeError("simulated upstream 5xx on round 2")

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    invocations: list[int] = []

    def _on_first() -> None:
        invocations.append(1)

    with pytest.raises(RuntimeError):
        await mcp_tool_loop(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
            pool=_FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"}),
            max_iterations=5,
            on_first_response=_on_first,
        )
    # Callback fired exactly once on round 1, even though round 2 failed.
    assert invocations == [1]


class _RoundGate:
    """Answers each round's hold in turn, admitting any round past its answers, and records what each was asked."""

    def __init__(self, *answers: bool) -> None:
        self._answers = list(answers)
        self.asked: list[int] = []
        self.written: list[int | None] = []

    async def admit(self, prompt_chars: int, output_tokens: int | None) -> bool:
        self.asked.append(prompt_chars)
        self.written.append(output_tokens)
        return self._answers.pop(0) if self._answers else True


def _offers(kwargs: dict[str, Any], name: str) -> bool:
    return any((tool.get("function") or {}).get("name") == name for tool in kwargs.get("tools") or [])


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non-streaming", "streaming"])
async def test_a_round_the_budget_cannot_hold_is_the_last_and_offers_no_gateway_tool(
    monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    """Round 2 fits its hold and round 3 does not, so round 3 answers without the gateway's tools and ends the loop."""
    sent: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any) -> Any:
        sent.append(kwargs)
        call_id = f"c{len(sent)}"
        if stream:
            if _offers(kwargs, "fetch_url"):
                return _async_iter(_chunk(tool_calls=[(0, call_id, "fetch_url", "{}")]), _chunk(finish="tool_calls"))
            return _async_iter(_chunk(content="done", finish="stop"))
        if _offers(kwargs, "fetch_url"):
            return _completion(finish="tool_calls", tool_calls=[(call_id, "fetch_url", "{}")])
        return _completion(finish="stop", content="done")

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    gate = _RoundGate(True, False)
    completion_kwargs = {"model": "fake", "messages": [{"role": "user", "content": "go"}]}
    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "x" * 1000})

    if stream:
        async for _ in mcp_tool_loop_stream(
            completion_kwargs=completion_kwargs, pool=pool, max_iterations=10, round_gate=gate
        ):
            pass
    else:
        await mcp_tool_loop(completion_kwargs=completion_kwargs, pool=pool, max_iterations=10, round_gate=gate)

    assert [_offers(kwargs, "fetch_url") for kwargs in sent] == [True, True, False]
    assert len(gate.asked) == 2, "the first round rides on the request's own hold; each later one is held"
    assert gate.asked[0] < gate.asked[1], "each round is held on its own transcript, which grows"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non-streaming", "streaming"])
async def test_a_round_is_held_with_what_the_round_before_wrote(monkeypatch: pytest.MonkeyPatch, stream: bool) -> None:
    """Round 2 is held with round 1's reported output; round 3 with None, since round 2 reported no usage."""
    sent: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any) -> Any:
        sent.append(kwargs)
        call_id = f"c{len(sent)}"
        usage = CompletionUsage(prompt_tokens=10, completion_tokens=700, total_tokens=710) if len(sent) == 1 else None
        if len(sent) == 3:
            return _async_iter(_chunk(content="done", finish="stop")) if stream else _completion(finish="stop")
        if stream:
            return _async_iter(
                _chunk(tool_calls=[(0, call_id, "fetch_url", "{}")]), _chunk(finish="tool_calls", usage=usage)
            )
        completion = _completion(finish="tool_calls", tool_calls=[(call_id, "fetch_url", "{}")])
        completion.usage = usage
        return completion

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    gate = _RoundGate()
    completion_kwargs = {"model": "fake", "messages": [{"role": "user", "content": "go"}]}
    pool = _FakePool(tool_names=["fetch_url"])

    if stream:
        async for _ in mcp_tool_loop_stream(
            completion_kwargs=completion_kwargs, pool=pool, max_iterations=10, round_gate=gate
        ):
            pass
    else:
        await mcp_tool_loop(completion_kwargs=completion_kwargs, pool=pool, max_iterations=10, round_gate=gate)

    assert gate.written == [700, None]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non-streaming", "streaming"])
async def test_a_round_the_budget_cannot_hold_ends_as_the_answer_even_if_the_model_calls_a_tool_anyway(
    monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    """No round runs after the one the budget could not hold, whatever the model asks for in it."""
    sent: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any) -> Any:
        sent.append(kwargs)
        call_id = f"c{len(sent)}"
        if stream:
            return _async_iter(_chunk(tool_calls=[(0, call_id, "fetch_url", "{}")]), _chunk(finish="tool_calls"))
        return _completion(finish="tool_calls", tool_calls=[(call_id, "fetch_url", "{}")])

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    completion_kwargs = {"model": "fake", "messages": [{"role": "user", "content": "go"}]}
    pool = _FakePool(tool_names=["fetch_url"])

    if stream:
        async for _ in mcp_tool_loop_stream(
            completion_kwargs=completion_kwargs, pool=pool, max_iterations=10, round_gate=_RoundGate(False)
        ):
            pass
    else:
        result = await mcp_tool_loop(
            completion_kwargs=completion_kwargs, pool=pool, max_iterations=10, round_gate=_RoundGate(False)
        )
        assert result.choices[0].finish_reason == "stop"
        assert not result.choices[0].message.tool_calls

    assert len(sent) == 2
    assert pool.calls == [("fetch_url", {})], "only the first round's call runs"


@pytest.mark.asyncio
async def test_a_round_counts_an_inline_image_by_what_it_costs_not_its_encoded_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every round resends the image, so its megabyte of base64 would otherwise be held again on each one."""
    sent: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        sent.append(kwargs)
        if len(sent) == 1:
            return _completion(finish="tool_calls", tool_calls=[("c1", "fetch_url", "{}")])
        return _completion(finish="stop", content="done")

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    image = "data:image/png;base64," + "iVBORw0K" * 131_072
    gate = _RoundGate()

    await mcp_tool_loop(
        completion_kwargs={
            "model": "fake",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is this"},
                        {"type": "image_url", "image_url": {"url": image}},
                    ],
                }
            ],
        },
        pool=_FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"}),
        max_iterations=5,
        round_gate=gate,
    )

    [asked] = gate.asked
    assert asked < 10_000 < len(image)


_BASE64 = "iVBORw0K" * 131_072

# The same inline image in each dialect: Chat Completions, Responses, Messages.
_INLINE_IMAGE_PARTS = [
    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_BASE64}"}},
    {"type": "input_image", "image_url": f"data:image/png;base64,{_BASE64}"},
    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _BASE64}},
]
_INLINE_AUDIO_PART = {"type": "input_audio", "input_audio": {"data": _BASE64, "format": "wav"}}

# A round counts an audio clip at the image allowance, as the tool loop has since it gained one.
_INLINE_MEDIA_PARTS = [*_INLINE_IMAGE_PARTS, _INLINE_AUDIO_PART]

# Text that looks encoded, and the file shapes: each is billed by what it holds, not as an image.
_INLINE_FILE_PARTS = [
    {"type": "text", "text": f"data:text/plain;base64,{_BASE64}"},
    {"type": "file", "file": {"file_data": f"data:application/pdf;base64,{_BASE64}"}},
    {"type": "input_file", "file_data": f"data:application/pdf;base64,{_BASE64}"},
    {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": _BASE64}},
]


def test_prompt_chars_of_a_text_only_payload_is_its_serialized_length() -> None:
    """Admission charges text exactly what it charged before the allowance existed."""
    payloads: list[Any] = [
        [{"role": "user", "content": "Hello"}],
        [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
        "Hello",
    ]

    for payload in payloads:
        assert prompt_chars(payload) == len(str(payload))


@pytest.mark.parametrize("part", _INLINE_IMAGE_PARTS)
def test_prompt_chars_counts_an_inline_image_at_a_fixed_allowance(part: dict[str, Any]) -> None:
    messages = [{"role": "user", "content": [part, {"type": "text", "text": "hi"}]}]

    assert prompt_chars(messages) < 10_000 < len(_BASE64)


def test_prompt_chars_counts_inline_audio_at_its_length() -> None:
    """Audio bills by its duration, so a flat allowance would hold far less than the provider charges."""
    assert prompt_chars([_INLINE_AUDIO_PART]) == len(str([_INLINE_AUDIO_PART]))


# A data URL's header names the media type, and the Messages dialect carries it in the part's own field.
_LONG_MEDIA_TYPE = "data:image/" + "x" * 400_000 + ";base64,"
_HEADERED_MEDIA_PARTS = [
    {"type": "image_url", "image_url": {"url": f"{_LONG_MEDIA_TYPE}QQ=="}},
    {"type": "input_image", "image_url": f"{_LONG_MEDIA_TYPE}QQ=="},
    {"type": "image", "source": {"type": "base64", "media_type": _LONG_MEDIA_TYPE, "data": "QQ=="}},
]


@pytest.mark.parametrize("part", _HEADERED_MEDIA_PARTS)
def test_prompt_chars_counts_a_media_type_in_full(part: dict[str, Any]) -> None:
    """A caller controls the media type, so it counts at its length while only the payload takes the allowance."""
    messages = [{"role": "user", "content": [part]}]

    counted = prompt_chars(messages)

    assert counted >= len(_LONG_MEDIA_TYPE)
    assert counted < len(_LONG_MEDIA_TYPE) + 10_000


def test_prompt_chars_counts_a_key_beside_a_payload() -> None:
    """Only the payload is replaced, so a prompt hidden in a sibling key still holds its length."""
    part = {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{_BASE64}"},
        "extra": "x" * 1_000_000,
    }

    messages = [{"role": "user", "content": [part]}]

    assert prompt_chars(messages) >= 1_000_000


def test_prompt_chars_counts_a_base64_source_that_is_not_an_image() -> None:
    """A source labeled text is billed as text, so it keeps its encoded length."""
    part = {"type": "image", "source": {"type": "base64", "media_type": "text/plain", "data": "x" * 1_000_000}}

    messages = [{"role": "user", "content": [part]}]

    assert prompt_chars(messages) >= 1_000_000


def test_prompt_chars_finds_an_image_inside_a_tool_result() -> None:
    """A tool result nests its content one level deeper, and the walker looks one level into it."""
    anthropic_image_part = _INLINE_IMAGE_PARTS[2]
    messages = [
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [anthropic_image_part]}],
        }
    ]

    assert prompt_chars(messages) < 10_000


def test_prompt_chars_counts_each_image_once() -> None:
    """Two images hold twice the allowance, not twice what one of them encodes to."""
    images = [{"type": "input_image", "image_url": f"data:image/png;base64,{_BASE64}"} for _ in range(2)]

    counted = prompt_chars([{"role": "user", "content": images}])

    assert 2 * 6_000 <= counted < 2 * 6_000 + 1_000


def test_prompt_chars_survives_a_non_string_type() -> None:
    """A union-typed value is ordinary JSON, and reading its type must not hash a list or a dict."""
    tools = [{"name": "f", "input_schema": {"type": "object", "properties": {"x": {"type": ["string", "null"]}}}}]
    messages: list[Any] = [{"role": "user", "content": [{"type": ["a"], "n": 1}, {"type": {"k": 1}}]}]

    assert prompt_chars(tools) == len(str(tools))
    assert prompt_chars(messages) == len(str(messages))
    assert _request_chars({"messages": messages, "tools": tools}, "messages") > 0


@pytest.mark.parametrize("part", _INLINE_IMAGE_PARTS)
def test_an_image_shaped_tool_use_input_keeps_its_length(part: dict[str, Any]) -> None:
    """A tool call's input is caller data, not a content block, so an image shape in it hides nothing."""
    messages = [{"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "f", "input": part}]}]

    assert prompt_chars(messages) == len(str(messages)) > len(_BASE64)


def test_an_image_shaped_value_outside_a_content_list_keeps_its_length() -> None:
    """Only a content-block position is an image, so a payload anywhere else still counts at its length."""
    part = _INLINE_IMAGE_PARTS[2]
    payloads: list[Any] = [
        [{"name": "f", "input_schema": {"default": part}}],
        [{"role": "user", "content": "hi", "extra": [part]}],
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t",
                        "content": [{"type": "tool_result", "tool_use_id": "u", "content": [part]}],
                    }
                ],
            }
        ],
    ]

    for payload in payloads:
        assert prompt_chars(payload) == len(str(payload)) > len(_BASE64)


def test_prompt_chars_finds_a_responses_function_call_output_image() -> None:
    """A Responses call output carries its content blocks under ``output`` rather than ``content``."""
    payload: list[Any] = [{"type": "function_call_output", "call_id": "c", "output": [_INLINE_IMAGE_PARTS[1]]}]

    assert prompt_chars(payload) < 10_000 < len(_BASE64)


def test_prompt_chars_does_not_recurse_into_a_deeply_nested_payload() -> None:
    """A caller chooses the nesting depth, so the walk is bounded by position rather than by the payload."""
    nested: Any = {"type": "function_call_output", "call_id": "call_1", "output": [{"type": "text", "text": "deep"}]}
    for _ in range(1200):
        nested = {"type": "function_call_output", "call_id": "call_1", "output": [nested]}

    with_image: list[Any] = [
        {
            "role": "user",
            "content": [
                _INLINE_IMAGE_PARTS[0],
                {"type": "function_call_output", "call_id": "x", "output": [nested]},
            ],
        }
    ]
    text_only: list[Any] = [
        {"role": "user", "content": [{"type": "function_call_output", "call_id": "x", "output": [nested]}]}
    ]

    counted = prompt_chars(with_image)

    assert isinstance(counted, int)
    assert counted > 6_000
    assert prompt_chars(text_only) == len(str(text_only))


@pytest.mark.parametrize("part", _INLINE_FILE_PARTS)
def test_prompt_chars_counts_inline_files_at_their_length(part: dict[str, Any]) -> None:
    assert prompt_chars([part]) == len(str([part]))


def test_prompt_chars_leaves_its_argument_unchanged() -> None:
    """The routes forward the same messages to the provider after admitting against them."""
    payload: list[Any] = [{"role": "user", "content": [_INLINE_IMAGE_PARTS[0], {"type": "text", "text": "hi"}]}]
    before = copy.deepcopy(payload)

    prompt_chars(payload)

    assert payload == before


@pytest.mark.parametrize("part", _INLINE_MEDIA_PARTS)
def test_a_later_round_counts_inline_media_at_a_fixed_allowance(part: dict[str, Any]) -> None:
    kwargs: dict[str, Any] = {"messages": [{"role": "user", "content": [part]}]}

    assert _request_chars(kwargs, "messages") < 10_000 < len(_BASE64)


@pytest.mark.parametrize("part", _INLINE_FILE_PARTS)
def test_a_later_round_counts_text_and_inline_files_at_their_length(part: dict[str, Any]) -> None:
    """Text bills at its length and a PDF by its pages, which an image's allowance can understate many times over."""
    kwargs: dict[str, Any] = {"messages": [{"role": "user", "content": [part]}]}

    assert _request_chars(kwargs, "messages") == len(str(kwargs)) > len(_BASE64)


@pytest.mark.parametrize("part", _INLINE_IMAGE_PARTS)
def test_a_later_round_counts_an_image_shaped_tool_use_input_in_full(part: dict[str, Any]) -> None:
    """Admission counts a tool call's input at its length, so the round resending it must agree."""
    messages: list[Any] = [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "f", "input": part}]}
    ]
    kwargs: dict[str, Any] = {"messages": messages}

    assert prompt_chars(messages) == len(str(messages)) > len(_BASE64)
    assert _request_chars(kwargs, "messages") == len(str(kwargs))


def test_a_later_round_counts_a_tool_schema_in_full() -> None:
    """A tool's schema is not a content block, so an image shape in it keeps the length admission counts."""
    tools = [{"name": "f", "input_schema": {"default": _INLINE_IMAGE_PARTS[2]}}]
    kwargs: dict[str, Any] = {"messages": [{"role": "user", "content": "hi"}], "tools": tools}

    assert _request_chars(kwargs, "messages") == len(str(kwargs)) > len(_BASE64)


@pytest.mark.asyncio
async def test_the_last_round_max_tool_iterations_allows_is_held_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """The loop's own last round resends the transcript and is billed like any other, so it is held too."""
    sent: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        sent.append(kwargs)
        if _offers(kwargs, "fetch_url"):
            return _completion(finish="tool_calls", tool_calls=[(f"c{len(sent)}", "fetch_url", "{}")])
        return _completion(finish="stop", content="done")

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    gate = _RoundGate()

    await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
        pool=_FakePool(tool_names=["fetch_url"], results={"fetch_url": "x" * 1000}),
        max_iterations=3,
        round_gate=gate,
    )

    assert [_offers(kwargs, "fetch_url") for kwargs in sent] == [True, True, False]
    assert len(gate.asked) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non-streaming", "streaming"])
async def test_a_failed_round_carries_the_usage_of_the_rounds_answered_before_it(
    monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    """The provider billed round 1, so its usage outlives round 2's failure, for the failure row to bill."""
    round_one = CompletionUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120)
    calls = {"n": 0}

    async def fake_acompletion(**kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("context length exceeded")
        if stream:
            return _async_iter(
                _chunk(tool_calls=[(0, "c1", "fetch_url", "{}")]), *_round_end("tool_calls", round_one, trailing=True)
            )
        return _completion(
            finish="tool_calls", tool_calls=[("c1", "fetch_url", "{}")], prompt=100, completion_tokens=20
        )

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    completion_kwargs = {"model": "fake", "messages": [{"role": "user", "content": "go"}]}
    pool = _FakePool(tool_names=["fetch_url"])

    with pytest.raises(RuntimeError) as failure:
        if stream:
            async for _ in mcp_tool_loop_stream(completion_kwargs=completion_kwargs, pool=pool, max_iterations=5):
                pass
        else:
            await mcp_tool_loop(completion_kwargs=completion_kwargs, pool=pool, max_iterations=5)

    answered = AnsweredRounds.of(failure.value)
    assert answered is not None
    usage = answered.events[-1].usage if stream else answered.result.usage
    assert (usage.prompt_tokens, usage.completion_tokens) == (100, 20)


@pytest.mark.asyncio
async def test_a_streamed_failure_carries_the_usage_of_every_round_answered_before_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rounds 1 and 2 were billed, so round 3's failure carries their summed usage."""
    each_round = CompletionUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120)
    calls = {"n": 0}

    async def fake_acompletion(**kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("context length exceeded")
        return _async_iter(
            _chunk(tool_calls=[(0, f"c{calls['n']}", "fetch_url", "{}")]),
            *_round_end("tool_calls", each_round, trailing=True),
        )

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    with pytest.raises(RuntimeError) as failure:
        async for _ in mcp_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
            pool=_FakePool(tool_names=["fetch_url"]),
            max_iterations=5,
        ):
            pass

    answered = AnsweredRounds.of(failure.value)
    assert answered is not None
    usage = answered.events[-1].usage
    assert (usage.prompt_tokens, usage.completion_tokens) == (200, 40)


@pytest.mark.asyncio
async def test_loop_omitting_on_first_response_is_backward_compatible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing callers that don't pass on_first_response continue to work."""

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        return _completion(finish="stop", content="ok")

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    out = await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
        pool=_FakePool(tool_names=["fetch_url"]),
        max_iterations=5,
    )
    assert out.choices[0].message.content == "ok"


# ---------- mixed owned + foreign batches, streaming ----------


@pytest.mark.asyncio
async def test_stream_mixed_batch_renumbers_foreign_calls_for_sdk_accumulators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A surviving foreign tool_call is renumbered into a gapless sequence.

    The gateway's own calls are filtered out of the stream, which leaves a hole in the
    upstream numbering. An SDK accumulator indexes its snapshot array by the index it
    is handed, so forwarding a first fragment still numbered 1 makes the official
    OpenAI client raise IndexError. Verified here against that client's own
    accumulator rather than by inspecting indices alone.
    """
    from openai.lib.streaming.chat._completions import ChatCompletionStreamState

    frames = [
        _chunk(
            tool_calls=[
                (0, "call_owned", "fetch_url", '{"u":"x"}'),
                (1, "call_foreign", "user_tool", "{}"),
            ]
        ),
        _chunk(finish="tool_calls"),
    ]

    async def fake_acompletion(**_kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        return _async_iter(*frames)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})
    events = [
        event
        async for event in mcp_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
            pool=cast(Any, pool),
            max_iterations=3,
        )
    ]

    forwarded = [
        (tc.index, tc.function.name if tc.function else None)
        for event in events
        for tc in (event.choices[0].delta.tool_calls or [])
        if event.choices
    ]
    # Only the caller's own tool, and numbered from 0 so the array has no hole.
    assert forwarded == [(0, "user_tool")]

    state = ChatCompletionStreamState(input_tools=[], response_format=type(None))
    for event in events:
        state.handle_chunk(event)
    snapshot = state.current_completion_snapshot.choices[0].message.tool_calls or []
    assert [tc.function.name for tc in snapshot] == ["user_tool"]

    # The gateway's call is still executed: it was hidden, not dropped, which is the
    # same contract the non-streaming loop applies to a mixed batch.
    assert pool.calls == [("fetch_url", {"u": "x"})]


@pytest.mark.asyncio
async def test_stream_terminal_chunk_does_not_leak_a_gateway_tool_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A provider that packs tool_calls and finish_reason into one chunk leaks nothing.

    The terminal chunk is deferred and later forwarded, so deferring the *upstream*
    chunk rather than the rewritten one would undo the filtering for exactly the
    providers any-llm synthesizes streaming for.
    """
    frames = [
        _chunk(
            finish="tool_calls",
            tool_calls=[
                (0, "call_owned", "fetch_url", '{"u":"x"}'),
                (1, "call_foreign", "user_tool", "{}"),
            ],
        ),
    ]

    async def fake_acompletion(**_kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        return _async_iter(*frames)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    pool = _FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"})
    events = [
        event
        async for event in mcp_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
            pool=cast(Any, pool),
            max_iterations=3,
        )
    ]

    names = [
        tc.function.name
        for event in events
        for tc in (event.choices[0].delta.tool_calls or [])
        if event.choices and tc.function
    ]
    assert names == ["user_tool"]
    assert pool.calls == [("fetch_url", {"u": "x"})]


# ---------- otari_tool_calls: the gateway's calls reported on Chat Completions ----------

_REPORTED = frozenset({WEB_SEARCH_TOOL_NAME, WEB_FETCH_TOOL_NAME})


def _reported(value: ChatCompletion | ChatCompletionChunk) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = (value.model_extra or {}).get(OTARI_TOOL_CALLS_FIELD, [])
    return entries


def _streamed(*rounds: list[ChatCompletionChunk]) -> Any:
    remaining = iter(rounds)

    async def fake_acompletion(**_kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        return _async_iter(*next(remaining))

    return fake_acompletion


class _GatedSearchPool(_FakeSearchPool):
    """A search pool whose call waits until the test releases it."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        self.entered.set()
        await self.release.wait()
        return await super().call_tool(name, arguments)


@pytest.mark.asyncio
async def test_an_answer_reports_every_rounds_searches_at_its_top_level(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter(
        [
            _completion(finish="tool_calls", tool_calls=[_search_call("c1", "first")]),
            _completion(finish="tool_calls", tool_calls=[_search_call("c2", "second")]),
            _completion(finish="stop", content="done"),
        ]
    )

    async def fake_acompletion(**_kwargs: Any) -> ChatCompletion:
        return next(responses)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    result = await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}]},
        pool=cast(Any, _FakeSearchPool()),
        max_iterations=5,
        native_tools=_REPORTED,
    )

    entries = _reported(result)
    assert [(entry["query"], entry["status"]) for entry in entries] == [("first", "completed"), ("second", "completed")]
    assert entries[0]["sources"] == [{"url": "https://a", "title": "A", "published_date": None}]
    assert entries[0]["id"] != entries[1]["id"]
    assert OTARI_TOOL_CALLS_FIELD not in (result.choices[0].message.model_extra or {})
    assert result.choices[0].message.content == "done"


@pytest.mark.asyncio
async def test_an_answer_reports_nothing_unless_the_request_is_owed_a_report(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter(
        [
            _completion(finish="tool_calls", tool_calls=[_search_call("c1", "first")]),
            _completion(finish="stop", content="done"),
        ]
    )

    async def fake_acompletion(**_kwargs: Any) -> ChatCompletion:
        return next(responses)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    result = await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}]},
        pool=cast(Any, _FakeSearchPool()),
        max_iterations=5,
    )

    assert OTARI_TOOL_CALLS_FIELD not in (result.model_extra or {})


@pytest.mark.asyncio
async def test_a_mixed_batch_answer_reports_the_search_it_ran(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter(
        [
            _completion(finish="tool_calls", tool_calls=[_search_call("c1", "first"), ("c2", "user_tool", "{}")]),
        ]
    )

    async def fake_acompletion(**_kwargs: Any) -> ChatCompletion:
        return next(responses)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    result = await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}]},
        pool=cast(Any, _FakeSearchPool()),
        max_iterations=5,
        native_tools=_REPORTED,
    )

    assert [entry["status"] for entry in _reported(result)] == ["completed"]
    assert [tc.function.name for tc in result.choices[0].message.tool_calls or [] if hasattr(tc, "function")] == [
        "user_tool"
    ]


@pytest.mark.asyncio
async def test_a_stream_reports_a_search_while_it_runs_and_once_it_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        mcp_loop_module,
        "acompletion",
        _streamed(
            [_chunk(tool_calls=[(0, "c1", "web_search", '{"query": "first"}')]), _chunk(finish="tool_calls")],
            [_chunk(content="done"), _chunk(finish="stop")],
        ),
    )
    pool = _GatedSearchPool()
    stream = mcp_tool_loop_stream(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}]},
        pool=cast(Any, pool),
        max_iterations=5,
        native_tools=_REPORTED,
    )

    started = await anext(stream)
    ending = asyncio.ensure_future(anext(stream))
    await pool.entered.wait()
    await asyncio.sleep(0)
    assert not ending.done(), "the ended entry went out before the search returned"
    pool.release.set()
    ended = await ending
    rest = [chunk async for chunk in stream]

    [started_entry] = _reported(started)
    [ended_entry] = _reported(ended)
    assert started_entry == {"id": started_entry["id"], "type": "web_search", "status": "in_progress", "query": "first"}
    assert ended_entry["id"] == started_entry["id"]
    assert ended_entry["status"] == "completed"
    for chunk in (started, ended):
        assert (chunk.id, chunk.model, chunk.created) == ("cmpl-1", "fake", 0)
        [choice] = chunk.choices
        assert choice.finish_reason is None
        assert choice.delta.content is None
        assert not choice.delta.tool_calls
    assert "".join(c.choices[0].delta.content or "" for c in rest if c.choices) == "done"
    assert not any(_reported(chunk) for chunk in rest)


@pytest.mark.asyncio
async def test_a_stream_ends_each_call_before_the_next_one_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        mcp_loop_module,
        "acompletion",
        _streamed(
            [
                _chunk(
                    tool_calls=[
                        (0, "c1", "web_search", '{"query": "first"}'),
                        (1, "c2", "web_fetch", '{"url": "https://example.com/a?token=secret"}'),
                    ]
                ),
                _chunk(finish="tool_calls"),
            ],
            [_chunk(content="done"), _chunk(finish="stop")],
        ),
    )
    pool = _FakeSearchPool()
    pool._tool_names.add(WEB_FETCH_TOOL_NAME)

    entries = [
        entry
        async for chunk in mcp_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}]},
            pool=cast(Any, pool),
            max_iterations=5,
            native_tools=_REPORTED,
        )
        for entry in _reported(chunk)
    ]

    assert [(entry["type"], entry["status"]) for entry in entries] == [
        ("web_search", "in_progress"),
        ("web_search", "completed"),
        ("web_fetch", "in_progress"),
        ("web_fetch", "completed"),
    ]
    assert entries[2]["url"] == "https://example.com/a"


@pytest.mark.asyncio
async def test_a_mixed_batch_stream_reports_the_search_before_the_callers_tool_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        mcp_loop_module,
        "acompletion",
        _streamed(
            [
                _chunk(tool_calls=[(0, "c1", "web_search", '{"query": "first"}'), (1, "c2", "user_tool", "{}")]),
                _chunk(finish="tool_calls"),
            ]
        ),
    )

    chunks = [
        chunk
        async for chunk in mcp_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}]},
            pool=cast(Any, _FakeSearchPool()),
            max_iterations=5,
            native_tools=_REPORTED,
        )
    ]

    reported_at = [index for index, chunk in enumerate(chunks) if _reported(chunk)]
    terminal_at = next(index for index, chunk in enumerate(chunks) if chunk.choices and chunk.choices[0].finish_reason)
    assert [_reported(chunks[index])[0]["status"] for index in reported_at] == ["in_progress", "completed"]
    assert max(reported_at) < terminal_at
    assert chunks[terminal_at].choices[0].finish_reason == "tool_calls"


@pytest.mark.asyncio
async def test_a_stream_reports_a_refused_search_only_once_it_ended(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        mcp_loop_module,
        "acompletion",
        _streamed(
            [
                _chunk(tool_calls=[(0, "c1", "web_search", '{"query": "first"}')]),
                _chunk(tool_calls=[(1, "c2", "web_search", '{"query": "second"}')]),
                _chunk(finish="tool_calls"),
            ],
            [_chunk(content="done"), _chunk(finish="stop")],
        ),
    )
    pool = _FakeSearchPool()

    entries = [
        entry
        async for chunk in mcp_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}]},
            pool=cast(Any, pool),
            max_iterations=5,
            use_budget=_use_budget(1),
            native_tools=_REPORTED,
        )
        for entry in _reported(chunk)
    ]

    assert pool.calls == [("web_search", {"query": "first"})]
    [entry] = [entry for entry in entries if entry["status"] == "failed"]
    assert entry["error"] == {"provider": None, "status": None, "tag": "call_limit", "retryable": False}


@pytest.mark.asyncio
async def test_a_search_is_marked_failed_from_the_text_it_returned(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter(
        [
            _completion(finish="tool_calls", tool_calls=[_search_call("c1", "first")]),
            _completion(finish="stop", content="done"),
        ]
    )

    async def fake_acompletion(**_kwargs: Any) -> ChatCompletion:
        return next(responses)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    pool = _FakeSearchPool()
    pool._results["web_search"] = "[tool error] web search failed"

    result = await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}]},
        pool=cast(Any, pool),
        max_iterations=5,
        native_tools=_REPORTED,
    )

    [entry] = _reported(result)
    assert entry["status"] == "failed"
    assert "sources" not in entry
    assert "error" not in entry


@pytest.mark.asyncio
async def test_a_search_that_raised_reports_none_of_its_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    """The entry still says the call failed inside Otari, rather than carrying no reason at all (#3198)."""
    sentinel = "sentinel-7f3a https://internal.example/search?key=leak"

    class _RaisingSearchPool(_FakeSearchPool):
        async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
            raise RuntimeError(sentinel)

    monkeypatch.setattr(
        mcp_loop_module,
        "acompletion",
        _streamed(
            [_chunk(tool_calls=[(0, "c1", "web_search", '{"query": "first"}')]), _chunk(finish="tool_calls")],
            [_chunk(content="done"), _chunk(finish="stop")],
        ),
    )

    chunks = [
        chunk
        async for chunk in mcp_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}]},
            pool=cast(Any, _RaisingSearchPool()),
            max_iterations=5,
            native_tools=_REPORTED,
        )
    ]

    entries = [entry for chunk in chunks for entry in _reported(chunk)]
    assert [entry["status"] for entry in entries] == ["in_progress", "failed"]
    assert entries[1]["error"] == {"provider": None, "status": None, "tag": "internal_error", "retryable": False}
    assert not any("sentinel-7f3a" in chunk.model_dump_json() for chunk in chunks)


@pytest.mark.asyncio
async def test_a_fetch_that_raised_is_reported_as_an_internal_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class _RaisingFetchPool(_FakePool):
        async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
            raise RuntimeError("backend down")

    responses = iter(
        [
            _completion(finish="tool_calls", tool_calls=[("c1", "web_fetch", '{"url": "https://example.com/a"}')]),
            _completion(finish="stop", content="done"),
        ]
    )

    async def fake_acompletion(**_kwargs: Any) -> ChatCompletion:
        return next(responses)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    result = await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}]},
        pool=cast(Any, _RaisingFetchPool(tool_names=["web_fetch"])),
        max_iterations=5,
        native_tools=_REPORTED,
    )

    [entry] = _reported(result)
    assert (entry["status"], entry["error"]["tag"]) == ("failed", "internal_error")


@pytest.mark.asyncio
async def test_the_openai_sdks_stream_helper_reads_a_reported_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    """The helper merges lists in a ``delta`` by index; the entries sit beside ``choices`` so it never sees them."""
    from openai.lib.streaming.chat import ChatCompletionStreamState
    from openai.types.chat import ChatCompletionChunk as OpenAIChunk

    monkeypatch.setattr(
        mcp_loop_module,
        "acompletion",
        _streamed(
            [
                _chunk(
                    tool_calls=[
                        (0, "c1", "web_search", '{"query": "first"}'),
                        (1, "c2", "web_search", '{"query": "second"}'),
                    ]
                ),
                _chunk(finish="tool_calls"),
            ],
            [_chunk(content="done"), _chunk(finish="stop")],
        ),
    )
    state = ChatCompletionStreamState()

    async for chunk in mcp_tool_loop_stream(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}]},
        pool=cast(Any, _FakeSearchPool()),
        max_iterations=5,
        native_tools=_REPORTED,
    ):
        state.handle_chunk(OpenAIChunk.model_validate_json(chunk.model_dump_json()))

    assert state.get_final_completion().choices[0].message.content == "done"


@pytest.mark.asyncio
async def test_report_chunks_repeat_the_first_chunk_with_choices(monkeypatch: pytest.MonkeyPatch) -> None:
    """A provider's preamble chunk with no choices names no response, so the report does not copy it."""
    preamble = ChatCompletionChunk(id="", choices=[], created=0, model="", object="chat.completion.chunk")
    monkeypatch.setattr(
        mcp_loop_module,
        "acompletion",
        _streamed(
            [preamble, _chunk(tool_calls=[(0, "c1", "web_search", '{"query": "first"}')]), _chunk(finish="tool_calls")],
            [_chunk(content="done"), _chunk(finish="stop")],
        ),
    )

    reports = [
        chunk
        async for chunk in mcp_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}]},
            pool=cast(Any, _FakeSearchPool()),
            max_iterations=5,
            native_tools=_REPORTED,
        )
        if _reported(chunk)
    ]

    assert [(chunk.id, chunk.model) for chunk in reports] == [("cmpl-1", "fake"), ("cmpl-1", "fake")]


# ---------- provider state on tool calls ----------

_GOOGLE_SIGNATURE = {"google": {"thought_signature": "c2lnbmF0dXJl"}}


def test_accumulate_keeps_tool_call_extra_content() -> None:
    slots: dict[int, dict[str, Any]] = {}
    _accumulate_tool_call_deltas(
        slots,
        [
            ChoiceDeltaToolCall(
                index=0,
                id="a",
                type="function",
                function=DeltaFn(name="t", arguments="{}"),
                extra_content=_GOOGLE_SIGNATURE,
            ),
            ChoiceDeltaToolCall(index=1, id="b", type="function", function=DeltaFn(name="u", arguments="{}")),
        ],
    )
    out = _finalize_tool_calls(slots)
    assert out[0]["extra_content"] == _GOOGLE_SIGNATURE
    assert "extra_content" not in out[1]


@pytest.mark.asyncio
async def test_loop_echoes_tool_call_extra_content_back_to_the_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gemini 3 rejects a tool turn whose ``thought_signature`` is not sent back."""
    first = _completion(finish="tool_calls", tool_calls=[("call_1", "fetch_url", "{}")])
    first_calls = first.choices[0].message.tool_calls
    assert first_calls is not None
    cast(Any, first_calls[0]).extra_content = _GOOGLE_SIGNATURE
    responses = iter([first, _completion(finish="stop", content="done")])
    captured_messages: list[list[dict[str, Any]]] = []

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        captured_messages.append(kwargs["messages"])
        return next(responses)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
        pool=_FakePool(tool_names=["fetch_url"]),
        max_iterations=5,
    )

    assert captured_messages[1][-2]["tool_calls"][0]["extra_content"] == _GOOGLE_SIGNATURE


@pytest.mark.asyncio
async def test_stream_loop_echoes_tool_call_extra_content_back_to_the_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signed = ChoiceDeltaToolCall(
        index=0,
        id="call_1",
        type="function",
        function=DeltaFn(name="fetch_url", arguments="{}"),
        extra_content=_GOOGLE_SIGNATURE,
    )
    first_chunk = _chunk()
    first_chunk.choices[0].delta.tool_calls = [signed]
    iter_streams = iter(
        [
            _async_iter(first_chunk, _chunk(finish="tool_calls")),
            _async_iter(_chunk(content="all done", finish="stop")),
        ]
    )
    captured_messages: list[list[dict[str, Any]]] = []

    async def fake_acompletion(**kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        captured_messages.append(list(kwargs["messages"]))
        return next(iter_streams)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    async for _ in mcp_tool_loop_stream(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
        pool=_FakePool(tool_names=["fetch_url"]),
        max_iterations=5,
    ):
        pass

    assert captured_messages[1][-2]["tool_calls"][0]["extra_content"] == _GOOGLE_SIGNATURE


# ---------- otari_search_trace: the searches, the pages read and the citations of an answer ----------

_NOTES = "https://example.com/notes"
_SEARCH_AND_FETCH = [_search_call("c1", "first"), ("c2", "web_fetch", json.dumps({"url": _NOTES}))]


class _FakeWebPool(_FakeSearchPool):
    """The gateway's own search and fetch, with what a rendering has the fetch backend keep of a read page."""

    def __init__(self, *, fail: bool = False) -> None:
        super().__init__(fail=fail)
        self._tool_names.add("web_fetch")
        self._results["web_fetch"] = "Source: https://example.com/notes\n---\nthe notes"
        self.reads: dict[str, PageRead] = {}

    def keep_last_read(self, key: str) -> None:
        self.reads[key] = PageRead(
            title="Notes",
            retrieved_at=datetime(2026, 12, 21, tzinfo=UTC),
            truncated=False,
            text_chars=9,
            addresses=(_NOTES,),
        )


def _trace(value: ChatCompletion | ChatCompletionChunk) -> dict[str, Any] | None:
    trace: dict[str, Any] | None = (value.model_extra or {}).get(OTARI_SEARCH_TRACE_FIELD)
    return trace


async def _answered(monkeypatch: pytest.MonkeyPatch, *rounds: ChatCompletion, **loop: Any) -> ChatCompletion:
    responses = iter(rounds)

    async def fake_acompletion(**_kwargs: Any) -> ChatCompletion:
        return next(responses)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    kwargs = {"model": "fake", "messages": [{"role": "user", "content": "hi"}], **loop.pop("request", {})}
    options = {"pool": cast(Any, _FakeWebPool()), "native_tools": _REPORTED, **loop}
    return await mcp_tool_loop(completion_kwargs=kwargs, max_iterations=5, **options)


async def _streamed_chunks(
    monkeypatch: pytest.MonkeyPatch, *rounds: list[ChatCompletionChunk], **loop: Any
) -> list[ChatCompletionChunk]:
    monkeypatch.setattr(mcp_loop_module, "acompletion", _streamed(*rounds))
    options = {"pool": cast(Any, _FakeWebPool()), "native_tools": _REPORTED, **loop}
    kwargs = {"model": "fake", "messages": [{"role": "user", "content": "hi"}]}
    stream = mcp_tool_loop_stream(completion_kwargs=kwargs, max_iterations=5, **options)
    return [chunk async for chunk in stream]


@pytest.mark.asyncio
async def test_an_answer_carries_the_trace_of_its_searches_its_pages_and_its_citations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answer = f"It is out ([A](https://a)). The notes agree: {_NOTES}."
    result = await _answered(
        monkeypatch,
        _completion(finish="tool_calls", tool_calls=_SEARCH_AND_FETCH),
        _completion(finish="stop", content=answer),
    )

    trace = _trace(result)
    assert trace is not None
    search_entry, fetch_entry = _reported(result)
    [search] = trace["searches"]
    assert (search["id"], search["status"], search["queries"]) == (search_entry["id"], "completed", ["first"])
    assert search["results"] == [
        {
            "position": 1,
            "url": "https://a",
            "title": "A",
            "published_date": None,
            "published_date_text": None,
            "cited": True,
        }
    ]
    [page] = trace["pages"]
    assert (page["id"], page["url"], page["status"]) == (fetch_entry["id"], _NOTES, "completed")
    assert (page["title"], page["truncated"], page["text_chars"]) == ("Notes", False, 9)
    to_result, to_page = trace["citations"]
    assert (to_result["url"], to_result["result"], to_result["page_index"]) == (
        "https://a",
        {"search_index": 0, "position": 1},
        None,
    )
    assert (to_page["url"], to_page["result"], to_page["page_index"]) == (_NOTES, None, 0)
    for citation, written in ((to_result, "[A](https://a)"), (to_page, _NOTES)):
        span = citation["marker_span"]
        assert answer[span["start_index"] : span["end_index"]] == written
    assert OTARI_SEARCH_TRACE_FIELD not in (result.choices[0].message.model_extra or {})
    assert result.choices[0].message.content == answer


@pytest.mark.asyncio
async def test_a_declared_search_that_never_ran_gives_a_trace_of_empty_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    result = await _answered(monkeypatch, _completion(finish="stop", content="No search needed: https://a"))

    assert _trace(result) == {"searches": [], "pages": [], "citations": []}
    assert OTARI_TOOL_CALLS_FIELD not in (result.model_extra or {})


@pytest.mark.asyncio
async def test_an_answer_has_no_trace_unless_the_request_has_a_search_or_fetch_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = await _answered(
        monkeypatch,
        _completion(finish="tool_calls", tool_calls=[_search_call("c1", "first")]),
        _completion(finish="stop", content="done"),
        native_tools=frozenset({CODE_EXECUTION_TOOL_NAME}),
    )

    assert OTARI_SEARCH_TRACE_FIELD not in (result.model_extra or {})


@pytest.mark.parametrize(
    "request_fields",
    [
        {"tools": [{"type": "web_search_20250305", "name": "provider_search"}]},
        {"tools": [{"type": "code_execution_20250825", "name": "code_execution"}]},
        {"tools": [{"google_search": {}}]},
        {"web_search_options": {}},
        {"extra_body": {"web_search_options": {}}},
        {"extra_body": {"tools": [{"type": "web_search"}]}},
        {"extra_body": {"tools": 1}},
    ],
)
@pytest.mark.asyncio
async def test_an_answer_has_no_trace_when_the_provider_runs_a_tool_of_its_own(
    monkeypatch: pytest.MonkeyPatch, request_fields: dict[str, Any]
) -> None:
    result = await _answered(
        monkeypatch,
        _completion(finish="tool_calls", tool_calls=[_search_call("c1", "first")]),
        _completion(finish="stop", content="done"),
        request=request_fields,
    )

    assert OTARI_SEARCH_TRACE_FIELD not in (result.model_extra or {})
    assert [entry["status"] for entry in _reported(result)] == ["completed"]


@pytest.mark.parametrize(
    "own_tool",
    [
        {"type": "function", "function": {"name": "user_tool", "parameters": {}}},
        {"type": "custom", "custom": {"name": "user_tool"}},
    ],
)
@pytest.mark.asyncio
async def test_the_callers_own_tools_leave_the_trace_in(
    monkeypatch: pytest.MonkeyPatch, own_tool: dict[str, Any]
) -> None:
    result = await _answered(
        monkeypatch,
        _completion(finish="tool_calls", tool_calls=[_search_call("c1", "first"), ("c2", "user_tool", "{}")]),
        request={"tools": [own_tool]},
    )

    trace = _trace(result)
    assert trace is not None
    assert [search["queries"] for search in trace["searches"]] == [["first"]]
    assert trace["citations"] == []


@pytest.mark.asyncio
async def test_a_function_tool_forwarded_to_the_provider_leaves_the_trace_in(monkeypatch: pytest.MonkeyPatch) -> None:
    forwarded = {"type": "function", "function": {"name": "endpoint_tool", "parameters": {}}}

    result = await _answered(
        monkeypatch,
        _completion(finish="tool_calls", tool_calls=[_search_call("c1", "first")]),
        _completion(finish="stop", content="done"),
        request={"extra_body": {"tools": [forwarded], "web_search_options": None}},
    )

    trace = _trace(result)
    assert trace is not None
    assert [search["queries"] for search in trace["searches"]] == [["first"]]


@pytest.mark.asyncio
async def test_a_search_that_was_refused_and_one_that_raised_are_in_the_trace_as_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = await _answered(
        monkeypatch,
        _completion(finish="tool_calls", tool_calls=[("c1", "web_search", "not json"), _search_call("c2", "second")]),
        _completion(finish="stop", content="Nothing: https://a"),
        pool=cast(Any, _FakeWebPool(fail=True)),
    )

    trace = _trace(result)
    assert trace is not None
    failed = [(search["error_code"], search["queries"], search["results"]) for search in trace["searches"]]
    assert failed == [("invalid_input", [], []), ("internal_error", ["second"], [])]
    assert {search["status"] for search in trace["searches"]} == {"failed"}
    assert trace["citations"] == []


@pytest.mark.asyncio
async def test_an_answer_goes_out_whole_when_its_trace_cannot_be_built(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(*_args: Any) -> dict[str, Any]:
        raise ValueError("https://secret.example/?q=the+query")

    monkeypatch.setattr(mcp_loop_module, "search_trace", broken)
    logger.addHandler(caplog.handler)
    try:
        result = await _answered(
            monkeypatch,
            _completion(finish="tool_calls", tool_calls=[_search_call("c1", "first")]),
            _completion(finish="stop", content="done"),
        )
    finally:
        logger.removeHandler(caplog.handler)

    assert OTARI_SEARCH_TRACE_FIELD not in (result.model_extra or {})
    assert result.choices[0].message.content == "done"
    assert [entry["status"] for entry in _reported(result)] == ["completed"]
    assert "ValueError" in caplog.text
    assert "secret.example" not in caplog.text


@pytest.mark.asyncio
async def test_a_stream_sends_the_trace_once_right_before_its_final_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = await _streamed_chunks(
        monkeypatch,
        [_chunk(tool_calls=[(0, "c1", "web_search", '{"query": "first"}')]), _chunk(finish="tool_calls")],
        [_chunk(content="It is out: "), _chunk(content="https://a."), _chunk(finish="stop")],
    )

    traced = [index for index, chunk in enumerate(chunks) if _trace(chunk) is not None]
    assert len(traced) == 1
    carrier, final = chunks[traced[0]], chunks[traced[0] + 1]
    assert final.choices[0].finish_reason == "stop"
    assert (carrier.id, carrier.model, carrier.created) == ("cmpl-1", "fake", 0)
    [choice] = carrier.choices
    assert (choice.finish_reason, choice.delta.content, choice.delta.tool_calls) == (None, None, None)
    trace = _trace(carrier)
    assert trace is not None
    ended = next(entry for chunk in chunks for entry in _reported(chunk) if entry["status"] == "completed")
    assert [search["id"] for search in trace["searches"]] == [ended["id"]]
    text = "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices)
    assert text == "It is out: https://a."
    [citation] = trace["citations"]
    span = citation["marker_span"]
    assert text[span["start_index"] : span["end_index"]] == "https://a"
    assert citation["result"] == {"search_index": 0, "position": 1}


def _of_the_second_choice(chunk: ChatCompletionChunk) -> ChatCompletionChunk:
    chunk.choices[0].index = 1
    return chunk


@pytest.mark.asyncio
async def test_a_stream_whose_final_chunk_is_another_choices_sends_the_trace_of_the_first_choice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = await _streamed_chunks(
        monkeypatch,
        [_chunk(tool_calls=[(0, "c1", "web_search", '{"query": "first"}')]), _chunk(finish="tool_calls")],
        [
            _chunk(content="See https://a"),
            _of_the_second_choice(_chunk(content="Or https://a and https://a")),
            _chunk(finish="stop"),
            _of_the_second_choice(_chunk(finish="stop")),
        ],
    )

    traced = [index for index, chunk in enumerate(chunks) if _trace(chunk) is not None]
    assert traced == [len(chunks) - 2]
    [final_choice] = chunks[-1].choices
    assert (final_choice.index, final_choice.finish_reason) == (1, "stop")
    trace = _trace(chunks[traced[0]])
    assert trace is not None
    [citation] = trace["citations"]
    assert citation["marker_span"] == {"start_index": 4, "end_index": 13}


@pytest.mark.asyncio
async def test_a_stream_waits_for_the_first_choices_text_when_another_choice_finishes_in_the_same_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    both = _chunk(content="See ")
    both.choices.append(ChunkChoice(delta=ChoiceDelta(), finish_reason="stop", index=1))

    chunks = await _streamed_chunks(
        monkeypatch,
        [_chunk(tool_calls=[(0, "c1", "web_search", '{"query": "first"}')]), _chunk(finish="tool_calls")],
        [both, _chunk(content="https://a"), _chunk(finish="stop")],
    )

    traced = [index for index, chunk in enumerate(chunks) if _trace(chunk) is not None]
    assert traced == [len(chunks) - 2]
    assert [choice.finish_reason for choice in chunks[-1].choices] == ["stop"]
    trace = _trace(chunks[traced[0]])
    assert trace is not None
    [citation] = trace["citations"]
    assert citation["marker_span"] == {"start_index": 4, "end_index": 13}
    assert [result["cited"] for result in trace["searches"][0]["results"]] == [True]


@pytest.mark.asyncio
async def test_a_streams_positions_count_in_all_the_text_the_client_received(monkeypatch: pytest.MonkeyPatch) -> None:
    """Text the model wrote before it searched reaches the client too, ahead of the answer's last round."""
    chunks = await _streamed_chunks(
        monkeypatch,
        [
            _chunk(content="Let me check. "),
            _chunk(tool_calls=[(0, "c1", "web_search", '{"query": "first"}')]),
            _chunk(finish="tool_calls"),
        ],
        [_chunk(content="See https://a", finish="stop")],
    )

    text = "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices)
    assert text == "Let me check. See https://a"
    [trace] = [found for chunk in chunks if (found := _trace(chunk)) is not None]
    span = trace["citations"][0]["marker_span"]
    assert (span["start_index"], text[span["start_index"] : span["end_index"]]) == (18, "https://a")


@pytest.mark.asyncio
async def test_a_stream_reports_its_fetched_page_with_what_the_backend_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = await _streamed_chunks(
        monkeypatch,
        [_chunk(tool_calls=[(0, "c1", "web_fetch", json.dumps({"url": _NOTES}))]), _chunk(finish="tool_calls")],
        [_chunk(content=f"Per {_NOTES}"), _chunk(finish="stop")],
    )

    [trace] = [found for chunk in chunks if (found := _trace(chunk)) is not None]
    [page] = trace["pages"]
    assert (page["url"], page["title"], page["truncated"], page["text_chars"]) == (_NOTES, "Notes", False, 9)
    assert [citation["page_index"] for citation in trace["citations"]] == [0]


@pytest.mark.asyncio
async def test_a_stream_has_no_trace_unless_the_request_has_a_search_or_fetch_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = await _streamed_chunks(
        monkeypatch,
        [_chunk(tool_calls=[(0, "c1", "web_search", '{"query": "first"}')]), _chunk(finish="tool_calls")],
        [_chunk(content="done"), _chunk(finish="stop")],
        native_tools=frozenset(),
    )

    assert not any(_trace(chunk) for chunk in chunks)


@pytest.mark.asyncio
async def test_a_stream_goes_out_whole_when_its_trace_cannot_be_built(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_args: Any) -> dict[str, Any]:
        raise ValueError("no trace")

    monkeypatch.setattr(mcp_loop_module, "search_trace", broken)
    chunks = await _streamed_chunks(
        monkeypatch,
        [_chunk(tool_calls=[(0, "c1", "web_search", '{"query": "first"}')]), _chunk(finish="tool_calls")],
        [_chunk(content="done"), _chunk(finish="stop")],
    )

    assert not any(_trace(chunk) for chunk in chunks)
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices) == "done"
    assert chunks[-1].choices[0].finish_reason == "stop"


# ---------- otari_tool_calls: code execution and MCP calls ----------


class _FakeMcpPool(_FakePool):
    """A pool whose tools an MCP server supplied, as ``server_name_for_tool`` says."""

    def __init__(self, *, result: str = "the wiki says so", fail: bool = False) -> None:
        super().__init__(tool_names=["ask_question"], results={"ask_question": result})
        self._fail = fail

    def server_name_for_tool(self, name: str) -> str | None:
        return "deepwiki" if name == "ask_question" else None

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        if self._fail:
            raise RuntimeError("https://mcp.internal/?token=secret refused")
        return await super().call_tool(name, arguments)


class _FakeSandboxPool(_FakePool):
    """A pool that runs code and keeps each execution, like the sandbox backend."""

    def __init__(self, *, stdout: str = "332833500\n", return_code: int | None = 0) -> None:
        super().__init__(tool_names=[CODE_EXECUTION_TOOL_NAME])
        self._stdout = stdout
        self._return_code = return_code
        self._executions: list[CodeExecution] = []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        result = CodeExecutionResult(stdout=self._stdout, stderr="", return_code=self._return_code)
        block = ResultBlock(type="code_execution_result", content=result)
        self._executions.append(CodeExecution(code=arguments["code"], result=block, file_ids={"plot.png": "file-1"}))
        return self._stdout

    def take_executions(self) -> list[CodeExecution]:
        executions, self._executions = self._executions, []
        return executions


def _mcp_call(call_id: str) -> tuple[str, str, str]:
    return (call_id, "ask_question", json.dumps({"question": "what is any-llm?"}))


def _code_call(call_id: str) -> tuple[str, str, str]:
    return (call_id, CODE_EXECUTION_TOOL_NAME, json.dumps({"code": "print(sum(i * i for i in range(1000)))"}))


async def _answer(
    monkeypatch: pytest.MonkeyPatch, pool: Any, call: tuple[str, str, str], **kwargs: Any
) -> ChatCompletion:
    responses = iter([_completion(finish="tool_calls", tool_calls=[call]), _completion(finish="stop", content="done")])

    async def fake_acompletion(**_kwargs: Any) -> ChatCompletion:
        return next(responses)

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    return await mcp_tool_loop(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}]},
        pool=cast(Any, pool),
        max_iterations=5,
        **kwargs,
    )


@pytest.mark.asyncio
async def test_an_answer_reports_an_mcp_call_with_the_text_it_returned(monkeypatch: pytest.MonkeyPatch) -> None:
    result = await _answer(monkeypatch, _FakeMcpPool(), _mcp_call("c1"))

    [entry] = _reported(result)
    assert entry == {
        "id": entry["id"],
        "type": "mcp",
        "status": "completed",
        "server": "deepwiki",
        "name": "ask_question",
        "output": "the wiki says so",
    }
    assert entry["id"].startswith("otari_mcp_")


@pytest.mark.asyncio
async def test_a_failed_mcp_call_is_reported_without_its_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    result = await _answer(monkeypatch, _FakeMcpPool(fail=True), _mcp_call("c1"))

    [entry] = _reported(result)
    assert entry["status"] == "failed"
    assert "secret" not in json.dumps(entry)
    assert entry["output"].startswith("[tool error]")


@pytest.mark.asyncio
async def test_a_long_mcp_result_is_cut_in_the_report(monkeypatch: pytest.MonkeyPatch) -> None:
    long = "x" * (REPORTED_TEXT_MAX_BYTES + 1)
    result = await _answer(monkeypatch, _FakeMcpPool(result=long), _mcp_call("c1"))

    [entry] = _reported(result)
    assert entry["output"] == long[:REPORTED_TEXT_MAX_BYTES]
    assert entry["truncated"] is True


@pytest.mark.asyncio
async def test_a_long_mcp_result_is_cut_by_its_bytes_at_a_character_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    long = "€" * REPORTED_TEXT_MAX_BYTES
    result = await _answer(monkeypatch, _FakeMcpPool(result=long), _mcp_call("c1"))

    [entry] = _reported(result)
    assert len(entry["output"].encode()) <= REPORTED_TEXT_MAX_BYTES
    assert entry["output"] == "€" * (REPORTED_TEXT_MAX_BYTES // 3)
    assert entry["truncated"] is True


@pytest.mark.asyncio
async def test_a_stream_reports_an_mcp_call_as_it_starts_and_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        mcp_loop_module,
        "acompletion",
        _streamed(
            [_chunk(tool_calls=[(0, "c1", "ask_question", "{}")]), _chunk(finish="tool_calls")],
            [_chunk(content="done"), _chunk(finish="stop")],
        ),
    )
    stream = mcp_tool_loop_stream(
        completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}]},
        pool=cast(Any, _FakeMcpPool()),
        max_iterations=5,
    )

    entries = [entry for chunk in [c async for c in stream] for entry in _reported(chunk)]

    assert [(entry["status"], entry.get("output")) for entry in entries] == [
        ("in_progress", None),
        ("completed", "the wiki says so"),
    ]
    assert entries[0]["id"] == entries[1]["id"]


@pytest.mark.asyncio
async def test_an_answer_reports_what_a_code_execution_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    result = await _answer(
        monkeypatch, _FakeSandboxPool(), _code_call("c1"), native_tools=frozenset({CODE_EXECUTION_TOOL_NAME})
    )

    [entry] = _reported(result)
    assert entry == {
        "id": entry["id"],
        "type": "code_execution",
        "status": "completed",
        "code": "print(sum(i * i for i in range(1000)))",
        "stdout": "332833500\n",
        "stderr": "",
        "exit_code": 0,
        "file_ids": ["file-1"],
    }


@pytest.mark.asyncio
async def test_a_code_execution_that_exits_non_zero_is_reported_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    result = await _answer(
        monkeypatch,
        _FakeSandboxPool(return_code=1),
        _code_call("c1"),
        native_tools=frozenset({CODE_EXECUTION_TOOL_NAME}),
    )

    [entry] = _reported(result)
    assert (entry["status"], entry["exit_code"]) == ("failed", 1)


@pytest.mark.asyncio
async def test_a_native_code_call_with_unparsable_arguments_is_refused_not_reported_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = _FakeSandboxPool()
    result = await _answer(
        monkeypatch,
        pool,
        ("c1", CODE_EXECUTION_TOOL_NAME, '{"code": "print(1'),
        native_tools=frozenset({CODE_EXECUTION_TOOL_NAME}),
    )

    assert pool.calls == []
    [entry] = _reported(result)
    assert (entry["status"], entry["error"]["tag"]) == ("failed", "invalid_input")


def test_a_code_execution_the_backend_kept_nothing_for_is_reported_failed() -> None:
    call = NativeCall(CODE_EXECUTION_TOOL_NAME, "c1", {"code": "print(1)"})

    [entry] = CHAT_CODE_EXECUTION.ran(call, cast(Any, _FakeSandboxPool()))

    assert entry["status"] == "failed"
    assert "stdout" not in entry


def test_a_code_execution_with_no_code_is_reported_failed() -> None:
    from types import SimpleNamespace

    call = NativeCall(CODE_EXECUTION_TOOL_NAME, "c1", {"code": ""})
    pool = SimpleNamespace(take_executions=lambda: [CodeExecution(code="", result=None, invalid_input=True)])

    [entry] = CHAT_CODE_EXECUTION.ran(call, cast(Any, pool))

    assert entry["status"] == "failed"
    assert "exit_code" not in entry


@pytest.mark.asyncio
async def test_a_streamed_loop_sends_every_round_under_the_first_rounds_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each round is its own provider call with its own id, but the client reads one completion."""

    def _round_chunk(chunk_id: str, **kwargs: Any) -> ChatCompletionChunk:
        return _chunk(**kwargs).model_copy(update={"id": chunk_id})

    monkeypatch.setattr(
        mcp_loop_module,
        "acompletion",
        _streamed(
            [
                _round_chunk("round-1", tool_calls=[(0, "c1", "web_search", '{"query": "first"}')]),
                _round_chunk("round-1", finish="tool_calls"),
            ],
            [_round_chunk("round-2", content="done"), _round_chunk("round-2", finish="stop")],
        ),
    )

    chunks = [
        chunk
        async for chunk in mcp_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "hi"}]},
            pool=cast(Any, _FakeSearchPool()),
            max_iterations=5,
        )
    ]

    assert any(chunk.choices and chunk.choices[0].delta.content == "done" for chunk in chunks)
    assert {chunk.id for chunk in chunks} == {"round-1"}


@pytest.mark.asyncio
async def test_activity_chunks_carry_the_id_of_the_first_chunk_with_choices(monkeypatch: pytest.MonkeyPatch) -> None:
    """A provider's preamble chunk with no choices names no response, so activity does not copy its id."""
    preamble = ChatCompletionChunk(id="", choices=[], created=0, model="", object="chat.completion.chunk")
    monkeypatch.setattr(
        mcp_loop_module,
        "acompletion",
        _streamed(
            [preamble, _chunk(tool_calls=[(0, "call_1", "fetch_url", '{"u": 1}')]), _chunk(finish="tool_calls")],
            [_chunk(content="all done", finish="stop")],
        ),
    )

    chunks = [
        c
        async for c in mcp_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": [{"role": "user", "content": "go"}]},
            pool=_FakePool(tool_names=["fetch_url"], results={"fetch_url": "ok"}),
            max_iterations=5,
            emit_activity=True,
        )
    ]

    activity = [c for c in chunks if getattr(c, mcp_loop_module.TOOL_ACTIVITY_FIELD, None) is not None]
    assert len(activity) == 2
    assert {(c.id, c.model) for c in activity} == {("cmpl-1", "fake")}


_FORCED_CHOICES = ["required", {"type": "function", "function": {"name": "fetch_url"}}]


def _forced(kwargs: dict[str, Any]) -> bool:
    return kwargs.get("tool_choice") not in (None, "auto")


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_choice", _FORCED_CHOICES)
async def test_a_forced_tool_choice_runs_the_tool_once_then_lets_the_model_answer(
    monkeypatch: pytest.MonkeyPatch, tool_choice: Any
) -> None:
    rounds: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        rounds.append(kwargs)
        if _forced(kwargs):
            return _completion(finish="tool_calls", tool_calls=[(f"call_{len(rounds)}", "fetch_url", "{}")])
        return _completion(finish="stop", content="answer")

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    pool = _FakePool(tool_names=["fetch_url"])

    out = await mcp_tool_loop(
        completion_kwargs={
            "model": "fake",
            "messages": [{"role": "user", "content": "go"}],
            "tool_choice": tool_choice,
        },
        pool=pool,
        max_iterations=5,
    )

    assert out.choices[0].message.content == "answer"
    assert pool.calls == [("fetch_url", {})]
    assert [r.get("tool_choice") for r in rounds] == [tool_choice, None]


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_choice", _FORCED_CHOICES)
async def test_a_forced_tool_choice_runs_the_tool_once_when_streaming(
    monkeypatch: pytest.MonkeyPatch, tool_choice: Any
) -> None:
    rounds: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        rounds.append(kwargs)
        chunks = (
            [_chunk(tool_calls=[(0, f"call_{len(rounds)}", "fetch_url", "{}")]), _chunk(finish="tool_calls")]
            if _forced(kwargs)
            else [_chunk(content="answer"), _chunk(finish="stop")]
        )

        async def gen() -> AsyncIterator[ChatCompletionChunk]:
            for chunk in chunks:
                yield chunk

        return gen()

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    pool = _FakePool(tool_names=["fetch_url"])

    async for _ in mcp_tool_loop_stream(
        completion_kwargs={
            "model": "fake",
            "messages": [{"role": "user", "content": "go"}],
            "tool_choice": tool_choice,
        },
        pool=pool,
        max_iterations=5,
    ):
        pass

    assert pool.calls == [("fetch_url", {})]
    assert [r.get("tool_choice") for r in rounds] == [tool_choice, None]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_gateway_call_ending_with_stop_is_run(monkeypatch: pytest.MonkeyPatch, stream: bool) -> None:
    rounds: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any) -> Any:
        rounds.append(kwargs)
        first = len(rounds) == 1
        if not stream:
            if first:
                return _completion(finish="stop", tool_calls=[("call_1", "fetch_url", "{}")])
            return _completion(finish="stop", content="answer")
        chunks = (
            [_chunk(tool_calls=[(0, "call_1", "fetch_url", "{}")]), _chunk(finish="stop")]
            if first
            else [_chunk(content="answer"), _chunk(finish="stop")]
        )

        async def gen() -> AsyncIterator[ChatCompletionChunk]:
            for chunk in chunks:
                yield chunk

        return gen()

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)
    pool = _FakePool(tool_names=["fetch_url"])
    kwargs = {
        "model": "fake",
        "messages": [{"role": "user", "content": "go"}],
        "tool_choice": {"type": "function", "function": {"name": "fetch_url"}},
    }

    if stream:
        chunks = [c async for c in mcp_tool_loop_stream(completion_kwargs=kwargs, pool=pool, max_iterations=5)]
        answer = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    else:
        out = await mcp_tool_loop(completion_kwargs=kwargs, pool=pool, max_iterations=5)
        answer = out.choices[0].message.content or ""

    assert pool.calls == [("fetch_url", {})]
    assert answer == "answer"


_CALLER_TOOL = {"type": "function", "function": {"name": "user_tool", "parameters": {}}}


@pytest.mark.asyncio
async def test_a_forced_tool_choice_holds_until_the_model_calls_one_of_the_callers_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rounds: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        rounds.append(kwargs)
        if len(rounds) == 1:
            return _completion(finish="tool_calls", tool_calls=[("call_1", "fetch_url", "{}")])
        if _forced(kwargs):
            return _completion(finish="tool_calls", tool_calls=[("call_2", "user_tool", "{}")])
        return _completion(finish="stop", content="answer")

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    out = await mcp_tool_loop(
        completion_kwargs={
            "model": "fake",
            "messages": [{"role": "user", "content": "go"}],
            "tools": [_CALLER_TOOL],
            "tool_choice": "required",
        },
        pool=_FakePool(tool_names=["fetch_url"]),
        max_iterations=5,
    )

    assert [call.model_dump()["function"]["name"] for call in out.choices[0].message.tool_calls or []] == ["user_tool"]
    assert [r.get("tool_choice") for r in rounds] == ["required", "required"]


@pytest.mark.asyncio
async def test_a_kept_force_on_the_last_round_asks_for_a_call_rather_than_an_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rounds: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        rounds.append(kwargs)
        name = "fetch_url" if len(rounds) == 1 else "user_tool"
        return _completion(finish="tool_calls", tool_calls=[(f"call_{len(rounds)}", name, "{}")])

    monkeypatch.setattr(mcp_loop_module, "acompletion", fake_acompletion)

    await mcp_tool_loop(
        completion_kwargs={
            "model": "fake",
            "messages": [{"role": "user", "content": "go"}],
            "tools": [_CALLER_TOOL],
            "tool_choice": "required",
        },
        pool=_FakePool(tool_names=["fetch_url"]),
        max_iterations=2,
    )

    last = rounds[-1]
    assert last["tool_choice"] == "required"
    assert last["messages"][-1] == {"role": "user", "content": FORCED_FINAL_ROUND_NOTE}


@pytest.mark.parametrize(
    ("choice", "tools", "owed"),
    [
        ("required", [_CALLER_TOOL], True),
        ({"type": "any"}, [{"name": "user_tool", "input_schema": {}}], True),
        ({"type": "function", "function": {"name": "user_tool"}}, [_CALLER_TOOL], True),
        ("required", [{"type": "custom", "custom": {"name": "user_tool"}}], True),
        (
            {"type": "custom", "custom": {"name": "user_tool"}},
            [{"type": "custom", "custom": {"name": "user_tool"}}],
            True,
        ),
        (
            {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "user_tool"}]},
            [_CALLER_TOOL],
            True,
        ),
        (
            {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "fetch_url"}]},
            [_CALLER_TOOL],
            False,
        ),
        ({"type": "function", "function": {"name": "fetch_url"}}, [_CALLER_TOOL], False),
        ({"type": "web_search_preview"}, [_CALLER_TOOL], False),
        ("required", [{"type": "web_search_preview"}], False),
        ("required", [], False),
    ],
)
def test_only_a_force_on_the_callers_own_function_tools_is_still_owed(
    choice: Any, tools: list[dict[str, Any]], owed: bool
) -> None:
    assert _forces_caller_tool(choice, tools, _FakePool(tool_names=["fetch_url"])) is owed


@pytest.mark.parametrize(
    ("choice", "released"),
    [
        ("auto", "auto"),
        ("none", "none"),
        ("required", None),
        ({"type": "function", "function": {"name": "fetch_url"}}, None),
        ({"type": "function", "name": "fetch_url"}, None),
        ({"type": "code_interpreter"}, None),
        ({"type": "any"}, None),
        ({"type": "tool", "name": "fetch_url"}, None),
        (
            {"type": "tool", "name": "fetch_url", "disable_parallel_tool_use": True},
            {"type": "auto", "disable_parallel_tool_use": True},
        ),
        ({"type": "auto", "disable_parallel_tool_use": True}, {"type": "auto", "disable_parallel_tool_use": True}),
        (
            {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "fetch_url"}]},
            {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "fetch_url"}]},
        ),
        (
            {
                "type": "allowed_tools",
                "allowed_tools": {"mode": "required", "tools": [{"type": "function", "function": {"name": "f"}}]},
            },
            {
                "type": "allowed_tools",
                "allowed_tools": {"mode": "auto", "tools": [{"type": "function", "function": {"name": "f"}}]},
            },
        ),
    ],
)
def test_a_released_tool_choice_lifts_only_the_force(choice: Any, released: Any) -> None:
    assert _released_tool_choice(choice) == released
