"""The Responses-to-chat-completions bridge for providers without a Responses API."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import AsyncIterator
from typing import Any, cast
from unittest.mock import patch

import httpx
import pytest
from any_llm import AnyLLM, LLMProvider
from any_llm.exceptions import AnyLLMError, ModelNotFoundError, UnsupportedParameterError
from any_llm.types.completion import ChatCompletion, ChatCompletionChunk, CompletionUsage
from any_llm.types.responses import Response

from gateway.api.routes.responses import _ADAPTER
from gateway.core.usage import cache_read_tokens_of, reported_cache_read_tokens_of
from gateway.services.inference import (
    REASONING_ITEM_ID_PREFIX,
    apply_reasoning_preference,
    aresponses_via_chat_completions,
    call_responses,
    responses_user_fields,
    strip_gateway_minted_items,
    uses_chat_completions_bridge,
)
from gateway.services.mcp_loop_responses import responses_tool_loop, responses_tool_loop_stream
from gateway.services.tools import ToolUseBudget, provider_web_searches
from gateway.services.tools._code_execution_responses import CODE_INTERPRETER_CALL_ID_PREFIX
from gateway.services.tools._file_search_responses import FILE_SEARCH_CALL_ID_PREFIX
from gateway.services.tools._web_search_responses import WEB_SEARCH_CALL_ID_PREFIX
from gateway.streaming import IncompleteStreamError, cut_round_of

_ACOMPLETION = "gateway.services.inference._responses_bridge.acompletion"
_USAGE = {
    "prompt_tokens": 11,
    "completion_tokens": 7,
    "total_tokens": 18,
    "prompt_tokens_details": {"cached_tokens": 3},
    "completion_tokens_details": {"reasoning_tokens": 2, "image_tokens": 4},
}


def _completion(message: dict[str, Any], finish_reason: str = "stop") -> ChatCompletion:
    return ChatCompletion.model_validate(
        {
            "id": "cmpl-1",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "mistral-small-latest",
            "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish_reason}],
            "usage": _USAGE,
        }
    )


def _chunk(
    delta: dict[str, Any] | None = None, finish_reason: str | None = None, usage: Any = None
) -> ChatCompletionChunk:
    choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
    return ChatCompletionChunk.model_validate(
        {
            "id": "cmpl-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "mistral-small-latest",
            "choices": choices,
            "usage": usage,
        }
    )


async def _call(captured: dict[str, Any], result: Any, **kwargs: Any) -> Any:
    async def fake_acompletion(**call_kwargs: Any) -> Any:
        captured.update(call_kwargs)
        return result

    with patch(_ACOMPLETION, new=fake_acompletion):
        return await aresponses_via_chat_completions(
            **{"provider": LLMProvider.MISTRAL, "model": "mistral-small-latest", "api_key": "sk", **kwargs}
        )


async def _aiter(chunks: list[ChatCompletionChunk]) -> AsyncIterator[ChatCompletionChunk]:
    for chunk in chunks:
        yield chunk


# ---------- which providers bridge ----------


@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        (LLMProvider.MISTRAL, True),
        ("anthropic", True),
        (LLMProvider.OPENAI, False),
        ("not-a-provider", False),
        (None, False),
    ],
)
def test_uses_chat_completions_bridge(provider: Any, expected: bool) -> None:
    assert uses_chat_completions_bridge(provider) is expected


# ---------- request ----------


@pytest.mark.asyncio
async def test_string_input_and_instructions_become_system_and_user_messages() -> None:
    captured: dict[str, Any] = {}
    await _call(captured, _completion({"content": "ok"}), input_data="hi", instructions="be brief")

    assert captured["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hi"},
    ]
    assert captured["provider"] == LLMProvider.MISTRAL
    assert captured["model"] == "mistral-small-latest"
    assert captured["api_key"] == "sk"
    assert "stream" not in captured


@pytest.mark.asyncio
async def test_input_items_translate_to_chat_messages() -> None:
    captured: dict[str, Any] = {}
    input_data = [
        {"role": "developer", "content": "rules"},
        {
            "type": "message",
            "role": "user",
            "content": [
                {"type": "input_text", "text": "look"},
                {"type": "input_image", "image_url": "data:image/png;base64,AA", "detail": "low"},
                {"type": "input_file", "file_data": "data:application/pdf;base64,AA", "filename": "a.pdf"},
            ],
        },
        {"type": "reasoning", "id": "rs_1", "summary": []},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "calling"}]},
        {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": '{"q": 1}'},
        {"type": "function_call", "call_id": "call_2", "name": "lookup", "arguments": '{"q": 2}'},
        {"type": "function_call_output", "call_id": "call_1", "output": "one"},
        {"type": "function_call_output", "call_id": "call_2", "output": [{"type": "input_text", "text": "two"}]},
    ]
    await _call(captured, _completion({"content": "ok"}), input_data=input_data)

    assert captured["messages"] == [
        {"role": "system", "content": "rules"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA", "detail": "low"}},
                {"type": "file", "file": {"file_data": "data:application/pdf;base64,AA", "filename": "a.pdf"}},
            ],
        },
        {
            "role": "assistant",
            "content": "calling",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": '{"q": 1}'}},
                {"id": "call_2", "type": "function", "function": {"name": "lookup", "arguments": '{"q": 2}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "one"},
        {"role": "tool", "tool_call_id": "call_2", "content": "two"},
    ]


@pytest.mark.asyncio
async def test_function_call_without_a_preceding_assistant_message_opens_one() -> None:
    captured: dict[str, Any] = {}
    input_data = [
        {"role": "user", "content": "go"},
        {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{}"},
    ]
    await _call(captured, _completion({"content": "ok"}), input_data=input_data)

    assert captured["messages"][1] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
    }


@pytest.mark.asyncio
async def test_interleaved_parallel_tool_results_stay_after_all_calls() -> None:
    captured: dict[str, Any] = {}
    input_data = [
        {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{}"},
        {"type": "function_call", "call_id": "call_2", "name": "lookup", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "call_2", "output": "two"},
        {"type": "function_call", "call_id": "call_3", "name": "lookup", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "call_3", "output": "three"},
        {"type": "function_call_output", "call_id": "call_1", "output": "one"},
    ]
    await _call(captured, _completion({"content": "ok"}), input_data=input_data)

    assert captured["messages"] == [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
                {"id": "call_2", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
                {"id": "call_3", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_2", "content": "two"},
        {"role": "tool", "tool_call_id": "call_3", "content": "three"},
        {"role": "tool", "tool_call_id": "call_1", "content": "one"},
    ]


@pytest.mark.asyncio
async def test_options_translate_and_responses_only_fields_are_dropped() -> None:
    captured: dict[str, Any] = {}
    await _call(
        captured,
        _completion({"content": "{}"}),
        input_data="hi",
        tools=[{"type": "function", "name": "lookup", "description": "d", "parameters": {"type": "object"}}],
        tool_choice={"type": "function", "name": "lookup"},
        max_output_tokens=64,
        reasoning={"effort": "low", "summary": "auto"},
        text={"format": {"type": "json_schema", "name": "out", "schema": {"type": "object"}, "strict": True}},
        temperature=0.2,
        store=True,
        metadata={"k": "v"},
        include=["reasoning.encrypted_content"],
        truncation="auto",
    )

    assert captured["tools"] == [
        {"type": "function", "function": {"name": "lookup", "description": "d", "parameters": {"type": "object"}}}
    ]
    assert captured["tool_choice"] == {"type": "function", "function": {"name": "lookup"}}
    assert captured["max_tokens"] == 64
    assert captured["reasoning_effort"] == "low"
    assert captured["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "out", "schema": {"type": "object"}, "strict": True},
    }
    assert captured["temperature"] == 0.2
    for dropped in ("store", "metadata", "include", "truncation", "text", "reasoning", "max_output_tokens"):
        assert dropped not in captured


@pytest.mark.asyncio
async def test_prompt_cache_key_is_dropped_for_a_provider_without_one() -> None:
    captured: dict[str, Any] = {}
    await _call(
        captured,
        _completion({"content": "ok"}),
        provider="anthropic",
        model="claude-haiku-4-5",
        input_data="hi",
        prompt_cache_key="k",
    )

    assert "prompt_cache_key" not in captured


@pytest.mark.asyncio
async def test_prompt_cache_key_reaches_a_provider_with_one() -> None:
    captured: dict[str, Any] = {}
    await _call(captured, _completion({"content": "ok"}), input_data="hi", prompt_cache_key="k")

    assert captured["prompt_cache_key"] == "k"


@pytest.mark.parametrize("field", ["previous_response_id", "conversation", "background"])
@pytest.mark.asyncio
async def test_server_state_fields_are_refused(field: str) -> None:
    with pytest.raises(UnsupportedParameterError, match=field):
        await _call(
            {}, _completion({"content": "ok"}), input_data="hi", **{field: "resp_1" if field != "background" else True}
        )


@pytest.mark.asyncio
async def test_hosted_tool_is_refused() -> None:
    with pytest.raises(UnsupportedParameterError, match="file_search"):
        await _call({}, _completion({"content": "ok"}), input_data="hi", tools=[{"type": "file_search"}])


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "tool_type", ["web_search_20250305", "web_search_20260209", "code_execution_20250522", "code_execution_20250825"]
)
async def test_anthropic_native_tools_preserve_options_alongside_functions(stream: bool, tool_type: str) -> None:
    name = tool_type.rsplit("_", 1)[0]
    native: dict[str, Any] = {"type": tool_type, "name": name, "cache_control": {"type": "ephemeral"}}
    if name == "web_search":
        native.update(
            max_uses=2, allowed_domains=["example.com"], user_location={"type": "approximate", "country": "US"}
        )
    function = {"type": "function", "name": "lookup", "parameters": {"type": "object"}}
    captured: dict[str, Any] = {}
    result = await _call(
        captured,
        _aiter([_chunk({"content": "ok"}, "stop")]) if stream else _completion({"content": "ok"}),
        provider="anthropic",
        model="claude-haiku-4-5",
        input_data="hi",
        tools=[native, function],
        tool_choice="auto",
        stream=stream,
    )
    if stream:
        _ = [event async for event in result]
    assert captured["tools"] == [
        native,
        {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}},
    ]
    assert captured["tool_choice"] == "auto"
    assert function == {"type": "function", "name": "lookup", "parameters": {"type": "object"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("cached_tokens", [None, 0])
async def test_bridged_usage_preserves_reported_cache_reads(stream: bool, cached_tokens: int | None) -> None:
    usage = {**_USAGE, "prompt_tokens_details": {"cached_tokens": cached_tokens}}
    if stream:
        source: Any = _aiter([_chunk({"content": "ok"}, "stop"), _chunk(None, usage=usage)])
    else:
        source = _completion({"content": "ok"}).model_copy(update={"usage": CompletionUsage.model_validate(usage)})
    result = await _call({}, source, provider="mistral", model="mistral-small-latest", input_data="hi", stream=stream)
    if stream:
        result = [event async for event in result][-1]
        captured = _ADAPTER.extract_stream_usage(result)
        response = result.response
    else:
        captured = _ADAPTER.extract_usage(result)
        response = result
    assert captured is not None
    assert reported_cache_read_tokens_of(captured) == cached_tokens
    assert response.model_dump()["usage"]["input_tokens_details"]["cached_tokens"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("server_tool_use", "searches"), [({"web_search_requests": 3}, 3), (None, 0)])
async def test_provider_searches_reach_responses_billing(
    stream: bool, server_tool_use: dict[str, int] | None, searches: int
) -> None:
    usage = {**_USAGE, "server_tool_use": server_tool_use}
    if stream:
        source: Any = _aiter([_chunk({"content": "ok"}), _chunk({}, finish_reason="stop"), _chunk(None, usage=usage)])
    else:
        completion = _completion({"content": "ok"})
        source = completion.model_copy(update={"usage": CompletionUsage.model_validate(usage)})
    result = await _call(
        {},
        source,
        provider="anthropic",
        model="claude-haiku-4-5",
        input_data="hi",
        tools=[{"type": "web_search_20250305", "name": "web_search"}],
        stream=stream,
    )
    response = [event async for event in result][-1].response if stream else result

    assert provider_web_searches(response) == searches


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "tool_type"),
    [
        ("mistral", "web_search_20250305"),
        ("bedrock", "web_search_20250305"),
        ("openai", "web_search_20250305"),
        ("anthropic", "web_search"),
        ("anthropic", "web_search_preview"),
        ("anthropic", "web_search_20250305_extra"),
        ("anthropic", "web_fetch_20250910"),
        ("anthropic", "code_execution_20250825"),
        ("anthropic", "file_search"),
    ],
)
async def test_unsupported_native_tool_provider_combinations_are_refused(provider: str, tool_type: str) -> None:
    captured: dict[str, Any] = {}
    with pytest.raises(UnsupportedParameterError, match=tool_type):
        await _call(
            captured,
            _completion({"content": "ok"}),
            provider=provider,
            input_data="hi",
            tools=[{"type": tool_type, "name": "web_search"}],
        )
    assert not captured


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "tool_type"),
    [
        ("mistral", "code_execution_20250825"),
        ("anthropic", "code_execution"),
        ("anthropic", "code_execution_20250825_extra"),
        ("anthropic", "code_interpreter"),
    ],
)
async def test_bridge_rejects_unsupported_code_execution_tools(provider: str, tool_type: str) -> None:
    with pytest.raises(UnsupportedParameterError, match=tool_type):
        await _call(
            {},
            _completion({"content": "ok"}),
            provider=provider,
            input_data="hi",
            tools=[{"type": tool_type, "name": "code_execution"}],
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("choice", [{"type": "web_search"}, {"type": "tool", "name": "web_search"}])
async def test_native_search_does_not_enable_unsupported_tool_choices(choice: dict[str, str]) -> None:
    with pytest.raises(UnsupportedParameterError, match="tool_choice"):
        await _call(
            {},
            _completion({"content": "ok"}),
            provider="anthropic",
            input_data="hi",
            tools=[{"type": "web_search_20250305", "name": "web_search"}],
            tool_choice=choice,
        )


@pytest.mark.asyncio
async def test_input_item_without_chat_equivalent_is_refused() -> None:
    with pytest.raises(UnsupportedParameterError, match="computer_call"):
        await _call({}, _completion({"content": "ok"}), input_data=[{"type": "computer_call", "id": "cc_1"}])


_IMAGE_PART = {"type": "input_image", "image_url": "data:image/png;base64,AA"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "item",
    [
        {"role": "developer", "content": [{"type": "input_text", "text": "rules"}, _IMAGE_PART]},
        {"role": "assistant", "content": [_IMAGE_PART]},
        {"type": "function_call_output", "call_id": "call_1", "output": [{"type": "input_image", "file_id": "f"}]},
    ],
    ids=["system", "assistant", "tool-image-without-url"],
)
async def test_unrepresentable_image_is_refused(item: dict[str, Any]) -> None:
    with pytest.raises(UnsupportedParameterError, match="input_image"):
        await _call({}, _completion({"content": "ok"}), input_data=[item])


@pytest.mark.asyncio
async def test_tool_images_follow_all_parallel_results_before_the_next_turn() -> None:
    captured: dict[str, Any] = {}
    await _call(
        captured,
        _completion({"content": "ok"}),
        provider="vllm",
        input_data=[
            {"type": "function_call", "call_id": "a", "name": "read", "arguments": "{}"},
            {"type": "function_call", "call_id": "b", "name": "read", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "a", "output": [_IMAGE_PART]},
            {"type": "reasoning", "summary": []},
            {
                "type": "function_call_output",
                "call_id": "b",
                "output": [
                    {"type": "input_text", "text": "Page 2 "},
                    {"type": "input_image", "image_url": "https://example.com/b.png", "detail": "low"},
                ],
            },
            {"role": "user", "content": "Compare them."},
        ],
    )
    assert captured["messages"][1:] == [
        {"role": "tool", "tool_call_id": "a", "content": "[tool image 1]"},
        {"role": "tool", "tool_call_id": "b", "content": "Page 2 [tool image 2]"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "[tool image 1]"},
                {"type": "image_url", "image_url": {"url": _IMAGE_PART["image_url"]}},
                {"type": "text", "text": "[tool image 2]"},
                {"type": "image_url", "image_url": {"url": "https://example.com/b.png", "detail": "low"}},
            ],
        },
        {"role": "user", "content": "Compare them."},
    ]


@pytest.mark.asyncio
async def test_tool_images_wait_for_an_interleaved_batch() -> None:
    captured: dict[str, Any] = {}
    await _call(
        captured,
        _completion({"content": "ok"}),
        provider="vllm",
        input_data=[
            {"type": "function_call", "call_id": "a", "name": "read", "arguments": "{}"},
            {"type": "function_call", "call_id": "b", "name": "read", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "b", "output": [_IMAGE_PART]},
            {"type": "function_call", "call_id": "c", "name": "read", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c", "output": "three"},
            {"type": "function_call_output", "call_id": "a", "output": "one"},
            {"type": "function_call", "call_id": "d", "name": "read", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "d", "output": "four"},
        ],
    )
    roles = [
        (message["role"], [call["id"] for call in message.get("tool_calls") or []]) for message in captured["messages"]
    ]
    assert roles == [
        ("assistant", ["a", "b", "c"]),
        ("tool", []),
        ("tool", []),
        ("tool", []),
        ("user", []),
        ("assistant", ["d"]),
        ("tool", []),
    ]


@pytest.mark.asyncio
async def test_trailing_orphan_tool_image_is_preserved() -> None:
    captured: dict[str, Any] = {}
    await _call(
        captured,
        _completion({"content": "ok"}),
        input_data=[{"type": "function_call_output", "call_id": "gone", "output": [_IMAGE_PART]}],
    )
    assert captured["messages"][0] == {"role": "user", "content": "[tool result]\n[tool image 1]"}
    assert captured["messages"][1]["content"][-1] == {
        "type": "image_url",
        "image_url": {"url": _IMAGE_PART["image_url"]},
    }


# ---------- non-streaming response ----------


@pytest.mark.asyncio
async def test_completion_translates_to_a_response() -> None:
    message = {
        "content": "Let me check.",
        "reasoning": "thinking",
        "tool_calls": [{"id": "call_9", "type": "function", "function": {"name": "lookup", "arguments": '{"q":1}'}}],
    }
    result = await _call(
        {},
        _completion(message, finish_reason="tool_calls"),
        input_data="hi",
        tools=[{"type": "function", "name": "lookup", "parameters": {"type": "object"}}],
    )

    assert isinstance(result, Response)
    assert result.status == "completed"
    assert result.model == "mistral-small-latest"
    assert [item.type for item in result.output] == ["reasoning", "message", "function_call"]
    assert result.output_text == "Let me check."
    call = result.output[2]
    assert call.call_id == "call_9"  # type: ignore[union-attr]
    assert call.name == "lookup"  # type: ignore[union-attr]
    assert call.arguments == '{"q":1}'  # type: ignore[union-attr]
    assert result.tools[0].name == "lookup"  # type: ignore[union-attr]
    assert result.usage is not None
    assert result.usage.input_tokens == 11
    assert result.usage.output_tokens == 7
    assert result.usage.total_tokens == 18
    assert result.usage.input_tokens_details.cached_tokens == 3
    assert result.usage.output_tokens_details.reasoning_tokens == 2
    assert getattr(result.usage.output_tokens_details, "image_tokens", None) == 4


@pytest.mark.asyncio
async def test_reasoning_item_id_carries_the_gateway_prefix() -> None:
    result = await _call({}, _completion({"content": "ok", "reasoning": "thinking"}), input_data="hi")

    assert result.output[0].type == "reasoning"
    assert result.output[0].id.startswith(REASONING_ITEM_ID_PREFIX)


def test_echoed_bridge_reasoning_is_stripped_but_a_providers_own_survives() -> None:
    own = {"type": "reasoning", "id": "rs_68a1b2c3", "summary": []}
    minted = {"type": "reasoning", "id": f"{REASONING_ITEM_ID_PREFIX}abc", "summary": []}
    minted_reference = {"type": "item_reference", "id": f"{REASONING_ITEM_ID_PREFIX}abc"}
    own_reference = {"type": "item_reference", "id": "rs_68a1b2c3"}
    message = {"role": "user", "content": "hi"}

    result = strip_gateway_minted_items([message, minted, minted_reference, own, own_reference])

    assert result == [message, own, own_reference]


@pytest.mark.parametrize(
    "prefix", [FILE_SEARCH_CALL_ID_PREFIX, WEB_SEARCH_CALL_ID_PREFIX, CODE_INTERPRETER_CALL_ID_PREFIX]
)
def test_a_reference_to_a_gateway_run_search_is_stripped_with_the_item(prefix: str) -> None:
    # No provider stored the gateway's own search items, so a reference to one would name nothing.
    kind = "file_search_call" if prefix == FILE_SEARCH_CALL_ID_PREFIX else "web_search_call"
    # A code interpreter item itself is kept as a message, so only its reference is dropped here.
    items = [] if prefix == CODE_INTERPRETER_CALL_ID_PREFIX else [{"type": kind, "id": f"{prefix}abc"}]
    minted_reference = {"type": "item_reference", "id": f"{prefix}abc"}
    own_reference = {"type": "item_reference", "id": "fs_68a1b2c3"}
    message = {"role": "user", "content": "hi"}

    result = strip_gateway_minted_items([message, *items, minted_reference, own_reference])

    assert result == [message, own_reference]


@pytest.mark.asyncio
async def test_length_finish_is_an_incomplete_response() -> None:
    result = await _call({}, _completion({"content": "cut"}, finish_reason="length"), input_data="hi")

    assert result.status == "incomplete"
    assert result.incomplete_details.reason == "max_output_tokens"


# ---------- streaming ----------


async def _stream(captured: dict[str, Any], chunks: list[ChatCompletionChunk], **kwargs: Any) -> list[Any]:
    stream = await _call(captured, _aiter(chunks), input_data="hi", stream=True, **kwargs)
    return [event async for event in stream]


@pytest.mark.asyncio
async def test_text_stream_emits_the_responses_event_sequence() -> None:
    captured: dict[str, Any] = {}
    events = await _stream(
        captured,
        [
            _chunk({"role": "assistant", "content": "Hel"}),
            _chunk({"content": "lo"}),
            _chunk({}, finish_reason="stop"),
            _chunk(None, usage=_USAGE),
        ],
    )

    assert captured["stream"] is True
    assert captured["stream_options"] == {"include_usage": True}
    assert [event.type for event in events] == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.content_part.added",
        "response.output_text.delta",
        "response.output_text.delta",
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.completed",
    ]
    assert [event.sequence_number for event in events] == list(range(len(events)))
    assert events[6].text == "Hello"
    completed = events[-1].response
    assert completed.status == "completed"
    assert completed.output_text == "Hello"
    assert completed.usage.input_tokens == 11
    assert completed.id == events[0].response.id


@pytest.mark.asyncio
async def test_streamed_tool_call_fragments_accumulate_into_a_function_call() -> None:
    events = await _stream(
        {},
        [
            _chunk({"reasoning": "plan"}),
            _chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": '{"q"'},
                        }
                    ]
                }
            ),
            _chunk({"tool_calls": [{"index": 0, "function": {"arguments": ": 1}"}}]}),
            _chunk({}, finish_reason="tool_calls"),
            _chunk(None, usage=_USAGE),
        ],
    )

    types = [event.type for event in events]
    assert types == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.content_part.added",
        "response.reasoning_text.delta",
        "response.reasoning_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.output_item.added",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.output_item.done",
        "response.completed",
    ]
    added = events[8]
    assert added.item.type == "function_call"
    assert added.item.name == "lookup"
    assert added.output_index == 1
    assert events[11].arguments == '{"q": 1}'
    final = events[-1].response.output
    assert [item.type for item in final] == ["reasoning", "function_call"]
    assert final[1].call_id == "call_1"
    assert final[1].arguments == '{"q": 1}'


@pytest.mark.asyncio
async def test_streamed_length_finish_ends_with_response_incomplete() -> None:
    events = await _stream({}, [_chunk({"content": "cut"}, finish_reason="length")])

    assert events[-1].type == "response.incomplete"
    assert events[-1].response.incomplete_details.reason == "max_output_tokens"


@pytest.mark.asyncio
async def test_failure_on_first_chunk_surfaces_before_any_event() -> None:
    async def failing() -> AsyncIterator[ChatCompletionChunk]:
        raise RuntimeError("upstream down")
        yield  # pragma: no cover

    stream = await _call({}, failing(), input_data="hi", stream=True)
    with pytest.raises(RuntimeError, match="upstream down"):
        await anext(stream)


@pytest.mark.asyncio
async def test_chunks_that_stop_short_of_a_finish_reason_are_a_cut_stream() -> None:
    """A chat stream that ends cleanly without ever reporting why it ended was cut, not finished."""
    stream = await _call(
        {}, _aiter([_chunk({"content": "par"}), _chunk({"content": "tial"})]), input_data="hi", stream=True
    )
    seen: list[str] = []

    with pytest.raises(IncompleteStreamError, match="2 chunks received"):
        async for event in stream:
            seen.append(event.type)  # noqa: PERF401 - the cut interrupts the loop, so a comprehension would keep nothing

    assert "response.output_text.delta" in seen
    assert "response.completed" not in seen
    assert "response.incomplete" not in seen


@pytest.mark.asyncio
async def test_a_stream_with_no_chunks_announces_nothing() -> None:
    """An empty upstream yields no events, so the stream fails as an empty chat stream does, not as a success."""
    events = await _stream({}, [])

    assert events == []


@pytest.mark.asyncio
async def test_failure_after_output_ends_the_stream_without_a_terminal_event() -> None:
    """A provider that drops the connection mid-stream must not read as a completed response."""

    async def cut() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk({"content": "partial"})
        raise ConnectionError("upstream dropped")

    stream = await _call({}, cut(), input_data="hi", stream=True)
    seen: list[str] = []

    with pytest.raises(ConnectionError, match="upstream dropped"):
        async for event in stream:
            seen.append(event.type)  # noqa: PERF401 - the cut interrupts the loop, so a comprehension would keep nothing

    assert "response.output_text.delta" in seen
    assert "response.completed" not in seen
    assert "response.incomplete" not in seen


async def _cut_after_usage() -> AsyncIterator[ChatCompletionChunk]:
    yield _chunk({"content": "partial"}, usage=_USAGE)


async def _dropped_after_usage() -> AsyncIterator[ChatCompletionChunk]:
    yield _chunk({"content": "partial"}, usage=_USAGE)
    raise ConnectionError("upstream dropped")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chunks", "raised"),
    [(_cut_after_usage, IncompleteStreamError), (_dropped_after_usage, ConnectionError)],
    ids=["ended-without-finishing", "connection-dropped"],
)
async def test_a_cut_stream_leaves_the_usage_the_provider_already_sent_on_its_failure(
    chunks: Any, raised: type[Exception]
) -> None:
    """No event carries usage before the response ends, so the usage a cut stream was sent rides on its failure."""
    stream = await _call({}, chunks(), input_data="hi", stream=True)

    with pytest.raises(raised) as failure:
        async for event in stream:
            assert _ADAPTER.extract_stream_usage(event) is None

    usage = _ADAPTER.extract_usage(cut_round_of(failure.value))
    assert usage is not None
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (11, 7, 18)
    assert cache_read_tokens_of(usage) == 3


@pytest.mark.asyncio
async def test_a_stream_cut_before_any_usage_leaves_none_on_its_failure() -> None:
    stream = await _call({}, _aiter([_chunk({"content": "partial"})]), input_data="hi", stream=True)

    with pytest.raises(IncompleteStreamError) as failure:
        async for _ in stream:
            pass

    assert cut_round_of(failure.value) is None


# ---------- gateway tool loop over the bridge ----------


class _Pool:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    @property
    def openai_tools(self) -> list[dict[str, Any]]:
        return [{"type": "function", "function": {"name": "fetch_url", "description": "", "parameters": {}}}]

    def owns_tool(self, name: str) -> bool:
        return name == "fetch_url"

    def purpose_hints(self) -> list[tuple[str, str]]:
        return []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        self.calls.append((name, arguments))
        return "page text"


_TOOL_CALL = {"id": "call_1", "type": "function", "function": {"name": "fetch_url", "arguments": '{"u": "x"}'}}


@pytest.mark.asyncio
async def test_tool_loop_replays_its_own_turn_through_the_bridge() -> None:
    replies = iter(
        [_completion({"content": None, "tool_calls": [_TOOL_CALL]}, "tool_calls"), _completion({"content": "done"})]
    )
    sent: list[list[dict[str, Any]]] = []

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        sent.append(kwargs["messages"])
        return next(replies)

    pool = _Pool()
    with patch(_ACOMPLETION, new=fake_acompletion):
        result = await responses_tool_loop(
            completion_kwargs={
                "provider": LLMProvider.MISTRAL,
                "model": "mistral-small-latest",
                "input_data": [{"role": "user", "content": "fetch x"}],
            },
            pool=cast(Any, pool),
            max_iterations=3,
        )

    assert pool.calls == [("fetch_url", {"u": "x"})]
    assert sent[1][1:] == [
        {"role": "assistant", "content": None, "tool_calls": [_TOOL_CALL]},
        {"role": "tool", "tool_call_id": "call_1", "content": "page text"},
    ]
    assert result.output_text == "done"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "required"])
@pytest.mark.parametrize("max_iterations", [2, 3])
async def test_gateway_call_preserves_namespaced_allowlist(mode: str, max_iterations: int) -> None:
    fetch = {"type": "function", "name": "fetch_url"}
    tools = [
        {"type": "namespace", "name": "client", "description": "Local", "tools": [fetch]},
        {"type": "function", "name": "delete"},
    ]
    choice = {"type": "allowed_tools", "mode": mode, "tools": [fetch, {**fetch, "namespace": "client"}]}
    pool = _Pool()
    replies = [_completion({"tool_calls": [_TOOL_CALL]}, "tool_calls"), _completion({"content": "done"})]
    with patch(_ACOMPLETION, side_effect=replies) as completion:
        await responses_tool_loop(
            completion_kwargs={
                "provider": LLMProvider.MISTRAL,
                "model": "mistral-small-latest",
                "input_data": "fetch x",
                "tools": tools,
                "tool_choice": choice,
            },
            pool=cast(Any, pool),
            max_iterations=max_iterations,
            use_budget=ToolUseBudget({"fetch_url": 1}),
        )
    assert pool.calls == [("fetch_url", {"u": "x"})]
    assert completion.call_args_list[1].kwargs["tool_choice"] == {
        "type": "allowed_tools",
        "allowed_tools": {"mode": mode, "tools": [{"type": "function", "function": {"name": "client__fetch_url"}}]},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("cached_tokens", [None, 0])
async def test_streaming_tool_loop_runs_a_bridged_tool_call(cached_tokens: int | None) -> None:
    first_usage = {**_USAGE, "prompt_tokens_details": {"cached_tokens": cached_tokens}}
    final_usage = {**_USAGE, "prompt_tokens_details": None}
    turns = iter(
        [
            [
                _chunk({"tool_calls": [{"index": 0, **_TOOL_CALL}]}),
                _chunk({}, finish_reason="tool_calls"),
                _chunk(None, usage=first_usage),
            ],
            [_chunk({"content": "done"}, finish_reason="stop"), _chunk(None, usage=final_usage)],
        ]
    )
    sent: list[list[dict[str, Any]]] = []

    async def fake_acompletion(**kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        sent.append(kwargs["messages"])
        return _aiter(next(turns))

    pool = _Pool()
    with patch(_ACOMPLETION, new=fake_acompletion):
        events: list[Any] = [
            event
            async for event in responses_tool_loop_stream(
                completion_kwargs={
                    "provider": LLMProvider.MISTRAL,
                    "model": "mistral-small-latest",
                    "input_data": [{"role": "user", "content": "fetch x"}],
                    "stream": True,
                },
                pool=cast(Any, pool),
                max_iterations=3,
            )
        ]

    assert pool.calls == [("fetch_url", {"u": "x"})]
    assert sent[1][-1] == {"role": "tool", "tool_call_id": "call_1", "content": "page text"}
    types = [event.type for event in events]
    assert types.count("response.created") == 1
    assert types[-1] == "response.completed"
    assert "function_call" not in [getattr(getattr(event, "item", None), "type", None) for event in events]
    assert events[-1].response.output_text == "done"
    captured = _ADAPTER.extract_stream_usage(events[-1])
    assert captured is not None
    assert reported_cache_read_tokens_of(captured) == cached_tokens


# ---------- /responses missing on a custom api_base ----------


def _missing_route(status_code: int = 404, message: str = "Not Found") -> AnyLLMError:
    return AnyLLMError(message, provider_name="openai", status_code=status_code)


async def _call_responses(native_error: AnyLLMError, **kwargs: Any) -> tuple[Any, list[dict[str, Any]]]:
    chat_calls: list[dict[str, Any]] = []

    async def native(**_: Any) -> Any:
        raise native_error

    async def fake_acompletion(**call_kwargs: Any) -> Any:
        chat_calls.append(call_kwargs)
        return _completion({"content": "pong"})

    request = {
        "provider": LLMProvider.OPENAI,
        "model": "local-model",
        "api_key": "sk",
        "api_base": "http://llm.internal/v1",
        "input_data": "ping",
        **kwargs,
    }
    with patch(_ACOMPLETION, new=fake_acompletion):
        return await call_responses(native, request), chat_calls


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [404, 405, 501])
async def test_missing_responses_route_on_a_custom_api_base_falls_back_to_chat(status_code: int) -> None:
    result, chat_calls = await _call_responses(_missing_route(status_code))

    assert isinstance(result, Response)
    assert result.output_text == "pong"
    assert chat_calls[0]["api_base"] == "http://llm.internal/v1"
    assert chat_calls[0]["messages"] == [{"role": "user", "content": "ping"}]


@pytest.mark.asyncio
async def test_not_found_without_a_custom_api_base_is_not_retried() -> None:
    with pytest.raises(AnyLLMError, match="Not Found"):
        await _call_responses(_missing_route(), api_base=None)


@pytest.mark.asyncio
async def test_other_native_failures_are_not_retried() -> None:
    with pytest.raises(AnyLLMError):
        await _call_responses(AnyLLMError("bad request", status_code=400))


@pytest.mark.asyncio
async def test_request_the_bridge_cannot_translate_reraises_the_native_error() -> None:
    error = ModelNotFoundError("no such item", status_code=404)

    with pytest.raises(ModelNotFoundError) as raised:
        await _call_responses(error, previous_response_id="resp_1")

    assert raised.value is error


@pytest.mark.asyncio
@pytest.mark.parametrize("message", ["Item with id 'rs_1' not found", "The model `x` does not exist"])
async def test_not_found_naming_an_item_or_model_is_not_taken_for_a_missing_route(message: str) -> None:
    with pytest.raises(AnyLLMError, match="not found|does not exist"):
        await _call_responses(_missing_route(404, message))


@pytest.mark.asyncio
async def test_item_or_model_wording_does_not_hold_back_405_or_501() -> None:
    result, _ = await _call_responses(_missing_route(405, "Method not allowed for this model"))

    assert result.output_text == "pong"


@pytest.mark.asyncio
async def test_chat_side_unsupported_parameter_is_not_replaced_by_the_native_error() -> None:
    async def native(**_: Any) -> Any:
        raise _missing_route()

    async def refusing_acompletion(**_: Any) -> Any:
        raise UnsupportedParameterError("reasoning_effort", "openai")

    request = {"provider": LLMProvider.OPENAI, "model": "m", "api_base": "http://llm.internal/v1", "input_data": "hi"}
    with patch(_ACOMPLETION, new=refusing_acompletion), pytest.raises(UnsupportedParameterError):
        await call_responses(native, request)


def test_omitting_effort_drops_an_empty_extra_body_without_mutating_provider_defaults() -> None:
    defaults = {"reasoning_effort": "high"}
    fields = {"extra_body": defaults}
    apply_reasoning_preference(fields, "true")
    assert "extra_body" not in fields
    assert defaults == {"reasoning_effort": "high"}


@pytest.mark.asyncio
async def test_responses_only_extra_body_keys_stay_out_of_the_chat_request() -> None:
    _, chat_calls = await _call_responses(
        _missing_route(),
        extra_body={"input": [{"role": "user", "content": "ping"}], "client_metadata": {"a": 1}, "top_k": 4},
    )

    assert chat_calls[0]["extra_body"] == {"top_k": 4}


@pytest.mark.asyncio
async def test_extra_body_holding_only_responses_keys_is_dropped() -> None:
    _, chat_calls = await _call_responses(_missing_route(), extra_body={"input": []})

    assert "extra_body" not in chat_calls[0]


@pytest.mark.asyncio
async def test_streaming_request_falls_back_to_a_bridged_event_stream() -> None:
    async def native(**_: Any) -> Any:
        raise _missing_route()

    async def fake_acompletion(**call_kwargs: Any) -> Any:
        assert call_kwargs["stream"] is True
        return _aiter([_chunk({"role": "assistant", "content": "po"}), _chunk({"content": "ng"}, "stop")])

    request = {
        "provider": LLMProvider.OPENAI,
        "model": "m",
        "api_base": "http://llm.internal/v1",
        "input_data": "hi",
        "stream": True,
    }
    with patch(_ACOMPLETION, new=fake_acompletion):
        stream = await call_responses(native, request)
        types = [event.type async for event in stream]

    assert types[0] == "response.created"
    assert types[-1] == "response.completed"


# ---------- a native /responses that refuses the model ----------


def _model_refused(status_code: int = 400, message: str = "This model does not support Responses API") -> AnyLLMError:
    return AnyLLMError(message, provider_name="nebius", status_code=status_code)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "This model does not support Responses API",
        "The Responses API is not supported for this model",
        "model google/x is unsupported on the responses endpoint",
        "The Responses API is unavailable for this model",
        "This model doesn’t support Responses API",
        "Model gemma-3 27b does not support Responses API",
        "This model does not support the /v1/responses endpoint",
        "Responses API is not supported for model gemma-3-27b-it.",
    ],
)
async def test_native_refusal_of_the_model_is_served_as_a_chat_completion(message: str) -> None:
    result, chat_calls = await _call_responses(
        _model_refused(message=message), provider=LLMProvider.NEBIUS, api_base=None
    )

    assert result.output_text == "pong"
    assert len(chat_calls) == 1
    assert chat_calls[0]["provider"] == LLMProvider.NEBIUS


@pytest.mark.asyncio
async def test_native_refusal_of_a_streamed_request_is_served_as_a_bridged_event_stream() -> None:
    async def native(**_: Any) -> Any:
        raise _model_refused()

    async def fake_acompletion(**call_kwargs: Any) -> Any:
        assert call_kwargs["stream"] is True
        return _aiter([_chunk({"role": "assistant", "content": "ok"}, "stop")])

    request = {"provider": LLMProvider.NEBIUS, "model": "m", "input_data": "hi", "stream": True}
    with patch(_ACOMPLETION, new=fake_acompletion):
        stream = await call_responses(native, request)
        types = [event.type async for event in stream]

    assert types[0] == "response.created"
    assert types[-1] == "response.completed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "message"),
    [
        (400, "max_output_tokens must be at least 16"),
        (400, "Responses API: unsupported parameter 'foo'"),
        (400, "temperature is not supported by Responses API"),
        (400, "temperature is not supported by Responses API for this model"),
        (400, "This model does not support temperature on the Responses API"),
        (400, "Invalid model"),
        (400, "Responses API is not supported with model features like tools"),
        (400, "Responses API is not supported for model reasoning items"),
        (500, "This model does not support Responses API"),
        (401, "This model does not support Responses API"),
    ],
)
async def test_other_native_failures_without_a_model_refusal_are_not_retried(status_code: int, message: str) -> None:
    with pytest.raises(AnyLLMError):
        await _call_responses(_model_refused(status_code, message), provider=LLMProvider.NEBIUS, api_base=None)


@pytest.mark.asyncio
async def test_a_refusal_naming_a_request_field_is_not_taken_for_a_model_refusal() -> None:
    error = AnyLLMError("This model does not support Responses API", status_code=400, param="tools")

    with pytest.raises(AnyLLMError):
        await _call_responses(error, provider=LLMProvider.NEBIUS, api_base=None)


@pytest.mark.asyncio
async def test_a_refusal_whose_param_is_the_model_is_served_as_a_chat_completion() -> None:
    error = AnyLLMError("This model does not support Responses API", status_code=400, param="model")

    result, _ = await _call_responses(error, provider=LLMProvider.NEBIUS, api_base=None)

    assert result.output_text == "pong"


@pytest.mark.asyncio
@pytest.mark.parametrize("unified", ["", "1"])
@pytest.mark.parametrize(
    "body",
    [
        {"detail": "This model does not support Responses API"},
        {
            "error": {
                "message": "This model does not support Responses API",
                "type": "invalid_request_error",
                "param": "model",
            }
        },
    ],
)
async def test_a_refusal_raised_by_the_provider_sdk_is_served_as_a_chat_completion(
    body: dict[str, Any], unified: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refusal as any-llm raises it: the SDK's own error, or with unified exceptions its wrapper."""
    monkeypatch.setenv("ANY_LLM_UNIFIED_EXCEPTIONS", unified)
    transport = httpx.MockTransport(lambda _: httpx.Response(400, json=body))
    chat_calls: list[dict[str, Any]] = []

    async def fake_acompletion(**call_kwargs: Any) -> Any:
        chat_calls.append(call_kwargs)
        return _completion({"content": "pong"})

    async with httpx.AsyncClient(transport=transport) as http_client:
        nebius = AnyLLM.create(LLMProvider.NEBIUS, api_key="sk", http_client=http_client)

        async def native(**kwargs: Any) -> Any:
            return await nebius.aresponses(model=kwargs["model"], input_data=kwargs["input_data"])

        request = {
            "provider": LLMProvider.NEBIUS,
            "model": "google/gemma-3-27b-it",
            "api_key": "sk",
            "input_data": "hi",
        }
        with patch(_ACOMPLETION, new=fake_acompletion):
            result = await call_responses(native, request)

    assert result.output_text == "pong"
    assert len(chat_calls) == 1


@pytest.mark.asyncio
async def test_model_refusal_the_bridge_cannot_translate_reraises_the_native_error() -> None:
    error = _model_refused()

    with pytest.raises(AnyLLMError) as raised:
        await _call_responses(error, provider=LLMProvider.NEBIUS, api_base=None, previous_response_id="resp_1")

    assert raised.value is error


@pytest.fixture
def minted_items(monkeypatch: pytest.MonkeyPatch) -> OrderedDict[str, dict[str, Any]]:
    """A fresh per-process item cache, so one test's minted items cannot resolve another's references."""
    from gateway.services.inference import _responses_bridge as bridge

    cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
    monkeypatch.setattr(bridge, "_minted_items", cache)
    return cache


@pytest.mark.usefixtures("minted_items")
def test_item_reference_resolves_to_a_minted_item_and_unknown_ones_are_dropped() -> None:
    from gateway.services.inference import _responses_bridge as bridge

    bridge._remember_minted_items(
        [
            bridge._message_item("msg_known", "earlier answer", "completed"),
            bridge._function_call_item("fc_known", "call_1", "lookup", "{}", "completed"),
        ]
    )
    messages = bridge._messages(
        [
            {"role": "user", "content": "hi"},
            {"type": "item_reference", "id": "msg_known"},
            {"type": "item_reference", "id": "fc_known"},
            {"type": "item_reference", "id": "msg_unknown"},
            {"type": "function_call_output", "call_id": "call_1", "output": "42"},
        ],
        None,
        "bedrock",
    )
    assert messages == [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "earlier answer",
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "42"},
    ]


def test_tool_result_without_its_call_becomes_user_text() -> None:
    from gateway.services.inference import _responses_bridge as bridge

    messages = bridge._messages(
        [{"type": "function_call_output", "call_id": "call_gone", "output": "42"}], None, "bedrock"
    )
    assert messages == [{"role": "user", "content": "[tool result]\n42"}]


@pytest.mark.usefixtures("minted_items")
@pytest.mark.asyncio
async def test_a_bridged_response_s_items_resolve_as_references_on_the_next_turn() -> None:
    tool_call = {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": '{"q": 1}'}}
    first = await _call(
        {}, _completion({"content": "checking", "tool_calls": [tool_call]}, "tool_calls"), input_data="hi"
    )
    references = [{"type": "item_reference", "id": item.id} for item in first.output]
    assert [item.type for item in first.output] == ["message", "function_call"]

    captured: dict[str, Any] = {}
    await _call(
        captured,
        _completion({"content": "done"}),
        input_data=[
            {"role": "user", "content": "hi"},
            *references,
            {"type": "function_call_output", "call_id": "call_1", "output": "one"},
        ],
    )

    assert captured["messages"] == [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "checking",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": '{"q": 1}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "one"},
    ]


@pytest.mark.asyncio
async def test_a_streamed_response_s_items_are_kept_once_it_completes(
    minted_items: OrderedDict[str, dict[str, Any]],
) -> None:
    chunks = [_chunk({"role": "assistant", "content": "po"}), _chunk({"content": "ng"}, "stop")]
    stream = await _call({}, _aiter(chunks), input_data="hi", stream=True)
    events = [event async for event in stream]

    completed = events[-1]
    assert completed.type == "response.completed"
    [message] = completed.response.output
    assert list(minted_items) == [message.id]
    assert minted_items[message.id]["content"][0]["text"] == "pong"


def test_the_minted_item_cache_evicts_the_least_recently_minted(
    minted_items: OrderedDict[str, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from gateway.services.inference import _responses_bridge as bridge

    monkeypatch.setattr(bridge, "_MINTED_ITEMS_MAX", 2)
    first, second, third = (bridge._message_item(f"msg_{n}", str(n), "completed") for n in range(3))

    bridge._remember_minted_items([first, second])
    # Minting an id again makes it the newest, so the next eviction takes the other one.
    bridge._remember_minted_items([first])
    bridge._remember_minted_items([third])

    assert list(minted_items) == ["msg_0", "msg_2"]
    messages = bridge._messages(
        [{"type": "item_reference", "id": item_id} for item_id in ("msg_0", "msg_1", "msg_2")], None, "bedrock"
    )
    assert [m["content"] for m in messages] == ["0", "2"]


@pytest.mark.usefixtures("minted_items")
def test_only_message_and_function_call_items_are_kept() -> None:
    from gateway.services.inference import _responses_bridge as bridge

    bridge._remember_minted_items(
        [bridge._reasoning_item("rs_1", "thinking", "completed"), {"type": "message", "role": "assistant"}]
    )

    assert bridge._messages([{"type": "item_reference", "id": "rs_1"}], None, "bedrock") == []


# ---------- end-user identifier ----------


@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        (LLMProvider.ANTHROPIC, {"metadata": {"user_id": "id"}}),
        (LLMProvider.BEDROCK, {"requestMetadata": {"otari_user": "id"}}),
        (LLMProvider.DEEPSEEK, {"user": "id"}),
        (LLMProvider.MISTRAL, {}),
    ],
)
@pytest.mark.asyncio
async def test_a_safety_identifier_reaches_a_bridged_provider_in_its_own_field(
    provider: LLMProvider, expected: dict[str, Any]
) -> None:
    captured: dict[str, Any] = {}
    await _call(captured, _completion({"content": "ok"}), provider=provider, input_data="hi", safety_identifier="id")

    assert "safety_identifier" not in captured
    assert {key: captured[key] for key in ("user", "metadata", "requestMetadata") if key in captured} == expected


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ("none", {}),
        ("user", {"user": "id"}),
        ("default", {"metadata": {"user_id": "id"}}),
    ],
)
@pytest.mark.asyncio
async def test_a_bridged_provider_honors_the_end_user_field_override(override: str, expected: dict[str, Any]) -> None:
    """The bridge chooses the chat field, so the operator's choice has to reach that step too."""
    model = "claude-sonnet-4-6"
    fields = responses_user_fields(LLMProvider.ANTHROPIC, "id", model=model, overrides={f"anthropic:{model}": override})
    captured: dict[str, Any] = {}
    await _call(
        captured,
        _completion({"content": "ok"}),
        provider=LLMProvider.ANTHROPIC,
        model=model,
        input_data="hi",
        **fields,
    )

    assert "safety_identifier" not in captured
    assert {key: captured[key] for key in ("user", "metadata", "requestMetadata") if key in captured} == expected


# ---------- an upstream Otari's stream ----------


@pytest.mark.asyncio
async def test_otari_provider_stream_of_raw_event_dicts_is_typed() -> None:
    # Another Otari serving a bridged model (deepinfra, here) sends this sequence,
    # which any-llm's Otari provider hands over as plain dicts.
    bridged = await _stream(
        {},
        [
            _chunk({"role": "assistant", "reasoning": {"content": "Hmm"}}),
            _chunk({"content": "Hi"}),
            _chunk({}, finish_reason="stop"),
            _chunk(None, usage=_USAGE),
        ],
        provider=LLMProvider.DEEPINFRA,
    )
    raw = [event.model_dump(mode="json", exclude_none=True) for event in bridged]
    closed = False

    async def raw_events() -> AsyncIterator[dict[str, Any]]:
        nonlocal closed
        try:
            for event in raw:
                yield event
        finally:
            closed = True

    async def native(**_: Any) -> Any:
        return raw_events()

    stream = await call_responses(
        native, {"provider": LLMProvider.OTARI, "model": "deepinfra:m", "input_data": "hi", "stream": True}
    )
    events = [event async for event in stream]

    assert [type(event) for event in events] == [type(event) for event in bridged]
    assert [event.type for event in events] == [event["type"] for event in raw]
    assert events[-1].response.usage.input_tokens == 11
    assert all(_ADAPTER.format_chunk(event).startswith(f"event: {event.type}\n") for event in events)
    assert closed


@pytest.mark.asyncio
async def test_otari_provider_usage_without_cache_writes_is_typed() -> None:
    """An Otari on an older openai SDK reports usage without ``cache_write_tokens``, which reads as none."""
    bridged = await _stream({}, [_chunk({"content": "Hi"}, finish_reason="stop"), _chunk(None, usage=_USAGE)])
    raw = [event.model_dump(mode="json", exclude_none=True) for event in bridged]
    del raw[-1]["response"]["usage"]["input_tokens_details"]["cache_write_tokens"]

    async def raw_events() -> AsyncIterator[dict[str, Any]]:
        for event in raw:
            yield event

    async def native(**_: Any) -> Any:
        return raw_events()

    stream = await call_responses(
        native, {"provider": LLMProvider.OTARI, "model": "deepinfra:m", "input_data": "hi", "stream": True}
    )
    events = [event async for event in stream]

    assert events[-1].response.usage.input_tokens_details.cache_write_tokens == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_namespace_round_trip(stream: bool) -> None:
    captured: dict[str, Any] = {}
    lookup = {"type": "function", "name": "lookup", "description": "Find by email", "parameters": {"type": "object"}}
    tools = [lookup, {"type": "namespace", "name": "crm", "description": "Contacts", "tools": [lookup]}]
    call = {"id": "call_1", "type": "function", "function": {"name": "crm__lookup", "arguments": "{}"}}
    if stream:
        events = await _stream(captured, [_chunk({"tool_calls": [{"index": 0, **call}]}, "tool_calls")], tools=tools)
        items = [
            event.item for event in events if event.type in ("response.output_item.added", "response.output_item.done")
        ]
        assert [(item.namespace, item.name) for item in items] == [("crm", "lookup")] * 2
        response = events[-1].response
    else:
        response = await _call(
            captured, _completion({"tool_calls": [call]}, "tool_calls"), input_data="hi", tools=tools
        )
    assert [tool["function"]["name"] for tool in captured["tools"]] == ["lookup", "crm__lookup"]
    assert captured["tools"][1]["function"]["description"] == "Contacts\n\nFind by email"
    item = response.output[0]
    assert (item.namespace, item.name) == ("crm", "lookup")
    await _call(
        captured,
        _completion({"content": "ok"}),
        input_data=[item.model_dump(), {"type": "function_call_output", "call_id": "call_1", "output": "ok"}],
    )
    assert captured["messages"][0]["tool_calls"] == [call]


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True])
async def test_namespace_collision_is_refused(reverse: bool) -> None:
    tools = [
        {"type": "namespace", "name": "crm", "tools": [{"type": "function", "name": "lookup"}]},
        {"type": "function", "name": "crm__lookup"},
    ]
    with pytest.raises(UnsupportedParameterError, match="ambiguous namespace"):
        await _call({}, _completion({"content": "ok"}), input_data="hi", tools=tools[::-1] if reverse else tools)


@pytest.mark.asyncio
async def test_long_namespace_members_keep_distinct_chat_names() -> None:
    captured: dict[str, Any] = {}
    members = [{"type": "function", "name": "lookup_" + suffix} for suffix in ("email", "phone")]
    tools = [{"type": "namespace", "name": "a" * 64, "description": "Contacts", "tools": members}]
    await _call(captured, _completion({"content": "ok"}), input_data="hi", tools=tools)
    names = {tool["function"]["name"] for tool in captured["tools"]}
    assert len(names) == 2
    assert all(len(name) <= 64 for name in names)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("members", "message"),
    [([], "namespace tool"), ([{"type": "custom", "name": "apply_patch"}], "namespace member")],
)
async def test_namespace_rejects_missing_or_unsupported_members(members: list[dict[str, str]], message: str) -> None:
    tools = [{"type": "namespace", "name": "editor", "tools": members}]
    captured: dict[str, Any] = {}
    with pytest.raises(UnsupportedParameterError, match=message):
        await _call(captured, _completion({"content": "ok"}), input_data="hi", tools=tools)
    assert not captured


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_namespaced_call_stays_with_caller_when_gateway_owns_same_name(stream: bool) -> None:
    call = {**_TOOL_CALL, "function": {"name": "client__fetch_url", "arguments": "{}"}}
    member = {"type": "function", "name": "fetch_url", "parameters": {"type": "object"}}
    kwargs = {
        "provider": LLMProvider.MISTRAL,
        "model": "mistral-small-latest",
        "input_data": "fetch x",
        "tools": [{"type": "namespace", "name": "client", "description": "Local", "tools": [member]}],
        "stream": stream,
    }

    async def fake_acompletion(**_: Any) -> Any:
        if stream:
            return _aiter([_chunk({"tool_calls": [{"index": 0, **call}]}, "tool_calls"), _chunk(None, usage=_USAGE)])
        return _completion({"tool_calls": [call]}, "tool_calls")

    pool = _Pool()
    with patch(_ACOMPLETION, new=fake_acompletion):
        if stream:
            events: list[Any] = [
                event
                async for event in responses_tool_loop_stream(
                    completion_kwargs=kwargs, pool=cast(Any, pool), max_iterations=2
                )
            ]
            response = events[-1].response
        else:
            response = await responses_tool_loop(completion_kwargs=kwargs, pool=cast(Any, pool), max_iterations=2)
    assert pool.calls == []
    assert (response.output[0].namespace, response.output[0].name) == ("client", "fetch_url")


@pytest.mark.asyncio
@pytest.mark.parametrize("namespaced_history", [True, False])
async def test_replayed_call_cannot_alias_a_different_current_tool(namespaced_history: bool) -> None:
    plain = {"type": "function", "name": "crm__lookup"}
    namespace = {"type": "namespace", "name": "crm", "tools": [{"type": "function", "name": "lookup"}]}
    identity = {"namespace": "crm", "name": "lookup"} if namespaced_history else {"name": "crm__lookup"}
    history = [{"type": "function_call", "call_id": "c1", "arguments": "{}", **identity}]
    with pytest.raises(UnsupportedParameterError, match="ambiguous namespace"):
        await _call(
            {}, _completion({"content": "ok"}), input_data=history, tools=[plain if namespaced_history else namespace]
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_completed_call_without_argument_fragments_has_an_empty_object(stream: bool) -> None:
    call = {**_TOOL_CALL, "function": {"name": "fetch_url", "arguments": ""}}
    if stream:
        events = await _stream({}, [_chunk({"tool_calls": [{"index": 0, **call}]}, "tool_calls")])
        assert next(e.item.arguments for e in events if e.type == "response.output_item.added") == ""
        assert next(e.arguments for e in events if e.type == "response.function_call_arguments.done") == "{}"
        response = events[-1].response
    else:
        response = await _call({}, _completion({"tool_calls": [call]}, "tool_calls"), input_data="hi")
    assert response.output[0].arguments == "{}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("namespaces", "plain", "choice", "expected"),
    [
        (["crm"], False, {"name": "lookup"}, "crm__lookup"),
        (["crm"], True, {"name": "lookup"}, "lookup"),
        (["crm", "mail"], True, {"name": "lookup", "namespace": "mail"}, "mail__lookup"),
        (["crm", "mail"], False, {"name": "lookup"}, None),
        (["crm"], False, {"namespace": "crm"}, None),
        (["crm"], True, {"name": "lookup", "namespace": ""}, None),
        (["crm"], True, {"name": "lookup", "namespace": "missing"}, None),
    ],
)
async def test_namespace_tool_choice_uses_declared_chat_name(
    namespaces: list[str], plain: bool, choice: dict[str, str], expected: str | None
) -> None:
    member = {"type": "function", "name": "lookup", "parameters": {"type": "object"}}
    tools: list[dict[str, Any]] = [
        {"type": "namespace", "name": name, "description": "Tools", "tools": [member]} for name in namespaces
    ]
    if plain:
        tools.append(member)
    captured: dict[str, Any] = {}
    request = _call(
        captured,
        _completion({"content": "ok"}),
        input_data="hi",
        tools=tools,
        tool_choice={"type": "function", **choice},
    )
    if expected is None:
        with pytest.raises(UnsupportedParameterError, match="tool_choice"):
            await request
        assert not captured
    else:
        await request
        assert captured["tool_choice"] == {"type": "function", "function": {"name": expected}}


@pytest.mark.asyncio
@pytest.mark.parametrize("allowlist", [False, True])
@pytest.mark.parametrize("declared", [False, True])
async def test_chat_alias_cannot_select_a_different_responses_function(allowlist: bool, declared: bool) -> None:
    lookup = {"type": "function", "name": "lookup"}
    choice: dict[str, Any] = {"type": "function", "name": "crm__lookup"}
    tools = [{"type": "namespace", "name": "crm", "description": "Contacts", "tools": [lookup]}]
    if declared:
        tools.append({"type": "namespace", "name": "mail", "description": "Inbox", "tools": [choice]})
    if allowlist:
        choice = {"type": "allowed_tools", "mode": "auto", "tools": [choice]}
    captured: dict[str, Any] = {}
    request = _call(captured, _completion({"content": "ok"}), input_data="hi", tools=tools, tool_choice=choice)
    if not declared:
        with pytest.raises(UnsupportedParameterError, match="tool_choice"):
            await request
        assert not captured
        return
    await request
    sent = captured["tool_choice"]
    if allowlist:
        [sent] = sent["allowed_tools"]["tools"]
    assert sent == {"type": "function", "function": {"name": "mail__crm__lookup"}}


@pytest.mark.asyncio
async def test_allowed_tools_uses_chat_names_without_expanding_the_allowlist() -> None:
    lookup = {"type": "function", "name": "lookup"}
    tools = [
        {"type": "namespace", "name": "crm", "description": "Contacts", "tools": [lookup]},
        {"type": "function", "name": "delete"},
    ]
    choice = {"type": "allowed_tools", "mode": "auto", "tools": [lookup]}
    captured: dict[str, Any] = {}
    await _call(captured, _completion({"content": "ok"}), input_data="hi", tools=tools, tool_choice=choice)
    assert captured["tool_choice"] == {
        "type": "allowed_tools",
        "allowed_tools": {"mode": "auto", "tools": [{"type": "function", "function": {"name": "crm__lookup"}}]},
    }


def _lookup_call(index: int) -> dict[str, Any]:
    function = {"name": "lookup", "arguments": "{}"}
    return {"tool_calls": [{"index": index, "id": f"call_{index}", "type": "function", "function": function}]}


@pytest.mark.asyncio
async def test_streamed_items_after_a_closed_one_do_not_repeat_its_text() -> None:
    events = await _stream(
        {},
        [
            _chunk({"reasoning": "R1"}),
            _chunk({"content": "A"}),
            _chunk(_lookup_call(0)),
            _chunk({"reasoning": "R2"}),
            _chunk({"content": "B"}),
            _chunk({}, finish_reason="stop"),
        ],
    )

    done = [
        event.text for event in events if event.type in ("response.output_text.done", "response.reasoning_text.done")
    ]
    assert done == ["R1", "A", "R2", "B"]
    final = [item.content[0].text for item in events[-1].response.output if item.type != "function_call"]
    assert final == ["R1", "A", "R2", "B"]


@pytest.mark.asyncio
async def test_a_streamed_refusal_is_a_refusal_part() -> None:
    events = await _stream(
        {},
        [_chunk({"content": "So. "}), _chunk({"refusal": "I "}), _chunk({"refusal": "cannot."}, finish_reason="stop")],
    )

    assert [(e.content_index, e.delta) for e in events if e.type == "response.refusal.delta"] == [
        (1, "I "),
        (1, "cannot."),
    ]
    assert [e.refusal for e in events if e.type == "response.refusal.done"] == ["I cannot."]
    [message] = events[-1].response.output
    assert [part.type for part in message.content] == ["output_text", "refusal"]
    assert message.content[0].text == "So. "
    assert message.content[1].refusal == "I cannot."
