from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

from any_llm.types.completion import CompletionUsage

from gateway.api.routes._guardrail_targets import AnswerPart
from gateway.api.routes._guardrails import RequestGuardrails
from gateway.exceptions.guardrails_exceptions import AnswerRefused
from gateway.streaming import close_stream_quietly, merge_stream_usage

_RESPONSES_CALLS = {"function_call": "arguments", "custom_tool_call": "input"}


def _call_arguments(item: Any) -> str | None:
    field = _RESPONSES_CALLS.get(getattr(item, "type", None) or "")
    arguments = getattr(item, field, None) if field is not None else None
    return arguments if isinstance(arguments, str) else None


def answer_parts(dialect: str, result: Any) -> list[AnswerPart]:
    parts: list[AnswerPart] = []
    if dialect == "chat":
        for choice in getattr(result, "choices", None) or []:
            message = choice.message
            if isinstance(message.content, str) and message.content:
                parts.append(AnswerPart("text", message.content))
            for call in message.tool_calls or []:
                function = getattr(call, "function", None)
                if function is not None and isinstance(function.arguments, str):
                    parts.append(AnswerPart("tool_call", function.arguments, tool=function.name))
    elif dialect == "messages":
        for block in getattr(result, "content", None) or []:
            kind = getattr(block, "type", None)
            if kind == "text" and block.text:
                parts.append(AnswerPart("text", block.text))
            elif kind == "tool_use" and isinstance(block.input, dict):
                parts.append(AnswerPart("tool_call", json.dumps(block.input), tool=block.name))
    else:
        for item in getattr(result, "output", None) or []:
            kind = getattr(item, "type", None)
            if kind == "message":
                parts.extend(
                    AnswerPart("text", content.text)
                    for content in item.content or []
                    if getattr(content, "type", None) == "output_text" and content.text
                )
            elif (arguments := _call_arguments(item)) is not None:
                parts.append(AnswerPart("tool_call", arguments, tool=item.name))
    return parts


async def finish_result(guardrails: RequestGuardrails, dialect: str, result: Any) -> None:
    if guardrails.reads_answer:
        await guardrails.finish_answer(answer_parts(dialect, result))


@dataclass
class _Delta:
    channel: tuple[Any, ...]
    text: str


def _deltas(dialect: str, event: Any) -> list[_Delta]:
    deltas: list[_Delta] = []
    if dialect == "chat":
        for choice in getattr(event, "choices", None) or []:
            delta = choice.delta
            if delta is None:
                continue
            if isinstance(delta.content, str) and delta.content:
                deltas.append(_Delta(("text", choice.index), delta.content))
            for call in delta.tool_calls or []:
                function = call.function
                if function is not None and isinstance(function.arguments, str) and function.arguments:
                    deltas.append(_Delta(("call", choice.index, call.index), function.arguments))
    elif dialect == "messages":
        if getattr(event, "type", None) == "content_block_delta":
            delta = event.delta
            if getattr(delta, "type", None) == "text_delta":
                deltas.append(_Delta(("text", event.index), delta.text))
            elif getattr(delta, "type", None) == "input_json_delta":
                deltas.append(_Delta(("call", event.index), delta.partial_json))
    else:
        kind = getattr(event, "type", None)
        if kind == "response.output_text.delta":
            deltas.append(_Delta(("text", event.item_id, event.content_index), event.delta))
        elif kind in ("response.function_call_arguments.delta", "response.custom_tool_call_input.delta"):
            deltas.append(_Delta(("call", event.item_id), event.delta))
    return deltas


def _tool_name(dialect: str, event: Any) -> tuple[tuple[Any, ...], str] | None:
    if dialect == "chat":
        for choice in getattr(event, "choices", None) or []:
            for call in (choice.delta.tool_calls if choice.delta is not None else None) or []:
                if call.function is not None and call.function.name:
                    return ("call", choice.index, call.index), call.function.name
    elif dialect == "messages":
        block = getattr(event, "content_block", None)
        if block is not None and getattr(event, "type", None) == "content_block_start" and block.type == "tool_use":
            return ("call", event.index), block.name
    else:
        item = getattr(event, "item", None)
        if item is not None and item.type in _RESPONSES_CALLS and event.type == "response.output_item.added":
            return ("call", item.id), item.name
    return None


def _complete_call(dialect: str, event: Any) -> tuple[tuple[Any, ...], str, str] | None:
    """A provider may send a call's arguments only here, so they replace whatever the deltas
    assembled.
    """
    item = getattr(event, "item", None)
    if dialect != "responses" or item is None or getattr(event, "type", None) != "response.output_item.done":
        return None
    arguments = _call_arguments(item)
    return None if arguments is None else (("call", item.id), item.name, arguments)


def _provider_call(dialect: str, event: Any) -> tuple[Any, ...] | None:
    """A provider-run call's arguments stream like a client call's but never reach the client, so
    they are not read.
    """
    block = getattr(event, "content_block", None)
    if dialect != "messages" or block is None or getattr(event, "type", None) != "content_block_start":
        return None
    return None if block.type in ("tool_use", "text") else ("call", event.index)


async def guarded_stream(
    stream: AsyncIterator[Any],
    guardrails: RequestGuardrails,
    dialect: str,
    usage_of: Callable[[Any], CompletionUsage | None],
) -> AsyncIterator[Any]:
    try:
        events: list[Any] = []
        texts: dict[tuple[Any, ...], str] = {}
        names: dict[tuple[Any, ...], str] = {}
        provider_calls: set[tuple[Any, ...]] = set()
        usage: CompletionUsage | None = None
        async for event in stream:
            events.append(event)
            if (reported := usage_of(event)) is not None:
                usage = reported if usage is None else merge_stream_usage(usage, reported)
            if (named := _tool_name(dialect, event)) is not None:
                names[named[0]] = named[1]
            if (provider_call := _provider_call(dialect, event)) is not None:
                provider_calls.add(provider_call)
            for delta in _deltas(dialect, event):
                texts[delta.channel] = texts.get(delta.channel, "") + delta.text
            if (complete := _complete_call(dialect, event)) is not None:
                key, name, arguments = complete
                names[key], texts[key] = name, arguments
        # A call with no argument text is still checked, as a finished answer's call is: Messages
        # reads it as an empty object, the other dialects as the empty string they carry.
        for key in names:
            if not texts.get(key):
                texts[key] = "{}" if dialect == "messages" else ""
        parts = [
            AnswerPart("tool_call" if key[0] == "call" else "text", text, tool=names.get(key))
            for key, text in texts.items()
            if (text or key in names) and key not in provider_calls
        ]
        try:
            await guardrails.finish_answer(parts)
        except AnswerRefused as refused:
            refused.usage = usage
            raise
        for event in events:
            yield event
    finally:
        # Closing this generator does not close the stream it reads.
        await close_stream_quietly(stream)
