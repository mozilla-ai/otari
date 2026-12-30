from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

from any_llm.types.completion import CompletionUsage

from gateway.api.routes._guardrail_targets import AnswerPart
from gateway.api.routes._guardrails import RequestGuardrails
from gateway.exceptions.guardrails_exceptions import AnswerRefused
from gateway.services.mcp_loop_responses import is_caller_run_call
from gateway.streaming import close_stream_quietly, merge_stream_usage

# The field of a caller-run item that carries what the client runs.
_RESPONSES_CALLS: dict[str, str] = {
    "function_call": "arguments",
    "custom_tool_call": "input",
    "computer_call": "action",
    "local_shell_call": "action",
    "apply_patch_call": "operation",
    "shell_call": "action",
}


def _as_json(value: Any) -> Any:
    if isinstance(value, list):
        return [_as_json(element) for element in value]
    dumped = getattr(value, "model_dump", None)
    return value if dumped is None else dumped(mode="json", exclude_none=True, exclude_unset=True)


def _call_arguments(item: Any) -> str | None:
    kind = getattr(item, "type", None)
    if kind != "function_call" and not is_caller_run_call(item):
        return None
    field = _RESPONSES_CALLS.get(kind or "")
    if field is None:
        return None
    arguments = getattr(item, field, None)
    if kind == "computer_call" and getattr(item, "actions", None):
        arguments = item.actions
    if isinstance(arguments, str):
        return arguments
    if arguments is None or isinstance(arguments, (bool, int, float)):
        return None
    return json.dumps(_as_json(arguments), ensure_ascii=False)


def _call_name(item: Any) -> str:
    name = getattr(item, "name", None)
    return name if isinstance(name, str) and name else str(getattr(item, "type", None) or "")


def answer_parts(dialect: str, result: Any) -> list[AnswerPart]:
    parts: list[AnswerPart] = []
    if dialect == "chat":
        for choice in getattr(result, "choices", None) or []:
            message = choice.message
            if isinstance(message.content, str) and message.content:
                parts.append(AnswerPart("text", message.content))
            if isinstance(message.refusal, str) and message.refusal:
                parts.append(AnswerPart("text", message.refusal))
            for call in message.tool_calls or []:
                function = getattr(call, "function", None)
                if function is not None and isinstance(function.arguments, str):
                    parts.append(AnswerPart("tool_call", function.arguments, tool=function.name))
                    continue
                custom = getattr(call, "custom", None)
                if custom is not None and isinstance(custom.input, str):
                    parts.append(AnswerPart("tool_call", custom.input, tool=custom.name))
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
                for content in item.content or []:
                    if getattr(content, "type", None) == "output_text" and content.text:
                        parts.append(AnswerPart("text", content.text))
                    elif getattr(content, "type", None) == "refusal" and content.refusal:
                        parts.append(AnswerPart("text", content.refusal))
            elif (arguments := _call_arguments(item)) is not None:
                parts.append(AnswerPart("tool_call", arguments, tool=_call_name(item)))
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
            refusal = getattr(delta, "refusal", None)
            if isinstance(refusal, str) and refusal:
                deltas.append(_Delta(("refusal", choice.index), refusal))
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
        if kind in ("response.output_text.delta", "response.refusal.delta"):
            deltas.append(_Delta(("text", event.item_id, event.content_index), event.delta))
        elif kind in (
            "response.function_call_arguments.delta",
            "response.custom_tool_call_input.delta",
            "response.shell_call_command.delta",
        ):
            # An item's id may be absent or differ between events; its place in the output does not.
            deltas.append(_Delta(("call", event.output_index), event.delta))
    return deltas


def _tool_names(dialect: str, event: Any) -> list[tuple[tuple[Any, ...], str]]:
    if dialect == "chat":
        return [
            (("call", choice.index, call.index), call.function.name)
            for choice in getattr(event, "choices", None) or []
            for call in (choice.delta.tool_calls if choice.delta is not None else None) or []
            if call.function is not None and call.function.name
        ]
    elif dialect == "messages":
        block = getattr(event, "content_block", None)
        if block is not None and getattr(event, "type", None) == "content_block_start" and block.type == "tool_use":
            return [(("call", event.index), block.name)]
    else:
        item = getattr(event, "item", None)
        if (
            item is not None
            and getattr(event, "type", None) == "response.output_item.added"
            and (getattr(item, "type", None) == "function_call" or is_caller_run_call(item))
        ):
            return [(("call", event.output_index), _call_name(item))]
    return []


def _added_arguments(dialect: str, event: Any) -> tuple[tuple[Any, ...], str] | None:
    """Read only where no delta or finished item follows, so they are kept apart from the deltas."""
    if dialect != "responses" or getattr(event, "type", None) != "response.output_item.added":
        return None
    arguments = _call_arguments(event.item)
    return None if arguments is None else (("call", event.output_index), arguments)


def _finished_items(dialect: str, event: Any) -> list[tuple[tuple[Any, ...], Any]]:
    """A provider may send a call's arguments only here, so they replace whatever the deltas
    assembled.
    """
    if dialect != "responses":
        return []
    kind = getattr(event, "type", None)
    if kind == "response.output_item.done":
        return [(("call", event.output_index), event.item)]
    return []


def _final_output(dialect: str, event: Any) -> list[Any]:
    if dialect != "responses" or getattr(event, "type", None) not in ("response.completed", "response.incomplete"):
        return []
    return list(event.response.output)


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
        added: dict[tuple[Any, ...], str] = {}
        provider_calls: set[tuple[Any, ...]] = set()
        usage: CompletionUsage | None = None
        async for event in stream:
            events.append(event)
            if (reported := usage_of(event)) is not None:
                usage = reported if usage is None else merge_stream_usage(usage, reported)
            names.update(_tool_names(dialect, event))
            if (provider_call := _provider_call(dialect, event)) is not None:
                provider_calls.add(provider_call)
            for delta in _deltas(dialect, event):
                texts[delta.channel] = texts.get(delta.channel, "") + delta.text
            if (carried := _added_arguments(dialect, event)) is not None:
                added[carried[0]] = carried[1]
            for key, item in _finished_items(dialect, event):
                if getattr(item, "type", None) == "shell_call" and not is_caller_run_call(item):
                    for read in (names, texts, added):
                        read.pop(key, None)
                elif (arguments := _call_arguments(item)) is not None:
                    names[key], texts[key] = _call_name(item), arguments
            for index, item in enumerate(_final_output(dialect, event)):
                key = ("call", index)
                if getattr(item, "type", None) == "shell_call" and not is_caller_run_call(item):
                    if names.get(key) == _call_name(item):
                        for read in (names, texts, added):
                            read.pop(key, None)
                elif (arguments := _call_arguments(item)) is not None:
                    # The final output may leave out an item already sent, which shifts the places after it.
                    assembled = texts.get(key) or added.get(key, "")
                    if names.get(key, _call_name(item)) != _call_name(item) or not arguments.startswith(assembled):
                        key = ("call", "final", index)
                    names[key], texts[key] = _call_name(item), arguments
        for key, arguments in added.items():
            texts.setdefault(key, arguments)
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
