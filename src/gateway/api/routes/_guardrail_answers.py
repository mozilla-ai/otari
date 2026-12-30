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
        if getattr(event, "type", None) in ("response.output_text.delta", "response.refusal.delta"):
            deltas.append(_Delta(("text", event.item_id, event.content_index), event.delta))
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
    return []


@dataclass
class _Call:
    name: str
    call_id: str | None
    arguments: str | None


def _is_same_call(call_id: str | None, name: str | None, text: str, final: _Call) -> bool:
    if call_id and final.call_id:
        return call_id == final.call_id
    return name == final.name and (final.arguments or "").startswith(text)


def _event_key(event: Any) -> tuple[str, Any]:
    if (index := getattr(event, "output_index", None)) is not None:
        return ("index", index)
    return ("id", getattr(event, "item_id", None) or getattr(getattr(event, "item", None), "id", None))


def _is_provider_run(item: Any) -> bool:
    return getattr(item, "type", None) == "shell_call" and not is_caller_run_call(item)


class _ResponsesCalls:
    """The calls of a streamed Responses answer. The SDK builds its events without validation, so
    any field may be absent or None, and a call already sent may be missing from the final output.
    """

    def __init__(self) -> None:
        self._started: dict[tuple[str, Any], _Call] = {}
        self._deltas: dict[tuple[str, Any], dict[int | None, str]] = {}
        self._finished: list[tuple[str, str]] = []
        self._finished_keys: set[tuple[str, Any]] = set()
        self._provider_keys: set[tuple[str, Any]] = set()
        self._provider_call_ids: set[str] = set()
        self._final: list[_Call] = []
        self._replaced = 0

    def read(self, event: Any) -> None:
        kind = getattr(event, "type", None)
        if kind == "response.output_item.added":
            self._read_added(_event_key(event), getattr(event, "item", None))
        elif kind == "response.output_item.done":
            self._read_done(_event_key(event), getattr(event, "item", None))
        elif kind in (
            "response.function_call_arguments.delta",
            "response.custom_tool_call_input.delta",
            "response.shell_call_command.delta",
        ):
            if isinstance(delta := getattr(event, "delta", None), str):
                commands = self._deltas.setdefault(_event_key(event), {})
                command = getattr(event, "command_index", None)
                commands[command] = commands.get(command, "") + delta
        elif kind in ("response.completed", "response.incomplete"):
            self._read_final(getattr(getattr(event, "response", None), "output", None) or [])

    def _read_added(self, key: tuple[str, Any], item: Any) -> None:
        # A provider may reuse a key for its next item.
        if key in self._finished_keys or key in self._provider_keys:
            self._finished_keys.discard(key)
            self._provider_keys.discard(key)
            self._started.pop(key, None)
            self._deltas.pop(key, None)
        elif key in self._started:
            unfinished = ("unfinished", self._replaced)
            self._replaced += 1
            self._started[unfinished] = self._started.pop(key)
            self._deltas[unfinished] = self._deltas.pop(key, {})
        if _is_provider_run(item):
            self._read_provider_run(key, item)
        elif getattr(item, "type", None) == "function_call" or is_caller_run_call(item):
            self._started[key] = _Call(_call_name(item), getattr(item, "call_id", None), _call_arguments(item))

    def _read_done(self, key: tuple[str, Any], item: Any) -> None:
        if _is_provider_run(item):
            self._read_provider_run(key, item)
        elif (arguments := _call_arguments(item)) is not None:
            self._finished.append((_call_name(item), arguments))
            self._finished_keys.add(key)

    def _read_provider_run(self, key: tuple[str, Any] | None, item: Any) -> None:
        if key is not None:
            self._provider_keys.add(key)
        if call_id := getattr(item, "call_id", None):
            self._provider_call_ids.add(call_id)

    def _read_final(self, output: list[Any]) -> None:
        for item in output:
            if _is_provider_run(item):
                self._read_provider_run(None, item)
            elif (arguments := _call_arguments(item)) is not None:
                self._final.append(_Call(_call_name(item), getattr(item, "call_id", None), arguments))

    def parts(self) -> list[AnswerPart]:
        calls: list[tuple[str | None, str]] = list(self._finished)
        for key in {**self._started, **self._deltas}:
            if key in self._finished_keys or key in self._provider_keys:
                continue
            started = self._started.get(key)
            if started is not None and started.call_id in self._provider_call_ids:
                continue
            text = "\n".join(self._deltas.get(key, {}).values())
            name = call_id = None
            if started is not None:
                name, call_id, text = started.name, started.call_id, text or started.arguments or ""
            if not any(_is_same_call(call_id, name, text, final) for final in self._final):
                calls.append((name, text))
        final_calls = [(final.name, final.arguments or "") for final in self._final]
        calls += [call for call in final_calls if call not in self._finished]
        return [AnswerPart("tool_call", text, tool=name) for name, text in calls]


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
        calls = _ResponsesCalls()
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
            if dialect == "responses":
                calls.read(event)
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
        parts += calls.parts()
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
