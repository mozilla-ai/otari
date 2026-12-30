"""The model's answer as a request's guardrails read it: its parts, and a stream held until they are checked."""

from __future__ import annotations

from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest
from any_llm.types.completion import ChatCompletion, ChatCompletionChunk, CompletionUsage
from any_llm.types.messages import MessageResponse
from fastapi import Response
from openai.types.responses import (
    ResponseApplyPatchToolCall,
    ResponseComputerToolCall,
    ResponseFunctionShellToolCall,
    ResponseFunctionToolCall,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
)
from openai.types.responses.response_output_item import LocalShellCall

from gateway.api.routes._guardrail_answers import answer_parts, finish_result, guarded_stream
from gateway.api.routes._guardrails import RequestGuardrails
from gateway.exceptions.guardrails_exceptions import AnswerRefused
from gateway.models.guardrails import GuardrailConfig
from gateway.services.guardrails import GuardrailResult, GuardrailVerdict


def _completion(content: str | None, arguments: str | None = None) -> ChatCompletion:
    calls = (
        [{"id": "call_1", "type": "function", "function": {"name": "send_mail", "arguments": arguments}}]
        if arguments is not None
        else None
    )
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content, "tool_calls": calls},
                    "finish_reason": "tool_calls" if calls else "stop",
                }
            ],
        }
    )


def _chunk(content: str | None = None, *, finish: str | None = None, usage: bool = False) -> ChatCompletionChunk:
    return ChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "m",
            "choices": [] if usage else [{"index": 0, "delta": {"content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7} if usage else None,
        }
    )


async def _events(*events: Any) -> AsyncIterator[Any]:
    for event in events:
        yield event


def _usage(chunk: ChatCompletionChunk) -> CompletionUsage | None:
    return chunk.usage


async def _flag(guardrails: list[GuardrailConfig], text: str, **_: object) -> GuardrailVerdict:
    return GuardrailVerdict(
        results=[GuardrailResult(profile=g.profile, mode=g.mode, valid="forbidden" not in text) for g in guardrails]
    )


def _on_output() -> RequestGuardrails:
    return RequestGuardrails([GuardrailConfig(profile="mod", mode="block", on=["output"])], response=Response())


def test_answer_parts_of_a_chat_answer_include_its_tool_calls() -> None:
    parts = answer_parts("chat", _completion("Sending.", arguments='{"to": "a@b"}'))

    assert [(p.kind, p.text, p.tool) for p in parts] == [
        ("text", "Sending.", None),
        ("tool_call", '{"to": "a@b"}', "send_mail"),
    ]


def test_answer_parts_of_a_chat_answer_include_a_custom_tool_calls_input() -> None:
    result = ChatCompletion.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "custom",
                                "custom": {"name": "run_sql", "input": "list the open notes"},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        }
    )

    assert [(p.kind, p.text, p.tool) for p in answer_parts("chat", result)] == [
        ("tool_call", "list the open notes", "run_sql")
    ]


def test_answer_parts_of_a_chat_answer_include_its_refusal() -> None:
    result = ChatCompletion.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": None, "refusal": "I cannot."},
                    "finish_reason": "stop",
                }
            ],
        }
    )

    assert [(p.kind, p.text, p.tool) for p in answer_parts("chat", result)] == [("text", "I cannot.", None)]


def test_answer_parts_of_a_messages_answer_include_its_tool_calls_as_json() -> None:
    result = MessageResponse.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "m",
            "content": [
                {"type": "text", "text": "Sending."},
                {"type": "tool_use", "id": "toolu_1", "name": "send_mail", "input": {"to": "a@b"}},
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
    )

    assert [(p.kind, p.text, p.tool) for p in answer_parts("messages", result)] == [
        ("text", "Sending.", None),
        ("tool_call", '{"to": "a@b"}', "send_mail"),
    ]


@pytest.mark.asyncio
async def test_a_held_stream_refused_by_a_guardrail_on_the_answer_carries_its_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("gateway.api.routes._guardrails.run_input_guardrails", _flag)
    chunks = [_chunk("a forb"), _chunk("idden answer", finish="stop"), _chunk(usage=True)]
    out: list[Any] = []

    with pytest.raises(AnswerRefused) as exc:
        out.extend([event async for event in guarded_stream(_events(*chunks), _on_output(), "chat", _usage)])

    assert out == []
    assert exc.value.usage is not None
    assert exc.value.usage.completion_tokens == 4


@pytest.mark.asyncio
async def test_a_held_stream_the_guardrails_let_through_is_sent_on_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    async def _record(guardrails: list[GuardrailConfig], text: str, **kwargs: object) -> GuardrailVerdict:
        seen.append(text)
        return await _flag(guardrails, text, **kwargs)

    monkeypatch.setattr("gateway.api.routes._guardrails.run_input_guardrails", _record)
    chunks = [_chunk("the ans"), _chunk("wer is 42", finish="stop")]

    out = [event async for event in guarded_stream(_events(*chunks), _on_output(), "chat", _usage)]

    assert out == chunks
    assert seen == ["the answer is 42"]


@pytest.mark.asyncio
async def test_a_held_messages_stream_does_not_read_a_call_the_provider_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """A provider's own web search streams its query as a client call would, and is left out as it is unstreamed."""
    seen: list[str] = []

    async def _record(guardrails: list[GuardrailConfig], text: str, **kwargs: object) -> GuardrailVerdict:
        seen.append(text)
        return await _flag(guardrails, text, **kwargs)

    def _start(index: int, kind: str, name: str) -> SimpleNamespace:
        return SimpleNamespace(
            type="content_block_start", index=index, content_block=SimpleNamespace(type=kind, name=name)
        )

    def _json(index: int, partial: str) -> SimpleNamespace:
        return SimpleNamespace(
            type="content_block_delta",
            index=index,
            delta=SimpleNamespace(type="input_json_delta", partial_json=partial),
        )

    monkeypatch.setattr("gateway.api.routes._guardrails.run_input_guardrails", _record)
    guardrails = RequestGuardrails(
        [GuardrailConfig(profile="mod", mode="block", on=["tool_calls"])], response=Response()
    )
    events = [
        _start(0, "server_tool_use", "web_search"),
        _json(0, '{"query": "forbidden"}'),
        _start(1, "tool_use", "send_mail"),
        _json(1, '{"to": "a@b"}'),
    ]

    out = [event async for event in guarded_stream(_events(*events), guardrails, "messages", lambda _: None)]

    assert out == events
    assert seen == ['{"to": "a@b"}']


@pytest.mark.asyncio
async def test_a_streamed_zero_argument_tool_call_is_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    """A call whose arguments never arrive is still a call, read as an empty object."""
    seen: list[str] = []

    async def _block_all(guardrails: list[GuardrailConfig], text: str, **_: object) -> GuardrailVerdict:
        seen.append(text)
        return GuardrailVerdict(
            results=[GuardrailResult(profile=g.profile, mode=g.mode, valid=False) for g in guardrails]
        )

    def _start(index: int, kind: str, name: str) -> SimpleNamespace:
        return SimpleNamespace(
            type="content_block_start", index=index, content_block=SimpleNamespace(type=kind, name=name)
        )

    monkeypatch.setattr("gateway.api.routes._guardrails.run_input_guardrails", _block_all)
    guardrails = RequestGuardrails(
        [GuardrailConfig(profile="mod", mode="block", on=["tool_calls"])], response=Response()
    )

    with pytest.raises(AnswerRefused):
        [
            event
            async for event in guarded_stream(
                _events(_start(0, "tool_use", "delete_all")), guardrails, "messages", lambda _: None
            )
        ]

    assert seen == ["{}"]


@pytest.mark.asyncio
async def test_a_streamed_chat_tool_call_with_no_arguments_is_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    async def _block_all(guardrails: list[GuardrailConfig], text: str, **_: object) -> GuardrailVerdict:
        seen.append(text)
        return GuardrailVerdict(
            results=[GuardrailResult(profile=g.profile, mode=g.mode, valid=False) for g in guardrails]
        )

    call = ChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "id": "call_1", "type": "function", "function": {"name": "delete_all"}}
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        }
    )
    monkeypatch.setattr("gateway.api.routes._guardrails.run_input_guardrails", _block_all)
    guardrails = RequestGuardrails(
        [GuardrailConfig(profile="mod", mode="block", on=["tool_calls"])], response=Response()
    )

    with pytest.raises(AnswerRefused):
        [event async for event in guarded_stream(_events(call), guardrails, "chat", _usage)]

    assert seen == [""]


def test_answer_parts_of_a_responses_answer_include_its_message_text() -> None:
    result = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="message",
                content=[
                    SimpleNamespace(type="output_text", text="Sending."),
                    SimpleNamespace(type="output_text", text=""),
                ],
            )
        ]
    )

    assert [(p.kind, p.text, p.tool) for p in answer_parts("responses", result)] == [("text", "Sending.", None)]


def test_answer_parts_of_a_responses_answer_include_a_custom_tool_call() -> None:
    result = SimpleNamespace(
        output=[
            SimpleNamespace(type="function_call", name="send_mail", arguments='{"to": "a@b"}'),
            SimpleNamespace(type="custom_tool_call", name="run_sql", input="list the open notes"),
        ]
    )

    assert [(p.kind, p.text, p.tool) for p in answer_parts("responses", result)] == [
        ("tool_call", '{"to": "a@b"}', "send_mail"),
        ("tool_call", "list the open notes", "run_sql"),
    ]


def _local_shell() -> LocalShellCall:
    return LocalShellCall.model_validate(
        {
            "type": "local_shell_call",
            "id": "ls_1",
            "call_id": "call_ls",
            "status": "completed",
            "action": {"type": "exec", "command": ["make", "test"], "env": {}},
        }
    )


def _patch() -> ResponseApplyPatchToolCall:
    return ResponseApplyPatchToolCall.model_validate(
        {
            "type": "apply_patch_call",
            "id": "ap_1",
            "call_id": "call_ap",
            "status": "completed",
            "operation": {"type": "update_file", "path": "notes.txt", "diff": "-old\n+new"},
        }
    )


def _shell() -> ResponseFunctionShellToolCall:
    return ResponseFunctionShellToolCall.model_validate(
        {
            "type": "shell_call",
            "id": "sh_1",
            "call_id": "call_sh",
            "status": "completed",
            "environment": {"type": "local"},
            "action": {"type": "exec", "commands": ["make test"]},
        }
    )


def _shell_in_a_container() -> ResponseFunctionShellToolCall:
    return ResponseFunctionShellToolCall.model_validate(
        {
            "type": "shell_call",
            "id": "sh_2",
            "call_id": "call_sh_2",
            "status": "completed",
            "environment": {"type": "container_reference", "container_id": "cntr_1"},
            "action": {"type": "exec", "commands": ["make test"]},
        }
    )


def _computer(*, actions: bool) -> ResponseComputerToolCall:
    item: dict[str, Any] = {
        "type": "computer_call",
        "id": "cu_1",
        "call_id": "call_cu",
        "status": "completed",
        "pending_safety_checks": [],
        "action": {"type": "type", "text": "make test"},
    }
    if actions:
        item["actions"] = [{"type": "screenshot"}, {"type": "type", "text": "make test"}]
    return ResponseComputerToolCall.model_validate(item)


def test_answer_parts_of_a_responses_answer_include_the_calls_the_client_runs() -> None:
    result = SimpleNamespace(output=[_local_shell(), _patch(), _shell(), _shell_in_a_container()])

    assert [(p.kind, p.text, p.tool) for p in answer_parts("responses", result)] == [
        (
            "tool_call",
            '{"command": ["make", "test"], "env": {}, "type": "exec"}',
            "local_shell_call",
        ),
        (
            "tool_call",
            '{"diff": "-old\\n+new", "path": "notes.txt", "type": "update_file"}',
            "apply_patch_call",
        ),
        ("tool_call", '{"commands": ["make test"], "type": "exec"}', "shell_call"),
    ]


def test_answer_parts_of_a_responses_answer_read_a_computer_calls_actions() -> None:
    result = SimpleNamespace(output=[_computer(actions=True), _computer(actions=False)])

    assert [(p.kind, p.text, p.tool) for p in answer_parts("responses", result)] == [
        ("tool_call", '[{"type": "screenshot"}, {"text": "make test", "type": "type"}]', "computer_call"),
        ("tool_call", '{"text": "make test", "type": "type"}', "computer_call"),
    ]


def _done(index: int, item: Any) -> ResponseOutputItemDoneEvent:
    return ResponseOutputItemDoneEvent.model_validate(
        {"type": "response.output_item.done", "output_index": index, "sequence_number": index, "item": item}
    )


def _added(index: int, item: Any) -> ResponseOutputItemAddedEvent:
    return ResponseOutputItemAddedEvent.model_validate(
        {"type": "response.output_item.added", "output_index": index, "sequence_number": index, "item": item}
    )


def test_answer_parts_of_a_responses_answer_include_a_refusal() -> None:
    refusal = _done(
        0,
        {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "refusal", "refusal": "I cannot."}],
        },
    )
    result = SimpleNamespace(output=[refusal.item])

    assert [(p.kind, p.text, p.tool) for p in answer_parts("responses", result)] == [("text", "I cannot.", None)]


@pytest.mark.parametrize(
    ("dialect", "events"),
    [
        (
            "messages",
            [
                SimpleNamespace(
                    type="content_block_delta",
                    index=0,
                    delta=SimpleNamespace(type="text_delta", text="a forb"),
                ),
                SimpleNamespace(
                    type="content_block_delta",
                    index=0,
                    delta=SimpleNamespace(type="text_delta", text="idden answer"),
                ),
            ],
        ),
        (
            "responses",
            [
                SimpleNamespace(type="response.output_text.delta", item_id="msg_1", content_index=0, delta="a forb"),
                SimpleNamespace(
                    type="response.output_text.delta", item_id="msg_1", content_index=0, delta="idden answer"
                ),
            ],
        ),
    ],
    ids=["messages", "responses"],
)
@pytest.mark.asyncio
async def test_a_held_messages_or_responses_stream_refuses_text(
    monkeypatch: pytest.MonkeyPatch, dialect: str, events: list[SimpleNamespace]
) -> None:
    seen: list[str] = []

    async def _record(guardrails: list[GuardrailConfig], text: str, **kwargs: object) -> GuardrailVerdict:
        seen.append(text)
        return await _flag(guardrails, text, **kwargs)

    monkeypatch.setattr("gateway.api.routes._guardrails.run_input_guardrails", _record)
    guardrails = RequestGuardrails([GuardrailConfig(profile="mod", mode="block", on=["output"])], response=Response())

    with pytest.raises(AnswerRefused):
        [event async for event in guarded_stream(_events(*events), guardrails, dialect, lambda _: None)]

    assert seen == ["a forbidden answer"]


@pytest.mark.asyncio
async def test_a_streamed_responses_call_with_no_arguments_is_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    async def _block_all(guardrails: list[GuardrailConfig], text: str, **_: object) -> GuardrailVerdict:
        seen.append(text)
        return GuardrailVerdict(
            results=[GuardrailResult(profile=g.profile, mode=g.mode, valid=False) for g in guardrails]
        )

    monkeypatch.setattr("gateway.api.routes._guardrails.run_input_guardrails", _block_all)
    guardrails = RequestGuardrails(
        [GuardrailConfig(profile="mod", mode="block", on=["tool_calls"])], response=Response()
    )
    added = _added(
        0,
        ResponseFunctionToolCall(
            type="function_call", id="fc_1", call_id="call_1", name="clear_notes", arguments=""
        ).model_dump(mode="json"),
    )

    with pytest.raises(AnswerRefused):
        [event async for event in guarded_stream(_events(added), guardrails, "responses", lambda _: None)]

    assert seen == [""]


@pytest.mark.asyncio
async def test_a_held_responses_stream_reads_each_call_once_however_its_arguments_arrive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call's arguments may come as deltas, as a custom tool's input deltas, or only on the finished item."""
    seen: list[str] = []

    async def _record(guardrails: list[GuardrailConfig], text: str, **kwargs: object) -> GuardrailVerdict:
        seen.append(text)
        return await _flag(guardrails, text, **kwargs)

    def _item(event: str, item_id: str, kind: str, name: str, **arguments: str) -> SimpleNamespace:
        return SimpleNamespace(type=event, item=SimpleNamespace(type=kind, id=item_id, name=name, **arguments))

    def _delta(event: str, item_id: str, text: str) -> SimpleNamespace:
        return SimpleNamespace(type=event, item_id=item_id, delta=text)

    monkeypatch.setattr("gateway.api.routes._guardrails.run_input_guardrails", _record)
    guardrails = RequestGuardrails(
        [GuardrailConfig(profile="mod", mode="block", on=["tool_calls"])], response=Response()
    )
    events = [
        _item("response.output_item.added", "fc_1", "function_call", "send_mail", arguments=""),
        _delta("response.function_call_arguments.delta", "fc_1", '{"to": '),
        _delta("response.function_call_arguments.delta", "fc_1", '"a@b"}'),
        _item("response.output_item.done", "fc_1", "function_call", "send_mail", arguments='{"to": "a@b"}'),
        _item("response.output_item.added", "ct_1", "custom_tool_call", "run_sql", input=""),
        _delta("response.custom_tool_call_input.delta", "ct_1", "SELECT 1"),
        _item("response.output_item.done", "ct_1", "custom_tool_call", "run_sql", input="SELECT 1"),
        _item("response.output_item.done", "fc_2", "function_call", "delete", arguments='{"id": "forbidden"}'),
    ]
    out: list[Any] = []

    with pytest.raises(AnswerRefused):
        out.extend([event async for event in guarded_stream(_events(*events), guardrails, "responses", lambda _: None)])

    assert out == []
    assert sorted(seen) == sorted(['{"to": "a@b"}', "SELECT 1", '{"id": "forbidden"}'])


@pytest.mark.asyncio
async def test_finish_result_runs_the_guardrails_on_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("gateway.api.routes._guardrails.run_input_guardrails", _flag)

    await finish_result(_on_output(), "chat", _completion("fine"))
    with pytest.raises(AnswerRefused):
        await finish_result(_on_output(), "chat", _completion("a forbidden answer"))


@pytest.mark.asyncio
async def test_every_call_named_in_one_streamed_chunk_is_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    async def _allow(guardrails: list[GuardrailConfig], text: str, **_: object) -> GuardrailVerdict:
        seen.append(text)
        return GuardrailVerdict(
            results=[GuardrailResult(profile=g.profile, mode=g.mode, valid=True) for g in guardrails]
        )

    calls = [
        {"index": index, "id": f"call_{index}", "type": "function", "function": {"name": name}}
        for index, name in enumerate(["first", "second"])
    ]
    chunk = ChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "m",
            "choices": [{"index": 0, "delta": {"tool_calls": calls}, "finish_reason": "tool_calls"}],
        }
    )
    monkeypatch.setattr("gateway.api.routes._guardrails.run_input_guardrails", _allow)
    guardrails = RequestGuardrails(
        [GuardrailConfig(profile="mod", mode="block", on=["tool_calls"])], response=Response()
    )

    [event async for event in guarded_stream(_events(chunk), guardrails, "chat", _usage)]

    assert seen == ["", ""]


@pytest.mark.asyncio
async def test_a_held_responses_stream_reads_a_shell_and_a_patch_before_sending_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    async def _record(guardrails: list[GuardrailConfig], text: str, **kwargs: object) -> GuardrailVerdict:
        seen.append(text)
        return await _flag(guardrails, text, **kwargs)

    monkeypatch.setattr("gateway.api.routes._guardrails.run_input_guardrails", _record)
    guardrails = RequestGuardrails(
        [GuardrailConfig(profile="mod", mode="block", on=["tool_calls"])], response=Response()
    )
    shell = _shell().model_copy(update={"action": {"type": "exec", "commands": ["echo forbidden"]}})
    patch = _patch().model_copy(
        update={"operation": {"type": "update_file", "path": "notes.txt", "diff": "-echo forbidden\n+fine"}}
    )
    events = [
        _added(0, _shell().model_dump(mode="json")),
        _done(0, shell.model_dump(mode="json")),
        _done(1, patch.model_dump(mode="json")),
    ]

    with pytest.raises(AnswerRefused):
        [event async for event in guarded_stream(_events(*events), guardrails, "responses", lambda _: None)]

    assert seen == [
        '{"commands": ["echo forbidden"], "type": "exec"}',
        '{"diff": "-echo forbidden\\n+fine", "path": "notes.txt", "type": "update_file"}',
    ]


@pytest.mark.asyncio
async def test_a_held_responses_stream_reads_a_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    async def _allow(guardrails: list[GuardrailConfig], text: str, **_: object) -> GuardrailVerdict:
        seen.append(text)
        return GuardrailVerdict(
            results=[GuardrailResult(profile=g.profile, mode=g.mode, valid=True) for g in guardrails]
        )

    delta = SimpleNamespace(type="response.refusal.delta", item_id="msg_1", content_index=0, delta="I cannot.")
    monkeypatch.setattr("gateway.api.routes._guardrails.run_input_guardrails", _allow)
    guardrails = RequestGuardrails([GuardrailConfig(profile="mod", mode="block", on=["output"])], response=Response())

    [event async for event in guarded_stream(_events(delta), guardrails, "responses", lambda _: None)]

    assert seen == ["I cannot."]


@pytest.mark.asyncio
async def test_a_held_chat_stream_reads_a_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    async def _allow(guardrails: list[GuardrailConfig], text: str, **_: object) -> GuardrailVerdict:
        seen.append(text)
        return GuardrailVerdict(
            results=[GuardrailResult(profile=g.profile, mode=g.mode, valid=True) for g in guardrails]
        )

    def _refusal(text: str) -> ChatCompletionChunk:
        return ChatCompletionChunk.model_validate(
            {
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "m",
                "choices": [{"index": 0, "delta": {"refusal": text}, "finish_reason": "stop"}],
            }
        )

    monkeypatch.setattr("gateway.api.routes._guardrails.run_input_guardrails", _allow)
    guardrails = RequestGuardrails([GuardrailConfig(profile="mod", mode="block", on=["output"])], response=Response())

    events = [_refusal("I can"), _refusal("not.")]
    [event async for event in guarded_stream(_events(*events), guardrails, "chat", _usage)]

    assert seen == ["I cannot."]


@pytest.mark.asyncio
async def test_a_held_responses_stream_reads_a_computer_call_once_it_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The added event names the call; its actions come with the finished item."""
    seen: list[str] = []

    async def _record(guardrails: list[GuardrailConfig], text: str, **kwargs: object) -> GuardrailVerdict:
        seen.append(text)
        return await _flag(guardrails, text, **kwargs)

    monkeypatch.setattr("gateway.api.routes._guardrails.run_input_guardrails", _record)
    guardrails = RequestGuardrails(
        [GuardrailConfig(profile="mod", mode="block", on=["tool_calls"])], response=Response()
    )
    finished = _computer(actions=False).model_copy(update={"actions": [{"type": "type", "text": "a forbidden answer"}]})
    events = [_added(0, _computer(actions=False).model_dump(mode="json")), _done(0, finished.model_dump(mode="json"))]

    with pytest.raises(AnswerRefused):
        [event async for event in guarded_stream(_events(*events), guardrails, "responses", lambda _: None)]

    assert seen == ['[{"text": "a forbidden answer", "type": "type"}]']
