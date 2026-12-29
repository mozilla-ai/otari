"""A function the caller runs itself is text in and text out, so it may be served on sponsored terms.

Only what the gateway or a provider would run keeps a request off them.
"""

from typing import Any

import pytest

from gateway.api.routes._helpers import billed_input_chars
from gateway.api.routes._pipeline import DeclaredTools
from gateway.api.routes._sponsorship import text_only_decline
from gateway.api.routes.chat import _BILLED_INPUT_FIELDS, ChatCompletionRequest
from gateway.ports.billing_port import InvocationFacts
from gateway.services._tool_loop import prompt_chars
from gateway.services.inference import InvocationClassifier
from gateway.services.tools import is_caller_function_tool
from gateway.services.traces import read_turn

_CHAT_FUNCTION = {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}
_RESPONSES_FUNCTION = {"type": "function", "name": "f", "parameters": {"type": "object"}}
_MESSAGES_FUNCTION = {"name": "f", "description": "d", "input_schema": {"type": "object"}}


@pytest.mark.parametrize(
    "entry",
    [_CHAT_FUNCTION, _RESPONSES_FUNCTION, _MESSAGES_FUNCTION, {**_MESSAGES_FUNCTION, "type": "custom"}],
    ids=["chat", "responses", "messages", "messages custom"],
)
def test_a_function_in_any_wire_format_is_one_the_caller_runs(entry: dict[str, Any]) -> None:
    assert is_caller_function_tool(entry) is True


@pytest.mark.parametrize(
    "entry",
    [
        {"type": "otari_web_search"},
        {"type": "otari_web_fetch"},
        {"type": "otari_code_execution"},
        {"type": "code_execution"},
        {"code_execution": {}},
        {"type": "web_search_20250305", "name": "web_search"},
        {"type": "web_search_preview"},
        {"type": "code_interpreter", "container": {"type": "auto"}},
        {"type": "mcp", "server_label": "x", "server_url": "https://x.invalid"},
        {"type": "bash_20250124", "name": "bash", "input_schema": {"type": "object"}},
        {"name": "untyped"},
        {},
        "web_search",
        None,
    ],
    ids=lambda entry: str(entry)[:40],
)
def test_anything_else_is_run_by_the_gateway_or_a_provider_or_cannot_be_read(entry: Any) -> None:
    assert is_caller_function_tool(entry) is False


def _declared(**fields: Any) -> DeclaredTools:
    base: dict[str, Any] = {
        "guardrail_targets": lambda: [],
        "guardrails": None,
        "max_tool_iterations": None,
        "mcp_server_ids": None,
        "mcp_servers": None,
        "tools": None,
        "tools_header": None,
    }
    return DeclaredTools(**{**base, **fields})


@pytest.mark.parametrize(
    ("fields", "declares"),
    [
        ({}, False),
        ({"tools": []}, False),
        ({"tools": [_CHAT_FUNCTION, _CHAT_FUNCTION]}, False),
        ({"tools": [_MESSAGES_FUNCTION]}, False),
        ({"tools": [_CHAT_FUNCTION, {"type": "otari_web_search"}]}, True),
        ({"tools": [_CHAT_FUNCTION, {"type": "web_search_20250305", "name": "web_search"}]}, True),
        ({"tools": [_CHAT_FUNCTION], "tools_header": "mcp"}, True),
        ({"tools": [_CHAT_FUNCTION], "code_execution_header": "otari"}, True),
        ({"tools": [_CHAT_FUNCTION], "web_fetch_header": "otari"}, True),
        ({"tools": [_CHAT_FUNCTION], "web_search_header": "otari"}, True),
        ({"tools": [_CHAT_FUNCTION], "container_id": "c"}, True),
        ({"tools": [_CHAT_FUNCTION], "mcp_servers": [object()]}, True),
        ({"tools": [_CHAT_FUNCTION], "mcp_server_ids": [object()]}, True),
    ],
)
def test_a_request_declares_a_tool_to_run_only_when_it_names_one_the_gateway_or_provider_runs(
    fields: dict[str, Any], declares: bool
) -> None:
    assert _declared(**fields).declares_any() is declares


def _body(**fields: Any) -> dict[str, Any]:
    return {"model": "alibaba/qwen3.8-flash", "messages": [{"role": "user", "content": "hi"}], **fields}


def _facts(body: dict[str, Any], *, tools: bool | None = None) -> InvocationFacts:
    declared = _declared(tools=body.get("tools")).declares_any() if tools is None else tools
    return InvocationClassifier.classify(
        body, operation="/v1/chat/completions", declares_tools=declared, dialect="chat"
    )


def _starter_tools() -> list[dict[str, Any]]:
    """Eleven tools as the agentic-web runtime builds them: handoffs on its default schema, and the CRUSE one."""

    def handoff(name: str) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": f"Hand off to the {name} network. Provide a natural-language request.",
                "parameters": {
                    "type": "object",
                    "properties": {"request": {"type": "string", "description": "The request to handle."}},
                    "required": ["request"],
                },
            },
        }

    cruse = {
        "type": "function",
        "function": {
            "name": "render_cruse",
            "description": "Create the CRUSE widgets for this response. " * 4,
            "parameters": {
                "type": "object",
                "required": ["presentation"],
                "additionalProperties": False,
                "properties": {
                    "presentation": {
                        "type": "object",
                        "required": ["version", "components"],
                        "properties": {
                            "version": {"type": "integer", "enum": [1]},
                            "components": {"type": "array", "minItems": 1, "items": {"type": "object"}},
                        },
                    }
                },
            },
        },
    }
    return [handoff(f"network_{n}") for n in range(10)] + [cruse]


def test_the_starters_streamed_body_with_its_tools_is_served_as_text_and_counts_within_the_prompt_cap() -> None:
    body = _body(
        messages=[
            {"role": "system", "content": "You are the front desk of a small business. " * 60},
            {"role": "user", "content": "What time do you open on Sunday?"},
        ],
        stream=True,
        tools=_starter_tools(),
        tool_choice="auto",
    )

    facts = _facts(body)

    assert text_only_decline(facts) is None
    request = ChatCompletionRequest.model_validate(body)
    counted = prompt_chars(request.messages) + billed_input_chars(request, _BILLED_INPUT_FIELDS)
    assert 3_000 < counted < 12_000


@pytest.mark.parametrize(
    ("body", "rule"),
    [
        (_body(tools=[{"type": "web_search_20250305", "name": "web_search"}]), "gateway_run_tools"),
        (_body(tools=[_CHAT_FUNCTION, {"type": "otari_code_execution"}]), "gateway_run_tools"),
        (_body(tools=[_CHAT_FUNCTION], n=2), "many_choices"),
        (_body(tools=[_CHAT_FUNCTION], modalities=["text", "audio"]), "not_text"),
        (
            _body(
                tools=[_CHAT_FUNCTION],
                messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,x"}}]}],
            ),
            "not_text",
        ),
        (_body(tools=[_CHAT_FUNCTION], previous_response_id="resp_1"), "stored_content"),
    ],
    ids=["provider keyword", "gateway keyword beside a function", "two choices", "audio out", "image in", "stored"],
)
def test_a_request_that_asks_for_more_than_text_and_caller_run_functions_names_the_rule_it_broke(
    body: dict[str, Any], rule: str
) -> None:
    facts = InvocationClassifier.classify(
        body,
        operation="/v1/chat/completions",
        choices=body.get("n", 1),
        declares_tools=_declared(tools=body.get("tools")).declares_any(),
    )

    decline = text_only_decline(facts)

    assert decline is not None
    assert decline.rule == rule


def test_function_names_and_descriptions_that_mention_media_do_not_turn_a_text_request_into_media() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "generate_image_caption",
                "description": "Read an audio file or a PDF document",
                "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}, "image": {}}},
            },
        }
    ]

    assert text_only_decline(_facts(_body(tools=tools))) is None


def _history() -> list[dict[str, Any]]:
    """A starter turn that has gone round the tool loop once already: the user, a call, its result, a second call."""
    call = {"id": "call_1", "type": "function", "function": {"name": "network_0", "arguments": '{"request":"hours"}'}}
    again = {"id": "call_2", "type": "function", "function": {"name": "render_cruse", "arguments": "{}"}}
    return [
        {"role": "system", "content": "You are the front desk of a small business. " * 60},
        {"role": "user", "content": "What time do you open on Sunday?"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_1", "content": "Sundays 10 to 4."},
        {"role": "assistant", "content": None, "tool_calls": [again]},
    ]


def test_a_chat_request_ending_on_a_tool_message_continues_a_tool_call() -> None:
    messages = [*_history(), {"role": "tool", "tool_call_id": "call_2", "content": "ok"}]

    facts = _facts(_body(messages=messages, stream=True, tools=_starter_tools(), tool_choice="auto"))

    assert facts.continues_tool_call is True
    assert text_only_decline(facts) is None


def test_a_result_earlier_in_the_history_does_not_make_a_request_a_continuation() -> None:
    messages = [*_history(), {"role": "assistant", "content": "We open at 10."}, {"role": "user", "content": "Thanks!"}]

    assert _facts(_body(messages=messages, tools=_starter_tools())).continues_tool_call is False
    assert _facts(_body(messages=_history()[:2], tools=_starter_tools())).continues_tool_call is False


def test_a_responses_request_continues_a_tool_call_only_when_its_last_item_is_the_output() -> None:
    call = {"type": "function_call", "call_id": "call_1", "name": "f", "arguments": "{}"}
    output = {"type": "function_call_output", "call_id": "call_1", "output": "ok"}
    older = [{"role": "user", "content": "hi"}, call, output, {"role": "user", "content": "and now?"}]

    def facts(items: list[dict[str, Any]]) -> InvocationFacts:
        return InvocationClassifier.classify({"input": items}, operation="/v1/responses", dialect="responses")

    assert facts([{"role": "user", "content": "hi"}, call, output]).continues_tool_call is True
    assert facts(older).continues_tool_call is False
    assert (
        InvocationClassifier.classify(
            {"input": "hi"}, operation="/v1/responses", dialect="responses"
        ).continues_tool_call
        is False
    )


def test_a_messages_request_continues_a_tool_call_only_when_its_last_user_turn_holds_the_result() -> None:
    use = {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {}}
    result = {"type": "tool_result", "tool_use_id": "toolu_1", "content": "ok"}
    asked = {"role": "user", "content": "hi"}

    def facts(messages: list[dict[str, Any]]) -> InvocationFacts:
        return InvocationClassifier.classify({"messages": messages}, operation="/v1/messages", dialect="messages")

    carrying: list[dict[str, Any]] = [
        asked,
        {"role": "assistant", "content": [use]},
        {"role": "user", "content": [result]},
    ]
    assert facts(carrying).continues_tool_call is True
    assert (
        facts(
            [*carrying, {"role": "assistant", "content": "done"}, {"role": "user", "content": "thanks"}]
        ).continues_tool_call
        is False
    )
    assert facts([asked]).continues_tool_call is False


def test_a_responses_custom_tool_output_is_a_tool_result_too() -> None:
    call = {"type": "custom_tool_call", "call_id": "call_1", "name": "apply_patch", "input": "*** Begin"}
    output = {"type": "custom_tool_call_output", "call_id": "call_1", "output": "done"}

    facts = InvocationClassifier.classify(
        {"input": [{"role": "user", "content": "hi"}, call, output]}, operation="/v1/responses", dialect="responses"
    )

    assert facts.continues_tool_call is True


def test_a_system_message_after_a_messages_tool_result_does_not_hide_it() -> None:
    use = {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {}}
    result = {"type": "tool_result", "tool_use_id": "toolu_1", "content": "ok"}
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [use]},
        {"role": "user", "content": [result]},
        {"role": "system", "content": "reminder"},
    ]

    assert (
        InvocationClassifier.classify(
            {"messages": messages}, operation="/v1/messages", dialect="messages"
        ).continues_tool_call
        is True
    )


def test_a_responses_body_is_read_by_its_input_whatever_an_extra_messages_field_says() -> None:
    call = {"type": "function_call", "call_id": "call_1", "name": "f", "arguments": "{}"}
    output = {"type": "function_call_output", "call_id": "call_1", "output": "ok"}
    body = {"input": [call, output], "messages": [{"role": "user", "content": "hi"}]}

    assert (
        InvocationClassifier.classify(body, operation="/v1/responses", dialect="responses").continues_tool_call is True
    )


def test_a_malformed_last_item_does_not_expose_an_older_tool_result() -> None:
    output = {"type": "function_call_output", "call_id": "call_1", "output": "ok"}

    facts = InvocationClassifier.classify({"input": [output, 5]}, operation="/v1/responses", dialect="responses")

    assert facts.continues_tool_call is False


def test_a_chat_question_carrying_an_extra_responses_input_is_not_a_continuation() -> None:
    output = {"type": "function_call_output", "call_id": "call_1", "output": "ok"}
    body = _body(messages=[{"role": "user", "content": "What time do you open?"}], tools=[_CHAT_FUNCTION])

    assert _facts({**body, "input": [output]}).continues_tool_call is False
    assert _facts(body).continues_tool_call is False


def test_a_responses_body_with_an_extra_messages_field_is_read_by_its_input_alone() -> None:
    asked = {"role": "user", "content": "hi"}
    extra = [{"role": "tool", "tool_call_id": "call_1", "content": "ok"}]

    facts = InvocationClassifier.classify(
        {"input": [asked], "messages": extra}, operation="/v1/responses", dialect="responses"
    )

    assert facts.continues_tool_call is False


def test_a_request_on_no_dialect_continues_nothing() -> None:
    output = {"type": "function_call_output", "call_id": "call_1", "output": "ok"}

    assert InvocationClassifier.classify({"input": [output]}, operation="/v1/embeddings").continues_tool_call is False


def test_a_system_message_after_a_chat_tool_result_does_not_hide_it() -> None:
    messages = [*_history()[:4], {"role": "system", "content": "reminder"}]

    assert _facts(_body(messages=messages, tools=_starter_tools())).continues_tool_call is True


def test_a_chat_conversation_of_system_messages_alone_opens_no_turn_and_continues_nothing() -> None:
    messages = [{"role": "system", "content": "a"}, {"role": "system", "content": "b"}]

    assert read_turn("chat", messages).opens_turn is False
    assert _facts(_body(messages=messages)).continues_tool_call is False


_CALL = {"type": "function_call", "call_id": "call_1", "name": "f", "arguments": "{}"}
_TOOL_USE = {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {}}
_ASKED = {"role": "user", "content": "hi"}


@pytest.mark.parametrize(
    ("dialect", "body", "continues"),
    [
        ("responses", {"input": [_CALL, {"type": "function_call_output", "call_id": "call_1", "output": "ok"}]}, True),
        ("responses", {"input": [_CALL, {"type": "function_call_output", "call_id": "call_1", "output": ""}]}, True),
        ("responses", {"input": [_CALL, {"type": "function_call_output", "call_id": "call_1"}]}, False),
        ("responses", {"input": [_CALL, {"type": "function_call_output", "output": "ok"}]}, False),
        ("responses", {"input": [_CALL, {"type": "function_call_output", "call_id": 1, "output": "ok"}]}, False),
        ("responses", {"input": [_CALL, {"type": "custom_tool_call_output", "call_id": "call_1"}]}, False),
        (
            "responses",
            {"input": [_CALL, {"type": "custom_tool_call_output", "call_id": "call_1", "output": "x"}]},
            True,
        ),
        ("chat", {"messages": [_ASKED, {"role": "tool", "tool_call_id": "call_1", "content": "ok"}]}, True),
        ("chat", {"messages": [_ASKED, {"role": "tool", "tool_call_id": "call_1"}]}, False),
        ("chat", {"messages": [_ASKED, {"role": "tool", "content": "ok"}]}, False),
        ("chat", {"messages": [_ASKED, {"role": "tool", "tool_call_id": 1, "content": "ok"}]}, False),
        (
            "chat",
            {
                "messages": [
                    {"role": "tool", "tool_call_id": "call_0", "content": "ok"},
                    {"role": "tool", "content": "no id"},
                ]
            },
            False,
        ),
        (
            "messages",
            {
                "messages": [
                    _ASKED,
                    {"role": "assistant", "content": [_TOOL_USE]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1"}]},
                ]
            },
            True,
        ),
        (
            "messages",
            {
                "messages": [
                    _ASKED,
                    {"role": "assistant", "content": [_TOOL_USE]},
                    {"role": "user", "content": [{"type": "tool_result", "content": "ok"}]},
                ]
            },
            False,
        ),
        (
            "messages",
            {
                "messages": [
                    _ASKED,
                    {"role": "assistant", "content": [_TOOL_USE]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": 7}]},
                ]
            },
            False,
        ),
    ],
    ids=[
        "responses ok",
        "responses empty output",
        "responses no output",
        "responses no call_id",
        "responses call_id not a string",
        "responses custom no output",
        "responses custom ok",
        "chat ok",
        "chat no content",
        "chat no tool_call_id",
        "chat tool_call_id not a string",
        "chat older id hides a newest without one",
        "messages ok",
        "messages no tool_use_id",
        "messages tool_use_id not a string",
    ],
)
def test_only_a_well_formed_tool_result_makes_a_request_a_continuation(
    dialect: Any, body: dict[str, Any], continues: bool
) -> None:
    facts = InvocationClassifier.classify(body, operation="/v1/x", dialect=dialect)

    assert facts.continues_tool_call is continues
