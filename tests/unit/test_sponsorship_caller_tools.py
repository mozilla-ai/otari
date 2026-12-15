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
    return InvocationClassifier.classify(body, operation="/v1/chat/completions", declares_tools=declared)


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
