"""Billing facts follow structured content, never model names or prompt wording."""

from typing import Any

import pytest

from gateway.ports.billing_port import UNKNOWN_INVOCATION, InvocationFacts
from gateway.services.inference import InvocationClassifier


def _classify(fields: dict[str, Any], **extra: Any) -> InvocationFacts:
    return InvocationClassifier.classify(fields, operation="/v1/chat/completions", **extra)


@pytest.mark.parametrize(
    "fields",
    [
        {"messages": [{"role": "user", "content": "Draw an image at https://example.com"}]},
        {
            "messages": [{"role": "user", "content": "Hi"}],
            "_otari_upstream_user": "opaque",
            "_otari_responses_instance": "openai",
            "_otari_conversation_cache_key": "session:opaque",
        },
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]},
        {"input_data": [{"role": "user", "content": [{"type": "input_text", "text": "Hello"}]}]},
        {"input": "Hello", "text": {"format": {"type": "json_schema", "name": "answer", "schema": {"type": "object"}}}},
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
                },
                {"role": "tool", "tool_call_id": "1", "content": "OK"},
            ]
        },
        {"messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1", "content": "OK"}]}]},
    ],
)
def test_text_protocols_and_structured_text_are_complete(fields: dict[str, Any]) -> None:
    facts = _classify(fields)
    assert facts.complete
    assert facts.input_kinds == {"text"}
    assert facts.output_modalities == {"text"}


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("image_url", "image"),
        ("input_audio", "audio"),
        ("input_video", "video"),
        ("file", "file"),
        ("document", "file"),
        ("container_upload", "file"),
    ],
)
def test_media_in_any_history_turn_is_retained(kind: str, expected: str) -> None:
    fields = {"messages": [{"role": "user", "content": [{"type": kind}]}, {"role": "user", "content": "Hi"}]}
    facts = _classify(fields)
    assert expected in facts.input_kinds
    assert not _text_only(facts)


def _text_only(facts: InvocationFacts) -> bool:
    """What the billing port funds from text-only credit."""
    return facts.complete and facts.input_kinds <= {"text"} and facts.output_modalities == {"text"}


@pytest.mark.parametrize(
    "fields",
    [
        # A block type nobody has seen yet carries no media.
        {"messages": [{"role": "user", "content": [{"type": "future_block", "text": "Hi"}]}]},
        # Provider tools whose answers are text, and their records in history.
        {"input": "Hi", "tools": [{"type": "web_search"}, {"type": "code_interpreter", "container": {"type": "auto"}}]},
        {
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": [{"type": "web_search_20250305", "name": "web_search"}],
        },
        {
            "messages": [
                {"role": "user", "content": "Find it"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {"query": "q"}},
                        {
                            "type": "web_search_tool_result",
                            "tool_use_id": "s1",
                            "content": [{"type": "web_search_result", "url": "https://a", "title": "A"}],
                        },
                        {
                            "type": "text",
                            "text": "Found",
                            "citations": [{"type": "char_location", "document_index": 0}],
                        },
                    ],
                },
            ]
        },
        {"input": [{"type": "web_search_call", "id": "w1", "status": "completed", "action": {"type": "search"}}]},
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "web_fetch_tool_result",
                            "tool_use_id": "f1",
                            "content": {
                                "type": "web_fetch_result",
                                "url": "https://a",
                                "content": {
                                    "type": "document",
                                    "source": {"type": "text", "media_type": "text/plain", "data": "page"},
                                },
                            },
                        }
                    ],
                }
            ]
        },
        # Tool schemas and arguments name files without sending one.
        {
            "messages": [
                {"role": "user", "content": "Edit it"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "t1", "name": "edit", "input": {"file_path": "a.py"}}],
                },
            ],
            "tools": [{"name": "edit", "input_schema": {"properties": {"file_path": {"type": "string"}}}}],
        },
        # Settings that choose no medium.
        {"input": "Hi", "modalities": ["text"], "temperature": 0.2, "future_option": True, "signup_eligible": True},
        {"input": "Hi", "text": {"format": {"type": "json_schema", "name": "a", "schema": {"image": {}}}}},
        {"input": "Hi", "extra_body": {"input": [{"type": "input_text", "text": "Hi"}], "client_metadata": {}}},
    ],
)
def test_structures_without_media_are_text(fields: dict[str, Any]) -> None:
    assert _text_only(_classify(fields))


@pytest.mark.parametrize(
    ("fields", "medium"),
    [
        ({"input": "Hi", "modalities": ["text", "audio"]}, "audio"),
        ({"input": "Hi", "audio": {"voice": "alloy", "format": "wav"}}, "audio"),
        ({"input": "Hi", "response_modalities": ["TEXT", "IMAGE"]}, "image"),
        ({"input": "Hi", "speech_config": {"voice_config": {}}}, "audio"),
        ({"input": "Hi", "extra_body": {"generation_config": {"response_modalities": ["IMAGE"]}}}, "image"),
        ({"input": "Hi", "client_args": {"default_query": {"modalities": "image"}}}, "image"),
        ({"input": "Hi", "tools": [{"type": "image_generation"}]}, "image"),
    ],
)
def test_a_setting_or_tool_naming_a_medium_asks_for_it(fields: dict[str, Any], medium: str) -> None:
    facts = _classify(fields)
    assert medium in facts.output_modalities
    assert not _text_only(facts)


@pytest.mark.parametrize(
    "fields",
    [
        # A fetched PDF, a chart the interpreter drew, a file code execution wrote.
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "web_fetch_tool_result",
                            "content": {
                                "type": "web_fetch_result",
                                "content": {
                                    "type": "document",
                                    "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBE"},
                                },
                            },
                        }
                    ],
                }
            ]
        },
        {"input": [{"type": "code_interpreter_call", "id": "c1", "outputs": [{"type": "image", "url": "https://a"}]}]},
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "code_execution_tool_result",
                            "content": {"type": "code_execution_result", "content": [{"file_id": "f1"}]},
                        }
                    ],
                }
            ]
        },
        {"messages": [{"role": "user", "content": "Hi", "attachments": [{"file_id": "f1"}]}]},
        {"input": [{"inline_data": {"mime_type": "image/png", "data": "iVBO"}}]},
        {"input": "Hi", "extra_body": {"input": [{"type": "input_image", "image_url": "https://a"}]}},
    ],
)
def test_media_nested_anywhere_in_content_is_found(fields: dict[str, Any]) -> None:
    assert not _text_only(_classify(fields))


@pytest.mark.parametrize("reference", [{"previous_response_id": "opaque"}, {"conversation": "opaque"}])
def test_content_stored_at_the_provider_is_not_complete(reference: dict[str, Any]) -> None:
    assert not _classify({"input": "Hello", **reference}).complete


@pytest.mark.parametrize(
    "items",
    [
        [{"type": "item_reference", "id": "msg_1"}],
        [{"role": "user", "content": "Hello"}, {"type": "item_reference", "id": "msg_1"}],
    ],
    ids=["alone", "among messages"],
)
def test_an_item_reference_names_content_stored_at_the_provider(items: list[dict[str, Any]]) -> None:
    assert not _classify({"input": items}).complete


def test_a_content_value_the_gateway_cannot_read_is_not_complete() -> None:
    assert not _classify({"messages": [object()]}).complete


def test_unknown_invocation_is_not_complete() -> None:
    assert _classify({"input": "Hello"}).complete
    assert not UNKNOWN_INVOCATION.complete


def test_a_stored_prompt_is_content_the_gateway_cannot_see() -> None:
    assert not _classify({"input": "Hello", "prompt": {"id": "pmpt_1", "variables": {}}}).complete


def test_a_text_prompt_is_complete() -> None:
    assert _classify({"prompt": "Complete this"}).complete


def test_the_facts_carry_the_operation_the_choices_and_the_tools_the_caller_declared() -> None:
    facts = InvocationClassifier.classify({"input": "Hi"}, operation="/v1/responses", choices=2, declares_tools=True)

    assert (facts.operation, facts.choices, facts.declares_tools) == ("/v1/responses", 2, True)


@pytest.mark.parametrize(
    ("fields", "medium"),
    [
        # Chat Completions
        ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "u"}}]}]}, "image"),
        ({"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "d"}}]}]}, "audio"),
        ({"messages": [{"role": "user", "content": [{"type": "file", "file": {"file_id": "f"}}]}]}, "file"),
        # Messages
        (
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png"}}],
                    }
                ]
            },
            "image",
        ),
        (
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "document", "source": {"type": "base64", "media_type": "application/pdf"}}
                        ],
                    }
                ]
            },
            "file",
        ),
        (
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "t1",
                                "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png"}}],
                            }
                        ],
                    }
                ]
            },
            "image",
        ),
        # Responses
        ({"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "u"}]}]}, "image"),
        ({"input": [{"role": "user", "content": [{"type": "input_file", "file_id": "f"}]}]}, "file"),
        ({"input": "Hi", "container": "cntr_1"}, "file"),
    ],
)
def test_each_media_spelling_in_each_wire_shape_is_not_text_only(fields: dict[str, Any], medium: str) -> None:
    facts = _classify(fields)

    assert medium in facts.input_kinds
    assert not _text_only(facts)
