"""Billing facts follow structured content, never model names or prompt wording."""

from typing import Any

import pytest

from gateway.ports.billing_port import UNKNOWN_INVOCATION
from gateway.services.inference import InvocationClassifier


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
    facts = InvocationClassifier.classify(fields)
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
        ("future_block", "unknown"),
    ],
)
def test_media_in_any_history_turn_is_retained(kind: str, expected: str) -> None:
    fields = {"messages": [{"role": "user", "content": [{"type": kind}]}, {"role": "user", "content": "Hi"}]}
    facts = InvocationClassifier.classify(fields)
    assert expected in facts.input_kinds
    assert facts.complete is (expected != "unknown")


@pytest.mark.parametrize(
    "option",
    [
        {"extra_body": {"generation_config": {"response_modalities": ["IMAGE"]}}},
        {"future_output": True},
        {"previous_response_id": "opaque"},
        {"conversation": "opaque"},
        {"modalities": "text"},
        {"modalities": []},
        {"response_format": {"type": "future"}},
        {"text": {"format": {"type": "text", "future_modality": "image"}}},
        {"tools": [{"type": "web_search"}]},
        {"client_args": {"default_query": {"modalities": "image"}}},
        {"signup_eligible": True},
        {"_otari_future_option": True},
    ],
)
def test_unknown_options_and_unresolved_references_are_not_complete(option: dict[str, Any]) -> None:
    assert not InvocationClassifier.classify({"input": "Hello", **option}).complete


def test_output_audio_and_any_provider() -> None:
    assert InvocationClassifier.classify({"input": "Hello", "modalities": ["text", "audio"]}).output_modalities == {
        "text",
        "audio",
    }
    assert InvocationClassifier.classify({"input": "Hello"}).complete
    assert not UNKNOWN_INVOCATION.complete
