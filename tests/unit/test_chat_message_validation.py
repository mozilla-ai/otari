"""The chat request refuses a message no provider would accept before any provider is called."""

from typing import Any

import pytest
from pydantic import ValidationError

from gateway.api.routes.chat import ChatCompletionRequest


def _request(*messages: dict[str, Any]) -> ChatCompletionRequest:
    request: ChatCompletionRequest = ChatCompletionRequest.model_validate(
        {"model": "mistral:mistral-large-latest", "messages": list(messages)}
    )
    return request


@pytest.mark.parametrize("role", ["system", "developer", "user"])
@pytest.mark.parametrize(
    "message",
    [
        {},
        {"content": None},
        {"content": {"nested": 1}},
        {"content": 42},
        {"content": ["hello"]},
    ],
    ids=["missing", "null", "object", "number", "bare-string-part"],
)
def test_message_without_usable_content_is_refused(role: str, message: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match=r"messages\[1\]: 'content' must be a string or a list of content parts"):
        _request({"role": "system", "content": "Be brief."}, {"role": role, **message})


@pytest.mark.parametrize(
    "content",
    ["Hello", "", [], [{"type": "text", "text": "Hello"}, {"type": "image_url", "image_url": {"url": "https://x"}}]],
    ids=["string", "empty-string", "empty-list", "parts"],
)
def test_user_message_with_string_or_parts_is_accepted(content: Any) -> None:
    assert _request({"role": "user", "content": content}).messages[0]["content"] == content


@pytest.mark.parametrize(
    "message",
    [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function"}]},
        {"role": "assistant"},
        {"role": "tool", "tool_call_id": "c1", "content": None},
        {"role": ["user"]},
    ],
    ids=["assistant-null", "assistant-missing", "tool-null", "unhashable-role"],
)
def test_other_roles_keep_their_content_unchecked(message: dict[str, Any]) -> None:
    assert _request(message).messages == [message]
