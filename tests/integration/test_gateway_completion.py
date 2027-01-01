import json
import os
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
from any_llm.types.completion import ChatCompletion, ChatCompletionMessage, Choice, CompletionUsage, Reasoning
from fastapi.testclient import TestClient

from gateway.core.config import API_ROOT

from .conftest import MODEL_NAME

if TYPE_CHECKING:
    from .conftest import LiveServer


_HAS_GEMINI_KEY = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


@pytest.mark.asyncio
@pytest.mark.skipif(not _HAS_GEMINI_KEY, reason="requires GEMINI_API_KEY or GOOGLE_API_KEY")
async def test_chat_completion_with_provider_model_format(
    client: TestClient,
    api_key_header: dict[str, str],
    test_user: dict[str, Any],
    test_messages: list[dict[str, str]],
) -> None:
    """Test chat completion using provider:model format."""
    response = client.post(
        f"{API_ROOT}/chat/completions",
        json={
            "model": MODEL_NAME,
            "messages": test_messages,
            "user": test_user["user_id"],
        },
        headers=api_key_header,
    )

    assert response.status_code == 200
    data = response.json()

    assert "choices" in data
    assert data["choices"][0]["message"]["content"] is not None


@pytest.mark.asyncio
@pytest.mark.skipif(not _HAS_GEMINI_KEY, reason="requires GEMINI_API_KEY or GOOGLE_API_KEY")
async def test_chat_completion_streaming(
    client: TestClient,
    api_key_header: dict[str, str],
    test_user: dict[str, Any],
    test_messages: list[dict[str, str]],
) -> None:
    """Test streaming chat completion."""
    response = client.post(
        f"{API_ROOT}/chat/completions",
        json={
            "model": MODEL_NAME,
            "messages": test_messages,
            "user": test_user["user_id"],
            "stream": True,
        },
        headers=api_key_header,
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "text/event-stream; charset=utf-8"

    chunks = []
    for line in response.iter_lines():
        if line.startswith("data: "):
            data_str = line[6:]
            if data_str == "[DONE]":
                break
            chunk_data = json.loads(data_str)
            chunks.append(chunk_data)

    assert len(chunks) > 0
    assert "choices" in chunks[0]


@pytest.mark.asyncio
async def test_chat_completion_with_reasoning(
    client: TestClient,
    master_key_header: dict[str, str],
    test_user: dict[str, Any],
) -> None:
    """Test that reasoning content is preserved in responses."""
    completion = ChatCompletion(
        id="chatcmpl-reasoning",
        object="chat.completion",
        created=0,
        model=MODEL_NAME,
        choices=[
            Choice(
                index=0,
                message=ChatCompletionMessage(role="assistant", content="4", reasoning=Reasoning(content="2+2=4")),
                finish_reason="stop",
            )
        ],
        usage=CompletionUsage(prompt_tokens=5, completion_tokens=2, total_tokens=7),
    )
    with patch("gateway.api.routes.chat.acompletion", return_value=completion):
        response = client.post(
            f"{API_ROOT}/chat/completions",
            json={
                "model": MODEL_NAME,
                "messages": [{"role": "user", "content": "What is 2+2? Think step by step."}],
                "user": test_user["user_id"],
            },
            headers=master_key_header,
        )

    assert response.status_code == 200
    data = response.json()

    assert "choices" in data
    message = data["choices"][0]["message"]
    assert "content" in message

    assert message["reasoning"] == "2+2=4"


@pytest.mark.asyncio
@pytest.mark.skipif(not _HAS_GEMINI_KEY, reason="requires GEMINI_API_KEY or GOOGLE_API_KEY")
async def test_chat_completion_with_temperature(
    client: TestClient,
    api_key_header: dict[str, str],
    test_user: dict[str, Any],
    test_messages: list[dict[str, str]],
) -> None:
    """Test chat completion with temperature parameter."""
    response = client.post(
        f"{API_ROOT}/chat/completions",
        json={
            "model": MODEL_NAME,
            "messages": test_messages,
            "user": test_user["user_id"],
            "temperature": 0.7,
        },
        headers=api_key_header,
    )

    assert response.status_code == 200
    data = response.json()

    assert "choices" in data
    assert data["choices"][0]["message"]["content"] is not None


@pytest.mark.asyncio
async def test_chat_completion_without_auth_header_fails(
    client: TestClient,
    test_messages: list[dict[str, str]],
) -> None:
    """Test that completion without authorization header fails."""
    response = client.post(
        f"{API_ROOT}/chat/completions",
        json={
            "model": MODEL_NAME,
            "messages": test_messages,
        },
    )

    assert response.status_code in [401, 422]


@pytest.mark.asyncio
async def test_chat_completion_with_invalid_api_key_fails(
    client: TestClient,
    test_messages: list[dict[str, str]],
) -> None:
    """Test that completion with invalid gateway API key fails."""
    response = client.post(
        f"{API_ROOT}/chat/completions",
        json={
            "model": MODEL_NAME,
            "messages": test_messages,
        },
        headers={"Authorization": "Bearer invalid-key"},
    )

    assert response.status_code == 401


@pytest.mark.asyncio
@pytest.mark.skipif(not _HAS_GEMINI_KEY, reason="requires GEMINI_API_KEY or GOOGLE_API_KEY")
async def test_chat_completion_multi_turn_conversation(
    client: TestClient,
    api_key_header: dict[str, str],
    test_user: dict[str, Any],
) -> None:
    """Test multi-turn conversation."""
    messages = [
        {"role": "user", "content": "My name is Alice"},
        {"role": "assistant", "content": "Hello Alice! Nice to meet you."},
        {"role": "user", "content": "What is my name?"},
    ]

    response = client.post(
        f"{API_ROOT}/chat/completions",
        json={
            "model": MODEL_NAME,
            "messages": messages,
            "user": test_user["user_id"],
        },
        headers=api_key_header,
    )

    assert response.status_code == 200
    data = response.json()

    assert "choices" in data
    content = data["choices"][0]["message"]["content"].lower()
    assert "alice" in content


@pytest.mark.skipif(not _HAS_GEMINI_KEY, reason="requires GEMINI_API_KEY or GOOGLE_API_KEY")
def test_completion_with_openai_client(live_server: "LiveServer") -> None:
    """Test chat completion using the OpenAI SDK client with Authorization header."""
    from openai import OpenAI

    openai_client = OpenAI(
        base_url=f"{live_server.url}/v1",
        api_key=live_server.api_key,
    )
    response = openai_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": "Hello, world!"}],
    )

    assert response.choices[0].message.content is not None
