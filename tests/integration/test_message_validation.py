"""Tests for chat completion message validation."""

from fastapi.testclient import TestClient

from gateway.core.config import API_ROOT


def test_message_without_role_rejected(client: TestClient, master_key_header: dict[str, str]) -> None:
    """Test that messages without a role field are rejected."""
    response = client.post(
        f"{API_ROOT}/chat/completions",
        json={
            "model": "openai:gpt-4o",
            "messages": [{"content": "Hello"}],
            "user": "test-user",
        },
        headers=master_key_header,
    )
    assert response.status_code == 422


def test_empty_messages_rejected(client: TestClient, master_key_header: dict[str, str]) -> None:
    """Test that empty messages list is rejected."""
    response = client.post(
        f"{API_ROOT}/chat/completions",
        json={
            "model": "openai:gpt-4o",
            "messages": [],
            "user": "test-user",
        },
        headers=master_key_header,
    )
    assert response.status_code == 422


def test_valid_message_accepted(client: TestClient, master_key_header: dict[str, str]) -> None:
    """Test that valid messages with extra provider-specific fields are accepted."""
    response = client.post(
        f"{API_ROOT}/chat/completions",
        json={
            "model": "openai:gpt-4o",
            "messages": [{"role": "user", "content": "Hello", "name": "test-user-name"}],
            "user": "test-user",
        },
        headers=master_key_header,
    )
    assert response.status_code != 422


def test_message_with_null_content_accepted(client: TestClient, master_key_header: dict[str, str]) -> None:
    """Test that messages with null content (e.g., tool call responses) are accepted."""
    response = client.post(
        f"{API_ROOT}/chat/completions",
        json={
            "model": "openai:gpt-4o",
            "messages": [{"role": "assistant", "content": None}],
            "user": "test-user",
        },
        headers=master_key_header,
    )
    assert response.status_code != 422


def test_user_message_without_content_rejected(client: TestClient, master_key_header: dict[str, str]) -> None:
    """A user message with no content is the caller's 422, not a provider failure."""
    response = client.post(
        f"{API_ROOT}/chat/completions",
        json={
            "model": "mistral:mistral-large-latest",
            "messages": [{"role": "system", "content": "Be brief."}, {"role": "user"}],
        },
        headers=master_key_header,
    )
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_request"
    assert response.json()["detail"][0]["loc"] == ["body", "messages"]


def test_user_message_with_object_content_rejected(client: TestClient, master_key_header: dict[str, str]) -> None:
    """Content that is neither a string nor a list of parts is refused before dispatch."""
    response = client.post(
        f"{API_ROOT}/chat/completions",
        json={"model": "mistral:mistral-large-latest", "messages": [{"role": "user", "content": {"nested": 1}}]},
        headers=master_key_header,
    )
    assert response.status_code == 422
