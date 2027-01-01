from collections.abc import Generator
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig

from .conftest import build_test_client


class MockCompletionError(Exception):
    """Exception raised to short-circuit mock acompletion calls."""


@pytest.fixture
def config_with_client_args(postgres_url: str) -> GatewayConfig:
    """Create a test configuration with client_args for openai provider."""
    return GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        host="127.0.0.1",
        port=8000,
        auto_migrate=False,
        require_pricing=False,
        providers={
            "openai": {
                "api_key": "test-openai-key",
                "api_base": "https://api.openai.com/v1",
                "client_args": {
                    "custom_headers": {"X-Custom-Header": "custom-value"},
                    "timeout": 60,
                },
            }
        },
    )


@pytest.fixture
def client_with_client_args(config_with_client_args: GatewayConfig) -> Generator[TestClient]:
    """Create a test client with client_args configured."""
    yield from build_test_client(config_with_client_args)


@pytest.mark.asyncio
async def test_client_args_passed_to_acompletion(
    client_with_client_args: TestClient,
) -> None:
    """Verify client_args from config flows through to acompletion call."""
    captured_kwargs: dict[str, Any] = {}

    async def mock_acompletion(**kwargs: Any) -> None:
        captured_kwargs.update(kwargs)
        raise MockCompletionError

    master_key_header = {API_KEY_HEADER: "Bearer test-master-key"}

    response = client_with_client_args.post(
        f"{API_ROOT}/users",
        json={"user_id": "test-user", "alias": "Test User"},
        headers=master_key_header,
    )
    assert response.status_code == 200

    with patch("gateway.api.routes.chat.acompletion", new=mock_acompletion):
        client_with_client_args.post(
            f"{API_ROOT}/chat/completions",
            json={
                "model": "openai:gpt-4",
                "messages": [{"role": "user", "content": "Hello"}],
                "user": "test-user",
            },
            headers=master_key_header,
        )

    assert "client_args" in captured_kwargs, "client_args not passed to acompletion"
    assert captured_kwargs["client_args"]["custom_headers"]["X-Custom-Header"] == "custom-value"
    assert captured_kwargs["client_args"]["timeout"] == 60
    assert captured_kwargs["api_key"] == "test-openai-key"
    assert captured_kwargs["api_base"] == "https://api.openai.com/v1"


@pytest.mark.asyncio
async def test_provider_config_without_client_args(
    client: TestClient,
    master_key_header: dict[str, str],
    test_user: dict[str, Any],
) -> None:
    """Verify completion works when client_args is not configured."""
    captured_kwargs: dict[str, Any] = {}

    async def mock_acompletion(**kwargs: Any) -> None:
        captured_kwargs.update(kwargs)
        raise MockCompletionError

    with patch("gateway.api.routes.chat.acompletion", new=mock_acompletion):
        client.post(
            f"{API_ROOT}/chat/completions",
            json={
                "model": "openai:gpt-4",
                "messages": [{"role": "user", "content": "Hello"}],
                "user": test_user["user_id"],
            },
            headers=master_key_header,
        )

    assert captured_kwargs["api_key"] == "test-openai-key"
    assert captured_kwargs.get("client_args") is None
