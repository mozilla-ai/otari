"""The inference routes refuse a request body over ``inference_max_request_bytes`` before parsing it."""

from typing import Any

import pytest
from fastapi.testclient import TestClient

from gateway.core.config import API_ROOT

_LIMIT = 1024

_BODIES: dict[str, dict[str, Any]] = {
    "/messages": {
        "model": "anthropic:claude-sonnet-4-6",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}],
    },
    "/chat/completions": {"model": "openai:gpt-5-mini", "messages": [{"role": "user", "content": "hi"}]},
    "/responses": {"model": "openai:gpt-5-mini", "input": "hi"},
}


@pytest.fixture(autouse=True)
def _small_limit(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client.app.state.config, "inference_max_request_bytes", _LIMIT)  # type: ignore[attr-defined]


@pytest.mark.parametrize("path", _BODIES)
def test_an_oversized_body_is_refused_with_413(client: TestClient, path: str) -> None:
    oversized = b'{"model": "' + b"a" * (2 * _LIMIT) + b'"}'

    response = client.post(f"{API_ROOT}{path}", content=oversized)

    assert response.status_code == 413
    # A Messages client reads only Anthropic's envelope; the OpenAI-shaped routes answer as the other bounded routes do.
    if path == "/messages":
        assert response.json()["type"] == "error"
    else:
        assert response.json() == {"detail": "Request body too large"}


@pytest.mark.parametrize("path", _BODIES)
def test_a_body_within_the_limit_is_parsed_and_reaches_the_route(client: TestClient, path: str) -> None:
    response = client.post(f"{API_ROOT}{path}", json=_BODIES[path])

    # The bound did not refuse it: the route did, for want of a credential.
    assert response.status_code == 401
