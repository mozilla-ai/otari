"""The inference routes refuse a request body over ``inference_max_request_bytes`` before parsing it."""

from collections.abc import Callable
from typing import Any
from unittest.mock import patch

import httpx2
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from gateway.core.config import API_ROOT
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME

from .test_playground import _build_world, _mock_acompletion, _World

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

# The Playground's completion route is the one bounded route a dashboard session reaches.
_PLAYGROUND_CHAT = "/playground/chat/completions"


@pytest.fixture(autouse=True)
def _small_limit(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client.app.state.config, "inference_max_request_bytes", _LIMIT)  # type: ignore[attr-defined]


@pytest.fixture
def world(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> _World:
    """Two tenants and the sessions that act in them, so the Playground route runs as a signed-in person."""
    return _build_world(client, master_key_header, db_session_factory)


def _playground_chat(client: TestClient, world: _World, **kwargs: Any) -> httpx2.Response:
    client.cookies.set(SESSION_COOKIE_NAME, world.sessions["member"])
    try:
        return client.post(
            f"{API_ROOT}{_PLAYGROUND_CHAT}",
            params={"workspace_id": str(world.workspaces["alpha_one"])},
            **kwargs,
        )
    finally:
        client.cookies.clear()


def _assert_refused(response: httpx2.Response, path: str) -> None:
    assert response.status_code == 413
    # A Messages client reads only Anthropic's envelope; the OpenAI-shaped routes answer as the other bounded routes do.
    if path == "/messages":
        assert response.json()["type"] == "error"
        assert response.json()["error"]["type"] == "request_too_large"
    else:
        payload = response.json()
        assert payload.pop("error")["message"] == "Request body too large"
        assert payload == {"detail": "Request body too large"}


@pytest.mark.parametrize("path", _BODIES)
def test_an_oversized_body_is_refused_with_413(client: TestClient, path: str) -> None:
    oversized = b'{"model": "' + b"a" * (2 * _LIMIT) + b'"}'

    _assert_refused(client.post(f"{API_ROOT}{path}", content=oversized), path)


@pytest.mark.parametrize("path", _BODIES)
def test_a_body_with_no_declared_length_is_counted_as_it_arrives(client: TestClient, path: str) -> None:
    chunks = iter([b'{"model": "', b"a" * (2 * _LIMIT), b'"}'])

    _assert_refused(client.post(f"{API_ROOT}{path}", content=chunks), path)


@pytest.mark.parametrize("path", _BODIES)
def test_a_body_within_the_limit_is_parsed_and_reaches_the_route(client: TestClient, path: str) -> None:
    response = client.post(f"{API_ROOT}{path}", json=_BODIES[path])

    # The bound did not refuse it: the route did, for want of a credential.
    assert response.status_code == 401


def test_the_playground_chat_body_is_refused_with_413(client: TestClient, world: _World) -> None:
    oversized = b'{"model": "' + b"a" * (2 * _LIMIT) + b'"}'

    response = _playground_chat(client, world, content=oversized)

    assert response.status_code == 413
    assert response.json() == {"detail": "Request body too large"}


def test_a_playground_body_within_the_limit_is_parsed_and_reaches_the_route(client: TestClient, world: _World) -> None:
    with patch("gateway.api.routes.chat.acompletion") as completion:
        completion.side_effect = _mock_acompletion
        response = _playground_chat(
            client,
            world,
            json={"model": "openai:gpt-5-mini", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "hi"
