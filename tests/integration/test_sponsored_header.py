"""A response says it was served on sponsored terms, on every inference route, streamed or not."""

from types import ModuleType
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from gateway.core.config import API_ROOT, SPONSORED_HEADER

from .test_deployment_paid_billing import _provider
from .test_messages_route_dispatch import _text_response
from .test_responses_route_dispatch import _response
from .test_sponsored_requests import (  # noqa: F401  (the fixture is used by name)
    _HI,
    ASKED,
    _chat,
    _world,
    sponsored,
)


def test_a_chat_completion_served_on_sponsored_terms_says_so(sponsored: tuple[TestClient, ModuleType]) -> None:  # noqa: F811
    client, _probe = sponsored
    headers = _world(client)

    response, _ = _chat(client, headers)

    assert response.status_code == status.HTTP_200_OK, response.text
    assert response.headers[SPONSORED_HEADER] == "true"


def test_a_streamed_chat_completion_served_on_sponsored_terms_says_so(
    sponsored: tuple[TestClient, ModuleType],  # noqa: F811
) -> None:
    client, _probe = sponsored
    headers = _world(client)

    response, _ = _chat(client, headers, provider=AsyncMock(side_effect=_provider("gpt-4o", stream=True)), stream=True)

    assert response.status_code == status.HTTP_200_OK, response.text
    assert response.headers[SPONSORED_HEADER] == "true"


def test_messages_and_responses_served_on_sponsored_terms_say_so(sponsored: tuple[TestClient, ModuleType]) -> None:  # noqa: F811
    client, probe = sponsored
    headers = _world(client)

    async def amessages(kwargs: dict[str, Any], **_: Any) -> Any:
        return _text_response()

    async def aresponses(**kwargs: Any) -> Any:
        return _response()

    with (
        patch("gateway.services.inference._messages_responses_bridge.amessages_via_responses", new=amessages),
        patch("gateway.api.routes.responses.aresponses", new=aresponses),
    ):
        messages = client.post(
            f"{API_ROOT}/messages", json={"model": ASKED, "max_tokens": 50, "messages": _HI}, headers=headers
        )
        probe.STATE["grants"] = 1
        responses = client.post(f"{API_ROOT}/responses", json={"model": ASKED, "input": "hi"}, headers=headers)

    assert messages.status_code == status.HTTP_200_OK, messages.text
    assert responses.status_code == status.HTTP_200_OK, responses.text
    assert messages.headers[SPONSORED_HEADER] == "true"
    assert responses.headers[SPONSORED_HEADER] == "true"


@pytest.mark.parametrize("stream", [False, True])
def test_a_request_the_port_offered_no_terms_does_not_say_it_was_sponsored(
    sponsored: tuple[TestClient, ModuleType],  # noqa: F811
    stream: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, probe = sponsored
    probe.STATE["offer"] = False

    async def admit(self: object, **_: object) -> None:
        return None

    monkeypatch.setattr(probe.ProbeBilling, "require_funds_on_deposit", admit)
    headers = _world(client)
    fields: dict[str, Any] = {"stream": True} if stream else {}
    provider = AsyncMock(side_effect=_provider(ASKED.split(":", 1)[1], stream=stream))

    response, _ = _chat(client, headers, provider=provider, **fields)

    assert response.status_code == status.HTTP_200_OK, response.text
    assert SPONSORED_HEADER not in response.headers
