"""A provider in ``ip_consent_providers`` serves a person only once that person has agreed to IP storage.

The agreement is each person's own: a member who has not agreed is refused while
another member of the same organization is served, and a key that bills to no
person is not held to it.
"""

import uuid
from collections.abc import Generator
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.core.error_codes import ERROR_CODE_HEADER, IP_CONSENT_REQUIRED
from gateway.models.tenancy import User

from .conftest import ALL_KEY_SCOPES, build_test_client
from .test_routing_policies import _awaited_model, _completion

HEADERS = {API_KEY_HEADER: "Bearer test-master-key"}


@pytest.fixture
def gated(postgres_url: str) -> Generator[TestClient]:
    """A client on an app that holds OpenAI to IP consent."""
    config = GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        auto_migrate=False,
        require_pricing=False,
        model_discovery=False,
        providers={"openai": {"api_key": "sk-openai"}, "anthropic": {"api_key": "sk-ant"}},
        ip_consent_providers=["openai"],
    )
    yield from build_test_client(config)


def _key_billing_to(client: TestClient, user_id: str) -> dict[str, str]:
    """A key whose spend user is ``user_id``, the way a person's own key bills to their identity's id."""
    resp = client.post(f"{API_ROOT}/users", json={"user_id": user_id}, headers=HEADERS)
    # 409: the identity already bills through a spend user of its own, as the operator's does.
    assert resp.status_code in (200, 409), resp.text
    resp = client.post(f"{API_ROOT}/keys", json={"user_id": user_id, "scopes": ALL_KEY_SCOPES}, headers=HEADERS)
    assert resp.status_code == 200, resp.text
    return {API_KEY_HEADER: f"Bearer {resp.json()['key']}"}


def _operator_id(client: TestClient) -> str:
    resp = client.get(f"{API_ROOT}/auth/profile", headers=HEADERS)
    assert resp.status_code == 200, resp.text
    user_id: str = resp.json()["user_id"]
    return user_id


def _another_person(db_session: Session) -> str:
    person = User(id=uuid.uuid4(), email="grace@example.com")
    db_session.add(person)
    db_session.commit()
    return str(person.id)


def _chat(client: TestClient, model: str, *, auth: dict[str, str], user_id: str) -> Any:
    return client.post(
        f"{API_ROOT}/chat/completions",
        json={"model": model, "messages": [{"role": "user", "content": "hi"}], "user": user_id},
        headers=auth,
    )


def _consent(client: TestClient, consent: bool) -> None:
    resp = client.put(f"{API_ROOT}/auth/profile/ip-consent", json={"consent": consent}, headers=HEADERS)
    assert resp.status_code == 200, resp.text


def test_a_person_without_consent_is_refused_a_listed_provider(gated: TestClient) -> None:
    operator = _operator_id(gated)
    key = _key_billing_to(gated, operator)

    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock()) as mock:
        resp = _chat(gated, "openai:gpt-5-mini", auth=key, user_id=operator)

    assert resp.status_code == 403, resp.text
    assert resp.headers[ERROR_CODE_HEADER] == IP_CONSENT_REQUIRED
    assert "your agreement that this deployment stores your IP address" in resp.json()["detail"]
    mock.assert_not_awaited()


def test_a_person_without_consent_keeps_the_providers_off_the_list(gated: TestClient) -> None:
    operator = _operator_id(gated)
    key = _key_billing_to(gated, operator)

    with patch(
        "gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion("claude-haiku-4-5"))
    ) as mock:
        resp = _chat(gated, "anthropic:claude-haiku-4-5", auth=key, user_id=operator)

    assert resp.status_code == 200, resp.text
    assert _awaited_model(mock) == "anthropic:claude-haiku-4-5"


def test_one_persons_consent_opens_the_provider_to_them_alone(gated: TestClient, db_session: Session) -> None:
    operator = _operator_id(gated)
    operator_key = _key_billing_to(gated, operator)
    grace = _another_person(db_session)
    grace_key = _key_billing_to(gated, grace)

    _consent(gated, True)

    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion("gpt-5-mini"))) as mock:
        served = _chat(gated, "openai:gpt-5-mini", auth=operator_key, user_id=operator)
    assert served.status_code == 200, served.text
    assert _awaited_model(mock) == "openai:gpt-5-mini"
    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock()) as mock:
        refused = _chat(gated, "openai:gpt-5-mini", auth=grace_key, user_id=grace)
    assert refused.status_code == 403, refused.text
    mock.assert_not_awaited()


def test_withdrawing_consent_closes_the_provider_again(gated: TestClient) -> None:
    operator = _operator_id(gated)
    key = _key_billing_to(gated, operator)

    _consent(gated, True)
    _consent(gated, False)

    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock()) as mock:
        resp = _chat(gated, "openai:gpt-5-mini", auth=key, user_id=operator)
    assert resp.status_code == 403, resp.text
    mock.assert_not_awaited()


def test_a_key_that_bills_to_no_person_is_not_held_to_it(gated: TestClient) -> None:
    key = _key_billing_to(gated, "alice")

    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion("gpt-5-mini"))) as mock:
        resp = _chat(gated, "openai:gpt-5-mini", auth=key, user_id="alice")

    assert resp.status_code == 200, resp.text
    assert _awaited_model(mock) == "openai:gpt-5-mini"


def test_a_policy_with_only_a_closed_provider_answers_with_the_consent_code(gated: TestClient) -> None:
    operator = _operator_id(gated)
    key = _key_billing_to(gated, operator)
    created = gated.post(
        f"{API_ROOT}/routing/policies",
        json={"name": "openai-only", "spec": {"select": [{"default": "openai:gpt-5-mini"}]}},
        headers=HEADERS,
    )
    assert created.status_code == 200, created.text

    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock()) as mock:
        resp = _chat(gated, "openai-only", auth=key, user_id=operator)

    assert resp.status_code == 403, resp.text
    assert resp.headers[ERROR_CODE_HEADER] == IP_CONSENT_REQUIRED
    assert "You can agree on your account page" in resp.json()["detail"]
    mock.assert_not_awaited()
