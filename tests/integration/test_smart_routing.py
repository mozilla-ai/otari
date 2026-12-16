"""End-to-end behavior for a smart-routing policy (``router: decisions``).

A policy names a decision model and the criteria the routing must follow, and
the decision model picks one of the policy's candidates for the request's task.
The invariants worth defending:

* The pick leads the plan and the request is dispatched to it, with the response
  still naming the policy.
* The decision is asked **once per session**: a second request on the same
  conversation makes no second decision call.
* A caller who sends ``Otari-Router: off`` gets the marked default without a
  decision call.
* A stored policy naming a decision model this deployment does not store is
  refused at write time, naming the ones it does have.
* The chooser the policy form reads lists the stored decision models without a
  key or a price.
"""

from collections.abc import Generator
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionMessage,
    Choice,
    CompletionUsage,
)
from fastapi.testclient import TestClient

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.models.routing import RoutingConfig
from gateway.services.routing import clear_router_backend_cache
from gateway.services.routing.decisions import CHOICE_QUESTION
from gateway.services.secret_box import generate_secret_key

from .conftest import build_test_client

HEADERS = {API_KEY_HEADER: "Bearer test-master-key"}

DECISION_MODEL = "typesafe:jev-latest"

# The header the blocked_client deployment reads the caller's country from.
_COUNTRY_HEADER = "CF-IPCountry"


def _completion(model: str) -> ChatCompletion:
    return ChatCompletion(
        id="cmpl-1",
        choices=[
            Choice(
                finish_reason="stop",
                index=0,
                message=ChatCompletionMessage(role="assistant", content="hello"),
            )
        ],
        created=0,
        model=model,
        object="chat.completion",
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def _answer(choice: str) -> dict[str, Any]:
    return {
        "model": "jev-latest",
        "answers": {
            CHOICE_QUESTION: {
                "type": "choice",
                "choice": choice,
                "probabilities": {choice: 0.9},
            }
        },
        "usage": {"input_tokens": 900, "output_tokens": 8},
    }


@pytest.fixture(autouse=True)
def _secret_key(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    # The decision memory is per process, so a test that counts decision calls has
    # to start from an empty one: the previous test's session would answer for it.
    clear_router_backend_cache()
    yield
    clear_router_backend_cache()


def _config(postgres_url: str, **overrides: Any) -> GatewayConfig:
    """The deployment these tests run against: one smart-routing policy."""
    return GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        host="127.0.0.1",
        port=8000,
        auto_migrate=False,
        require_pricing=False,
        model_discovery=False,
        providers={"openai": {"api_key": "sk-openai"}, "anthropic": {"api_key": "sk-ant"}},
        routing=RoutingConfig.model_validate(
            {
                "policies": {
                    "tuned": {
                        "select": [
                            {
                                "router": "decisions",
                                "model": DECISION_MODEL,
                                "criteria": "Prefer the cheapest model that can finish the task well.",
                                "candidates": ["openai:gpt-5-nano", "anthropic:claude-haiku-4-5"],
                            },
                            {"default": "openai:gpt-5-nano"},
                        ],
                    },
                }
            }
        ),
        **overrides,
    )


@pytest.fixture
def smart_config(postgres_url: str) -> GatewayConfig:
    return _config(postgres_url)


@pytest.fixture
def client(smart_config: GatewayConfig) -> Generator[TestClient]:
    yield from build_test_client(smart_config)


@pytest.fixture
def blocked_client(postgres_url: str) -> Generator[TestClient]:
    """A deployment whose providers serve one country, so a compiled plan can be refused."""
    config = _config(
        postgres_url,
        provider_supported_countries={"openai": ["US"], "anthropic": ["US"]},
        client_country_header=_COUNTRY_HEADER,
    )
    yield from build_test_client(config)


def _store_decision_model(client: TestClient) -> None:
    body = {
        "provider": "typesafe",
        "model": "jev-latest",
        "api_key": "ts-secret",
        "input_price_per_million": 20,
        "output_price_per_million": 30,
    }
    response = client.post(f"{API_ROOT}/routing/recommenders", json=body, headers=HEADERS)
    assert response.status_code == 201, response.text


@pytest.fixture
def stored_decision_model(client: TestClient) -> None:
    _store_decision_model(client)


def _create_user(client: TestClient, user_id: str = "test-user") -> None:
    response = client.post(f"{API_ROOT}/users", json={"user_id": user_id}, headers=HEADERS)
    assert response.status_code == 200, response.text


def _chat(
    client: TestClient,
    model: str = "tuned",
    *,
    request_headers: dict[str, str] | None = None,
) -> Any:
    return client.post(
        f"{API_ROOT}/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": "Fix the typo in the README."}],
            "user": "test-user",
        },
        headers={**HEADERS, **(request_headers or {})},
    )


def _mock_decision(choice: str = "anthropic:claude-haiku-4-5") -> Any:
    return patch(
        "gateway.services.routing.decisions.request_decision",
        new=AsyncMock(return_value=_answer(choice)),
    )


def _mock_provider(model: str = "claude-haiku-4-5") -> Any:
    return patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion(model)))


def test_the_pick_leads_the_plan_and_serves(client: TestClient, stored_decision_model: None) -> None:
    _create_user(client)
    with _mock_decision() as decision, _mock_provider() as provider:
        response = _chat(client)

    assert response.status_code == 200, response.text
    # The body still names the policy; only the headers name what served it.
    assert response.json()["model"] == "tuned"
    assert provider.await_args is not None
    assert provider.await_args.kwargs["model"] == "anthropic:claude-haiku-4-5"
    _, sent = decision.await_args.args
    assert sent["state"] == "Fix the typo in the README."
    assert "cheapest model" in sent["questions"][CHOICE_QUESTION]["instructions"]


def test_the_decision_is_billed_to_the_caller(client: TestClient, stored_decision_model: None) -> None:
    _create_user(client)
    with _mock_decision(), _mock_provider():
        response = _chat(client)

    assert response.status_code == 200, response.text
    # Its own row, priced at the decision model's rates (900 in at $20/M, 8 out at
    # $30/M), so the decision is visible by the model that made it rather than by
    # the model it chose.
    rows = client.get(f"{API_ROOT}/usage", headers=HEADERS).json()
    rows = rows["data"] if isinstance(rows, dict) and "data" in rows else rows
    decision_rows = [row for row in rows if row["model"] == "jev-latest"]
    assert len(decision_rows) == 1
    assert decision_rows[0]["provider"] == "typesafe"
    assert decision_rows[0]["prompt_tokens"] == 900
    assert decision_rows[0]["completion_tokens"] == 8
    assert Decimal(str(decision_rows[0]["cost"])) == Decimal("0.018240")
    # No duration on the row: the enclosing request's would misattribute the
    # caller's wall-clock to a call the decision model answered. Usage views read
    # that NULL to tell a side-call row from the one that settles the request.
    assert decision_rows[0]["latency_ms"] is None
    # The request's own row still names the model the policy chose.
    served = [row for row in rows if row["model"] == "claude-haiku-4-5"]
    assert len(served) == 1


def test_a_remembered_decision_is_billed_once(client: TestClient, stored_decision_model: None) -> None:
    _create_user(client)
    conversation = {"Otari-Conversation-Id": "session-1"}
    with _mock_decision(), _mock_provider():
        _chat(client, request_headers=conversation)
        _chat(client, request_headers=conversation)

    rows = client.get(f"{API_ROOT}/usage", headers=HEADERS).json()
    rows = rows["data"] if isinstance(rows, dict) and "data" in rows else rows
    assert len([row for row in rows if row["model"] == "jev-latest"]) == 1


def test_a_session_is_decided_once(client: TestClient, stored_decision_model: None) -> None:
    _create_user(client)
    with _mock_decision() as decision, _mock_provider():
        conversation = {"Otari-Conversation-Id": "session-1"}
        first = _chat(client, request_headers=conversation)
        second = _chat(client, request_headers=conversation)

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert decision.await_count == 1


def test_an_opt_out_serves_the_default_without_asking(client: TestClient, stored_decision_model: None) -> None:
    _create_user(client)
    with _mock_decision() as decision, _mock_provider("gpt-5-nano") as provider:
        response = _chat(client, request_headers={"Otari-Router": "off"})

    assert response.status_code == 200, response.text
    assert decision.await_count == 0
    assert provider.await_args is not None
    assert provider.await_args.kwargs["model"] == "openai:gpt-5-nano"


def test_with_no_decision_model_stored_the_default_serves(client: TestClient) -> None:
    _create_user(client)
    # Nothing answers, so the policy serves its default rather than failing the
    # request. The reason is recorded on the usage row's routing plan.
    with _mock_decision() as decision, _mock_provider("gpt-5-nano"):
        response = _chat(client)

    assert response.status_code == 200, response.text
    assert decision.await_count == 0


def test_the_chooser_lists_stored_models_without_keys_or_prices(
    client: TestClient, stored_decision_model: None
) -> None:
    response = client.get(f"{API_ROOT}/routing/decision-models", headers=HEADERS)

    assert response.status_code == 200, response.text
    assert response.json() == {
        "data": [
            {
                "provider": "typesafe",
                "model": "jev-latest",
                "selector": DECISION_MODEL,
                "enabled": True,
            }
        ]
    }
    assert "ts-secret" not in response.text


def test_a_stored_policy_naming_an_unstored_decision_model_is_refused(
    client: TestClient, stored_decision_model: None
) -> None:
    body = {
        "name": "tuned-stored",
        "spec": {
            "select": [
                {
                    "router": "decisions",
                    "model": "typesafe:not-stored",
                    "criteria": "Prefer the cheapest.",
                    "candidates": ["openai:gpt-5-nano", "anthropic:claude-haiku-4-5"],
                },
                {"default": "openai:gpt-5-nano"},
            ]
        },
    }
    response = client.post(f"{API_ROOT}/routing/policies", json=body, headers=HEADERS)

    assert response.status_code == 400, response.text
    detail = response.json()["detail"]
    assert "typesafe:not-stored" in detail
    assert DECISION_MODEL in detail


def test_a_stored_policy_naming_a_stored_decision_model_is_accepted(
    client: TestClient, stored_decision_model: None
) -> None:
    body = {
        "name": "tuned-stored",
        "spec": {
            "select": [
                {
                    "router": "decisions",
                    "model": DECISION_MODEL,
                    "criteria": "Prefer the cheapest.",
                    "candidates": ["openai:gpt-5-nano", "anthropic:claude-haiku-4-5"],
                },
                {"default": "openai:gpt-5-nano"},
            ]
        },
    }
    response = client.post(f"{API_ROOT}/routing/policies", json=body, headers=HEADERS)

    assert response.status_code == 200, response.text
    spec = response.json()["spec"]
    assert spec["select"][0]["model"] == DECISION_MODEL
    assert spec["select"][0]["criteria"] == "Prefer the cheapest."
    assert response.json()["is_dynamic"] is True


def test_the_decision_is_billed_when_the_request_is_refused_after_it(blocked_client: TestClient) -> None:
    """A refusal must not lose a decision the deployment has already paid for.

    Every candidate here is outside the caller's country, so the compiled plan is
    empty and the request is a 403. The decision model answered before that was
    known, so the caller still owes for the answer, and the usage row says so.
    """
    _store_decision_model(blocked_client)
    _create_user(blocked_client)
    with _mock_decision() as decision:
        response = blocked_client.post(
            f"{API_ROOT}/chat/completions",
            json={
                "model": "tuned",
                "messages": [{"role": "user", "content": "Fix the typo in the README."}],
                "user": "test-user",
            },
            headers={**HEADERS, _COUNTRY_HEADER: "DE"},
        )

    assert response.status_code == 403, response.text
    assert decision.await_count == 1
    rows = blocked_client.get(f"{API_ROOT}/usage", headers=HEADERS).json()
    rows = rows["data"] if isinstance(rows, dict) and "data" in rows else rows
    assert [row["model"] for row in rows if row["model"] == "jev-latest"] == ["jev-latest"]
