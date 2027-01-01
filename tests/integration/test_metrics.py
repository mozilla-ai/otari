"""Tests for Prometheus metrics instrumentation."""

from collections.abc import Generator
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from gateway.auth.models import API_KEY_PREFIX, MIN_API_KEY_LENGTH
from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.metrics import REGISTRY

from .conftest import build_test_client, declared_test_providers


def _sample(name: str, labels: dict[str, str] | None = None) -> float:
    """Read a metric sample value from the registry, returning 0.0 if not found."""
    return REGISTRY.get_sample_value(name, labels or {}) or 0.0


def _make_metrics_client(
    postgres_url: str,
    *,
    enable_metrics: bool = True,
    metrics_require_api_key: bool = False,
    rate_limit_rpm: int | None = None,
) -> Generator[TestClient]:
    config = GatewayConfig(
        providers=declared_test_providers(),
        database_url=postgres_url,
        master_key="test-master-key",
        host="127.0.0.1",
        port=8000,
        auto_migrate=False,
        require_pricing=False,
        enable_metrics=enable_metrics,
        metrics_require_api_key=metrics_require_api_key,
        rate_limit_rpm=rate_limit_rpm,
    )
    yield from build_test_client(config)


@pytest.fixture
def metrics_client(postgres_url: str) -> Generator[TestClient]:
    """TestClient with metrics enabled."""
    yield from _make_metrics_client(postgres_url)


@pytest.fixture
def no_metrics_client(postgres_url: str) -> Generator[TestClient]:
    """TestClient with metrics disabled."""
    yield from _make_metrics_client(postgres_url, enable_metrics=False)


@pytest.fixture
def gated_metrics_client(postgres_url: str) -> Generator[TestClient]:
    """TestClient serving metrics only to a credential that may read them."""
    yield from _make_metrics_client(postgres_url, metrics_require_api_key=True)


@pytest.fixture
def metrics_rate_limit_client(postgres_url: str) -> Generator[TestClient]:
    """TestClient with metrics and rate limiting enabled."""
    yield from _make_metrics_client(postgres_url, rate_limit_rpm=2)


def _create_user(client: TestClient, user_id: str = "metrics-test-user") -> str:
    header = {API_KEY_HEADER: "Bearer test-master-key"}
    resp = client.post(f"{API_ROOT}/users", json={"user_id": user_id, "alias": "Metrics"}, headers=header)
    assert resp.status_code == 200
    result: str = resp.json()["user_id"]
    return result


def _chat_request(client: TestClient, user_id: str) -> Any:
    header = {API_KEY_HEADER: "Bearer test-master-key"}
    return client.post(
        f"{API_ROOT}/chat/completions",
        json={
            "model": "openai:gpt-4o-mini",
            "messages": [{"role": "user", "content": "hi"}],
            "user": user_id,
        },
        headers=header,
    )


def test_metrics_endpoint_returns_prometheus_format(metrics_client: TestClient) -> None:
    resp = metrics_client.get("/metrics")
    assert resp.status_code == 200
    assert "text/plain" in resp.headers["content-type"]
    body = resp.text
    assert "gateway_requests_total" in body
    assert "gateway_active_requests" in body


def test_metrics_endpoint_not_available_when_disabled(no_metrics_client: TestClient) -> None:
    resp = no_metrics_client.get("/metrics")
    assert resp.status_code == 404


def test_request_counter_increments_on_health_check(metrics_client: TestClient) -> None:
    labels = {"method": "GET", "endpoint": "/health", "api_version": "v1", "status": "200"}
    before = _sample("gateway_requests_total", labels)

    metrics_client.get(f"{API_ROOT}/health")

    after = _sample("gateway_requests_total", labels)
    assert after - before == 1.0


def test_request_duration_recorded(metrics_client: TestClient) -> None:
    labels = {"method": "GET", "endpoint": "/health", "api_version": "v1"}
    before = _sample("gateway_request_duration_seconds_count", labels)

    metrics_client.get(f"{API_ROOT}/health")

    after = _sample("gateway_request_duration_seconds_count", labels)
    assert after - before == 1.0


def test_token_metrics_recorded(metrics_client: TestClient) -> None:
    from any_llm.types.completion import (
        ChatCompletion,
        ChatCompletionMessage,
        Choice,
        CompletionUsage,
    )

    user_id = _create_user(metrics_client)

    mock_response = ChatCompletion(
        id="chatcmpl-test",
        object="chat.completion",
        created=1700000000,
        model="gpt-4o-mini",
        choices=[
            Choice(
                index=0,
                message=ChatCompletionMessage(role="assistant", content="hello"),
                finish_reason="stop",
            )
        ],
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )

    input_labels = {"provider": "openai", "model": "gpt-4o-mini", "type": "input"}
    output_labels = {"provider": "openai", "model": "gpt-4o-mini", "type": "output"}
    before_input = _sample("gateway_tokens_total", input_labels)
    before_output = _sample("gateway_tokens_total", output_labels)

    async def mock_acompletion(**kwargs: Any) -> ChatCompletion:
        return mock_response

    with patch("gateway.api.routes.chat.acompletion", new=mock_acompletion):
        resp = _chat_request(metrics_client, user_id)

    assert resp.status_code == 200
    assert _sample("gateway_tokens_total", input_labels) - before_input == 10.0
    assert _sample("gateway_tokens_total", output_labels) - before_output == 5.0


def test_cost_metric_recorded_with_pricing(metrics_client: TestClient) -> None:
    from any_llm.types.completion import (
        ChatCompletion,
        ChatCompletionMessage,
        Choice,
        CompletionUsage,
    )

    user_id = _create_user(metrics_client, user_id="cost-user")

    # Set up pricing
    header = {API_KEY_HEADER: "Bearer test-master-key"}
    metrics_client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "openai:gpt-4o-mini",
            "input_price_per_million": 1.0,
            "output_price_per_million": 2.0,
        },
        headers=header,
    )

    mock_response = ChatCompletion(
        id="chatcmpl-test",
        object="chat.completion",
        created=1700000000,
        model="gpt-4o-mini",
        choices=[
            Choice(
                index=0,
                message=ChatCompletionMessage(role="assistant", content="hello"),
                finish_reason="stop",
            )
        ],
        usage=CompletionUsage(prompt_tokens=1_000_000, completion_tokens=500_000, total_tokens=1_500_000),
    )

    cost_labels = {"provider": "openai", "model": "gpt-4o-mini"}
    before = _sample("gateway_request_cost_dollars_count", cost_labels)
    sum_before = _sample("gateway_request_cost_dollars_sum", cost_labels)

    async def mock_acompletion(**kwargs: Any) -> ChatCompletion:
        return mock_response

    with patch("gateway.api.routes.chat.acompletion", new=mock_acompletion):
        resp = _chat_request(metrics_client, user_id)

    assert resp.status_code == 200
    assert _sample("gateway_request_cost_dollars_count", cost_labels) - before == 1.0
    cost_sum_after = _sample("gateway_request_cost_dollars_sum", cost_labels)
    # Expected cost: (1M / 1M) * 1.0 + (500K / 1M) * 2.0 = 1.0 + 1.0 = 2.0
    assert cost_sum_after - sum_before == pytest.approx(2.0)


def test_rate_limit_hit_metric(metrics_rate_limit_client: TestClient) -> None:
    user_id = _create_user(metrics_rate_limit_client, user_id="rl-metric-user")

    before = _sample("gateway_rate_limit_hits_total")

    async def mock_acompletion(**kwargs: Any) -> None:
        msg = "short-circuit"
        raise RuntimeError(msg)

    with patch("gateway.api.routes.chat.acompletion", new=mock_acompletion):
        # Exhaust rate limit (rpm=2)
        for _ in range(2):
            _chat_request(metrics_rate_limit_client, user_id)
        # This one should be rate-limited
        resp = _chat_request(metrics_rate_limit_client, user_id)

    assert resp.status_code == 429
    assert _sample("gateway_rate_limit_hits_total") - before >= 1.0


def test_budget_exceeded_metric(metrics_client: TestClient) -> None:
    header = {API_KEY_HEADER: "Bearer test-master-key"}

    # Create budget with 0 limit
    budget_resp = metrics_client.post(
        f"{API_ROOT}/budgets",
        json={"max_budget": 0.0},
        headers=header,
    )
    assert budget_resp.status_code == 200
    budget_id = budget_resp.json()["budget_id"]

    # Create user with that budget
    user_resp = metrics_client.post(
        f"{API_ROOT}/users",
        json={"user_id": "budget-user", "alias": "Budget", "budget_id": budget_id},
        headers=header,
    )
    assert user_resp.status_code == 200

    before = _sample("gateway_budget_exceeded_total")

    resp = _chat_request(metrics_client, "budget-user")
    assert resp.status_code == 403

    assert _sample("gateway_budget_exceeded_total") - before == 1.0


def test_auth_failure_metric_missing_credentials(metrics_client: TestClient) -> None:
    labels = {"reason": "missing_credentials"}
    before = _sample("gateway_auth_failures_total", labels)

    resp = metrics_client.post(
        f"{API_ROOT}/chat/completions",
        json={"model": "openai:gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 401

    assert _sample("gateway_auth_failures_total", labels) - before == 1.0


def test_auth_failure_metric_invalid_key(metrics_client: TestClient) -> None:
    # Use a valid-format key that doesn't exist in the DB
    fake_key = API_KEY_PREFIX + "a" * MIN_API_KEY_LENGTH
    labels = {"reason": "invalid_key"}
    before = _sample("gateway_auth_failures_total", labels)

    resp = metrics_client.post(
        f"{API_ROOT}/chat/completions",
        json={"model": "openai:gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
        headers={API_KEY_HEADER: f"Bearer {fake_key}"},
    )
    assert resp.status_code == 401

    assert _sample("gateway_auth_failures_total", labels) - before == 1.0


def test_metrics_not_self_instrumented(metrics_client: TestClient) -> None:
    """The /metrics endpoint should not increment request counters for itself."""
    labels = {"method": "GET", "endpoint": "/metrics", "api_version": "", "status": "200"}
    before = _sample("gateway_requests_total", labels)

    metrics_client.get("/metrics")
    metrics_client.get("/metrics")

    after = _sample("gateway_requests_total", labels)
    assert after == before


def test_request_counter_tracks_error_status(metrics_client: TestClient) -> None:
    labels = {"method": "POST", "endpoint": "/chat/completions", "api_version": "v1", "status": "401"}
    before = _sample("gateway_requests_total", labels)

    metrics_client.post(
        f"{API_ROOT}/chat/completions",
        json={"model": "openai:gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
    )

    after = _sample("gateway_requests_total", labels)
    assert after - before == 1.0


def _key(client: TestClient, scopes: list[str]) -> dict[str, str]:
    header = {API_KEY_HEADER: "Bearer test-master-key"}
    created = client.post(f"{API_ROOT}/keys", json={"key_name": "scraper", "scopes": scopes}, headers=header)
    assert created.status_code == 200, created.text
    return {"Authorization": f"Bearer {created.json()['key']}"}


def test_metrics_answer_anyone_unless_the_deployment_gates_them(metrics_client: TestClient) -> None:
    assert metrics_client.get("/metrics").status_code == 200


def test_gated_metrics_refuse_a_request_with_no_credential(gated_metrics_client: TestClient) -> None:
    response = gated_metrics_client.get("/metrics")
    assert response.status_code == 401
    assert "gateway_requests_total" not in response.text


def test_gated_metrics_refuse_a_key_without_the_metrics_scope(gated_metrics_client: TestClient) -> None:
    response = gated_metrics_client.get("/metrics", headers=_key(gated_metrics_client, ["inference:run"]))
    assert response.status_code == 403
    assert "metrics:read" in response.json()["detail"]


def test_gated_metrics_serve_a_key_holding_the_metrics_scope(gated_metrics_client: TestClient) -> None:
    response = gated_metrics_client.get("/metrics", headers=_key(gated_metrics_client, ["metrics:read"]))
    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]


def test_gated_metrics_serve_the_master_key(gated_metrics_client: TestClient) -> None:
    response = gated_metrics_client.get("/metrics", headers={"Authorization": "Bearer test-master-key"})
    assert response.status_code == 200


def test_a_metrics_key_reaches_nothing_but_metrics(gated_metrics_client: TestClient) -> None:
    headers = _key(gated_metrics_client, ["metrics:read"])
    chat = gated_metrics_client.post(
        f"{API_ROOT}/chat/completions",
        json={"model": "openai:gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
        headers=headers,
    )
    assert chat.status_code == 403
    assert gated_metrics_client.get(f"{API_ROOT}/key/budget", headers=headers).status_code == 403
