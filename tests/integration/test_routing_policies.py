"""End-to-end behavior for routing policies (mozilla-ai/otari#463).

A policy is a model name callers use like any other. It decides which real model
serves the request (``select``), what is tried after a retryable failure
(``on_failure``), and which guardrails always run.

The invariants worth defending, and why:

* A one-candidate policy answers exactly as naming its target directly does. That
  is what makes "an alias is a one-target policy" a true statement rather than a
  slogan, and it keeps every existing behavior reachable through the new surface.
* Failover writes **one** usage row, for the candidate that actually served, and
  settles the reservation once. Settling per attempt would double-charge.
* Billing keys on the resolved target while the response says the policy name.
* A policy never routes a caller to a model their key is not allowed to use.
"""

import asyncio
import concurrent.futures
import json
import uuid
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import httpx
import httpx2
import pytest
from any_llm import acompletion
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall,
    Choice,
    CompletionUsage,
    CreateEmbeddingResponse,
    Embedding,
    Function,
    Usage,
)
from fastapi import FastAPI, status
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session
from sqlmodel import col

from gateway.api.routes._attempts import LOCKED_IN_DETAIL
from gateway.core.config import (
    API_KEY_HEADER,
    API_ROOT,
    ATTEMPT_COUNT_HEADER,
    DEPLOYMENT_PAID_HEADER,
    FALLBACK_HEADER,
    MODEL_HEADER,
    PROVIDER_HEADER,
    RESPONSE_DURATION_HEADER,
    SERVER_TIMING_HEADER,
    GatewayConfig,
    ModelCapabilityConfig,
)
from gateway.core.error_codes import (
    BUDGET_EXCEEDED,
    ERROR_CODE_HEADER,
    ERROR_PROVIDER_HEADER,
    ERROR_RETRYABLE_HEADER,
    ERROR_STATUS_HEADER,
    ERROR_TAG_HEADER,
    PRICING_REQUIRED,
    PROVIDER_ERROR,
    UPSTREAM_RATE_LIMITED,
)
from gateway.models.api_keys import APIKey
from gateway.models.providers import ModelAlias
from gateway.models.routing import PolicySpec, RoutingConfig, RoutingPolicy
from gateway.models.tenancy import Organization, Workspace
from gateway.models.users import User
from gateway.services import catalog as selectors
from gateway.services.tenancy.provisioning_service import DEFAULT_ORGANIZATION_SLUG

from .conftest import build_test_client, price_fake_search
from .test_scoped_budgets import _a_budget_id, _a_workspace_id

HEADERS = {API_KEY_HEADER: "Bearer test-master-key"}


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


def _message_response() -> Any:
    """A minimal valid Anthropic Message, for the /api/v1/messages dispatch path."""
    from any_llm.types.messages import MessageResponse, MessageUsage, TextBlock

    return MessageResponse(
        id="msg_test",
        type="message",
        role="assistant",
        model="claude-haiku-4-5",
        content=[TextBlock(type="text", text="ok", citations=None)],
        stop_reason=cast(Any, "end_turn"),
        stop_sequence=None,
        usage=MessageUsage(
            input_tokens=5,
            output_tokens=2,
            cache_creation_input_tokens=None,
            cache_read_input_tokens=None,
            cache_creation=None,
            server_tool_use=None,
            service_tier=None,
        ),
        container=None,
    )


def _http_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://upstream")
    return httpx.HTTPStatusError(str(status), request=request, response=httpx.Response(status, request=request))


@pytest.fixture
def routing_config(postgres_url: str) -> GatewayConfig:
    return GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        host="127.0.0.1",
        port=8000,
        auto_migrate=False,
        require_pricing=False,
        model_discovery=False,
        providers={
            # The /v1/messages tests here mock amessages, which only the chat-completions path calls.
            "openai": {"api_key": "sk-openai", "messages_api": "completions"},
            "anthropic": {"api_key": "sk-ant"},
        },
        routing=RoutingConfig.model_validate(
            {
                "policies": {
                    # Plain failover: no conditions, so no budget read is needed.
                    "fast": {
                        "select": [{"default": "openai:gpt-5-mini"}],
                        "on_failure": ["anthropic:claude-haiku-4-5"],
                    },
                    # A fallback on another provider, then one back on the head's provider.
                    "fast_three": {
                        "select": [{"default": "openai:gpt-5-mini"}],
                        "on_failure": ["anthropic:claude-haiku-4-5", "openai:gpt-5-nano"],
                    },
                    # A one-candidate policy: the alias-equivalent shape.
                    "solo": {"select": [{"default": "openai:gpt-5-mini"}]},
                    # Budget tier-down.
                    "thrifty": {
                        "select": [
                            {"when": {"budget_used_pct": {"gte": 80}}, "target": "openai:gpt-5-nano"},
                            {"default": "openai:gpt-5-mini"},
                        ],
                    },
                    # Budget tier-down on dollars left rather than percentage used.
                    "headroom": {
                        "select": [
                            {"when": {"budget_remaining_usd": {"lt": 1.0}}, "target": "openai:gpt-5-nano"},
                            {"default": "openai:gpt-5-mini"},
                        ],
                    },
                }
            }
        ),
    )


@pytest.fixture
def client(routing_config: GatewayConfig) -> Generator[TestClient]:
    yield from build_test_client(routing_config)


def _create_user(client: TestClient, user_id: str = "test-user", **extra: Any) -> None:
    resp = client.post(f"{API_ROOT}/users", json={"user_id": user_id, **extra}, headers=HEADERS)
    assert resp.status_code == 200, resp.text


def _chat(client: TestClient, model: str, **extra: Any) -> Any:
    return client.post(
        f"{API_ROOT}/chat/completions",
        json={"model": model, "messages": [{"role": "user", "content": "hi"}], "user": "test-user", **extra},
        headers=HEADERS,
    )


def _awaited_model(mock: AsyncMock) -> str:
    """The `model` kwarg of the single provider call, asserting there was one."""
    assert mock.await_args is not None, "the provider was never called"
    model: str = mock.await_args.kwargs["model"]
    return model


def _served_by(resp: Any) -> tuple[str | None, str | None, str | None, str | None, str | None]:
    """The serving instance and model, attempt count, fallback and deployment-paid flags a response's headers carry."""
    headers = resp.headers
    return (
        headers.get(PROVIDER_HEADER),
        headers.get(MODEL_HEADER),
        headers.get(ATTEMPT_COUNT_HEADER),
        headers.get(FALLBACK_HEADER),
        headers.get(DEPLOYMENT_PAID_HEADER),
    )


def _usage_rows(client: TestClient) -> list[dict[str, Any]]:
    resp = client.get(f"{API_ROOT}/usage", headers=HEADERS)
    assert resp.status_code == 200, resp.text
    payload: Any = resp.json()
    rows: list[dict[str, Any]] = payload["data"] if isinstance(payload, dict) and "data" in payload else payload
    return rows


@pytest.fixture
def eligibility_client(routing_config: GatewayConfig) -> Generator[TestClient]:
    routing_config.bootstrap_api_key = False
    routing_config.provider_max_retries = 0
    targets = {"edge": "http://edge.internal/v1", "cloud": "https://cloud.example/v1"}
    for instance, base in targets.items():
        routing_config.providers[instance] = {
            "provider_type": "openai-compatible",
            "api_base": base,
            "routing_locality": "local" if instance == "edge" else "cloud",
        }
        # Operations are served unless declared otherwise, so these narrow both
        # targets to non-streamed Chat Completions.
        routing_config.model_capabilities[f"{instance}:chat-model"] = ModelCapabilityConfig.model_validate(
            {
                "operations": {
                    "chat": {"streaming": False},
                    "messages": {"enabled": False},
                    "responses": {"enabled": False},
                }
            }
        )
    for name, localities in (("edge-only", ["local"]), ("edge-first", ["local", "cloud"])):
        routing_config.routing.policies[name] = PolicySpec.model_validate(
            {
                "select": [{"default": "edge:chat-model"}],
                "on_failure": ["cloud:chat-model"],
                "eligibility": {"allowed_localities": localities},
            }
        )
    yield from build_test_client(routing_config)


@pytest.mark.parametrize(
    ("policy", "key_allowlist", "timeout", "expected_hosts", "expected_status"),
    [
        ("edge-first", None, False, ["edge.internal", "cloud.example"], 200),
        ("edge-first", None, True, ["edge.internal", "cloud.example"], 200),
        ("edge-only", None, True, ["edge.internal"], 504),
        ("edge-first", ["edge:chat-model"], True, ["edge.internal"], 504),
    ],
)
def test_failover_uses_only_eligible_deployments_through_the_provider_sdk(
    eligibility_client: TestClient,
    policy: str,
    key_allowlist: list[str] | None,
    timeout: bool,
    expected_hosts: list[str],
    expected_status: int,
) -> None:
    _create_user(eligibility_client)
    key = eligibility_client.post(
        f"{API_ROOT}/keys", json={"user_id": "test-user", "allowed_models": key_allowlist}, headers=HEADERS
    )
    assert key.status_code == 200, key.text
    sent: list[httpx2.Request] = []

    def upstream(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        if request.url.host == "edge.internal":
            if timeout:
                raise httpx2.ReadTimeout("test timeout", request=request)
            return httpx2.Response(503, json={"error": {"message": "unavailable"}})
        return httpx2.Response(200, json=_completion("chat-model").model_dump())

    async def call_with_mock_transport(**kwargs: Any) -> Any:
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(upstream)) as upstream_client:
            assert "routing_locality" not in kwargs
            kwargs["client_args"] = {**(kwargs.get("client_args") or {}), "http_client": upstream_client}
            return await acompletion(**kwargs)

    with patch("gateway.api.routes.chat.acompletion", new=call_with_mock_transport):
        response = eligibility_client.post(
            f"{API_ROOT}/chat/completions",
            headers={API_KEY_HEADER: f"Bearer {key.json()['key']}", "Otari-Router": "off"},
            json={
                "model": policy,
                "messages": [{"role": "user", "content": "hi"}],
                "api_base": "https://caller.example/v1",
            },
        )
    assert [request.url.host for request in sent] == expected_hosts
    assert all(request.url.path == "/v1/chat/completions" for request in sent)
    assert response.status_code == expected_status, response.text
    if expected_status == 200:
        assert response.json()["model"] == policy
        assert _served_by(response) == ("cloud", "chat-model", "2", "true", "false")


def test_eligibility_is_evaluated_for_the_actual_operation(eligibility_client: TestClient) -> None:
    _create_user(eligibility_client)
    with patch("gateway.api.routes.chat.acompletion", new_callable=AsyncMock) as upstream:
        response = _chat(eligibility_client, "edge-first", stream=True)
    assert response.status_code == 403, response.text
    upstream.assert_not_awaited()
    assert "chat-model" not in response.text

    for endpoint, body, upstream_method in (
        (
            "messages",
            {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 16,
                "metadata": {"user_id": "test-user"},
            },
            "amessages",
        ),
        ("responses", {"input": "hi", "user": "test-user"}, "aresponses"),
    ):
        with patch(f"gateway.api.routes.{endpoint}.{upstream_method}", new_callable=AsyncMock) as upstream:
            response = eligibility_client.post(
                f"{API_ROOT}/{endpoint}", headers=HEADERS, json={"model": "edge-first", **body}
            )
        assert response.status_code == 403, response.text
        upstream.assert_not_awaited()

    with patch("gateway.api.routes.embeddings.aembedding", new_callable=AsyncMock) as embeddings:
        response = eligibility_client.post(
            f"{API_ROOT}/embeddings", headers=HEADERS, json={"model": "edge-first", "input": "hi", "user": "test-user"}
        )
    assert response.status_code == 400, response.text
    embeddings.assert_not_awaited()


def test_stored_eligibility_is_returned_and_explained(eligibility_client: TestClient) -> None:
    spec = {
        "select": [{"default": "edge:chat-model"}],
        "on_failure": ["cloud:chat-model"],
        "eligibility": {"allowed_localities": ["local"]},
    }
    created = eligibility_client.post(
        f"{API_ROOT}/routing/policies", json={"name": "stored-edge", "spec": spec}, headers=HEADERS
    )
    assert created.status_code == 200, created.text
    assert created.json()["is_dynamic"]
    assert created.json()["spec"]["eligibility"]["allowed_localities"] == ["local"]

    explained = eligibility_client.post(
        f"{API_ROOT}/routing/policies/explain", json={"name": "stored-edge"}, headers=HEADERS
    )
    assert explained.status_code == 200, explained.text
    body = explained.json()
    assert [candidate["instance"] for candidate in body["candidates"]] == ["edge"]
    assert [(item["selector"], item["reason"]) for item in body["dropped"]] == [
        ("cloud:chat-model", "locality_not_allowed")
    ]


# ---------------------------------------------------------------------------
# The happy path, and the alias-equivalence invariant
# ---------------------------------------------------------------------------


def test_policy_routes_to_its_default_target(client: TestClient) -> None:
    _create_user(client)
    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion("gpt-5-mini"))) as mock:
        resp = _chat(client, "fast")

    assert resp.status_code == 200, resp.text
    # The body names the policy, and only the headers name the model behind it.
    assert resp.json()["model"] == "fast"
    assert _awaited_model(mock) == "openai:gpt-5-mini"
    assert _served_by(resp) == ("openai", "gpt-5-mini", "1", "false", "false")
    # Billing keys on the resolved target.
    rows = _usage_rows(client)
    assert len(rows) == 1
    assert rows[0]["model"] == "gpt-5-mini"
    assert rows[0]["provider"] == "openai"


def test_single_candidate_policy_matches_naming_the_model_directly(client: TestClient) -> None:
    """The compatibility claim, made testable: one candidate must behave exactly
    like the plain model, including the failure status.
    """
    _create_user(client)
    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(side_effect=_http_error(429))):
        via_policy = _chat(client, "solo")
    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(side_effect=_http_error(429))):
        direct = _chat(client, "openai:gpt-5-mini")

    assert via_policy.status_code == direct.status_code == 429


@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
@pytest.mark.parametrize(
    ("model", "header"), [("gpt-5-mini", "gpt-5-mini"), ("gpt-5-m\u00efni", None)], ids=["ascii", "non-ascii"]
)
def test_a_plain_model_names_the_instance_and_model_that_served_it(
    client: TestClient, stream: bool, model: str, header: str | None
) -> None:
    _create_user(client)

    async def provider(**kwargs: Any) -> Any:
        if not stream:
            return _completion("gpt-5-mini")

        async def chunks() -> Any:
            from any_llm.types.completion import ChatCompletionChunk, ChoiceDelta, ChunkChoice

            yield ChatCompletionChunk(
                id="c1",
                choices=[ChunkChoice(delta=ChoiceDelta(content="hi"), index=0, finish_reason="stop")],
                created=0,
                model="gpt-5-mini",
                object="chat.completion.chunk",
                usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

        return chunks()

    with patch("gateway.api.routes.chat.acompletion", new=provider):
        resp = _chat(client, f"openai:{model}", stream=stream)
        resp.read()

    assert resp.status_code == 200, resp.text
    # A name a header cannot carry is left out rather than failing a response the provider gave.
    assert _served_by(resp) == ("openai", header, "1", "false", "false")
    assert int(resp.headers[RESPONSE_DURATION_HEADER]) >= 0
    timing = _server_timing(resp)
    assert list(timing) == ["otari", "upstream", "total"]
    assert all(duration >= 0 for duration in timing.values())
    # The gateway's share and the provider's add up to the whole, to the rounding of each.
    assert abs(timing["otari"] + timing["upstream"] - timing["total"]) <= 0.2
    assert abs(timing["total"] - int(resp.headers[RESPONSE_DURATION_HEADER])) <= 0.5


def _server_timing(resp: Any) -> dict[str, float]:
    """Each ``Server-Timing`` metric's name and duration in milliseconds, in order."""
    metrics: dict[str, float] = {}
    for entry in resp.headers[SERVER_TIMING_HEADER].split(","):
        name, *params = (part.strip() for part in entry.split(";"))
        metrics[name] = next(float(param.removeprefix("dur=")) for param in params if param.startswith("dur="))
    return metrics


def test_a_failed_request_names_no_serving_instance(client: TestClient) -> None:
    _create_user(client)
    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(side_effect=_http_error(503))):
        resp = _chat(client, "fast")

    assert resp.status_code == 502
    assert _served_by(resp) == (None, None, None, None, None)
    assert RESPONSE_DURATION_HEADER not in resp.headers
    assert SERVER_TIMING_HEADER not in resp.headers


# ---------------------------------------------------------------------------
# Failover
# ---------------------------------------------------------------------------


def test_failover_serves_the_next_candidate_and_bills_it_once(client: TestClient) -> None:
    _create_user(client)
    calls: list[str] = []

    async def flaky(**kwargs: Any) -> ChatCompletion:
        calls.append(kwargs["model"])
        if kwargs["model"] == "openai:gpt-5-mini":
            await asyncio.sleep(0.05)
            raise _http_error(503)
        return _completion("claude-haiku-4-5")

    with patch("gateway.api.routes.chat.acompletion", new=flaky):
        resp = _chat(client, "fast")

    assert resp.status_code == 200, resp.text
    assert calls == ["openai:gpt-5-mini", "anthropic:claude-haiku-4-5"]
    # The candidate that failed spent provider time, not Otari's.
    assert _server_timing(resp)["upstream"] >= 50
    # Relabeled to the policy, so a fallover is invisible to the caller's code.
    assert resp.json()["model"] == "fast"
    # ...but not to a caller reading the headers, which name what served it.
    assert _served_by(resp) == ("anthropic", "claude-haiku-4-5", "2", "true", "false")

    # Two rows: the attempt that served, plus the failure the policy absorbed.
    rows = _usage_rows(client)
    served = [r for r in rows if r["status"] == "success"]
    absorbed = [r for r in rows if r["status"] == "absorbed"]
    assert len(served) == 1
    assert len(absorbed) == 1

    # The serving row is billed, and keyed on the model that actually served.
    assert served[0]["model"] == "claude-haiku-4-5"
    assert served[0]["provider"] == "anthropic"
    assert served[0]["attempt_position"] == 2
    assert served[0]["attempt_count"] == 2
    assert served[0]["policy_name"] == "fast"
    assert served[0]["selection_reason"] == "on_failure"

    # The absorbed row records what was tried first and why it went, and is
    # deliberately not an error: the request was served.
    assert absorbed[0]["model"] == "gpt-5-mini"
    assert absorbed[0]["attempt_position"] == 1
    assert absorbed[0]["counts_toward_budget"] is False

    # Both belong to one request, which is what makes the history reconstructable.
    assert served[0]["request_group_id"] == absorbed[0]["request_group_id"]
    assert served[0]["request_group_id"] is not None
    # Every attempt keeps the name the caller sent, the policy, beside what it ran.
    assert served[0]["requested_model"] == "fast"
    assert absorbed[0]["requested_model"] == "fast"
    # The serving row names the policy's first target, and another model's tokens are never priced at it.
    plan = served[0]["routing_plan"]
    assert plan["first_choice"] == "openai:gpt-5-mini"
    assert plan["same_model"] is False
    assert [item["selector"] for item in plan["attempts"]] == ["openai:gpt-5-mini", "anthropic:claude-haiku-4-5"]
    # Neither model has a price on file here, so no rate is recorded rather than a zero.
    assert [item.get("rates") for item in plan["attempts"]] == [None, None]
    assert served[0]["routing_move"] == "fallback"
    assert served[0]["first_choice_cost"] is None
    assert absorbed[0]["routing_plan"] is None


@pytest.mark.parametrize("stream", [False, True], ids=["unstreamed", "streamed"])
def test_an_unpriced_first_candidate_is_skipped_for_a_priced_fallback(
    routing_config: GatewayConfig, stream: bool
) -> None:
    config = routing_config.model_copy(update={"require_pricing": True, "default_pricing": False})
    calls: list[str] = []

    async def serve(**kwargs: Any) -> Any:
        calls.append(kwargs["model"])
        if not kwargs.get("stream"):
            return _completion("claude-haiku-4-5")

        async def chunks() -> Any:
            from any_llm.types.completion import ChatCompletionChunk, ChoiceDelta, ChunkChoice

            yield ChatCompletionChunk(
                id="c1",
                choices=[ChunkChoice(delta=ChoiceDelta(content="hi"), index=0, finish_reason="stop")],
                created=0,
                model="claude-haiku-4-5",
                object="chat.completion.chunk",
                usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

        return chunks()

    for client in build_test_client(config):
        _create_user(client)
        priced = client.post(
            f"{API_ROOT}/pricing",
            json={
                "model_key": "anthropic:claude-haiku-4-5",
                "input_price_per_million": 1.0,
                "output_price_per_million": 2.0,
            },
            headers=HEADERS,
        )
        assert priced.status_code == 200, priced.text
        with patch("gateway.api.routes.chat.acompletion", new=serve):
            resp = _chat(client, "fast", stream=stream)
            resp.read()

        assert resp.status_code == 200, resp.text
        assert calls == ["anthropic:claude-haiku-4-5"]
        assert _served_by(resp) == ("anthropic", "claude-haiku-4-5", "1", "true", "false")
        served = [r for r in _usage_rows(client) if r["status"] == "success"]
        assert [(r["model"], r["cost"] is not None) for r in served] == [("claude-haiku-4-5", True)]


def test_a_policy_none_of_whose_candidates_is_priced_is_refused(routing_config: GatewayConfig) -> None:
    config = routing_config.model_copy(update={"require_pricing": True, "default_pricing": False})
    serve = AsyncMock(return_value=_completion("claude-haiku-4-5"))

    for client in build_test_client(config):
        _create_user(client)
        with patch("gateway.api.routes.chat.acompletion", new=serve):
            resp = _chat(client, "fast")

        assert resp.status_code == 402, resp.text
        assert resp.headers[ERROR_CODE_HEADER] == PRICING_REQUIRED
        serve.assert_not_called()


def test_an_unpriced_head_is_held_at_the_priced_fallbacks_rate(routing_config: GatewayConfig) -> None:
    """A user who cannot afford the fallback is refused at admission, not mid-failover."""
    config = routing_config.model_copy(update={"require_pricing": True, "default_pricing": False})
    serve = AsyncMock(return_value=_completion("claude-haiku-4-5"))

    for client in build_test_client(config):
        budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 0.000001}, headers=HEADERS)
        assert budget.status_code == 200, budget.text
        _create_user(client, budget_id=budget.json()["budget_id"])
        priced = client.post(
            f"{API_ROOT}/pricing",
            json={
                "model_key": "anthropic:claude-haiku-4-5",
                "input_price_per_million": 1000.0,
                "output_price_per_million": 1000.0,
            },
            headers=HEADERS,
        )
        assert priced.status_code == 200, priced.text
        with patch("gateway.api.routes.chat.acompletion", new=serve):
            resp = _chat(client, "fast")

        assert resp.status_code == 403, resp.text
        assert resp.headers[ERROR_CODE_HEADER] == BUDGET_EXCEEDED
        assert "failing over" not in resp.json()["detail"]
        serve.assert_not_called()


def test_an_unpriced_heads_full_provider_cap_does_not_refuse_its_fallback(routing_config: GatewayConfig) -> None:
    """The head is never sent the request, so only the fallback's provider's ceilings hold it."""
    config = routing_config.model_copy(update={"require_pricing": True, "default_pricing": False})
    serve = AsyncMock(return_value=_completion("claude-haiku-4-5"))

    for client in build_test_client(config):
        _create_user(client)
        priced = client.post(
            f"{API_ROOT}/pricing",
            json={
                "model_key": "anthropic:claude-haiku-4-5",
                "input_price_per_million": 1.0,
                "output_price_per_million": 5.0,
            },
            headers=HEADERS,
        )
        assert priced.status_code == 200, priced.text
        capped = client.post(
            f"{API_ROOT}/scoped-budgets",
            json={
                "scope_type": "workspace",
                "scope_id": _a_workspace_id(client, HEADERS),
                "provider_key_id": "openai",
                "budget_id": _a_budget_id(client, HEADERS, max_budget=0.000001),
            },
            headers=HEADERS,
        )
        assert capped.status_code == 200, capped.text
        with patch("gateway.api.routes.chat.acompletion", new=serve):
            resp = _chat(client, "fast")

        assert resp.status_code == 200, resp.text
        assert _awaited_model(serve) == "anthropic:claude-haiku-4-5"


@pytest.mark.parametrize(
    ("failure", "abandon_failure"),
    [
        (RuntimeError("lost"), None),
        (OperationalError("SELECT", {}, Exception("connection lost")), None),
        (asyncio.CancelledError(), None),
        (asyncio.CancelledError(), asyncio.CancelledError()),
    ],
    ids=["error", "db", "cancelled", "cancelled during the rollback"],
)
def test_a_failed_lookup_of_the_later_candidates_prices_releases_the_hold(
    routing_config: GatewayConfig, failure: BaseException, abandon_failure: BaseException | None
) -> None:
    config = routing_config.model_copy(update={"require_pricing": True, "default_pricing": False})
    refund = AsyncMock()
    abandon = AsyncMock(side_effect=abandon_failure)
    # The test client hands the server's cancellation back as concurrent.futures' own.
    raised = (
        (asyncio.CancelledError, concurrent.futures.CancelledError)
        if isinstance(failure, asyncio.CancelledError)
        else type(failure)
    )

    for client in build_test_client(config):
        _create_user(client)
        with (
            patch("gateway.api.routes._pipeline._first_priced_later_candidate", side_effect=failure),
            patch("gateway.api.routes._pipeline.refund_reservation", new=refund),
            patch("gateway.core.unit_of_work.UnitOfWork.abandon", new=abandon),
            pytest.raises(raised),
        ):
            _chat(client, "fast")

    refund.assert_awaited_once()
    # A failed or interrupted statement leaves the session unusable, so it is rolled back before the release.
    assert abandon.await_count == (0 if isinstance(failure, RuntimeError) else 1)


def test_a_local_adapter_fault_still_fails_over(client: TestClient) -> None:
    """A fault no retry of the same candidate fixes can still be one the next candidate does not have."""
    _create_user(client)
    calls: list[str] = []

    async def broken_adapter(**kwargs: Any) -> ChatCompletion:
        calls.append(kwargs["model"])
        if kwargs["model"] == "openai:gpt-5-mini":
            raise KeyError("content")
        return _completion("claude-haiku-4-5")

    with patch("gateway.api.routes.chat.acompletion", new=broken_adapter):
        resp = _chat(client, "fast")

    assert resp.status_code == 200, resp.text
    assert calls == ["openai:gpt-5-mini", "anthropic:claude-haiku-4-5"]
    assert "x-should-retry" not in resp.headers


def _empty_completion(model: str) -> ChatCompletion:
    """A 200 from the provider with nothing in it: no choices, usage still reported."""
    return ChatCompletion(
        id="cmpl-empty",
        choices=[],
        created=0,
        model=model,
        object="chat.completion",
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=0, total_tokens=10),
    )


def test_an_empty_completion_is_a_provider_error(client: TestClient) -> None:
    _create_user(client)
    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_empty_completion("gpt-5-mini"))):
        resp = _chat(client, "openai:gpt-5-mini")

    assert resp.status_code == 502, resp.text
    assert resp.headers[ERROR_CODE_HEADER] == PROVIDER_ERROR
    assert resp.json()["code"] == PROVIDER_ERROR
    assert resp.json()["detail"] == "The provider returned a completion with no choices"
    rows = _usage_rows(client)
    assert len(rows) == 1
    assert rows[0]["status"] == "error"
    assert rows[0]["status_code"] == 502
    assert rows[0]["error_message"] == "The provider returned a completion with no choices"


def test_an_empty_completion_fails_over_to_the_next_candidate(client: TestClient) -> None:
    _create_user(client)
    calls: list[str] = []

    async def empty_then_served(**kwargs: Any) -> ChatCompletion:
        calls.append(kwargs["model"])
        if kwargs["model"] == "openai:gpt-5-mini":
            return _empty_completion("gpt-5-mini")
        return _completion("claude-haiku-4-5")

    with patch("gateway.api.routes.chat.acompletion", new=empty_then_served):
        resp = _chat(client, "fast")

    assert resp.status_code == 200, resp.text
    assert calls == ["openai:gpt-5-mini", "anthropic:claude-haiku-4-5"]
    assert resp.json()["choices"][0]["message"]["content"] == "hello"
    assert _served_by(resp) == ("anthropic", "claude-haiku-4-5", "2", "true", "false")
    rows = _usage_rows(client)
    absorbed = [r for r in rows if r["status"] == "absorbed"]
    assert [r["model"] for r in absorbed] == ["gpt-5-mini"]
    assert absorbed[0]["error_message"] == "The provider returned a completion with no choices"
    assert [r["model"] for r in rows if r["status"] == "success"] == ["claude-haiku-4-5"]


@pytest.mark.parametrize("stream", [False, True], ids=["unstreamed", "streamed"])
def test_all_candidates_failing_is_a_generic_502(client: TestClient, stream: bool) -> None:
    """A multi-candidate fallthrough must not attribute one provider's status to
    the whole plan, though its headers name the last candidate's own failure.
    """
    _create_user(client)
    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(side_effect=_http_error(503))):
        resp = _chat(client, "fast", stream=stream)

    assert resp.status_code == 502
    assert resp.headers[ERROR_PROVIDER_HEADER] == "anthropic"
    assert resp.headers[ERROR_STATUS_HEADER] == "503"
    assert resp.headers[ERROR_TAG_HEADER] == "http_error"
    assert resp.headers[ERROR_RETRYABLE_HEADER] == "true"


def test_a_provider_400_burns_the_chain(client: TestClient) -> None:
    """Provider failures fall through before a response is committed.

    Every candidate rejected the request alike, so the caller gets that rejection.
    """
    _create_user(client)
    calls: list[str] = []

    async def bad_request(**kwargs: Any) -> ChatCompletion:
        calls.append(kwargs["model"])
        raise _http_error(400)

    with patch("gateway.api.routes.chat.acompletion", new=bad_request):
        resp = _chat(client, "fast")

    assert resp.status_code == 400
    assert calls == ["openai:gpt-5-mini", "anthropic:claude-haiku-4-5"]
    # A provider's 4xx keeps its fixed answer.
    assert ERROR_PROVIDER_HEADER not in resp.headers


def test_an_auth_failure_burns_the_chain(client: TestClient) -> None:
    """A provider authentication failure also advances the policy."""
    _create_user(client)
    calls: list[str] = []

    async def unauthorized(**kwargs: Any) -> ChatCompletion:
        calls.append(kwargs["model"])
        raise _http_error(401)

    with patch("gateway.api.routes.chat.acompletion", new=unauthorized):
        resp = _chat(client, "fast")
    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(side_effect=_http_error(401))):
        direct = _chat(client, "openai:gpt-5-mini")

    assert calls == ["openai:gpt-5-mini", "anthropic:claude-haiku-4-5"]
    # The gateway's credentials are at fault, so neither answer is a retryable 5xx.
    assert resp.status_code == 424
    assert direct.status_code == 424


def test_a_request_whose_size_did_not_grow_takes_no_top_up(client: TestClient) -> None:
    """A top-up costs a lookup and a ledger write, so a request whose normalization added nothing skips it."""
    _create_user(client)
    with (
        patch("gateway.api.routes._pipeline.increase_reservation", new=AsyncMock()) as top_up,
        patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion("gpt-5-mini"))),
    ):
        resp = _chat(client, "openai:gpt-5-mini")

    assert resp.status_code == 200, resp.text
    top_up.assert_not_awaited()


def test_streaming_fails_over_before_any_bytes_are_flushed(client: TestClient) -> None:
    _create_user(client)
    calls: list[str] = []

    async def flaky_stream(**kwargs: Any) -> Any:
        calls.append(kwargs["model"])
        if kwargs["model"] == "openai:gpt-5-mini":
            raise _http_error(503)

        async def chunks() -> Any:
            from any_llm.types.completion import ChatCompletionChunk, ChoiceDelta, ChunkChoice

            yield ChatCompletionChunk(
                id="c1",
                choices=[ChunkChoice(delta=ChoiceDelta(content="hi"), index=0, finish_reason="stop")],
                created=0,
                model="claude-haiku-4-5",
                object="chat.completion.chunk",
                usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

        return chunks()

    with patch("gateway.api.routes.chat.acompletion", new=flaky_stream):
        resp = _chat(client, "fast", stream=True)
        body = resp.text

    assert resp.status_code == 200
    assert calls == ["openai:gpt-5-mini", "anthropic:claude-haiku-4-5"]
    # The walk runs before the stream opens, so the headers already know who serves it.
    assert _served_by(resp) == ("anthropic", "claude-haiku-4-5", "2", "true", "false")
    # Chunks are relabeled to the policy name too.
    assert '"model":"fast"' in body.replace(" ", "")


def test_streaming_fails_over_when_the_stream_fails_on_its_first_read(client: TestClient) -> None:
    """A provider whose stream opens and then fails before any chunk has sent the client nothing either."""
    _create_user(client)
    calls: list[str] = []

    async def lazily_failing_stream(**kwargs: Any) -> Any:
        calls.append(kwargs["model"])
        failing = kwargs["model"] == "openai:gpt-5-mini"

        async def chunks() -> Any:
            from any_llm.types.completion import ChatCompletionChunk, ChoiceDelta, ChunkChoice

            if failing:
                raise _http_error(503)
            yield ChatCompletionChunk(
                id="c1",
                choices=[ChunkChoice(delta=ChoiceDelta(content="hi"), index=0, finish_reason="stop")],
                created=0,
                model="claude-haiku-4-5",
                object="chat.completion.chunk",
                usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

        return chunks()

    with patch("gateway.api.routes.chat.acompletion", new=lazily_failing_stream):
        resp = _chat(client, "fast", stream=True)
        body = resp.text

    assert resp.status_code == 200
    assert calls == ["openai:gpt-5-mini", "anthropic:claude-haiku-4-5"]
    assert _served_by(resp) == ("anthropic", "claude-haiku-4-5", "2", "true", "false")
    assert '"error"' not in body


# ---------------------------------------------------------------------------
# Model access: a policy must not become a way around an allow-list
# ---------------------------------------------------------------------------


def test_a_policy_cannot_route_to_a_model_the_key_may_not_use(client: TestClient) -> None:
    """The chain is filtered by the caller's allow-list at compile time, so a
    fallover can never reach a forbidden model.
    """
    _create_user(client)
    key_resp = client.post(
        f"{API_ROOT}/keys",
        json={"user_id": "test-user", "allowed_models": ["openai:gpt-5-mini"]},
        headers=HEADERS,
    )
    assert key_resp.status_code == 200, key_resp.text
    scoped = {API_KEY_HEADER: f"Bearer {key_resp.json()['key']}"}

    calls: list[str] = []

    async def flaky(**kwargs: Any) -> ChatCompletion:
        calls.append(kwargs["model"])
        raise _http_error(503)

    with patch("gateway.api.routes.chat.acompletion", new=flaky):
        resp = client.post(
            f"{API_ROOT}/chat/completions",
            json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            headers=scoped,
        )

    # The anthropic candidate was dropped before dispatch, so only the permitted
    # one was tried. That is the security-relevant assertion: a chain must never
    # reach a model the key may not use.
    assert calls == ["openai:gpt-5-mini"]
    # And with one candidate left, the answer matches naming that model directly.
    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(side_effect=_http_error(503))):
        direct = client.post(
            f"{API_ROOT}/chat/completions",
            json={"model": "openai:gpt-5-mini", "messages": [{"role": "user", "content": "hi"}]},
            headers=scoped,
        )
    assert resp.status_code == direct.status_code


def test_a_policy_with_no_permitted_candidate_is_refused_without_naming_its_targets(
    client: TestClient,
) -> None:
    _create_user(client)
    key_resp = client.post(
        f"{API_ROOT}/keys",
        json={"user_id": "test-user", "allowed_models": ["openai:some-other-model"]},
        headers=HEADERS,
    )
    assert key_resp.status_code == 200, key_resp.text
    scoped = {API_KEY_HEADER: f"Bearer {key_resp.json()['key']}"}

    resp = client.post(
        f"{API_ROOT}/chat/completions",
        json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
        headers=scoped,
    )

    assert resp.status_code == 403
    detail = resp.json()["detail"]
    assert "fast" in detail
    # A policy exists partly to keep its targets off the wire, so the caller-facing
    # message must not enumerate them even while refusing.
    assert "gpt-5-mini" not in detail
    assert "claude-haiku" not in detail


# ---------------------------------------------------------------------------
# Budget-conditional selection
# ---------------------------------------------------------------------------


def test_tier_down_fires_once_the_budget_threshold_is_crossed(
    client: TestClient, routing_config: GatewayConfig
) -> None:
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 1.0}, headers=HEADERS)
    assert budget.status_code == 200, budget.text
    budget_id = budget.json()["budget_id"]
    _create_user(client, budget_id=budget_id)

    # Under the threshold: the default candidate serves.
    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion("gpt-5-mini"))) as mock:
        assert _chat(client, "thrifty").status_code == 200
    assert _awaited_model(mock) == "openai:gpt-5-mini"

    # Push committed spend past 80% of the cap. There is no API to set spend
    # (correctly, it is an accounting field), so this writes it directly.
    engine = create_engine(routing_config.database_url, pool_pre_ping=True)
    with engine.connect() as conn:
        conn.execute(text("UPDATE users SET spend = 0.9 WHERE user_id = 'test-user'"))
        conn.commit()
    engine.dispose()
    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion("gpt-5-nano"))) as mock:
        assert _chat(client, "thrifty").status_code == 200
    assert _awaited_model(mock) == "openai:gpt-5-nano"


def test_a_user_without_a_budget_uses_the_default_candidate(client: TestClient) -> None:
    """An undefined percentage must never match, and must never raise: "no budget
    configured" cannot become a 500 on every request through the policy.
    """
    _create_user(client)
    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion("gpt-5-mini"))) as mock:
        resp = _chat(client, "thrifty")

    assert resp.status_code == 200
    assert _awaited_model(mock) == "openai:gpt-5-mini"


def _key(
    client: TestClient, *, exclude_from_budget: bool = False, **user: Any
) -> tuple[dict[str, Any], dict[str, str]]:
    """Create test-user and a key for it, returning the key's body and the headers that authenticate with it."""
    _create_user(client, **user)
    key = client.post(
        f"{API_ROOT}/keys", json={"user_id": "test-user", "exclude_from_budget": exclude_from_budget}, headers=HEADERS
    )
    assert key.status_code == 200, key.text
    return key.json(), {API_KEY_HEADER: f"Bearer {key.json()['key']}"}


def _ceiling(
    client: TestClient, scope_type: str, scope_id: str, *, max_budget: float = 1.0, provider_key_id: str | None = None
) -> str:
    ceiling = client.post(
        f"{API_ROOT}/scoped-budgets",
        json={
            "scope_type": scope_type,
            "scope_id": scope_id,
            "budget_id": _a_budget_id(client, HEADERS, max_budget=max_budget),
            "provider_key_id": provider_key_id,
        },
        headers=HEADERS,
    )
    assert ceiling.status_code == 200, ceiling.text
    return str(ceiling.json()["id"])


def _key_with_ceiling(
    client: TestClient, *, provider_key_id: str | None = None, exclude_from_budget: bool = False
) -> tuple[str, dict[str, str]]:
    """A key with a $1 ceiling of its own and no per-user budget, the shape a hosted organization gets."""
    key, headers = _key(client, exclude_from_budget=exclude_from_budget)
    return _ceiling(client, "api_token", key["id"], provider_key_id=provider_key_id), headers


def _chat_with_key(client: TestClient, headers: dict[str, str], model: str) -> Any:
    return client.post(
        f"{API_ROOT}/chat/completions",
        json={"model": model, "messages": [{"role": "user", "content": "hi"}]},
        headers=headers,
    )


def _execute(config: GatewayConfig, sql: str, **params: Any) -> Any:
    engine = create_engine(config.database_url, pool_pre_ping=True)
    with engine.connect() as conn:
        result = conn.execute(text(sql), params)
        value = result.scalar() if result.returns_rows else None
        conn.commit()
    engine.dispose()
    return value


def _set_ceiling_spend(
    config: GatewayConfig, ceiling_id: str, spend: float, *, reserved: float = 0.0, period_end: datetime | None = None
) -> None:
    _execute(
        config,
        "UPDATE scoped_budgets SET current_spend = :spend, reserved_spend = :reserved, period_end = :period_end "
        "WHERE id = :id",
        spend=spend,
        reserved=reserved,
        period_end=period_end,
        id=ceiling_id,
    )


def _set_user_spend(config: GatewayConfig, spend: float) -> None:
    _execute(config, "UPDATE users SET spend = :spend WHERE user_id = 'test-user'", spend=spend)


def _served_model(client: TestClient, headers: dict[str, str], policy: str) -> str:
    """Send one completion at a policy and return the candidate it was served by."""
    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion("any"))) as mock:
        resp = _chat_with_key(client, headers, policy)
    assert resp.status_code == 200, resp.text
    return _awaited_model(mock)


def test_tier_down_reads_the_spend_ceiling_on_the_calling_key(
    client: TestClient, routing_config: GatewayConfig
) -> None:
    ceiling_id, headers = _key_with_ceiling(client)

    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion("gpt-5-mini"))) as mock:
        assert _chat_with_key(client, headers, "thrifty").status_code == 200
    assert _awaited_model(mock) == "openai:gpt-5-mini"

    _set_ceiling_spend(routing_config, ceiling_id, 0.9)
    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion("gpt-5-nano"))) as mock:
        assert _chat_with_key(client, headers, "thrifty").status_code == 200
    assert _awaited_model(mock) == "openai:gpt-5-nano"


def test_a_provider_narrowed_ceiling_does_not_drive_tier_down(
    client: TestClient, routing_config: GatewayConfig
) -> None:
    """Which provider the request reaches is what the policy decides, so a ceiling on one provider is not read."""
    ceiling_id, headers = _key_with_ceiling(client, provider_key_id="openai")
    _set_ceiling_spend(routing_config, ceiling_id, 0.9)

    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion("gpt-5-mini"))) as mock:
        assert _chat_with_key(client, headers, "thrifty").status_code == 200
    assert _awaited_model(mock) == "openai:gpt-5-mini"


def test_a_budget_exempt_key_is_not_tiered_down_by_its_ceiling(
    client: TestClient, routing_config: GatewayConfig
) -> None:
    """No budget gates an exempt key, so none of them moves it off the default either."""
    ceiling_id, headers = _key_with_ceiling(client, exclude_from_budget=True)
    _set_ceiling_spend(routing_config, ceiling_id, 0.9)

    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion("gpt-5-mini"))) as mock:
        assert _chat_with_key(client, headers, "thrifty").status_code == 200
    assert _awaited_model(mock) == "openai:gpt-5-mini"


def test_a_disabled_budget_strategy_is_not_tiered_down(routing_config: GatewayConfig) -> None:
    """With enforcement off no budget gates a request, so none of them moves it off the default either."""
    for client in build_test_client(routing_config.model_copy(update={"budget_strategy": "disabled"})):
        ceiling_id, headers = _key_with_ceiling(client)
        _set_ceiling_spend(routing_config, ceiling_id, 0.9)

        assert _served_model(client, headers, "thrifty") == "openai:gpt-5-mini"


@pytest.mark.parametrize("scope_type", ["workspace", "organization"])
def test_tier_down_reads_a_ceiling_on_the_key_s_workspace_and_organization(
    client: TestClient, routing_config: GatewayConfig, scope_type: str
) -> None:
    _, headers = _key(client)
    # The key was made without naming a workspace, so it bills to the default one.
    scope_id = _a_workspace_id(client, HEADERS)
    if scope_type == "organization":
        scope_id = str(_execute(routing_config, "SELECT organization_id FROM workspace WHERE id = :id", id=scope_id))
    ceiling_id = _ceiling(client, scope_type, scope_id)
    assert _served_model(client, headers, "thrifty") == "openai:gpt-5-mini"

    _set_ceiling_spend(routing_config, ceiling_id, 0.9)
    assert _served_model(client, headers, "thrifty") == "openai:gpt-5-nano"


@pytest.mark.parametrize(("spend", "reserved", "served"), [(0.9, 0.0, "gpt-5-mini"), (0.0, 0.9, "gpt-5-nano")])
def test_a_ceiling_whose_window_ended_is_read_as_rolled(
    client: TestClient, routing_config: GatewayConfig, spend: float, reserved: float, served: str
) -> None:
    """The reservation rolls an ended window before it holds, zeroing recorded spend and keeping the holds."""
    ceiling_id, headers = _key_with_ceiling(client)
    _set_ceiling_spend(
        routing_config, ceiling_id, spend, reserved=reserved, period_end=datetime.now(UTC) - timedelta(hours=1)
    )

    assert _served_model(client, headers, "thrifty") == f"openai:{served}"


@pytest.mark.parametrize(("user_spend", "ceiling_spend"), [(8.5, 0.5), (5.0, 0.85)])
def test_the_highest_percentage_of_the_budgets_gating_a_request_is_read(
    client: TestClient, routing_config: GatewayConfig, user_spend: float, ceiling_spend: float
) -> None:
    """A $10 user budget beside a $1 key ceiling: whichever is past 80% tiers the request down."""
    key, headers = _key(client, budget_id=_a_budget_id(client, HEADERS, max_budget=10.0))
    ceiling_id = _ceiling(client, "api_token", key["id"])
    _set_user_spend(routing_config, user_spend)
    _set_ceiling_spend(routing_config, ceiling_id, ceiling_spend)

    assert _served_model(client, headers, "thrifty") == "openai:gpt-5-nano"


@pytest.mark.parametrize(("user_spend", "ceiling_spend"), [(9.5, 50.0), (5.0, 99.5)])
def test_the_least_headroom_of_the_budgets_gating_a_request_is_read(
    client: TestClient, routing_config: GatewayConfig, user_spend: float, ceiling_spend: float
) -> None:
    """A $10 user budget beside a $100 key ceiling: whichever has under $1 left tiers the request down."""
    key, headers = _key(client, budget_id=_a_budget_id(client, HEADERS, max_budget=10.0))
    ceiling_id = _ceiling(client, "api_token", key["id"], max_budget=100.0)
    assert _served_model(client, headers, "headroom") == "openai:gpt-5-mini"

    _set_user_spend(routing_config, user_spend)
    _set_ceiling_spend(routing_config, ceiling_id, ceiling_spend)

    assert _served_model(client, headers, "headroom") == "openai:gpt-5-nano"


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------


def test_policies_are_listed_as_models(client: TestClient) -> None:
    resp = client.get(f"{API_ROOT}/models", headers=HEADERS)
    assert resp.status_code == 200
    ids = {model["id"] for model in resp.json()["data"]}
    assert {"fast", "solo", "thrifty"} <= ids


def test_a_policy_does_not_withhold_its_candidates_from_the_catalog(client: TestClient) -> None:
    """A policy is not an alias: it decides where traffic goes among models the
    caller may name directly, so listing it must not delete them.

    The regression this guards emptied the catalog: every selector of every policy
    was withheld, ``on_failure`` chains included, so one failover policy could hide
    most of a deployment's models. On the dashboard the row came back from the
    discovery endpoint with no price at all, which read as "this model is free".
    """
    for key in ("openai:gpt-5-mini", "openai:gpt-5-nano", "anthropic:claude-haiku-4-5"):
        priced = client.post(
            f"{API_ROOT}/pricing",
            json={"model_key": key, "input_price_per_million": 1.0, "output_price_per_million": 2.0},
            headers=HEADERS,
        )
        assert priced.status_code == 200, priced.text

    resp = client.get(f"{API_ROOT}/models", headers=HEADERS)
    assert resp.status_code == 200
    entries = {model["id"]: model for model in resp.json()["data"]}

    # The default target, a conditional target, and an on_failure candidate.
    assert {"openai/gpt-5-mini", "openai/gpt-5-nano", "anthropic/claude-haiku-4-5"} <= set(entries)
    assert entries["openai/gpt-5-mini"]["pricing"]["input_price_per_million"] == 1.0


def test_a_price_aimed_at_a_static_policy_names_its_target(client: TestClient) -> None:
    """Refused for the same reason an alias name is: billing keys on the resolved
    model, so the row would be written and never read.
    """
    resp = client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": "solo", "input_price_per_million": 1.0, "output_price_per_million": 2.0},
        headers=HEADERS,
    )
    assert resp.status_code == 400, resp.text
    detail = resp.json()["detail"]
    assert "routing policy" in detail
    assert "openai:gpt-5-mini" in detail


def test_a_price_aimed_at_a_dynamic_policy_names_every_candidate(client: TestClient) -> None:
    resp = client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": "thrifty", "input_price_per_million": 1.0, "output_price_per_million": 2.0},
        headers=HEADERS,
    )
    assert resp.status_code == 400, resp.text
    detail = resp.json()["detail"]
    assert "openai:gpt-5-nano" in detail
    assert "openai:gpt-5-mini" in detail


def test_a_price_aimed_at_a_stored_policy_is_refused_too(client: TestClient) -> None:
    """The cache the check reads is refreshed by the write, so a policy created a
    moment ago is already a name pricing must refuse.
    """
    created = client.post(
        f"{API_ROOT}/routing/policies",
        json={"name": "priceable", "spec": _spec("openai:gpt-5-mini")},
        headers=HEADERS,
    )
    assert created.status_code == 200, created.text

    resp = client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": "priceable", "input_price_per_million": 1.0, "output_price_per_million": 2.0},
        headers=HEADERS,
    )
    assert resp.status_code == 400, resp.text
    assert "routing policy" in resp.json()["detail"]


def test_a_price_aimed_at_a_user_scoped_policy_is_refused_without_naming_candidates(client: TestClient) -> None:
    """The refusal is scope-blind, but the explanation cannot be: nothing resolves this
    name globally, so the candidates are not knowable from here and the message says
    only what it can stand behind.
    """
    _create_user(client)
    created = client.post(
        f"{API_ROOT}/routing/policies",
        json={"name": "only-alice", "spec": _spec("openai:gpt-5-mini"), "user_id": "test-user"},
        headers=HEADERS,
    )
    assert created.status_code == 200, created.text

    resp = client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": "only-alice", "input_price_per_million": 1.0, "output_price_per_million": 2.0},
        headers=HEADERS,
    )
    assert resp.status_code == 400, resp.text
    detail = resp.json()["detail"]
    assert "routing policy" in detail
    assert "openai:gpt-5-mini" not in detail


# ---------------------------------------------------------------------------
# Reach on the other model-taking endpoints
# ---------------------------------------------------------------------------


def test_a_static_policy_resolves_on_a_non_completion_endpoint(client: TestClient) -> None:
    """ "An alias is a one-target policy" has to be true everywhere, not just on
    the completion routes, or the two concepts are not actually the same thing.
    """
    _create_user(client)
    embedding_response = CreateEmbeddingResponse(
        data=[Embedding(embedding=[0.1, 0.2], index=0, object="embedding")],
        model="gpt-5-mini",
        object="list",
        usage=Usage(prompt_tokens=5, total_tokens=5),
    )
    with patch(
        "gateway.api.routes.embeddings.aembedding", new_callable=AsyncMock, return_value=embedding_response
    ) as mock:
        resp = client.post(
            f"{API_ROOT}/embeddings",
            json={"model": "solo", "input": "hello", "user": "test-user"},
            headers=HEADERS,
        )

    assert resp.status_code == 200, resp.text
    # It resolved to the target and dispatched there, rather than being rejected
    # as an unknown model...
    assert mock.await_args is not None
    assert mock.await_args.kwargs["model"] == "gpt-5-mini"
    assert mock.await_args.kwargs["provider"] == "openai"
    # ...and the caller still sees the name they sent.
    assert resp.json()["model"] == "solo"


def test_a_dynamic_policy_is_not_a_model_name_outside_the_completion_routes(client: TestClient) -> None:
    """Its candidate depends on request state the synchronous resolution path
    cannot see, so there is no honest single target to hand back. Refusing beats
    silently serving the default and calling it the policy.
    """
    _create_user(client)
    resp = client.post(
        f"{API_ROOT}/embeddings",
        json={"model": "thrifty", "input": "hello", "user": "test-user"},
        headers=HEADERS,
    )

    assert resp.status_code == 400
    assert resp.json()["detail"] == (
        "'thrifty' is a routing policy that chooses its model per request, which only chat completions, "
        "messages and responses do. Send this endpoint a catalog model id, a 'provider:model' selector, "
        "or an alias."
    )


def test_a_dynamic_policy_is_refused_as_a_batch_model_with_its_own_reason(client: TestClient) -> None:
    _create_user(client)
    resp = client.post(
        f"{API_ROOT}/batches",
        json={
            "model": "thrifty",
            "user": "test-user",
            "requests": [{"custom_id": "req-1", "body": {"messages": [{"role": "user", "content": "hi"}]}}],
        },
        headers=HEADERS,
    )

    assert resp.status_code == 400
    assert resp.json()["detail"].startswith("'thrifty' is a routing policy that chooses its model per request")


# ---------------------------------------------------------------------------
# Stored policies: the management API the dashboard drives
# ---------------------------------------------------------------------------


def _spec(default: str, on_failure: list[str] | None = None, **extra: Any) -> dict[str, Any]:
    body: dict[str, Any] = {"select": [{"default": default}]}
    if on_failure:
        body["on_failure"] = on_failure
    body.update(extra)
    return body


@dataclass(frozen=True)
class _OtherTenant:
    """Another tenant's workspace, owned by a member of that organization."""

    workspace: str


def _a_second_organization(client: TestClient, db_session_factory: Callable[[], Session]) -> _OtherTenant:
    """Another tenant, provisioned through the API, with the deployment operator on its roster.

    Created through the API, because that is what makes the deployment operator
    a member of it, and a deployment-wide write is confined to the organization
    the caller acts in. Provisioning writes that membership as it is asked.
    """
    created = client.post(f"{API_ROOT}/organizations", json={"name": "Beta"}, headers=HEADERS)
    assert created.status_code == status.HTTP_201_CREATED, created.text
    session = db_session_factory()
    try:
        workspace = session.scalar(
            select(Workspace).where(col(Workspace.organization_id) == uuid.UUID(created.json()["id"]))
        )
        assert workspace is not None, "a new organization is provisioned with a workspace"
        return _OtherTenant(workspace=str(workspace.id))
    finally:
        session.close()


def test_an_operator_cannot_write_a_policy_into_another_organizations_workspace(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    """Every policy route is operator-only, and the operator acts in one organization.

    ``GET /routing/policies`` lists the caller's organization's rows and no
    other's, so naming a bare workspace id in a write must not reach past that:
    overwriting a name that workspace already serves would change which model its
    callers hit and what they are billed, and deleting or explaining there would
    be the same reach through the other two verbs.
    """
    # Provision the deployment's own tenancy first, or a foreign organization
    # present on the first tenancy request is refused outright.
    assert client.get(f"{API_ROOT}/organizations/me", headers=master_key_header).status_code == status.HTTP_200_OK

    # Beta, its workspace, and a policy already stored there. Seeded through the
    # table because the only API that writes one in another organization is the
    # one under test. The stored row is what makes the refused POST an overwrite
    # rather than a create, and the refused DELETE and explain more than a miss.
    beta = _a_second_organization(client, db_session_factory)
    session = db_session_factory()
    try:
        session.add(
            RoutingPolicy(
                id=str(uuid.uuid4()), name="beta-fast", spec=_spec("openai:gpt-5-mini"), workspace_id=beta.workspace
            )
        )
        session.commit()
    finally:
        session.close()

    listed = client.get(f"{API_ROOT}/routing/policies", headers=master_key_header)
    assert listed.status_code == status.HTTP_200_OK, listed.text
    assert beta.workspace not in {row["workspace_id"] for row in listed.json()}

    overwritten = client.post(
        f"{API_ROOT}/routing/policies",
        json={"name": "beta-fast", "spec": _spec("anthropic:claude-haiku-4-5"), "workspace_id": beta.workspace},
        headers=master_key_header,
    )
    assert overwritten.status_code == status.HTTP_404_NOT_FOUND, overwritten.text

    deleted = client.delete(
        f"{API_ROOT}/routing/policies/beta-fast", params={"workspace_id": beta.workspace}, headers=master_key_header
    )
    assert deleted.status_code == status.HTTP_404_NOT_FOUND, deleted.text

    explained = client.post(
        f"{API_ROOT}/routing/policies/explain",
        json={"name": "beta-fast", "workspace_id": beta.workspace},
        headers=master_key_header,
    )
    assert explained.status_code == status.HTTP_404_NOT_FOUND, explained.text

    session = db_session_factory()
    try:
        stored = [
            (row.name, row.user_id, row.spec)
            for row in session.scalars(
                select(RoutingPolicy).where(RoutingPolicy.workspace_id == uuid.UUID(beta.workspace))
            )
        ]
    finally:
        session.close()
    assert [(name, user_id) for name, user_id, _ in stored] == [("beta-fast", None)]
    assert stored[0][2]["select"] == [{"default": "openai:gpt-5-mini"}], "neither retargeted nor deleted"


def test_an_operator_cannot_write_an_alias_into_another_organizations_workspace(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    """The alias sibling of the policy test above, over the same two verbs and the same 404.

    An alias resolves before a policy, so overwriting one here would change what
    callers get served just as surely, and deleting another organization's alias
    breaks their callers outright.
    """
    assert client.get(f"{API_ROOT}/organizations/me", headers=master_key_header).status_code == status.HTTP_200_OK

    beta = _a_second_organization(client, db_session_factory)
    session = db_session_factory()
    try:
        session.add(
            ModelAlias(id=str(uuid.uuid4()), name="beta-cheap", target="openai:gpt-5-mini", workspace_id=beta.workspace)
        )
        session.commit()
    finally:
        session.close()

    listed = client.get(f"{API_ROOT}/aliases", headers=master_key_header)
    assert listed.status_code == status.HTTP_200_OK, listed.text
    assert beta.workspace not in {row["workspace_id"] for row in listed.json()}

    overwritten = client.post(
        f"{API_ROOT}/aliases",
        json={"name": "beta-cheap", "target": "anthropic:claude-haiku-4-5", "workspace_id": beta.workspace},
        headers=master_key_header,
    )
    assert overwritten.status_code == status.HTTP_404_NOT_FOUND, overwritten.text

    deleted = client.delete(
        f"{API_ROOT}/aliases/beta-cheap", params={"workspace_id": beta.workspace}, headers=master_key_header
    )
    assert deleted.status_code == status.HTTP_404_NOT_FOUND, deleted.text

    session = db_session_factory()
    try:
        stored = [
            (row.name, row.target)
            for row in session.scalars(select(ModelAlias).where(ModelAlias.workspace_id == uuid.UUID(beta.workspace)))
        ]
    finally:
        session.close()
    assert stored == [("beta-cheap", "openai:gpt-5-mini")], "neither retargeted nor deleted"


def test_an_operator_cannot_scope_a_policy_or_alias_to_another_organizations_user(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    """The user scope is a deployment-wide id, and naming a foreign one answers the unknown-id 404.

    A 403 here, or a 200, would tell the operator which ids another organization
    holds, so both answers are the 404 an id naming nobody gets. The user in
    question holds a key in Beta, which is what puts it in Beta's reach alone.
    """
    assert client.get(f"{API_ROOT}/organizations/me", headers=master_key_header).status_code == status.HTTP_200_OK
    beta = _a_second_organization(client, db_session_factory)
    session = db_session_factory()
    try:
        session.add(User(user_id="beta-person", alias="Beta person"))
        session.add(
            APIKey(
                id=str(uuid.uuid4()),
                workspace_id=uuid.UUID(beta.workspace),
                key_hash="hash-beta-person",
                key_prefix="gw-beta",
                user_id="beta-person",
            )
        )
        session.commit()
    finally:
        session.close()

    workspace = f"{API_ROOT}/workspaces"
    default_workspace = client.get(workspace, headers=master_key_header).json()["data"][0]["id"]
    for path, body in (
        (
            f"{API_ROOT}/routing/policies",
            {"name": "borrowed", "spec": _spec("openai:gpt-5-mini")},
        ),
        (f"{API_ROOT}/aliases", {"name": "borrowed-alias", "target": "openai:gpt-5-mini"}),
    ):
        foreign = client.post(
            path, json={**body, "user_id": "beta-person", "workspace_id": default_workspace}, headers=master_key_header
        )
        assert foreign.status_code == status.HTTP_404_NOT_FOUND, foreign.text
        unknown = client.post(
            path,
            json={**body, "user_id": "nobody-at-all", "workspace_id": default_workspace},
            headers=master_key_header,
        )
        assert unknown.status_code == status.HTTP_404_NOT_FOUND, unknown.text
        assert unknown.json() == {"detail": "User 'nobody-at-all' not found"}, "the same answer either way"


def test_the_operators_own_organization_is_still_writable(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    """The control: 404 has to mean out of scope, not that workspace ids stopped working."""
    session = db_session_factory()
    try:
        default_org = session.scalar(select(Organization).where(col(Organization.slug) == DEFAULT_ORGANIZATION_SLUG))
        assert default_org is not None
        own = Workspace(name="Default two", organization_id=default_org.id)
        session.add(own)
        session.commit()
        session.refresh(own)
        own_workspace = str(own.id)
    finally:
        session.close()

    for method, path, body in (
        ("POST", f"{API_ROOT}/routing/policies", {"name": "own", "spec": _spec("openai:gpt-5-mini")}),
        ("POST", f"{API_ROOT}/routing/policies/explain", {"name": "own"}),
    ):
        written = client.request(method, path, json={**body, "workspace_id": own_workspace}, headers=master_key_header)
        assert written.status_code == status.HTTP_200_OK, written.text

    deleted = client.delete(
        f"{API_ROOT}/routing/policies/own", params={"workspace_id": own_workspace}, headers=master_key_header
    )
    assert deleted.status_code == status.HTTP_204_NO_CONTENT, deleted.text


def test_stored_policy_takes_effect_without_a_restart(client: TestClient) -> None:
    """The whole point of storing policies: an operator creates one through the API
    and the very next request can use it.
    """
    _create_user(client)
    created = client.post(
        f"{API_ROOT}/routing/policies",
        json={"name": "runtime", "spec": _spec("openai:gpt-5-mini", ["anthropic:claude-haiku-4-5"])},
        headers=HEADERS,
    )
    assert created.status_code == 200, created.text
    assert created.json()["source"] == "stored"
    assert created.json()["is_dynamic"] is False

    calls: list[str] = []

    async def flaky(**kwargs: Any) -> ChatCompletion:
        calls.append(kwargs["model"])
        if kwargs["model"] == "openai:gpt-5-mini":
            raise _http_error(503)
        return _completion("claude-haiku-4-5")

    with patch("gateway.api.routes.chat.acompletion", new=flaky):
        resp = _chat(client, "runtime")

    assert resp.status_code == 200, resp.text
    assert calls == ["openai:gpt-5-mini", "anthropic:claude-haiku-4-5"]
    assert resp.json()["model"] == "runtime"


def test_listing_shows_stored_and_config_policies_together(client: TestClient) -> None:
    client.post(
        f"{API_ROOT}/routing/policies", json={"name": "runtime", "spec": _spec("openai:gpt-5-mini")}, headers=HEADERS
    )
    resp = client.get(f"{API_ROOT}/routing/policies", headers=HEADERS)

    assert resp.status_code == 200, resp.text
    by_name = {item["name"]: item for item in resp.json()}
    assert by_name["runtime"]["source"] == "stored"
    assert by_name["fast"]["source"] == "config"
    # `thrifty` has a condition, so it has no single target.
    assert by_name["thrifty"]["is_dynamic"] is True


def test_a_stored_policy_can_be_deleted_and_stops_resolving(client: TestClient) -> None:
    _create_user(client)
    client.post(
        f"{API_ROOT}/routing/policies", json={"name": "temp", "spec": _spec("openai:gpt-5-mini")}, headers=HEADERS
    )
    assert client.delete(f"{API_ROOT}/routing/policies/temp", headers=HEADERS).status_code == 204

    resp = _chat(client, "temp")
    assert resp.status_code == 400
    assert "temp" in resp.json()["detail"]


def test_a_config_policy_cannot_be_deleted_through_the_api(client: TestClient) -> None:
    resp = client.delete(f"{API_ROOT}/routing/policies/fast", headers=HEADERS)
    assert resp.status_code == 404
    assert "config.yml" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# Renaming a stored policy
# ---------------------------------------------------------------------------


def _rename(client: TestClient, old: str, new: str, spec: dict[str, Any], **extra: Any) -> Any:
    return client.post(
        f"{API_ROOT}/routing/policies",
        json={"name": new, "rename_from": old, "spec": spec, **extra},
        headers=HEADERS,
    )


def test_renaming_moves_the_row_rather_than_copying_it(client: TestClient) -> None:
    """A rename must leave exactly one policy behind. Creating the new name and
    leaving the old one serving would double the caller-facing surface silently.
    """
    _create_user(client)
    created = client.post(
        f"{API_ROOT}/routing/policies", json={"name": "quick", "spec": _spec("openai:gpt-5-mini")}, headers=HEADERS
    )
    assert created.status_code == 200, created.text

    renamed = _rename(client, "quick", "speedy", _spec("openai:gpt-5-mini"))
    assert renamed.status_code == 200, renamed.text
    assert renamed.json()["name"] == "speedy"
    # The same row, so its history is intact rather than restarting at the rename.
    assert renamed.json()["created_at"] == created.json()["created_at"]

    names = [item["name"] for item in client.get(f"{API_ROOT}/routing/policies", headers=HEADERS).json()]
    assert "speedy" in names
    assert "quick" not in names


def test_the_new_name_serves_and_the_old_one_stops_resolving(client: TestClient) -> None:
    _create_user(client)
    client.post(
        f"{API_ROOT}/routing/policies", json={"name": "quick", "spec": _spec("openai:gpt-5-mini")}, headers=HEADERS
    )
    assert _rename(client, "quick", "speedy", _spec("openai:gpt-5-mini")).status_code == 200

    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion("gpt-5-mini"))) as mock:
        resp = _chat(client, "speedy")
    assert resp.status_code == 200, resp.text
    assert resp.json()["model"] == "speedy"
    assert _awaited_model(mock) == "openai:gpt-5-mini"

    stale = _chat(client, "quick")
    assert stale.status_code == 400
    assert "quick" in stale.json()["detail"]


def test_a_rename_can_change_the_spec_in_the_same_write(client: TestClient) -> None:
    """The rename rides on the upsert precisely so this cannot land half-applied,
    leaving the old name pointing at the new target or the reverse.
    """
    _create_user(client)
    client.post(
        f"{API_ROOT}/routing/policies", json={"name": "quick", "spec": _spec("openai:gpt-5-mini")}, headers=HEADERS
    )

    renamed = _rename(client, "quick", "speedy", _spec("anthropic:claude-haiku-4-5"))
    assert renamed.status_code == 200, renamed.text
    assert renamed.json()["spec"]["select"] == [{"default": "anthropic:claude-haiku-4-5"}]

    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion("claude-haiku-4-5"))) as m:
        assert _chat(client, "speedy").status_code == 200
    assert _awaited_model(m) == "anthropic:claude-haiku-4-5"


def test_renaming_onto_an_existing_policy_is_refused(client: TestClient) -> None:
    """Without this the rename would be an upsert onto the target name, deleting a
    working policy to make room for another.
    """
    client.post(
        f"{API_ROOT}/routing/policies", json={"name": "quick", "spec": _spec("openai:gpt-5-mini")}, headers=HEADERS
    )
    client.post(
        f"{API_ROOT}/routing/policies",
        json={"name": "taken", "spec": _spec("anthropic:claude-haiku-4-5")},
        headers=HEADERS,
    )

    clash = _rename(client, "quick", "taken", _spec("openai:gpt-5-mini"))
    assert clash.status_code == 409
    assert "taken" in clash.json()["detail"]

    # Both survive, and the occupant keeps its own spec.
    by_name = {item["name"]: item for item in client.get(f"{API_ROOT}/routing/policies", headers=HEADERS).json()}
    assert by_name["quick"]["spec"]["select"] == [{"default": "openai:gpt-5-mini"}]
    assert by_name["taken"]["spec"]["select"] == [{"default": "anthropic:claude-haiku-4-5"}]


def test_renaming_a_policy_that_does_not_exist_is_a_404(client: TestClient) -> None:
    resp = _rename(client, "ghost", "speedy", _spec("openai:gpt-5-mini"))
    assert resp.status_code == 404
    assert "ghost" in resp.json()["detail"]
    # And it did not fall back to creating the new name.
    names = [item["name"] for item in client.get(f"{API_ROOT}/routing/policies", headers=HEADERS).json()]
    assert "speedy" not in names


def test_a_config_policy_cannot_be_renamed_through_the_api(client: TestClient) -> None:
    resp = _rename(client, "fast", "speedy", _spec("openai:gpt-5-mini"))
    assert resp.status_code == 404
    assert "config.yml" in resp.json()["detail"]


def test_a_rename_is_validated_like_a_fresh_name(client: TestClient) -> None:
    """A rename can walk a policy into every collision a create can, so the new name
    goes through the same checks rather than being trusted because the row existed.
    """
    client.post(
        f"{API_ROOT}/routing/policies", json={"name": "quick", "spec": _spec("openai:gpt-5-mini")}, headers=HEADERS
    )

    shadowing = _rename(client, "quick", "fast", _spec("openai:gpt-5-mini"))
    assert shadowing.status_code == 400
    assert "config.yml" in shadowing.json()["detail"]

    client.post(f"{API_ROOT}/aliases", json={"name": "cheap", "target": "openai:gpt-5-nano"}, headers=HEADERS)
    aliased = _rename(client, "quick", "cheap", _spec("openai:gpt-5-mini"))
    assert aliased.status_code == 400
    assert "alias" in aliased.json()["detail"]

    delimited = _rename(client, "quick", "openai:gpt-5-mini", _spec("openai:gpt-5-mini"))
    assert delimited.status_code == 400


def test_a_rename_stays_inside_its_scope(client: TestClient) -> None:
    """Scope is the other half of the key. Renaming a user's override must not reach
    the global policy that shares its name, or vice versa.
    """
    _create_user(client)
    client.post(
        f"{API_ROOT}/routing/policies", json={"name": "shared", "spec": _spec("openai:gpt-5-mini")}, headers=HEADERS
    )
    client.post(
        f"{API_ROOT}/routing/policies",
        json={"name": "shared", "spec": _spec("anthropic:claude-haiku-4-5"), "user_id": "test-user"},
        headers=HEADERS,
    )

    renamed = _rename(client, "shared", "scoped", _spec("anthropic:claude-haiku-4-5"), user_id="test-user")
    assert renamed.status_code == 200, renamed.text

    rows = {
        (item["name"], item["user_id"]) for item in client.get(f"{API_ROOT}/routing/policies", headers=HEADERS).json()
    }
    assert ("scoped", "test-user") in rows
    assert ("shared", None) in rows
    assert ("shared", "test-user") not in rows


def test_rename_from_the_same_name_is_a_plain_update(client: TestClient) -> None:
    """A form that always sends `rename_from` must not 409 against the policy it is
    editing just because the name did not change.
    """
    client.post(
        f"{API_ROOT}/routing/policies", json={"name": "quick", "spec": _spec("openai:gpt-5-mini")}, headers=HEADERS
    )

    resp = _rename(client, "quick", "quick", _spec("anthropic:claude-haiku-4-5"))
    assert resp.status_code == 200, resp.text
    assert resp.json()["spec"]["select"] == [{"default": "anthropic:claude-haiku-4-5"}]


def test_rename_from_never_falls_back_to_creating_the_policy(client: TestClient) -> None:
    """Sending the field asserts the row exists, so an unchanged name whose policy is
    gone is a 404 rather than a create. An edit form whose row was deleted underneath
    it would otherwise resurrect the policy instead of saying it is gone.
    """
    resp = _rename(client, "ghost", "ghost", _spec("openai:gpt-5-mini"))
    assert resp.status_code == 404, resp.text
    assert "ghost" in resp.json()["detail"]

    names = [item["name"] for item in client.get(f"{API_ROOT}/routing/policies", headers=HEADERS).json()]
    assert "ghost" not in names


def test_a_rename_that_loses_a_race_still_reports_the_clash(client: TestClient) -> None:
    """The name check and the commit are not one atomic step, so another writer can
    take the name in between. The unique constraint catches it, and the answer has to
    stay the 409 the pre-check would have given rather than a bare 500.
    """
    client.post(
        f"{API_ROOT}/routing/policies", json={"name": "quick", "spec": _spec("openai:gpt-5-mini")}, headers=HEADERS
    )
    client.post(
        f"{API_ROOT}/routing/policies",
        json={"name": "taken", "spec": _spec("anthropic:claude-haiku-4-5")},
        headers=HEADERS,
    )

    # False once, so the pre-check waves the rename through as the racing writer's
    # commit would have; True afterwards, which is what the constraint then reflects.
    racing = AsyncMock(side_effect=[False, True])
    with patch("gateway.api.routes.routing._name_is_taken", new=racing):
        clash = _rename(client, "quick", "taken", _spec("openai:gpt-5-mini"))
    assert clash.status_code == 409, clash.text
    assert "taken" in clash.json()["detail"]

    # And the loser is still there under its own name, unwritten.
    by_name = {item["name"]: item for item in client.get(f"{API_ROOT}/routing/policies", headers=HEADERS).json()}
    assert by_name["quick"]["spec"]["select"] == [{"default": "openai:gpt-5-mini"}]
    assert by_name["taken"]["spec"]["select"] == [{"default": "anthropic:claude-haiku-4-5"}]


def test_a_global_stored_policy_may_not_shadow_a_config_one(client: TestClient) -> None:
    """Config wins during resolution, so storing this would be dead config. Saying
    no is the only answer that does not lie about what the gateway will do.
    """
    resp = client.post(
        f"{API_ROOT}/routing/policies", json={"name": "fast", "spec": _spec("openai:gpt-5-mini")}, headers=HEADERS
    )
    assert resp.status_code == 400
    assert "config.yml" in resp.json()["detail"]


def test_a_user_scoped_policy_overrides_a_config_one_for_that_user_only(client: TestClient) -> None:
    _create_user(client)
    _create_user(client, "other-user")
    scoped = client.post(
        f"{API_ROOT}/routing/policies",
        json={"name": "fast", "spec": _spec("anthropic:claude-haiku-4-5"), "user_id": "test-user"},
        headers=HEADERS,
    )
    assert scoped.status_code == 200, scoped.text

    with patch(
        "gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion("claude-haiku-4-5"))
    ) as mock:
        assert _chat(client, "fast").status_code == 200
    assert _awaited_model(mock) == "anthropic:claude-haiku-4-5"

    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion("gpt-5-mini"))) as mock:
        other = client.post(
            f"{API_ROOT}/chat/completions",
            json={"model": "fast", "messages": [{"role": "user", "content": "hi"}], "user": "other-user"},
            headers=HEADERS,
        )
        assert other.status_code == 200, other.text
    assert _awaited_model(mock) == "openai:gpt-5-mini"


def test_an_invalid_spec_is_refused_with_field_level_errors(client: TestClient) -> None:
    """A form has to be able to point at the field that is wrong, so the schema's
    own messages are surfaced rather than flattened into one string.
    """
    resp = client.post(
        f"{API_ROOT}/routing/policies",
        json={"name": "broken", "spec": {"select": [{"target": "openai:gpt-5-mini"}]}},
        headers=HEADERS,
    )
    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert detail["message"].startswith("routing policy 'broken'")
    assert detail["errors"], "the pydantic errors must be surfaced for the form to bind"


def test_an_unreachable_budget_threshold_is_refused(client: TestClient) -> None:
    """The budget gate rejects a request before selection, so `gte 100` can never
    fire and an operator writing it believes they configured something.
    """
    resp = client.post(
        f"{API_ROOT}/routing/policies",
        json={
            "name": "past-the-cap",
            "spec": {
                "select": [
                    {"when": {"budget_used_pct": {"gte": 100}}, "target": "openai:gpt-5-nano"},
                    {"default": "openai:gpt-5-mini"},
                ]
            },
        },
        headers=HEADERS,
    )
    assert resp.status_code == 400
    assert "can never match" in json.dumps(resp.json()["detail"])


def test_still_under_the_cap_is_a_usable_threshold(client: TestClient) -> None:
    """`lt 100` reads as "any caller still under the cap", which every request that
    reaches selection satisfies, so it must not be refused alongside `gte 100`.
    """
    resp = client.post(
        f"{API_ROOT}/routing/policies",
        json={
            "name": "under-the-cap",
            "spec": {
                "select": [
                    {"when": {"budget_used_pct": {"lt": 100}}, "target": "openai:gpt-5-nano"},
                    {"default": "openai:gpt-5-mini"},
                ]
            },
        },
        headers=HEADERS,
    )
    assert resp.status_code == 200, resp.text


def test_a_stored_policy_may_not_point_at_an_alias(client: TestClient) -> None:
    alias = client.post(f"{API_ROOT}/aliases", json={"name": "cheap", "target": "openai:gpt-5-nano"}, headers=HEADERS)
    assert alias.status_code == 200, alias.text
    resp = client.post(
        f"{API_ROOT}/routing/policies", json={"name": "chained", "spec": _spec("cheap:x")}, headers=HEADERS
    )
    assert resp.status_code == 400
    assert "chaining" in resp.json()["detail"]


def test_a_policy_may_not_reuse_an_alias_name(client: TestClient) -> None:
    alias = client.post(f"{API_ROOT}/aliases", json={"name": "taken", "target": "openai:gpt-5-nano"}, headers=HEADERS)
    assert alias.status_code == 200, alias.text
    resp = client.post(
        f"{API_ROOT}/routing/policies", json={"name": "taken", "spec": _spec("openai:gpt-5-mini")}, headers=HEADERS
    )
    assert resp.status_code == 400
    assert "alias" in resp.json()["detail"]


def test_writing_a_policy_for_an_unknown_user_is_a_404(client: TestClient) -> None:
    resp = client.post(
        f"{API_ROOT}/routing/policies",
        json={"name": "scoped", "spec": _spec("openai:gpt-5-mini"), "user_id": "nobody"},
        headers=HEADERS,
    )
    assert resp.status_code == 404


def test_policy_management_requires_the_master_key(client: TestClient) -> None:
    _create_user(client)
    key_resp = client.post(f"{API_ROOT}/keys", json={"user_id": "test-user"}, headers=HEADERS)
    assert key_resp.status_code == 200, key_resp.text
    caller = {API_KEY_HEADER: f"Bearer {key_resp.json()['key']}"}

    # Only an operator may decide which models a name reaches; otherwise a caller
    # could widen their own access by writing a policy.
    assert client.get(f"{API_ROOT}/routing/policies", headers=caller).status_code in (401, 403)
    assert client.post(
        f"{API_ROOT}/routing/policies", json={"name": "sneaky", "spec": _spec("openai:gpt-5-mini")}, headers=caller
    ).status_code in (401, 403)


# ---------------------------------------------------------------------------
# Explain
# ---------------------------------------------------------------------------


def test_explain_returns_the_plan_for_a_saved_policy(client: TestClient) -> None:
    resp = client.post(f"{API_ROOT}/routing/policies/explain", json={"name": "fast"}, headers=HEADERS)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert [c["dispatch_model"] for c in body["candidates"]] == [
        "openai:gpt-5-mini",
        "anthropic:claude-haiku-4-5",
    ]
    assert body["selection_reason"] == "default"


def test_explain_checks_an_unsaved_draft(client: TestClient) -> None:
    """Authoring-time validation is only possible against a draft, so the endpoint
    accepts a spec that has not been stored.
    """
    resp = client.post(
        f"{API_ROOT}/routing/policies/explain",
        json={"name": "draft", "spec": _spec("openai:gpt-5-mini", ["anthropic:claude-haiku-4-5"])},
        headers=HEADERS,
    )
    assert resp.status_code == 200, resp.text
    assert len(resp.json()["candidates"]) == 2


def test_explain_reports_dropped_candidates_with_reasons(client: TestClient) -> None:
    """The reason this endpoint exists: a three-model chain can compile down to one
    attempt, and an author needs to see that before an outage does.
    """
    resp = client.post(
        f"{API_ROOT}/routing/policies/explain",
        json={"name": "fast", "allowed_models": ["anthropic:claude-haiku-4-5"]},
        headers=HEADERS,
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert len(body["candidates"]) == 1
    assert body["dropped"][0]["selector"] == "openai:gpt-5-mini"
    assert body["dropped"][0]["reason"] == "not_allowed"


def test_explain_simulates_a_budget_threshold(client: TestClient) -> None:
    resp = client.post(
        f"{API_ROOT}/routing/policies/explain",
        json={"name": "thrifty", "budget_used_pct": 85},
        headers=HEADERS,
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["candidates"][0]["dispatch_model"] == "openai:gpt-5-nano"
    assert body["selection_reason"] == "condition:budget_used_pct"


def test_explain_needs_at_least_a_name_or_a_spec(client: TestClient) -> None:
    assert client.post(f"{API_ROOT}/routing/policies/explain", json={}, headers=HEADERS).status_code == 400


def test_explain_prefers_a_draft_over_the_saved_policy_of_the_same_name(client: TestClient) -> None:
    """The normal editing flow: the operator is looking at `fast` and wants to know
    what their unsaved edit would do, so both name and spec are sent.
    """
    resp = client.post(
        f"{API_ROOT}/routing/policies/explain",
        json={"name": "fast", "spec": _spec("anthropic:claude-haiku-4-5")},
        headers=HEADERS,
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["name"] == "fast"
    # The draft's single candidate, not the saved policy's two.
    assert [c["dispatch_model"] for c in body["candidates"]] == ["anthropic:claude-haiku-4-5"]


def test_an_absorbed_failure_does_not_count_as_an_error_or_an_extra_request(client: TestClient) -> None:
    """The regression this guards: every error metric counts `status == "error"`,
    and request volume is the denominator of all of them. If a recovered attempt
    counted as either, a working fallback chain would report an outage, which is
    the exact inverse of what the feature is for.
    """
    _create_user(client)

    async def flaky(**kwargs: Any) -> ChatCompletion:
        if kwargs["model"] == "openai:gpt-5-mini":
            raise _http_error(503)
        return _completion("claude-haiku-4-5")

    with patch("gateway.api.routes.chat.acompletion", new=flaky):
        assert _chat(client, "fast").status_code == 200

    summary = client.get(f"{API_ROOT}/usage/summary", headers=HEADERS)
    assert summary.status_code == 200, summary.text
    totals = summary.json()["totals"]

    assert totals["error_count"] == 0
    assert totals["request_count"] == 1


def test_filtering_to_absorbed_counts_the_attempts_rather_than_reporting_zero(client: TestClient) -> None:
    """``request_count`` excludes absorbed rows so a recovered chain is one
    request. Filtering *to* absorbed inverts that: every row in scope is an
    excluded one, so the same expression reported 0 requests beside non-zero cost
    and tokens. The Activity page offers this filter, so an operator reaching the
    Usage page through it saw tiles that looked broken.
    """
    _create_user(client)

    async def flaky(**kwargs: Any) -> ChatCompletion:
        if kwargs["model"] == "openai:gpt-5-mini":
            raise _http_error(503)
        return _completion("claude-haiku-4-5")

    with patch("gateway.api.routes.chat.acompletion", new=flaky):
        assert _chat(client, "fast").status_code == 200

    summary = client.get(f"{API_ROOT}/usage/summary", params={"status": "absorbed"}, headers=HEADERS)
    assert summary.status_code == 200, summary.text
    totals = summary.json()["totals"]

    # The one absorbed attempt, counted as itself.
    assert totals["request_count"] == 1

    # Unfiltered still reads as one request, the served one.
    unfiltered = client.get(f"{API_ROOT}/usage/summary", headers=HEADERS).json()["totals"]
    assert unfiltered["request_count"] == 1

    # And the breakdowns agree with the tile rather than contradicting it.
    by_provider = client.get(
        f"{API_ROOT}/usage/summary", params={"status": "absorbed", "dimensions": "provider"}, headers=HEADERS
    ).json()["by_provider"]
    assert sum(row["requests"] for row in by_provider) == 1


def test_a_failed_request_still_says_which_policy_it_went_through(client: TestClient) -> None:
    """A failure is when an operator most needs the attribution, so the error row
    carries it too, attributed to the last candidate the walk reached.
    """
    _create_user(client)
    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(side_effect=_http_error(503))):
        assert _chat(client, "fast").status_code == 502

    rows = _usage_rows(client)
    errors = [r for r in rows if r["status"] == "error"]
    assert len(errors) == 1
    assert errors[0]["policy_name"] == "fast"
    assert errors[0]["attempt_position"] == 2
    assert errors[0]["attempt_count"] == 2


def test_a_stored_policy_is_listed_in_the_model_catalog(client: TestClient) -> None:
    """A policy created through the API has to appear as a model, or one made in
    the dashboard would work when called and be invisible in the catalog.
    """
    created = client.post(
        f"{API_ROOT}/routing/policies",
        json={"name": "listed", "spec": _spec("openai:gpt-5-mini")},
        headers=HEADERS,
    )
    assert created.status_code == 200, created.text

    resp = client.get(f"{API_ROOT}/models", headers=HEADERS)
    assert resp.status_code == 200
    entries = {model["id"]: model for model in resp.json()["data"]}
    assert "listed" in entries
    assert entries["listed"]["owned_by"] == "otari"


def test_a_dynamic_stored_policy_reports_no_single_price(client: TestClient) -> None:
    created = client.post(
        f"{API_ROOT}/routing/policies",
        json={
            "name": "listed-dynamic",
            "spec": {
                "select": [
                    {"when": {"budget_used_pct": {"gte": 70}}, "target": "openai:gpt-5-nano"},
                    {"default": "openai:gpt-5-mini"},
                ]
            },
        },
        headers=HEADERS,
    )
    assert created.status_code == 200, created.text

    resp = client.get(f"{API_ROOT}/models", headers=HEADERS)
    entries = {model["id"]: model for model in resp.json()["data"]}
    assert "pricing" not in entries["listed-dynamic"]
    # Reuses the existing field rather than inventing a second way to say it.
    assert entries["listed-dynamic"]["pricing_source"] == "dynamic"


# ---------------------------------------------------------------------------
# Mandated guardrails actually reach the guardrail runner
#
# The regression this guards is that the whole feature was once a no-op: the
# compiler built the guardrail list and no route ever read it, so the schema, the
# CLI, the dashboard, and the docs all described enforcement that never happened.
# Asserting a 200 is not enough, because a guardrail that never runs also returns
# 200. These assert the runner was actually handed the mandate.
# ---------------------------------------------------------------------------


@pytest.fixture
def guarded_client(routing_config: GatewayConfig) -> Generator[TestClient]:
    guarded = routing_config.model_copy(
        update={
            "routing": RoutingConfig.model_validate(
                {
                    "policies": {
                        "guarded": {
                            "select": [{"default": "openai:gpt-5-mini"}],
                            "guardrails": [{"profile": "prompt-injection", "mode": "block", "on_unavailable": "block"}],
                        }
                    }
                }
            )
        }
    )
    yield from build_test_client(guarded)


def test_a_policy_guardrail_is_handed_to_the_guardrail_runner(guarded_client: TestClient) -> None:
    _create_user(guarded_client)
    seen: list[Any] = []

    async def capture(guardrails: Any, text: str, **kwargs: Any) -> Any:
        from gateway.services.guardrails import GuardrailVerdict

        seen.append(guardrails)
        return GuardrailVerdict()

    with (
        patch("gateway.api.routes._guardrails.run_input_guardrails", new=capture),
        patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion("gpt-5-mini"))),
    ):
        resp = guarded_client.post(
            f"{API_ROOT}/chat/completions",
            json={"model": "guarded", "messages": [{"role": "user", "content": "hi"}], "user": "test-user"},
            headers=HEADERS,
        )

    assert resp.status_code == 200, resp.text
    assert len(seen) == 1
    assert seen[0] is not None, "the policy's guardrail never reached the runner"
    assert [g.profile for g in seen[0]] == ["prompt-injection"]
    assert seen[0][0].mode == "block"


def test_a_caller_cannot_weaken_a_policy_guardrail_over_the_wire(guarded_client: TestClient) -> None:
    _create_user(guarded_client)
    seen: list[Any] = []

    async def capture(guardrails: Any, text: str, **kwargs: Any) -> Any:
        from gateway.services.guardrails import GuardrailVerdict

        seen.append(guardrails)
        return GuardrailVerdict()

    with (
        patch("gateway.api.routes._guardrails.run_input_guardrails", new=capture),
        patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion("gpt-5-mini"))),
    ):
        resp = guarded_client.post(
            f"{API_ROOT}/chat/completions",
            json={
                "model": "guarded",
                "messages": [{"role": "user", "content": "hi"}],
                "user": "test-user",
                "guardrails": [{"profile": "prompt-injection", "mode": "monitor", "on_unavailable": "monitor"}],
            },
            headers=HEADERS,
        )

    assert resp.status_code == 200, resp.text
    assert [g.profile for g in seen[0]] == ["prompt-injection"]
    assert seen[0][0].mode == "block"
    assert seen[0][0].on_unavailable == "block"


def test_a_blocking_policy_guardrail_refuses_the_request(guarded_client: TestClient) -> None:
    """End to end: a mandated block guardrail that flags stops the provider call."""
    _create_user(guarded_client)
    provider = AsyncMock(return_value=_completion("gpt-5-mini"))

    async def flagged(
        guardrails: Any,
        input_text: str,
        *,
        default_url: str | None,
        credentials: Any = None,
        mandated: Any = None,
        in_process: Any = None,
        unsafe: Any = None,
    ) -> Any:
        from gateway.services.guardrails import GuardrailResult, GuardrailVerdict

        return GuardrailVerdict(
            results=[GuardrailResult(profile=g.profile, mode=g.mode, valid=False) for g in guardrails]
        )

    with (
        patch("gateway.api.routes._guardrails.run_input_guardrails", new=flagged),
        patch("gateway.api.routes.chat.acompletion", new=provider),
    ):
        resp = guarded_client.post(
            f"{API_ROOT}/chat/completions",
            json={"model": "guarded", "messages": [{"role": "user", "content": "hi"}], "user": "test-user"},
            headers=HEADERS,
        )

    assert resp.status_code == 403, resp.text
    provider.assert_not_awaited()


# ---------------------------------------------------------------------------
# Reach and attribution on every completion endpoint
# ---------------------------------------------------------------------------


def test_an_exhausted_failure_names_the_last_candidate(client: TestClient) -> None:
    """An exhausted chain attributes its terminal row to the final provider."""
    _create_user(client)
    calls: list[str] = []

    async def unauthorized(**kwargs: Any) -> ChatCompletion:
        calls.append(kwargs["model"])
        raise _http_error(401)

    with patch("gateway.api.routes.chat.acompletion", new=unauthorized):
        _chat(client, "fast")

    assert calls == ["openai:gpt-5-mini", "anthropic:claude-haiku-4-5"]
    errors = [r for r in _usage_rows(client) if r["status"] == "error"]
    assert len(errors) == 1
    assert errors[0]["provider"] == "anthropic"
    assert errors[0]["model"] == "claude-haiku-4-5"
    assert errors[0]["attempt_position"] == 2


def test_a_streamed_fallover_correlates_both_of_its_rows(client: TestClient) -> None:
    """request_group_id exists to tie an absorbed attempt to the row that served.
    On the streaming path the serving row once carried no attribution at all, so
    the correlation the migration is for did not happen.
    """
    _create_user(client)

    async def flaky_stream(**kwargs: Any) -> Any:
        if kwargs["model"] == "openai:gpt-5-mini":
            raise _http_error(503)

        async def chunks() -> Any:
            from any_llm.types.completion import ChatCompletionChunk, ChoiceDelta, ChunkChoice

            yield ChatCompletionChunk(
                id="c1",
                choices=[ChunkChoice(delta=ChoiceDelta(content="hi"), index=0, finish_reason="stop")],
                created=0,
                model="claude-haiku-4-5",
                object="chat.completion.chunk",
                usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

        return chunks()

    with patch("gateway.api.routes.chat.acompletion", new=flaky_stream):
        assert _chat(client, "fast", stream=True).status_code == 200

    rows = _usage_rows(client)
    served = [r for r in rows if r["status"] == "success"]
    absorbed = [r for r in rows if r["status"] == "absorbed"]
    assert len(served) == 1 and len(absorbed) == 1
    assert served[0]["policy_name"] == "fast"
    assert served[0]["attempt_position"] == 2
    assert served[0]["request_group_id"] is not None
    assert served[0]["request_group_id"] == absorbed[0]["request_group_id"]


@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
def test_messages_endpoint_fails_over(client: TestClient, stream: bool) -> None:
    _create_user(client)
    calls: list[str] = []

    async def flaky(**kwargs: Any) -> Any:
        calls.append(kwargs["model"])
        if kwargs["model"] == "openai:gpt-5-mini":
            raise _http_error(503)
        if not stream:
            return _message_response()

        async def chunks() -> Any:
            from any_llm.types.completion import ChatCompletionChunk, ChoiceDelta, ChunkChoice

            yield ChatCompletionChunk(
                id="c1",
                choices=[ChunkChoice(delta=ChoiceDelta(content="hi"), index=0, finish_reason="stop")],
                created=0,
                model="claude-haiku-4-5",
                object="chat.completion.chunk",
                usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

        return chunks()

    with patch("gateway.api.routes.messages.amessages", new=flaky):
        resp = client.post(
            f"{API_ROOT}/messages",
            json={
                "model": "fast",
                "max_tokens": 16,
                "stream": stream,
                "messages": [{"role": "user", "content": "hi"}],
                # /api/v1/messages takes the billed user in metadata, not a top-level field.
                "metadata": {"user_id": "test-user"},
            },
            headers=HEADERS,
        )

    assert resp.status_code == 200, resp.text
    assert calls == ["openai:gpt-5-mini", "anthropic:claude-haiku-4-5"]
    assert _served_by(resp) == ("anthropic", "claude-haiku-4-5", "2", "true", "false")


def test_responses_endpoint_fails_over(client: TestClient) -> None:
    _create_user(client)
    calls: list[str] = []

    async def flaky(**kwargs: Any) -> Any:
        calls.append(f"{kwargs['provider'].value}:{kwargs['model']}")
        if kwargs["model"] == "gpt-5-mini":
            raise _http_error(503)
        from any_llm.types.responses import Response as ProviderResponse

        return ProviderResponse.model_construct(
            id="resp-1", object="response", created_at=0, model="claude-haiku-4-5", output=[], usage=None
        )

    # Anthropic has no Responses API, so the fallback attempt goes through the chat completions bridge.
    with (
        patch("gateway.api.routes.responses.aresponses", new=flaky),
        patch("gateway.services.inference._responses_bridge.aresponses_via_chat_completions", new=flaky),
    ):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={"model": "fast", "input": "hi", "user": "test-user"},
            headers=HEADERS,
        )

    assert resp.status_code == 200, resp.text
    assert calls == ["openai:gpt-5-mini", "anthropic:claude-haiku-4-5"]
    assert _served_by(resp) == ("anthropic", "claude-haiku-4-5", "2", "true", "false")


# Each format's reasoning hint, as a request carries it and as the provider call is sent it.
_REASONING_HINTS: dict[str, tuple[dict[str, Any], str]] = {
    "chat": ({"reasoning_effort": "low"}, "reasoning_effort"),
    "responses": ({"reasoning": {"effort": "low"}}, "reasoning"),
    "messages": ({"thinking": {"type": "enabled", "budget_tokens": 2048}}, "thinking"),
    "messages-effort": ({"output_config": {"effort": "low"}}, "output_format"),
}


@pytest.mark.parametrize("endpoint", list(_REASONING_HINTS))
def test_a_fallback_that_does_not_reason_is_sent_no_reasoning_hint(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, endpoint: str
) -> None:
    """The hint is the caller's for the head, and a fallback with nothing to tune would only fail over it."""
    from gateway.api.routes import _pipeline
    from gateway.types.models_dev import parse_catalog

    catalog = parse_catalog(
        {
            "openai": {"models": {"gpt-5-mini": {"reasoning": True}}},
            "anthropic": {"models": {"claude-haiku-4-5": {"reasoning": False}}},
        }
    )
    monkeypatch.setattr(_pipeline, "cached_models_dev_catalog", lambda: catalog)
    _create_user(client)
    hint, field = _REASONING_HINTS[endpoint]
    sent: list[dict[str, Any]] = []

    async def flaky(**kwargs: Any) -> Any:
        sent.append(kwargs)
        if kwargs["model"] in ("openai:gpt-5-mini", "gpt-5-mini"):
            raise _http_error(503)
        if endpoint.startswith("messages"):
            return _message_response()
        if endpoint == "responses":
            from any_llm.types.responses import Response as ProviderResponse

            return ProviderResponse.model_construct(
                id="resp-1", object="response", created_at=0, model="claude-haiku-4-5", output=[], usage=None
            )
        return _completion("claude-haiku-4-5")

    if endpoint.startswith("messages"):
        body = {
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": "hi"}],
            "metadata": {"user_id": "test-user"},
        }
        with patch("gateway.api.routes.messages.amessages", new=flaky):
            resp = client.post(f"{API_ROOT}/messages", json={"model": "fast", **body, **hint}, headers=HEADERS)
    elif endpoint == "responses":
        with (
            patch("gateway.api.routes.responses.aresponses", new=flaky),
            patch("gateway.services.inference._responses_bridge.aresponses_via_chat_completions", new=flaky),
        ):
            resp = client.post(
                f"{API_ROOT}/responses",
                json={"model": "fast", "input": "hi", "user": "test-user", **hint},
                headers=HEADERS,
            )
    else:
        with patch("gateway.api.routes.chat.acompletion", new=flaky):
            resp = _chat(client, "fast", **hint)

    assert resp.status_code == 200, resp.text
    assert [field in kwargs for kwargs in sent] == [True, False]


# ---------------------------------------------------------------------------
# Provider retries
# ---------------------------------------------------------------------------


def _client_retries(kwargs: Mapping[str, Any]) -> Any:
    return (kwargs.get("client_args") or {}).get("max_retries", "sdk default")


def _failing_over_retries(client: TestClient, endpoint: str) -> list[Any]:
    """The client retry count each candidate of the ``fast`` policy was dispatched with."""
    retries: list[Any] = []

    async def flaky(**kwargs: Any) -> Any:
        retries.append(_client_retries(kwargs))
        model = kwargs["model"]
        if model in ("openai:gpt-5-mini", "gpt-5-mini"):
            raise _http_error(429)
        if endpoint == "messages":
            return _message_response()
        if endpoint == "responses":
            from any_llm.types.responses import Response as ProviderResponse

            return ProviderResponse.model_construct(
                id="resp-1", object="response", created_at=0, model="claude-haiku-4-5", output=[], usage=None
            )
        return _completion("claude-haiku-4-5")

    if endpoint == "messages":
        with patch("gateway.api.routes.messages.amessages", new=flaky):
            resp = client.post(
                f"{API_ROOT}/messages",
                json={
                    "model": "fast",
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "hi"}],
                    "metadata": {"user_id": "test-user"},
                },
                headers=HEADERS,
            )
    elif endpoint == "responses":
        with (
            patch("gateway.api.routes.responses.aresponses", new=flaky),
            patch("gateway.services.inference._responses_bridge.aresponses_via_chat_completions", new=flaky),
        ):
            resp = client.post(
                f"{API_ROOT}/responses", json={"model": "fast", "input": "hi", "user": "test-user"}, headers=HEADERS
            )
    else:
        with patch("gateway.api.routes.chat.acompletion", new=flaky):
            resp = _chat(client, "fast")
    assert resp.status_code == 200, resp.text
    return retries


@pytest.mark.parametrize("endpoint", ["chat", "messages", "responses"])
def test_a_policy_that_can_fail_over_dispatches_without_client_retries(client: TestClient, endpoint: str) -> None:
    """An SDK retrying a 429 would hold the request on a candidate the policy already says to leave."""
    _create_user(client)

    assert _failing_over_retries(client, endpoint) == [0, 0]


def test_streaming_failover_dispatches_without_client_retries(client: TestClient) -> None:
    _create_user(client)
    retries: list[Any] = []

    async def flaky_stream(**kwargs: Any) -> Any:
        retries.append(_client_retries(kwargs))
        raise _http_error(429)

    with patch("gateway.api.routes.chat.acompletion", new=flaky_stream):
        _chat(client, "fast", stream=True)

    assert retries == [0, 0]


def test_a_single_candidate_keeps_the_sdk_retry_default(client: TestClient) -> None:
    _create_user(client)
    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion("gpt-5-mini"))) as mock:
        assert _chat(client, "openai:gpt-5-mini").status_code == 200
        assert _chat(client, "solo").status_code == 200

    assert [_client_retries(call.kwargs) for call in mock.await_args_list] == ["sdk default", "sdk default"]


@pytest.fixture
def retrying_client(routing_config: GatewayConfig) -> Generator[TestClient]:
    """``fast`` again, with a deployment retry count and an instance that overrides it."""
    providers = {**routing_config.providers, "anthropic": {"api_key": "sk-ant", "max_retries": 1}}
    yield from build_test_client(routing_config.model_copy(update={"provider_max_retries": 3, "providers": providers}))


@pytest.mark.parametrize("endpoint", ["chat", "messages", "responses"])
def test_configured_retries_reach_every_candidate(retrying_client: TestClient, endpoint: str) -> None:
    _create_user(retrying_client)

    assert _failing_over_retries(retrying_client, endpoint) == [3, 1]


def test_configured_retries_reach_a_single_candidate(retrying_client: TestClient) -> None:
    _create_user(retrying_client)
    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion("gpt-5-mini"))) as mock:
        assert _chat(retrying_client, "openai:gpt-5-mini").status_code == 200

    assert mock.await_args is not None
    assert _client_retries(mock.await_args.kwargs) == 3


# ---------------------------------------------------------------------------
# Routing policies x gateway-run tools
# ---------------------------------------------------------------------------


def _serve_priced_searches(client: TestClient, serve_search_on_fake: Callable[..., None]) -> None:
    """Serve the in-loop search on the ``fake`` instance, reading no pages, at a cent per search."""
    serve_search_on_fake(extract=False)
    price_fake_search(client, HEADERS, per_million=10_000.0)


def _tool_completion(model: str, *, tool_call: bool) -> ChatCompletion:
    """A response that either asks for the gateway's web_search tool or answers."""
    tool_calls = (
        [
            ChatCompletionMessageFunctionToolCall(
                id="call_1",
                type="function",
                function=Function(name="web_search", arguments='{"query": "otari"}'),
            )
        ]
        if tool_call
        else None
    )
    return ChatCompletion(
        id="cmpl-tool",
        choices=[
            Choice(
                finish_reason="tool_calls" if tool_call else "stop",
                index=0,
                message=ChatCompletionMessage(
                    role="assistant",
                    content=None if tool_call else "answered",
                    tool_calls=cast(Any, tool_calls),
                ),
            )
        ],
        created=0,
        model=model,
        object="chat.completion",
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def test_tools_run_by_the_candidate_that_serves_are_billed_once_on_its_row(
    client: TestClient,
    serve_search_on_fake: Callable[..., None],
) -> None:
    """A failed-over request bills its searches once, on the row that served.

    Neither feature alone covers this: routing writes one row per attempt, while
    gateway-run tool calls are billed onto the row that settles the reservation.
    Attempt 1 dies before producing anything, so it ran no tools; attempt 2 runs
    three searches and serves. The absorbed row must carry no tool ledger, since it
    settles nothing and a charge there would show on the row and be missing from
    ``users.spend``.
    """
    _create_user(client)
    _serve_priced_searches(client, serve_search_on_fake)

    scripted: list[ChatCompletion | Exception] = [
        # Attempt 1 falls over before any assistant output, so the policy may retry.
        _http_error(503),
        # Attempt 2 runs three searches, then answers.
        _tool_completion("claude-haiku-4-5", tool_call=True),
        _tool_completion("claude-haiku-4-5", tool_call=True),
        _tool_completion("claude-haiku-4-5", tool_call=True),
        _tool_completion("claude-haiku-4-5", tool_call=False),
    ]

    async def scripted_provider(**_kwargs: Any) -> ChatCompletion:
        nxt = scripted.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    with patch("gateway.services.mcp_loop.acompletion", new=scripted_provider):
        resp = _chat(client, "fast", tools=[{"type": "otari_web_search"}])

    assert resp.status_code == 200, resp.text

    rows = _usage_rows(client)
    served = next(r for r in rows if r["status"] == "success")
    absorbed = next(r for r in rows if r["status"] == "absorbed")
    assert served["request_group_id"] == absorbed["request_group_id"]

    # The absorbed attempt never reached a tool, and never owns the ledger anyway.
    assert (absorbed["billing_meters"] or {}).get("tools") is None

    # All three calls land once, on the row that settled the request.
    tools = (served["billing_meters"] or {})["tools"]
    assert tools["web_search"]["billed"] == 3
    line = next(entry for entry in served["pricing_breakdown"] if entry["meter"] == "web_search_calls")
    assert line["units"] == 3
    assert line["cost"] == pytest.approx(0.03)

    # The per-tool breakdown counts the work once and the request once, even though
    # the request wrote two rows. A plain row count would report two requests here.
    summary = client.get(f"{API_ROOT}/usage/summary", params={"dimensions": "tool"}, headers=HEADERS).json()
    by_tool = {row["tool"]: row for row in summary["by_tool"]}
    assert by_tool["web_search"]["calls"] == 3
    assert by_tool["web_search"]["requests"] == 1
    assert by_tool["web_search"]["cost"] == pytest.approx(0.03)


def test_a_locked_in_tool_loop_cannot_fail_over_and_still_owes_for_its_searches(
    client: TestClient,
    serve_search_on_fake: Callable[..., None],
) -> None:
    """A tool loop that dies mid-flight is terminal, and the searches are still owed.

    Once the upstream has produced an assistant message the plan locks to that
    provider (``_attempts`` lock-in), so a later failure inside the loop cannot be
    retried elsewhere: the transcript carries provider-specific tool-call ids. The
    request therefore ends as a 502 with a single error row, which must still carry
    the search that ran before the failure. Refunding instead of reconciling here is
    what would leave the cost on the row and absent from the spend ledger.
    """
    _create_user(client)
    _serve_priced_searches(client, serve_search_on_fake)

    scripted: list[ChatCompletion | Exception] = [
        # One search, then the provider falls over with the loop already committed.
        _tool_completion("gpt-5-mini", tool_call=True),
        _http_error(503),
    ]

    async def scripted_provider(**_kwargs: Any) -> ChatCompletion:
        nxt = scripted.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    with patch("gateway.services.mcp_loop.acompletion", new=scripted_provider):
        resp = _chat(client, "fast", tools=[{"type": "otari_web_search"}])

    # Terminal, not failed over: the second candidate is never tried.
    assert resp.status_code == 502, resp.text
    assert not scripted, "the fallback candidate should never have been called"

    rows = _usage_rows(client)
    assert [r["status"] for r in rows] == ["error"]
    error_row = rows[0]
    tools = (error_row["billing_meters"] or {})["tools"]
    assert tools["web_search"]["billed"] == 1
    assert error_row["cost"] == pytest.approx(0.01)

    # And the money is in the ledger, not only on the row.
    user = client.get(f"{API_ROOT}/users/test-user", headers=HEADERS).json()
    assert user["spend"] == pytest.approx(0.01)


def test_a_rate_limit_after_lock_in_keeps_its_code_and_says_why_no_backup_was_tried(
    client: TestClient,
    serve_search_on_fake: Callable[..., None],
) -> None:
    """A 429 on the second round of a tool loop is the caller's 429, explained (#3198)."""
    _create_user(client)
    _serve_priced_searches(client, serve_search_on_fake)
    scripted: list[ChatCompletion | Exception] = [_tool_completion("gpt-5-mini", tool_call=True), _http_error(429)]

    async def scripted_provider(**_kwargs: Any) -> ChatCompletion:
        nxt = scripted.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    with patch("gateway.services.mcp_loop.acompletion", new=scripted_provider):
        resp = _chat(client, "fast", tools=[{"type": "otari_web_search"}])

    assert resp.status_code == 429, resp.text
    assert not scripted, "the fallback candidate should never have been called"
    assert resp.json()["code"] == UPSTREAM_RATE_LIMITED
    assert resp.json()["detail"].endswith(LOCKED_IN_DETAIL)


# ---------------------------------------------------------------------------
# A catalog ID falls back across its offerings
# ---------------------------------------------------------------------------

_CATALOG_ID = "acme/m1"


@pytest.fixture
def catalog_client(routing_config: GatewayConfig, monkeypatch: pytest.MonkeyPatch) -> Generator[TestClient]:
    """A client whose selector index holds two offerings of one catalog ID, and is not rebuilt under the test."""

    async def _idle(*_args: Any, **_kwargs: Any) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr("gateway.main.run_selector_index_refresher", _idle)
    rows = [
        selectors.OfferingRow("anthropic:m1-b", "anthropic", "anthropic", 2.0),
        selectors.OfferingRow("openai:m1-a", "openai", "openai", 1.0),
    ]
    identities = {_CATALOG_ID: (_CATALOG_ID, tuple(row.selector for row in rows))}
    for client in build_test_client(routing_config):
        selectors.set_selector_index(selectors.build_selector_index(rows, identities))
        yield client
    selectors.reset_selector_index()


def test_a_catalog_id_falls_back_to_its_next_offering(catalog_client: TestClient) -> None:
    _create_user(catalog_client)
    calls: list[str] = []

    async def flaky(**kwargs: Any) -> ChatCompletion:
        calls.append(kwargs["model"])
        if kwargs["model"] == "openai:m1-a":
            raise _http_error(503)
        return _completion("m1-b")

    with patch("gateway.api.routes.chat.acompletion", new=flaky):
        resp = _chat(catalog_client, _CATALOG_ID)

    assert resp.status_code == 200, resp.text
    assert calls == ["openai:m1-a", "anthropic:m1-b"]
    assert resp.json()["model"] == _CATALOG_ID
    rows = _usage_rows(catalog_client)
    served = [r for r in rows if r["status"] == "success"]
    absorbed = [r for r in rows if r["status"] == "absorbed"]
    assert [(r["provider"], r["model"], r["attempt_position"], r["selection_reason"]) for r in served] == [
        ("anthropic", "m1-b", 2, "on_failure")
    ]
    assert served[0]["policy_name"] == _CATALOG_ID
    assert [(r["provider"], r["model"], r["attempt_position"]) for r in absorbed] == [("openai", "m1-a", 1)]


def test_a_catalog_id_every_offering_rejects_returns_the_rejection(catalog_client: TestClient) -> None:
    _create_user(catalog_client)
    calls: list[str] = []

    async def bad_request(**kwargs: Any) -> ChatCompletion:
        calls.append(kwargs["model"])
        raise _http_error(400)

    with patch("gateway.api.routes.chat.acompletion", new=bad_request):
        resp = _chat(catalog_client, _CATALOG_ID)

    assert resp.status_code == 400
    assert calls == ["openai:m1-a", "anthropic:m1-b"]


def test_a_catalog_id_reaches_the_offering_a_key_may_use(catalog_client: TestClient) -> None:
    _create_user(catalog_client)
    key_resp = catalog_client.post(
        f"{API_ROOT}/keys",
        json={"user_id": "test-user", "allowed_models": ["anthropic:m1-b"]},
        headers=HEADERS,
    )
    assert key_resp.status_code == 200, key_resp.text
    scoped = {API_KEY_HEADER: f"Bearer {key_resp.json()['key']}"}

    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion("m1-b"))) as mock:
        resp = catalog_client.post(
            f"{API_ROOT}/chat/completions",
            json={"model": _CATALOG_ID, "messages": [{"role": "user", "content": "hi"}]},
            headers=scoped,
        )

    assert resp.status_code == 200, resp.text
    assert _awaited_model(mock) == "anthropic:m1-b"
    assert [(r["model"], r["selection_reason"]) for r in _usage_rows(catalog_client)] == [("m1-b", "catalog")]


def test_a_stored_policy_may_name_a_catalog_id(catalog_client: TestClient) -> None:
    """A policy accepts the name a request accepts, and dispatches to the offering that name resolves to."""
    _create_user(catalog_client)
    created = catalog_client.post(
        f"{API_ROOT}/routing/policies",
        json={"name": "by-catalog-id", "spec": _spec(_CATALOG_ID, ["anthropic:claude-haiku-4-5"])},
        headers=HEADERS,
    )
    assert created.status_code == 200, created.text
    assert created.json()["spec"]["select"] == [{"default": _CATALOG_ID}]

    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion("m1-a"))) as mock:
        resp = _chat(catalog_client, "by-catalog-id")

    assert resp.status_code == 200, resp.text
    assert _awaited_model(mock) == "openai:m1-a"


def test_a_one_target_policy_on_a_catalog_id_resolves_on_a_non_completion_endpoint(catalog_client: TestClient) -> None:
    _create_user(catalog_client)
    created = catalog_client.post(
        f"{API_ROOT}/routing/policies", json={"name": "embed", "spec": _spec(_CATALOG_ID)}, headers=HEADERS
    )
    assert created.status_code == 200, created.text
    embedding_response = CreateEmbeddingResponse(
        data=[Embedding(embedding=[0.1, 0.2], index=0, object="embedding")],
        model="m1-a",
        object="list",
        usage=Usage(prompt_tokens=5, total_tokens=5),
    )

    with patch(
        "gateway.api.routes.embeddings.aembedding", new_callable=AsyncMock, return_value=embedding_response
    ) as mock:
        resp = catalog_client.post(
            f"{API_ROOT}/embeddings", json={"model": "embed", "input": "hello", "user": "test-user"}, headers=HEADERS
        )

    assert resp.status_code == 200, resp.text
    assert mock.await_args is not None
    assert (mock.await_args.kwargs["provider"], mock.await_args.kwargs["model"]) == ("openai", "m1-a")
    assert resp.json()["model"] == "embed"


def test_a_stored_policy_may_not_name_an_id_the_catalog_does_not_know(catalog_client: TestClient) -> None:
    refused = catalog_client.post(
        f"{API_ROOT}/routing/policies",
        json={"name": "by-unknown-id", "spec": _spec("acme/m2")},
        headers=HEADERS,
    )
    assert refused.status_code == 400, refused.text
    assert "acme" in refused.json()["detail"]


_LEGACY_ID = "openai/gpt-x"
_SOLO_ID = "openai/gpt-solo"


@pytest.fixture
def legacy_catalog_client(routing_config: GatewayConfig, monkeypatch: pytest.MonkeyPatch) -> Generator[TestClient]:
    """``openai/gpt-x`` is the legacy spelling of ``openai:gpt-x`` and the catalog ID of a model Azure also serves.

    The index ranks Azure first, so a plan led by ``openai:gpt-x`` follows the name rather than the ranking.
    """

    async def _idle(*_args: Any, **_kwargs: Any) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr("gateway.main.run_selector_index_refresher", _idle)
    config = routing_config.model_copy(
        update={
            "providers": {
                **routing_config.providers,
                "azure": {
                    "provider_type": "azureopenai",
                    "api_key": "sk-azure",
                    "api_base": "https://example.openai.azure.com",
                },
            }
        }
    )
    rows = [
        selectors.OfferingRow("azure:gpt-x", "azure", "azureopenai", 1.0),
        selectors.OfferingRow("openai:gpt-x", "openai", "openai", None),
        selectors.OfferingRow("openai:gpt-solo", "openai", "openai", 1.0),
    ]
    identities = {
        _LEGACY_ID: (_LEGACY_ID, ("azure:gpt-x", "openai:gpt-x")),
        _SOLO_ID: (_SOLO_ID, ("openai:gpt-solo",)),
    }
    for client in build_test_client(config):
        selectors.set_selector_index(selectors.build_selector_index(rows, identities))
        yield client
    selectors.reset_selector_index()


def _openai_unavailable(calls: list[str]) -> Any:
    async def dispatch(**kwargs: Any) -> ChatCompletion:
        calls.append(kwargs["model"])
        if kwargs["model"].startswith("openai:"):
            raise _http_error(503)
        return _completion("gpt-x")

    return dispatch


def test_a_legacy_spelling_of_a_catalog_id_falls_back_after_the_offering_it_names(
    legacy_catalog_client: TestClient,
) -> None:
    _create_user(legacy_catalog_client)
    calls: list[str] = []

    with patch("gateway.api.routes.chat.acompletion", new=_openai_unavailable(calls)):
        resp = _chat(legacy_catalog_client, _LEGACY_ID)

    assert resp.status_code == 200, resp.text
    assert calls == ["openai:gpt-x", "azureopenai:gpt-x"]
    assert resp.json()["model"] == _LEGACY_ID
    rows = _usage_rows(legacy_catalog_client)
    served = [r for r in rows if r["status"] == "success"]
    absorbed = [r for r in rows if r["status"] == "absorbed"]
    assert [(r["provider"], r["model"], r["attempt_position"], r["selection_reason"]) for r in served] == [
        ("azure", "gpt-x", 2, "on_failure")
    ]
    assert served[0]["policy_name"] == _LEGACY_ID
    assert [(r["provider"], r["model"], r["attempt_position"]) for r in absorbed] == [("openai", "gpt-x", 1)]


def test_a_legacy_spelling_of_a_catalog_id_is_served_by_the_offering_it_names(
    legacy_catalog_client: TestClient,
) -> None:
    _create_user(legacy_catalog_client)

    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion("gpt-x"))) as mock:
        resp = _chat(legacy_catalog_client, _LEGACY_ID)

    assert resp.status_code == 200, resp.text
    assert _awaited_model(mock) == "openai:gpt-x"
    assert [(r["provider"], r["selection_reason"], r["policy_name"]) for r in _usage_rows(legacy_catalog_client)] == [
        ("openai", "catalog", _LEGACY_ID)
    ]


def test_the_colon_spelling_of_an_offering_never_falls_back(legacy_catalog_client: TestClient) -> None:
    _create_user(legacy_catalog_client)
    calls: list[str] = []

    with patch("gateway.api.routes.chat.acompletion", new=_openai_unavailable(calls)):
        resp = _chat(legacy_catalog_client, "openai:gpt-x")

    assert resp.status_code != 200
    assert calls == ["openai:gpt-x"]
    assert [r["policy_name"] for r in _usage_rows(legacy_catalog_client)] == [None]


def test_a_legacy_spelling_of_a_single_offering_model_never_falls_back(legacy_catalog_client: TestClient) -> None:
    _create_user(legacy_catalog_client)
    calls: list[str] = []

    with patch("gateway.api.routes.chat.acompletion", new=_openai_unavailable(calls)):
        resp = _chat(legacy_catalog_client, _SOLO_ID)

    assert resp.status_code != 200
    assert calls == ["openai:gpt-solo"]
    assert [r["policy_name"] for r in _usage_rows(legacy_catalog_client)] == [None]


def test_a_legacy_spelling_gains_no_offering_the_keys_allow_list_excludes(legacy_catalog_client: TestClient) -> None:
    _create_user(legacy_catalog_client)
    key_resp = legacy_catalog_client.post(
        f"{API_ROOT}/keys",
        json={"user_id": "test-user", "allowed_models": ["openai:gpt-x"]},
        headers=HEADERS,
    )
    assert key_resp.status_code == 200, key_resp.text
    calls: list[str] = []

    with patch("gateway.api.routes.chat.acompletion", new=_openai_unavailable(calls)):
        resp = legacy_catalog_client.post(
            f"{API_ROOT}/chat/completions",
            json={"model": _LEGACY_ID, "messages": [{"role": "user", "content": "hi"}]},
            headers={API_KEY_HEADER: f"Bearer {key_resp.json()['key']}"},
        )

    assert resp.status_code != 200
    assert calls == ["openai:gpt-x"]


def _cap_anthropic_spend(client: TestClient) -> None:
    """Price the anthropic fallback, and give a workspace budget narrowed to anthropic no room for it."""
    priced = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "anthropic:claude-haiku-4-5",
            "input_price_per_million": 1.0,
            "output_price_per_million": 5.0,
        },
        headers=HEADERS,
    )
    assert priced.status_code == 200, priced.text
    created = client.post(
        f"{API_ROOT}/scoped-budgets",
        json={
            "scope_type": "workspace",
            "scope_id": _a_workspace_id(client, HEADERS),
            "provider_key_id": "anthropic",
            "budget_id": _a_budget_id(client, HEADERS, max_budget=0.000001),
        },
        headers=HEADERS,
    )
    assert created.status_code == 200, created.text


def test_a_fallback_is_skipped_when_its_providers_cap_is_full(client: TestClient) -> None:
    """A cap narrowed to the fallback's provider binds the fallback, though the head's provider has none."""
    _create_user(client)
    _cap_anthropic_spend(client)
    calls: list[str] = []

    async def flaky(**kwargs: Any) -> ChatCompletion:
        calls.append(kwargs["model"])
        if kwargs["model"] == "openai:gpt-5-mini":
            raise _http_error(503)
        return _completion("gpt-5-nano")

    with patch("gateway.api.routes.chat.acompletion", new=flaky):
        resp = _chat(client, "fast_three")

    assert resp.status_code == 200, resp.text
    assert calls == ["openai:gpt-5-mini", "openai:gpt-5-nano"]
    assert [r["model"] for r in _usage_rows(client) if r["status"] == "success"] == ["gpt-5-nano"]


def test_a_failure_before_a_skipped_last_fallback_is_logged_once(client: TestClient) -> None:
    """The head's failure is not absorbed by a fallback that was never sent the request."""
    _create_user(client)
    _cap_anthropic_spend(client)

    async def flaky(**kwargs: Any) -> ChatCompletion:
        if kwargs["model"] == "openai:gpt-5-mini":
            raise _http_error(503)
        return _completion("claude-haiku-4-5")

    with patch("gateway.api.routes.chat.acompletion", new=flaky):
        resp = _chat(client, "fast")

    assert resp.status_code == 502, resp.text
    head_rows = [r for r in _usage_rows(client) if r["model"] == "gpt-5-mini"]
    assert [r["status"] for r in head_rows] == ["error"]


def test_a_streamed_fallback_is_skipped_when_its_providers_cap_is_full(client: TestClient) -> None:
    _create_user(client)
    _cap_anthropic_spend(client)
    calls: list[str] = []

    async def flaky_stream(**kwargs: Any) -> Any:
        calls.append(kwargs["model"])
        if kwargs["model"] == "openai:gpt-5-mini":
            raise _http_error(503)

        async def chunks() -> Any:
            from any_llm.types.completion import ChatCompletionChunk, ChoiceDelta, ChunkChoice

            yield ChatCompletionChunk(
                id="c1",
                choices=[ChunkChoice(delta=ChoiceDelta(content="hi"), index=0, finish_reason=None)],
                created=0,
                model="gpt-5-nano",
                object="chat.completion.chunk",
                usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

        return chunks()

    with patch("gateway.api.routes.chat.acompletion", new=flaky_stream):
        resp = _chat(client, "fast_three", stream=True)

    assert resp.status_code == 200, resp.text
    assert calls == ["openai:gpt-5-mini", "openai:gpt-5-nano"]


def test_automatic_routing_prices_output_before_reserving(catalog_client: TestClient) -> None:
    """Selection includes output cost and records usage against the chosen offering."""
    _create_user(catalog_client)
    for key, input_rate, output_rate in [("openai:m1-a", 1, 20), ("anthropic:m1-b", 3, 1)]:
        response = catalog_client.post(
            f"{API_ROOT}/pricing",
            json={"model_key": key, "input_price_per_million": input_rate, "output_price_per_million": output_rate},
            headers=HEADERS,
        )
        assert response.status_code in (200, 201), response.text
    mock = AsyncMock(return_value=_completion("m1-b"))
    with patch("gateway.api.routes.chat.acompletion", new=mock):
        response = _chat(catalog_client, _CATALOG_ID, max_tokens=1000)
    assert response.status_code == 200, response.text
    assert _awaited_model(mock) == "anthropic:m1-b"
    rows = _usage_rows(catalog_client)
    assert len(rows) == 1
    assert rows[0]["attempt_position"] == 1
    assert rows[0]["cost"] == pytest.approx(0.000035)
    assert rows[0]["selection_reason"] == "catalog"


@pytest.mark.parametrize("country,expected", [("US", "openai:m1-a"), ("PT", "anthropic:m1-b")])
def test_automatic_routing_prefers_the_users_region(catalog_client: TestClient, country: str, expected: str) -> None:
    """A configured trusted country header selects the corresponding regional offering."""
    from gateway.core.settings.routing import AutomaticRouting

    _create_user(catalog_client)
    cast(FastAPI, catalog_client.app).state.config.automatic_routing = AutomaticRouting.model_validate(
        {
            "country_header": "Trusted-Country",
            "offerings": {"openai": {"region": "us"}, "anthropic": {"region": "eu"}},
        }
    )
    mock = AsyncMock(return_value=_completion("m1"))
    with patch("gateway.api.routes.chat.acompletion", new=mock):
        response = catalog_client.post(
            f"{API_ROOT}/chat/completions",
            json={"model": _CATALOG_ID, "messages": [{"role": "user", "content": "hi"}], "user": "test-user"},
            headers={**HEADERS, "Trusted-Country": country},
        )
    assert response.status_code == 200, response.text
    assert _awaited_model(mock) == expected


@pytest.mark.parametrize("stream", [False, True])
def test_automatic_routing_learns_from_failover_and_releases_load(catalog_client: TestClient, stream: bool) -> None:
    """A successful fallback keeps the session after recovery and releases load in both response modes."""
    from gateway.services.routing import AutomaticRouter

    _create_user(catalog_client)
    now = [100.0]
    cast(FastAPI, catalog_client.app).state.automatic_router = AutomaticRouter(clock=lambda: now[0])
    calls: list[str] = []

    async def dispatch(**kwargs: Any) -> Any:
        """Fail the first offering and complete the fallback in the requested response mode."""
        calls.append(kwargs["model"])
        if kwargs["model"] == "openai:m1-a":
            raise _http_error(429)
        if not stream:
            return _completion("m1-b")

        async def chunks() -> Any:
            """Yield a completed provider stream with usage for settlement assertions."""
            from any_llm.types.completion import ChatCompletionChunk, ChoiceDelta, ChunkChoice

            yield ChatCompletionChunk(
                id="c1",
                choices=[ChunkChoice(delta=ChoiceDelta(content="hi"), index=0, finish_reason="stop")],
                created=0,
                model="m1-b",
                object="chat.completion.chunk",
                usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

        return chunks()

    with patch("gateway.api.routes.chat.acompletion", new=dispatch):
        first = _session_chat(catalog_client, stream=stream)
        now[0] += 30  # The original provider has recovered; the session stays on its fallback.
        second = _session_chat(catalog_client, stream=stream)
    assert first.status_code == second.status_code == 200
    assert calls == ["openai:m1-a", "anthropic:m1-b", "anthropic:m1-b"]
    assert all(
        health.active == 0 for health in cast(FastAPI, catalog_client.app).state.automatic_router.health.values()
    )


def test_automatic_routing_can_be_disabled(catalog_client: TestClient) -> None:
    """Disabling automatic routing preserves catalog order without creating feedback state."""
    _create_user(catalog_client)
    cast(FastAPI, catalog_client.app).state.config.automatic_routing.enabled = False
    mock = AsyncMock(return_value=_completion("m1-a"))
    with patch("gateway.api.routes.chat.acompletion", new=mock):
        response = _chat(catalog_client, _CATALOG_ID)
    assert response.status_code == 200
    assert _awaited_model(mock) == "openai:m1-a"
    assert cast(FastAPI, catalog_client.app).state.automatic_router is None


def _session_chat(
    client: TestClient, *, session: str = "conversation", region: str | None = None, stream: bool = False
) -> Any:
    """Send a catalog chat with an explicit conversation ID and optional region preference."""
    headers = {**HEADERS, "Otari-Conversation-Id": session}
    if region:
        headers["Otari-Region"] = region
    return client.post(
        f"{API_ROOT}/chat/completions",
        json={
            "model": _CATALOG_ID,
            "messages": [{"role": "user", "content": "hi"}],
            "user": "test-user",
            "stream": stream,
        },
        headers=headers,
    )


def _price_catalog(client: TestClient, *, openai: float, anthropic: float) -> None:
    """Set both token rates for each catalog offering through the pricing API."""
    for model, price in [("openai:m1-a", openai), ("anthropic:m1-b", anthropic)]:
        response = client.post(
            f"{API_ROOT}/pricing",
            json={"model_key": model, "input_price_per_million": price, "output_price_per_million": price},
            headers=HEADERS,
        )
        assert response.status_code in (200, 201), response.text


def test_sticky_session_survives_price_change_but_new_sessions_reconsider(catalog_client: TestClient) -> None:
    """Existing sessions keep an eligible provider while new or unbound calls reconsider price."""
    _create_user(catalog_client)
    _price_catalog(catalog_client, openai=1, anthropic=2)
    mock = AsyncMock(return_value=_completion("m1"))
    with patch("gateway.api.routes.chat.acompletion", new=mock):
        assert _session_chat(catalog_client).status_code == 200
        _price_catalog(catalog_client, openai=20, anthropic=2)
        assert _session_chat(catalog_client).status_code == 200
        assert _session_chat(catalog_client, session="new-conversation").status_code == 200
        assert _chat(catalog_client, _CATALOG_ID).status_code == 200
    assert [c.kwargs["model"] for c in mock.await_args_list] == [
        "openai:m1-a",
        "openai:m1-a",
        "anthropic:m1-b",
        "anthropic:m1-b",
    ]


@pytest.mark.parametrize("signal", ["harness session", "prompt cache key", "opening messages"])
def test_a_conversation_without_a_conversation_id_keeps_its_provider(catalog_client: TestClient, signal: str) -> None:
    """A harness's session header, the caller's cache key, or else the opening messages keep a conversation together."""
    _create_user(catalog_client)
    _price_catalog(catalog_client, openai=1, anthropic=2)

    def turn(session: str) -> Any:
        body: dict[str, Any] = {
            "model": _CATALOG_ID,
            "messages": [{"role": "user", "content": "hi"}],
            "user": "test-user",
        }
        headers = dict(HEADERS)
        if signal == "harness session":
            headers["x-opencode-session-id"] = session
        elif signal == "prompt cache key":
            body["prompt_cache_key"] = session
        else:
            body["messages"] = [
                {"role": "system", "content": "You are a coding agent."},
                {"role": "user", "content": session},
            ]
        return catalog_client.post(f"{API_ROOT}/chat/completions", json=body, headers=headers)

    mock = AsyncMock(return_value=_completion("m1"))
    with patch("gateway.api.routes.chat.acompletion", new=mock):
        assert turn("ses_1").status_code == 200
        _price_catalog(catalog_client, openai=20, anthropic=2)
        assert turn("ses_1").status_code == 200
        assert turn("ses_2").status_code == 200
    assert [c.kwargs["model"] for c in mock.await_args_list] == ["openai:m1-a", "openai:m1-a", "anthropic:m1-b"]


def test_a_messages_prompt_cache_key_keeps_its_provider(catalog_client: TestClient) -> None:
    """The Messages route keeps turns sharing a ``prompt_cache_key`` together, as chat completions does."""
    _create_user(catalog_client)
    _price_catalog(catalog_client, openai=1, anthropic=2)

    def turn(key: str) -> Any:
        body = {
            "model": _CATALOG_ID,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": key}],
            "metadata": {"user_id": "test-user"},
            "prompt_cache_key": "conversation",
        }
        return catalog_client.post(f"{API_ROOT}/messages", json=body, headers=HEADERS)

    mock = AsyncMock(return_value=_message_response())
    with patch("gateway.api.routes.messages.amessages", new=mock):
        assert turn("first").status_code == 200
        _price_catalog(catalog_client, openai=20, anthropic=2)
        assert turn("second").status_code == 200
    assert [c.kwargs["model"] for c in mock.await_args_list] == ["openai:m1-a", "openai:m1-a"]


def test_a_messages_opening_keeps_its_provider(catalog_client: TestClient) -> None:
    """The Messages route digests its separate ``system`` with the first message, as chat completions does."""
    _create_user(catalog_client)
    _price_catalog(catalog_client, openai=1, anthropic=2)

    def turn(system: str, messages: list[dict[str, Any]]) -> Any:
        body = {
            "model": _CATALOG_ID,
            "max_tokens": 16,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": messages,
            "metadata": {"user_id": "test-user"},
        }
        return catalog_client.post(f"{API_ROOT}/messages", json=body, headers=HEADERS)

    opening = {"role": "user", "content": "Fix the bug."}
    later = [opening, {"role": "assistant", "content": "Done."}, {"role": "user", "content": "Now test it."}]
    mock = AsyncMock(return_value=_message_response())
    with patch("gateway.api.routes.messages.amessages", new=mock):
        assert turn("You are a coding agent.", [opening]).status_code == 200
        _price_catalog(catalog_client, openai=20, anthropic=2)
        assert turn("You are a coding agent.", later).status_code == 200
        # Other instructions open another conversation, which the new prices send elsewhere.
        assert turn("You are a reviewer.", [opening]).status_code == 200
    assert [c.kwargs["model"] for c in mock.await_args_list] == ["openai:m1-a", "openai:m1-a", "anthropic:m1-b"]


@contextmanager
def _answering_responses(calls: list[str]) -> Generator[None]:
    """Answer every Responses call, native or bridged, recording the offering each went to."""

    async def answer(**kwargs: Any) -> Any:
        from any_llm.types.responses import Response as ProviderResponse

        calls.append(f"{kwargs['provider'].value}:{kwargs['model']}")
        return ProviderResponse.model_construct(
            id="resp-1", object="response", created_at=0, model="m1", output=[], usage=None
        )

    with (
        patch("gateway.api.routes.responses.aresponses", new=answer),
        patch("gateway.services.inference._responses_bridge.aresponses_via_chat_completions", new=answer),
    ):
        yield


def test_a_responses_opening_keeps_its_provider(catalog_client: TestClient) -> None:
    """The Responses route digests ``instructions`` with the first input item."""
    _create_user(catalog_client)
    _price_catalog(catalog_client, openai=1, anthropic=2)
    calls: list[str] = []

    def turn(instructions: str, items: list[dict[str, Any]]) -> Any:
        body = {"model": _CATALOG_ID, "instructions": instructions, "input": items, "user": "test-user"}
        return catalog_client.post(f"{API_ROOT}/responses", json=body, headers=HEADERS)

    opening = {"role": "user", "content": [{"type": "input_text", "text": "Fix the bug."}]}
    later = [
        opening,
        {"role": "assistant", "content": [{"type": "output_text", "text": "Done."}]},
        {"role": "user", "content": [{"type": "input_text", "text": "Now test it."}]},
    ]
    with _answering_responses(calls):
        assert turn("You are a coding agent.", [opening]).status_code == 200
        _price_catalog(catalog_client, openai=20, anthropic=2)
        assert turn("You are a coding agent.", later).status_code == 200
        assert turn("You are a reviewer.", [opening]).status_code == 200
    assert calls == ["openai:m1-a", "openai:m1-a", "anthropic:m1-b"]


@pytest.mark.parametrize("stored", [{"previous_response_id": "resp-0"}, {"conversation": "conv_0"}])
def test_a_responses_turn_on_stored_state_joins_no_opening(catalog_client: TestClient, stored: dict[str, str]) -> None:
    """A turn continuing stored state sends only its new input, which is no conversation's opening."""
    _create_user(catalog_client)
    _price_catalog(catalog_client, openai=1, anthropic=2)
    calls: list[str] = []
    body = {"model": _CATALOG_ID, "instructions": "You are a coding agent.", "input": "hi", "user": "test-user"}
    with _answering_responses(calls):
        assert catalog_client.post(f"{API_ROOT}/responses", json=body, headers=HEADERS).status_code == 200
        _price_catalog(catalog_client, openai=20, anthropic=2)
        continued = catalog_client.post(f"{API_ROOT}/responses", json={**body, **stored}, headers=HEADERS)
        assert continued.status_code == 200, continued.text
    assert calls == ["openai:m1-a", "anthropic:m1-b"]


def test_sticky_session_changes_region(catalog_client: TestClient) -> None:
    """An explicit region change moves the conversation to the matching offering."""
    from gateway.core.settings.routing import AutomaticRouting

    _create_user(catalog_client)
    cast(FastAPI, catalog_client.app).state.config.automatic_routing = AutomaticRouting.model_validate(
        {"offerings": {"openai": {"region": "us"}, "anthropic": {"region": "eu"}}}
    )
    mock = AsyncMock(return_value=_completion("m1"))
    with patch("gateway.api.routes.chat.acompletion", new=mock):
        assert _session_chat(catalog_client, region="us").status_code == 200
        assert _session_chat(catalog_client, region="eu").status_code == 200
    assert [c.kwargs["model"] for c in mock.await_args_list] == ["openai:m1-a", "anthropic:m1-b"]


@pytest.mark.parametrize("provider_only", [False, True])
def test_sticky_session_switches_when_its_budget_no_longer_fits(
    catalog_client: TestClient, provider_only: bool
) -> None:
    """Budget refusal moves affinity to an affordable fallback without leaving reserved spend."""
    _create_user(catalog_client)
    _price_catalog(catalog_client, openai=1, anthropic=2)
    mock = AsyncMock(return_value=_completion("m1"))
    with patch("gateway.api.routes.chat.acompletion", new=mock):
        assert _session_chat(catalog_client).status_code == 200
        _price_catalog(catalog_client, openai=100, anthropic=2)
        body = {
            "scope_type": "workspace",
            "scope_id": _a_workspace_id(catalog_client, HEADERS),
            "budget_id": _a_budget_id(catalog_client, HEADERS, max_budget=0.01),
        }
        if provider_only:
            body["provider_key_id"] = "openai"
        response = catalog_client.post(f"{API_ROOT}/scoped-budgets", json=body, headers=HEADERS)
        assert response.status_code == 200, response.text
        second = _session_chat(catalog_client)
        assert second.status_code == 200, second.text
        assert _session_chat(catalog_client).status_code == 200
    assert [c.kwargs["model"] for c in mock.await_args_list] == ["openai:m1-a", "anthropic:m1-b", "anthropic:m1-b"]
    ceilings = catalog_client.get(f"{API_ROOT}/scoped-budgets", headers=HEADERS).json()
    assert all(row["reserved_spend"] == 0 for row in ceilings)


def test_sticky_session_skips_rate_limited_provider(catalog_client: TestClient) -> None:
    """A model rate limit moves the conversation to its fallback for subsequent calls."""
    _create_user(catalog_client)
    response = catalog_client.post(
        f"{API_ROOT}/rate-limits",
        json={"name": "session-cap", "per": "model", "models": ["openai:m1-a"], "rpm": 1},
        headers=HEADERS,
    )
    assert response.status_code == 201, response.text
    mock = AsyncMock(return_value=_completion("m1"))
    with patch("gateway.api.routes.chat.acompletion", new=mock):
        for _ in range(3):
            response = _session_chat(catalog_client)
            assert response.status_code == 200, response.text
    assert [c.kwargs["model"] for c in mock.await_args_list] == ["openai:m1-a", "anthropic:m1-b", "anthropic:m1-b"]


def test_sticky_session_falls_back_while_provider_concurrency_is_full(catalog_client: TestClient) -> None:
    """A full concurrency slot permits fallback without leaking load or disabling explicit pins."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    _create_user(catalog_client)
    response = catalog_client.post(
        f"{API_ROOT}/rate-limits",
        json={"name": "session-concurrency", "per": "model", "models": ["openai:m1-a"], "max_concurrent": 1},
        headers=HEADERS,
    )
    assert response.status_code == 201, response.text
    calls: list[str] = []
    entered, release = Event(), Event()

    async def dispatch(**kwargs: Any) -> ChatCompletion:
        """Hold the second upstream call until released to exercise concurrent admission."""
        calls.append(kwargs["model"])
        if len(calls) == 2:
            entered.set()
            assert await asyncio.to_thread(release.wait, 10)
        return _completion("m1")

    with patch("gateway.api.routes.chat.acompletion", new=dispatch), ThreadPoolExecutor(max_workers=1) as pool:
        assert _session_chat(catalog_client).status_code == 200
        active = pool.submit(_session_chat, catalog_client)
        try:
            assert entered.wait(10)
            fallback = _session_chat(catalog_client)
            assert fallback.status_code == 200, fallback.text
        finally:
            release.set()
        assert active.result(timeout=10).status_code == 200
        assert _chat(catalog_client, "openai:m1-a").status_code == 200
    assert calls == ["openai:m1-a", "openai:m1-a", "anthropic:m1-b", "openai:m1-a"]
    assert all(h.active == 0 for h in cast(FastAPI, catalog_client.app).state.automatic_router.health.values())


def test_sticky_session_cannot_escape_a_full_shared_budget(catalog_client: TestClient) -> None:
    """Switching providers cannot bypass an exhausted shared budget or dispatch an unreserved call."""
    _create_user(catalog_client)
    _price_catalog(catalog_client, openai=1, anthropic=2)
    mock = AsyncMock(return_value=_completion("m1"))
    with patch("gateway.api.routes.chat.acompletion", new=mock):
        assert _session_chat(catalog_client).status_code == 200
        response = catalog_client.post(
            f"{API_ROOT}/scoped-budgets",
            json={
                "scope_type": "workspace",
                "scope_id": _a_workspace_id(catalog_client, HEADERS),
                "budget_id": _a_budget_id(catalog_client, HEADERS, max_budget=0.000001),
            },
            headers=HEADERS,
        )
        assert response.status_code == 200, response.text
        refused = _session_chat(catalog_client)
        assert refused.status_code == 403, refused.text
    assert mock.await_count == 1
    ceilings = catalog_client.get(f"{API_ROOT}/scoped-budgets", headers=HEADERS).json()
    assert all(row["reserved_spend"] == 0 for row in ceilings)
