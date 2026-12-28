"""Integration tests for the POST /api/v1/search endpoint.

The search tools are any-search's ``fake`` provider, which answers from its
options and echoes the request it got in ``raw``, so these exercise the route
and its rules without a network: auth, which tool and which key, the
workspace's policy, budget reservation and settlement, the LiteLLM mapping on a
provider without native equivalents, and the usage row that makes a search
visible in the Activity and Usage views. A Tavily organization key runs on
any-search's Tavily adapter, with the app's web provider client stubbed.
"""

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Generator, Sequence
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from gateway.api.deps import (
    get_api_key_service,
    get_unit_of_work,
    get_web_provider_client,
    get_workspace_web_search_policies,
)
from gateway.core.config import (
    API_KEY_HEADER,
    API_ROOT,
    COST_USD_HEADER,
    PRICING_SOURCE_HEADER,
    REQUEST_ID_HEADER,
    GatewayConfig,
    RateLimitRule,
)
from gateway.core.error_codes import ERROR_CODE_HEADER, USER_MISMATCH
from gateway.core.settings.pricing import PricingConfig
from gateway.exceptions.tools_exceptions import (
    SearchToolNotFoundError,
    WebSearchCredentialRefusedError,
    WebSearchPolicyResolutionFailedError,
    WebSearchPolicyResolutionFailure,
)
from gateway.inflight import InFlightRegistry
from gateway.log_config import logger as gateway_logger
from gateway.models.pricing import API_ORIGIN, OPERATOR_ORIGIN, OrganizationModelPricing
from gateway.models.tools import ResolvedWebSearchConfig, WebSearchCredential, WebTool, WebToolCredentialSource
from gateway.models.usage import UsageLog
from gateway.schemas.tools import SearchResponse
from gateway.services.secret_box import generate_secret_key
from gateway.services.tools import DirectSearch, DirectSearchResult

from .conftest import ALL_KEY_SCOPES, ALL_SERVICE_KEY_SCOPES, build_test_client

SEARCH_USAGE_LABEL = "/v1/search"

SEARCH_PAYLOAD: dict[str, Any] = {"query": "what is otari"}

# The fake provider's hits: one with a snippet and no page text, and one with both.
_HIT = {
    "url": "https://example.com/otari",
    "title": "Otari",
    "snippet": "An OpenAI-compatible LLM gateway.",
    "published": "2026-01-02T00:00:00Z",
}
_PAGE_HIT = {"url": "https://example.org/page", "title": "Page", "snippet": "short", "text": "The page text."}


def _search_tools() -> dict[str, dict[str, Any]]:
    return {
        "fake-search": {"provider": "fake", "timeout": 7, "options": {"hits": [_HIT], "cost": 0.007}},
        "fake-fast": {"provider": "fake", "options": {"hits": [_HIT, _PAGE_HIT]}},
    }


@pytest.fixture
def test_config(postgres_url: str) -> GatewayConfig:
    """Override the shared config with two configured search tools."""
    return GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        host="127.0.0.1",
        port=8000,
        auto_migrate=False,
        require_pricing=False,
        search_tools=_search_tools(),
    )


def _client_on(test_config: GatewayConfig, **updates: Any) -> Generator[TestClient]:
    yield from build_test_client(test_config.model_copy(update=updates))


def _keyed(client: TestClient, master_key_header: dict[str, str], user_id: str) -> dict[str, str]:
    assert client.post(f"{API_ROOT}/users", json={"user_id": user_id}, headers=master_key_header).status_code == 200
    key = client.post(
        f"{API_ROOT}/keys",
        json={"scopes": ALL_KEY_SCOPES, "key_name": user_id, "user_id": user_id},
        headers=master_key_header,
    )
    assert key.status_code == 200, key.text
    return {API_KEY_HEADER: f"Bearer {key.json()['key']}"}


def _search_rows(client: TestClient, headers: dict[str, str], user_id: str) -> list[dict[str, Any]]:
    """The user's search usage rows, from the admin view that exposes every column.

    ``/api/v1/users/{id}/usage`` omits ``counts_toward_budget``, which the refusal
    rows below have to assert on.
    """
    resp = client.get(
        f"{API_ROOT}/usage",
        params={"user_id": user_id, "endpoint": SEARCH_USAGE_LABEL},
        headers=headers,
    )
    assert resp.status_code == 200, resp.text
    return [dict(row) for row in resp.json()]


def _reached_the_provider(resp: Any) -> dict[str, Any]:
    """The request the fake provider got, which it echoes in ``raw``."""
    assert resp.status_code == 200, resp.text
    request: dict[str, Any] = resp.json()["raw"]["request"]
    return request


def test_search_requires_auth(client: TestClient) -> None:
    """POST /api/v1/search requires authentication."""
    resp = client.post(f"{API_ROOT}/search", json={**SEARCH_PAYLOAD, "search_tool_name": "fake-search"})
    assert resp.status_code == 401


def test_a_search_naming_another_user_is_refused_with_its_code(
    client: TestClient, api_key_header: dict[str, str]
) -> None:
    resp = client.post(
        f"{API_ROOT}/search",
        json={**SEARCH_PAYLOAD, "search_tool_name": "fake-search", "user": "someone-else"},
        headers=api_key_header,
    )

    assert resp.status_code == 403, resp.text
    assert resp.headers[ERROR_CODE_HEADER] == USER_MISMATCH
    assert resp.json()["code"] == USER_MISMATCH


def test_search_with_api_key(client: TestClient, api_key_header: dict[str, str]) -> None:
    """POST /api/v1/search returns LiteLLM's results for an authenticated key, without ``raw`` unless asked."""
    resp = client.post(
        f"{API_ROOT}/search",
        json={**SEARCH_PAYLOAD, "search_tool_name": "fake-search"},
        headers=api_key_header,
    )
    assert resp.status_code == 200
    # The fake reports what the call cost, which is what it settles at.
    assert (resp.headers[COST_USD_HEADER], resp.headers[PRICING_SOURCE_HEADER]) == ("0.007000", "reported")
    data = resp.json()
    assert data["object"] == "search"
    assert data["search_tool"] == "fake-search"
    assert data["results"] == [
        {
            "title": "Otari",
            "url": "https://example.com/otari",
            # A hit with no page text comes back with its snippet.
            "snippet": "An OpenAI-compatible LLM gateway.",
            # The fake gives no date string of its own, so the parsed date in ISO form.
            "date": "2026-01-02T00:00:00+00:00",
            "last_updated": None,
        }
    ]
    assert "raw" not in data


def test_include_raw_returns_the_providers_whole_response(client: TestClient, api_key_header: dict[str, str]) -> None:
    resp = client.post(
        f"{API_ROOT}/search/fake-search", json={**SEARCH_PAYLOAD, "include_raw": True}, headers=api_key_header
    )
    assert resp.status_code == 200, resp.text
    raw = resp.json()["raw"]
    assert raw["results"] == [_HIT]
    assert raw["request"]["max_results"] == 10


def test_search_by_path_selects_the_tool(client: TestClient, api_key_header: dict[str, str]) -> None:
    """POST /api/v1/search/{tool} runs against the tool named in the path."""
    resp = client.post(f"{API_ROOT}/search/fake-fast", json=SEARCH_PAYLOAD, headers=api_key_header)
    assert resp.status_code == 200
    assert resp.json()["search_tool"] == "fake-fast"
    assert [result["url"] for result in resp.json()["results"]] == [_HIT["url"], _PAGE_HIT["url"]]


def test_search_path_tool_wins_over_the_body(client: TestClient, api_key_header: dict[str, str]) -> None:
    """A search_tool_name in the body does not override the path segment."""
    resp = client.post(
        f"{API_ROOT}/search/fake-fast",
        json={**SEARCH_PAYLOAD, "search_tool_name": "fake-search"},
        headers=api_key_header,
    )
    assert resp.status_code == 200
    assert resp.json()["search_tool"] == "fake-fast"


def test_the_litellm_fields_on_a_provider_without_native_equivalents(
    client: TestClient, api_key_header: dict[str, str]
) -> None:
    """The count reaches the provider; the domain filter and the page budget are applied to the hits."""
    resp = client.post(
        f"{API_ROOT}/search/fake-fast",
        json={
            **SEARCH_PAYLOAD,
            "max_results": 3,
            "search_domain_filter": ["example.org"],
            "country": "US",
            "max_tokens_per_page": 1,
            "include_raw": True,
        },
        headers=api_key_header,
    )
    request = _reached_the_provider(resp)
    assert request["max_results"] == 3
    # No native equivalents, so nothing of the domain filter or the country is sent.
    assert not {"includeDomains", "excludeDomains", "userLocation"} & set(request["options"])
    (result,) = resp.json()["results"]
    assert result["url"] == _PAGE_HIT["url"]
    # The page text wins over the snippet, cut to one token's four characters.
    assert result["snippet"] == "The "


def test_a_count_above_20_reaches_the_provider(client: TestClient, api_key_header: dict[str, str]) -> None:
    """The endpoint sets no ceiling of its own (decision 65): this was a 422."""
    payload = {**SEARCH_PAYLOAD, "max_results": 50, "include_raw": True}
    resp = client.post(f"{API_ROOT}/search/fake-search", json=payload, headers=api_key_header)
    assert _reached_the_provider(resp)["max_results"] == 50


def test_search_ambiguous_tool_is_400(client: TestClient, api_key_header: dict[str, str]) -> None:
    """Omitting the tool name with several configured and no default is a client error."""
    resp = client.post(f"{API_ROOT}/search", json=SEARCH_PAYLOAD, headers=api_key_header)
    assert resp.status_code == 400
    assert resp.json()["detail"] == (
        "Several search tools are configured; name one in 'search_tool_name' or use "
        f"POST {API_ROOT}/search/{{tool}}. Available: fake-fast, fake-search."
    )


def test_search_unknown_tool_is_400(client: TestClient, api_key_header: dict[str, str]) -> None:
    """Naming a tool that is not configured is a client error."""
    resp = client.post(f"{API_ROOT}/search/nope", json=SEARCH_PAYLOAD, headers=api_key_header)
    assert resp.status_code == 400
    assert resp.json()["detail"] == "Unknown search tool 'nope'. Available: fake-fast, fake-search."


@pytest.fixture
def no_tools_client(test_config: GatewayConfig) -> Generator[TestClient]:
    yield from _client_on(test_config, search_tools={})


def test_no_configured_tools_names_every_route_in(
    no_tools_client: TestClient, master_key_header: dict[str, str]
) -> None:
    """The message named only config.yml, which a file-less deployment cannot follow (issue #601)."""
    headers = _keyed(no_tools_client, master_key_header, "no-tools")
    resp = no_tools_client.post(f"{API_ROOT}/search", json=SEARCH_PAYLOAD, headers=headers)
    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert detail.startswith("No search tools are configured.")
    assert "dashboard" in detail
    assert f"{API_ROOT}/search-tools" in detail
    assert "OTARI_CONFIG_YAML" in detail


@pytest.fixture
def no_tools_keyed_client(test_config: GatewayConfig, _secret_key: None) -> Generator[TestClient]:
    yield from _client_on(test_config, search_tools={})


def test_an_unnamed_call_runs_on_the_organizations_key_with_no_tool_of_the_deployments(
    no_tools_keyed_client: TestClient, master_key_header: dict[str, str]
) -> None:
    """A deployment with no search tool of its own, as otari.ai, still serves the organization's key."""
    client = no_tools_keyed_client
    headers = _keyed(client, master_key_header, "no-tools-org-key")
    _add_org_search_key(client, master_key_header, "tvly-org-secret")
    _price(client, master_key_header, "otari:web_search", 5000.0)
    seen = _provider_answers(client, _TAVILY_ANSWER)
    resp = client.post(f"{API_ROOT}/search", json={**SEARCH_PAYLOAD, "max_results": 2}, headers=headers)
    named = client.post(f"{API_ROOT}/search/tavily", json=SEARCH_PAYLOAD, headers=headers)

    assert resp.status_code == 200, resp.text
    assert (resp.headers[COST_USD_HEADER], resp.headers[PRICING_SOURCE_HEADER]) == ("0.005000", "deployment")
    assert resp.json()["search_tool"] == "web_search"
    assert resp.json()["results"][0]["url"] == "https://example.com/tavily"
    [request] = seen
    assert (request.url.host, request.headers["authorization"]) == ("api.tavily.com", "Bearer tvly-org-secret")
    sent = json.loads(request.content)
    # The key sends Tavily's own defaults, without the legacy settings' page text.
    assert sent["max_results"] == 2
    assert "include_raw_content" not in sent
    # Naming a tool means a tool of the deployment's, and it has none.
    assert named.status_code == 400
    assert named.json()["detail"].startswith("No search tools are configured.")
    rows = _search_rows(client, master_key_header, "no-tools-org-key")
    [served] = [row for row in rows if row["status"] == "success"]
    assert (served["model"], served["provider"]) == ("web_search", "tavily")
    assert served["cost"] == pytest.approx(0.005)


def test_an_unnamed_call_on_a_synthetic_key_runs_through_any_search_with_no_tool_of_the_deployments(
    no_tools_keyed_client: TestClient, master_key_header: dict[str, str]
) -> None:
    """A key on a library provider needs no tool of the deployment's either, and runs with its own key."""
    client = no_tools_keyed_client
    headers = _keyed(client, master_key_header, "no-tools-synthetic")
    created = client.post(
        f"{API_ROOT}/organizations/me/web-search-keys",
        json={"provider": "synthetic", "name": "ours", "api_key": "syn-org-secret"},
        headers=master_key_header,
    )
    assert created.status_code == 201, created.text
    starred = client.post(
        f"{API_ROOT}/organizations/me/web-search-keys/{created.json()['id']}/default", headers=master_key_header
    )
    assert starred.status_code == 200, starred.text
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        hits = [{"url": f"https://example.com/{n}", "title": "Synthetic", "text": "From Synthetic."} for n in range(3)]
        return httpx.Response(200, json={"results": hits})

    async def web_provider_client() -> AsyncIterator[httpx.AsyncClient]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as answering:
            yield answering

    client.app.dependency_overrides[get_web_provider_client] = web_provider_client  # type: ignore[attr-defined]
    resp = client.post(f"{API_ROOT}/search", json={**SEARCH_PAYLOAD, "max_results": 2}, headers=headers)

    assert resp.status_code == 200, resp.text
    assert resp.json()["search_tool"] == "web_search"
    assert len(resp.json()["results"]) == 2
    [request] = seen
    assert (request.url.host, request.url.path) == ("api.synthetic.new", "/v2/search")
    assert request.headers["authorization"] == "Bearer syn-org-secret"
    (row,) = _search_rows(client, master_key_header, "no-tools-synthetic")
    assert (row["model"], row["provider"]) == ("web_search", "synthetic")


def test_an_unnamed_call_runs_on_the_organizations_key_when_no_tool_is_the_default(
    client: TestClient, master_key_header: dict[str, str], _secret_key: None
) -> None:
    """Two tools and no default leave nothing to pick, but the key serves an unnamed call all the same."""
    headers = _keyed(client, master_key_header, "ambiguous-org-key")
    _add_org_search_key(client, master_key_header, "tvly-org-secret")
    seen = _provider_answers(client, _TAVILY_ANSWER)
    resp = client.post(f"{API_ROOT}/search", json=SEARCH_PAYLOAD, headers=headers)

    assert resp.status_code == 200, resp.text
    assert resp.json()["search_tool"] == "web_search"
    assert [request.url.host for request in seen] == ["api.tavily.com"]


def test_web_access_turned_off_refuses_a_call_the_organizations_key_would_serve(
    no_tools_client: TestClient, master_key_header: dict[str, str]
) -> None:
    client = no_tools_client
    headers = _keyed(client, master_key_header, "no-tools-disabled")
    key = WebSearchCredential(provider="tavily", source=WebToolCredentialSource.ORG, api_key="tvly-k")
    _stub_policy(client, _policy(enabled=False, credential=key))
    seen = _provider_answers(client, _TAVILY_ANSWER)
    resp = client.post(f"{API_ROOT}/search", json=SEARCH_PAYLOAD, headers=headers)

    assert resp.status_code == 403
    assert seen == []
    (row,) = _search_rows(client, master_key_header, "no-tools-disabled")
    assert (row["model"], row["provider"], row["status_code"]) == ("unknown", None, 403)


def test_a_policy_that_cannot_be_read_after_a_failed_pick_is_a_503_naming_no_tool(
    no_tools_client: TestClient, master_key_header: dict[str, str]
) -> None:
    """Whether the organization's key could serve the call is unknown, so the 503 answers rather than the 400."""
    client = no_tools_client
    headers = _keyed(client, master_key_header, "no-tools-unreadable")
    client.app.dependency_overrides[get_workspace_web_search_policies] = _UnreadablePolicy  # type: ignore[attr-defined]
    resp = client.post(f"{API_ROOT}/search", json=SEARCH_PAYLOAD, headers=headers)

    assert resp.status_code == 503, resp.text
    (row,) = _search_rows(client, master_key_header, "no-tools-unreadable")
    assert (row["model"], row["provider"], row["status_code"]) == ("unknown", None, 503)


def test_a_misconfigured_default_answers_before_the_workspaces_policy_is_read(
    keyless_client: TestClient, master_key_header: dict[str, str]
) -> None:
    """Only a pick that found nothing waits for the policy; a tool that cannot run is the operator's to fix."""
    client = keyless_client
    headers = _keyed(client, master_key_header, "misconfigured-default")
    key = WebSearchCredential(provider="tavily", source=WebToolCredentialSource.ORG, api_key="tvly-k")
    stub = _stub_policy(client, _policy(enabled=False, credential=key))
    resp = client.post(f"{API_ROOT}/search", json=SEARCH_PAYLOAD, headers=headers)

    assert resp.status_code == 400
    assert resp.json()["detail"] == "Search tool 'exa' is not configured correctly."
    assert stub.asked == []


def test_a_key_whose_provider_cannot_search_leaves_the_no_tools_refusal(
    no_tools_client: TestClient, master_key_header: dict[str, str]
) -> None:
    client = no_tools_client
    headers = _keyed(client, master_key_header, "no-tools-unknown-provider")
    key = WebSearchCredential(provider="not-a-provider", source=WebToolCredentialSource.ORG, api_key="k")
    _stub_policy(client, _policy(credential=key))
    resp = client.post(f"{API_ROOT}/search", json=SEARCH_PAYLOAD, headers=headers)

    assert resp.status_code == 400
    assert resp.json()["detail"].startswith("No search tools are configured.")


@pytest.fixture(params=[None, "none", "gone"])
def one_tool_client(request: pytest.FixtureRequest, test_config: GatewayConfig) -> Generator[TestClient]:
    """One tool, with no default, ``none``, or a default that names no instance."""
    tools = {"fake-fast": _search_tools()["fake-fast"]}
    yield from _client_on(test_config, search_tools=tools, web_search_default_tool=request.param)


def test_an_unnamed_call_runs_on_the_only_tool(one_tool_client: TestClient, master_key_header: dict[str, str]) -> None:
    """``none`` concerns the in-loop tool only, and a default naming no instance counts as unset."""
    headers = _keyed(one_tool_client, master_key_header, "one-tool")
    resp = one_tool_client.post(f"{API_ROOT}/search", json=SEARCH_PAYLOAD, headers=headers)
    assert resp.status_code == 200, resp.text
    assert resp.json()["search_tool"] == "fake-fast"


@pytest.fixture
def default_tool_client(test_config: GatewayConfig, _secret_key: None) -> Generator[TestClient]:
    yield from _client_on(test_config, web_search_default_tool="fake-search")


def test_an_unnamed_call_runs_on_the_deployments_default(
    default_tool_client: TestClient, master_key_header: dict[str, str]
) -> None:
    headers = _keyed(default_tool_client, master_key_header, "default-tool")
    resp = default_tool_client.post(f"{API_ROOT}/search", json=SEARCH_PAYLOAD, headers=headers)
    assert resp.status_code == 200, resp.text
    assert resp.json()["search_tool"] == "fake-search"


def test_search_master_key_requires_user(client: TestClient, master_key_header: dict[str, str]) -> None:
    """POST /api/v1/search with the master key requires a 'user' field."""
    resp = client.post(f"{API_ROOT}/search/fake-search", json=SEARCH_PAYLOAD, headers=master_key_header)
    assert resp.status_code == 400
    assert "user" in resp.json()["detail"].lower()


def test_search_master_key_with_user(
    client: TestClient,
    master_key_header: dict[str, str],
    test_user: dict[str, Any],
) -> None:
    """POST /api/v1/search with the master key plus a user field succeeds."""
    payload = {**SEARCH_PAYLOAD, "user": test_user["user_id"]}
    resp = client.post(f"{API_ROOT}/search/fake-search", json=payload, headers=master_key_header)
    assert resp.status_code == 200


def test_search_provider_error_is_502(client: TestClient, api_key_header: dict[str, str]) -> None:
    """An upstream failure surfaces as 502 without the provider's own words."""
    payload = {**SEARCH_PAYLOAD, "provider_options": {"error": "INVALID_API_KEY", "error_status": 401}}
    resp = client.post(f"{API_ROOT}/search/fake-search", json=payload, headers=api_key_header)
    assert resp.status_code == 502
    assert COST_USD_HEADER not in resp.headers, "a failed call is refunded, so it names no cost"
    detail = resp.json()["detail"]
    assert "INVALID_API_KEY" not in detail
    assert "provider" in detail.lower()


_FAILURE_HEADERS = ("Otari-Error-Provider", "Otari-Error-Status", "Otari-Error-Tag", "Otari-Error-Retryable")


@pytest.mark.parametrize(
    ("options", "fields"),
    [
        pytest.param({"error": "http_error", "error_status": 503}, ("fake", "503", "http_error", "true"), id="5xx"),
        pytest.param({"error": "rate_limited", "error_status": 429}, ("fake", "429", "rate_limited", "true"), id="429"),
        pytest.param(
            {"error": "INVALID_API_KEY", "error_status": 401}, ("fake", "401", "INVALID_API_KEY", "false"), id="401"
        ),
        pytest.param({"error": "timeout"}, ("fake", None, "timeout", "true"), id="timeout"),
        pytest.param({"in_body_error": "quota"}, ("fake", None, "quota", "false"), id="inside-a-200"),
        pytest.param(
            {"error": "unexpected_response", "error_status": 200},
            ("fake", None, "unexpected_response", "false"),
            id="an-unreadable-200",
        ),
    ],
)
def test_a_provider_failure_carries_its_safe_fields_as_headers(
    client: TestClient, api_key_header: dict[str, str], options: dict[str, Any], fields: tuple[str | None, ...]
) -> None:
    """Decision 67: the provider, its HTTP status, the tag and whether a retry may help; the detail stays generic."""
    payload = {**SEARCH_PAYLOAD, "provider_options": options}
    resp = client.post(f"{API_ROOT}/search/fake-search", json=payload, headers=api_key_header)
    assert resp.status_code == 502
    assert tuple(resp.headers.get(name) for name in _FAILURE_HEADERS) == fields
    assert set(resp.json()) == {"detail"}


def test_a_refusal_before_the_provider_carries_no_failure_headers(
    client: TestClient, api_key_header: dict[str, str]
) -> None:
    resp = client.post(f"{API_ROOT}/search/nope", json=SEARCH_PAYLOAD, headers=api_key_header)
    assert resp.status_code == 400
    assert not {name.lower() for name in _FAILURE_HEADERS} & set(resp.headers)


def test_an_error_inside_a_successful_answer_is_a_502(client: TestClient, api_key_header: dict[str, str]) -> None:
    payload = {**SEARCH_PAYLOAD, "provider_options": {"in_body_error": "quota"}}
    resp = client.post(f"{API_ROOT}/search/fake-search", json=payload, headers=api_key_header)
    assert resp.status_code == 502


def test_a_provider_exceptions_text_never_reaches_the_caller_or_the_usage_row(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A provider that raises with the query in its message, as a careless adapter might (design section 7)."""
    sentinel = "sentinel-query-7f3a"
    payload = {"query": sentinel, "provider_options": {"leak_query": True}}
    with caplog.at_level(logging.ERROR):
        resp = client.post(f"{API_ROOT}/search/fake-search", json=payload, headers=api_key_header)
    assert resp.status_code == 502
    assert sentinel not in resp.text
    (row,) = _search_rows(client, master_key_header, api_key_obj["user_id"])
    assert row["error_message"] == "RuntimeError"
    assert sentinel not in caplog.text


def test_search_empty_query_is_422(client: TestClient, api_key_header: dict[str, str]) -> None:
    resp = client.post(f"{API_ROOT}/search/fake-search", json={"query": ""}, headers=api_key_header)
    assert resp.status_code == 422


def test_search_rejects_a_country_that_is_not_a_two_letter_code(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    payload = {**SEARCH_PAYLOAD, "country": "United States"}
    resp = client.post(f"{API_ROOT}/search/fake-search", json=payload, headers=api_key_header)
    assert resp.status_code == 422


@pytest.mark.parametrize(
    "field", [{"include_raw": ["not", "a", "boolean"]}, {"provider_options": ["not", "an", "object"]}]
)
def test_a_malformed_new_field_is_a_request_validation_422(
    client: TestClient, api_key_header: dict[str, str], field: dict[str, Any]
) -> None:
    resp = client.post(f"{API_ROOT}/search/fake-search", json={**SEARCH_PAYLOAD, **field}, headers=api_key_header)
    assert resp.status_code == 422
    assert resp.headers["Otari-Error-Code"] == "invalid_request"


def test_an_option_the_provider_does_not_take_is_a_400_naming_it(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    payload = {**SEARCH_PAYLOAD, "provider_options": {"numResultz": 3}}
    resp = client.post(f"{API_ROOT}/search/fake-search", json=payload, headers=api_key_header)
    assert resp.status_code == 400
    assert "numResultz" in resp.json()["detail"]
    (row,) = _search_rows(client, master_key_header, api_key_obj["user_id"])
    assert (row["model"], row["status_code"]) == ("fake-search", 400)


def test_an_operator_only_option_is_refused_from_a_request(client: TestClient, api_key_header: dict[str, str]) -> None:
    payload = {**SEARCH_PAYLOAD, "provider_options": {"account": "someone-else"}}
    resp = client.post(f"{API_ROOT}/search/fake-search", json=payload, headers=api_key_header)
    assert resp.status_code == 400
    assert "account" in resp.json()["detail"]


def test_a_cost_tier_is_refused_from_a_request_where_the_provider_reports_no_cost(
    client: TestClient, api_key_header: dict[str, str]
) -> None:
    payload = {**SEARCH_PAYLOAD, "provider_options": {"depth": "advanced"}}
    resp = client.post(f"{API_ROOT}/search/fake-search", json=payload, headers=api_key_header)
    assert resp.status_code == 400
    assert "option 'depth' is set only by the deployment" in resp.json()["detail"]


def test_provider_options_reach_the_provider_over_the_tools_own(
    client: TestClient, api_key_header: dict[str, str]
) -> None:
    payload = {**SEARCH_PAYLOAD, "provider_options": {"cost": 0.5}, "include_raw": True}
    resp = client.post(f"{API_ROOT}/search/fake-search", json=payload, headers=api_key_header)
    assert _reached_the_provider(resp)["options"]["cost"] == 0.5


def _default_workspace_id(client: TestClient, master_key_header: dict[str, str]) -> str:
    listed = client.get(f"{API_ROOT}/workspaces", headers=master_key_header)
    assert listed.status_code == 200
    workspace_id: str = listed.json()["data"][0]["id"]
    return workspace_id


def test_the_workspaces_provider_options_do_not_apply(
    client: TestClient, master_key_header: dict[str, str], api_key_header: dict[str, str]
) -> None:
    """Of the workspace's policy, only the switch and the result ceiling apply here (design G)."""
    workspace_id = _default_workspace_id(client, master_key_header)
    stored = client.put(
        f"{API_ROOT}/workspaces/{workspace_id}/web-search",
        json={"enabled": True, "provider_options": {"delay": 0.01, "cost": 9}},
        headers=master_key_header,
    )
    assert stored.status_code == 200, stored.text
    resp = client.post(
        f"{API_ROOT}/search/fake-search", json={**SEARCH_PAYLOAD, "include_raw": True}, headers=api_key_header
    )
    options = _reached_the_provider(resp)["options"]
    assert "delay" not in options
    assert options["cost"] == 0.007


def test_the_workspaces_result_ceiling_lowers_the_count(
    client: TestClient, master_key_header: dict[str, str], api_key_header: dict[str, str]
) -> None:
    workspace_id = _default_workspace_id(client, master_key_header)
    stored = client.put(
        f"{API_ROOT}/workspaces/{workspace_id}/web-search",
        json={"enabled": True, "max_results": 30},
        headers=master_key_header,
    )
    assert stored.status_code == 200, stored.text
    payload = {**SEARCH_PAYLOAD, "max_results": 50, "include_raw": True}
    resp = client.post(f"{API_ROOT}/search/fake-search", json=payload, headers=api_key_header)
    assert _reached_the_provider(resp)["max_results"] == 30


@pytest.fixture
def capped_tool_client(test_config: GatewayConfig) -> Generator[TestClient]:
    """A deployment whose search tool names a count of its own, 4."""
    tools = _search_tools()
    tools["fake-search"]["options"]["max_results"] = 4
    yield from _client_on(test_config, search_tools=tools)


@pytest.mark.parametrize(
    ("asked", "expected"),
    [
        pytest.param({"max_results": 50}, 4, id="a-higher-count"),
        pytest.param({"provider_options": {"max_results": 50}}, 4, id="a-higher-count-in-the-options"),
        pytest.param({"max_results": 2}, 2, id="a-lower-count"),
        pytest.param({}, 4, id="no-count"),
    ],
)
def test_a_tools_own_count_is_the_most_a_direct_search_asks_for(
    capped_tool_client: TestClient, master_key_header: dict[str, str], asked: dict[str, Any], expected: int
) -> None:
    headers = _keyed(capped_tool_client, master_key_header, "capped-tool")
    payload = {**SEARCH_PAYLOAD, **asked, "include_raw": True}
    resp = capped_tool_client.post(f"{API_ROOT}/search/fake-search", json=payload, headers=headers)
    assert _reached_the_provider(resp)["max_results"] == expected


def test_the_lower_of_a_tools_count_and_the_workspaces_ceiling_is_the_count(
    capped_tool_client: TestClient, master_key_header: dict[str, str]
) -> None:
    client = capped_tool_client
    headers = _keyed(client, master_key_header, "capped-twice")
    workspace_id = _default_workspace_id(client, master_key_header)
    payload = {**SEARCH_PAYLOAD, "max_results": 50, "include_raw": True}
    for ceiling, expected in ((3, 3), (30, 4)):
        stored = client.put(
            f"{API_ROOT}/workspaces/{workspace_id}/web-search",
            json={"enabled": True, "max_results": ceiling},
            headers=master_key_header,
        )
        assert stored.status_code == 200, stored.text
        resp = client.post(f"{API_ROOT}/search/fake-search", json=payload, headers=headers)
        assert _reached_the_provider(resp)["max_results"] == expected


def test_search_honors_the_keys_model_allowlist(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """A key restricted to models it may call cannot spend on an unlisted search tool."""
    client.post(f"{API_ROOT}/users", json={"user_id": "narrow-user"}, headers=master_key_header)
    key = client.post(
        f"{API_ROOT}/keys",
        json={
            "scopes": ALL_KEY_SCOPES,
            "key_name": "narrow-key",
            "user_id": "narrow-user",
            "allowed_models": ["openai:gpt-4o"],
        },
        headers=master_key_header,
    ).json()
    headers = {API_KEY_HEADER: f"Bearer {key['key']}"}

    denied = client.post(f"{API_ROOT}/search/fake-search", json=SEARCH_PAYLOAD, headers=headers)
    assert denied.status_code == 403

    # Naming the tool as <provider>:<tool> is what grants it.
    client.patch(
        f"{API_ROOT}/keys/{key['id']}",
        json={"allowed_models": ["openai:gpt-4o", "fake:fake-search"]},
        headers=master_key_header,
    )
    allowed = client.post(f"{API_ROOT}/search/fake-search", json=SEARCH_PAYLOAD, headers=headers)
    assert allowed.status_code == 200


def _key_with(client: TestClient, master_key_header: dict[str, str], user: dict[str, Any], **lists: Any) -> Any:
    """A key on a fresh user, the user and the key each carrying the lists given."""
    assert client.post(f"{API_ROOT}/users", json=user, headers=master_key_header).status_code == 200
    return client.post(
        f"{API_ROOT}/keys",
        json={"scopes": ALL_KEY_SCOPES, "key_name": user["user_id"], "user_id": user["user_id"], **lists},
        headers=master_key_header,
    )


def _search_as(client: TestClient, key: Any, tool: str = "fake-search") -> Any:
    headers = {API_KEY_HEADER: f"Bearer {key.json()['key']}"}
    return client.post(f"{API_ROOT}/search/{tool}", json=SEARCH_PAYLOAD, headers=headers)


def test_allowed_tools_grants_a_tool_to_a_key_restricted_to_models(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    key = _key_with(
        client,
        master_key_header,
        {"user_id": "tools-user"},
        allowed_models=["openai:gpt-4o"],
        allowed_tools=["fake-search"],
    )
    assert key.status_code == 200, key.text
    assert key.json()["allowed_tools"] == ["fake-search"]

    assert _search_as(client, key).status_code == 200
    refused = _search_as(client, key, "fake-fast")
    assert refused.status_code == 403
    assert "Search tool 'fake-fast' is not permitted" in refused.json()["detail"]


def test_an_empty_tool_list_refuses_every_tool_to_a_key_unrestricted_for_models(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    key = _key_with(client, master_key_header, {"user_id": "no-tools"}, allowed_tools=[])
    assert key.status_code == 200, key.text
    assert _search_as(client, key).status_code == 403


def test_a_key_inherits_its_users_tools_over_its_own_model_list(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    key = _key_with(
        client,
        master_key_header,
        {"user_id": "star-user", "allowed_tools": ["*"]},
        allowed_models=["openai:gpt-4o"],
    )
    assert key.status_code == 200, key.text
    assert key.json()["allowed_tools"] is None
    assert _search_as(client, key, "fake-fast").status_code == 200


@pytest.fixture
def models_client(test_config: GatewayConfig) -> Generator[TestClient]:
    """A model instance named like the fake tools' provider, as DeepSeek's models are named like its search."""
    yield from _client_on(test_config, providers={"fake": {"provider": "openai", "api_key": "sk-test-key"}})


def test_a_model_wildcard_grants_no_tool_and_the_refusal_says_so(
    models_client: TestClient, master_key_header: dict[str, str]
) -> None:
    """DeepSeek searches and serves models under one prefix, so ``deepseek:*`` grants its models alone."""
    key = _key_with(models_client, master_key_header, {"user_id": "glob-user"}, allowed_models=["fake:*"])
    assert key.status_code == 200, key.text

    denied = _search_as(models_client, key)
    assert denied.status_code == 403
    assert "A wildcard in allowed_models allows models only" in denied.json()["detail"]


def test_a_model_list_refuses_a_wildcard_that_can_grant_neither_a_model_nor_a_tool(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    """``fake`` names search tools and no model instance, so ``fake:*`` would grant nothing."""
    for entry in ("fake:*", "fake:fake-*", "fake:nope"):
        refused = _key_with(client, master_key_header, {"user_id": f"refused-{entry}"}, allowed_models=[entry])
        assert refused.status_code == 400, entry
        assert "name tools in allowed_tools" in refused.json()["detail"]
    # The deprecated grant is still written.
    legacy = _key_with(client, master_key_header, {"user_id": "legacy-entry"}, allowed_models=["fake:fake-search"])
    assert legacy.status_code == 200, legacy.text


def test_a_key_narrows_its_users_tools(client: TestClient, master_key_header: dict[str, str]) -> None:
    capped = {"user_id": "tool-capped", "allowed_tools": ["fake-search"]}
    assert _key_with(client, master_key_header, capped, allowed_tools=["*"]).status_code == 400
    assert (
        client.post(
            f"{API_ROOT}/keys",
            json={
                "scopes": ALL_KEY_SCOPES,
                "key_name": "narrow",
                "user_id": "tool-capped",
                "allowed_tools": ["fake-search"],
            },
            headers=master_key_header,
        ).status_code
        == 200
    )

    # A user restricted to models grants no tool, so a key cannot name one either.
    models_only = {"user_id": "models-only", "allowed_models": ["openai:gpt-4o"]}
    widened = _key_with(client, master_key_header, models_only, allowed_tools=["fake-search"])
    assert widened.status_code == 400
    assert "allowed_tools exceeds its user's" in widened.json()["detail"]


def test_a_key_naming_a_tool_the_deprecated_way_is_refused_under_a_users_model_wildcard(
    models_client: TestClient, master_key_header: dict[str, str]
) -> None:
    key = _key_with(
        models_client,
        master_key_header,
        {"user_id": "glob-capped", "allowed_models": ["fake:*"]},
        allowed_models=["fake:fake-search"],
    )
    assert key.status_code == 400
    assert "can only narrow" in key.json()["detail"]


def test_a_users_first_tool_list_keeps_its_narrowed_keys_where_they_were(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    """A key with a model list of its own read its tools off it; the user's new list must not widen it."""
    user = {"user_id": "migrating", "allowed_models": ["openai:*", "fake:fake-search"]}
    narrowed = _key_with(client, master_key_header, user, allowed_models=["openai:gpt-4o"])
    assert narrowed.status_code == 200, narrowed.text

    def key(name: str, **lists: Any) -> Any:
        created = client.post(
            f"{API_ROOT}/keys",
            json={"scopes": ALL_KEY_SCOPES, "key_name": name, "user_id": "migrating", **lists},
            headers=master_key_header,
        )
        assert created.status_code == 200, created.text
        return created

    granted = key("granted", allowed_models=["openai:*", "fake:fake-search"])
    inheriting = key("inheriting")
    assert _search_as(client, narrowed).status_code == 403
    assert _search_as(client, granted).status_code == 200

    patched = client.patch(
        f"{API_ROOT}/users/migrating", json={"allowed_tools": ["fake-search", "fake-fast"]}, headers=master_key_header
    )
    assert patched.status_code == 200, patched.text

    def tools_of(created: Any) -> Any:
        return client.get(f"{API_ROOT}/keys/{created.json()['id']}", headers=master_key_header).json()["allowed_tools"]

    assert tools_of(narrowed) == []
    assert _search_as(client, narrowed).status_code == 403
    assert tools_of(granted) == ["fake-search"]
    assert _search_as(client, granted, "fake-fast").status_code == 403
    # A key with no list of its own follows its user, as it always did.
    assert tools_of(inheriting) is None
    assert _search_as(client, inheriting, "fake-fast").status_code == 200


def test_a_revived_users_first_tool_list_keeps_its_old_keys_where_they_were(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    """A deleted user's keys come back with it, so recreating it with a tool list pins them as an edit does."""
    narrowed = _key_with(client, master_key_header, {"user_id": "revived"}, allowed_models=["openai:gpt-4o"])
    assert narrowed.status_code == 200, narrowed.text
    assert client.delete(f"{API_ROOT}/users/revived", headers=master_key_header).status_code == 204

    revived = client.post(
        f"{API_ROOT}/users", json={"user_id": "revived", "allowed_tools": ["*"]}, headers=master_key_header
    )
    assert revived.status_code == 200, revived.text
    reactivated = client.patch(
        f"{API_ROOT}/keys/{narrowed.json()['id']}", json={"is_active": True}, headers=master_key_header
    )
    assert reactivated.status_code == 200, reactivated.text
    assert reactivated.json()["allowed_tools"] == []
    assert _search_as(client, narrowed).status_code == 403


def test_an_unrelated_edit_resends_a_tool_list_naming_a_deleted_tool(
    client: TestClient, master_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The edit forms send every list back; one unchanged grants nothing new and is not checked again."""
    user = {"user_id": "stale-tools", "allowed_tools": ["fake-fast"]}
    key = _key_with(client, master_key_header, user, allowed_tools=["fake-fast"])
    assert key.status_code == 200, key.text
    config: GatewayConfig = client.app.state.config  # type: ignore[attr-defined]
    monkeypatch.delitem(config.search_tools, "fake-fast")

    renamed = client.patch(
        f"{API_ROOT}/keys/{key.json()['id']}",
        json={"key_name": "renamed", "allowed_tools": ["fake-fast"]},
        headers=master_key_header,
    )
    assert renamed.status_code == 200, renamed.text
    assert renamed.json()["key_name"] == "renamed"
    user_edit = client.patch(
        f"{API_ROOT}/users/stale-tools",
        json={"alias": "Stale", "allowed_tools": ["fake-fast"]},
        headers=master_key_header,
    )
    assert user_edit.status_code == 200, user_edit.text
    # A changed list is checked as ever.
    changed = client.patch(
        f"{API_ROOT}/keys/{key.json()['id']}",
        json={"allowed_tools": ["fake-fast", "fake-search"]},
        headers=master_key_header,
    )
    assert changed.status_code == 400


def test_a_tool_list_names_a_configured_tool(client: TestClient, master_key_header: dict[str, str]) -> None:
    unknown = _key_with(client, master_key_header, {"user_id": "typo-user"}, allowed_tools=["fake-serch"])
    assert unknown.status_code == 400
    assert "'fake-serch' is not a search or fetch tool" in unknown.json()["detail"]
    user = client.post(
        f"{API_ROOT}/users", json={"user_id": "typo-default", "allowed_tools": ["nope"]}, headers=master_key_header
    )
    assert user.status_code == 400


def test_a_patch_sets_and_clears_the_tool_lists(client: TestClient, master_key_header: dict[str, str]) -> None:
    key = _key_with(client, master_key_header, {"user_id": "patch-user"}, allowed_models=["openai:gpt-4o"])
    assert _search_as(client, key).status_code == 403

    patched = client.patch(
        f"{API_ROOT}/keys/{key.json()['id']}", json={"allowed_tools": ["fake-search"]}, headers=master_key_header
    )
    assert patched.status_code == 200, patched.text
    assert _search_as(client, key).status_code == 200

    # Null goes back to inheriting, here the deprecated read of the key's model list.
    cleared = client.patch(
        f"{API_ROOT}/keys/{key.json()['id']}", json={"allowed_tools": None}, headers=master_key_header
    )
    assert cleared.json()["allowed_tools"] is None
    assert _search_as(client, key).status_code == 403

    # The user's first tool list pins this key, which had narrowed search away with its own model list.
    user = client.patch(f"{API_ROOT}/users/patch-user", json={"allowed_tools": ["*"]}, headers=master_key_header)
    assert user.status_code == 200, user.text
    assert user.json()["allowed_tools"] == ["*"]
    assert _search_as(client, key).status_code == 403
    # Cleared, the key's list follows its user's.
    client.patch(f"{API_ROOT}/keys/{key.json()['id']}", json={"allowed_tools": None}, headers=master_key_header)
    assert _search_as(client, key).status_code == 200


@pytest.mark.asyncio
async def test_startup_counts_the_grants_still_read_the_deprecated_way(
    client: TestClient,
    master_key_header: dict[str, str],
    async_db: AsyncSession,
    test_config: GatewayConfig,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A key or user naming a tool in allowed_models, with no allowed_tools of its own, is counted."""
    _key_with(client, master_key_header, {"user_id": "legacy-key"}, allowed_models=["fake:fake-search"])
    legacy_user = {"user_id": "legacy-user", "allowed_models": ["fake:fake-fast"]}
    assert client.post(f"{API_ROOT}/users", json=legacy_user, headers=master_key_header).status_code == 200
    moved = _key_with(
        client,
        master_key_header,
        {"user_id": "moved-key"},
        allowed_models=["fake:fake-search"],
        allowed_tools=["fake-search"],
    )
    assert moved.status_code == 200, moved.text
    # Not counted either: a key whose user has a tool list, and a revoked key.
    under_tools = _key_with(
        client,
        master_key_header,
        {"user_id": "user-tools", "allowed_tools": ["*"]},
        allowed_models=["fake:fake-search"],
    )
    assert under_tools.status_code == 200, under_tools.text
    revoked = _key_with(client, master_key_header, {"user_id": "revoked-key"}, allowed_models=["fake:fake-search"])
    deactivated = client.patch(
        f"{API_ROOT}/keys/{revoked.json()['id']}", json={"is_active": False}, headers=master_key_header
    )
    assert deactivated.status_code == 200, deactivated.text

    gateway_logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger="gateway")
    try:
        await get_api_key_service(get_unit_of_work(async_db)).warn_about_legacy_tool_grants(test_config)
    finally:
        gateway_logger.removeHandler(caplog.handler)

    [message] = [record.getMessage() for record in caplog.records if "allowed_models entries" in record.getMessage()]
    assert message.startswith("1 API key(s) and 1 user(s) grant search tools")
    assert "(fake:fake-fast, fake:fake-search)" in message
    assert "wildcard" not in message


@pytest.mark.asyncio
async def test_startup_names_the_tools_a_wildcard_no_longer_grants(
    models_client: TestClient,
    master_key_header: dict[str, str],
    async_db: AsyncSession,
    test_config: GatewayConfig,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _key_with(models_client, master_key_header, {"user_id": "wildcard-key"}, allowed_models=["fake:*"])

    gateway_logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger="gateway")
    try:
        await get_api_key_service(get_unit_of_work(async_db)).warn_about_legacy_tool_grants(test_config)
    finally:
        gateway_logger.removeHandler(caplog.handler)

    [message] = [record.getMessage() for record in caplog.records if "wildcard" in record.getMessage()]
    assert "API key(s)" not in message
    assert "only through an allowed_models wildcard (fake:fake-fast, fake:fake-search)" in message


def test_search_logs_an_unknown_tool_refusal(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """A 400 for a tool that is not configured is still visible as dropped traffic."""
    user_id = api_key_obj["user_id"]

    resp = client.post(f"{API_ROOT}/search/nope", json=SEARCH_PAYLOAD, headers=api_key_header)
    assert resp.status_code == 400

    search_logs = _search_rows(client, master_key_header, user_id)
    assert len(search_logs) == 1
    entry = search_logs[0]
    assert entry["status"] == "error"
    assert entry["model"] == "nope"
    assert entry["cost"] is None
    # Never an imported-looking row: the dashboard offers those for bulk delete
    # and set-price, which must not reach a row the gateway wrote itself.
    assert entry["counts_toward_budget"] is True
    assert "Unknown search tool" in entry["error_message"]
    # The status this refusal returned, so it groups as a client error in the
    # failure taxonomy instead of as an unclassified row (#433).
    assert entry["status_code"] == 400


def test_search_logs_an_allowlist_refusal(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """A 403 from the key's allowed-models list writes a usage row, with no cost."""
    client.post(f"{API_ROOT}/users", json={"user_id": "denied-user"}, headers=master_key_header)
    key = client.post(
        f"{API_ROOT}/keys",
        json={
            "scopes": ALL_KEY_SCOPES,
            "key_name": "denied-key",
            "user_id": "denied-user",
            "allowed_models": ["openai:gpt-4o"],
        },
        headers=master_key_header,
    ).json()

    resp = client.post(
        f"{API_ROOT}/search/fake-search",
        json=SEARCH_PAYLOAD,
        headers={API_KEY_HEADER: f"Bearer {key['key']}"},
    )
    assert resp.status_code == 403

    search_logs = _search_rows(client, master_key_header, "denied-user")
    assert len(search_logs) == 1
    entry = search_logs[0]
    assert entry["status"] == "error"
    assert entry["model"] == "fake-search"
    assert entry["provider"] == "fake"
    assert entry["cost"] is None
    assert entry["counts_toward_budget"] is True
    assert entry["status_code"] == 403


def test_a_budget_exempt_keys_search_refusal_still_counts_toward_budget(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """An exempt key's refusal row must not look like imported usage.

    A key flagged ``exclude_from_budget`` writes ``counts_toward_budget=False``
    on its served rows, and it can still be refused by the allow-list gate. The
    flag is pinned True for every gateway-written refusal (see
    ``log_gateway_rejection``), so the dashboard never offers one for bulk delete.
    """
    client.post(f"{API_ROOT}/users", json={"user_id": "exempt-search-user"}, headers=master_key_header)
    key = client.post(
        f"{API_ROOT}/keys",
        json={
            "scopes": ALL_KEY_SCOPES,
            "key_name": "exempt-search-key",
            "user_id": "exempt-search-user",
            "allowed_models": ["openai:gpt-4o"],
            "exclude_from_budget": True,
        },
        headers=master_key_header,
    ).json()

    resp = client.post(
        f"{API_ROOT}/search/fake-search",
        json=SEARCH_PAYLOAD,
        headers={API_KEY_HEADER: f"Bearer {key['key']}"},
    )
    assert resp.status_code == 403

    search_logs = _search_rows(client, master_key_header, "exempt-search-user")
    assert len(search_logs) == 1
    assert search_logs[0]["counts_toward_budget"] is True


def test_search_does_not_warn_about_provider_pricing(
    client: TestClient,
    api_key_header: dict[str, str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The tool key must not reach reserve_budget's any-llm model split.

    It is not an any-llm selector, so the split fails and is swallowed into a
    warning on every request. Worse, the shortcut behind it runs a
    default-pricing lookup that the route's own use_defaults=False guard is
    there to prevent, and can skip the reservation outright.
    """
    with caplog.at_level(logging.WARNING):
        resp = client.post(f"{API_ROOT}/search/fake-search", json=SEARCH_PAYLOAD, headers=api_key_header)
    assert resp.status_code == 200
    assert "Failed to determine provider pricing" not in caplog.text


def test_search_logs_usage_with_provider_reported_cost(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """A search writes a zero-token usage row billed at the provider's own charge."""
    user_id = api_key_obj["user_id"]

    resp = client.post(f"{API_ROOT}/search/fake-search", json=SEARCH_PAYLOAD, headers=api_key_header)
    assert resp.status_code == 200

    logs = client.get(f"{API_ROOT}/users/{user_id}/usage", headers=master_key_header).json()
    search_logs = [log for log in logs if log["endpoint"] == "/v1/search"]
    assert len(search_logs) == 1
    entry = search_logs[0]
    assert entry["status"] == "success"
    assert entry["model"] == "fake-search"
    assert entry["provider"] == "fake"
    assert entry["prompt_tokens"] == 0
    assert entry["completion_tokens"] == 0
    assert entry["total_tokens"] == 0
    assert entry["cost"] == pytest.approx(0.007)


def _price(client: TestClient, master_key_header: dict[str, str], model_key: str, per_million: float) -> None:
    """A flat per-request rate: the stored rate is USD per million requests."""
    resp = client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": model_key, "input_price_per_million": per_million, "output_price_per_million": 0.0},
        headers=master_key_header,
    )
    assert resp.status_code in (200, 201), resp.text


def test_search_falls_back_to_configured_flat_pricing(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """With no provider-reported cost, the configured per-request rate is billed."""
    _price(client, master_key_header, "fake:fake-fast", 5000.0)
    user_id = api_key_obj["user_id"]

    resp = client.post(f"{API_ROOT}/search/fake-fast", json=SEARCH_PAYLOAD, headers=api_key_header)
    assert resp.status_code == 200

    logs = client.get(f"{API_ROOT}/users/{user_id}/usage", headers=master_key_header).json()
    search_logs = [log for log in logs if log["endpoint"] == "/v1/search"]
    assert search_logs[0]["cost"] == pytest.approx(0.005)


def test_a_search_tools_own_row_prices_it_ahead_of_its_old_key(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """The search row named after the tool bills, over a row still under ``<provider>:<tool>``."""
    _price(client, master_key_header, "fake:fake-fast", 5000.0)
    own = client.post(
        f"{API_ROOT}/pricing",
        json={
            "kind": "search",
            "model_key": "fake-fast",
            "input_price_per_million": 2000.0,
            "output_price_per_million": 0,
        },
        headers=master_key_header,
    )
    assert own.status_code == 200, own.text
    assert (own.json()["kind"], own.json()["unit"]) == ("search", "request")
    # The two kinds are two rows: the tool's is not read as a model's, nor the other way round.
    assert client.get(f"{API_ROOT}/pricing/fake-fast", headers=master_key_header).status_code == 404
    assert client.get(f"{API_ROOT}/pricing/fake-fast?kind=search", headers=master_key_header).status_code == 200

    resp = client.post(f"{API_ROOT}/search/fake-fast", json=SEARCH_PAYLOAD, headers=api_key_header)
    assert resp.status_code == 200

    assert _search_rows(client, master_key_header, api_key_obj["user_id"])[0]["cost"] == pytest.approx(0.002)


def test_search_logs_error_and_refunds_on_failure(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """A failed search is logged as an error and leaves no reservation behind."""
    user_id = api_key_obj["user_id"]

    payload = {**SEARCH_PAYLOAD, "provider_options": {"error": "http_error", "error_status": 503}}
    resp = client.post(f"{API_ROOT}/search/fake-search", json=payload, headers=api_key_header)
    assert resp.status_code == 502

    logs = client.get(f"{API_ROOT}/users/{user_id}/usage", headers=master_key_header).json()
    error_logs = [log for log in logs if log["endpoint"] == "/v1/search" and log["status"] == "error"]
    assert len(error_logs) == 1
    assert error_logs[0]["error_message"] == "fake search failed (http_error, HTTP 503)"
    # The provider's own status, as the other routes' rows keep it.
    assert _search_rows(client, master_key_header, user_id)[0]["status_code"] == 503

    user = client.get(f"{API_ROOT}/users/{user_id}", headers=master_key_header).json()
    assert user["reserved"] == pytest.approx(0.0)


def test_search_is_budget_enforced(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """A user already at their budget cap cannot run a search."""
    _price(client, master_key_header, "fake:fake-search", 5000.0)
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 0.001}, headers=master_key_header).json()
    client.post(
        f"{API_ROOT}/users",
        json={"user_id": "broke-user", "budget_id": budget["budget_id"]},
        headers=master_key_header,
    )
    key = client.post(
        f"{API_ROOT}/keys",
        json={"scopes": ALL_KEY_SCOPES, "key_name": "broke-key", "user_id": "broke-user"},
        headers=master_key_header,
    ).json()

    resp = client.post(
        f"{API_ROOT}/search/fake-search",
        json=SEARCH_PAYLOAD,
        headers={API_KEY_HEADER: f"Bearer {key['key']}"},
    )
    assert resp.status_code == 403


@pytest.fixture
def config_priced_client(test_config: GatewayConfig) -> Generator[TestClient]:
    """A client whose search rate comes from the config file's ``pricing`` section."""
    pricing = {"fake:fake-search": PricingConfig(input_price_per_million=5000.0, output_price_per_million=0.0)}
    yield from _client_on(test_config, pricing=pricing)


def test_a_config_priced_search_is_reserved_before_it_runs(
    config_priced_client: TestClient, master_key_header: dict[str, str]
) -> None:
    """The config rate is held up front, so a search that would overshoot the cap never reaches the provider."""
    client = config_priced_client
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 0.001}, headers=master_key_header).json()
    client.post(
        f"{API_ROOT}/users",
        json={"user_id": "near-cap-user", "budget_id": budget["budget_id"]},
        headers=master_key_header,
    )
    key = client.post(
        f"{API_ROOT}/keys",
        json={"scopes": ALL_KEY_SCOPES, "key_name": "near-cap-key", "user_id": "near-cap-user"},
        headers=master_key_header,
    ).json()

    with patch("gateway.services.tools._direct_tool_call.run_direct_search", AsyncMock()) as searched:
        resp = client.post(
            f"{API_ROOT}/search/fake-search",
            json=SEARCH_PAYLOAD,
            headers={API_KEY_HEADER: f"Bearer {key['key']}"},
        )
    assert resp.status_code == 403, resp.text
    searched.assert_not_awaited()


def test_search_is_tracked_while_its_provider_call_runs(client: TestClient, api_key_header: dict[str, str]) -> None:
    """A search is registered in flight during its provider call and gone after.

    A search provider can take as long as a local model, so the live view has to
    cover it or the Activity panel silently misses one whole surface. Mirrors the
    pass-through in-flight test: the registry is read from inside the stubbed
    provider call, which is the window an operator would be watching.
    """
    registry: InFlightRegistry = client.app.state.inflight  # type: ignore[attr-defined]
    seen: list[Any] = []

    async def slow_search(search: DirectSearch, *_args: Any) -> DirectSearchResult:
        seen.append(registry.snapshot())
        return DirectSearchResult(response=SearchResponse(search_tool=search.instance.name, results=[]), cost=None)

    with patch("gateway.services.tools._direct_tool_call.run_direct_search", slow_search):
        resp = client.post(
            f"{API_ROOT}/search",
            json={**SEARCH_PAYLOAD, "search_tool_name": "fake-search"},
            headers=api_key_header,
        )

    assert resp.status_code == 200
    assert len(seen) == 1
    (entry,) = seen[0]
    assert entry.endpoint == SEARCH_USAGE_LABEL
    assert entry.model == "fake-search"
    assert entry.provider == "fake"
    assert entry.user_id == "default"
    assert entry.api_key_id
    assert entry.policy_name is None
    # And it is gone afterwards, so the panel cannot accumulate a ghost.
    assert len(registry) == 0


def test_a_service_key_bills_search_to_the_end_user_it_names(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """``user`` on a service key's search names an end user, created with the key's end-user budget."""
    budget = client.post(
        f"{API_ROOT}/budgets", json={"request_limit": 1, "budget_duration_sec": 86400}, headers=master_key_header
    ).json()
    key = client.post(
        f"{API_ROOT}/keys",
        json={
            "scopes": ALL_SERVICE_KEY_SCOPES,
            "key_name": "mlpa-search",
            "user_id": "mlpa-search",
            "is_service_key": True,
            "end_user_budget_id": budget["budget_id"],
        },
        headers=master_key_header,
    ).json()
    headers = {API_KEY_HEADER: f"Bearer {key['key']}"}
    body = {**SEARCH_PAYLOAD, "user": "fxa-123:search"}

    first = client.post(f"{API_ROOT}/search/fake-search", json=body, headers=headers)
    second = client.post(f"{API_ROOT}/search/fake-search", json=body, headers=headers)
    other = client.post(
        f"{API_ROOT}/search/fake-search", json={**SEARCH_PAYLOAD, "user": "fxa-456:search"}, headers=headers
    )

    assert first.status_code == 200, first.text
    assert second.status_code == 403, second.text
    assert other.status_code == 200, other.text
    users = client.get(f"{API_ROOT}/users", params={"parent_user_id": "mlpa-search"}, headers=master_key_header).json()
    end_user = next(user for user in users if user["external_id"] == "fxa-123:search")
    assert end_user["budget_id"] == budget["budget_id"]
    assert len(_search_rows(client, master_key_header, end_user["user_id"])) >= 1


def _rules_client(test_config: GatewayConfig, rules: list[dict[str, Any]]) -> Generator[TestClient]:
    yield from _client_on(test_config, rate_limits=[RateLimitRule(**rule) for rule in rules])


@pytest.fixture
def per_key_client(test_config: GatewayConfig) -> Generator[TestClient]:
    yield from _rules_client(test_config, [{"name": "keys", "per": "key", "rpm": 1}])


@pytest.fixture
def per_tool_client(test_config: GatewayConfig) -> Generator[TestClient]:
    yield from _rules_client(
        test_config, [{"name": "fake-cap", "per": "model", "models": ["fake:fake-search"], "rpm": 1}]
    )


def test_a_search_refused_before_the_reservation_uses_no_rate_limit_slot(
    per_key_client: TestClient, master_key_header: dict[str, str]
) -> None:
    headers = _keyed(per_key_client, master_key_header, "rules-search")

    unknown = per_key_client.post(f"{API_ROOT}/search/no-such-tool", json=SEARCH_PAYLOAD, headers=headers)
    first = per_key_client.post(f"{API_ROOT}/search/fake-search", json=SEARCH_PAYLOAD, headers=headers)
    second = per_key_client.post(f"{API_ROOT}/search/fake-search", json=SEARCH_PAYLOAD, headers=headers)

    assert unknown.status_code == 400, unknown.text
    assert first.status_code == 200, first.text
    assert second.status_code == 429, second.text


def test_a_per_model_rule_limits_the_search_tool_it_names(
    per_tool_client: TestClient, master_key_header: dict[str, str]
) -> None:
    headers = _keyed(per_tool_client, master_key_header, "rules-tool")

    first = per_tool_client.post(f"{API_ROOT}/search/fake-search", json=SEARCH_PAYLOAD, headers=headers)
    second = per_tool_client.post(f"{API_ROOT}/search/fake-search", json=SEARCH_PAYLOAD, headers=headers)
    other = per_tool_client.post(f"{API_ROOT}/search/fake-fast", json=SEARCH_PAYLOAD, headers=headers)

    assert first.status_code == 200, first.text
    assert second.status_code == 429, second.text
    assert "fake-cap" in second.json()["detail"]
    assert other.status_code == 200, other.text


def test_a_service_key_starts_a_search_end_user_on_the_budget_it_names(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """``Otari-End-User-Budget`` picks the new end user's budget on search as it does on chat."""
    for budget_id in ("search-default", "search-memories"):
        put = client.put(f"{API_ROOT}/budgets/{budget_id}", json={"request_limit": 5}, headers=master_key_header)
        assert put.status_code == 201, put.text
    key = client.post(
        f"{API_ROOT}/keys",
        json={
            "scopes": ALL_SERVICE_KEY_SCOPES,
            "user_id": "mlpa-multi",
            "is_service_key": True,
            "end_user_budget_ids": ["search-default", "search-memories"],
            "end_user_budget_id": "search-default",
        },
        headers=master_key_header,
    ).json()
    headers = {API_KEY_HEADER: f"Bearer {key['key']}", "Otari-End-User-Budget": "search-memories"}

    named = client.post(
        f"{API_ROOT}/search/fake-search", json={**SEARCH_PAYLOAD, "user": "fxa-1:memories"}, headers=headers
    )
    refused = client.post(
        f"{API_ROOT}/search/fake-search",
        json={**SEARCH_PAYLOAD, "user": "fxa-2:memories"},
        headers={**headers, "Otari-End-User-Budget": "not-listed"},
    )

    assert named.status_code == 200, named.text
    assert named.headers["Otari-End-User-Budget"] == "search-memories"
    assert refused.status_code == 403
    assert refused.json()["code"] == "end_user_budget_not_allowed"
    assert refused.headers["Otari-Error-Code"] == "end_user_budget_not_allowed"


def test_a_budget_on_a_search_naming_no_end_user_is_refused(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    headers = {**_keyed(client, master_key_header, "plain-search"), "Otari-End-User-Budget": "any-budget"}

    refused = client.post(f"{API_ROOT}/search/fake-search", json=SEARCH_PAYLOAD, headers=headers)

    assert refused.status_code == 400, refused.text
    assert refused.json()["code"] == "end_user_budget_without_end_user"
    assert refused.headers["Otari-Error-Code"] == "end_user_budget_without_end_user"


# --------------------------------------------------------------------------- #
# The workspace's policy and organization key
# --------------------------------------------------------------------------- #


def _add_org_search_key(client: TestClient, headers: dict[str, str], api_key: str) -> str:
    """Add a Tavily key and make it the organization's default, so every workspace searches with it."""
    created = client.post(
        f"{API_ROOT}/organizations/me/web-search-keys",
        json={"provider": "tavily", "name": "ours", "api_key": api_key},
        headers=headers,
    )
    assert created.status_code == 201, created.text
    key_id: str = created.json()["id"]
    starred = client.post(f"{API_ROOT}/organizations/me/web-search-keys/{key_id}/default", headers=headers)
    assert starred.status_code == 200, starred.text
    return key_id


@pytest.fixture
def _secret_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())


def test_an_unnamed_call_runs_on_the_workspaces_own_key_priced_as_web_search(
    default_tool_client: TestClient, master_key_header: dict[str, str]
) -> None:
    """The key serves in the default tool's place, as web_search on its own provider at the otari:web_search rate."""
    client = default_tool_client
    headers = _keyed(client, master_key_header, "org-key-user")
    _add_org_search_key(client, master_key_header, "tvly-org-secret")
    _price(client, master_key_header, "otari:web_search", 5000.0)
    _price(client, master_key_header, "fake:fake-search", 9000.0)
    seen = _provider_answers(client, _TAVILY_ANSWER)
    resp = client.post(f"{API_ROOT}/search", json=SEARCH_PAYLOAD, headers=headers)

    assert resp.status_code == 200, resp.text
    assert resp.json()["search_tool"] == "web_search"
    assert resp.json()["results"][0]["url"] == "https://example.com/tavily"
    [request] = seen
    assert (request.url.host, request.headers["authorization"]) == ("api.tavily.com", "Bearer tvly-org-secret")
    (row,) = _search_rows(client, master_key_header, "org-key-user")
    assert (row["model"], row["provider"]) == ("web_search", "tavily")
    # The otari:web_search rate; the default tool's own row is 0.009.
    assert row["cost"] == pytest.approx(0.005)


def test_a_keys_usage_summary_tells_the_organization_keys_searches_from_the_deployments(
    default_tool_client: TestClient, master_key_header: dict[str, str]
) -> None:
    """The key's provider and web_search name its searches, and only the default tool's count as deployment-paid."""
    client = default_tool_client
    headers = _keyed(client, master_key_header, "summary-user")
    _price(client, master_key_header, "otari:web_search", 5000.0)
    on_the_tool = client.post(f"{API_ROOT}/search", json=SEARCH_PAYLOAD, headers=headers)
    _add_org_search_key(client, master_key_header, "tvly-org-secret")
    _provider_answers(client, _TAVILY_ANSWER)
    on_the_key = client.post(f"{API_ROOT}/search", json=SEARCH_PAYLOAD, headers=headers)

    assert (on_the_tool.status_code, on_the_key.status_code) == (200, 200)
    assert (on_the_tool.json()["search_tool"], on_the_key.json()["search_tool"]) == ("fake-search", "web_search")
    summary = client.get(f"{API_ROOT}/key/usage/summary", params={"dimensions": ["model", "provider"]}, headers=headers)
    assert summary.status_code == 200, summary.text
    by_provider = {row["key"]: row["cost"] for row in summary.json()["by_provider"]}
    assert by_provider == {"fake": pytest.approx(0.007), "tavily": pytest.approx(0.005)}
    assert sorted(row["key"] for row in summary.json()["by_model"]) == ["fake-search", "web_search"]
    totals = summary.json()["totals"]
    assert (totals["cost"], totals["deployment_paid_cost"]) == (pytest.approx(0.012), pytest.approx(0.007))


def test_an_unnamed_call_on_an_exa_key_runs_through_any_search_with_the_key(
    default_tool_client: TestClient, master_key_header: dict[str, str]
) -> None:
    """A key on a library provider runs on the library, with its own key and options, as web_search on Exa."""
    client = default_tool_client
    headers = _keyed(client, master_key_header, "exa-key-user")
    created = client.post(
        f"{API_ROOT}/organizations/me/web-search-keys",
        json={"provider": "exa", "name": "ours", "api_key": "exa-org-secret", "options": {"type": "fast"}},
        headers=master_key_header,
    )
    assert created.status_code == 201, created.text
    starred = client.post(
        f"{API_ROOT}/organizations/me/web-search-keys/{created.json()['id']}/default", headers=master_key_header
    )
    assert starred.status_code == 200, starred.text
    _price(client, master_key_header, "otari:web_search", 5000.0)
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        hit = {"url": "https://example.com/exa", "title": "Exa", "text": "From Exa."}
        return httpx.Response(200, json={"results": [hit], "costDollars": {"total": 0.004}})

    async def web_provider_client() -> AsyncIterator[httpx.AsyncClient]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as answering:
            yield answering

    client.app.dependency_overrides[get_web_provider_client] = web_provider_client  # type: ignore[attr-defined]
    resp = client.post(f"{API_ROOT}/search", json={**SEARCH_PAYLOAD, "include_raw": True}, headers=headers)

    assert resp.status_code == 200, resp.text
    assert resp.json()["search_tool"] == "web_search"
    assert resp.json()["results"][0]["snippet"] == "From Exa."
    [request] = seen
    assert (request.url.host, request.headers["x-api-key"]) == ("api.exa.ai", "exa-org-secret")
    # The key's own options, not the default tool's, which belong to another provider.
    assert json.loads(request.content)["type"] == "fast"
    (row,) = _search_rows(client, master_key_header, "exa-key-user")
    assert (row["model"], row["provider"]) == ("web_search", "exa")
    # Exa's reported cost comes before the otari:web_search rate.
    assert row["cost"] == pytest.approx(0.004)


@pytest.mark.usefixtures("_secret_key")
def test_search_without_a_usable_key_uses_the_named_tool(
    client: TestClient, master_key_header: dict[str, str], api_key_header: dict[str, str]
) -> None:
    """A key the workspace turned off leaves its searches on the deployment's tool."""
    key_id = _add_org_search_key(client, master_key_header, "tvly-org-secret")
    workspace_id = _default_workspace_id(client, master_key_header)
    turned_off = client.patch(
        f"{API_ROOT}/workspaces/{workspace_id}/web-search-keys/{key_id}",
        json={"disabled": True},
        headers=master_key_header,
    )
    assert turned_off.status_code == 200, turned_off.text
    seen = _provider_answers(client, _TAVILY_ANSWER)
    resp = client.post(f"{API_ROOT}/search/fake-search", json=SEARCH_PAYLOAD, headers=api_key_header)

    assert resp.status_code == 200, resp.text
    assert seen == []
    assert resp.json()["results"][0]["snippet"] == _HIT["snippet"]


def test_a_named_call_runs_on_the_tools_own_key_though_the_workspace_has_one(
    default_tool_client: TestClient, master_key_header: dict[str, str]
) -> None:
    """Decision 51: naming a tool means that tool, and its own key; #2015 let the organization's key replace it."""
    client = default_tool_client
    headers = _keyed(client, master_key_header, "named-call")
    _add_org_search_key(client, master_key_header, "tvly-org-secret")
    seen = _provider_answers(client, _TAVILY_ANSWER)
    by_path = client.post(f"{API_ROOT}/search/fake-search", json=SEARCH_PAYLOAD, headers=headers)
    by_body = client.post(
        f"{API_ROOT}/search", json={**SEARCH_PAYLOAD, "search_tool_name": "fake-search"}, headers=headers
    )

    for resp in (by_path, by_body):
        assert resp.status_code == 200, resp.text
        assert resp.json()["search_tool"] == "fake-search"
        assert resp.json()["results"][0]["snippet"] == _HIT["snippet"]
    assert seen == []
    # Billed as the tool's own search, at the provider's reported cost.
    assert [
        (row["model"], row["provider"], row["cost"]) for row in _search_rows(client, master_key_header, "named-call")
    ] == [
        ("fake-search", "fake", pytest.approx(0.007)),
        ("fake-search", "fake", pytest.approx(0.007)),
    ]


def test_the_default_tool_grants_a_search_the_organizations_key_serves(
    default_tool_client: TestClient, master_key_header: dict[str, str]
) -> None:
    """allowed_tools reads the tool the call was picked as, and a call it refuses is recorded under that tool."""
    client = default_tool_client
    _add_org_search_key(client, master_key_header, "tvly-org-secret")
    seen = _provider_answers(client, _TAVILY_ANSWER)
    granted = _key_with(client, master_key_header, {"user_id": "default-tool-granted"}, allowed_tools=["fake-search"])
    other = _key_with(client, master_key_header, {"user_id": "another-tool-granted"}, allowed_tools=["fake-fast"])

    served = client.post(
        f"{API_ROOT}/search", json=SEARCH_PAYLOAD, headers={API_KEY_HEADER: f"Bearer {granted.json()['key']}"}
    )
    refused = client.post(
        f"{API_ROOT}/search", json=SEARCH_PAYLOAD, headers={API_KEY_HEADER: f"Bearer {other.json()['key']}"}
    )

    assert served.status_code == 200, served.text
    assert served.json()["search_tool"] == "web_search"
    assert refused.status_code == 403, refused.text
    assert "Search tool 'fake-search' is not permitted" in refused.json()["detail"]
    assert len(seen) == 1
    (row,) = _search_rows(client, master_key_header, "another-tool-granted")
    assert (row["model"], row["provider"], row["status_code"]) == ("fake-search", "fake", 403)


def test_a_pick_that_raises_answers_with_the_errors_own_status(
    client: TestClient, master_key_header: dict[str, str], api_key_header: dict[str, str], api_key_obj: dict[str, Any]
) -> None:
    """A domain error from the pick answers with its status, a 5xx with the generic detail, and each is logged."""
    not_found = SearchToolNotFoundError("fake-search")
    with patch("gateway.services.tools._direct_tool_call.pick_direct_search_instance", side_effect=not_found):
        resp = client.post(f"{API_ROOT}/search/fake-search", json=SEARCH_PAYLOAD, headers=api_key_header)
    assert (resp.status_code, resp.json()["detail"]) == (404, not_found.message)

    refused = WebSearchCredentialRefusedError("exa", "carries no API key, which the provider requires")
    with patch("gateway.services.tools._direct_tool_call.pick_direct_search_instance", side_effect=refused):
        resp = client.post(f"{API_ROOT}/search/fake-search", json=SEARCH_PAYLOAD, headers=api_key_header)
    assert resp.status_code == 502
    assert resp.json()["detail"] == "The request could not be completed by the provider"
    assert "exa" not in resp.text

    rows = _search_rows(client, master_key_header, api_key_obj["user_id"])
    assert sorted((row["model"], row["provider"], row["status_code"]) for row in rows) == [
        ("fake-search", None, 404),
        ("fake-search", None, 502),
    ]
    assert [row["error_message"] for row in rows if row["status_code"] == 502] == [refused.message]


def test_a_tool_removed_after_it_was_picked_is_refused_and_logged(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """Another writer can delete a stored tool between the pick and the resolve."""
    with patch(
        "gateway.services.tools._direct_tool_call.resolve_direct_search",
        side_effect=SearchToolNotFoundError("fake-search"),
    ):
        resp = client.post(f"{API_ROOT}/search/fake-search", json=SEARCH_PAYLOAD, headers=api_key_header)

    assert resp.status_code == 404
    (row,) = _search_rows(client, master_key_header, api_key_obj["user_id"])
    assert row["status_code"] == 404


def test_a_workspace_key_its_provider_cannot_be_called_with_is_a_generic_502(
    default_tool_client: TestClient, master_key_header: dict[str, str]
) -> None:
    """The refusal's own words describe the workspace's credential, so they stay on the usage row."""
    client = default_tool_client
    headers = _keyed(client, master_key_header, "refused-key")
    key = WebSearchCredential(provider="tavily", source=WebToolCredentialSource.ORG)
    _stub_policy(client, _policy(credential=key))
    resp = client.post(f"{API_ROOT}/search", json=SEARCH_PAYLOAD, headers=headers)

    assert resp.status_code == 502
    assert "API key" not in resp.json()["detail"]
    assert not {name.lower() for name in _FAILURE_HEADERS} & set(resp.headers)
    (row,) = _search_rows(client, master_key_header, "refused-key")
    assert "API key" in row["error_message"]
    assert (row["model"], row["provider"]) == ("fake-search", "fake")


@pytest.fixture
def keyless_client(test_config: GatewayConfig) -> Generator[TestClient]:
    """An Exa tool with no key, as a config built in-process or a stored key that cannot be decrypted leaves it."""
    yield from _client_on(test_config, search_tools={"exa": {"provider": "exa"}})


def test_a_library_tool_without_its_key_is_refused_before_the_provider(
    keyless_client: TestClient, master_key_header: dict[str, str]
) -> None:
    headers = _keyed(keyless_client, master_key_header, "keyless")
    with patch("gateway.services.tools._direct_tool_call.run_direct_search", AsyncMock()) as searched:
        resp = keyless_client.post(f"{API_ROOT}/search/exa", json=SEARCH_PAYLOAD, headers=headers)

    assert resp.status_code == 400
    assert resp.json()["detail"] == "Search tool 'exa' is not configured correctly."
    searched.assert_not_awaited()


class _StubPolicy:
    """A web search policy answering a fixed policy, recording what it was asked."""

    def __init__(self, answer: ResolvedWebSearchConfig | None) -> None:
        self.answer = answer
        self.asked: list[tuple[uuid.UUID, Sequence[WebTool]]] = []

    async def resolve(
        self, workspace_id: uuid.UUID, requested_tools: Sequence[WebTool]
    ) -> ResolvedWebSearchConfig | None:
        self.asked.append((workspace_id, tuple(requested_tools)))
        return self.answer


def _policy(*, enabled: bool = True, max_results: int | None = None, credential: Any = None) -> ResolvedWebSearchConfig:
    return ResolvedWebSearchConfig(
        enabled=enabled,
        max_results=max_results,
        purpose_hint=None,
        allowed_domains=None,
        blocked_domains=None,
        provider_options=None,
        authorized_tools=None,
        credential=credential,
    )


def _stub_policy(client: TestClient, answer: ResolvedWebSearchConfig | None) -> _StubPolicy:
    stub = _StubPolicy(answer)
    client.app.dependency_overrides[get_workspace_web_search_policies] = lambda: stub  # type: ignore[attr-defined]
    return stub


def test_the_route_reads_the_workspaces_policy(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """A disabled policy, with no stored row behind it, is a 403."""
    stub = _stub_policy(client, _policy(enabled=False))
    resp = client.post(f"{API_ROOT}/search/fake-search", json=SEARCH_PAYLOAD, headers=api_key_header)

    assert resp.status_code == 403
    ((workspace_id, requested),) = stub.asked
    assert workspace_id is not None
    assert requested == (WebTool.SEARCH,)
    (row,) = _search_rows(client, master_key_header, api_key_obj["user_id"])
    assert (row["model"], row["status_code"]) == ("fake-search", 403)


def test_an_unnamed_call_runs_on_the_credential_the_port_answers(
    default_tool_client: TestClient, master_key_header: dict[str, str]
) -> None:
    client = default_tool_client
    headers = _keyed(client, master_key_header, "port-key")
    credential = WebSearchCredential(provider="tavily", source=WebToolCredentialSource.ORG, api_key="tavily-key")
    _stub_policy(client, _policy(credential=credential))
    seen = _provider_answers(client, _TAVILY_ANSWER)
    resp = client.post(f"{API_ROOT}/search", json=SEARCH_PAYLOAD, headers=headers)

    assert resp.status_code == 200, resp.text
    [request] = seen
    assert (request.url.host, request.headers["authorization"]) == ("api.tavily.com", "Bearer tavily-key")


def test_a_failure_on_the_organization_key_names_the_keys_provider(
    default_tool_client: TestClient, master_key_header: dict[str, str]
) -> None:
    client = default_tool_client
    headers = _keyed(client, master_key_header, "port-key-failure")
    credential = WebSearchCredential(provider="tavily", source=WebToolCredentialSource.ORG, api_key="tavily-key")
    _stub_policy(client, _policy(credential=credential))
    _provider_answers(client, {"detail": {"error": "Unavailable."}}, status_code=503)
    resp = client.post(f"{API_ROOT}/search", json=SEARCH_PAYLOAD, headers=headers)

    assert resp.status_code == 502
    # Tavily, not the default tool's fake provider, in the headers and on the usage row.
    assert tuple(resp.headers.get(name) for name in _FAILURE_HEADERS) == ("tavily", "503", "http_error", "true")
    (row,) = _search_rows(client, master_key_header, "port-key-failure")
    assert (row["model"], row["provider"], row["status"], row["status_code"]) == ("web_search", "tavily", "error", 503)


def test_the_ceiling_the_port_answers_lowers_the_count(client: TestClient, api_key_header: dict[str, str]) -> None:
    _stub_policy(client, _policy(max_results=3))
    payload = {**SEARCH_PAYLOAD, "max_results": 50, "include_raw": True}
    resp = client.post(f"{API_ROOT}/search/fake-search", json=payload, headers=api_key_header)
    assert _reached_the_provider(resp)["max_results"] == 3


def test_no_policy_from_the_port_sets_no_ceiling(client: TestClient, api_key_header: dict[str, str]) -> None:
    _stub_policy(client, None)
    payload = {**SEARCH_PAYLOAD, "max_results": 50, "include_raw": True}
    resp = client.post(f"{API_ROOT}/search/fake-search", json=payload, headers=api_key_header)
    assert _reached_the_provider(resp)["max_results"] == 50


# --------------------------------------------------------------------------- #
# A searxng tool, on any-search's SearXNG adapter
# --------------------------------------------------------------------------- #

_SEARXNG_ANSWER = {
    "query": "otari",
    "results": [
        {
            "url": "https://example.com/searxng",
            "title": "SearXNG",
            "content": "From SearXNG.",
            "publishedDate": "2026-11-04T09:30:00",
        }
    ],
    "unresponsive_engines": [],
}


@pytest.fixture
def searxng_client(test_config: GatewayConfig) -> Generator[TestClient]:
    tools = {"local": {"provider": "searxng", "api_base": "http://searxng:8080"}}
    yield from _client_on(test_config, search_tools=tools)


def _searxng_answers(client: TestClient, answer: httpx.Response | None = None) -> list[httpx.Request]:
    """Route the app's web provider client to a SearXNG that answers ``answer``, and keep what it was sent."""
    seen: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return answer if answer is not None else httpx.Response(200, json=_SEARXNG_ANSWER)

    async def web_provider_client() -> AsyncIterator[httpx.AsyncClient]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as answering:
            yield answering

    client.app.dependency_overrides[get_web_provider_client] = web_provider_client  # type: ignore[attr-defined]
    return seen


def test_a_searxng_tool_searches_its_instance_with_get(
    searxng_client: TestClient, master_key_header: dict[str, str]
) -> None:
    headers = _keyed(searxng_client, master_key_header, "searxng-user")
    seen = _searxng_answers(searxng_client)

    resp = searxng_client.post(
        f"{API_ROOT}/search/local",
        json={**SEARCH_PAYLOAD, "include_raw": True, "provider_options": {"language": "de"}},
        headers=headers,
    )

    assert resp.status_code == 200, resp.text
    [request] = seen
    assert (request.method, str(request.url.copy_with(query=None))) == ("GET", "http://searxng:8080/search")
    assert dict(request.url.params) == {"q": SEARCH_PAYLOAD["query"], "format": "json", "language": "de"}
    [result] = resp.json()["results"]
    # SearXNG's own date string, as it sent it.
    assert (result["url"], result["snippet"], result["date"]) == (
        "https://example.com/searxng",
        "From SearXNG.",
        "2026-11-04T09:30:00",
    )
    assert resp.json()["raw"] == _SEARXNG_ANSWER
    # Only the operator chooses the engines and the method.
    refused = searxng_client.post(
        f"{API_ROOT}/search/local", json={**SEARCH_PAYLOAD, "provider_options": {"engines": "google"}}, headers=headers
    )
    assert (refused.status_code, len(seen)) == (400, 1)


@pytest.mark.parametrize(
    ("answer", "failure"),
    [
        (httpx.Response(503, text="upstream-body-sentinel"), ("searxng", "503", "http_error", "true")),
        (
            httpx.Response(
                200,
                json={"results": [], "unresponsive_engines": [["duckduckgo", "upstream-body-sentinel"]]},
            ),
            ("searxng", None, "engines_unresponsive", "false"),
        ),
    ],
    ids=["http-status", "every-engine-failed"],
)
def test_a_searxng_failure_carries_its_safe_fields_and_never_its_body(
    searxng_client: TestClient,
    master_key_header: dict[str, str],
    answer: httpx.Response,
    failure: tuple[str | None, ...],
) -> None:
    headers = _keyed(searxng_client, master_key_header, "searxng-failed")
    _searxng_answers(searxng_client, answer)

    resp = searxng_client.post(f"{API_ROOT}/search/local", json=SEARCH_PAYLOAD, headers=headers)

    assert resp.status_code == 502
    assert tuple(resp.headers.get(name) for name in _FAILURE_HEADERS) == failure
    assert "upstream-body-sentinel" not in resp.text
    assert all("upstream-body-sentinel" not in value for value in resp.headers.values())
    (row,) = _search_rows(searxng_client, master_key_header, "searxng-failed")
    assert "upstream-body-sentinel" not in (row["error_message"] or "")
    assert row["error_message"].startswith(f"searxng search failed ({failure[2]}")
    assert row["status_code"] == (int(failure[1]) if failure[1] else 502)


def test_a_searxng_tools_reported_cost_is_none_so_its_rate_bills(
    searxng_client: TestClient, master_key_header: dict[str, str]
) -> None:
    headers = _keyed(searxng_client, master_key_header, "searxng-billed")
    _price(searxng_client, master_key_header, "searxng:local", 2000.0)
    _searxng_answers(searxng_client)
    assert searxng_client.post(f"{API_ROOT}/search/local", json=SEARCH_PAYLOAD, headers=headers).status_code == 200
    (row,) = _search_rows(searxng_client, master_key_header, "searxng-billed")
    assert Decimal(str(row["cost"])) == Decimal("0.002")


# --------------------------------------------------------------------------- #
# require_pricing
# --------------------------------------------------------------------------- #


@pytest.fixture
def strict_client(test_config: GatewayConfig) -> Generator[TestClient]:
    """``require_pricing`` on, with neither search tool priced."""
    yield from _client_on(test_config, require_pricing=True)


def _on_request_budget(client: TestClient, master_key_header: dict[str, str], user_id: str) -> dict[str, str]:
    """A key whose user is on a request-count budget, so a search holds a request until it settles."""
    budget = client.post(f"{API_ROOT}/budgets", json={"request_limit": 5}, headers=master_key_header)
    assert budget.status_code == 200, budget.text
    user = client.post(
        f"{API_ROOT}/users",
        json={"user_id": user_id, "budget_id": budget.json()["budget_id"]},
        headers=master_key_header,
    )
    assert user.status_code == 200, user.text
    key = client.post(
        f"{API_ROOT}/keys",
        json={"scopes": ALL_KEY_SCOPES, "key_name": user_id, "user_id": user_id},
        headers=master_key_header,
    )
    assert key.status_code == 200, key.text
    return {API_KEY_HEADER: f"Bearer {key.json()['key']}"}


def _override(
    client: TestClient, master_key_header: dict[str, str], db_session: Session, model_key: str, *, origin: str
) -> None:
    """The organization's own rate for ``model_key``, at $0.005 a request, written with ``origin``.

    The master key writes it as the deployment's operator, so an organization's
    own write is that row with its origin changed.
    """
    created = client.post(
        f"{API_ROOT}/organizations/me/pricing",
        json={"model_key": model_key, "input_price_per_million": 5000.0, "output_price_per_million": 0.0},
        headers=master_key_header,
    )
    assert created.status_code == 201, created.text
    db_session.execute(
        update(OrganizationModelPricing).where(OrganizationModelPricing.model_key == model_key).values(origin=origin)
    )
    db_session.commit()


def test_an_unpriced_search_is_refused_with_402_naming_its_row(
    strict_client: TestClient, master_key_header: dict[str, str]
) -> None:
    """Refused after the budget checks, its hold released, the provider never called, the refusal logged."""
    headers = _on_request_budget(strict_client, master_key_header, "unpriced-search")
    run = AsyncMock()
    with patch("gateway.services.tools._direct_tool_call.run_direct_search", run):
        resp = strict_client.post(f"{API_ROOT}/search/fake-fast", json=SEARCH_PAYLOAD, headers=headers)

    assert resp.status_code == 402, resp.text
    assert resp.headers["Otari-Error-Code"] == "pricing_required"
    assert resp.json()["code"] == "pricing_required"
    detail = resp.json()["detail"]
    # The new form of the tool's price, not the <provider>:<tool> it was priced under before.
    assert "kind 'search' and the tool's name as model_key" in detail
    assert "fake:fake-fast" not in detail
    # price_per_call only for a tool declared in config.yml; a stored tool has no entry to carry it.
    assert "price_per_call on its entry if it is declared in config.yml" in detail
    # The deployment pays for the search, so only its operator's price counts.
    assert "no price the deployment's operator set" in detail
    assert len(detail) <= 400
    assert f"POST {API_ROOT}/pricing" in detail
    assert "Web search pricing page" in detail
    assert "Tools & Guardrails" not in detail
    run.assert_not_called()
    (row,) = _search_rows(strict_client, master_key_header, "unpriced-search")
    assert (row["status"], row["status_code"], row["error_message"]) == ("error", 402, detail)
    assert (row["model"], row["provider"]) == ("fake-fast", "fake")
    user = strict_client.get(f"{API_ROOT}/users/unpriced-search", headers=master_key_header).json()
    assert (user["reserved"], user["reserved_requests"]) == (0, 0)


def test_a_zero_rate_prices_a_search(strict_client: TestClient, master_key_header: dict[str, str]) -> None:
    """A rate of 0 is a price: the search is served and bills nothing."""
    headers = _keyed(strict_client, master_key_header, "zero-rate-search")
    _price(strict_client, master_key_header, "fake:fake-fast", 0.0)

    resp = strict_client.post(f"{API_ROOT}/search/fake-fast", json=SEARCH_PAYLOAD, headers=headers)

    assert resp.status_code == 200, resp.text
    (row,) = _search_rows(strict_client, master_key_header, "zero-rate-search")
    assert (row["status"], row["cost"]) == ("success", 0)


def test_a_search_kind_price_satisfies_require_pricing(
    strict_client: TestClient, master_key_header: dict[str, str]
) -> None:
    """The tool's own price, kind ``search`` under its name, prices it as its old ``<provider>:<tool>`` row did."""
    headers = _keyed(strict_client, master_key_header, "search-kind-price")
    resp = strict_client.post(
        f"{API_ROOT}/pricing",
        json={
            "kind": "search",
            "model_key": "fake-fast",
            "input_price_per_million": 2000.0,
            "output_price_per_million": 0.0,
        },
        headers=master_key_header,
    )
    assert resp.status_code == 200, resp.text

    served = strict_client.post(f"{API_ROOT}/search/fake-fast", json=SEARCH_PAYLOAD, headers=headers)

    assert served.status_code == 200, served.text
    (row,) = _search_rows(strict_client, master_key_header, "search-kind-price")
    assert row["cost"] == pytest.approx(0.002)


@pytest.fixture
def strict_priced_per_call_client(test_config: GatewayConfig) -> Generator[TestClient]:
    """``require_pricing`` on, with ``fake-fast`` priced by ``price_per_call`` alone."""
    tools = _search_tools()
    tools["fake-fast"] = {**tools["fake-fast"], "price_per_call": 0.003}
    yield from _client_on(test_config, require_pricing=True, search_tools=tools)


def test_a_price_per_call_satisfies_require_pricing(
    strict_priced_per_call_client: TestClient, master_key_header: dict[str, str]
) -> None:
    client = strict_priced_per_call_client
    headers = _keyed(client, master_key_header, "per-call-price")

    served = client.post(f"{API_ROOT}/search/fake-fast", json=SEARCH_PAYLOAD, headers=headers)

    assert served.status_code == 200, served.text
    (row,) = _search_rows(client, master_key_header, "per-call-price")
    assert row["cost"] == pytest.approx(0.003)


def test_a_provider_that_reports_its_cost_still_needs_a_row(
    strict_client: TestClient, master_key_header: dict[str, str]
) -> None:
    """``fake-search`` reports what it cost; the gate asks for a row all the same, and settlement takes the report."""
    headers = _keyed(strict_client, master_key_header, "reported-cost-search")

    refused = strict_client.post(f"{API_ROOT}/search/fake-search", json=SEARCH_PAYLOAD, headers=headers)
    _price(strict_client, master_key_header, "fake:fake-search", 0.0)
    served = strict_client.post(f"{API_ROOT}/search/fake-search", json=SEARCH_PAYLOAD, headers=headers)

    assert refused.status_code == 402, refused.text
    assert "A search on 'fake-search' has no price" in refused.json()["detail"]
    assert served.status_code == 200, served.text
    success = [
        row
        for row in _search_rows(strict_client, master_key_header, "reported-cost-search")
        if row["status"] == "success"
    ]
    assert success[0]["cost"] == pytest.approx(0.007)


def test_a_budget_exempt_keys_unpriced_search_is_served(
    strict_client: TestClient, master_key_header: dict[str, str]
) -> None:
    """A key that is never debited has no budget for the gate to protect, as for a model."""
    user = strict_client.post(f"{API_ROOT}/users", json={"user_id": "exempt-search"}, headers=master_key_header)
    assert user.status_code == 200, user.text
    key = strict_client.post(
        f"{API_ROOT}/keys",
        json={
            "scopes": ALL_KEY_SCOPES,
            "key_name": "exempt-search",
            "user_id": "exempt-search",
            "exclude_from_budget": True,
        },
        headers=master_key_header,
    )
    assert key.status_code == 200, key.text

    resp = strict_client.post(
        f"{API_ROOT}/search/fake-fast", json=SEARCH_PAYLOAD, headers={API_KEY_HEADER: f"Bearer {key.json()['key']}"}
    )

    assert resp.status_code == 200, resp.text


@pytest.mark.parametrize(("origin", "status_code"), [(API_ORIGIN, 402), (OPERATOR_ORIGIN, 200)])
def test_only_the_operators_override_prices_an_instances_search(
    strict_client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    origin: str,
    status_code: int,
) -> None:
    """The deployment pays for a search on its instance, so only an override the operator set prices it."""
    headers = _keyed(strict_client, master_key_header, "override-search")
    _override(strict_client, master_key_header, db_session, "fake:fake-fast", origin=origin)

    resp = strict_client.post(f"{API_ROOT}/search/fake-fast", json=SEARCH_PAYLOAD, headers=headers)

    assert resp.status_code == status_code, resp.text


@pytest.mark.parametrize(("origin", "cost"), [(API_ORIGIN, 0.0), (OPERATOR_ORIGIN, 0.005)])
def test_an_organizations_own_override_does_not_bill_an_instances_search(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    origin: str,
    cost: float,
) -> None:
    """With ``require_pricing`` off, an override the organization wrote does not bill the search either."""
    headers = _keyed(client, master_key_header, "override-billed")
    _override(client, master_key_header, db_session, "fake:fake-fast", origin=origin)

    assert client.post(f"{API_ROOT}/search/fake-fast", json=SEARCH_PAYLOAD, headers=headers).status_code == 200

    (row,) = _search_rows(client, master_key_header, "override-billed")
    assert row["cost"] == pytest.approx(cost)


@pytest.fixture
def strict_default_tool_client(test_config: GatewayConfig, _secret_key: None) -> Generator[TestClient]:
    """``require_pricing`` on, with ``fake-search`` serving unnamed calls."""
    yield from _client_on(test_config, require_pricing=True, web_search_default_tool="fake-search")


def test_a_search_the_workspaces_own_key_serves_needs_the_web_search_row(
    strict_default_tool_client: TestClient, master_key_header: dict[str, str]
) -> None:
    """A search the organization's own key serves is priced under ``otari:web_search``, not the tool's row."""
    client = strict_default_tool_client
    headers = _keyed(client, master_key_header, "org-key-unpriced")
    _add_org_search_key(client, master_key_header, "tvly-org-secret")
    _price(client, master_key_header, "fake:fake-search", 9000.0)
    seen = _provider_answers(client, _TAVILY_ANSWER)
    refused = client.post(f"{API_ROOT}/search", json=SEARCH_PAYLOAD, headers=headers)
    assert seen == []
    _price(client, master_key_header, "otari:web_search", 0.0)
    served = client.post(f"{API_ROOT}/search", json=SEARCH_PAYLOAD, headers=headers)

    assert refused.status_code == 402, refused.text
    detail = refused.json()["detail"]
    assert "'otari:web_search'" in detail
    assert "Web search pricing page" in detail
    assert "Tools & Guardrails" not in detail
    assert served.status_code == 200, served.text
    assert len(seen) == 1
    # The refused call is recorded under the tool it was picked as, the served one under what served it.
    rows = _search_rows(client, master_key_header, "org-key-unpriced")
    assert sorted((row["model"], row["provider"], row["status"]) for row in rows) == [
        ("fake-search", "fake", "error"),
        ("web_search", "tavily", "success"),
    ]


def test_a_search_is_answered_and_recorded_under_its_request_id(
    client: TestClient, api_key_header: dict[str, str]
) -> None:
    """As on chat completions, the id the caller was sent finds the search's settlement."""
    resp = client.post(f"{API_ROOT}/search/fake-search", json=SEARCH_PAYLOAD, headers=api_key_header)
    assert resp.status_code == 200, resp.text
    request_id = resp.headers[REQUEST_ID_HEADER]

    deadline = time.monotonic() + 3.0
    while (
        settled := client.get(f"{API_ROOT}/usage/requests/{request_id}", headers=api_key_header)
    ).status_code == 404 and time.monotonic() < deadline:
        time.sleep(0.1)
    assert settled.status_code == 200, settled.text
    assert settled.json()["status"] == "success"
    assert settled.json()["row_count"] == 1


def test_a_refused_search_carries_its_request_id(client: TestClient, api_key_header: dict[str, str]) -> None:
    resp = client.post(f"{API_ROOT}/search/no-such-tool", json=SEARCH_PAYLOAD, headers=api_key_header)
    assert resp.status_code == 400, resp.text
    assert resp.headers[REQUEST_ID_HEADER]


@pytest.fixture
def rpm_client(test_config: GatewayConfig) -> Generator[TestClient]:
    yield from _client_on(test_config, rate_limit_rpm=3)


def test_a_served_search_carries_its_rate_limit_headers(
    rpm_client: TestClient, master_key_header: dict[str, str]
) -> None:
    headers = _keyed(rpm_client, master_key_header, "rpm-search")

    resp = rpm_client.post(f"{API_ROOT}/search/fake-search", json=SEARCH_PAYLOAD, headers=headers)

    assert resp.status_code == 200, resp.text
    assert (resp.headers["X-RateLimit-Limit"], resp.headers["X-RateLimit-Remaining"]) == ("3", "2")
    assert int(resp.headers["X-RateLimit-Reset"]) > 0


def test_a_refused_search_carries_no_rate_limit_headers(
    rpm_client: TestClient, master_key_header: dict[str, str]
) -> None:
    headers = _keyed(rpm_client, master_key_header, "rpm-refused")

    resp = rpm_client.post(f"{API_ROOT}/search/nope", json=SEARCH_PAYLOAD, headers=headers)

    assert resp.status_code == 400, resp.text
    assert "X-RateLimit-Limit" not in resp.headers


class _UnreadablePolicy:
    """A web search policy whose stored rules cannot be read."""

    async def resolve(
        self, workspace_id: uuid.UUID, requested_tools: Sequence[WebTool]
    ) -> ResolvedWebSearchConfig | None:
        raise WebSearchPolicyResolutionFailedError(WebSearchPolicyResolutionFailure.STORED_POLICY_INVALID)


def test_a_policy_that_cannot_be_read_is_a_503_naming_why(
    client: TestClient, master_key_header: dict[str, str], api_key_header: dict[str, str], api_key_obj: dict[str, Any]
) -> None:
    client.app.dependency_overrides[get_workspace_web_search_policies] = _UnreadablePolicy  # type: ignore[attr-defined]

    resp = client.post(f"{API_ROOT}/search/fake-search", json=SEARCH_PAYLOAD, headers=api_key_header)

    assert resp.status_code == 503, resp.text
    message = WebSearchPolicyResolutionFailure.STORED_POLICY_INVALID.message
    assert resp.json()["detail"] == message
    assert resp.headers[REQUEST_ID_HEADER]
    (row,) = _search_rows(client, master_key_header, api_key_obj["user_id"])
    assert (row["status"], row["status_code"], row["error_message"], row["model"]) == (
        "error",
        503,
        message,
        "fake-search",
    )


def test_every_usage_row_names_its_request_its_workspace_and_counts_toward_budget(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """A served search, a failed one and a refused one each write one row the request's id groups."""
    headers = _keyed(client, master_key_header, "row-shapes")
    failing = {**SEARCH_PAYLOAD, "provider_options": {"error": "http_error", "error_status": 503}}

    served = client.post(f"{API_ROOT}/search/fake-search", json=SEARCH_PAYLOAD, headers=headers)
    failed = client.post(f"{API_ROOT}/search/fake-search", json=failing, headers=headers)
    refused = client.post(f"{API_ROOT}/search/nope", json=SEARCH_PAYLOAD, headers=headers)

    assert [served.status_code, failed.status_code, refused.status_code] == [200, 502, 400]
    rows = {row["request_group_id"]: row for row in _search_rows(client, master_key_header, "row-shapes")}
    assert set(rows) == {resp.headers[REQUEST_ID_HEADER] for resp in (served, failed, refused)}
    ok, error, refusal = (rows[resp.headers[REQUEST_ID_HEADER]] for resp in (served, failed, refused))
    assert (ok["status"], ok["status_code"], ok["error_message"]) == ("success", None, None)
    assert (ok["prompt_tokens"], ok["completion_tokens"], ok["total_tokens"]) == (0, 0, 0)
    assert (error["status"], error["status_code"], error["cost"]) == ("error", 503, None)
    assert (error["prompt_tokens"], error["model"], error["provider"]) == (None, "fake-search", "fake")
    assert (refusal["status"], refusal["status_code"], refusal["cost"]) == ("error", 400, None)
    assert (refusal["prompt_tokens"], refusal["model"], refusal["provider"]) == (None, "nope", None)
    for row in (ok, error, refusal):
        assert row["counts_toward_budget"] is True
        assert row["latency_ms"] is not None
        assert row["api_key_id"] is not None
    workspaces = set(db_session.scalars(select(UsageLog.workspace_id).where(UsageLog.user_id == "row-shapes")).all())
    assert workspaces == {uuid.UUID(_default_workspace_id(client, master_key_header))}


# A deployment that searches only through the legacy settings, as otari.ai did before it had search tools.
_LEGACY_TAVILY = {"search_tools": {}, "web_search_provider": "tavily", "web_search_provider_api_key": "tvly-ours"}
_TAVILY_ANSWER = {
    "results": [
        {"url": "https://example.com/tavily", "title": "Tavily", "content": "A snippet.", "raw_content": "The page."}
    ]
}


@pytest.fixture
def legacy_client(test_config: GatewayConfig, monkeypatch: pytest.MonkeyPatch) -> Generator[TestClient]:
    monkeypatch.delenv("OTARI_WEB_SEARCH_URL", raising=False)
    yield from _client_on(test_config, **_LEGACY_TAVILY)


def _provider_answers(client: TestClient, answer: dict[str, Any], status_code: int = 200) -> list[httpx.Request]:
    """Route the app's web provider client to a provider that answers ``answer``, and keep what it was sent."""
    seen: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status_code, json=answer)

    async def web_provider_client() -> AsyncIterator[httpx.AsyncClient]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as answering:
            yield answering

    client.app.dependency_overrides[get_web_provider_client] = web_provider_client  # type: ignore[attr-defined]
    return seen


def test_a_deployment_with_only_the_legacy_settings_serves_unnamed_and_named_searches_on_them(
    legacy_client: TestClient, master_key_header: dict[str, str]
) -> None:
    client = legacy_client
    headers = _keyed(client, master_key_header, "legacy-user")
    _price(client, master_key_header, "otari:web_search", 5000.0)
    seen = _provider_answers(client, _TAVILY_ANSWER)

    unnamed = client.post(f"{API_ROOT}/search", json={**SEARCH_PAYLOAD, "max_results": 3}, headers=headers)
    by_path = client.post(f"{API_ROOT}/search/tavily", json=SEARCH_PAYLOAD, headers=headers)
    by_body = client.post(f"{API_ROOT}/search", json={**SEARCH_PAYLOAD, "search_tool_name": "tavily"}, headers=headers)

    for resp in (unnamed, by_path, by_body):
        assert resp.status_code == 200, resp.text
        assert resp.json()["search_tool"] == "tavily"
        assert resp.json()["results"][0]["url"] == "https://example.com/tavily"
        assert (resp.headers[COST_USD_HEADER], resp.headers[PRICING_SOURCE_HEADER]) == ("0.005000", "deployment")
    assert len(seen) == 3
    sent = json.loads(seen[0].content)
    assert (seen[0].url.host, seen[0].url.path) == ("api.tavily.com", "/search")
    assert seen[0].headers["authorization"] == "Bearer tvly-ours"
    # Page text, as the in-loop search on the same settings has always asked for.
    assert (sent["include_raw_content"], sent["max_results"]) == (True, 3)
    rows = _search_rows(client, master_key_header, "legacy-user")
    assert {(row["status"], row["model"], row["provider"]) for row in rows} == {("success", "tavily", "tavily")}
    assert [row["cost"] for row in rows] == pytest.approx([0.005] * 3)


def test_a_legacy_only_deployment_refuses_another_name_listing_its_engine(
    legacy_client: TestClient, master_key_header: dict[str, str]
) -> None:
    headers = _keyed(legacy_client, master_key_header, "legacy-unknown")
    seen = _provider_answers(legacy_client, _TAVILY_ANSWER)

    by_path = legacy_client.post(f"{API_ROOT}/search/brave", json=SEARCH_PAYLOAD, headers=headers)
    by_body = legacy_client.post(
        f"{API_ROOT}/search", json={**SEARCH_PAYLOAD, "search_tool_name": "web_search"}, headers=headers
    )

    for resp in (by_path, by_body):
        assert resp.status_code == 400, resp.text
        assert resp.json()["detail"].endswith("Available: tavily.")
    assert seen == []


def test_a_legacy_search_is_refused_where_the_workspace_turned_web_access_off(
    legacy_client: TestClient, master_key_header: dict[str, str]
) -> None:
    headers = _keyed(legacy_client, master_key_header, "legacy-off")
    _stub_policy(legacy_client, _policy(enabled=False))
    seen = _provider_answers(legacy_client, _TAVILY_ANSWER)

    unnamed = legacy_client.post(f"{API_ROOT}/search", json=SEARCH_PAYLOAD, headers=headers)
    named = legacy_client.post(f"{API_ROOT}/search/tavily", json=SEARCH_PAYLOAD, headers=headers)

    assert [unnamed.status_code, named.status_code] == [403, 403]
    assert seen == []


def test_a_keys_allowed_tools_grants_the_legacy_engine_by_its_name(
    legacy_client: TestClient, master_key_header: dict[str, str]
) -> None:
    client = legacy_client
    _provider_answers(client, _TAVILY_ANSWER)
    statuses: dict[str, int] = {}
    for allowed in ("tavily", "builtin_fetch"):
        created = client.post(
            f"{API_ROOT}/keys",
            json={"key_name": allowed, "allowed_tools": [allowed], "scopes": ["web:search"]},
            headers=master_key_header,
        )
        assert created.status_code == 200, created.text
        headers = {API_KEY_HEADER: f"Bearer {created.json()['key']}"}
        statuses[allowed] = client.post(f"{API_ROOT}/search", json=SEARCH_PAYLOAD, headers=headers).status_code

    assert statuses == {"tavily": 200, "builtin_fetch": 403}


def test_an_unpriced_legacy_search_is_refused_naming_the_web_search_row(
    test_config: GatewayConfig, master_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OTARI_WEB_SEARCH_URL", raising=False)
    for client in _client_on(test_config, require_pricing=True, **_LEGACY_TAVILY):
        headers = _keyed(client, master_key_header, "legacy-unpriced")
        seen = _provider_answers(client, _TAVILY_ANSWER)

        resp = client.post(f"{API_ROOT}/search/tavily", json=SEARCH_PAYLOAD, headers=headers)

        assert resp.status_code == 402, resp.text
        assert resp.headers["Otari-Error-Code"] == "pricing_required"
        assert "model_key 'otari:web_search'" in resp.json()["detail"]
        assert seen == []


def test_a_legacy_searxng_backend_serves_a_direct_search_through_any_search(
    test_config: GatewayConfig, master_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OTARI_WEB_SEARCH_URL", raising=False)
    for client in _client_on(test_config, search_tools={}, web_search_url="http://searxng:8080"):
        headers = _keyed(client, master_key_header, "legacy-searxng")
        seen = _searxng_answers(client)

        resp = client.post(f"{API_ROOT}/search/searxng", json=SEARCH_PAYLOAD, headers=headers)

        assert resp.status_code == 200, resp.text
        assert resp.json()["search_tool"] == "searxng"
        [request] = seen
        assert (request.url.host, request.url.path) == ("searxng", "/search")
        assert request.url.params["engines"] == "duckduckgo,mojeek,qwant,wikipedia"


def test_a_deployment_with_a_search_tool_ignores_the_legacy_settings_for_direct_search(
    test_config: GatewayConfig, master_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OTARI_WEB_SEARCH_URL", raising=False)
    one_tool = {"fake-search": _search_tools()["fake-search"]}
    legacy = {**_LEGACY_TAVILY, "search_tools": one_tool}
    for client in _client_on(test_config, **legacy):
        headers = _keyed(client, master_key_header, "legacy-shadowed")
        seen = _provider_answers(client, _TAVILY_ANSWER)

        named = client.post(f"{API_ROOT}/search/tavily", json=SEARCH_PAYLOAD, headers=headers)
        unnamed = client.post(f"{API_ROOT}/search", json=SEARCH_PAYLOAD, headers=headers)

        assert named.status_code == 400, named.text
        assert named.json()["detail"] == "Unknown search tool 'tavily'. Available: fake-search."
        assert unnamed.status_code == 200, unnamed.text
        assert unnamed.json()["search_tool"] == "fake-search"
        assert seen == []


def test_a_fetch_tool_named_like_the_legacy_engine_keeps_it_from_direct_search(
    test_config: GatewayConfig, master_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A key granted the fetch tool by name would otherwise run a deployment-paid search under the same grant."""
    monkeypatch.delenv("OTARI_WEB_SEARCH_URL", raising=False)
    shared_name = {**_LEGACY_TAVILY, "fetch_tools": {"tavily": {"provider": "fake"}}}
    for client in _client_on(test_config, **shared_name):
        headers = _keyed(client, master_key_header, "legacy-fetch-name")
        seen = _provider_answers(client, _TAVILY_ANSWER)

        named = client.post(f"{API_ROOT}/search/tavily", json=SEARCH_PAYLOAD, headers=headers)
        unnamed = client.post(f"{API_ROOT}/search", json=SEARCH_PAYLOAD, headers=headers)
        catalog = client.get(f"{API_ROOT}/search-tools/catalog", headers=headers)

        assert [named.status_code, unnamed.status_code] == [400, 400]
        assert named.json()["detail"].startswith("No search tools are configured.")
        assert catalog.json()["data"] == []
        assert seen == []


_BRAVE_ANSWER = {
    "web": {"results": [{"url": "https://example.com/brave", "title": "Brave", "description": "A snippet."}]}
}


def test_a_legacy_brave_pair_serves_a_direct_search_on_its_adapter(
    test_config: GatewayConfig, master_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OTARI_WEB_SEARCH_URL", raising=False)
    legacy = {"search_tools": {}, "web_search_provider": "brave", "web_search_provider_api_key": "brv-ours"}
    for client in _client_on(test_config, **legacy):
        headers = _keyed(client, master_key_header, "legacy-brave")
        seen = _provider_answers(client, _BRAVE_ANSWER)

        resp = client.post(
            f"{API_ROOT}/search/brave",
            json={**SEARCH_PAYLOAD, "include_raw": True, "provider_options": {"country": "DE"}},
            headers=headers,
        )

        assert resp.status_code == 200, resp.text
        assert resp.json()["search_tool"] == "brave"
        assert resp.json()["results"][0]["url"] == "https://example.com/brave"
        assert resp.json()["raw"] == _BRAVE_ANSWER
        [request] = seen
        assert (request.url.host, request.url.path) == ("api.search.brave.com", "/res/v1/web/search")
        assert request.headers["x-subscription-token"] == "brv-ours"
        assert (request.url.params["q"], request.url.params["country"]) == (SEARCH_PAYLOAD["query"], "DE")


def test_an_unnamed_call_on_a_brave_organization_key_runs_on_its_adapter(
    default_tool_client: TestClient, master_key_header: dict[str, str]
) -> None:
    client = default_tool_client
    headers = _keyed(client, master_key_header, "brave-key-user")
    credential = WebSearchCredential(provider="brave", source=WebToolCredentialSource.ORG, api_key="brave-key")
    _stub_policy(client, _policy(credential=credential))
    seen = _provider_answers(client, _BRAVE_ANSWER)

    resp = client.post(f"{API_ROOT}/search", json=SEARCH_PAYLOAD, headers=headers)

    assert resp.status_code == 200, resp.text
    assert resp.json()["results"][0]["url"] == "https://example.com/brave"
    [request] = seen
    assert (request.url.host, request.headers["x-subscription-token"]) == ("api.search.brave.com", "brave-key")
