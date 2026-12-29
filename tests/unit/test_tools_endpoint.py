"""Endpoint tests for GET /api/v1/tools (gateway-run tool discovery)."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from gateway.api.deps import reset_config
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.core.database import reset_db
from gateway.main import create_app

AUTH = {"Authorization": "Bearer sk-test-master"}
# A search tool, so the deployment runs web search.
SEARCH_TOOLS = {"searxng": {"provider": "searxng", "api_base": "http://searxng:8080"}}


@pytest.fixture(autouse=True)
def _no_tool_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keep the ambient environment from deciding what the endpoint reports."""
    for name in ("OTARI_WEB_SEARCH_URL", "OTARI_SANDBOX_URL", "OTARI_WEB_SEARCH_INTERCEPT"):
        monkeypatch.delenv(name, raising=False)
    yield
    # Each test builds its own app; drop the process-global config/engine so one
    # app's config or engine cannot leak into the next test.
    reset_config()
    reset_db()


def _client(tmp_path: Path, **overrides: Any) -> TestClient:
    config = GatewayConfig(
        database_url=f"sqlite:///{tmp_path / 'tools-test.db'}",
        master_key="sk-test-master",
        **overrides,
    )
    return TestClient(create_app(config))


def _tools(client: TestClient) -> dict[str, Any]:
    body = client.get(f"{API_ROOT}/tools", headers=AUTH).json()
    assert body["object"] == "list"
    return {tool["id"]: tool for tool in body["data"]}


def test_requires_auth(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        assert client.get(f"{API_ROOT}/tools").status_code == 401


def test_lists_gateway_tools_with_schemas_and_examples(tmp_path: Path) -> None:
    with _client(tmp_path, web_fetch_enabled=True) as client:
        tools = _tools(client)

    assert set(tools) == {"otari_web_search", "otari_web_fetch", "otari_code_execution", "otari_file_search"}
    web_search = tools["otari_web_search"]
    assert web_search["object"] == "tool"
    assert web_search["example"] == {"type": "otari_web_search"}
    # The schema advertised is the one the model is actually given.
    assert web_search["input_schema"]["required"] == ["query"]
    assert "query" in web_search["input_schema"]["properties"]
    assert tools["otari_code_execution"]["input_schema"]["required"] == ["language", "code"]
    web_fetch = tools["otari_web_fetch"]
    assert web_fetch["available"] is True
    assert web_fetch["accepted_types"] == ["otari_web_fetch"]
    assert web_fetch["example"] == {"type": "otari_web_fetch"}
    assert web_fetch["input_schema"]["required"] == ["url"]


def test_unconfigured_tools_are_listed_as_unavailable(tmp_path: Path) -> None:
    """Unavailable tools stay discoverable so the operator can enable or configure them."""
    with _client(tmp_path) as client:
        tools = _tools(client)

    for tool_id in ("otari_web_search", "otari_web_fetch", "otari_code_execution"):
        assert (tools[tool_id]["available"], tools[tool_id]["reason"]) == (False, "not_configured")
    # A deployment with no sandbox runs no language, so none is listed.
    assert "enum" not in tools["otari_code_execution"]["input_schema"]["properties"]["language"]


@pytest.mark.parametrize(
    ("files_api_enabled", "reason", "accepted"),
    [(True, None, ["otari_file_search", "file_search"]), (False, "not_configured", ["otari_file_search"])],
)
def test_file_search_is_listed_with_the_function_the_model_is_given(
    tmp_path: Path, files_api_enabled: bool, reason: str | None, accepted: list[str]
) -> None:
    with _client(tmp_path, files_api_enabled=files_api_enabled) as client:
        file_search = _tools(client)["otari_file_search"]

    assert (file_search["available"], file_search["reason"]) == (reason is None, reason)
    # With Files off, OpenAI's file_search goes to the provider untouched.
    assert file_search["accepted_types"] == accepted
    assert file_search["input_schema"]["required"] == ["query"]
    assert set(file_search["input_schema"]["properties"]) == {"query"}
    assert file_search["example"]["type"] == "otari_file_search"
    assert file_search["example"]["vector_store_ids"]
    assert file_search["direct_available"] is None


def test_configured_tools_report_available(tmp_path: Path) -> None:
    with _client(
        tmp_path,
        web_fetch_enabled=True,
        search_tools=SEARCH_TOOLS,
        sandbox_url="http://sandbox:8000",
    ) as client:
        tools = _tools(client)

    for tool_id in ("otari_web_search", "otari_web_fetch", "otari_code_execution"):
        assert (tools[tool_id]["available"], tools[tool_id]["reason"]) == (True, None)
    # The languages listed are the ones the deployment's sandbox runs.
    assert tools["otari_code_execution"]["input_schema"]["properties"]["language"]["enum"] == ["python"]


def test_accepted_types_are_canonical_only_by_default(tmp_path: Path) -> None:
    with _client(tmp_path, search_tools=SEARCH_TOOLS) as client:
        tools = _tools(client)

    assert tools["otari_web_search"]["accepted_types"] == ["otari_web_search"]
    assert tools["otari_code_execution"]["accepted_types"] == ["otari_code_execution"]


def test_interception_advertises_the_provider_named_keywords(tmp_path: Path) -> None:
    with _client(tmp_path, search_tools=SEARCH_TOOLS, web_search_intercept=True) as client:
        tools = _tools(client)

    assert tools["otari_web_search"]["accepted_types"] == [
        "otari_web_search",
        "web_search",
        "web_search_<date>",
    ]
    # Code execution has no interception mode.
    assert tools["otari_code_execution"]["accepted_types"] == ["otari_code_execution"]


def test_interception_advertises_nothing_extra_without_a_search(tmp_path: Path) -> None:
    """Admission leaves a provider's own keywords to the provider when the deployment cannot search."""
    with _client(tmp_path, web_search_intercept=True) as client:
        tools = _tools(client)

    assert tools["otari_web_search"]["accepted_types"] == ["otari_web_search"]


def test_interception_from_env_is_reflected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_WEB_SEARCH_INTERCEPT", "true")
    with _client(tmp_path, search_tools=SEARCH_TOOLS) as client:
        tools = _tools(client)

    assert "web_search" in tools["otari_web_search"]["accepted_types"]


def test_available_reflects_the_env_url_for_a_pure_env_deployment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OTARI_WEB_SEARCH_URL", "http://searxng:8080")
    with _client(tmp_path) as client:
        tools = _tools(client)

    assert tools["otari_web_search"]["available"] is True


def test_a_configured_sandbox_advertises_the_provider_keywords_it_may_claim(tmp_path: Path) -> None:
    with _client(tmp_path, sandbox_url="http://sandbox:8080") as client:
        auto = _tools(client)["otari_code_execution"]["accepted_types"]
    with _client(tmp_path, sandbox_url="http://sandbox:8080", code_execution_executor="provider") as client:
        provider_only = _tools(client)["otari_code_execution"]["accepted_types"]

    assert auto == ["otari_code_execution", "code_execution", "code_interpreter", "code_execution_<date>"]
    assert provider_only == ["otari_code_execution"]


def test_direct_availability_follows_what_the_deployment_runs(tmp_path: Path) -> None:
    """Search and fetch say whether their direct endpoints would run; code execution has none here."""
    with _client(tmp_path) as client:
        unconfigured = _tools(client)
    reset_config()
    reset_db()
    with _client(tmp_path, web_fetch_enabled=True, search_tools=SEARCH_TOOLS) as client:
        configured = _tools(client)

    assert [unconfigured[t]["direct_available"] for t in ("otari_web_search", "otari_web_fetch")] == [False, False]
    assert [configured[t]["direct_available"] for t in ("otari_web_search", "otari_web_fetch")] == [True, True]
    assert configured["otari_code_execution"]["direct_available"] is None
