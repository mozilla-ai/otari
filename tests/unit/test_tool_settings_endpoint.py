"""Endpoint tests for /api/v1/tool-settings (sqlite-backed TestClient)."""

import logging
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from gateway.api.routes import tool_settings
from gateway.core.config import API_ROOT, GatewayConfig, load_config
from gateway.main import create_app
from gateway.models.tools import SearchToolCredential
from gateway.services.guardrail_catalog import clear_guardrail_catalog_cache
from gateway.services.runtime_settings_service import SettingValue
from gateway.services.tools import SearchToolService, web_search_intercept_enabled
from gateway.services.tools._search_tool_overlay import _apply_settings, record_read_settings, reset_search_tool_cache

AUTH = {"Authorization": "Bearer sk-test-master"}


@pytest.fixture(autouse=True)
def _fresh_guardrail_catalog() -> Iterator[None]:
    """The profile list is cached per worker, and each test here stubs its own service."""
    clear_guardrail_catalog_cache()
    yield
    clear_guardrail_catalog_cache()


def _config(tmp_path: Path, **overrides: Any) -> GatewayConfig:
    return GatewayConfig(
        database_url=f"sqlite:///{tmp_path / 'tool-settings-test.db'}",
        master_key="sk-test-master",
        **overrides,
    )


def _client(tmp_path: Path, **overrides: Any) -> TestClient:
    return TestClient(create_app(_config(tmp_path, **overrides)))


def _fields(body: dict[str, Any]) -> dict[str, Any]:
    return {f["key"]: f for f in body["fields"]}


def test_requires_master_key(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        assert client.get(f"{API_ROOT}/tool-settings").status_code == 401
        assert client.get(f"{API_ROOT}/tool-settings", headers={"Authorization": "Bearer nope"}).status_code == 401


def test_get_reports_effective_values(tmp_path: Path) -> None:
    with _client(tmp_path, sandbox_url="http://sandbox:8000", web_search_max_results=7) as client:
        body = client.get(f"{API_ROOT}/tool-settings", headers=AUTH).json()
    fields = _fields(body)
    assert fields["sandbox_url"]["value"] == "http://sandbox:8000"
    assert fields["sandbox_url"]["service"] == "sandbox"
    assert fields["sandbox_url"]["type"] == "url"
    assert fields["web_search_max_results"]["value"] == 7
    assert fields["web_search_extract"]["type"] == "bool"


def test_get_reports_the_sandbox_provider(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        body = client.get(f"{API_ROOT}/tool-settings", headers=AUTH).json()
    assert body["sandbox_provider"] == "protocol"


def test_the_sandbox_provider_is_withheld_with_the_endpoints() -> None:
    config = GatewayConfig.model_validate({"sandbox_provider": "E2B "})
    assert tool_settings._current_fields(config).sandbox_provider == "e2b"
    assert tool_settings._current_fields(config, include_urls=False).sandbox_provider is None


def test_get_redacts_url_password(tmp_path: Path) -> None:
    with _client(tmp_path, guardrails_url="https://user:secret@guardrails:8000") as client:
        body = client.get(f"{API_ROOT}/tool-settings", headers=AUTH).json()
    value = _fields(body)["guardrails_url"]["value"]
    assert "secret" not in value
    assert "***" in value


def test_patch_persists_and_hot_applies(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        resp = client.patch(
            f"{API_ROOT}/tool-settings",
            headers=AUTH,
            json={"sandbox_url": "http://sandbox:8000", "web_search_max_results": 10},
        )
        assert resp.status_code == 200
        # The running config was mutated (hot-apply) and the GET reflects it.
        app_config: GatewayConfig = client.app.state.config  # type: ignore[attr-defined]
        assert app_config.sandbox_url == "http://sandbox:8000"
        assert app_config.web_search_max_results == 10
        fields = _fields(client.get(f"{API_ROOT}/tool-settings", headers=AUTH).json())
        assert fields["sandbox_url"]["value"] == "http://sandbox:8000"


def test_patch_accepts_bundled_sidecar_urls(tmp_path: Path) -> None:
    # T1: the primary use case. Private/loopback sidecar URLs must be settable;
    # a deny-private gate here would break the default docker-compose deployment.
    with _client(tmp_path) as client:
        resp = client.patch(
            f"{API_ROOT}/tool-settings",
            headers=AUTH,
            json={
                "sandbox_url": "http://sandbox:8000",
                "guardrails_url": "http://localhost:8000",
            },
        )
    assert resp.status_code == 200


def test_patch_rejects_non_web_scheme(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        resp = client.patch(f"{API_ROOT}/tool-settings", headers=AUTH, json={"sandbox_url": "file:///etc/passwd"})
    assert resp.status_code == 422
    # Nothing was stored.
    with _client(tmp_path) as client:
        assert _fields(client.get(f"{API_ROOT}/tool-settings", headers=AUTH).json())["sandbox_url"]["value"] is None


def test_patch_rejects_out_of_bounds_max_results(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        # ge=1 is enforced by the request model (422) before it even reaches the service.
        assert (
            client.patch(f"{API_ROOT}/tool-settings", headers=AUTH, json={"web_search_max_results": 0}).status_code
            == 422
        )


def test_patch_clear_falls_back_and_survives_restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Model a deployment configured via env: OTARI_SANDBOX_URL is what a real
    # deployment sets (or what YAML is bridged into), and it is what the read path
    # falls back to when an override is cleared. (A directly-constructed config
    # value with no env twin has nothing to fall back to; that is not a real path.)
    db = f"sqlite:///{tmp_path / 'clear-test.db'}"
    monkeypatch.setenv("OTARI_SANDBOX_URL", "http://env-default:8080")
    with TestClient(create_app(GatewayConfig(database_url=db, master_key="sk-test-master"))) as client:
        # Override it, then clear it back to the configured default.
        client.patch(f"{API_ROOT}/tool-settings", headers=AUTH, json={"sandbox_url": "http://override:9999"})
        assert client.app.state.config.sandbox_url == "http://override:9999"  # type: ignore[attr-defined]
        client.patch(f"{API_ROOT}/tool-settings", headers=AUTH, json={"sandbox_url": None})
        # Cleared: the read path falls back to the configured env value, not "nothing".
        fields = _fields(client.get(f"{API_ROOT}/tool-settings", headers=AUTH).json())
        assert fields["sandbox_url"]["value"] == "http://env-default:8080"

    # Restart: the cleared override ("") is re-applied as None; the read path again
    # falls back to the configured env value.
    with TestClient(create_app(GatewayConfig(database_url=db, master_key="sk-test-master"))) as client2:
        fields2 = _fields(client2.get(f"{API_ROOT}/tool-settings", headers=AUTH).json())
        assert fields2["sandbox_url"]["value"] == "http://env-default:8080"


def test_a_stored_web_search_url_is_announced_at_the_next_start_without_its_value(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    db = f"sqlite:///{tmp_path / 'legacy-test.db'}"
    with TestClient(create_app(GatewayConfig(database_url=db, master_key="sk-test-master"))) as client:
        stored = client.patch(
            f"{API_ROOT}/tool-settings", headers=AUTH, json={"web_search_url": "http://user:hunter2@searxng:8080"}
        )
        assert stored.status_code == 200

    caplog.set_level(logging.WARNING, logger="gateway")
    with TestClient(create_app(GatewayConfig(database_url=db, master_key="sk-test-master"))):
        pass

    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert "web_search_url is stored through the dashboard" in logged
    assert "converts it into a stored search tool named searxng" in logged
    assert "configuration file or the environment" not in logged
    assert "hunter2" not in logged


def test_test_endpoint_reports_reachable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _Resp:
        status_code = 200

    async def fake_get(self: Any, url: str) -> _Resp:  # noqa: ARG001
        return _Resp()

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    with _client(tmp_path) as client:
        resp = client.post(
            f"{API_ROOT}/tool-settings/web_search/test", headers=AUTH, json={"url": "http://searxng:8080"}
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert "200" in body["reason"]


def test_test_endpoint_reports_unreachable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_get(self: Any, url: str) -> Any:  # noqa: ARG001
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    with _client(tmp_path) as client:
        resp = client.post(f"{API_ROOT}/tool-settings/sandbox/test", headers=AUTH, json={"url": "http://localhost:1"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is False
    assert "unreachable" in body["reason"]


@pytest.mark.parametrize(
    "url",
    ["http://xn--/", "http://a..b/", "http://é..b/", "http://host:abc/"],
    ids=["unencodable host", "empty label", "not ASCII", "port"],
)
def test_test_endpoint_reports_a_url_that_cannot_be_dialed(tmp_path: Path, url: str) -> None:
    """httpx refuses these before any connection, with an error that is not an httpx.HTTPError."""
    with _client(tmp_path) as client:
        resp = client.post(f"{API_ROOT}/tool-settings/web_search/test", headers=AUTH, json={"url": url})
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is False
    assert "unreachable" in body["reason"]


def test_test_endpoint_rejects_unsafe_url(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        resp = client.post(f"{API_ROOT}/tool-settings/sandbox/test", headers=AUTH, json={"url": "file:///etc/passwd"})
    assert resp.status_code == 422


def test_test_endpoint_unknown_service(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        resp = client.post(f"{API_ROOT}/tool-settings/bogus/test", headers=AUTH, json={"url": "http://x:8080"})
    assert resp.status_code == 404


def test_a_setting_reverted_by_another_replica_is_applied_again(tmp_path: Path) -> None:
    """After a PATCH this worker has read its own value, so another replica restoring the old one
    is a change it must still apply rather than treat as one it already read.
    """
    reset_search_tool_cache()
    app = create_app(_config(tmp_path))
    with TestClient(app) as client:
        config: GatewayConfig = app.state.config
        record_read_settings({"web_search_url": "http://one:8080"})
        patched = client.patch(f"{API_ROOT}/tool-settings", headers=AUTH, json={"web_search_url": "http://two:8080"})
        assert patched.status_code == 200
        assert config.web_search_url == "http://two:8080"

        reverted: dict[str, SettingValue] = {"web_search_url": "http://one:8080"}
        _apply_settings(config, reverted)
        assert config.web_search_url == "http://one:8080"

    reset_search_tool_cache()


def test_patch_persists_the_sandbox_image(tmp_path: Path) -> None:
    """The deployment's own image is an operator setting like the URL beside it (#740).

    The workspace allow-list is deliberately *not* one: it is the supply-chain
    gate a workspace policy is checked against, so it stays config/env-only and
    a PATCH naming it is rejected rather than quietly ignored.
    """
    with _client(tmp_path) as client:
        patched = client.patch(
            f"{API_ROOT}/tool-settings",
            json={"sandbox_session_image": "mzdotai/otari-sandbox-container:latest"},
            headers=AUTH,
        )
        assert patched.status_code == 200, patched.text
        fields = _fields(client.get(f"{API_ROOT}/tool-settings", headers=AUTH).json())

    assert fields["sandbox_session_image"]["value"] == "mzdotai/otari-sandbox-container:latest"
    assert fields["sandbox_session_image"]["service"] == "sandbox"
    assert "sandbox_allowed_session_images" not in fields


def _stub_guardrails_service(
    monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], httpx.Response]
) -> None:
    """Answer the guardrails service's ``GET /profiles`` from ``handler``.

    Through the transport rather than by patching a method, because the catalog
    streams the body to cap its size and so calls no single request method.
    """
    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient  # captured before patching, to avoid recursion

    def factory(*_args: object, **_kwargs: object) -> httpx.AsyncClient:
        return real_async_client(transport=transport)

    monkeypatch.setattr("gateway.services.guardrail_catalog.httpx.AsyncClient", factory)


def test_guardrail_profiles_lists_what_the_service_built(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://anyguardrails:8000/profiles"
        return httpx.Response(200, json=[{"name": "house-policy", "guardrail_name": "any_llm"}])

    _stub_guardrails_service(monkeypatch, handler)
    with _client(tmp_path, guardrails_url="http://anyguardrails:8000") as client:
        resp = client.get(f"{API_ROOT}/tool-settings/guardrails/profiles", headers=AUTH)

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["available"] is True
    assert body["profiles"][0]["profile"] == "house-policy"
    assert "policy" in {parameter["name"] for parameter in body["profiles"][0]["parameters"]}


def test_guardrail_profiles_reports_an_unconfigured_service(tmp_path: Path) -> None:
    """A deployment with no guardrails service gets a reason, not an error.

    This drives the page an operator configures guardrails on, so it has to
    render before the service they are configuring exists.
    """
    with _client(tmp_path) as client:
        resp = client.get(f"{API_ROOT}/tool-settings/guardrails/profiles", headers=AUTH)

    assert resp.status_code == 200
    body = resp.json()
    assert body["available"] is False
    assert body["profiles"] == []
    assert body["reason"]


def test_guardrail_profiles_never_returns_the_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The reader router serves a tenant, from whom the GET above withholds URLs."""

    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    _stub_guardrails_service(monkeypatch, handler)
    with _client(tmp_path, guardrails_url="https://guardrails.internal.example") as client:
        resp = client.get(f"{API_ROOT}/tool-settings/guardrails/profiles", headers=AUTH)

    assert resp.status_code == 200
    assert "guardrails.internal.example" not in resp.text


def test_guardrail_profiles_requires_a_credential(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        assert client.get(f"{API_ROOT}/tool-settings/guardrails/profiles").status_code == 401
        assert (
            client.get(
                f"{API_ROOT}/tool-settings/guardrails/profiles", headers={"Authorization": "Bearer nope"}
            ).status_code
            == 401
        )


def test_guardrail_profiles_answers_a_workspace_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Otari#2690: a profile name is what a caller sends, so a caller can list them."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[{"name": "prompt-injection", "guardrail_name": "injec_guard"}])

    _stub_guardrails_service(monkeypatch, handler)
    with _client(tmp_path, guardrails_url="http://anyguardrails:8000") as client:
        created = client.post(f"{API_ROOT}/keys", json={"key_name": "tenant"}, headers=AUTH)
        assert created.status_code in (200, 201), created.text
        resp = client.get(f"{API_ROOT}/tool-settings/guardrails/profiles", headers={"Otari-Key": created.json()["key"]})

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["available"] is True
    assert [row["profile"] for row in body["profiles"]] == ["prompt-injection"]
    assert "anyguardrails" not in resp.text


def test_guardrail_profiles_refuses_an_oversized_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The timeout bounds how long the answer takes, not how much of it is held."""

    def handler(_request: httpx.Request) -> httpx.Response:
        row = {"name": "x" * 200, "guardrail_name": "injec_guard"}
        return httpx.Response(200, json=[row] * 20_000)

    _stub_guardrails_service(monkeypatch, handler)
    with _client(tmp_path, guardrails_url="http://anyguardrails:8000") as client:
        resp = client.get(f"{API_ROOT}/tool-settings/guardrails/profiles", headers=AUTH)

    assert resp.status_code == 200
    body = resp.json()
    assert body["available"] is False
    assert body["profiles"] == []


def test_guardrail_catalog_lists_what_this_gateway_can_run(tmp_path: Path) -> None:
    """No service is configured, and the built-in catalog does not care."""
    with _client(tmp_path) as client:
        resp = client.get(f"{API_ROOT}/tool-settings/guardrails/catalog", headers=AUTH)

    assert resp.status_code == 200
    guardrails = resp.json()["guardrails"]
    listed = {row["guardrail_name"] for row in guardrails}
    # What this gateway can run is what it can reach over a hosted API. A
    # guardrail that would hold model weights here belongs in the service the
    # profiles read beside this one describes, and susfactor is one of those
    # despite also declaring a hosted path it gives a stored row no way to pick.
    assert "lakera_guard" in listed
    assert not listed & {"llama_guard", "injec_guard", "susfactor"}
    lakera = next(row for row in guardrails if row["guardrail_name"] == "lakera_guard")
    # The create stage is what makes this worth serving: it carries the API key.
    assert any(row["name"] == "api_key" and row["secret"] for row in lakera["create_parameters"])


def test_guardrail_catalog_requires_master_key(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        assert client.get(f"{API_ROOT}/tool-settings/guardrails/catalog").status_code == 401
        assert (
            client.get(
                f"{API_ROOT}/tool-settings/guardrails/catalog", headers={"Authorization": "Bearer nope"}
            ).status_code
            == 401
        )


def test_guardrail_catalogs_are_catalog_reads(tmp_path: Path) -> None:
    """Three routers, and both guardrail catalogs are on the one a tenant reaches.

    The built-in catalog is the picker an organization's own guardrail form
    fills from, so an owner or admin reaches it without operator standing. The
    profiles read is there too, because a profile name is what a caller sends
    (otari#2690); its answer is cached, so a worker sends ``guardrails_url`` at
    most one request per cache period.
    """
    # Router paths, so without API_ROOT: the prefix is added where they mount.
    builtin = "/tool-settings/guardrails/catalog"
    profiles = "/tool-settings/guardrails/profiles"
    operator = {route.path for route in tool_settings.operator_router.routes}  # type: ignore[attr-defined]
    reader = {route.path for route in tool_settings.reader_router.routes}  # type: ignore[attr-defined]
    catalog = {route.path for route in tool_settings.catalog_router.routes}  # type: ignore[attr-defined]

    assert {builtin, profiles} <= catalog
    assert not {builtin, profiles} & (operator | reader)


def test_the_executor_is_an_operator_setting_with_a_closed_vocabulary(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        before = _fields(client.get(f"{API_ROOT}/tool-settings", headers=AUTH).json())
        assert before["code_execution_executor"]["service"] == "sandbox"
        assert before["code_execution_executor"]["options"] == ["auto", "otari", "provider"]
        assert before["code_execution_executor"]["value"] is None
        assert before["sandbox_url"]["options"] is None

        patched = client.patch(f"{API_ROOT}/tool-settings", json={"code_execution_executor": "Otari"}, headers=AUTH)
        assert patched.status_code == 200, patched.text
        refused = client.patch(f"{API_ROOT}/tool-settings", json={"code_execution_executor": "anthropic"}, headers=AUTH)
        assert refused.status_code == 422
        after = _fields(client.get(f"{API_ROOT}/tool-settings", headers=AUTH).json())

    assert after["code_execution_executor"]["value"] == "otari"


def test_patch_accepts_defaults_that_name_instances(tmp_path: Path) -> None:
    search_tools = {"exa": {"provider": "exa", "api_key": "k"}, "local": {"provider": "searxng"}}
    fetch_tools = {"exa-fetch": {"provider": "exa", "api_key": "k"}}
    with _client(tmp_path, search_tools=search_tools, fetch_tools=fetch_tools) as client:
        for body in (
            {"web_search_default_tool": "exa", "web_fetch_default_tool": "exa-fetch", "web_search_max_calls": 4},
            {"web_search_default_tool": "none", "web_fetch_default_tool": "builtin_fetch"},
            {"web_search_default_tool": None, "web_fetch_default_tool": None, "web_search_max_calls": None},
        ):
            resp = client.patch(f"{API_ROOT}/tool-settings", headers=AUTH, json=body)
            assert resp.status_code == 200, resp.text
            fields = _fields(resp.json())
            for key, value in body.items():
                assert fields[key]["value"] == value
                assert fields[key]["service"] == "web_search"


@pytest.mark.parametrize(
    "body",
    [
        {"web_search_default_tool": "gone"},
        {"web_fetch_default_tool": "exa"},
        {"web_search_max_calls": 0},
    ],
)
def test_patch_refuses_a_default_naming_no_instance(tmp_path: Path, body: dict[str, Any]) -> None:
    search_tools = {"exa": {"provider": "exa", "api_key": "k"}, "local": {"provider": "searxng"}}
    with _client(tmp_path, search_tools=search_tools) as client:
        assert client.patch(f"{API_ROOT}/tool-settings", headers=AUTH, json=body).status_code == 422
        # Nothing was stored or applied.
        fields = _fields(client.get(f"{API_ROOT}/tool-settings", headers=AUTH).json())
        assert all(fields[key]["value"] is None for key in body)


def test_patch_accepts_a_default_naming_a_stored_search_tool(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        created = client.post(f"{API_ROOT}/search-tools", headers=AUTH, json={"name": "stored", "provider": "fake"})
        assert created.status_code in (200, 201), created.text
        resp = client.patch(f"{API_ROOT}/tool-settings", headers=AUTH, json={"web_search_default_tool": "stored"})
    assert resp.status_code == 200, resp.text
    assert _fields(resp.json())["web_search_default_tool"]["value"] == "stored"


def test_patch_stores_a_default_name_without_surrounding_spaces(tmp_path: Path) -> None:
    with _client(tmp_path, search_tools={"exa": {"provider": "exa", "api_key": "k"}}) as client:
        resp = client.patch(f"{API_ROOT}/tool-settings", headers=AUTH, json={"web_search_default_tool": " exa "})
    assert resp.status_code == 200, resp.text
    assert _fields(resp.json())["web_search_default_tool"]["value"] == "exa"


def test_patch_sees_a_search_tool_another_replica_stored(tmp_path: Path) -> None:
    """The check reloads the stored search tools first, rather than trusting this worker's overlay."""
    with _client(tmp_path) as client:
        created = client.post(f"{API_ROOT}/search-tools", headers=AUTH, json={"name": "stored", "provider": "fake"})
        assert created.status_code in (200, 201), created.text
        # As on a replica whose overlay has not refreshed since the write.
        client.app.state.config.search_tools = {}  # type: ignore[attr-defined]
        resp = client.patch(f"{API_ROOT}/tool-settings", headers=AUTH, json={"web_search_default_tool": "stored"})
    assert resp.status_code == 200, resp.text


def test_a_database_timeout_while_checking_a_default_is_a_clean_500(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bare TimeoutError from the reload is a database error like any other: rolled back, nothing stored."""

    async def _times_out(*_args: Any) -> set[str]:
        raise TimeoutError

    monkeypatch.setattr(SearchToolService, "refresh_rows", _times_out)
    with _client(tmp_path, search_tools={"exa": {"provider": "exa", "api_key": "k"}}) as client:
        resp = client.patch(f"{API_ROOT}/tool-settings", headers=AUTH, json={"web_search_default_tool": "exa"})
        assert resp.status_code == 500
        assert resp.json()["detail"] == "Database error"
        fields = _fields(client.get(f"{API_ROOT}/tool-settings", headers=AUTH).json())
        assert fields["web_search_default_tool"]["value"] is None


def test_patch_refuses_a_fetch_default_a_stored_search_tool_has_displaced(tmp_path: Path) -> None:
    """A stored search tool of the same name leaves a fetch instance out, even one this worker has not seen yet."""
    with _client(tmp_path, fetch_tools={"shared": {"provider": "fake"}}) as client:
        # Stored before the configuration file named a fetch instance the same,
        # since the API now refuses the name, and not yet seen by this worker.
        engine = create_engine(f"sqlite:///{tmp_path / 'tool-settings-test.db'}")
        try:
            with Session(engine) as session, session.begin():
                session.add(SearchToolCredential(name="shared", provider="fake"))
        finally:
            engine.dispose()
        resp = client.patch(f"{API_ROOT}/tool-settings", headers=AUTH, json={"web_fetch_default_tool": "shared"})
    assert resp.status_code == 422, resp.text


def test_clearing_web_search_intercept_keeps_the_config_file_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OTARI_WEB_SEARCH_INTERCEPT", "")
    monkeypatch.delenv("OTARI_WEB_SEARCH_INTERCEPT")
    config_file = tmp_path / "config.yml"
    database_url = f"sqlite:///{tmp_path / 'intercept.db'}"
    config_file.write_text(
        f"database_url: {database_url}\nmaster_key: sk-test-master\nweb_search_intercept: true\n", encoding="utf-8"
    )
    config = load_config(str(config_file))
    with TestClient(create_app(config)) as client:
        response = client.patch(f"{API_ROOT}/tool-settings", headers=AUTH, json={"web_search_intercept": None})
        assert response.status_code == 200, response.text
        assert web_search_intercept_enabled(config) is True

    restarted = load_config(str(config_file))
    with TestClient(create_app(restarted)):
        assert web_search_intercept_enabled(restarted) is True
