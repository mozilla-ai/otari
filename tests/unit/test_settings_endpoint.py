from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy.exc import OperationalError

from _two_client_support import another_replica
from gateway.api.routes import settings as settings_route
from gateway.api.routes.settings import _CONFIG_VIEW, _DELIBERATELY_OMITTED, _config_fields
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.main import create_app
from gateway.services import master_key_service
from gateway.services.pricing_service import configure_default_pricing, default_pricing_enabled

AUTH = {"Authorization": "Bearer sk-test-master"}


def _client(tmp_path: Path, *, default_pricing: bool = False, require_pricing: bool = True) -> TestClient:
    config = GatewayConfig(
        database_url=f"sqlite:///{tmp_path / 'settings-test.db'}",
        master_key="sk-test-master",
        default_pricing=default_pricing,
        require_pricing=require_pricing,
    )
    return TestClient(create_app(config))


def test_settings_requires_auth(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        assert client.get(f"{API_ROOT}/settings").status_code == 401


def test_settings_rejects_non_master_key(tmp_path: Path) -> None:
    # The settings route is admin-only: a token that is not the master key is rejected.
    with _client(tmp_path) as client:
        response = client.get(f"{API_ROOT}/settings", headers={"Authorization": "Bearer not-the-master-key"})
    assert response.status_code == 401


def test_rotate_master_key_rejects_configured_key(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        response = client.post(f"{API_ROOT}/settings/master-key/rotate", headers=AUTH)
    assert response.status_code == 409
    assert "configured master key" in response.json()["detail"]


def test_rotate_generated_master_key_invalidates_old_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tokens = iter(["otari-mk-old", "otari-mk-new"])
    monkeypatch.setattr(master_key_service, "generate_master_key", lambda: next(tokens))
    config = GatewayConfig(database_url=f"sqlite:///{tmp_path / 'generated-master.db'}", require_pricing=False)

    with TestClient(create_app(config)) as client:
        old_auth = {"Authorization": "Bearer otari-mk-old"}
        rotated = client.post(f"{API_ROOT}/settings/master-key/rotate", headers=old_auth)
        assert rotated.status_code == 200, rotated.text
        assert rotated.json() == {"master_key": "otari-mk-new"}

        old_response = client.get(f"{API_ROOT}/settings", headers=old_auth)
        assert old_response.status_code == 401
        new_response = client.get(f"{API_ROOT}/settings", headers={"Authorization": "Bearer otari-mk-new"})
        assert new_response.status_code == 200
        assert new_response.json()["master_key_source"] == "generated"


def test_rotate_generated_master_key_rejects_a_stale_rotation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(master_key_service, "generate_master_key", lambda: "otari-mk-old")

    async def _stale_rotation(*_: object) -> tuple[str, str]:
        raise master_key_service.MasterKeyRotationConflictError(
            "The master key was already rotated. Reload and try again."
        )

    monkeypatch.setattr(settings_route, "stage_generated_master_key_rotation", _stale_rotation)
    config = GatewayConfig(database_url=f"sqlite:///{tmp_path / 'stale-master.db'}", require_pricing=False)

    with TestClient(create_app(config)) as client:
        response = client.post(
            f"{API_ROOT}/settings/master-key/rotate", headers={"Authorization": "Bearer otari-mk-old"}
        )
    assert response.status_code == 409
    assert response.json()["detail"] == "The master key was already rotated. Reload and try again."


def test_rotation_invalidates_the_old_generated_key_on_another_replica(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokens = iter(["otari-mk-old", "otari-mk-new"])
    monkeypatch.setattr(master_key_service, "generate_master_key", lambda: next(tokens))
    database_url = f"sqlite:///{tmp_path / 'shared-master.db'}"
    first = GatewayConfig(database_url=database_url, require_pricing=False)
    second = GatewayConfig(database_url=database_url, require_pricing=False)

    with TestClient(create_app(first)) as first_client:
        with another_replica(first_client, create_app(second)) as second_client:
            old_auth = {"Authorization": "Bearer otari-mk-old"}
            rotated = first_client.post(f"{API_ROOT}/settings/master-key/rotate", headers=old_auth)
            assert rotated.status_code == 200, rotated.text

            assert second_client.get(f"{API_ROOT}/settings", headers=old_auth).status_code == 401
            assert (
                second_client.get(f"{API_ROOT}/settings", headers={"Authorization": "Bearer otari-mk-new"}).status_code
                == 200
            )


def test_settings_reports_pricing_flags(tmp_path: Path) -> None:
    with _client(tmp_path, default_pricing=True, require_pricing=False) as client:
        response = client.get(f"{API_ROOT}/settings", headers={"Authorization": "Bearer sk-test-master"})

    assert response.status_code == 200
    body = response.json()
    assert body["default_pricing"] is True
    assert body["require_pricing"] is False
    assert body["master_key_source"] == "configured"
    assert "version" in body


def test_settings_defaults(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        response = client.get(f"{API_ROOT}/settings", headers={"Authorization": "Bearer sk-test-master"})

    assert response.status_code == 200
    body = response.json()
    # default_pricing is off by default; require_pricing is fail-closed by default.
    assert body["default_pricing"] is False
    assert body["require_pricing"] is True
    assert body["master_key_source"] == "configured"


def test_settings_reports_secret_key_unset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OTARI_SECRET_KEY", raising=False)
    # As on PostgreSQL, where no key file is kept.
    monkeypatch.setattr("gateway.main.sqlite_database_file", lambda _url: None)
    with _client(tmp_path) as client:
        response = client.get(f"{API_ROOT}/settings", headers=AUTH)

    assert response.status_code == 200
    assert response.json()["secret_key_configured"] is False


def test_settings_reports_the_key_a_sqlite_deployment_generated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OTARI_SECRET_KEY", raising=False)
    with _client(tmp_path) as client:
        response = client.get(f"{API_ROOT}/settings", headers=AUTH)

    assert response.status_code == 200
    assert response.json()["secret_key_configured"] is True


def test_settings_reports_secret_key_configured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from gateway.services.secret_box import generate_secret_key

    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    with _client(tmp_path) as client:
        response = client.get(f"{API_ROOT}/settings", headers=AUTH)

    assert response.status_code == 200
    assert response.json()["secret_key_configured"] is True


def test_settings_patch_does_not_apply_when_commit_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A toggle that is persisted but never committed must not mutate this
    # worker's in-memory config or the process-wide pricing flag; otherwise a
    # failed write would leave the gateway metering against an unpersisted value.
    config = GatewayConfig(
        database_url=f"sqlite:///{tmp_path / 'settings-rollback.db'}",
        master_key="sk-test-master",
        default_pricing=False,
        require_pricing=False,
    )
    configure_default_pricing(False)  # establish a known baseline for the global flag

    async def _boom(self: object) -> None:
        raise OperationalError("commit failed", None, Exception("boom"))

    # raise_server_exceptions=False so we observe the 500 the operator would see,
    # rather than the exception being re-raised into the test.
    with TestClient(create_app(config), raise_server_exceptions=False) as client:
        monkeypatch.setattr("sqlalchemy.ext.asyncio.AsyncSession.commit", _boom)
        response = client.patch(
            f"{API_ROOT}/settings",
            headers={"Authorization": "Bearer sk-test-master"},
            json={"default_pricing": True},
        )

    assert response.status_code == 500
    # The in-memory config and the global pricing flag stay at their pre-request value.
    assert config.default_pricing is False
    assert default_pricing_enabled() is False


def test_settings_includes_full_config_view(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        body = client.get(f"{API_ROOT}/settings", headers=AUTH).json()

    fields = body["config"]
    by_key = {field["key"]: field for field in fields}

    # The startup-only fields the issue calls out are present and clearly not settable.
    startup_only = (
        "host",
        "port",
        "database_url",
        "db_pool_size",
        "cors_allow_origins",
        "cors_inference_origins",
        "budget_strategy",
        "rate_limit_rpm",
    )
    for name in startup_only:
        assert name in by_key, name
        assert by_key[name]["settable"] is False, name

    # The widened settable set is present and marked settable.
    for name in (
        "model_discovery",
        "default_pricing",
        "require_pricing",
        "reject_user_mismatch",
        "model_cache_ttl_seconds",
        "stream_missing_usage_policy",
        "model_discovery_negative_ttl_seconds",
        "model_discovery_timeout_seconds",
        "models_dev_metadata",
        "models_dev_cache_ttl_seconds",
        "vision_strategy",
        "vision_describe_model",
        "vision_describe_max_tokens",
        "budget_estimate_default_output_tokens",
    ):
        assert by_key[name]["settable"] is True, name

    # The outbound network-safety gates stay read-only on purpose.
    for name in (
        "mcp_private_hosts",
        "web_search_allow_private_hosts",
        "web_retrieval_trust_env_proxy",
        "provider_allow_private_hosts",
        "oidc_allow_private_hosts",
        "sandbox_url",
        "guardrails_url",
    ):
        assert by_key[name]["settable"] is False, name

    # The web tools' runtime settings are shown here and edited through /tool-settings.
    for name in ("web_search_default_tool", "web_fetch_default_tool", "web_search_max_calls"):
        assert by_key[name]["settable"] is False, name
        assert by_key[name]["group"] == "Tools & network access", name

    # Fields carry a group, description, and a display type.
    assert by_key["require_pricing"]["group"] == "Metering & budgets"
    assert by_key["require_pricing"]["description"]
    assert by_key["port"]["type"] == "int"
    assert by_key["cors_allow_origins"]["type"] == "list"
    assert by_key["stream_missing_usage_policy"]["type"] == "str"
    assert by_key["model_discovery_timeout_seconds"]["type"] == "float"
    # Enum fields carry their options so the dashboard can render a picker.
    assert by_key["vision_strategy"]["options"] == ["describe", "ocr", "off"]

    # Secrets and complex catalog fields are never surfaced here.
    for secret in ("master_key", "providers", "pricing", "aliases", "platform"):
        assert secret not in by_key, secret


@pytest.mark.parametrize("enabled", [False, True])
def test_web_fetch_enablement_is_visible_and_startup_only(enabled: bool) -> None:
    config = GatewayConfig(web_fetch_enabled=enabled)
    field = next(field for field in _config_fields(config) if field.key == "web_fetch_enabled")

    assert field.value is enabled
    assert field.group == "Tools & network access"
    assert field.type == "bool"
    assert field.settable is False


def test_config_view_redacts_url_credentials() -> None:
    # A production database_url (or sandbox/guardrails url) can embed a secret;
    # the config view must show the host/db but never echo the secret back, even
    # to the master-key holder. Built directly (no app), so no live DB is needed.
    config = GatewayConfig(
        database_url="postgresql+asyncpg://otari:s3cr3t-pw@db.internal:5432/otari",
        sandbox_url="https://svc:tok3n@sandbox.internal",
    )
    by_key = {field.key: field.value for field in _config_fields(config)}

    assert by_key["database_url"] == "postgresql+asyncpg://otari:***@db.internal:5432/otari"
    assert "s3cr3t-pw" not in str(by_key["database_url"])
    assert by_key["sandbox_url"] == "https://svc:***@sandbox.internal"
    assert "tok3n" not in str(by_key["sandbox_url"])
    # A credential-free URL (the sqlite default) is left untouched.
    plain = _config_fields(GatewayConfig(database_url="sqlite:///./otari.db"))
    assert {field.key: field.value for field in plain}["database_url"] == "sqlite:///./otari.db"


def test_config_view_redacts_the_search_url_credentials() -> None:
    config = GatewayConfig(web_search_url="http://searx:s3cr3t-pw@search.internal:8080")

    by_key = {field.key: str(field.value) for field in _config_fields(config)}

    assert "s3cr3t-pw" not in by_key["web_search_url"]
    assert by_key["web_search_url"] == "http://searx:***@search.internal:8080"


@pytest.mark.parametrize(
    ("files_url", "shown"),
    [
        ("sftp://deploy:s3cr3t-pw@files.internal/otari", "sftp://deploy:***@files.internal/otari"),
        (
            "simplecache::sftp://deploy:s3cr3t-pw@files.internal/otari",
            "simplecache::sftp://deploy:***@files.internal/otari",
        ),
        ("sftp://deploy:s3cr3t::pw@files.internal/otari", "***"),
        ("sftp://deploy::s3cr3t-pw@files.internal/otari", "***"),
        ("sftp://deploy:12::s3cr3t-pw@files.internal/otari", "***"),
        ("sftp://deploy:s3cr3t::pw@[bad/path", "***"),
        ("sftp://deploy:s3cr3t-pw::s3://bucket/otari", "***"),
        ("simplecache::file:///srv/otari@files", "simplecache::file:///srv/otari@files"),
        ("https://files.internal/otari?token=prefix::suffix", "***"),
        ("https://files.internal/otari#token=prefix::suffix", "***"),
    ],
    ids=[
        "single",
        "chained",
        "colon-split",
        "empty-password-split",
        "numeric-split",
        "unparseable",
        "no-host",
        "at-in-path",
        "query-split",
        "fragment-split",
    ],
)
def test_files_url_credentials_are_redacted_in_the_settings_view(files_url: str, shown: str) -> None:
    by_key = {field.key: str(field.value) for field in _config_fields(GatewayConfig(files_url=files_url))}

    assert by_key["files_url"] == shown


def test_config_view_redacts_token_in_username_and_query() -> None:
    # A bearer token can live in the username position (no colon) or in a query
    # param, not just the password slot. All must be masked. Query values are
    # masked regardless of the param name (a denylist of key names cannot be
    # complete), while the keys stay visible.
    config = GatewayConfig(
        guardrails_url="https://s3cr3t-token@guardrails.internal/scan",
        sandbox_url="https://sandbox.internal/run?client_secret=leaked&mode=fast",
    )
    by_key = {field.key: str(field.value) for field in _config_fields(config)}

    assert "s3cr3t-token" not in by_key["guardrails_url"]
    assert by_key["guardrails_url"] == "https://***@guardrails.internal/scan"
    # A param name not on any keyword list is still masked; keys stay visible.
    assert "leaked" not in by_key["sandbox_url"]
    assert by_key["sandbox_url"] == "https://sandbox.internal/run?client_secret=***&mode=***"
    # The mask is human-readable, not percent-encoded (%2A).
    assert "%2A" not in by_key["sandbox_url"]


def test_config_view_preserves_ipv6_host_when_masking() -> None:
    # Masking the userinfo must not corrupt an IPv6 host literal (keep brackets).
    config = GatewayConfig(database_url="postgresql+asyncpg://u:p@[2001:db8::1]:5432/otari")
    by_key = {field.key: str(field.value) for field in _config_fields(config)}
    assert by_key["database_url"] == "postgresql+asyncpg://u:***@[2001:db8::1]:5432/otari"


def test_config_view_shows_the_documentation_link_target() -> None:
    # An operator sets docs_url in YAML or the environment and has no control for
    # it in the dashboard, so the config viewer is where they confirm it took.
    # Shown verbatim: unlike the URLs in _REDACTED_URL_FIELDS this one carries no
    # credential, it is a public link target the bootstrap already publishes.
    by_key = {field.key: field for field in _config_fields(GatewayConfig(docs_url="https://docs.otari.ai/en/"))}

    assert by_key["docs_url"].value == "https://docs.otari.ai/en/"
    # Read-only: retargeting the links is a restart-time decision, not a runtime one.
    assert by_key["docs_url"].settable is False


def test_config_view_shows_the_legal_link_targets() -> None:
    # Same reason as docs_url above: set in YAML or the environment, with no
    # control for them in the dashboard, so the config viewer is where an
    # operator confirms the account menu will carry them. Public link targets,
    # not credentials, so shown verbatim.
    config = GatewayConfig(terms_url="https://otari.ai/terms", privacy_url="https://otari.ai/privacy")
    by_key = {field.key: field for field in _config_fields(config)}

    assert by_key["terms_url"].value == "https://otari.ai/terms"
    assert by_key["privacy_url"].value == "https://otari.ai/privacy"
    # Read-only: where the legal pages live is a restart-time decision.
    assert by_key["terms_url"].settable is False
    assert by_key["privacy_url"].settable is False


def test_the_viewer_shows_the_ui_base_url_actually_in_use() -> None:
    # Unset, public_base_url answers for it, so showing the bare field would
    # tell an operator debugging a link that nothing is configured.
    config = GatewayConfig(public_base_url="https://otari.example.com")
    shown = {field.key: field.value for field in _config_fields(config)}

    assert shown["ui_base_url"] == "https://otari.example.com"
    assert GatewayConfig(ui_base_url="https://app.example.com").ui_base_url == "https://app.example.com"


def test_the_ui_base_url_keeps_a_query_and_refuses_a_fragment() -> None:
    # A query is how an edge serving one interface for several deployments
    # tells each link apart; a fragment would collide with the hash route.
    assert GatewayConfig(ui_base_url="https://app.example.com/ui/?edge=eu").ui_base_url == (
        "https://app.example.com/ui?edge=eu"
    )
    with pytest.raises(ValidationError, match="no fragment"):
        GatewayConfig(ui_base_url="https://app.example.com/ui#/login")


def test_every_config_field_is_shown_or_deliberately_omitted() -> None:
    """The roster is hand-maintained, so its completeness is checked rather than remembered.

    A field added to ``GatewayConfig`` and left out of the view would go
    unnoticed, which is what this closes: a new field now fails here until
    somebody either shows it or says why not. It asserts
    the partition and not the contents, so moving a name out of
    ``_DELIBERATELY_OMITTED`` and into a group above needs no change here.
    """
    shown = {key for _, keys in _CONFIG_VIEW for key in keys}
    omitted = set(_DELIBERATELY_OMITTED)
    fields = set(GatewayConfig.model_fields)

    assert not shown & omitted, "a field cannot be both shown and deliberately omitted"
    unaccounted = fields - shown - omitted
    assert not unaccounted, (
        f"config fields in neither _CONFIG_VIEW nor _DELIBERATELY_OMITTED: {sorted(unaccounted)}. "
        "Add each to the group it belongs in, or to _DELIBERATELY_OMITTED with a reason."
    )
    # The other direction catches a rename: a name left behind in either list
    # would otherwise sit there describing a field that no longer exists.
    stale = (shown | omitted) - fields
    assert not stale, f"named in _CONFIG_VIEW or _DELIBERATELY_OMITTED but not a GatewayConfig field: {sorted(stale)}"


def test_no_credential_is_shown_in_the_config_view() -> None:
    """The one group in _DELIBERATELY_OMITTED that is a rule and not a default.

    The rest of that tuple is "no page has asked for it yet" and may move; these
    may not, so they are pinned separately from the partition above.
    """
    shown = {key for _, keys in _CONFIG_VIEW for key in keys}

    credentials = (
        "master_key",
        "smtp_user",
        "smtp_password",
        "oauth_google_client_secret",
        "oauth_github_client_secret",
    )
    assert not shown & set(credentials)


def test_config_view_exposes_numeric_bounds() -> None:
    # Settable numeric fields carry their lower bound so the dashboard can gate a
    # number input the same way the backend validator does.
    by_key = {field.key: field for field in _config_fields(GatewayConfig())}

    # gt=0 field: exclusive lower bound of 0.
    assert by_key["model_discovery_timeout_seconds"].exclusive_minimum == 0
    assert by_key["model_discovery_timeout_seconds"].minimum is None
    # ge=0 field: inclusive lower bound of 0.
    assert by_key["model_cache_ttl_seconds"].minimum == 0
    assert by_key["model_cache_ttl_seconds"].exclusive_minimum is None
    # A read-only field carries no bounds.
    assert by_key["host"].minimum is None
    assert by_key["host"].exclusive_minimum is None


def test_patch_applies_widened_settable_fields(tmp_path: Path) -> None:
    config = GatewayConfig(
        database_url=f"sqlite:///{tmp_path / 'settings-widen.db'}",
        master_key="sk-test-master",
        require_pricing=True,
        reject_user_mismatch=True,
        model_cache_ttl_seconds=300,
        stream_missing_usage_policy="estimate",
    )
    with TestClient(create_app(config)) as client:
        response = client.patch(
            f"{API_ROOT}/settings",
            headers=AUTH,
            json={
                "require_pricing": False,
                "reject_user_mismatch": False,
                "model_cache_ttl_seconds": 30,
                "stream_missing_usage_policy": "fail",
            },
        )

    assert response.status_code == 200
    # Each hot-changeable field mutated the running config immediately.
    assert config.require_pricing is False
    assert config.reject_user_mismatch is False
    assert config.model_cache_ttl_seconds == 30
    assert config.stream_missing_usage_policy == "fail"

    by_key = {field["key"]: field for field in response.json()["config"]}
    assert by_key["require_pricing"]["value"] is False
    assert by_key["model_cache_ttl_seconds"]["value"] == 30
    assert by_key["stream_missing_usage_policy"]["value"] == "fail"


def test_patch_applies_float_and_clears_nullable_field(tmp_path: Path) -> None:
    config = GatewayConfig(
        database_url=f"sqlite:///{tmp_path / 'settings-float.db'}",
        master_key="sk-test-master",
        model_discovery_negative_ttl_seconds=30.0,
        vision_describe_model="ollama/qwen2-vl",
    )
    with TestClient(create_app(config)) as client:
        response = client.patch(
            f"{API_ROOT}/settings",
            headers=AUTH,
            json={
                "model_discovery_negative_ttl_seconds": 5.5,
                # An explicit null clears the describe model (distinct from omitting it).
                "vision_describe_model": None,
            },
        )

    assert response.status_code == 200
    assert config.model_discovery_negative_ttl_seconds == 5.5
    assert config.vision_describe_model is None

    by_key = {field["key"]: field for field in response.json()["config"]}
    assert by_key["model_discovery_negative_ttl_seconds"]["value"] == 5.5
    assert by_key["vision_describe_model"]["value"] is None


def test_new_type_overrides_survive_restart(tmp_path: Path) -> None:
    # The serialize -> DB string -> parse -> apply roundtrip must hold for the
    # non-bool types too. Write overrides through one app, then start a fresh app
    # (fresh config) against the same database: apply_overrides_from_db runs on
    # startup and must reconstruct each typed value exactly.
    db_url = f"sqlite:///{tmp_path / 'settings-restart.db'}"

    first = GatewayConfig(database_url=db_url, master_key="sk-test-master")
    with TestClient(create_app(first)) as client:
        response = client.patch(
            f"{API_ROOT}/settings",
            headers=AUTH,
            json={
                "model_cache_ttl_seconds": 45,
                "model_discovery_negative_ttl_seconds": 7.5,
                "vision_strategy": "ocr",
                "vision_describe_model": "ollama/qwen2-vl",
                "models_dev_metadata": False,
            },
        )
        assert response.status_code == 200

    # A brand-new config object, so nothing carries over in memory: the values
    # can only come from the persisted overrides applied at startup.
    second = GatewayConfig(database_url=db_url, master_key="sk-test-master")
    assert second.model_cache_ttl_seconds != 45  # sanity: not already the target
    with TestClient(create_app(second)):
        pass
    assert second.model_cache_ttl_seconds == 45
    assert second.model_discovery_negative_ttl_seconds == 7.5
    assert second.vision_strategy == "ocr"
    assert second.vision_describe_model == "ollama/qwen2-vl"
    assert second.models_dev_metadata is False


def test_patch_ignores_startup_only_field(tmp_path: Path) -> None:
    # A startup-only field is not part of the writable schema, so it is ignored
    # (never applied) rather than silently mutating the running config.
    config = GatewayConfig(
        database_url=f"sqlite:///{tmp_path / 'settings-startup.db'}",
        master_key="sk-test-master",
        host="0.0.0.0",  # noqa: S104
    )
    with TestClient(create_app(config)) as client:
        response = client.patch(f"{API_ROOT}/settings", headers=AUTH, json={"host": "10.0.0.1"})

    assert response.status_code == 200
    assert config.host == "0.0.0.0"  # noqa: S104


def test_patch_rejects_invalid_stream_policy(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        response = client.patch(
            f"{API_ROOT}/settings",
            headers=AUTH,
            json={"stream_missing_usage_policy": "bogus"},
        )
    # Rejected by the request schema (Literal), before any write.
    assert response.status_code == 422


def test_patch_rejects_negative_cache_ttl(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        response = client.patch(
            f"{API_ROOT}/settings",
            headers=AUTH,
            json={"model_cache_ttl_seconds": -1},
        )
    assert response.status_code == 422


def test_the_mcp_private_hosts_list_cannot_be_written_through_the_settings_api(tmp_path: Path) -> None:
    """An operator lists hosts in the environment or the config file; no route a session reaches widens it."""
    from gateway.services.runtime_settings_service import SETTABLE_KEYS
    from gateway.services.tool_settings_service import TOOL_SETTABLE_KEYS

    config = GatewayConfig(
        database_url=f"sqlite:///{tmp_path / 'settings-private-hosts.db'}",
        master_key="sk-test-master",
        mcp_private_hosts="mcp.internal:8000",
    )
    with TestClient(create_app(config)) as client:
        patched = client.patch(f"{API_ROOT}/settings", headers=AUTH, json={"mcp_private_hosts": "localhost"})
        tools = client.patch(f"{API_ROOT}/tool-settings", headers=AUTH, json={"mcp_private_hosts": "localhost"})

    assert patched.status_code == 200
    assert tools.status_code in {200, 422}
    assert config.mcp_private_hosts == "mcp.internal:8000"
    assert "mcp_private_hosts" not in SETTABLE_KEYS
    assert "mcp_private_hosts" not in TOOL_SETTABLE_KEYS
