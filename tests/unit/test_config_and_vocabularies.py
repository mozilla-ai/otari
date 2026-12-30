from __future__ import annotations

import importlib
import logging
import os
import pkgutil
from pathlib import Path
from unittest import mock

import pytest
from pydantic import BaseModel, ValidationError

import gateway.api.routes
from gateway.api.routes.bootstrap import _DECLARED_SURFACES, SURFACES
from gateway.core.config import GatewayConfig, load_config
from gateway.core.env import otari_env
from gateway.core.surface import Surface
from gateway.main import _validate_provider_user_identifier_key
from gateway.models.budgets import (
    ALIGN_DAY,
    ALIGN_MONTH,
    ALIGN_WEEK,
    RESERVATION_ACTIVE,
    RESERVATION_EXPIRED,
    RESERVATION_RELEASED,
    RESERVATION_SETTLED,
    RESERVATION_STATUSES,
    RESET_ALIGNMENTS,
    SCOPE_API_TOKEN,
    SCOPE_ORG_MEMBER,
    SCOPE_ORGANIZATION,
    SCOPE_TYPES,
    SCOPE_WORKSPACE,
    SCOPE_WORKSPACE_MEMBER,
)
from gateway.schemas.budgets import CreateScopedBudgetRequest, OrganizationScopedBudgetCreate

_TOOL_WORKSPACE_FIELDS = ("web_search_workspace_default", "code_execution_workspace_default")
# YAML-set booleans read back from the environment by the gate that consults them.
_BRIDGED_BOOL_FIELDS = ("web_search_allow_private_hosts", "provider_allow_private_hosts")
_IDENTIFIER_KEY = "k" * 32


def test_otari_env_reads_otari_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_SANDBOX_URL", "http://sandbox:8000")
    assert otari_env("SANDBOX_URL") == "http://sandbox:8000"


def test_otari_env_ignores_legacy_gateway_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OTARI_SANDBOX_URL", raising=False)
    monkeypatch.setenv("GATEWAY_SANDBOX_URL", "http://legacy:8080")
    assert otari_env("SANDBOX_URL") is None


def test_otari_env_returns_default_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OTARI_TOOLS_HEADER", raising=False)
    assert otari_env("TOOLS_HEADER") is None
    assert otari_env("TOOLS_HEADER", "x-default") == "x-default"


@pytest.mark.parametrize("field", _TOOL_WORKSPACE_FIELDS)
def test_tool_workspace_default_unset_is_on(field: str) -> None:
    assert getattr(GatewayConfig(), field) is True


@pytest.mark.parametrize("field", _TOOL_WORKSPACE_FIELDS)
@pytest.mark.parametrize(
    ("value", "expected"),
    [(True, True), (False, False), (None, True)],
)
def test_tool_workspace_default_setting_wins_and_null_is_on(field: str, value: bool | None, expected: bool) -> None:
    config = GatewayConfig.model_validate({field: value})
    assert getattr(config, field) is expected


@pytest.mark.parametrize("field", _TOOL_WORKSPACE_FIELDS)
def test_tool_workspace_default_environment_sets_it(field: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(f"OTARI_{field.upper()}", "false")
    assert getattr(GatewayConfig(), field) is False


@pytest.mark.parametrize(
    ("file_value", "expected"),
    [("true", "true"), ("false", "false")],
)
@pytest.mark.parametrize("field", _BRIDGED_BOOL_FIELDS)
def test_a_boolean_yaml_value_reaches_its_reader_through_an_empty_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, file_value: str, expected: str
) -> None:
    """A variable set to nothing is unset to load_config, and its reader would refuse it at startup
    rather than take the file's value."""
    monkeypatch.chdir(tmp_path)
    config_file = tmp_path / "config.yml"
    config_file.write_text(f"{field}: {file_value}\n")

    with mock.patch.dict(os.environ):
        for key in [key for key in os.environ if key.startswith("OTARI_")]:
            del os.environ[key]
        os.environ[f"OTARI_{field.upper()}"] = ""
        load_config(str(config_file))

        assert otari_env(field.upper()) == expected


def test_a_text_yaml_value_reaches_its_reader_through_an_empty_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    config_file = tmp_path / "config.yml"
    config_file.write_text("tools_header: X-Otari-Tools\n")

    with mock.patch.dict(os.environ):
        for key in [key for key in os.environ if key.startswith("OTARI_")]:
            del os.environ[key]
        os.environ["OTARI_TOOLS_HEADER"] = ""
        load_config(str(config_file))

        assert otari_env("TOOLS_HEADER") == "X-Otari-Tools"


def test_unknown_top_level_keys_are_warned_about(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.chdir(tmp_path)
    config_file = tmp_path / "config.yml"
    config_file.write_text("require_api_key: true\nrate_limit_rpm: 30\nport: 9000\nzzz_typo: 1\n")

    with caplog.at_level(logging.WARNING):
        config = load_config(str(config_file))

    assert config.port == 9000
    assert config.rate_limit_rpm == 30
    warnings = [r.getMessage() for r in caplog.records if "unknown config keys" in r.getMessage()]
    assert warnings == ["Ignoring unknown config keys (no setting reads them): require_api_key, zzz_typo"]


def test_a_config_of_known_keys_logs_no_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.chdir(tmp_path)
    config_file = tmp_path / "config.yml"
    config_file.write_text("port: 9000\n")

    with caplog.at_level(logging.WARNING):
        load_config(str(config_file))

    assert "unknown config keys" not in caplog.text


def test_tinfoil_defaults_bound_a_private_request() -> None:
    config = GatewayConfig()

    assert config.tinfoil_max_output_tokens == 16_384
    assert config.tinfoil_max_request_bytes == 8 * 1024 * 1024
    assert config.tinfoil_connect_timeout_seconds == 30.0
    assert config.tinfoil_read_timeout_seconds == 600.0
    assert config.tinfoil_usage_grace_seconds == 2.0


@pytest.mark.parametrize(
    "setting",
    [
        {"tinfoil_max_output_tokens": 0},
        {"tinfoil_max_request_bytes": 10},
        {"tinfoil_max_request_bytes": 1024 * 1024 * 1024},
        {"tinfoil_connect_timeout_seconds": 0},
        {"tinfoil_read_timeout_seconds": -1},
        {"tinfoil_usage_grace_seconds": 60},
    ],
)
def test_tinfoil_value_out_of_bounds_is_refused_at_load(setting: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        GatewayConfig.model_validate(setting)


def test_tinfoil_setting_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_TINFOIL_MAX_OUTPUT_TOKENS", "4096")
    assert GatewayConfig().tinfoil_max_output_tokens == 4096


def test_a_config_from_hybrid_or_hosted_mode_still_loads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    with mock.patch.dict(os.environ):
        for key in [key for key in os.environ if key.startswith("OTARI_")]:
            del os.environ[key]
        os.environ["OTARI_MODE"] = "hybrid"
        os.environ["OTARI_AI_TOKEN"] = "tok-left-over"
        os.environ["OTARI_DATA_PLANE_URL"] = "not a url"
        config_file = tmp_path / "config.yml"
        config_file.write_text(
            "mode: hosted\n"
            "data_plane_url: https://data.example\n"
            "platform:\n"
            "  base_url: https://platform.example\n"
            "  usage_inline_timeout_ms: not-a-number\n"
            "web_search_workspace_default: null\n",
            encoding="utf-8",
        )

        config = load_config(str(config_file))

    assert not hasattr(config, "mode")
    assert not hasattr(config, "platform")
    assert config.web_search_workspace_default is True


def test_missing_provider_user_identifier_key_warns(caplog: pytest.LogCaptureFixture) -> None:
    config = GatewayConfig()

    assert config.provider_user_identifier_key is None
    with caplog.at_level(logging.WARNING, logger="gateway"):
        _validate_provider_user_identifier_key(config)

    assert "OTARI_PROVIDER_USER_IDENTIFIER_KEY" in caplog.text


def test_short_provider_user_identifier_key_is_refused() -> None:
    with pytest.raises(ValidationError):
        GatewayConfig(provider_user_identifier_key="short")


def test_provider_user_identifier_key_shared_with_master_key_is_refused() -> None:
    with pytest.raises(ValueError, match="master key") as exc_info:
        _validate_provider_user_identifier_key(
            GatewayConfig(provider_user_identifier_key=_IDENTIFIER_KEY, master_key=_IDENTIFIER_KEY)
        )

    assert _IDENTIFIER_KEY not in str(exc_info.value)


def test_provider_user_identifier_key_shared_with_secret_key_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_SECRET_KEY", f"other-key,{_IDENTIFIER_KEY}")

    with pytest.raises(ValueError, match="OTARI_SECRET_KEY") as exc_info:
        _validate_provider_user_identifier_key(GatewayConfig(provider_user_identifier_key=_IDENTIFIER_KEY))

    assert _IDENTIFIER_KEY not in str(exc_info.value)


def test_distinct_provider_user_identifier_key_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OTARI_SECRET_KEY", raising=False)
    _validate_provider_user_identifier_key(
        GatewayConfig(provider_user_identifier_key=_IDENTIFIER_KEY, master_key="m" * 32)
    )


def test_budget_vocabulary_constants_cover_literals() -> None:
    assert {ALIGN_DAY, ALIGN_WEEK, ALIGN_MONTH} == set(RESET_ALIGNMENTS)
    assert {
        SCOPE_ORGANIZATION,
        SCOPE_WORKSPACE,
        SCOPE_WORKSPACE_MEMBER,
        SCOPE_ORG_MEMBER,
        SCOPE_API_TOKEN,
    } == set(SCOPE_TYPES)
    assert {
        RESERVATION_ACTIVE,
        RESERVATION_SETTLED,
        RESERVATION_RELEASED,
        RESERVATION_EXPIRED,
    } == set(RESERVATION_STATUSES)


@pytest.mark.parametrize("create_body", [CreateScopedBudgetRequest, OrganizationScopedBudgetCreate])
def test_a_ceiling_create_body_refuses_an_unknown_scope(create_body: type[BaseModel]) -> None:
    with pytest.raises(ValidationError):
        create_body.model_validate({"scope_type": "team", "scope_id": "x", "budget_id": "b"})


def test_every_route_module_surface_is_listed_in_bootstrap() -> None:
    declared = set()
    for module_info in pkgutil.iter_modules(gateway.api.routes.__path__):
        module = importlib.import_module(f"gateway.api.routes.{module_info.name}")
        surface = getattr(module, "SURFACE", None)
        if isinstance(surface, Surface):
            declared.add(surface)

    assert declared == set(_DECLARED_SURFACES)


def test_the_surface_lists_are_spelled_out() -> None:
    assert sorted(SURFACES) == [
        "admin",
        "agent_recommenders",
        "budgets",
        "hosted_providers",
        "keys",
        "models",
        "organization_guardrails",
        "organization_providers",
        "organization_usage",
        "organizations",
        "playground",
        "pricing",
        "receipts",
        "routing",
        "settings",
        "subagent_savings",
        "tools",
        "usage",
        "users",
        "workspaces",
    ]


@pytest.mark.parametrize(
    ("field", "file_value", "env_value"),
    [
        ("rate_limit_store", "memory", "redis"),
        ("sandbox_provider", "protocol", "e2b"),
        ("pricing_refresh", "manual", "auto"),
        ("mcp_catalog_sync", "manual", "scheduled"),
        ("trace_content_key_backend", "secret_key", "aws_kms_only"),
    ],
)
def test_an_environment_variable_overrides_a_choice_setting_in_the_config_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, file_value: str, env_value: str
) -> None:
    monkeypatch.chdir(tmp_path)
    config_file = tmp_path / "config.yml"
    config_file.write_text(f"{field}: {file_value}\n")

    with mock.patch.dict(os.environ):
        for key in [key for key in os.environ if key.startswith("OTARI_")]:
            del os.environ[key]
        os.environ[f"OTARI_{field.upper()}"] = env_value
        config = load_config(str(config_file))

    assert str(getattr(config, field)) == env_value
