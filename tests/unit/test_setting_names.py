"""Every setting keeps the name a deployment configures it by."""

import json
import logging
import os
from collections.abc import Callable, Iterator
from enum import Enum
from pathlib import Path
from unittest import mock

import pytest
import yaml
from pydantic import BaseModel

from gateway.core.config import GatewayConfig, load_config
from gateway.log_config import logger as gateway_logger

# Each name is a config.yml key, and OTARI_<NAME> is its environment variable.
_SETTING_NAMES = frozenset(
    {
        "accept_incoming_trace_context",
        "activation_guide",
        "agent_recommender_candidates",
        "aliases",
        "api_keys",
        "audit_retention_days",
        "auto_migrate",
        "automatic_routing",
        "bootstrap",
        "bootstrap_api_key",
        "budget_estimate_default_output_tokens",
        "budget_estimate_stored_context_tokens",
        "budget_reservation_retention_sec",
        "budget_reservation_sweep_batch",
        "budget_reservation_sweep_interval_sec",
        "budget_reservation_ttl_sec",
        "budget_strategy",
        "budgets",
        "capture_agent_telemetry",
        "client_country_database",
        "client_country_header",
        "closed_model_families",
        "closed_model_open_families",
        "closed_model_providers",
        "code_execution_executor",
        "code_execution_workspace_default",
        "cors_allow_origins",
        "cors_inference_origins",
        "dashboard_login_rate_limit_per_minute",
        "dashboard_session_ttl_hours",
        "database_url",
        "db_command_timeout",
        "db_connect_timeout",
        "db_log_pool_size",
        "db_max_overflow",
        "db_pool_recycle",
        "db_pool_size",
        "db_pool_timeout",
        "db_statement_timeout_ms",
        "decision_providers",
        "default_pricing",
        "docs_url",
        "email_verification_expiry_hours",
        "enable_docs",
        "enable_metrics",
        "federation_access_token_ttl_sec",
        "federation_allow_private_hosts",
        "federation_audiences",
        "federation_issuers",
        "federation_member_rules",
        "feedback_enabled",
        "fetch_tools",
        "file_search_call_timeout",
        "file_search_max_calls",
        "files_api_enabled",
        "files_backend",
        "files_gemini_inline_max_bytes",
        "files_local_dir",
        "files_max_bytes",
        "files_output_max_bytes",
        "files_output_max_files",
        "files_provider_copy_max_sec",
        "files_provider_upload_enabled",
        "files_provider_upload_ttl_hours",
        "files_retention_hours",
        "files_s3_bucket",
        "files_s3_endpoint_url",
        "files_s3_region",
        "files_storage_options",
        "files_sweep_interval_sec",
        "files_url",
        "files_workspace_max_bytes",
        "files_workspace_max_files",
        "forwarded_allow_ips",
        "guardrail_thread_pool_size",
        "health_checks_enabled",
        "guardrails_url",
        "host",
        "hosted_providers",
        "idempotency_lease_sec",
        "idempotency_retention_sec",
        "idempotency_sweep_interval_sec",
        "import_configured_providers",
        "inference_max_request_bytes",
        "invitation_expiry_hours",
        "invitation_per_address_everywhere_per_day",
        "invitation_per_address_per_day",
        "invitation_per_day",
        "invitation_resend_limit",
        "invitation_resend_wait_minutes",
        "ip_consent_providers",
        "job_settlement_sweep_interval_sec",
        "log_writer_strategy",
        "mail_from_email",
        "mail_from_name",
        "mail_transport",
        "master_key",
        "max_api_key_lifetime_days",
        "mcp_catalog_enabled",
        "mcp_private_hosts",
        "mcp_catalog_sync",
        "mcp_catalog_sync_interval_hours",
        "mcp_server_enabled",
        "memory_consolidation_model",
        "memory_embedding_model",
        "memory_enabled",
        "memory_engine",
        "memory_entry_max_length",
        "memory_forgotten_member_similarity",
        "memory_forgotten_similarity",
        "memory_key_rotation_days",
        "memory_lexical_search",
        "memory_max_entries_per_workspace",
        "memory_organization_providers",
        "memory_organization_providers_allow_private_hosts",
        "memory_proposal_max_age_hours",
        "memory_read_retention_days",
        "memory_recall_cache",
        "memory_rerank_model",
        "memory_retention_days",
        "memory_service_token",
        "memory_service_url",
        "metrics_require_api_key",
        "model_cache_ttl_seconds",
        "model_capabilities",
        "model_end_user_fields",
        "model_discovery",
        "model_discovery_negative_ttl_seconds",
        "model_discovery_timeout_seconds",
        "models_dev_base_url",
        "models_dev_cache_ttl_seconds",
        "models_dev_metadata",
        "oauth_github_client_id",
        "oauth_github_client_secret",
        "oauth_google_client_id",
        "oauth_google_client_secret",
        "oauth_apps",
        "oauth_open_apps",
        "oidc_allow_private_hosts",
        "open_signup",
        "organization_guardrails_need_own_credentials",
        "organization_oidc_enabled",
        "passkeys_enabled",
        "password_reset_expiry_hours",
        "platform_url",
        "port",
        "pricing",
        "pricing_refresh",
        "pricing_refresh_interval_seconds",
        "privacy_url",
        "provider_account_pepper",
        "provider_allow_private_hosts",
        "provider_endpoints_enabled",
        "provider_max_retries",
        "provider_request_timeout_seconds",
        "provider_supported_countries",
        "provider_user_identifier_key",
        "providers",
        "public_base_url",
        "public_catalog",
        "public_catalog_rate_limit_per_minute",
        "rate_limit_redis_url",
        "rate_limit_rpm",
        "rate_limit_store",
        "rate_limits",
        "reject_user_mismatch",
        "require_pricing",
        "routing",
        "sandbox_allowed_session_images",
        "sandbox_container_idle_ttl_sec",
        "sandbox_container_max_lifetime_sec",
        "sandbox_environments",
        "sandbox_provider",
        "sandbox_purpose_hint",
        "sandbox_session_image",
        "sandbox_url",
        "search_tools",
        "site_url",
        "smtp_host",
        "smtp_password",
        "smtp_port",
        "smtp_tls",
        "smtp_user",
        "stream_abandoned_usage_wait_seconds",
        "stream_missing_usage_policy",
        "streaming_first_chunk_hold_ms",
        "streaming_keepalive_interval_ms",
        "terms_url",
        "tinfoil_connect_timeout_seconds",
        "tinfoil_max_output_tokens",
        "tinfoil_max_request_bytes",
        "tinfoil_read_timeout_seconds",
        "tinfoil_usage_grace_seconds",
        "tools_header",
        "trace_capture_enabled",
        "trace_content_enabled",
        "trace_content_key_backend",
        "trace_content_kms_endpoint_url",
        "trace_content_kms_key_id",
        "trace_content_kms_previous_key_ids",
        "trace_content_kms_region",
        "trace_content_tool_output",
        "trace_flush_interval_s",
        "trace_flush_max_spans",
        "trace_max_spans_per_request",
        "trace_platform_break_glass_enabled",
        "trace_queue_max_spans",
        "trace_retention_days",
        "trace_session_max_age_days",
        "trace_shutdown_flush_s",
        "trace_write_timeout_s",
        "ui_base_url",
        "update_check",
        "update_check_url",
        "vector_store_database_api_key",
        "vector_store_database_name",
        "vector_store_database_provider",
        "vector_store_database_url",
        "vector_store_default_embedding_dimension",
        "vector_store_default_embedding_model",
        "vector_store_ingestion_concurrency",
        "vector_store_ingestion_embedding_batch",
        "vector_store_ingestion_enabled",
        "vector_store_ingestion_job_timeout_sec",
        "vector_store_ingestion_kept_chunks_days",
        "vector_store_ingestion_lease_sec",
        "vector_store_ingestion_max_attempts",
        "vector_store_ingestion_max_chunks_per_file",
        "vector_store_ingestion_max_file_bytes",
        "vector_store_ingestion_max_running_per_workspace",
        "vector_store_ingestion_poll_interval_sec",
        "vector_store_search_timeout_sec",
        "vision_describe_max_tokens",
        "vision_describe_model",
        "vision_strategy",
        "web_fetch_default_tool",
        "web_fetch_enabled",
        "web_retrieval_trust_env_proxy",
        "web_search_allow_private_hosts",
        "web_search_default_tool",
        "web_search_engines",
        "web_search_extract",
        "web_search_intercept",
        "web_search_max_calls",
        "web_search_max_results",
        "web_search_provider",
        "web_search_provider_api_key",
        "web_search_purpose_hint",
        "web_search_url",
        "web_search_workspace_default",
        "webauthn_allowed_origins",
        "webauthn_rp_id",
        "webauthn_rp_name",
    }
)


@pytest.fixture(autouse=True)
def _isolated_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Hide OTARI_ variables and .env files, and restore os.environ, which loading writes to."""
    monkeypatch.chdir(tmp_path)
    with mock.patch.dict(os.environ):
        for key in [key for key in os.environ if key.startswith("OTARI_")]:
            del os.environ[key]
        yield


def _default(name: str) -> object:
    value = GatewayConfig.model_fields[name].get_default(call_default_factory=True)
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    # As it is written in a config file, which holds the enum's value rather than the member.
    return value.value if isinstance(value, Enum) else value


def _environment_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, dict | list):
        return json.dumps(value)
    return str(value)


def test_every_setting_keeps_its_name() -> None:
    assert set(GatewayConfig.model_fields) == _SETTING_NAMES


def test_an_empty_config_sets_nothing(tmp_path: Path) -> None:
    """The checks below read ``model_fields_set``, so an empty load must leave it empty."""
    config_file = tmp_path / "config.yml"
    config_file.write_text("{}\n", encoding="utf-8")

    assert load_config(str(config_file)).model_fields_set == set()


@pytest.mark.parametrize("name", sorted(GatewayConfig.model_fields))
def test_every_setting_is_read_from_its_yaml_key(name: str, tmp_path: Path) -> None:
    config_file = tmp_path / "config.yml"
    config_file.write_text(yaml.safe_dump({name: _default(name)}), encoding="utf-8")

    assert name in load_config(str(config_file)).model_fields_set


@pytest.mark.parametrize("name", sorted(name for name in GatewayConfig.model_fields if _default(name) is not None))
def test_every_setting_with_a_default_is_read_from_its_environment_variable(name: str) -> None:
    """Skips settings whose default is None: an environment variable cannot hold None."""
    os.environ[f"OTARI_{name.upper()}"] = _environment_value(_default(name))

    assert name in load_config().model_fields_set


def _load_logging(config_file: Path, caplog: pytest.LogCaptureFixture) -> GatewayConfig:
    gateway_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=gateway_logger.name):
            return load_config(str(config_file))
    finally:
        gateway_logger.removeHandler(caplog.handler)


def test_a_renamed_setting_is_still_read_from_its_old_yaml_key(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A deployment on the old name keeps its value and is told the new one, not that the key is unknown."""
    config_file = tmp_path / "config.yml"
    config_file.write_text("files_enabled: false\n", encoding="utf-8")

    config = _load_logging(config_file, caplog)

    messages = [record.getMessage() for record in caplog.records]
    assert config.files_api_enabled is False
    assert [message for message in messages if "files_enabled" in message and "files_api_enabled" in message]
    assert not [message for message in messages if "unknown config keys" in message]


def test_a_renamed_setting_is_still_read_from_its_old_environment_variable(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config_file = tmp_path / "config.yml"
    config_file.write_text("{}\n", encoding="utf-8")
    os.environ["OTARI_FILES_ENABLED"] = "false"

    config = _load_logging(config_file, caplog)

    assert config.files_api_enabled is False
    assert [record for record in caplog.records if "OTARI_FILES_ENABLED" in record.getMessage()]


def test_the_new_name_of_a_renamed_setting_wins_over_the_old_one(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yml"
    config_file.write_text("files_enabled: false\nfiles_api_enabled: true\n", encoding="utf-8")
    assert load_config(str(config_file)).files_api_enabled is True

    os.environ["OTARI_FILES_ENABLED"] = "true"
    os.environ["OTARI_FILES_API_ENABLED"] = "false"
    assert load_config(str(config_file)).files_api_enabled is False


def test_an_invalid_old_variable_is_ignored_once_the_new_one_is_set(tmp_path: Path) -> None:
    """The new name wins, so a bad old value cannot stop the boot; without the new name it still does."""
    config_file = tmp_path / "config.yml"
    config_file.write_text("{}\n", encoding="utf-8")
    os.environ["OTARI_FILES_ENABLED"] = "obsolete"
    os.environ["OTARI_FILES_API_ENABLED"] = "false"

    assert load_config(str(config_file)).files_api_enabled is False
    assert GatewayConfig().files_api_enabled is False

    del os.environ["OTARI_FILES_API_ENABLED"]
    with pytest.raises(ValueError):
        load_config(str(config_file))
    with pytest.raises(ValueError):
        GatewayConfig()


def test_an_old_name_in_the_structured_environment_beats_the_new_name_in_the_file(tmp_path: Path) -> None:
    """Each source is renamed before the sources merge, so the environment still overrides the file."""
    config_file = tmp_path / "config.yml"
    config_file.write_text("files_api_enabled: true\n", encoding="utf-8")
    os.environ["OTARI_CONFIG_YAML"] = "files_enabled: false\n"

    assert load_config(str(config_file)).files_api_enabled is False


def _warnings_while(
    build: Callable[[], GatewayConfig], caplog: pytest.LogCaptureFixture
) -> tuple[GatewayConfig, list[str]]:
    gateway_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=gateway_logger.name):
            config = build()
    finally:
        gateway_logger.removeHandler(caplog.handler)
    return config, [record.getMessage() for record in caplog.records if "deprecated name" in record.getMessage()]


def test_a_config_built_directly_reads_the_old_name(caplog: pytest.LogCaptureFixture) -> None:
    """An embedder that builds GatewayConfig without load_config still turns the API off with the old name."""
    config, warnings = _warnings_while(lambda: GatewayConfig.model_validate({"files_enabled": False}), caplog)

    assert config.files_api_enabled is False
    assert len(warnings) == 1
    both = {"files_enabled": False, "files_api_enabled": True}
    assert GatewayConfig.model_validate(both).files_api_enabled is True


def test_a_config_built_directly_reads_the_old_environment_variable(caplog: pytest.LogCaptureFixture) -> None:
    os.environ["OTARI_FILES_ENABLED"] = "false"

    config, warnings = _warnings_while(GatewayConfig, caplog)

    assert config.files_api_enabled is False
    assert [warning for warning in warnings if "OTARI_FILES_ENABLED" in warning]

    os.environ["OTARI_FILES_API_ENABLED"] = "true"
    assert GatewayConfig().files_api_enabled is True


def test_a_copy_of_the_config_reads_the_old_name(caplog: pytest.LogCaptureFixture) -> None:
    """model_copy does not validate its update, so the old name is renamed there too."""
    config, warnings = _warnings_while(lambda: GatewayConfig().model_copy(update={"files_enabled": False}), caplog)

    assert config.files_api_enabled is False
    assert len(warnings) == 1


def test_load_config_names_the_old_environment_variable_once(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    config_file = tmp_path / "config.yml"
    config_file.write_text("{}\n", encoding="utf-8")
    os.environ["OTARI_FILES_ENABLED"] = "false"

    config, warnings = _warnings_while(lambda: load_config(str(config_file)), caplog)

    assert config.files_api_enabled is False
    assert len(warnings) == 1
