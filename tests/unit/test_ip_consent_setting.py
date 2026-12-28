"""``ip_consent_providers``: the provider types the IP consent checkbox names."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from gateway.core.config import GatewayConfig, load_config


def test_no_provider_is_named_by_default() -> None:
    assert GatewayConfig().ip_consent_providers == []


def test_provider_types_are_normalized() -> None:
    config = GatewayConfig(ip_consent_providers=[" OpenAI ", "openai", "mistral"])

    assert config.ip_consent_providers == ["openai", "mistral"]


def test_an_unknown_provider_type_is_refused() -> None:
    with pytest.raises(ValidationError, match="ip_consent_providers"):
        GatewayConfig(ip_consent_providers=["openai-eu"])


def test_the_list_is_settable_as_json_in_the_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_IP_CONSENT_PROVIDERS", json.dumps(["OpenAI"]))
    config_file = tmp_path / "config.yml"
    config_file.write_text("", encoding="utf-8")

    assert load_config(str(config_file)).ip_consent_providers == ["openai"]
