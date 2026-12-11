"""The OpenRouter base the importer reads is validated at load, and fails closed."""

import pytest
from pydantic import ValidationError

from gateway.core.config import GatewayConfig


def _config(api_base: str) -> GatewayConfig:
    return GatewayConfig(master_key="test", account_import_openrouter_api_base=api_base)


def test_the_default_is_openrouter_and_the_feature_is_on() -> None:
    config = GatewayConfig(master_key="test")
    assert config.account_import_enabled is True
    assert config.account_import_openrouter_api_base == "https://openrouter.ai/api/v1"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("https://openrouter.example/api/v1/", "https://openrouter.example/api/v1"),
        ("http://127.0.0.1:8787/api/v1", "http://127.0.0.1:8787/api/v1"),
        ("http://localhost:8787/api/v1", "http://localhost:8787/api/v1"),
        ("http://[::1]:8787/api/v1", "http://[::1]:8787/api/v1"),
    ],
)
def test_an_https_base_or_a_loopback_one_is_accepted(value: str, expected: str) -> None:
    assert _config(value).account_import_openrouter_api_base == expected


@pytest.mark.parametrize(
    "value",
    [
        "http://openrouter.example/api/v1",
        "http://10.0.0.5/api/v1",
        "https://user:pass@openrouter.example/api/v1",
        "https://openrouter.example/api/v1?x=1",
        "https://openrouter.example/api/v1#frag",
        "ftp://openrouter.example",
        "openrouter.ai/api/v1",
    ],
)
def test_anything_else_is_refused_at_load(value: str) -> None:
    with pytest.raises(ValidationError):
        _config(value)
