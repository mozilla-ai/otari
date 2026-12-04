"""The Tinfoil relay's settings: their defaults, and the values config load refuses."""

import pytest
from pydantic import ValidationError

from gateway.core.config import GatewayConfig


def test_the_defaults_bound_a_private_request() -> None:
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
def test_a_value_out_of_bounds_is_refused_at_load(setting: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        GatewayConfig.model_validate(setting)


def test_a_setting_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_TINFOIL_MAX_OUTPUT_TOKENS", "4096")

    assert GatewayConfig().tinfoil_max_output_tokens == 4096
