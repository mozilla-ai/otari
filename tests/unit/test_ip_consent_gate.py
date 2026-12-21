"""The gate ``ip_consent_providers`` adds: a listed provider type is closed to a requester without IP consent."""

import uuid
from types import SimpleNamespace
from typing import Any, cast

import pytest

from gateway.core.config import GatewayConfig
from gateway.core.error_codes import COUNTRY_NOT_SUPPORTED, IP_CONSENT_REQUIRED
from gateway.models.api_keys import APIKey
from gateway.models.routing import PolicySpec
from gateway.ports.model_provider_port import HostedCredential
from gateway.services.providers import CountryGate
from gateway.services.providers._country_gate import (
    CountryNotServedError,
    ensure_hosted_country,
    ensure_provider_country,
)
from gateway.services.routing import NoEligibleCandidatesError, compile_policy
from gateway.services.tenancy import providers_closed_for_ip_consent, user_service

_CLOSED = CountryGate("US", ip_consent_closes=frozenset({"openai"}))


def _config(**overrides: Any) -> GatewayConfig:
    settings: dict[str, Any] = {
        "master_key": "test-master-key",
        "model_discovery": False,
        "providers": {
            "openai": {"api_key": "sk-openai"},
            "anthropic": {"api_key": "sk-anthropic"},
            "openai-eu": {"provider_type": "openai", "api_key": "sk-openai-eu"},
            "local": {"provider_type": "openai-compatible", "api_base": "http://localhost:8000/v1"},
        },
        "ip_consent_providers": ["openai"],
    }
    settings.update(overrides)
    return GatewayConfig(**settings)


@pytest.mark.parametrize("instance", ["openai", "openai-eu"])
def test_the_gate_refuses_every_instance_of_a_closed_provider_type(instance: str) -> None:
    with pytest.raises(CountryNotServedError) as exc_info:
        ensure_provider_country(_config(), _CLOSED, instance)

    assert exc_info.value.ip_consent
    assert exc_info.value.error_code == IP_CONSENT_REQUIRED
    assert exc_info.value.refusal_detail("openai:gpt-5-mini") == (
        "Model 'openai:gpt-5-mini' needs your agreement that this deployment stores your IP address. "
        "You can agree on your account page."
    )


@pytest.mark.parametrize("instance", ["anthropic", "local"])
def test_the_gate_serves_a_provider_type_it_does_not_close(instance: str) -> None:
    ensure_provider_country(_config(), _CLOSED, instance)


def test_a_gate_with_consent_serves_the_listed_provider() -> None:
    ensure_provider_country(_config(), CountryGate("US"), "openai")


def test_a_country_refusal_keeps_its_own_code_and_detail() -> None:
    config = _config(ip_consent_providers=[], provider_supported_countries={"openai": ["US"]})

    with pytest.raises(CountryNotServedError) as exc_info:
        ensure_provider_country(config, CountryGate("FR"), "openai")

    assert exc_info.value.error_code == COUNTRY_NOT_SUPPORTED
    assert "country 'FR'" in exc_info.value.refusal_detail("openai:gpt-5-mini")


@pytest.mark.parametrize(
    ("credential", "refused"),
    [
        (HostedCredential(api_key="k", api_base=None, response_provider="openai"), True),
        (HostedCredential(api_key="k", api_base=None, response_provider="eu", implementation="openai"), True),
        (HostedCredential(api_key="k", api_base=None, response_provider="mistral"), False),
    ],
    ids=["own-name", "renamed", "other-provider"],
)
@pytest.mark.asyncio
async def test_a_hosted_credential_is_refused_by_the_provider_it_runs_on(
    credential: HostedCredential, refused: bool
) -> None:
    if refused:
        with pytest.raises(CountryNotServedError) as exc_info:
            await ensure_hosted_country(_CLOSED, credential)
        assert exc_info.value.ip_consent
    else:
        assert await ensure_hosted_country(_CLOSED, credential) is credential


def test_a_policy_falls_over_past_a_provider_that_needs_consent() -> None:
    spec = PolicySpec.model_validate(
        {"select": [{"default": "openai:gpt-5-mini"}], "on_failure": ["anthropic:claude-haiku-4-5"]}
    )

    plan = compile_policy(_config(), "smart", spec, country_gate=_CLOSED)

    assert [attempt.instance for attempt in plan.attempts] == ["anthropic"]
    assert [(item.selector, item.reason) for item in plan.dropped] == [("openai:gpt-5-mini", IP_CONSENT_REQUIRED)]
    assert "ip_consent_providers" in plan.dropped[0].detail


def test_a_policy_closed_only_by_consent_sends_the_caller_to_their_account_page() -> None:
    spec = PolicySpec.model_validate({"select": [{"default": "openai:gpt-5-mini"}], "on_failure": ["openai-eu:gpt-5"]})

    with pytest.raises(NoEligibleCandidatesError) as exc_info:
        compile_policy(_config(), "smart", spec, country_gate=_CLOSED)

    assert exc_info.value.status_code == 403
    assert exc_info.value.error_code == IP_CONSENT_REQUIRED
    assert exc_info.value.caller_detail == (
        "Routing policy 'smart' needs your agreement that this deployment stores your IP address. "
        "You can agree on your account page."
    )


def test_consent_is_named_when_it_would_open_one_candidate_of_several() -> None:
    spec = PolicySpec.model_validate({"select": [{"default": "openai:gpt-5-mini"}], "on_failure": ["missing:model"]})

    with pytest.raises(NoEligibleCandidatesError) as exc_info:
        compile_policy(_config(), "smart", spec, country_gate=_CLOSED)

    assert exc_info.value.error_code == IP_CONSENT_REQUIRED
    assert "account page" in exc_info.value.caller_detail


def test_a_policy_consent_would_not_open_keeps_the_general_refusal() -> None:
    spec = PolicySpec.model_validate({"select": [{"default": "anthropic:claude-haiku-4-5"}]})

    with pytest.raises(NoEligibleCandidatesError) as exc_info:
        compile_policy(_config(), "smart", spec, country_gate=_CLOSED, allowlist=["openai:gpt-5-mini"])

    assert exc_info.value.error_code is None
    assert "Ask your operator to check the policy" in exc_info.value.caller_detail


def test_a_provider_closed_to_the_country_is_refused_for_the_country_first() -> None:
    config = _config(provider_supported_countries={"openai": ["US"]})
    gate = CountryGate("FR", ip_consent_closes=frozenset({"openai"}))

    with pytest.raises(CountryNotServedError) as exc_info:
        ensure_provider_country(config, gate, "openai")

    assert exc_info.value.error_code == COUNTRY_NOT_SUPPORTED


def test_an_organization_key_slug_is_held_to_the_type_it_resolved_to() -> None:
    with pytest.raises(CountryNotServedError) as exc_info:
        ensure_provider_country(_config(), _CLOSED, "my-openai", "openai")

    assert exc_info.value.ip_consent


def test_a_slugs_resolved_type_also_decides_its_countries() -> None:
    config = _config(ip_consent_providers=[], provider_supported_countries={"openai": ["US"]})

    with pytest.raises(CountryNotServedError) as exc_info:
        ensure_provider_country(config, CountryGate("FR"), "my-openai", "openai")

    assert exc_info.value.error_code == COUNTRY_NOT_SUPPORTED


def test_a_declared_compatible_server_stays_exempt_whatever_type_it_resolved_to() -> None:
    ensure_provider_country(_config(), _CLOSED, "local", "openai")


@pytest.mark.parametrize(
    ("key", "accepted_work", "closed"),
    [("own", False, True), ("session", False, True), ("service", False, False), ("own", True, False)],
    ids=["own-key", "session", "service-key", "accepted-work"],
)
@pytest.mark.asyncio
async def test_whose_consent_a_request_is_held_to(
    monkeypatch: pytest.MonkeyPatch, key: str, accepted_work: bool, closed: bool
) -> None:
    person = uuid.uuid4()

    class _Users:
        def __init__(self, _db: object) -> None:
            pass

        async def get(self, identity_id: uuid.UUID) -> object:
            return SimpleNamespace(ip_consented_at=None) if identity_id == person else None

    monkeypatch.setattr(user_service, "UserRepository", _Users)
    own = cast(APIKey, SimpleNamespace(user_id=str(person), is_service_key=key == "service"))
    api_key = None if key == "session" else own

    closes = await providers_closed_for_ip_consent(
        cast(Any, None), _config(), api_key=api_key, session_user_id=str(person), accepted_work=accepted_work
    )

    assert closes == (frozenset({"openai"}) if closed else frozenset())
