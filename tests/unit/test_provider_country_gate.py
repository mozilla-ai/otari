"""Which providers a request's country may reach: ``provider_supported_countries``."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from gateway.core.config import GatewayConfig, load_config
from gateway.models.routing import PolicySpec
from gateway.ports.model_provider_port import HostedCredential
from gateway.services.providers import CountryGate
from gateway.services.providers._country_gate import (
    CountryNotServedError,
    closed_provider,
    ensure_hosted_country,
    provider_vendor,
)
from gateway.services.routing import NoEligibleCandidatesError, compile_catalog_plan, compile_policy
from gateway.services.vision import describe_image

_HEADER = "CF-IPCountry"


def _config(**overrides: Any) -> GatewayConfig:
    settings: dict[str, Any] = {
        "master_key": "test-master-key",
        "model_discovery": False,
        "client_country_header": _HEADER,
        "providers": {
            "openai": {"api_key": "sk-openai"},
            "anthropic": {"api_key": "sk-anthropic"},
            "openai-eu": {"provider_type": "openai", "api_key": "sk-openai-eu"},
            "local": {"provider_type": "openai-compatible", "api_base": "http://localhost:8000/v1"},
        },
        "provider_supported_countries": {"openai": ["US", "DE"]},
    }
    settings.update(overrides)
    return GatewayConfig(**settings)


def test_the_gate_is_off_by_default() -> None:
    assert GatewayConfig().provider_supported_countries == {}


def test_provider_types_and_country_codes_are_normalized() -> None:
    config = _config(provider_supported_countries={" OpenAI ": ["us", " de ", "US"]})

    assert config.provider_supported_countries == {"openai": ["US", "DE"]}


def test_an_unknown_provider_type_is_refused() -> None:
    with pytest.raises(ValidationError, match="provider_supported_countries"):
        _config(provider_supported_countries={"openai-eu": ["US"]})


@pytest.mark.parametrize("code", ["USA", "U", "1A", "", "XX", "ZZ"])
def test_a_value_that_is_no_country_code_is_refused(code: str) -> None:
    with pytest.raises(ValidationError, match="provider_supported_countries"):
        _config(provider_supported_countries={"openai": [code]})


def test_kosovo_is_a_country_code() -> None:
    # ISO 3166-1 does not assign XK, but MaxMind and DB-IP files give it to Kosovo.
    assert _config(provider_supported_countries={"openai": ["xk"]}).provider_supported_countries == {"openai": ["XK"]}


def test_a_list_with_no_configured_country_source_needs_a_stored_file() -> None:
    # The config loads: whether a file is stored is checked at startup, where the database is reachable.
    assert _config(client_country_header=None).country_gate_needs_stored_database()


@pytest.mark.parametrize(
    "source", [{"client_country_header": _HEADER}, {"client_country_header": None, "client_country_database": "c.mmdb"}]
)
def test_a_configured_country_source_needs_no_stored_file(source: dict[str, str | None]) -> None:
    assert not _config(**source).country_gate_needs_stored_database()


def test_no_list_needs_no_stored_file() -> None:
    assert not _config(client_country_header=None, provider_supported_countries={}).country_gate_needs_stored_database()


@pytest.mark.parametrize(
    ("instance", "vendor"),
    [
        ("openai", "openai"),
        ("openai-eu", "openai"),
        ("anthropic", "anthropic"),
        ("local", None),
        ("mistral", "mistral"),
    ],
)
def test_the_vendor_is_who_serves_the_instance(instance: str, vendor: str | None) -> None:
    assert provider_vendor(_config(), instance) == vendor


@pytest.mark.parametrize(
    ("instance", "country", "refused"),
    [
        ("openai", "US", False),
        ("openai", "FR", True),
        ("openai", None, True),
        ("openai-eu", "FR", True),
        ("anthropic", "FR", False),
        ("anthropic", None, False),
        ("local", "FR", False),
    ],
)
def test_the_gate_refuses_a_listed_vendor_outside_its_countries(
    instance: str, country: str | None, refused: bool
) -> None:
    assert (closed_provider(_config(), CountryGate(country), instance) is not None) is refused


@pytest.mark.parametrize(
    ("country", "account_countries", "refused"),
    [
        ("US", {"DE"}, False),
        ("US", {"FR"}, True),
        ("FR", {"US"}, True),
        ("US", set(), False),
        (None, {"US"}, True),
        ("US", {"US", "DE"}, False),
        ("US", {"US", "FR"}, True),
    ],
    ids=[
        "both listed",
        "account unlisted",
        "request unlisted",
        "account unknown",
        "request unknown",
        "every account country listed",
        "one account country unlisted",
    ],
)
def test_the_gate_refuses_when_any_known_country_is_off_the_list(
    country: str | None, account_countries: set[str], refused: bool
) -> None:
    gate = CountryGate(country, account_countries=frozenset(account_countries))

    assert (closed_provider(_config(), gate, "openai") is not None) is refused


def test_an_account_the_port_could_not_resolve_is_refused_by_a_list_only() -> None:
    gate = CountryGate("US", account_unresolved=True)

    assert closed_provider(_config(), gate, "openai") == "an account country that could not be read"
    assert closed_provider(_config(), gate, "anthropic") is None
    assert gate.closed_to(("US",)) is not None and gate.closed_to(None) is None


@pytest.mark.parametrize(
    ("gate", "closed"),
    [
        (CountryGate("FR", account_countries=frozenset({"FR"})), "country 'FR'"),
        (CountryGate(None, account_countries=frozenset({"US"})), "an unknown country"),
        (CountryGate("US", account_countries=frozenset({"FR"})), "account country 'FR'"),
        (CountryGate("US", account_countries=frozenset({"US", "GR", "FR"})), "account countries 'FR', 'GR'"),
    ],
    ids=["request", "unknown request", "account", "two of the account's"],
)
def test_the_operator_detail_names_the_half_that_decided(gate: CountryGate, closed: str) -> None:
    assert closed_provider(_config(), gate, "openai") == closed


@pytest.mark.parametrize(
    "gate",
    [
        CountryGate("US", account_countries=frozenset({"FR"})),
        CountryGate("US", account_unresolved=True),
        CountryGate("US"),
    ],
)
def test_the_refusal_reads_the_same_whichever_country_decided(gate: CountryGate) -> None:
    # The caller's own country is named; neither the account's nor which half refused is.
    assert gate.refusal_detail("openai:gpt-5-mini") == (
        "Model 'openai:gpt-5-mini' is not available to requests from country 'US'."
    )


@pytest.mark.asyncio
async def test_the_image_describe_side_call_is_skipped_for_the_accounts_country(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = AsyncMock()
    monkeypatch.setattr("gateway.services.vision.acompletion", called)
    config = _config(vision_describe_model="openai:gpt-5-mini")

    described = await describe_image(
        config,
        "data:image/png;base64,AA==",
        upstream_user=None,
        country_gate=CountryGate("US", account_countries=frozenset({"FR"})),
    )

    assert described == (None, None)
    called.assert_not_awaited()


def _spec(default: str, *on_failure: str) -> PolicySpec:
    return PolicySpec.model_validate({"select": [{"default": default}], "on_failure": list(on_failure)})


def test_a_policy_falls_over_past_a_provider_the_country_may_not_use() -> None:
    plan = compile_policy(
        _config(), "smart", _spec("openai:gpt-5-mini", "anthropic:claude-haiku-4-5"), country_gate=CountryGate("FR")
    )

    assert [attempt.instance for attempt in plan.attempts] == ["anthropic"]
    assert [(item.selector, item.reason) for item in plan.dropped] == [("openai:gpt-5-mini", "country_not_supported")]
    assert "FR" in plan.dropped[0].detail


def test_a_policy_with_no_candidate_left_is_refused_as_access() -> None:
    with pytest.raises(NoEligibleCandidatesError) as exc_info:
        compile_policy(_config(), "smart", _spec("openai:gpt-5-mini"), country_gate=CountryGate(None))

    assert exc_info.value.status_code == 403


def test_explain_compiles_without_a_country() -> None:
    plan = compile_policy(_config(), "smart", _spec("openai:gpt-5-mini"))

    assert [attempt.instance for attempt in plan.attempts] == ["openai"]


def test_a_catalog_plan_drops_a_provider_the_country_may_not_use(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "gateway.services.routing.compiler.resolve_catalog_fallback",
        lambda *_args, **_kwargs: ["openai:gpt-5-mini", "openai-eu:gpt-5-mini", "anthropic:claude-haiku-4-5"],
    )

    plan = compile_catalog_plan(_config(), "gpt-5-mini", country_gate=CountryGate("FR"))

    assert plan is not None
    assert [attempt.instance for attempt in plan.attempts] == ["anthropic"]


def test_the_lists_are_settable_as_json_in_the_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_PROVIDER_SUPPORTED_COUNTRIES", json.dumps({"openai": ["us"]}))
    monkeypatch.setenv("OTARI_CLIENT_COUNTRY_HEADER", _HEADER)
    config_file = tmp_path / "config.yml"
    config_file.write_text("", encoding="utf-8")

    config = load_config(str(config_file))

    assert config.provider_supported_countries == {"openai": ["US"]}
    assert config.client_country_header == _HEADER


@pytest.mark.parametrize(
    ("country", "countries", "excluded"),
    [
        ("US", ("US", "DE"), False),
        ("FR", ("US", "DE"), True),
        (None, ("US",), True),
        ("FR", (), True),
        ("FR", None, False),
        (None, None, False),
    ],
)
def test_a_hosted_providers_own_list_excludes_the_countries_it_leaves_out(
    country: str | None, countries: tuple[str, ...] | None, excluded: bool
) -> None:
    assert (CountryGate(country).closed_to(countries) is not None) is excluded


@pytest.mark.parametrize(
    ("account_countries", "countries", "excluded"),
    [
        ({"DE"}, ("US", "DE"), False),
        ({"FR"}, ("US", "DE"), True),
        ({"DE", "FR"}, ("US", "DE"), True),
        (set(), ("US", "DE"), False),
        ({"FR"}, None, False),
    ],
    ids=["listed", "unlisted", "one unlisted", "unknown", "every country"],
)
def test_a_hosted_providers_own_list_also_excludes_the_accounts_countries(
    account_countries: set[str], countries: tuple[str, ...] | None, excluded: bool
) -> None:
    gate = CountryGate("US", account_countries=frozenset(account_countries))

    assert (gate.closed_to(countries) is not None) is excluded


def _put_off(account_country: str | None) -> tuple[CountryGate, AsyncMock]:
    """A gate from ``US`` whose account's country is read only when a list asks for it."""
    known = frozenset({account_country} if account_country is not None else ())
    lookup = AsyncMock(return_value=CountryGate("US", account_countries=known))
    return CountryGate("US", account_lookup=lookup), lookup


def _credential(countries: tuple[str, ...] | None, *alternates: HostedCredential) -> HostedCredential:
    return HostedCredential(
        api_key="k", api_base=None, response_provider="openai", supported_countries=countries, alternates=alternates
    )


@pytest.mark.asyncio
async def test_a_put_off_account_is_read_for_a_hosted_list_and_refused_off_it() -> None:
    gate, lookup = _put_off("FR")

    with pytest.raises(CountryNotServedError) as caught:
        await ensure_hosted_country(gate, _credential(("US",)))

    assert caught.value.closed == "account country 'FR'"
    lookup.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_put_off_account_is_not_read_for_a_provider_with_no_list() -> None:
    gate, lookup = _put_off("FR")
    credential = _credential(None)

    assert await ensure_hosted_country(gate, credential) is credential
    lookup.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_put_off_account_is_read_once_across_the_regions() -> None:
    gate, lookup = _put_off("FR")
    open_region = _credential(None)

    assert await ensure_hosted_country(gate, _credential(("US",), _credential(("US", "DE")), open_region)) is (
        open_region
    )
    lookup.assert_awaited_once()
