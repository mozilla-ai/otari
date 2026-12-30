"""Parsing and validating the ``budgets`` and ``api_keys`` sections of config.yml."""

import os
import secrets
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from pydantic import SecretStr, ValidationError

from gateway.core.config import GatewayConfig, load_config
from gateway.core.settings.api_keys import ApiKeyConfig
from gateway.services.api_keys import declared_secret_problem, refuse_unusable_declared_secrets

SECRET = "tk-" + secrets.token_urlsafe(48)
OTHER_SECRET = "tk-" + secrets.token_urlsafe(48)

MLPA_CONFIG = """
budgets:
  end-user-budget-ai: {max_budget: 0.1, reset_alignment: calendar_day, rpm_limit: 40, tpm_limit: 2000}
  mlpa-global: {max_budget: 100, reset_alignment: calendar_day}
api_keys:
  mlpa:
    secret: ${MLPA_SERVICE_KEY}
    user_id: mlpa
    is_service_key: true
    end_user_budget_ids: [end-user-budget-ai]
    end_user_budget_id: end-user-budget-ai
    ceiling: mlpa-global
"""


@pytest.fixture(autouse=True)
def _isolated_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Hide OTARI_ variables and .env files, and restore os.environ, which loading writes to."""
    monkeypatch.chdir(tmp_path)
    with mock.patch.dict(os.environ):
        for key in [key for key in os.environ if key.startswith("OTARI_")]:
            del os.environ[key]
        yield


def _load(tmp_path: Path, text: str) -> GatewayConfig:
    config_file = tmp_path / "config.yml"
    config_file.write_text(text, encoding="utf-8")
    return load_config(str(config_file))


def _config(**fields: Any) -> GatewayConfig:
    """Build a config from raw values, as config.yml would give them."""
    return GatewayConfig(**fields)


def _check_secrets(config: GatewayConfig) -> None:
    refuse_unusable_declared_secrets(config.api_keys, config.master_key)


def _key(secret: str = SECRET, **fields: Any) -> dict[str, Any]:
    return {"secret": secret, **fields}


def test_the_mlpa_example_loads_with_its_secret_from_the_environment(tmp_path: Path) -> None:
    os.environ["MLPA_SERVICE_KEY"] = SECRET

    config = _load(tmp_path, MLPA_CONFIG)

    budget = config.budgets["end-user-budget-ai"]
    assert (budget.max_budget, budget.reset_alignment, budget.rpm_limit, budget.tpm_limit) == (
        0.1,
        "calendar_day",
        40,
        2000,
    )
    key = config.api_keys["mlpa"]
    assert key.secret.get_secret_value() == SECRET
    assert key.is_service_key is True
    assert key.end_user_budget_ids == ["end-user-budget-ai"]
    assert key.ceiling == "mlpa-global"


def test_the_secret_appears_in_no_rendering_of_the_config() -> None:
    config = _config(api_keys={"mlpa": _key()})

    assert SECRET not in repr(config)
    assert SECRET not in str(config.model_dump())


def test_an_unset_secret_variable_fails_the_load(tmp_path: Path) -> None:
    os.environ.pop("MLPA_SERVICE_KEY", None)

    with pytest.raises(ValueError, match="MLPA_SERVICE_KEY"):
        _load(tmp_path, MLPA_CONFIG)


@pytest.mark.parametrize(
    ("secret", "problem"),
    [
        ("", "is empty"),
        (f" {SECRET}", "whitespace"),
        ("sk-" + secrets.token_urlsafe(48), "must start with 'tk-'"),
        ("tk-" + secrets.token_urlsafe(16), "at least 50 characters"),
        ("tk-" + secrets.token_urlsafe(48)[:-1] + ".", "may hold only"),
        ("tk-" + "changeme" * 7, "placeholder"),
        ("tk-" + "a" * 60, "placeholder"),
    ],
    ids=["empty", "whitespace", "prefix", "short", "charset", "word", "repeat"],
)
def test_a_weak_or_malformed_secret_is_refused_without_being_quoted(secret: str, problem: str) -> None:
    assert problem in (declared_secret_problem(secret) or "")

    config = _config(api_keys={"mlpa": _key(secret)})
    with pytest.raises(ValueError, match=r"api_keys\.mlpa\.secret") as refused:
        _check_secrets(config)
    if secret.strip():
        assert secret.strip() not in str(refused.value)


def test_a_minted_shape_secret_is_accepted() -> None:
    assert declared_secret_problem(SECRET) is None
    _check_secrets(_config(api_keys={"mlpa": _key()}))


def test_two_keys_may_not_share_a_secret() -> None:
    config = _config(api_keys={"one": _key(), "two": _key()})

    with pytest.raises(ValueError, match=r"api_keys\.two\.secret is the same as api_keys\.one\.secret") as refused:
        _check_secrets(config)
    assert SECRET not in str(refused.value)


def test_a_secret_may_not_be_the_master_key() -> None:
    config = _config(master_key=SECRET, api_keys={"mlpa": _key()})

    with pytest.raises(ValueError, match="must differ from the master key"):
        _check_secrets(config)


@pytest.mark.parametrize(
    "api_keys",
    [
        {"mlpa": {"secrt": SECRET}},
        {"mlpa": {"secret": SECRET, "is_service_key": "maybe"}},
        {"mlpa": SECRET},
        [{"secret": SECRET}],
        {"mlpa": {"secret": SECRET, "user_id": "mlpa", "allowed_modles": ["x"], "token": SECRET}},
    ],
)
def test_a_malformed_key_is_refused_without_quoting_its_secret(api_keys: Any) -> None:
    with pytest.raises(ValidationError) as refused:
        _config(api_keys=api_keys)

    assert SECRET not in str(refused.value)
    assert SECRET not in repr(refused.value.errors())


@pytest.mark.parametrize(
    "rule",
    [
        "end_user_budget_ids: [a]\n    end_user_budget_id: b",
        "scopes: ['end-users:read']",
    ],
    ids=["default-budget-off-the-list", "end-user-scope-without-a-service-key"],
)
def test_a_rule_across_fields_fails_the_load_without_quoting_the_secret(tmp_path: Path, rule: str) -> None:
    with pytest.raises(ValidationError) as refused:
        _load(tmp_path, f"api_keys:\n  mlpa:\n    secret: {SECRET}\n    {rule}\n")

    printed = str(refused.value)
    assert SECRET[:12] not in printed
    assert SECRET[-12:] not in printed


def test_the_default_end_user_budget_must_be_on_the_list() -> None:
    with pytest.raises(ValidationError, match="end_user_budget_id must be one of end_user_budget_ids"):
        ApiKeyConfig(secret=SecretStr(SECRET), end_user_budget_ids=["a"], end_user_budget_id="b")


def test_a_key_name_must_be_an_identifier() -> None:
    with pytest.raises(ValidationError, match="api key name 'my key'"):
        _config(api_keys={"my key": _key()})


@pytest.mark.parametrize(
    ("budget", "message"),
    [
        ({"budget_duration_sec": 86400, "reset_alignment": "calendar_day"}, "not both"),
        ({"max_budget": -1}, "greater than or equal to 0"),
        ({"rpm_limit": 0}, "greater than or equal to 1"),
        ({"budget_duration_sec": 10**14}, "less than or equal to"),
        ({"reset_alignment": "fortnightly"}, "calendar_day"),
        ({"max_budgt": 1}, "Extra inputs are not permitted"),
    ],
)
def test_an_invalid_budget_is_refused(budget: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _config(budgets={"b": budget})


def test_a_budget_id_must_match_the_api_rule() -> None:
    with pytest.raises(ValidationError, match="budget id '-b'"):
        _config(budgets={"-b": {"max_budget": 1}})


def test_nothing_declared_is_valid() -> None:
    config = _config()

    assert config.budgets == {}
    assert config.api_keys == {}
    config.validate_declared_access()
    _check_secrets(config)


def test_a_different_secret_per_key_is_valid() -> None:
    _check_secrets(_config(api_keys={"one": _key(), "two": _key(OTHER_SECRET)}))


def test_a_key_naming_no_scopes_holds_what_keys_held_before_scopes() -> None:
    plain = ApiKeyConfig(secret=SecretStr(SECRET))
    service = ApiKeyConfig(secret=SecretStr(SECRET), is_service_key=True)

    assert "end-users:read" not in plain.held_scopes()
    assert plain.held_scopes().stored == [s for s in service.held_scopes().stored if not s.startswith("end-users:")]
    assert {"end-users:read", "end-users:write", "end-users:delete"} <= set(service.held_scopes())


def test_a_key_holds_the_scopes_it_names() -> None:
    key = ApiKeyConfig.model_validate({"secret": SECRET, "scopes": ["usage:read", "inference:run", "inference:run"]})

    assert key.held_scopes().stored == ["inference:run", "usage:read"]


@pytest.mark.parametrize(
    ("scopes", "message"),
    [
        (["end-users:read"], "Only a service key may hold end-users:read"),
        (["admin"], "scopes.0"),
        ([], "at least 1 item"),
    ],
)
def test_scopes_a_key_cannot_hold_fail_the_load(scopes: list[str], message: str) -> None:
    with pytest.raises(ValidationError, match=message) as refused:
        ApiKeyConfig.model_validate({"secret": SECRET, "scopes": scopes})

    assert SECRET not in str(refused.value)


# What a gateway without key scopes stored for this entry, pinned as a literal so
# that a field added to ``ApiKeyConfig`` cannot move it unnoticed.
_DIGEST_BEFORE_SCOPES = "82b757626f60a59729513e2559377fe1b0eb0d9b3d013c7e988d44c3c30c0845"
_PINNED_ENTRY: dict[str, Any] = {
    "secret": "otari-declared-secret-for-digest-pin-0001",
    "user_id": "ci",
    "key_name": "ci-bot",
}


def test_an_entry_naming_no_scopes_keeps_the_digest_it_had() -> None:
    """A changed digest rewrites the key on the next start, switching back on one an operator switched off."""
    assert ApiKeyConfig.model_validate(_PINNED_ENTRY).declaration_digest() == _DIGEST_BEFORE_SCOPES


def test_naming_scopes_changes_the_digest() -> None:
    scoped = ApiKeyConfig.model_validate({**_PINNED_ENTRY, "scopes": ["inference:run"]})

    assert scoped.declaration_digest() != _DIGEST_BEFORE_SCOPES
