"""The ``max_api_key_lifetime_days`` limit on a key's expiry.

The route behavior lives with the routes (``tests/integration/test_max_key_lifetime.py``);
this pins the rule itself: which expiries a new key and an update may store, the refusal
of every other one, and the UTC clock the stored one is on. One test runs the routes on
SQLite, which the integration suite does not use, for an expiry sent with an offset.
"""

from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.exceptions.api_keys_exceptions import KeyExpiryPastLimitError
from gateway.main import create_app
from gateway.models.api_keys import APIKey
from gateway.services.api_keys import ApiKeyService

_CREATED = datetime(2026, 1, 10, 12, 0, tzinfo=UTC)
_LIMIT = _CREATED + timedelta(days=30)
_PLUS_TWO = timezone(timedelta(hours=2))


def _config(days: int | None) -> GatewayConfig:
    return GatewayConfig(max_api_key_lifetime_days=days)


def _key(expires_at: datetime | None) -> APIKey:
    return APIKey(created_at=_CREATED, expires_at=expires_at)


def test_the_limit_is_the_creation_plus_the_days() -> None:
    assert ApiKeyService.lifetime_limit(_config(30), _CREATED) == _LIMIT
    assert ApiKeyService.lifetime_limit(_config(None), _CREATED) is None


def test_a_naive_created_at_is_read_as_utc() -> None:
    """SQLite hands ``created_at`` back naive; the limit must not shift with the process zone."""
    assert ApiKeyService.lifetime_limit(_config(30), _CREATED.replace(tzinfo=None)) == _LIMIT


def test_the_limit_bounds_its_days() -> None:
    assert GatewayConfig().max_api_key_lifetime_days is None
    assert GatewayConfig(max_api_key_lifetime_days=1).max_api_key_lifetime_days == 1
    assert GatewayConfig(max_api_key_lifetime_days=36500).max_api_key_lifetime_days == 36500
    with pytest.raises(ValidationError):
        GatewayConfig(max_api_key_lifetime_days=0)
    # Past this, creation plus the limit leaves datetime.max and every key write raises.
    with pytest.raises(ValidationError):
        GatewayConfig(max_api_key_lifetime_days=36501)


# A new key.


def test_without_a_limit_a_new_key_takes_any_expiry_or_none() -> None:
    for requested in (None, _CREATED + timedelta(days=3650)):
        assert ApiKeyService.check_new_key_expiry(_config(None), requested, created_at=_CREATED) == requested


def test_a_new_key_takes_an_expiry_up_to_the_limit() -> None:
    for requested in (_CREATED + timedelta(days=10), _LIMIT):
        assert ApiKeyService.check_new_key_expiry(_config(30), requested, created_at=_CREATED) == requested


def test_a_new_key_past_the_limit_or_without_an_expiry_is_refused() -> None:
    for requested in (_LIMIT + timedelta(seconds=1), None):
        with pytest.raises(KeyExpiryPastLimitError) as refused:
            ApiKeyService.check_new_key_expiry(_config(30), requested, created_at=_CREATED)
        assert str(refused.value) == (
            "This key needs an expiry no later than 2026-02-09T12:00:00+00:00: this deployment's "
            "max_api_key_lifetime_days lets a key live at most 30 days from its creation."
        )


def test_a_naive_expiry_is_read_as_utc() -> None:
    """Pydantic parses an offset-less timestamp naive; it is checked and stored as the UTC instant it names."""
    within = (_CREATED + timedelta(days=3)).replace(tzinfo=None)
    assert ApiKeyService.check_new_key_expiry(_config(30), within, created_at=_CREATED) == within.replace(tzinfo=UTC)
    with pytest.raises(KeyExpiryPastLimitError):
        ApiKeyService.check_new_key_expiry(
            _config(30), (_LIMIT + timedelta(minutes=1)).replace(tzinfo=None), created_at=_CREATED
        )


# An update.


def test_without_a_limit_an_update_takes_any_expiry_or_none() -> None:
    key = _key(_CREATED + timedelta(days=1))
    for requested in (None, _CREATED + timedelta(days=3650)):
        assert ApiKeyService.check_expiry_update(_config(None), key, requested) == requested


def test_an_update_moves_an_expiry_up_to_the_limit() -> None:
    key = _key(_CREATED + timedelta(days=5))
    for requested in (_CREATED + timedelta(days=20), _LIMIT, _CREATED + timedelta(days=1)):
        assert ApiKeyService.check_expiry_update(_config(30), key, requested) == requested


def test_an_update_past_the_limit_or_clearing_the_expiry_is_refused() -> None:
    key = _key(_CREATED + timedelta(days=5))
    for requested in (_LIMIT + timedelta(seconds=1), None):
        with pytest.raises(KeyExpiryPastLimitError) as refused:
            ApiKeyService.check_expiry_update(_config(30), key, requested)
        assert "no later than 2026-02-09T12:00:00+00:00" in str(refused.value)
        assert "at most 30 days from its creation" in str(refused.value)


def test_an_update_sending_the_stored_expiry_back_is_always_allowed() -> None:
    """The dashboard's edit form sends the stored expiry with every save, a rename included."""
    for current in (None, _CREATED + timedelta(days=5), _CREATED + timedelta(days=365)):
        assert ApiKeyService.check_expiry_update(_config(30), _key(current), current) == current


def test_a_key_expiring_past_its_limit_may_only_move_its_expiry_earlier() -> None:
    current = _CREATED + timedelta(days=365)
    key = _key(current)
    for sooner in (current - timedelta(days=1), _CREATED + timedelta(days=1)):
        assert ApiKeyService.check_expiry_update(_config(30), key, sooner) == sooner
    for requested in (current + timedelta(seconds=1), None):
        with pytest.raises(KeyExpiryPastLimitError) as refused:
            ApiKeyService.check_expiry_update(_config(30), key, requested)
        assert str(refused.value) == (
            "This key needs an expiry no later than 2027-01-10T12:00:00+00:00: it already expires later than "
            "this deployment's max_api_key_lifetime_days of 30 days allows, so its expiry can only move earlier."
        )


def test_a_key_with_no_expiry_may_be_given_one_up_to_the_limit_from_now() -> None:
    """The limit counts from the edit, so a key older than its limit can still be given an end date."""
    key = _key(None)
    within = datetime.now(UTC) + timedelta(days=29)
    assert ApiKeyService.check_expiry_update(_config(30), key, within) == within
    with pytest.raises(KeyExpiryPastLimitError) as refused:
        ApiKeyService.check_expiry_update(_config(30), key, datetime.now(UTC) + timedelta(days=31))
    assert str(refused.value).startswith("This key has no expiry and can be given one no later than ")
    assert str(refused.value).endswith("max_api_key_lifetime_days lets an expiry be at most 30 days away.")


def test_a_key_past_its_limit_cannot_move_its_expiry_later() -> None:
    """The limit, measured from creation, may already be past, and the expiry held is no later than it."""
    key = _key(_CREATED + timedelta(days=20))
    with pytest.raises(KeyExpiryPastLimitError):
        ApiKeyService.check_expiry_update(_config(30), key, datetime.now(UTC) + timedelta(days=1))


def test_a_naive_stored_expiry_is_read_as_utc() -> None:
    """SQLite hands the stored expiry back without an offset."""
    current = _CREATED + timedelta(days=365)
    key = _key(current.replace(tzinfo=None))
    assert ApiKeyService.check_expiry_update(_config(30), key, current) == current
    with pytest.raises(KeyExpiryPastLimitError):
        ApiKeyService.check_expiry_update(_config(30), key, current + timedelta(seconds=1))


def test_an_expiry_with_an_offset_is_returned_on_the_utc_clock() -> None:
    """SQLite stores a datetime's wall clock and drops its offset, so only a UTC one keeps its instant."""
    asked = (_CREATED + timedelta(days=3)).astimezone(_PLUS_TWO)
    answers = (
        ApiKeyService.check_new_key_expiry(_config(None), asked, created_at=_CREATED),
        ApiKeyService.check_new_key_expiry(_config(30), asked, created_at=_CREATED),
        ApiKeyService.check_expiry_update(_config(30), _key(_CREATED + timedelta(days=20)), asked),
        ApiKeyService.check_expiry_update(_config(None), _key(_CREATED + timedelta(days=1)), asked),
    )
    for stored in answers:
        assert stored == asked
        assert stored is not None and stored.utcoffset() == timedelta(0)


def test_an_update_sent_with_an_offset_keeps_its_instant_on_sqlite(tmp_path: Path) -> None:
    config = GatewayConfig(
        database_url=f"sqlite:///{tmp_path / 'key-expiry.db'}",
        master_key="sk-test-master",
        require_pricing=False,
        max_api_key_lifetime_days=30,
    )
    headers = {API_KEY_HEADER: "Bearer sk-test-master"}
    now = datetime.now(UTC).replace(microsecond=0)
    later = (now + timedelta(days=20)).isoformat()
    sooner = (now + timedelta(days=10)).astimezone(_PLUS_TWO)
    with TestClient(create_app(config)) as client:
        created = client.post(f"{API_ROOT}/keys", json={"key_name": "offset", "expires_at": later}, headers=headers)
        assert created.status_code == 200, created.text
        key_id = created.json()["id"]
        updated = client.patch(f"{API_ROOT}/keys/{key_id}", json={"expires_at": sooner.isoformat()}, headers=headers)
        assert updated.status_code == 200, updated.text
        read = client.get(f"{API_ROOT}/keys/{key_id}", headers=headers)
    assert read.status_code == 200, read.text
    assert datetime.fromisoformat(read.json()["expires_at"]) == sooner
