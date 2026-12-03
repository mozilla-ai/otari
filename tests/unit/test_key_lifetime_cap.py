"""The ``max_api_key_lifetime_days`` clamp on a key's requested expiry.

The route behavior lives with the routes (``tests/integration/test_max_key_lifetime.py``);
this pins the pure arithmetic: what is stored, when the answer counts as clamped, the
refusal when the ceiling has already passed, and which updates meet the cap at all. One
test runs the routes on SQLite, which the integration suite does not use, for an expiry
sent with an offset.
"""

from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.exceptions.api_keys_exceptions import KeyLifetimeCapPassedError
from gateway.main import create_app
from gateway.models.api_keys import APIKey
from gateway.services.api_keys import ApiKeyService

_CREATED = datetime(2026, 1, 10, 12, 0, tzinfo=UTC)
_PLUS_TWO = timezone(timedelta(hours=2))


def _config(days: int | None) -> GatewayConfig:
    return GatewayConfig(max_api_key_lifetime_days=days)


def test_no_cap_leaves_the_ask_untouched() -> None:
    requested = _CREATED + timedelta(days=3650)
    stored, capped_to = ApiKeyService.cap_key_expiry(_config(None), requested, created_at=_CREATED, now=_CREATED)
    assert stored == requested
    assert capped_to is None


def test_no_cap_leaves_an_unbounded_key_unbounded() -> None:
    stored, capped_to = ApiKeyService.cap_key_expiry(_config(None), None, created_at=_CREATED, now=_CREATED)
    assert stored is None
    assert capped_to is None


def test_an_expiry_within_the_cap_is_stored_as_the_instant_it_names() -> None:
    requested = _CREATED + timedelta(days=10)
    stored, capped_to = ApiKeyService.cap_key_expiry(_config(30), requested, created_at=_CREATED, now=_CREATED)
    assert stored == requested
    assert capped_to is None


def test_an_expiry_at_the_cap_exactly_is_within_it() -> None:
    requested = _CREATED + timedelta(days=30)
    stored, capped_to = ApiKeyService.cap_key_expiry(_config(30), requested, created_at=_CREATED, now=_CREATED)
    assert stored == requested
    assert capped_to is None


def test_an_expiry_past_the_cap_is_clamped_to_it() -> None:
    requested = _CREATED + timedelta(days=365)
    stored, capped_to = ApiKeyService.cap_key_expiry(_config(30), requested, created_at=_CREATED, now=_CREATED)
    assert stored == _CREATED + timedelta(days=30)
    assert capped_to == _CREATED + timedelta(days=30)


def test_a_key_minted_without_an_expiry_gets_one_at_the_cap() -> None:
    stored, capped_to = ApiKeyService.cap_key_expiry(_config(90), None, created_at=_CREATED, now=_CREATED)
    assert stored == _CREATED + timedelta(days=90)
    assert capped_to == stored


def test_a_naive_expiry_is_read_as_utc() -> None:
    """Pydantic parses an offset-less timestamp naive; it is stored as the UTC instant it names."""
    naive = (_CREATED + timedelta(days=365)).replace(tzinfo=None)
    stored, capped_to = ApiKeyService.cap_key_expiry(_config(30), naive, created_at=_CREATED, now=_CREATED)
    assert stored == _CREATED + timedelta(days=30)
    assert capped_to == _CREATED + timedelta(days=30)

    within = (_CREATED + timedelta(days=3)).replace(tzinfo=None)
    stored, capped_to = ApiKeyService.cap_key_expiry(_config(30), within, created_at=_CREATED, now=_CREATED)
    assert stored == within.replace(tzinfo=UTC)
    assert capped_to is None


def test_a_naive_created_at_is_read_as_utc() -> None:
    """SQLite hands ``created_at`` back naive; the ceiling must not shift with the process zone."""
    naive_created = _CREATED.replace(tzinfo=None)
    stored, capped_to = ApiKeyService.cap_key_expiry(_config(30), None, created_at=naive_created, now=_CREATED)
    assert stored == _CREATED + timedelta(days=30)
    assert capped_to == stored


def test_a_cap_already_outlived_refuses_a_write_that_becomes_the_cap() -> None:
    """A cap the key has outlived refuses a write that would store that past cap as the expiry."""
    now = datetime.now(UTC)
    created = now - timedelta(days=100)
    with pytest.raises(KeyLifetimeCapPassedError):
        ApiKeyService.cap_key_expiry(_config(30), now + timedelta(days=1), created_at=created, now=now)
    # Clearing the expiry is also a write of the ceiling, so it is refused the same way.
    with pytest.raises(KeyLifetimeCapPassedError):
        ApiKeyService.cap_key_expiry(_config(30), None, created_at=created, now=now)


def test_a_ceiling_exactly_at_now_has_already_passed() -> None:
    now = datetime.now(UTC)
    with pytest.raises(KeyLifetimeCapPassedError):
        ApiKeyService.cap_key_expiry(_config(30), None, created_at=now - timedelta(days=30), now=now)


def test_the_callers_own_past_expiry_stands_after_the_cap_has_passed() -> None:
    """An ask already within the ceiling is the caller's own; only a write clamped to a past cap is refused."""
    now = datetime.now(UTC)
    created = now - timedelta(days=100)
    past = now - timedelta(days=90)  # past, and under this key's ceiling of creation plus 30 days
    stored, capped_to = ApiKeyService.cap_key_expiry(_config(30), past, created_at=created, now=now)
    assert stored == past
    assert capped_to is None


def test_the_cap_bounds_its_days() -> None:
    assert GatewayConfig().max_api_key_lifetime_days is None
    assert GatewayConfig(max_api_key_lifetime_days=1).max_api_key_lifetime_days == 1
    assert GatewayConfig(max_api_key_lifetime_days=36500).max_api_key_lifetime_days == 36500
    with pytest.raises(ValidationError):
        GatewayConfig(max_api_key_lifetime_days=0)
    # Past this, creation plus the cap leaves datetime.max and every capped write raises.
    with pytest.raises(ValidationError):
        GatewayConfig(max_api_key_lifetime_days=36501)


# An update meets the cap only when it lets the key live longer.

_OUTLIVED = _CREATED + timedelta(days=100)  # past a 30-day cap on a key made at _CREATED


def _key(expires_at: datetime | None) -> APIKey:
    return APIKey(created_at=_CREATED, expires_at=expires_at)


def test_an_update_sending_the_stored_expiry_back_changes_nothing() -> None:
    """The dashboard's edit form sends the stored expiry with every save, a rename included."""
    for current in (None, _CREATED + timedelta(days=365)):
        stored, capped_to = ApiKeyService.cap_expiry_update(_config(30), _key(current), current, now=_OUTLIVED)
        assert (stored, capped_to) == (current, None)


def test_an_update_that_shortens_a_key_is_stored_as_sent_past_the_cap() -> None:
    sooner = _OUTLIVED + timedelta(days=1)
    for current in (None, _OUTLIVED + timedelta(days=365)):
        stored, capped_to = ApiKeyService.cap_expiry_update(_config(30), _key(current), sooner, now=_OUTLIVED)
        assert (stored, capped_to) == (sooner, None)


def test_an_update_that_lengthens_a_key_is_capped_from_its_creation() -> None:
    now = _CREATED + timedelta(days=10)
    for requested in (_CREATED + timedelta(days=365), None):
        stored, capped_to = ApiKeyService.cap_expiry_update(
            _config(30), _key(_CREATED + timedelta(days=20)), requested, now=now
        )
        assert stored == capped_to == _CREATED + timedelta(days=30)


def test_an_update_that_lengthens_a_key_older_than_the_cap_is_refused() -> None:
    for requested in (_OUTLIVED + timedelta(days=1), None):
        with pytest.raises(KeyLifetimeCapPassedError):
            ApiKeyService.cap_expiry_update(_config(30), _key(_CREATED + timedelta(days=30)), requested, now=_OUTLIVED)


def test_a_naive_stored_expiry_is_read_as_utc() -> None:
    """SQLite hands the stored expiry back without an offset."""
    current = _OUTLIVED + timedelta(days=5)
    stored, capped_to = ApiKeyService.cap_expiry_update(
        _config(30), _key(current.replace(tzinfo=None)), current, now=_OUTLIVED
    )
    assert (stored, capped_to) == (current, None)


def test_no_cap_leaves_an_update_untouched() -> None:
    requested = _OUTLIVED + timedelta(days=3650)
    stored, capped_to = ApiKeyService.cap_expiry_update(
        _config(None), _key(_CREATED + timedelta(days=1)), requested, now=_OUTLIVED
    )
    assert (stored, capped_to) == (requested, None)


def test_an_expiry_with_an_offset_is_returned_on_the_utc_clock() -> None:
    """SQLite stores a datetime's wall clock and drops its offset, so only a UTC one keeps its instant."""
    asked = (_CREATED + timedelta(days=3)).astimezone(_PLUS_TWO)
    answers = (
        ApiKeyService.cap_key_expiry(_config(None), asked, created_at=_CREATED, now=_CREATED),
        ApiKeyService.cap_key_expiry(_config(30), asked, created_at=_CREATED, now=_CREATED),
        ApiKeyService.cap_expiry_update(_config(30), _key(_CREATED + timedelta(days=20)), asked, now=_CREATED),
        ApiKeyService.cap_expiry_update(_config(None), _key(_CREATED + timedelta(days=1)), asked, now=_CREATED),
    )
    for stored, capped_to in answers:
        assert stored == asked
        assert stored is not None and stored.utcoffset() == timedelta(0)
        assert capped_to is None


def test_an_update_sent_with_an_offset_keeps_its_instant_on_sqlite(tmp_path: Path) -> None:
    config = GatewayConfig(
        database_url=f"sqlite:///{tmp_path / 'key-expiry.db'}",
        master_key="sk-test-master",
        require_pricing=False,
        max_api_key_lifetime_days=30,
    )
    headers = {API_KEY_HEADER: "Bearer sk-test-master"}
    sooner = (datetime.now(UTC) + timedelta(days=10)).replace(microsecond=0).astimezone(_PLUS_TWO)
    with TestClient(create_app(config)) as client:
        created = client.post(f"{API_ROOT}/keys", json={"key_name": "offset"}, headers=headers)
        assert created.status_code == 200, created.text
        key_id = created.json()["id"]
        updated = client.patch(f"{API_ROOT}/keys/{key_id}", json={"expires_at": sooner.isoformat()}, headers=headers)
        assert updated.status_code == 200, updated.text
        read = client.get(f"{API_ROOT}/keys/{key_id}", headers=headers)
    assert read.status_code == 200, read.text
    assert datetime.fromisoformat(read.json()["expires_at"]) == sooner
