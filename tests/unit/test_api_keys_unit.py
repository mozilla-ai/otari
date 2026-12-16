from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException, status
from fastapi.routing import APIRoute
from starlette.requests import Request

from gateway.adapters.api_key_format_adapter import DefaultApiKeyFormatAdapter
from gateway.api.deps.auth import _require_route_scope, _verify_and_update_api_key
from gateway.api.key_scopes import key_scope
from gateway.api.routes.keys import KeyInfo
from gateway.auth.models import KEY_SUFFIX_LENGTH, MIN_API_KEY_LENGTH, hash_key, key_suffix
from gateway.metrics import REGISTRY
from gateway.models.api_keys import APIKey
from gateway.services.external_usage_service import is_reserved_source
from gateway.types.key_scope import KeyScope, KeyScopeSet

_BODY = "a" * MIN_API_KEY_LENGTH
_KEY_FORMAT = DefaultApiKeyFormatAdapter(None)
_MIGRATED_KEY = "tk_live.migrated-platform-key-0123456789abcdefghij"


def _key_with_timestamps(**overrides: object) -> APIKey:
    fields: dict[str, object] = {
        "id": "key-1",
        "workspace_id": uuid.uuid4(),
        "key_hash": "hash-1",
        "scopes": KeyScopeSet.read(["inference:run"]),
        "created_at": datetime(2026, 9, 14, tzinfo=UTC),
    }
    fields.update(overrides)
    return APIKey(**fields)


async def _dummy_endpoint() -> None:
    return None


def _request(route: APIRoute) -> Request:
    return Request({"type": "http", "method": "GET", "path": route.path, "headers": [], "route": route})


def _route(**openapi_extra: object) -> APIRoute:
    return APIRoute("/thing", _dummy_endpoint, openapi_extra=dict(openapi_extra) or None)


def _scoped_key(*scopes: KeyScope) -> APIKey:
    return APIKey(id="key-1", scopes=KeyScopeSet.read(scope.value for scope in scopes))


def _platform_digest(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()


def _auth_failure_sample(labels: dict[str, str]) -> float:
    return REGISTRY.get_sample_value("gateway_auth_failures_total", labels) or 0.0


def _db_returning(api_key: Any) -> Any:
    db: Any = AsyncMock()
    lookup_result = MagicMock()
    lookup_result.scalar_one_or_none.return_value = api_key
    db.execute.return_value = lookup_result
    return db


def test_hash_key_is_the_unsalted_sha256_of_the_whole_key() -> None:
    api_key = "gw_" + _BODY
    assert hash_key(api_key) == hashlib.sha256(api_key.encode()).hexdigest()


def test_hash_key_hashes_a_key_that_is_not_in_the_minted_shape() -> None:
    api_key = "tk_live." + "b" * MIN_API_KEY_LENGTH
    assert hash_key(api_key) == hashlib.sha256(api_key.encode()).hexdigest()


def test_key_suffix_is_the_trailing_characters() -> None:
    api_key = "tk-" + _BODY + "wxyz"
    assert key_suffix(api_key) == "wxyz"
    assert len(key_suffix(api_key)) == KEY_SUFFIX_LENGTH


@pytest.mark.asyncio
async def test_migrated_key_authenticates_when_its_hash_is_on_a_row() -> None:
    api_key: Any = SimpleNamespace(
        id="key-migrated",
        key_hash=_platform_digest(_MIGRATED_KEY),
        is_active=True,
        expires_at=None,
        last_used_at=datetime.now(UTC),
        user_id=None,
    )

    verified = await _verify_and_update_api_key(_db_returning(api_key), _MIGRATED_KEY, _KEY_FORMAT)

    assert verified is api_key


@pytest.mark.asyncio
async def test_unknown_migrated_shape_key_gets_the_ordinary_invalid_key_401() -> None:
    before_invalid_key = _auth_failure_sample({"reason": "invalid_key"})
    before_invalid_format = _auth_failure_sample({"reason": "invalid_format"})

    with pytest.raises(HTTPException) as exc_info:
        await _verify_and_update_api_key(_db_returning(None), _MIGRATED_KEY, _KEY_FORMAT)

    assert exc_info.value.status_code == status.HTTP_401_UNAUTHORIZED
    assert exc_info.value.detail == "Invalid API key"
    assert _auth_failure_sample({"reason": "invalid_key"}) - before_invalid_key == 1.0
    assert _auth_failure_sample({"reason": "invalid_format"}) == before_invalid_format


def test_a_naive_key_timestamp_reads_back_as_utc() -> None:
    naive = datetime(2026, 11, 17, 12, 0)  # noqa: DTZ001
    key_info = KeyInfo.from_model(_key_with_timestamps(created_at=naive, last_used_at=naive, expires_at=naive))

    assert key_info.created_at == "2026-11-17T12:00:00+00:00"
    assert key_info.last_used_at == "2026-11-17T12:00:00+00:00"
    assert key_info.expires_at == "2026-11-17T12:00:00+00:00"


def test_an_aware_key_timestamp_keeps_its_instant() -> None:
    aware = datetime(2026, 11, 17, 4, 0, tzinfo=timezone(timedelta(hours=-8)))
    key_info = KeyInfo.from_model(_key_with_timestamps(expires_at=aware))

    assert key_info.expires_at is not None
    assert datetime.fromisoformat(key_info.expires_at) == datetime(2026, 11, 17, 12, 0, tzinfo=UTC)


def test_unset_key_timestamps_stay_null() -> None:
    key_info = KeyInfo.from_model(_key_with_timestamps())

    assert key_info.last_used_at is None
    assert key_info.expires_at is None


def test_a_key_holding_the_scope_passes() -> None:
    _require_route_scope(_request(_route(**key_scope(KeyScope.FILES_READ))), _scoped_key(KeyScope.FILES_READ))


def test_a_key_lacking_the_scope_is_refused_with_its_name() -> None:
    with pytest.raises(HTTPException) as refused:
        _require_route_scope(_request(_route(**key_scope(KeyScope.FILES_WRITE))), _scoped_key(KeyScope.FILES_READ))

    assert refused.value.status_code == 403
    assert "'files:write'" in str(refused.value.detail)


def test_a_route_open_to_every_key_passes_any_key() -> None:
    _require_route_scope(_request(_route(**key_scope(None))), _scoped_key(KeyScope.USAGE_READ))


@pytest.mark.parametrize("route", [_route(), _route(requestBody={"required": True})], ids=["bare", "other-extras"])
def test_a_route_declaring_no_scope_refuses_every_key(route: APIRoute) -> None:
    with pytest.raises(HTTPException) as refused:
        _require_route_scope(_request(route), _scoped_key(*KeyScope))

    assert refused.value.status_code == 403
    assert refused.value.detail == "This endpoint does not accept API keys."


@pytest.mark.parametrize("value", ["gateway", "GATEWAY", "Gateway"])
def test_reserved_slugs_are_refused(value: str) -> None:
    assert is_reserved_source(value)


@pytest.mark.parametrize(
    "value",
    [
        "foo:bar",
        "claude_code",
        "gateway-mirror",
        "not-gateway",
        "otel",
    ],
)
def test_free_slugs_are_allowed(value: str) -> None:
    assert not is_reserved_source(value)
