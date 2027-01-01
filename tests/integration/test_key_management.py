from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.orm import Session

from conftest import seed_workspace_id
from gateway.auth.models import API_KEY_PREFIX, hash_key
from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.models.api_keys import APIKey
from gateway.models.usage import UsageLog
from gateway.models.users import User

from .conftest import MODEL_NAME, drain_last_used_bumps


def test_raw_otari_key_header_authenticates(client: TestClient, master_key_header: dict[str, str]) -> None:
    """A raw token on Otari-Key (no Bearer prefix) authenticates end-to-end.

    This is the exact shape the dashboard's copy-paste curl snippet emits.
    """
    created = client.post(f"{API_ROOT}/keys", json={"key_name": "raw-header"}, headers=master_key_header)
    assert created.status_code == 200
    secret = created.json()["key"]

    # No "Bearer " prefix, unlike master_key_header.
    resp = client.get(f"{API_ROOT}/models", headers={API_KEY_HEADER: secret})
    assert resp.status_code == 200, resp.text

    # The Bearer form still works too (back-compat).
    resp_bearer = client.get(f"{API_ROOT}/models", headers={API_KEY_HEADER: f"Bearer {secret}"})
    assert resp_bearer.status_code == 200, resp_bearer.text


def test_create_api_key(client: TestClient, master_key_header: dict[str, str]) -> None:
    """Test creating an API key."""
    response = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "test-key"},
        headers=master_key_header,
    )

    assert response.status_code == 200
    data = response.json()

    assert "id" in data
    assert "key" in data
    assert data["key"].startswith(API_KEY_PREFIX)
    # The prefix and suffix are the leading and trailing slices of the plaintext,
    # echoed for the show-once reveal so the list can later fingerprint the key
    # without the full secret.
    assert data["key_prefix"] == data["key"][:10]
    assert data["key_suffix"] == data["key"][-4:]
    assert data["key_name"] == "test-key"
    assert data["is_active"] is True
    assert "created_at" in data


def test_create_api_key_with_expiration(client: TestClient, master_key_header: dict[str, str]) -> None:
    """Test creating an API key with expiration."""
    expires_at = (datetime.now(UTC) + timedelta(days=30)).isoformat()

    response = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "expiring-key", "expires_at": expires_at},
        headers=master_key_header,
    )

    assert response.status_code == 200
    data = response.json()

    assert data["expires_at"] is not None


def test_create_api_key_with_metadata(client: TestClient, master_key_header: dict[str, str]) -> None:
    """Test creating an API key with metadata."""
    metadata = {"team": "engineering", "environment": "production"}

    response = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "metadata-key", "metadata": metadata},
        headers=master_key_header,
    )

    assert response.status_code == 200
    data = response.json()

    assert data["metadata"] == metadata


def test_create_api_key_without_master_key_fails(client: TestClient) -> None:
    """Test that creating key without master key fails."""
    response = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "test-key"},
    )

    assert response.status_code in [401, 422]


def test_a_service_key_with_live_end_users_cannot_become_a_plain_one(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    """A plain key names no end user, so demoting one whose owner has a live end user would bill that end user's
    requests to the owner while a credential that names none still reaches them.

    Deleting the end user is what makes the key demotable again, and a service key that made none is demotable from
    the start, which keeps the refusal from being a rule about keys in general.
    """
    created = client.post(
        f"{API_ROOT}/keys", json={"key_name": "service", "is_service_key": True}, headers=master_key_header
    )
    assert created.status_code == 200, created.text
    key = created.json()

    demoted = client.patch(f"{API_ROOT}/keys/{key['id']}", json={"is_service_key": False}, headers=master_key_header)
    assert demoted.status_code == 200, demoted.text
    assert demoted.json()["is_service_key"] is False

    with_owner = client.post(
        f"{API_ROOT}/keys", json={"user_id": "eu_owner", "is_service_key": True}, headers=master_key_header
    )
    assert with_owner.status_code == 200, with_owner.text
    owned = with_owner.json()
    session = db_session_factory()
    try:
        session.add(User(user_id="eu_customer", parent_user_id="eu_owner", external_id="customer"))
        session.commit()
    finally:
        session.close()

    refused = client.patch(f"{API_ROOT}/keys/{owned['id']}", json={"is_service_key": False}, headers=master_key_header)
    assert refused.status_code == 400, refused.text
    assert "end users" in refused.json()["detail"]
    assert client.get(f"{API_ROOT}/keys/{owned['id']}", headers=master_key_header).json()["is_service_key"] is True

    session = db_session_factory()
    try:
        session.execute(update(User).where(User.user_id == "eu_customer").values(deleted_at=datetime.now(UTC)))
        session.commit()
    finally:
        session.close()

    after_delete = client.patch(
        f"{API_ROOT}/keys/{owned['id']}", json={"is_service_key": False}, headers=master_key_header
    )
    assert after_delete.status_code == 200, after_delete.text
    assert after_delete.json()["is_service_key"] is False


def test_a_refused_demotion_writes_none_of_the_update_and_an_allowed_one_writes_all_of_it(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    created = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "service", "user_id": "eu_owner_both", "is_service_key": True},
        headers=master_key_header,
    )
    assert created.status_code == 200, created.text
    key_id = created.json()["id"]
    session = db_session_factory()
    try:
        session.add(User(user_id="eu_customer_both", parent_user_id="eu_owner_both", external_id="customer"))
        session.commit()
    finally:
        session.close()
    update_with_demotion = {
        "is_service_key": False,
        "key_name": "plain",
        "metadata": {"team": "search"},
        "exclude_from_budget": True,
    }

    refused = client.patch(f"{API_ROOT}/keys/{key_id}", json=update_with_demotion, headers=master_key_header)
    assert refused.status_code == 400, refused.text
    unchanged = client.get(f"{API_ROOT}/keys/{key_id}", headers=master_key_header).json()
    assert unchanged["is_service_key"] is True
    assert unchanged["key_name"] == "service"
    assert unchanged["metadata"] == {}
    assert unchanged["exclude_from_budget"] is False

    session = db_session_factory()
    try:
        session.execute(update(User).where(User.user_id == "eu_customer_both").values(deleted_at=datetime.now(UTC)))
        session.commit()
    finally:
        session.close()

    allowed = client.patch(f"{API_ROOT}/keys/{key_id}", json=update_with_demotion, headers=master_key_header)
    assert allowed.status_code == 200, allowed.text
    saved = client.get(f"{API_ROOT}/keys/{key_id}", headers=master_key_header).json()
    assert saved["is_service_key"] is False
    assert saved["key_name"] == "plain"
    assert saved["metadata"] == {"team": "search"}
    assert saved["exclude_from_budget"] is True


def test_list_api_keys(client: TestClient, master_key_header: dict[str, str], api_key_obj: dict[str, Any]) -> None:
    """Test listing API keys."""
    response = client.get(f"{API_ROOT}/keys", headers=master_key_header)

    assert response.status_code == 200
    data = response.json()

    assert isinstance(data, list)
    assert len(data) > 0
    assert any(key["id"] == api_key_obj["id"] for key in data)


def test_list_api_keys_pagination(client: TestClient, master_key_header: dict[str, str]) -> None:
    """Test API key listing with pagination."""
    for i in range(5):
        client.post(
            f"{API_ROOT}/keys",
            json={"key_name": f"key-{i}"},
            headers=master_key_header,
        )

    response = client.get(f"{API_ROOT}/keys?skip=0&limit=3", headers=master_key_header)
    assert response.status_code == 200
    data = response.json()
    assert len(data) <= 3


def test_pages_of_keys_follow_one_order(client: TestClient, master_key_header: dict[str, str]) -> None:
    """Newest first; the first key is updated last, which moves its row in an unordered read."""
    created = [
        client.post(f"{API_ROOT}/keys", json={"key_name": name}, headers=master_key_header).json()["id"]
        for name in ("b", "d", "a", "c")
    ]
    client.patch(f"{API_ROOT}/keys/{created[0]}", json={"key_name": "renamed"}, headers=master_key_header)

    pages = [
        [key["id"] for key in client.get(f"{API_ROOT}/keys?skip={skip}&limit=2", headers=master_key_header).json()]
        for skip in (0, 2)
    ]

    newest_first = created[::-1]
    assert pages == [newest_first[:2], newest_first[2:]]


def test_get_api_key(client: TestClient, master_key_header: dict[str, str], api_key_obj: dict[str, Any]) -> None:
    """Test getting specific API key details."""
    response = client.get(f"{API_ROOT}/keys/{api_key_obj['id']}", headers=master_key_header)

    assert response.status_code == 200
    data = response.json()

    assert data["id"] == api_key_obj["id"]
    assert data["key_name"] == api_key_obj["key_name"]
    # Both halves of the fingerprint are listed; the full key never is.
    assert "key_prefix" in data
    assert "key_suffix" in data
    assert "key" not in data


def test_get_nonexistent_api_key(client: TestClient, master_key_header: dict[str, str]) -> None:
    """Test getting non-existent API key returns 404."""
    response = client.get(f"{API_ROOT}/keys/nonexistent-id", headers=master_key_header)

    assert response.status_code == 404


def test_update_api_key(client: TestClient, master_key_header: dict[str, str], api_key_obj: dict[str, Any]) -> None:
    """Test updating an API key."""
    response = client.patch(
        f"{API_ROOT}/keys/{api_key_obj['id']}",
        json={"key_name": "updated-key", "is_active": False},
        headers=master_key_header,
    )

    assert response.status_code == 200
    data = response.json()

    assert data["key_name"] == "updated-key"
    assert data["is_active"] is False


def test_update_with_null_clears_the_name_and_the_expiry(
    client: TestClient, master_key_header: dict[str, str], api_key_obj: dict[str, Any]
) -> None:
    """Absent means unchanged, null means clear.

    The dashboard's edit form sends null for a blanked name or expiry
    ("Blank clears the expiry"), which an ``is not None`` guard used to drop
    silently, so both fields follow the tri-state the allow-list already uses.
    """
    expires_at = (datetime.now(UTC) + timedelta(days=30)).isoformat()
    response = client.patch(
        f"{API_ROOT}/keys/{api_key_obj['id']}",
        json={"key_name": "named", "expires_at": expires_at},
        headers=master_key_header,
    )
    assert response.status_code == 200

    # A body naming neither field changes neither.
    response = client.patch(
        f"{API_ROOT}/keys/{api_key_obj['id']}",
        json={"is_active": True},
        headers=master_key_header,
    )
    assert response.status_code == 200
    assert response.json()["key_name"] == "named"
    assert response.json()["expires_at"] is not None

    response = client.patch(
        f"{API_ROOT}/keys/{api_key_obj['id']}",
        json={"key_name": None, "expires_at": None},
        headers=master_key_header,
    )
    assert response.status_code == 200
    data = response.json()
    assert data["key_name"] is None
    assert data["expires_at"] is None


def test_update_api_key_metadata(
    client: TestClient, master_key_header: dict[str, str], api_key_obj: dict[str, Any]
) -> None:
    """Test updating API key metadata."""
    new_metadata = {"updated": True, "version": 2}

    response = client.patch(
        f"{API_ROOT}/keys/{api_key_obj['id']}",
        json={"metadata": new_metadata},
        headers=master_key_header,
    )

    assert response.status_code == 200
    data = response.json()

    assert data["metadata"] == new_metadata


def test_reject_user_mismatch_override_defaults_to_inherit_and_round_trips(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    """The per-key override defaults to inherit (null) and round-trips both ways."""
    created = client.post(f"{API_ROOT}/keys", json={"key_name": "inherits"}, headers=master_key_header)
    assert created.status_code == 200
    assert created.json()["reject_user_mismatch"] is None

    lenient = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "claude-code", "reject_user_mismatch": False},
        headers=master_key_header,
    )
    assert lenient.status_code == 200
    assert lenient.json()["reject_user_mismatch"] is False

    key_id = created.json()["id"]
    pinned = client.patch(
        f"{API_ROOT}/keys/{key_id}",
        json={"reject_user_mismatch": True},
        headers=master_key_header,
    )
    assert pinned.status_code == 200
    assert pinned.json()["reject_user_mismatch"] is True

    # An omitted field leaves the override alone; an explicit null clears it.
    untouched = client.patch(f"{API_ROOT}/keys/{key_id}", json={"key_name": "renamed"}, headers=master_key_header)
    assert untouched.json()["reject_user_mismatch"] is True
    cleared = client.patch(
        f"{API_ROOT}/keys/{key_id}",
        json={"reject_user_mismatch": None},
        headers=master_key_header,
    )
    assert cleared.json()["reject_user_mismatch"] is None

    fetched = client.get(f"{API_ROOT}/keys/{key_id}", headers=master_key_header)
    assert fetched.json()["reject_user_mismatch"] is None


def test_delete_api_key(client: TestClient, master_key_header: dict[str, str]) -> None:
    """Test deleting an API key."""
    create_response = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "delete-me"},
        headers=master_key_header,
    )
    key_id = create_response.json()["id"]

    delete_response = client.delete(f"{API_ROOT}/keys/{key_id}", headers=master_key_header)
    assert delete_response.status_code == 204

    get_response = client.get(f"{API_ROOT}/keys/{key_id}", headers=master_key_header)
    assert get_response.status_code == 404


def test_delete_api_key_with_usage_history_keeps_the_history(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """Usage rows are audit history: deleting their key nulls the reference, not the row."""
    create_response = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "delete-me-with-history"},
        headers=master_key_header,
    )
    key_id = create_response.json()["id"]
    db_session.add(
        UsageLog(
            id="usage-before-key-delete",
            workspace_id=seed_workspace_id(db_session),
            api_key_id=key_id,
            timestamp=datetime.now(UTC),
            model=MODEL_NAME,
            endpoint="/v1/chat/completions",
            status="success",
        )
    )
    db_session.commit()

    delete_response = client.delete(f"{API_ROOT}/keys/{key_id}", headers=master_key_header)
    assert delete_response.status_code == 204, delete_response.text

    db_session.expire_all()
    assert db_session.query(APIKey).filter(APIKey.id == key_id).first() is None
    log = db_session.query(UsageLog).filter(UsageLog.id == "usage-before-key-delete").one()
    assert log.api_key_id is None


def test_delete_nonexistent_api_key(client: TestClient, master_key_header: dict[str, str]) -> None:
    """Test deleting non-existent API key returns 404."""
    response = client.delete(f"{API_ROOT}/keys/nonexistent-id", headers=master_key_header)

    assert response.status_code == 404


def test_rotate_api_key_returns_new_working_key_same_id(client: TestClient, master_key_header: dict[str, str]) -> None:
    """Rotating a key returns a new secret for the same id, and the new key authenticates."""
    create_response = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "rotate-me", "metadata": {"team": "eng"}},
        headers=master_key_header,
    )
    assert create_response.status_code == 200
    original = create_response.json()

    rotate_response = client.post(
        f"{API_ROOT}/keys/{original['id']}/rotate",
        headers=master_key_header,
    )
    assert rotate_response.status_code == 200
    rotated = rotate_response.json()

    assert rotated["id"] == original["id"]
    assert rotated["key"].startswith(API_KEY_PREFIX)
    assert rotated["key"] != original["key"]
    # Regenerate re-fingerprints both halves: they track the new secret, not the old
    # one. A stale suffix here would be worse than an absent one, because the row
    # would display four characters belonging to a key that no longer authenticates.
    assert rotated["key_prefix"] == rotated["key"][:10]
    assert rotated["key_prefix"] != original["key_prefix"]
    assert rotated["key_suffix"] == rotated["key"][-4:]
    assert rotated["key_name"] == original["key_name"]
    assert rotated["user_id"] == original["user_id"]
    assert rotated["metadata"] == {"team": "eng"}
    assert rotated["is_active"] is True

    # The new secret authenticates.
    response = client.get(
        f"{API_ROOT}/models",
        headers={API_KEY_HEADER: f"Bearer {rotated['key']}"},
    )
    assert response.status_code == 200


def test_rotate_api_key_old_secret_stops_working(client: TestClient, master_key_header: dict[str, str]) -> None:
    """After rotation the previous secret no longer authenticates."""
    create_response = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "rotate-invalidate"},
        headers=master_key_header,
    )
    assert create_response.status_code == 200
    original = create_response.json()

    # Old secret works before rotation.
    before = client.get(
        f"{API_ROOT}/models",
        headers={API_KEY_HEADER: f"Bearer {original['key']}"},
    )
    assert before.status_code == 200

    rotate_response = client.post(
        f"{API_ROOT}/keys/{original['id']}/rotate",
        headers=master_key_header,
    )
    assert rotate_response.status_code == 200

    # Old secret is rejected immediately, with no grace window.
    after = client.get(
        f"{API_ROOT}/models",
        headers={API_KEY_HEADER: f"Bearer {original['key']}"},
    )
    assert after.status_code == 401


def test_rotate_api_key_resets_last_used_at(client: TestClient, master_key_header: dict[str, str]) -> None:
    """Rotation clears last_used_at since the new secret has never been used."""
    create_response = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "rotate-last-used"},
        headers=master_key_header,
    )
    api_key = create_response.json()

    # Exercise the key so last_used_at is populated.
    client.get(f"{API_ROOT}/models", headers={API_KEY_HEADER: f"Bearer {api_key['key']}"})
    drain_last_used_bumps(client)
    used_state = client.get(f"{API_ROOT}/keys/{api_key['id']}", headers=master_key_header)
    assert used_state.json()["last_used_at"] is not None

    client.post(f"{API_ROOT}/keys/{api_key['id']}/rotate", headers=master_key_header)

    rotated_state = client.get(f"{API_ROOT}/keys/{api_key['id']}", headers=master_key_header)
    assert rotated_state.json()["last_used_at"] is None


def test_rotate_nonexistent_api_key(client: TestClient, master_key_header: dict[str, str]) -> None:
    """Rotating a non-existent key returns 404."""
    response = client.post(f"{API_ROOT}/keys/nonexistent-id/rotate", headers=master_key_header)

    assert response.status_code == 404


def test_rotate_api_key_without_master_key_fails(client: TestClient, api_key_obj: dict[str, Any]) -> None:
    """Rotation without master key authentication is rejected."""
    response = client.post(f"{API_ROOT}/keys/{api_key_obj['id']}/rotate")

    assert response.status_code in [401, 422]


def test_api_key_last_used_tracking(
    client: TestClient, master_key_header: dict[str, str], test_config: GatewayConfig
) -> None:
    """Test that last_used_at is updated when key is used."""
    create_response = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "usage-tracking"},
        headers=master_key_header,
    )
    api_key = create_response.json()

    get_response = client.get(f"{API_ROOT}/keys/{api_key['id']}", headers=master_key_header)
    initial_last_used = get_response.json()["last_used_at"]

    import time

    time.sleep(0.1)

    client.post(
        f"{API_ROOT}/users",
        json={"user_id": "test-tracking-user"},
        headers=master_key_header,
    )

    _completion_response = client.post(
        f"{API_ROOT}/chat/completions",
        json={
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Hi"}],
            "user": "test-tracking-user",
        },
        headers={API_KEY_HEADER: f"Bearer {api_key['key']}"},
    )

    drain_last_used_bumps(client)
    get_response = client.get(f"{API_ROOT}/keys/{api_key['id']}", headers=master_key_header)
    updated_last_used = get_response.json()["last_used_at"]

    assert updated_last_used is not None
    assert updated_last_used != initial_last_used


def test_api_key_last_used_tracking_throttles_db_writes(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """Requests within the throttle window should not rewrite last_used_at."""
    create_response = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "usage-throttle"},
        headers=master_key_header,
    )
    api_key = create_response.json()

    first_use = datetime(2026, 1, 1, tzinfo=UTC)
    second_use = first_use + timedelta(seconds=60)

    with patch("gateway.api.deps.auth.datetime") as mock_datetime:
        mock_datetime.now.return_value = first_use
        response = client.get(
            f"{API_ROOT}/models",
            headers={API_KEY_HEADER: f"Bearer {api_key['key']}"},
        )
        assert response.status_code == 200

    drain_last_used_bumps(client)
    first_state = client.get(f"{API_ROOT}/keys/{api_key['id']}", headers=master_key_header)
    first_last_used = first_state.json()["last_used_at"]

    with patch("gateway.api.deps.auth.datetime") as mock_datetime:
        mock_datetime.now.return_value = second_use
        response = client.get(
            f"{API_ROOT}/models",
            headers={API_KEY_HEADER: f"Bearer {api_key['key']}"},
        )
        assert response.status_code == 200

    drain_last_used_bumps(client)
    second_state = client.get(f"{API_ROOT}/keys/{api_key['id']}", headers=master_key_header)
    second_last_used = second_state.json()["last_used_at"]

    assert first_last_used is not None
    assert second_last_used == first_last_used


def test_inactive_api_key_rejected(
    client: TestClient, master_key_header: dict[str, str], test_config: GatewayConfig
) -> None:
    """Test that inactive API keys are rejected."""
    create_response = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "inactive-test"},
        headers=master_key_header,
    )
    api_key = create_response.json()

    client.post(
        f"{API_ROOT}/users",
        json={"user_id": "test-inactive-user"},
        headers=master_key_header,
    )

    client.patch(
        f"{API_ROOT}/keys/{api_key['id']}",
        json={"is_active": False},
        headers=master_key_header,
    )

    response = client.post(
        f"{API_ROOT}/chat/completions",
        json={
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Hi"}],
            "user": "test-inactive-user",
        },
        headers={API_KEY_HEADER: f"Bearer {api_key['key']}"},
    )
    assert response.status_code == 401


def test_authorization_header_accepted(client: TestClient, test_config: GatewayConfig) -> None:
    """Test that Authorization header works as fallback for OpenAI client compatibility."""
    # Use Authorization header instead of Otari-Key
    auth_header = {"Authorization": f"Bearer {test_config.master_key}"}

    response = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "auth-header-test"},
        headers=auth_header,
    )

    assert response.status_code == 200
    data = response.json()
    assert data["key_name"] == "auth-header-test"


def test_a_rotation_clears_a_use_recorded_after_it_read_the_key(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    created = client.post(f"{API_ROOT}/keys", json={"key_name": "racing"}, headers=master_key_header).json()

    def use_the_old_secret_then_hash(raw: str) -> str:
        db_session.execute(update(APIKey).where(APIKey.id == created["id"]).values(last_used_at=datetime.now(UTC)))
        db_session.commit()
        return hash_key(raw)

    with patch("gateway.api.routes.keys.hash_key", use_the_old_secret_then_hash):
        rotated = client.post(f"{API_ROOT}/keys/{created['id']}/rotate", headers=master_key_header)

    assert rotated.status_code == 200
    state = client.get(f"{API_ROOT}/keys/{created['id']}", headers=master_key_header)
    assert state.json()["last_used_at"] is None
