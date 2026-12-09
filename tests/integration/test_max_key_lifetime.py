"""``max_api_key_lifetime_days`` limits the expiry an API key may be given.

The limit binds on both key surfaces, create and update. A new key needs an expiry no
later than its creation plus the limit. An update may move a key's expiry up to that, or
only earlier where the key already expires later, and an expiry cannot be cleared. A key
with no expiry may keep none, or be given one at most the limit from now. Anything else
is refused with 400 and changes nothing, and an edit that sends the stored expiry back
works on any key. Unset, the default, is no limit, which the last tests hold. Members
read the limit on their organization context.

The rule itself has its own unit tests (``tests/unit/test_key_lifetime_cap.py``); these
exercise the routes and the member surface's ``changes`` path.
"""

from collections.abc import Callable, Generator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from gateway.api.deps import get_api_key_service
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.api_keys_exceptions import KeyExpiryPastLimitError
from gateway.models.api_keys import APIKey
from gateway.models.tenancy import DashboardSession, Organization, OrganizationMember, User, Workspace
from gateway.repositories.tenancy import OrganizationRepository, WorkspaceRepository
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME, hash_session_token

from .conftest import build_test_client

_LIMIT_DAYS = 30


@pytest.fixture
def limited_config(test_config: GatewayConfig) -> GatewayConfig:
    return test_config.model_copy(update={"max_api_key_lifetime_days": _LIMIT_DAYS})


@pytest.fixture
def limited_client(limited_config: GatewayConfig, clean_database: None) -> Generator[TestClient]:
    yield from build_test_client(limited_config)


def _parse(value: str | None) -> datetime | None:
    return None if value is None else datetime.fromisoformat(value)


def _in_days(days: float) -> str:
    return (datetime.now(UTC) + timedelta(days=days)).isoformat()


def _backdate(
    db_session_factory: Callable[[], Session], key_id: str, days: int, *, expires_at: datetime | None = None
) -> datetime:
    """Move a key's creation back ``days`` and give it ``expires_at``; return its creation."""
    session = db_session_factory()
    try:
        row = session.get(APIKey, key_id)
        assert row is not None
        row.created_at = row.created_at - timedelta(days=days)
        row.expires_at = expires_at
        session.commit()
        return row.created_at
    finally:
        session.close()


def _refused(response: Any) -> None:
    assert response.status_code == 400, response.text
    assert "max_api_key_lifetime_days" in response.json()["detail"]
    assert "no later than" in response.json()["detail"]


# =============================================================================
# Operator surface: POST /keys and PATCH /keys/{id}
# =============================================================================


def test_create_past_the_limit_or_without_an_expiry_is_refused(
    limited_client: TestClient, master_key_header: dict[str, str]
) -> None:
    for body in ({"key_name": "far", "expires_at": _in_days(365)}, {"key_name": "never"}):
        _refused(limited_client.post(f"{API_ROOT}/keys", json=body, headers=master_key_header))
    listed = limited_client.get(f"{API_ROOT}/keys", headers=master_key_header).json()
    assert not {"far", "never"} & {key["key_name"] for key in listed}


def test_create_within_the_limit_is_stored_as_sent(
    limited_client: TestClient, master_key_header: dict[str, str]
) -> None:
    asked = datetime.now(UTC) + timedelta(days=10)
    response = limited_client.post(
        f"{API_ROOT}/keys", json={"key_name": "near", "expires_at": asked.isoformat()}, headers=master_key_header
    )
    assert response.status_code == 200, response.text
    assert _parse(response.json()["expires_at"]) == asked


def test_update_moves_an_expiry_up_to_the_limit_from_the_key_creation(
    limited_client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    created = limited_client.post(
        f"{API_ROOT}/keys", json={"key_name": "to-patch", "expires_at": _in_days(5)}, headers=master_key_header
    ).json()
    # Ten days old, so its limit is twenty days away.
    created_at = _backdate(db_session_factory, created["id"], days=10, expires_at=datetime.now(UTC))
    limit = created_at + timedelta(days=_LIMIT_DAYS)

    for asked in (_in_days(25), None):
        _refused(
            limited_client.patch(
                f"{API_ROOT}/keys/{created['id']}", json={"expires_at": asked}, headers=master_key_header
            )
        )
    within = (limit - timedelta(minutes=1)).isoformat()
    moved = limited_client.patch(
        f"{API_ROOT}/keys/{created['id']}", json={"expires_at": within}, headers=master_key_header
    )
    assert moved.status_code == 200, moved.text
    assert _parse(moved.json()["expires_at"]) == _parse(within)


def test_update_without_an_expiry_change_leaves_the_expiry_alone(
    limited_client: TestClient, master_key_header: dict[str, str]
) -> None:
    asked = datetime.now(UTC) + timedelta(days=5)
    created = limited_client.post(
        f"{API_ROOT}/keys", json={"key_name": "keep-expiry", "expires_at": asked.isoformat()}, headers=master_key_header
    ).json()

    response = limited_client.patch(
        f"{API_ROOT}/keys/{created['id']}", json={"key_name": "renamed"}, headers=master_key_header
    )
    assert response.status_code == 200, response.text
    assert _parse(response.json()["expires_at"]) == asked


def test_a_key_expiring_past_its_limit_may_only_move_its_expiry_earlier(
    limited_client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    """A key made before the limit keeps the expiry it had, and an edit sending it back works."""
    created = limited_client.post(
        f"{API_ROOT}/keys", json={"key_name": "before-the-limit", "expires_at": _in_days(5)}, headers=master_key_header
    ).json()
    held = datetime.now(UTC) + timedelta(days=200)
    _backdate(db_session_factory, created["id"], days=100, expires_at=held)
    stored = limited_client.get(f"{API_ROOT}/keys/{created['id']}", headers=master_key_header).json()["expires_at"]

    renamed = limited_client.patch(
        f"{API_ROOT}/keys/{created['id']}",
        json={"key_name": "renamed", "expires_at": stored},
        headers=master_key_header,
    )
    assert renamed.status_code == 200, renamed.text
    assert _parse(renamed.json()["expires_at"]) == held

    for asked in ((held + timedelta(minutes=1)).isoformat(), None):
        response = limited_client.patch(
            f"{API_ROOT}/keys/{created['id']}", json={"expires_at": asked}, headers=master_key_header
        )
        _refused(response)
        assert "can only move earlier" in response.json()["detail"]

    sooner = held - timedelta(days=100)
    shortened = limited_client.patch(
        f"{API_ROOT}/keys/{created['id']}", json={"expires_at": sooner.isoformat()}, headers=master_key_header
    )
    assert shortened.status_code == 200, shortened.text
    assert _parse(shortened.json()["expires_at"]) == sooner


def test_a_key_with_no_expiry_keeps_none_or_is_given_one_up_to_the_limit_from_now(
    limited_client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    created = limited_client.post(
        f"{API_ROOT}/keys", json={"key_name": "never-expires", "expires_at": _in_days(5)}, headers=master_key_header
    ).json()
    _backdate(db_session_factory, created["id"], days=100)

    renamed = limited_client.patch(
        f"{API_ROOT}/keys/{created['id']}",
        json={"key_name": "renamed", "expires_at": None},
        headers=master_key_header,
    )
    assert renamed.status_code == 200, renamed.text
    assert renamed.json()["expires_at"] is None

    # A hundred days old, so its creation plus the limit is past; the limit counts from now.
    _refused(
        limited_client.patch(
            f"{API_ROOT}/keys/{created['id']}", json={"expires_at": _in_days(31)}, headers=master_key_header
        )
    )
    given = datetime.now(UTC) + timedelta(days=29)
    dated = limited_client.patch(
        f"{API_ROOT}/keys/{created['id']}", json={"expires_at": given.isoformat()}, headers=master_key_header
    )
    assert dated.status_code == 200, dated.text
    assert _parse(dated.json()["expires_at"]) == given

    _refused(
        limited_client.patch(
            f"{API_ROOT}/keys/{created['id']}",
            json={"expires_at": (given + timedelta(days=1)).isoformat()},
            headers=master_key_header,
        )
    )


# =============================================================================
# Member surface: POST and PATCH /organizations/me/keys
# =============================================================================


@pytest.fixture
def member_session(db_session_factory: Callable[[], Session]) -> tuple[str, str]:
    """An organization owner's dashboard session token, in a tenant of their own."""
    session = db_session_factory()
    try:
        organization = Organization(name="Limited", slug="limited")
        session.add(organization)
        session.commit()
        session.refresh(organization)
        session.add(Workspace(name="Default", organization_id=organization.id))
        session.commit()

        user = User(email="owner@limited.test", full_name="Owner", active_organization_id=organization.id)
        session.add(user)
        session.commit()
        session.refresh(user)
        session.add(OrganizationMember(organization_id=organization.id, user_id=user.id, role="owner", status="active"))
        token = "otari-sess-limited-owner"
        session.add(
            DashboardSession(
                token_hash=hash_session_token(token),
                user_id=user.id,
                created_at=datetime.now(UTC),
                expires_at=datetime.now(UTC) + timedelta(hours=12),
            )
        )
        session.commit()
        return token, str(user.id)
    finally:
        session.close()


def _as_member(client: TestClient, token: str) -> None:
    client.cookies.clear()
    client.cookies.set(SESSION_COOKIE_NAME, token)


def test_a_member_create_past_the_limit_is_refused(limited_client: TestClient, member_session: tuple[str, str]) -> None:
    token, _ = member_session
    _as_member(limited_client, token)
    try:
        for body in ({"key_name": "member-far", "expires_at": _in_days(365)}, {"key_name": "member-never"}):
            _refused(limited_client.post(f"{API_ROOT}/organizations/me/keys", json=body))
        near = limited_client.post(
            f"{API_ROOT}/organizations/me/keys", json={"key_name": "member-near", "expires_at": _in_days(10)}
        )
        assert near.status_code == 200, near.text
    finally:
        limited_client.cookies.clear()


def test_a_member_update_past_the_limit_is_refused(
    limited_client: TestClient,
    member_session: tuple[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    """The member surface's ``changes`` path refuses the same write the operator surface does."""
    token, _ = member_session
    _as_member(limited_client, token)
    try:
        created = limited_client.post(
            f"{API_ROOT}/organizations/me/keys", json={"key_name": "member-key", "expires_at": _in_days(5)}
        ).json()
        _refused(
            limited_client.patch(f"{API_ROOT}/organizations/me/keys/{created['id']}", json={"expires_at": _in_days(31)})
        )
        stored = limited_client.get(f"{API_ROOT}/organizations/me/keys").json()
        assert next(key["expires_at"] for key in stored if key["id"] == created["id"]) == created["expires_at"]
    finally:
        limited_client.cookies.clear()


def test_a_member_can_rename_a_key_past_its_limit(
    limited_client: TestClient,
    member_session: tuple[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    """The member surface's ``changes`` path lets an edit that sends the stored expiry back through."""
    token, _ = member_session
    _as_member(limited_client, token)
    try:
        created = limited_client.post(
            f"{API_ROOT}/organizations/me/keys", json={"key_name": "member-old", "expires_at": _in_days(5)}
        ).json()
        _backdate(db_session_factory, created["id"], days=100, expires_at=datetime.now(UTC) + timedelta(days=5))
        stored = limited_client.get(f"{API_ROOT}/organizations/me/keys").json()
        expires_at = next(key["expires_at"] for key in stored if key["id"] == created["id"])

        response = limited_client.patch(
            f"{API_ROOT}/organizations/me/keys/{created['id']}",
            json={"key_name": "member-renamed", "expires_at": expires_at},
        )
        assert response.status_code == 200, response.text
        assert response.json()["key_name"] == "member-renamed"
        assert _parse(response.json()["expires_at"]) == _parse(expires_at)
    finally:
        limited_client.cookies.clear()


def test_a_member_reads_the_limit_on_their_organization_context(
    limited_client: TestClient, member_session: tuple[str, str]
) -> None:
    token, _ = member_session
    _as_member(limited_client, token)
    try:
        response = limited_client.get(f"{API_ROOT}/organizations/me")
        assert response.status_code == 200, response.text
        assert response.json()["max_api_key_lifetime_days"] == _LIMIT_DAYS
    finally:
        limited_client.cookies.clear()


# =============================================================================
# Unset, the default, is no limit
# =============================================================================


def test_no_limit_keeps_a_mint_as_asked(client: TestClient, master_key_header: dict[str, str]) -> None:
    asked = datetime.now(UTC) + timedelta(days=3650)
    response = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "unbounded-expiry", "expires_at": asked.isoformat()},
        headers=master_key_header,
    )
    assert response.status_code == 200, response.text
    assert _parse(response.json()["expires_at"]) == asked

    silent = client.post(f"{API_ROOT}/keys", json={"key_name": "unbounded"}, headers=master_key_header)
    assert silent.status_code == 200, silent.text
    assert silent.json()["expires_at"] is None

    cleared = client.patch(
        f"{API_ROOT}/keys/{response.json()['id']}", json={"expires_at": None}, headers=master_key_header
    )
    assert cleared.status_code == 200, cleared.text
    assert cleared.json()["expires_at"] is None


def test_the_limit_appears_on_the_settings_view(limited_client: TestClient, master_key_header: dict[str, str]) -> None:
    """The deployment's own Settings view carries the value, so an operator can read it back."""
    response = limited_client.get(f"{API_ROOT}/settings", headers=master_key_header)
    assert response.status_code == 200, response.text
    entries: list[dict[str, Any]] = response.json()["config"]
    limit_entries = [entry for entry in entries if entry["key"] == "max_api_key_lifetime_days"]
    assert len(limit_entries) == 1
    assert limit_entries[0]["value"] == _LIMIT_DAYS


# =============================================================================
# The member surface decides on the row it holds locked
# =============================================================================


@pytest.mark.asyncio
async def test_a_member_update_is_checked_against_the_expiry_the_locked_row_holds(async_db: AsyncSession) -> None:
    """An operator's shortening committed after the member's form loaded is what the limit is measured against."""
    organization = await OrganizationRepository(async_db).create_organization(
        name="Locked", slug="locked", created_by_user_id=None
    )
    workspace = await WorkspaceRepository(async_db).create_workspace(
        name="Default", organization_id=organization.id, created_by_user_id=None
    )
    created_at = datetime.now(UTC) - timedelta(days=200)
    far = datetime.now(UTC) + timedelta(days=1000)
    key = APIKey(
        id="sk-locked", key_hash="hash-locked", workspace_id=workspace.id, created_at=created_at, expires_at=far
    )
    async_db.add(key)
    await async_db.commit()
    # The operator shortens it to next week; the member's copy still holds the far expiry.
    await async_db.execute(
        update(APIKey)
        .where(APIKey.id == key.id)
        .values(expires_at=datetime.now(UTC) + timedelta(days=7))
        .execution_options(synchronize_session=False)
    )
    await async_db.commit()
    assert key.expires_at == far

    service = get_api_key_service(UnitOfWork(async_db))
    config = GatewayConfig(max_api_key_lifetime_days=_LIMIT_DAYS)
    with pytest.raises(KeyExpiryPastLimitError):
        await service.update_owned(config, key, {"expires_at": far, "key_name": "renamed"}, owner_id="nobody")
