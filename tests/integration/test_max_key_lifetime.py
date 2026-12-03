"""``max_api_key_lifetime_days`` caps the lifetime a minted API key is given.

The cap binds on both key surfaces, create and update: an ask past the cap is clamped
to the key's creation plus the cap, a mint naming no expiry gets one at the cap, and a
clamped write answers with ``Otari-Key-Lifetime-Capped`` so the caller learns its ask
moved. Only an update that lets the key live longer meets the cap, so an edit that sends
the stored expiry back works on any key; one that would clamp on a key the cap has
already outlived is refused with 409. Unset, the default, nothing moves, which the last
tests hold.

The pure arithmetic has its own unit tests (``tests/unit/test_key_lifetime_cap.py``);
these exercise the routes, the header, and the member surface's ``changes`` path.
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
from gateway.core.config import API_ROOT, KEY_LIFETIME_CAPPED_HEADER, GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.api_keys_exceptions import KeyLifetimeCapPassedError
from gateway.models.api_keys import APIKey
from gateway.models.tenancy import DashboardSession, Organization, OrganizationMember, User, Workspace
from gateway.repositories.tenancy import OrganizationRepository, WorkspaceRepository
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME, hash_session_token

from .conftest import build_test_client

_CAP_DAYS = 30
_TOLERANCE = timedelta(minutes=5)


@pytest.fixture
def capped_config(test_config: GatewayConfig) -> GatewayConfig:
    return test_config.model_copy(update={"max_api_key_lifetime_days": _CAP_DAYS})


@pytest.fixture
def capped_client(capped_config: GatewayConfig, clean_database: None) -> Generator[TestClient]:
    yield from build_test_client(capped_config)


def _parse(value: str | None) -> datetime | None:
    return None if value is None else datetime.fromisoformat(value)


def _near(value: datetime | None, expected: datetime) -> bool:
    return value is not None and abs(value - expected) <= _TOLERANCE


def _backdate(
    db_session_factory: Callable[[], Session], key_id: str, days: int, *, clear_expiry: bool = False
) -> datetime:
    """Move a key's creation and expiry back ``days``, as the key stands that long after its mint; return its creation.

    ``clear_expiry`` leaves it with no expiry, as a key minted before the operator set a cap.
    """
    session = db_session_factory()
    try:
        row = session.get(APIKey, key_id)
        assert row is not None
        row.created_at = row.created_at - timedelta(days=days)
        row.expires_at = None if clear_expiry or row.expires_at is None else row.expires_at - timedelta(days=days)
        session.commit()
        return row.created_at
    finally:
        session.close()


# =============================================================================
# Operator surface: POST /keys and PATCH /keys/{id}
# =============================================================================


def test_create_clamps_an_expiry_past_the_cap(capped_client: TestClient, master_key_header: dict[str, str]) -> None:
    asked = datetime.now(UTC) + timedelta(days=365)
    response = capped_client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "far", "expires_at": asked.isoformat()},
        headers=master_key_header,
    )
    assert response.status_code == 200, response.text
    body = response.json()

    assert _near(_parse(body["expires_at"]), datetime.now(UTC) + timedelta(days=_CAP_DAYS))
    header = response.headers.get(KEY_LIFETIME_CAPPED_HEADER)
    assert header is not None
    assert _parse(header) == _parse(body["expires_at"])


def test_create_without_an_expiry_gets_one_at_the_cap(
    capped_client: TestClient, master_key_header: dict[str, str]
) -> None:
    response = capped_client.post(f"{API_ROOT}/keys", json={"key_name": "silent"}, headers=master_key_header)
    assert response.status_code == 200, response.text
    body = response.json()

    assert _near(_parse(body["expires_at"]), datetime.now(UTC) + timedelta(days=_CAP_DAYS))
    assert response.headers.get(KEY_LIFETIME_CAPPED_HEADER) is not None


def test_create_within_the_cap_is_answered_as_asked(
    capped_client: TestClient, master_key_header: dict[str, str]
) -> None:
    asked = datetime.now(UTC) + timedelta(days=10)
    response = capped_client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "near", "expires_at": asked.isoformat()},
        headers=master_key_header,
    )
    assert response.status_code == 200, response.text
    body = response.json()

    assert _parse(body["expires_at"]) == asked
    assert response.headers.get(KEY_LIFETIME_CAPPED_HEADER) is None


def test_update_clamps_an_expiry_past_the_key_creation(
    capped_client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    created = capped_client.post(f"{API_ROOT}/keys", json={"key_name": "to-patch"}, headers=master_key_header).json()
    # Ten days old, so a cap counted from this request would land ten days later.
    created_at = _backdate(db_session_factory, created["id"], days=10)

    response = capped_client.patch(
        f"{API_ROOT}/keys/{created['id']}",
        json={"expires_at": (datetime.now(UTC) + timedelta(days=365)).isoformat()},
        headers=master_key_header,
    )
    assert response.status_code == 200, response.text
    body = response.json()

    # Capped from the key's creation, not from this request.
    assert _near(_parse(body["expires_at"]), created_at + timedelta(days=_CAP_DAYS))
    assert response.headers.get(KEY_LIFETIME_CAPPED_HEADER) is not None


def test_update_without_an_expiry_change_leaves_the_expiry_alone(
    capped_client: TestClient, master_key_header: dict[str, str]
) -> None:
    asked = datetime.now(UTC) + timedelta(days=5)
    created = capped_client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "keep-expiry", "expires_at": asked.isoformat()},
        headers=master_key_header,
    ).json()

    response = capped_client.patch(
        f"{API_ROOT}/keys/{created['id']}",
        json={"key_name": "renamed"},
        headers=master_key_header,
    )
    assert response.status_code == 200, response.text
    body = response.json()

    assert _parse(body["expires_at"]) == asked
    assert response.headers.get(KEY_LIFETIME_CAPPED_HEADER) is None


def test_update_past_an_outlived_cap_is_refused(
    capped_client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    """A renewal on a key older than the cap is refused, and the key keeps the expiry it had."""
    created = capped_client.post(f"{API_ROOT}/keys", json={"key_name": "outlived"}, headers=master_key_header).json()
    _backdate(db_session_factory, created["id"], days=100)
    minted_expiry = _parse(
        capped_client.get(f"{API_ROOT}/keys/{created['id']}", headers=master_key_header).json()["expires_at"]
    )
    assert minted_expiry is not None

    renewed = capped_client.patch(
        f"{API_ROOT}/keys/{created['id']}",
        json={"expires_at": (datetime.now(UTC) + timedelta(days=1)).isoformat()},
        headers=master_key_header,
    )
    assert renewed.status_code == 409, renewed.text
    assert "max_api_key_lifetime_days" in renewed.json()["detail"]
    assert KEY_LIFETIME_CAPPED_HEADER not in renewed.headers

    # Clearing the expiry is also a write of the ceiling, so it is refused the same way.
    cleared = capped_client.patch(
        f"{API_ROOT}/keys/{created['id']}",
        json={"expires_at": None},
        headers=master_key_header,
    )
    assert cleared.status_code == 409, cleared.text

    stored = capped_client.get(f"{API_ROOT}/keys/{created['id']}", headers=master_key_header).json()
    assert _parse(stored["expires_at"]) == minted_expiry


def test_an_edit_that_keeps_or_shortens_the_expiry_works_on_a_key_older_than_the_cap(
    capped_client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    """The dashboard's edit form sends the stored expiry with every save, so a rename must not meet the cap."""
    created = capped_client.post(
        f"{API_ROOT}/keys", json={"key_name": "before-the-cap"}, headers=master_key_header
    ).json()
    _backdate(db_session_factory, created["id"], days=100, clear_expiry=True)

    renamed = capped_client.patch(
        f"{API_ROOT}/keys/{created['id']}",
        json={"key_name": "renamed", "expires_at": None},
        headers=master_key_header,
    )
    assert renamed.status_code == 200, renamed.text
    assert (renamed.json()["key_name"], renamed.json()["expires_at"]) == ("renamed", None)
    assert KEY_LIFETIME_CAPPED_HEADER not in renamed.headers

    sooner = datetime.now(UTC) + timedelta(days=1)
    shortened = capped_client.patch(
        f"{API_ROOT}/keys/{created['id']}",
        json={"expires_at": sooner.isoformat()},
        headers=master_key_header,
    )
    assert shortened.status_code == 200, shortened.text
    assert _parse(shortened.json()["expires_at"]) == sooner
    assert KEY_LIFETIME_CAPPED_HEADER not in shortened.headers


# =============================================================================
# Member surface: POST and PATCH /organizations/me/keys
# =============================================================================


@pytest.fixture
def member_session(db_session_factory: Callable[[], Session]) -> tuple[str, str]:
    """An organization owner's dashboard session token, in a tenant of their own."""
    session = db_session_factory()
    try:
        organization = Organization(name="Capped", slug="capped")
        session.add(organization)
        session.commit()
        session.refresh(organization)
        session.add(Workspace(name="Default", organization_id=organization.id))
        session.commit()

        user = User(email="owner@capped.test", full_name="Owner", active_organization_id=organization.id)
        session.add(user)
        session.commit()
        session.refresh(user)
        session.add(OrganizationMember(organization_id=organization.id, user_id=user.id, role="owner", status="active"))
        token = "otari-sess-capped-owner"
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


def test_a_member_create_is_clamped_and_told(capped_client: TestClient, member_session: tuple[str, str]) -> None:
    token, _ = member_session
    _as_member(capped_client, token)
    try:
        response = capped_client.post(
            f"{API_ROOT}/organizations/me/keys",
            json={"key_name": "member-far", "expires_at": (datetime.now(UTC) + timedelta(days=365)).isoformat()},
        )
        assert response.status_code == 200, response.text
        body = response.json()

        assert _near(_parse(body["expires_at"]), datetime.now(UTC) + timedelta(days=_CAP_DAYS))
        assert response.headers.get(KEY_LIFETIME_CAPPED_HEADER) is not None
    finally:
        capped_client.cookies.clear()


def test_a_member_update_is_clamped_and_told(
    capped_client: TestClient,
    member_session: tuple[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    token, _ = member_session
    _as_member(capped_client, token)
    try:
        created = capped_client.post(
            f"{API_ROOT}/organizations/me/keys",
            json={"key_name": "member-far", "expires_at": (datetime.now(UTC) + timedelta(days=365)).isoformat()},
        ).json()
        key_id: str = created["id"]
        created_at = _backdate(db_session_factory, key_id, days=10)

        response = capped_client.patch(
            f"{API_ROOT}/organizations/me/keys/{key_id}",
            json={"expires_at": (datetime.now(UTC) + timedelta(days=365)).isoformat()},
        )
        assert response.status_code == 200, response.text
        body = response.json()

        assert _near(_parse(body["expires_at"]), created_at + timedelta(days=_CAP_DAYS))
        assert response.headers.get(KEY_LIFETIME_CAPPED_HEADER) is not None
    finally:
        capped_client.cookies.clear()


def test_a_member_update_past_an_outlived_cap_is_refused(
    capped_client: TestClient,
    member_session: tuple[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    """The member surface's ``changes`` path refuses the same write the operator surface does."""
    token, _ = member_session
    _as_member(capped_client, token)
    try:
        created = capped_client.post(
            f"{API_ROOT}/organizations/me/keys",
            json={"key_name": "member-outlived"},
        ).json()
        _backdate(db_session_factory, created["id"], days=100)

        response = capped_client.patch(
            f"{API_ROOT}/organizations/me/keys/{created['id']}",
            json={"expires_at": (datetime.now(UTC) + timedelta(days=1)).isoformat()},
        )
        assert response.status_code == 409, response.text
        assert KEY_LIFETIME_CAPPED_HEADER not in response.headers
    finally:
        capped_client.cookies.clear()


def test_a_member_can_rename_a_key_the_cap_has_expired(
    capped_client: TestClient,
    member_session: tuple[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    """The member surface's ``changes`` path lets an edit that sends the stored expiry back through."""
    token, _ = member_session
    _as_member(capped_client, token)
    try:
        created = capped_client.post(f"{API_ROOT}/organizations/me/keys", json={"key_name": "member-old"}).json()
        _backdate(db_session_factory, created["id"], days=100)
        stored = capped_client.get(f"{API_ROOT}/organizations/me/keys").json()
        expires_at = next(key["expires_at"] for key in stored if key["id"] == created["id"])

        response = capped_client.patch(
            f"{API_ROOT}/organizations/me/keys/{created['id']}",
            json={"key_name": "member-renamed", "expires_at": expires_at},
        )
        assert response.status_code == 200, response.text
        assert response.json()["key_name"] == "member-renamed"
        assert _parse(response.json()["expires_at"]) == _parse(expires_at)
        assert KEY_LIFETIME_CAPPED_HEADER not in response.headers
    finally:
        capped_client.cookies.clear()


# =============================================================================
# Unset, the default, is no cap
# =============================================================================


def test_no_cap_keeps_a_mint_as_asked(client: TestClient, master_key_header: dict[str, str]) -> None:
    asked = datetime.now(UTC) + timedelta(days=3650)
    response = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "unbounded-expiry", "expires_at": asked.isoformat()},
        headers=master_key_header,
    )
    assert response.status_code == 200, response.text
    body = response.json()

    assert _parse(body["expires_at"]) == asked
    assert response.headers.get(KEY_LIFETIME_CAPPED_HEADER) is None

    silent = client.post(f"{API_ROOT}/keys", json={"key_name": "unbounded"}, headers=master_key_header)
    assert silent.status_code == 200, silent.text
    assert silent.json()["expires_at"] is None
    assert silent.headers.get(KEY_LIFETIME_CAPPED_HEADER) is None


def test_the_cap_appears_on_the_settings_view(capped_client: TestClient, master_key_header: dict[str, str]) -> None:
    """The deployment's own Settings view carries the value, so an operator can read it back."""
    response = capped_client.get(f"{API_ROOT}/settings", headers=master_key_header)
    assert response.status_code == 200, response.text
    entries: list[dict[str, Any]] = response.json()["config"]
    cap_entries = [entry for entry in entries if entry["key"] == "max_api_key_lifetime_days"]
    assert len(cap_entries) == 1
    assert cap_entries[0]["value"] == _CAP_DAYS


# =============================================================================
# The member surface decides on the row it holds locked
# =============================================================================


@pytest.mark.asyncio
async def test_a_member_update_is_capped_against_the_expiry_the_locked_row_holds(async_db: AsyncSession) -> None:
    """An operator's shortening committed after the member's form loaded is what the cap is measured against."""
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
    config = GatewayConfig(max_api_key_lifetime_days=_CAP_DAYS)
    with pytest.raises(KeyLifetimeCapPassedError):
        await service.update_owned(config, key, {"expires_at": far, "key_name": "renamed"}, owner_id="nobody")
