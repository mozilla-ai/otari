"""What may be added to an account that already signs in some way.

An account has one kind of credential, fixed when the account is made, so a password added to an
account a provider signs in is a second way in. The provider side of that rule refuses a sign-in
that would reach an account holding a password (``tests/unit/test_provider_sign_in_refusal.py``);
this is the same rule at the password door, where the second kind would be the password.

The claim an account with no way in makes is not that case and is not refused: first boot leaves
the deployment operator holding neither a password nor a provider, and claiming the deployment is
how that account gets its first credential.

Unit rather than integration: route and service behavior that runs unchanged on the SQLite file
each test stands up. What a lock orders between two concurrent writers is in
``tests/integration/test_tenancy_races.py``, because ``SELECT ... FOR UPDATE`` compiles away here.
"""

import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlmodel import col

from gateway.core.config import API_ROOT, GatewayConfig
from gateway.main import create_app
from gateway.models.tenancy import DashboardSession, User
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME, hash_session_token
from gateway.services.password_service import hash_password, verify_password

MASTER_KEY = "sk-test-master"  # pragma: allowlist secret
OPERATOR_EMAIL = "operator@example.com"
OPERATOR_PASSWORD = "operator-password"  # pragma: allowlist secret
MEMBER_ADDRESS = "ada@example.com"
HELD_PASSWORD = "the-password-it-holds"  # pragma: allowlist secret
NEW_PASSWORD = "a-chosen-password"  # pragma: allowlist secret
CLAIMED_ADDRESS = "ada@another-company.test"
SESSION_TOKEN = "test-session-token"  # pragma: allowlist secret
CONNECTION_PROVIDER = "oidc:https://idp.another-company.test"


def _db_path(tmp_path: Path) -> str:
    return f"sqlite:///{tmp_path / 'adding-a-credential.db'}"


def _client(tmp_path: Path) -> TestClient:
    config = GatewayConfig(
        database_url=_db_path(tmp_path),
        master_key=MASTER_KEY,
        require_pricing=False,
    )
    return TestClient(create_app(config))


def _claim_the_deployment(client: TestClient) -> None:
    """Claim the deployment, so the accounts the tests build are not first boot."""
    response = client.put(
        f"{API_ROOT}/auth/password",
        json={"email": OPERATOR_EMAIL, "new_password": OPERATOR_PASSWORD},
        headers={"Otari-Key": MASTER_KEY},
    )
    assert response.status_code == 200, response.text


def _signed_in_account(
    tmp_path: Path,
    *,
    email: str | None,
    provider: str | None,
    password: str | None = None,
) -> uuid.UUID:
    """An active account carrying one set of credentials, holding a session.

    Built directly rather than through a sign-in, because what is under test is what the password
    route does with such an account, not how one comes to exist.
    """
    engine = create_engine(_db_path(tmp_path))
    now = datetime.now(UTC)
    with sessionmaker(bind=engine)() as session:
        account = User(
            email=email,
            full_name="Ada Lovelace",
            hashed_password=hash_password(password) if password is not None else None,
            is_active=True,
            oauth_provider=provider,
            email_verified_at=now if email is not None else None,
            email_proven_at=now if email is not None else None,
        )
        session.add(account)
        session.flush()
        session.add(
            DashboardSession(
                token_hash=hash_session_token(SESSION_TOKEN),
                user_id=account.id,
                expires_at=now + timedelta(hours=1),
            )
        )
        session.commit()
        return account.id


def _account(tmp_path: Path, account_id: uuid.UUID) -> User:
    engine = create_engine(_db_path(tmp_path))
    with sessionmaker(bind=engine)() as session:
        account = session.execute(select(User).where(col(User.id) == account_id)).scalars().one()
        session.expunge(account)
        return account


def test_an_account_a_provider_signs_in_is_refused_a_password(tmp_path: Path) -> None:
    """The provider is its way in, so a password would be a second one.

    Refused at the door rather than cleaned up afterwards, because an account that has gained both
    is already reachable two ways and nothing tells its owner which one decides.
    """
    with _client(tmp_path) as client:
        _claim_the_deployment(client)
        account_id = _signed_in_account(tmp_path, email=MEMBER_ADDRESS, provider="google")
        client.cookies.set(SESSION_COOKIE_NAME, SESSION_TOKEN)

        response = client.put(f"{API_ROOT}/auth/password", json={"new_password": NEW_PASSWORD})

    assert response.status_code == 409, response.text
    assert "Google" in response.json()["detail"]
    # A passkey rides on a password account, so the refusal must not claim that every way of
    # signing in is its own account.
    assert "own account" not in response.json()["detail"]
    assert _account(tmp_path, account_id).hashed_password is None


def test_an_account_an_organization_connection_made_is_refused_a_password_and_an_address(
    tmp_path: Path,
) -> None:
    """A connection's account holds no address, so the request that adds a password also claims one.

    The refusal is asked before the address is claimed, so a refused call leaves the account as it
    was. Without it, such an account could sign in with a password and so get past the enforcement
    that sends its organization's members through the connection.
    """
    with _client(tmp_path) as client:
        _claim_the_deployment(client)
        account_id = _signed_in_account(tmp_path, email=None, provider=CONNECTION_PROVIDER)
        client.cookies.set(SESSION_COOKIE_NAME, SESSION_TOKEN)

        response = client.put(
            f"{API_ROOT}/auth/password",
            json={"email": CLAIMED_ADDRESS, "new_password": NEW_PASSWORD},
        )

    assert response.status_code == 409, response.text
    account = _account(tmp_path, account_id)
    assert account.hashed_password is None
    assert account.email is None


def test_an_account_naming_no_provider_still_gets_its_first_password(tmp_path: Path) -> None:
    """The rule reads the provider, not the absence of a password, so a claim is not refused.

    An operator adopted from an existing tenancy arrives holding an address and no credential, and
    this is the call that gives it one.
    """
    with _client(tmp_path) as client:
        _claim_the_deployment(client)
        account_id = _signed_in_account(tmp_path, email=MEMBER_ADDRESS, provider=None)
        client.cookies.set(SESSION_COOKIE_NAME, SESSION_TOKEN)

        response = client.put(f"{API_ROOT}/auth/password", json={"new_password": NEW_PASSWORD})

    assert response.status_code == 200, response.text
    account = _account(tmp_path, account_id)
    assert account.hashed_password is not None
    # The address was proved before this call. A first password establishes nothing about an
    # address, so it must leave an established proof alone.
    assert account.email_proven_at is not None


def test_the_published_identity_reports_the_fact_the_refusal_reads(tmp_path: Path) -> None:
    """The dashboard builds its password form from the same facts the route branches on.

    Published so the form is not a guess: it offers no password where a provider is the way in,
    and still offers the change where the account holds one.
    """
    with _client(tmp_path) as client:
        _claim_the_deployment(client)
        _signed_in_account(tmp_path, email=MEMBER_ADDRESS, provider="google")
        client.cookies.set(SESSION_COOKIE_NAME, SESSION_TOKEN)

        profile = client.get(f"{API_ROOT}/auth/profile").json()

    assert profile["signs_in_with_a_provider"] is True
    assert profile["has_password"] is False


def test_the_published_identity_reports_no_provider_for_an_account_that_names_none(
    tmp_path: Path,
) -> None:
    """The other side of the flag, so a false reading is not what every account answers."""
    with _client(tmp_path) as client:
        _claim_the_deployment(client)
        _signed_in_account(tmp_path, email=MEMBER_ADDRESS, provider=None)
        client.cookies.set(SESSION_COOKIE_NAME, SESSION_TOKEN)

        profile = client.get(f"{API_ROOT}/auth/profile").json()

    assert profile["signs_in_with_a_provider"] is False


def test_an_account_holding_both_can_still_change_the_password_it_holds(tmp_path: Path) -> None:
    """The rule governs what may be added, not what an account may hold.

    A password already on an account naming a provider is a way in, so refusing the change as well
    would take away the one credential such an account can use.
    """
    with _client(tmp_path) as client:
        _claim_the_deployment(client)
        account_id = _signed_in_account(tmp_path, email=MEMBER_ADDRESS, provider="google", password=HELD_PASSWORD)
        client.cookies.set(SESSION_COOKIE_NAME, SESSION_TOKEN)

        response = client.put(
            f"{API_ROOT}/auth/password",
            json={"current_password": HELD_PASSWORD, "new_password": NEW_PASSWORD},
        )

    assert response.status_code == 200, response.text
    changed = _account(tmp_path, account_id).hashed_password or ""
    assert verify_password(NEW_PASSWORD, changed)
    assert not verify_password(HELD_PASSWORD, changed)
