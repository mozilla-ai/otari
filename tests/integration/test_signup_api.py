"""Signup and email verification, end to end against PostgreSQL.

The unit suite (``test_signup.py``, ``test_email_verification.py``) covers the
edge cases against SQLite; what is under test here is the same happy path and
the sign-in gate running against the real engine. Throttling is not exercised
here: ``test_invitation_rate_limit.py``'s own docstring explains why the
shared, Postgres-backed ``client``/``test_config`` fixtures cannot pin a low
rate limit (the limiter is built into the app at boot from a session-scoped
config, before a test's own ``monkeypatch`` call runs).
``test_email_verification.py::test_repeated_resend_calls_get_throttled``
covers it instead, against SQLite, the same way ``test_invitation_rate_limit.py``
does for the invitation routes; it exercises the same
``_public_auth.throttle_public_auth`` this module's own signup and
verify-email routes share.
"""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from _mail_support import RecordingTransport, configure_mail, token_in
from _roster_support import SeedMember
from gateway.core.addresses import same_address
from gateway.core.config import API_ROOT, GatewayConfig

PASSWORD = "a-real-password"  # pragma: allowlist secret


def _signed_up_token(client: TestClient, mail: RecordingTransport, *, email: str) -> str:
    response = client.post(f"{API_ROOT}/auth/signup", json={"email": email, "password": PASSWORD})
    assert response.status_code == 200, response.text
    return token_in(mail.last)


def test_signup_then_verify_then_sign_in(
    client: TestClient,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
    recorded_mail: RecordingTransport,
    seed_member: SeedMember,
) -> None:
    configure_mail(monkeypatch, test_config)
    monkeypatch.setattr(test_config, "public_base_url", "https://otari.example.com")

    seed_member(email="ada@example.com")
    token = _signed_up_token(client, recorded_mail, email="ada@example.com")

    unverified = client.post(f"{API_ROOT}/auth/session", json={"email": "ada@example.com", "password": PASSWORD})
    assert unverified.status_code == 403

    verified = client.post(f"{API_ROOT}/auth/verify-email", json={"token": token, "password": PASSWORD})
    assert verified.status_code == 200, verified.text
    assert verified.json()["email"] == "ada@example.com"

    signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": "ada@example.com", "password": PASSWORD})
    assert signed_in.status_code == 200, signed_in.text


def test_signup_on_an_untouched_address_is_enumeration_safe(
    client: TestClient,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """200 with nothing written, not a 404: see ``test_signup.py`` for the reasoning."""
    configure_mail(monkeypatch, test_config)
    monkeypatch.setattr(test_config, "public_base_url", "https://otari.example.com")

    response = client.post(f"{API_ROOT}/auth/signup", json={"email": "nobody@example.com", "password": PASSWORD})
    assert response.status_code == 200


class _Invites:
    """An invitation ``tok`` emailed to ada@example.com."""

    async def allows_an_account(self, token: str, *, claimed_address: str) -> bool:
        return token == "tok" and same_address("ada@example.com", claimed_address)


@pytest.fixture
def invites(client: TestClient) -> Iterator[None]:
    from fastapi import FastAPI

    from gateway.api.deps import get_signup_invite_port

    app = client.app
    assert isinstance(app, FastAPI)
    app.dependency_overrides[get_signup_invite_port] = _Invites
    yield
    app.dependency_overrides.pop(get_signup_invite_port, None)


@pytest.mark.usefixtures("invites")
def test_an_invited_address_signs_up_verified_and_signs_in_at_once(
    client: TestClient,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
    recorded_mail: RecordingTransport,
    seed_member: SeedMember,
) -> None:
    configure_mail(monkeypatch, test_config)
    monkeypatch.setattr(test_config, "public_base_url", "https://otari.example.com")
    seed_member(email="ada@example.com")

    response = client.post(
        f"{API_ROOT}/auth/signup", json={"email": "Ada@Example.com", "password": PASSWORD, "invite": "tok"}
    )
    assert response.status_code == 200, response.text
    assert response.json()["verified"] is True
    # No verification email: the invitation already reached the mailbox.
    assert recorded_mail.sent == []

    signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": "ada@example.com", "password": PASSWORD})
    assert signed_in.status_code == 200, signed_in.text


@pytest.mark.usefixtures("invites")
def test_an_invite_for_another_address_proves_nothing(
    client: TestClient,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
    recorded_mail: RecordingTransport,
    seed_member: SeedMember,
) -> None:
    configure_mail(monkeypatch, test_config)
    monkeypatch.setattr(test_config, "public_base_url", "https://otari.example.com")
    seed_member(email="grace@example.com")

    response = client.post(
        f"{API_ROOT}/auth/signup", json={"email": "grace@example.com", "password": PASSWORD, "invite": "tok"}
    )
    assert response.status_code == 200, response.text
    assert response.json()["verified"] is False
    unverified = client.post(f"{API_ROOT}/auth/session", json={"email": "grace@example.com", "password": PASSWORD})
    assert unverified.status_code == 403
