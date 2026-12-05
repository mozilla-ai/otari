"""OAuth sign-in end to end, with only the provider's own endpoints stubbed.

Everything on this side of the exchange is real: the routes, the container, the
``IdentityProviderPort`` adapter the base build binds, the roster it resolves
against, and the session cookie a sign-in mints. What is replaced is
apron-auth's outbound half, because a test cannot complete a consent screen.

That replacement is the reason
``tests/integration/test_oauth_live_provider.py`` exists: it is the check that
the request shape apron-auth actually sends is one Google and GitHub accept, and
nothing here can stand in for it.
"""

import json
import uuid
from base64 import urlsafe_b64encode
from collections.abc import Generator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from http.cookies import SimpleCookie
from types import SimpleNamespace
from typing import Any, cast
from urllib.parse import parse_qs, urlsplit

import pytest
from apron_auth import StoredStateClient
from fastapi import FastAPI
from fastapi.routing import APIRoute, iter_route_contexts
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from sqlmodel import col, delete, update

from _mail_support import RecordingTransport, configure_mail, token_in
from gateway.api.routes import auth_oauth
from gateway.api.routes._flow_cookies import MAX_LIVE_FLOWS
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.exceptions.identity_exceptions import OAuthIdentityLinkConflictError, OAuthProviderUnavailableError
from gateway.models.identity import EmailAssertion, OAuthIdentityLink, ProviderIdentity
from gateway.models.tenancy import OAuthPendingState, Organization, User, WebAuthnCredential
from gateway.repositories.identity import DashboardSessionRepository
from gateway.repositories.tenancy import UserRepository
from gateway.services import oauth_service
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME
from gateway.services.identity import IdentityService
from gateway.services.tenancy.organization_service import OrganizationService, SignupRegistration

from .conftest import build_test_client

# https, not http: a redirect URI must be https or a loopback host, and the
# client fixture below matches it.
ORIGIN = "https://testserver"
PASSWORD = "a-real-password"  # pragma: allowlist secret
UNPROVEN_PASSWORD = "set-before-verification"  # pragma: allowlist secret


@pytest.fixture
def client(test_config: GatewayConfig, clean_database: None) -> Generator[TestClient]:
    """A client whose base URL is ``ORIGIN``, so the scheme the server sees matches ``public_base_url``."""
    yield from build_test_client(test_config, base_url=ORIGIN)


@pytest.fixture
def oauth_configured(test_config: GatewayConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """Register both providers on the deployment TestClient serves."""
    monkeypatch.setattr(test_config, "public_base_url", ORIGIN)
    monkeypatch.setattr(test_config, "oauth_google_client_id", "google-id")
    monkeypatch.setattr(test_config, "oauth_google_client_secret", "google-secret")
    monkeypatch.setattr(test_config, "oauth_github_client_id", "github-id")
    monkeypatch.setattr(test_config, "oauth_github_client_secret", "github-secret")


def stub_exchange(
    monkeypatch: pytest.MonkeyPatch,
    *,
    subject: str = "ada-subject",
    email: str | None = "ada@example.com",
    full_name: str | None = "Ada Lovelace",
    email_verified: EmailAssertion = EmailAssertion.VERIFIED,
) -> list[str]:
    """Replace the provider round trip, and record every code it was handed.

    Patched on the route module's own reference, so the substitution is visible
    from the handler rather than depending on how it imported the service.
    """
    spent: list[str] = []

    async def _exchange(
        _config: GatewayConfig, provider: str, *, code: str, state: str, browser_token: str | None, db: Any
    ) -> ProviderIdentity:
        spent.append(code)
        return ProviderIdentity(
            provider=provider,
            subject=subject,
            email=email,
            full_name=full_name,
            email_verified=email_verified,
        )

    monkeypatch.setattr("gateway.api.routes.auth_oauth.exchange_code", _exchange)
    return spent


def _identity(db_session: Session, email: str) -> User:
    """The tenancy identity holding ``email``, read outside the test client."""
    identity = db_session.execute(select(User).where(col(User.email) == email)).scalar_one()
    return identity


def add_member(client: TestClient, master_key_header: dict[str, str], *, email: str) -> str:
    """Put an address on the roster, the way an operator does, and return its id."""
    response = client.post(
        f"{API_ROOT}/organizations/me/members",
        json={"email": email, "role": "member"},
        headers=master_key_header,
    )
    assert response.status_code == 201, response.text
    member: dict[str, Any] = response.json()
    return str(member["user_id"])


def _link_directly(db_session: Session, email: str, *, provider: str = "google", subject: str = "ada-subject") -> User:
    """Link an account to a provider identity without going through a sign-in.

    A sign-in reaches only an account this provider is already the way into, so a state that mixes a
    link with another credential is reachable as a stored row and not as a sequence of requests.
    """
    identity = _identity(db_session, email)
    db_session.add(
        OAuthIdentityLink(
            provider=provider,
            subject=subject,
            user_id=identity.id,
            asserted_email=email,
            email_assertion=EmailAssertion.VERIFIED,
        )
    )
    db_session.commit()
    return identity


def _record_provider_without_a_link(
    db_session: Session, email: str, *, provider: str | None, verified: bool = True
) -> User:
    """Shape an account the way a sign-in made before the provider's own id was stored left it.

    Such an account names a provider and holds no link row, so the lookup by address is what still
    resolves it.
    """
    identity = _identity(db_session, email)
    identity.oauth_provider = provider
    identity.email_verified_at = datetime.now(UTC) if verified else None
    db_session.add(identity)
    db_session.commit()
    return identity


# ---------- what the deployment publishes ----------


def test_the_bootstrap_offers_no_provider_until_one_is_configured(client: TestClient) -> None:
    # The default. This is what makes the sign-in screen carry no OAuth
    # affordance out of the box rather than a pair of dead buttons.
    bootstrap = client.get(f"{API_ROOT}/bootstrap")

    assert bootstrap.status_code == 200, bootstrap.text
    assert bootstrap.json()["oauth_providers"] == []


def test_the_bootstrap_names_the_providers_an_operator_configured(client: TestClient, oauth_configured: None) -> None:
    assert client.get(f"{API_ROOT}/bootstrap").json()["oauth_providers"] == ["github", "google"]


def test_a_provider_missing_its_secret_is_not_published(
    client: TestClient, test_config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(test_config, "public_base_url", ORIGIN)
    monkeypatch.setattr(test_config, "oauth_google_client_id", "google-id")

    assert client.get(f"{API_ROOT}/bootstrap").json()["oauth_providers"] == []


# ---------- starting the flow ----------


def test_a_plain_http_base_url_refuses_sign_in_without_naming_the_library(
    client: TestClient, test_config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deployment whose address cannot build an https redirect URI is told which setting to fix."""
    monkeypatch.setattr(test_config, "public_base_url", "http://example.com")
    monkeypatch.setattr(test_config, "oauth_google_client_id", "google-id")
    monkeypatch.setattr(test_config, "oauth_google_client_secret", "google-secret")

    response = client.get(f"{API_ROOT}/auth/oauth/google/authorize")

    assert response.status_code == 503, response.text
    assert "public_base_url" in response.text
    for leaked in (
        "apron-auth",
        "apron_auth",
        "pydantic",
        "ValidationError",
        "must use https, or http on a loopback host",
    ):
        assert leaked not in response.text


@pytest.mark.parametrize("provider", ["google", "github"])
def test_authorize_hands_back_a_consent_url_and_a_fresh_state(
    client: TestClient, oauth_configured: None, provider: str
) -> None:
    first = client.get(f"{API_ROOT}/auth/oauth/{provider}/authorize")
    second = client.get(f"{API_ROOT}/auth/oauth/{provider}/authorize")

    assert first.status_code == 200, first.text
    query = parse_qs(urlsplit(first.json()["authorization_url"]).query)
    assert query["redirect_uri"] == [f"{ORIGIN}/auth/{provider}/callback"]
    assert query["state"] == [first.json()["state"]]
    # A fresh value per request: only the one the browser kept is the one it
    # will compare against.
    assert first.json()["state"] != second.json()["state"]


def test_authorize_needs_no_credential(client: TestClient, oauth_configured: None) -> None:
    # It is how somebody who holds nothing starts signing in, so requiring a
    # credential would be circular.
    assert client.get(f"{API_ROOT}/auth/oauth/google/authorize").status_code == 200


def test_the_flow_cookie_reaches_every_route_that_reads_it(client: TestClient, oauth_configured: None) -> None:
    """A path-scoped cookie is only sent to paths under its own path.

    Read off the wire and compared against the routing table, so neither side
    is a literal that can drift from the other. Scope the cookie more narrowly
    than the routes it guards and the exchange refuses every sign-in as though
    the state had expired, which is a routing fault wearing an expiry's face.
    """
    response = client.get(f"{API_ROOT}/auth/oauth/google/authorize")
    assert response.status_code == 200, response.text

    jar: SimpleCookie = SimpleCookie()
    for header in response.headers.get_list("set-cookie"):
        jar.load(header)
    (cookie,) = jar.values()
    cookie_path = cookie["path"]
    assert cookie_path, "the flow cookie is unscoped, so this check would hold vacuously"

    app = cast(FastAPI, client.app)
    served = [
        route.path
        for route in iter_route_contexts(app.routes)
        if route.path
        and isinstance(route.original_route, APIRoute)
        and route.endpoint.__module__ == auth_oauth.__name__
    ]
    assert served, "no OAuth routes are mounted, so this check would hold vacuously"
    withheld = [path for path in served if not (path == cookie_path or path.startswith(f"{cookie_path}/"))]
    assert not withheld, f"the flow cookie is scoped to {cookie_path}, so the browser withholds it from: {withheld}"


def test_authorize_refuses_an_unconfigured_provider_and_names_the_settings(
    client: TestClient,
) -> None:
    response = client.get(f"{API_ROOT}/auth/oauth/google/authorize")

    assert response.status_code == 503
    assert "oauth_google_client_id" in response.json()["detail"]


def test_a_provider_this_deployment_could_never_configure_is_not_a_route(
    client: TestClient, oauth_configured: None
) -> None:
    # The path parameter is bounded by the config vocabulary, so an unknown
    # segment is refused by the framework rather than by a handler.
    assert client.get(f"{API_ROOT}/auth/oauth/not-a-provider/authorize").status_code == 422


# ---------- finishing the flow ----------


def test_a_rostered_member_signs_in_and_gets_the_same_session_a_password_would(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_id = add_member(client, master_key_header, email="ada@example.com")
    spent = stub_exchange(monkeypatch)

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "the-code", "state": "s"})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["user_id"] == user_id
    assert body["active_organization_id"]
    # The token travels only in the cookie, exactly as the password and passkey
    # sign-ins do.
    assert SESSION_COOKIE_NAME in response.cookies
    assert "token" not in body
    assert spent == ["the-code"]

    # And the cookie authenticates the management API on its own, with no header
    # credential: the provider minted the same session a password would have.
    assert client.cookies.get(SESSION_COOKIE_NAME)
    membership = client.get(f"{API_ROOT}/organizations/me")
    assert membership.status_code == 200, membership.text
    assert membership.json()["organization"]["id"] == body["active_organization_id"]


def test_the_provider_is_recorded_on_the_identity_it_signed_in(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    # Read from the column rather than an endpoint: `user.oauth_provider` is
    # carried for schema parity with the platform and no route publishes it, so
    # the link is only observable here.
    add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch)

    signed_in = client.post(f"{API_ROOT}/auth/oauth/github/callback", json={"code": "c", "state": "s"})
    assert signed_in.status_code == 200, signed_in.text

    identity = _identity(db_session, "ada@example.com")
    assert identity.oauth_provider == "github"
    # And the provider's assertion lifted the local verification gate.
    assert identity.email_verified_at is not None


def test_a_reset_link_for_a_provider_account_names_the_provider(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    recorded_mail: RecordingTransport,
) -> None:
    """Somebody who forgot they sign in with GitHub is told so, rather than led to add a password."""
    configure_mail(monkeypatch, test_config)
    add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch)
    assert client.post(f"{API_ROOT}/auth/oauth/github/callback", json={"code": "c", "state": "s"}).status_code == 200
    client.cookies.clear()

    assert client.post(f"{API_ROOT}/auth/password/reset", json={"email": "ada@example.com"}).status_code == 200

    message = recorded_mail.last.message
    hint = "This account signs in with GitHub and has no password. Sign in with GitHub;"
    assert hint in message.text
    assert hint in message.html
    assert "token=" in message.text


def test_a_reset_link_names_no_provider_the_deployment_stopped_offering(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    recorded_mail: RecordingTransport,
) -> None:
    """A link to a provider nobody can sign in through here is no way in, so the message does not point at it."""
    configure_mail(monkeypatch, test_config)
    add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch)
    assert client.post(f"{API_ROOT}/auth/oauth/github/callback", json={"code": "c", "state": "s"}).status_code == 200
    client.cookies.clear()
    monkeypatch.setattr(test_config, "oauth_github_client_secret", None)

    assert client.post(f"{API_ROOT}/auth/password/reset", json={"email": "ada@example.com"}).status_code == 200

    message = recorded_mail.last.message
    assert "token=" in message.text
    assert "GitHub" not in message.text
    assert "has no password" not in message.text


def test_a_verified_provider_address_lifts_the_local_verification_gate(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A member an operator added has never verified their address here, and the
    # password sign-in hard-blocks that. The provider's assertion is a stronger
    # proof of the same fact, so this is how a deployment that cannot send mail
    # still lets a member in.
    add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch)

    assert client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"}).status_code == 200


def test_a_provider_sign_in_reports_that_it_holds_no_password_and_can_set_one(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """mozilla-ai/otari-ai#2099: the account page has to be able to tell, and the way out has to exist.

    Somebody who signs in with Google or GitHub holds no password, so the change
    form asks them for a current one they can never supply. The dashboard picks
    its form from ``caller.has_password`` rather than from the deployment-wide
    ``sign_in_methods``, and this pins both halves: the flag is what this
    identity actually holds, and a cookie-authenticated caller who holds none
    sets a first password with nothing further to prove.
    """
    add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch)
    assert client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"}).status_code == 200

    before = client.get(f"{API_ROOT}/organizations/me")
    assert before.status_code == 200, before.text
    assert before.json()["caller"]["has_password"] is False
    # A member's first password leaves an unclaimed deployment on the master key.
    assert before.json()["caller"]["claims_deployment"] is False

    set_password = client.put(f"{API_ROOT}/auth/password", json={"new_password": PASSWORD})

    assert set_password.status_code == 200, set_password.text
    assert set_password.json() == {"email": "ada@example.com", "master_key_sign_in_retired": False}
    after = client.get(f"{API_ROOT}/organizations/me")
    assert after.json()["caller"]["has_password"] is True


def test_a_second_change_from_that_session_asks_for_the_password_it_now_holds(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The other side of the flag: once it is true the change form is the right
    # one, and the gateway refuses the shape that was correct a moment earlier.
    add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch)
    client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})
    assert client.put(f"{API_ROOT}/auth/password", json={"new_password": PASSWORD}).status_code == 200

    again = client.put(f"{API_ROOT}/auth/password", json={"new_password": "another-password"})

    assert again.status_code == 400
    assert "current password" in again.json()["detail"].lower()


def test_an_address_nobody_put_on_the_roster_is_refused_rather_than_provisioned(
    client: TestClient, oauth_configured: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # With open_signup disabled (the default), a verified Google address alone must not create an account.
    stub_exchange(monkeypatch, email="stranger@example.com")

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert response.status_code == 401
    assert "not registered on this gateway" in response.json()["detail"]
    assert SESSION_COOKIE_NAME not in response.cookies


def _invite(client: TestClient, master_key_header: dict[str, str], *, email: str) -> dict[str, Any]:
    response = client.post(
        f"{API_ROOT}/organizations/me/member-invitations",
        json={"email": email, "role": "member"},
        headers=master_key_header,
    )
    assert response.status_code == 201, response.text
    invitation: dict[str, Any] = response.json()
    return invitation


def test_an_invitee_signs_in_with_a_provider_before_accepting(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closed signup still admits an address with an invitation it can accept, which then waits in its inbox."""
    _invite(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch)

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert response.status_code == 200, response.text
    pending = client.get(f"{API_ROOT}/organizations/me/pending-memberships")
    assert pending.status_code == 200, pending.text
    assert pending.json()["count"] == 1


@pytest.mark.parametrize("ending", ["revoked", "removed"])
def test_a_provider_cannot_claim_an_identity_the_roster_no_longer_holds(
    client: TestClient,
    db_session: Session,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
) -> None:
    """Inviting or adding an address creates its identity, and ending that leaves the identity behind.

    The signup form refuses to claim it where signup is closed, and a provider
    sign-in is the same claim by another route.
    """
    if ending == "revoked":
        invitation = _invite(client, master_key_header, email="ada@example.com")
        revoked = client.delete(
            f"{API_ROOT}/organizations/me/member-invitations/{invitation['invitation_id']}",
            headers=master_key_header,
        )
        assert revoked.status_code == 200, revoked.text
    else:
        added = client.post(
            f"{API_ROOT}/organizations/me/members",
            json={"email": "ada@example.com", "role": "member"},
            headers=master_key_header,
        )
        assert added.status_code == 201, added.text
        removed = client.delete(
            f"{API_ROOT}/organizations/me/members/{added.json()['organization_member_id']}",
            headers=master_key_header,
        )
        assert removed.status_code == 200, removed.text
    stub_exchange(monkeypatch)

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert response.status_code == 401
    assert "not registered on this gateway" in response.json()["detail"]
    assert SESSION_COOKIE_NAME not in response.cookies
    identity = _identity(db_session, "ada@example.com")
    db_session.refresh(identity)
    assert identity.email_verified_at is None
    assert identity.oauth_provider is None


def test_a_removed_member_who_already_signed_in_with_a_provider_still_can(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rule is about claiming an account, not signing in to one: a password sign-in is not refused here either."""
    added = client.post(
        f"{API_ROOT}/organizations/me/members",
        json={"email": "ada@example.com", "role": "member"},
        headers=master_key_header,
    )
    assert added.status_code == 201, added.text
    stub_exchange(monkeypatch)
    assert client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"}).status_code == 200
    client.cookies.clear()
    removed = client.delete(
        f"{API_ROOT}/organizations/me/members/{added.json()['organization_member_id']}",
        headers=master_key_header,
    )
    assert removed.status_code == 200, removed.text

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c2", "state": "s"})

    assert response.status_code == 200, response.text


@pytest.fixture
def signup_open(test_config: GatewayConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """Enable open_signup on the deployment that TestClient serves."""
    monkeypatch.setattr(test_config, "open_signup", True)


def test_open_signup_registers_an_address_nobody_holds_and_signs_it_in(
    client: TestClient,
    oauth_configured: None,
    signup_open: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    stub_exchange(monkeypatch, email="stranger@example.com")

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert response.status_code == 200, response.text
    assert SESSION_COOKIE_NAME in response.cookies
    identity = _identity(db_session, "stranger@example.com")
    assert str(identity.id) == response.json()["user_id"]


def test_the_registered_identity_lands_the_tenancy_the_signup_form_lands(
    client: TestClient,
    oauth_configured: None,
    signup_open: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Read the tenancy through the new session, as the dashboard does.
    stub_exchange(monkeypatch, email="stranger@example.com", full_name="A Stranger")

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})
    assert response.status_code == 200, response.text

    membership = client.get(f"{API_ROOT}/organizations/me")
    assert membership.status_code == 200, membership.text
    body = membership.json()
    assert body["organization"]["id"] == response.json()["active_organization_id"]
    assert body["role"] == "owner"
    workspaces = client.get(f"{API_ROOT}/workspaces")
    assert workspaces.status_code == 200, workspaces.text
    assert workspaces.json()["data"], "the registered tenant has no workspace"


def test_a_registered_identity_holds_the_provider_and_a_verified_address_and_no_password(
    client: TestClient,
    oauth_configured: None,
    signup_open: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    stub_exchange(monkeypatch, email="stranger@example.com", full_name="A Stranger")

    assert client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"}).status_code == 200

    identity = _identity(db_session, "stranger@example.com")
    assert identity.oauth_provider == "google"
    assert identity.email_verified_at is not None
    assert identity.hashed_password is None
    assert identity.full_name == "A Stranger"


def test_a_second_sign_in_on_a_registered_address_founds_no_second_tenant(
    client: TestClient,
    oauth_configured: None,
    signup_open: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_exchange(monkeypatch, email="stranger@example.com")

    first = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})
    client.cookies.clear()
    second = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c2", "state": "s"})

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert second.json()["user_id"] == first.json()["user_id"]
    assert second.json()["active_organization_id"] == first.json()["active_organization_id"]


def test_the_sign_in_that_made_the_account_says_so_and_the_next_one_does_not(
    client: TestClient,
    oauth_configured: None,
    signup_open: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The dashboard records the first as a signup and the second as a login.
    stub_exchange(monkeypatch, email="stranger@example.com")

    first = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})
    client.cookies.clear()
    second = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c2", "state": "s"})

    assert first.status_code == 200, first.text
    assert first.json()["new_account"] is True
    assert second.status_code == 200, second.text
    assert second.json()["new_account"] is False


def test_open_signup_registers_nobody_from_an_address_the_provider_would_not_verify(
    client: TestClient,
    oauth_configured: None,
    signup_open: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    # Creating an account for an unverified address would let anyone hold an account on another person's address.
    stub_exchange(monkeypatch, email="stranger@example.com", email_verified=EmailAssertion.UNVERIFIED)

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert response.status_code == 401
    assert db_session.execute(select(User).where(col(User.email) == "stranger@example.com")).first() is None


def test_open_signup_registers_nobody_from_a_blocked_address(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    signup_open: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    # The identity provider provisions the account before the sign-in gate refuses it, so the refusal rolls it back.
    blocked = client.post(f"{API_ROOT}/admin/blocked-emails", json={"value": "spam.example"}, headers=master_key_header)
    assert blocked.status_code == 201, blocked.text
    stub_exchange(monkeypatch, email="stranger@spam.example")
    organizations_before = len(db_session.execute(select(Organization)).all())

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert response.status_code == 403, response.text
    assert SESSION_COOKIE_NAME not in response.cookies
    assert db_session.execute(select(User).where(col(User.email) == "stranger@spam.example")).first() is None
    assert len(db_session.execute(select(Organization)).all()) == organizations_before


def test_open_signup_does_not_register_a_deactivated_identity_afresh(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    signup_open: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    # A new account here would undo the deactivation.
    add_member(client, master_key_header, email="ada@example.com")
    identity = _identity(db_session, "ada@example.com")
    identity.is_active = False
    db_session.add(identity)
    db_session.commit()
    stub_exchange(monkeypatch)

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert response.status_code == 401
    assert "not registered on this gateway" in response.json()["detail"]
    identities = db_session.execute(select(User).where(col(User.email) == "ada@example.com")).scalars().all()
    assert len(identities) == 1
    assert not identities[0].is_active


def test_an_account_deleted_during_its_sign_in_is_refused(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    """An account deleted while its sign-in is in progress is refused."""
    add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch)
    original = UserRepository.get_locked

    async def _delete_first(self: UserRepository, user_id: uuid.UUID) -> User | None:
        db_session.execute(delete(User).where(col(User.id) == user_id))
        db_session.commit()
        return await original(self, user_id)

    monkeypatch.setattr(UserRepository, "get_locked", _delete_first)

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert response.status_code == 401
    assert SESSION_COOKIE_NAME not in response.cookies


def test_an_account_deactivated_during_its_sign_in_is_refused(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    """An account deactivated while its sign-in is in progress is refused, and nothing is written."""
    add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch)
    original = UserRepository.get_locked

    async def _deactivate_first(self: UserRepository, user_id: uuid.UUID) -> User | None:
        identity = _identity(db_session, "ada@example.com")
        identity.is_active = False
        db_session.add(identity)
        db_session.commit()
        return await original(self, user_id)

    monkeypatch.setattr(UserRepository, "get_locked", _deactivate_first)

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert response.status_code == 401
    assert SESSION_COOKIE_NAME not in response.cookies
    db_session.expire_all()
    refused = _identity(db_session, "ada@example.com")
    assert refused.oauth_provider is None
    assert refused.email_verified_at is None


def test_an_account_that_moves_to_another_address_during_its_sign_in_is_refused(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    """An account whose address changes while its sign-in is in progress is refused."""
    add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch)
    original = UserRepository.get_locked

    async def _move_first(self: UserRepository, user_id: uuid.UUID) -> User | None:
        identity = _identity(db_session, "ada@example.com")
        identity.email = "grace@example.com"
        db_session.add(identity)
        db_session.commit()
        return await original(self, user_id)

    monkeypatch.setattr(UserRepository, "get_locked", _move_first)

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert response.status_code == 401
    assert SESSION_COOKIE_NAME not in response.cookies
    db_session.expire_all()
    moved = _identity(db_session, "grace@example.com")
    assert moved.oauth_provider is None
    assert moved.email_verified_at is None


def test_a_lost_registration_race_signs_in_to_the_winner_rather_than_failing(
    client: TestClient,
    oauth_configured: None,
    signup_open: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    """A sign-in that loses the registration race signs in to the account the winner created.

    NOTE: The test runs the race in sequence, because SQLite has no row locks.
    The winning account is committed after the adapter reads the address and before it inserts.
    """
    organization = db_session.execute(select(Organization)).scalars().first()
    assert organization is not None
    original = OrganizationService.provision_signup_tenancy

    async def _lose_the_race(self: OrganizationService, *, email: str, full_name: str | None) -> SignupRegistration:
        db_session.add(User(email=email, is_active=True, active_organization_id=organization.id))
        db_session.commit()
        return await original(self, email=email, full_name=full_name)

    monkeypatch.setattr(OrganizationService, "provision_signup_tenancy", _lose_the_race)
    stub_exchange(monkeypatch, email="stranger@example.com")

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert response.status_code == 200, response.text
    assert SESSION_COOKIE_NAME in response.cookies
    identities = db_session.execute(select(User).where(col(User.email) == "stranger@example.com")).scalars().all()
    assert len(identities) == 1
    assert response.json()["user_id"] == str(identities[0].id)


def test_open_signup_claims_a_rostered_address_rather_than_founding_a_second_tenant(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    signup_open: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An existing member signs in to their organization, and no new organization is created.
    user_id = add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch)

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert response.status_code == 200, response.text
    assert response.json()["user_id"] == user_id


def test_a_provider_sign_in_after_removal_names_no_organization(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same answer a password sign-in gives, rather than the organization the member was removed from."""
    added = client.post(
        f"{API_ROOT}/organizations/me/members",
        json={"email": "ada@example.com", "role": "member"},
        headers=master_key_header,
    )
    assert added.status_code == 201, added.text
    member_id = added.json()["organization_member_id"]
    stub_exchange(monkeypatch)
    first = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c1", "state": "s"})
    assert first.status_code == 200, first.text
    assert first.json()["active_organization_id"] is not None
    client.cookies.clear()
    removed = client.delete(f"{API_ROOT}/organizations/me/members/{member_id}", headers=master_key_header)
    assert removed.status_code == 200, removed.text

    after_removal = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c2", "state": "s"})

    assert after_removal.status_code == 200, after_removal.text
    assert after_removal.json()["active_organization_id"] is None


def test_open_signup_gives_a_revoked_invitee_an_organization_of_its_own(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    signup_open: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    invitation = _invite(client, master_key_header, email="ada@example.com")
    revoked = client.delete(
        f"{API_ROOT}/organizations/me/member-invitations/{invitation['invitation_id']}", headers=master_key_header
    )
    assert revoked.status_code == 200, revoked.text
    inviting_organization = _identity(db_session, "ada@example.com").active_organization_id
    stub_exchange(monkeypatch)

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert response.status_code == 200, response.text
    own = response.json()["active_organization_id"]
    assert own is not None
    assert own != str(inviting_organization)
    db_session.expire_all()
    identity = _identity(db_session, "ada@example.com")
    assert str(identity.default_organization_id) == own
    assert client.get(f"{API_ROOT}/organizations/me").json()["role"] == "owner"


def test_an_unverified_provider_address_is_refused_even_when_it_is_on_the_roster(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch, email_verified=EmailAssertion.UNVERIFIED)

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert response.status_code == 401
    assert "did not confirm that address is yours" in response.json()["detail"]
    assert SESSION_COOKIE_NAME not in response.cookies


def test_a_provider_that_returns_no_address_at_all_is_refused(
    client: TestClient, oauth_configured: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub_exchange(monkeypatch, email=None)

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert response.status_code == 401
    # Nothing to verify, so the advice is to add an address, not to verify one.
    assert "Google did not share an email address" in response.json()["detail"]


def test_a_provider_outage_answers_502_with_the_same_message(
    client: TestClient, oauth_configured: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _unavailable(*_args: Any, **_kwargs: Any) -> ProviderIdentity:
        raise OAuthProviderUnavailableError("Google")

    monkeypatch.setattr("gateway.api.routes.auth_oauth.exchange_code", _unavailable)

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert response.status_code == 502
    assert response.json() == {"detail": "Google did not complete the sign-in. Try again."}


def test_a_deactivated_identity_cannot_sign_in_with_a_provider_either(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    # Deactivating somebody has to close every road in, or OAuth becomes the
    # door left open behind them. Flipped in the database because this edition
    # exposes no route that deactivates a tenancy identity; `/api/v1/users` is the
    # request-plane spend identity, which is a different table.
    add_member(client, master_key_header, email="ada@example.com")
    identity = _identity(db_session, "ada@example.com")
    identity.is_active = False
    db_session.add(identity)
    db_session.commit()
    stub_exchange(monkeypatch)

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert response.status_code == 401
    # Collapsed into the unknown-identity refusal rather than saying "switched
    # off", so somebody an operator shut out cannot keep confirming their
    # account is still on file.
    assert "not registered on this gateway" in response.json()["detail"]


def test_a_differently_cased_provider_address_still_finds_its_roster_row(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch, email="Ada@Example.COM")

    assert client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"}).status_code == 200


def test_the_callback_refuses_an_unconfigured_provider_before_spending_anything(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The gate is a dependency ahead of the handler, so it holds even with the
    # exchange stubbed out. It was a check inside the exchange first, and this
    # test is what showed that a caller could reach the identity resolution of a
    # provider this deployment never configured.
    spent = stub_exchange(monkeypatch)

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert response.status_code == 503
    assert "oauth_google_client_id" in response.json()["detail"]
    assert spent == []


def test_maintenance_mode_freezes_an_oauth_sign_in_before_the_exchange(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The freeze is on starting a session, not on a credential, so an OAuth
    # sign-in has to answer to it or the switch is bypassable by anybody holding
    # a Google account. Refused before the exchange, so a frozen deployment
    # spends nobody's single-use authorization code.
    add_member(client, master_key_header, email="ada@example.com")
    frozen = client.patch(f"{API_ROOT}/settings/maintenance-mode", json={"enabled": True}, headers=master_key_header)
    assert frozen.status_code == 200, frozen.text
    spent = stub_exchange(monkeypatch)

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert response.status_code == 503
    assert spent == []
    assert SESSION_COOKIE_NAME not in response.cookies


def test_the_callback_body_carries_the_code_and_nothing_else_the_server_trusts(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # No redirect_uri: it is derived from public_base_url, so a browser cannot
    # choose what this server sends to a provider. (``state`` is a real field
    # now and is honored; this asserts only that ``redirect_uri`` is not.)
    add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch)

    response = client.post(
        f"{API_ROOT}/auth/oauth/google/callback",
        json={
            "code": "c",
            "redirect_uri": "https://attacker.example.com/callback",
            "state": "anything",
        },
    )

    assert response.status_code == 200, response.text
    # The extra fields were ignored rather than honored: the URI this deployment
    # would send is still its own, whatever the body asked for.
    assert oauth_service.redirect_uri(test_config, "google") == f"{ORIGIN}/auth/google/callback"


def test_an_oversized_code_is_refused_before_any_outbound_call(
    client: TestClient, oauth_configured: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    spent = stub_exchange(monkeypatch)

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "x" * 4096, "state": "s"})

    assert response.status_code == 422
    assert spent == []


def test_a_database_failure_while_staging_the_session_rolls_back_and_says_nothing_more(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Staging the session row is inside the route's error handling, not beside it.

    Starting a session prunes expired rows with a DELETE before it
    stages anything, so it can fail on its own rather than only at commit time.
    Outside the handled block that failure skipped the rollback and surfaced as
    a bare 500 from the generic handler.
    """
    add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch)

    async def _explode(*_args: Any, **_kwargs: Any) -> tuple[str, Any]:
        raise SQLAlchemyError("pruning failed")

    monkeypatch.setattr(DashboardSessionRepository, "prune_expired", _explode)

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert response.status_code == 500
    # The generic wording, not the exception: the error-detail boundary holds on
    # this path the way it does on the commit path beside it.
    assert response.json()["detail"] == "Database error"
    assert "pruning failed" not in response.text
    assert SESSION_COOKIE_NAME not in response.cookies


def test_a_sign_in_that_loses_a_race_is_not_counted_as_an_auth_failure(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch)
    failures: list[str] = []
    monkeypatch.setattr("gateway.api.routes.auth_oauth.record_auth_failure", failures.append)

    async def _lose(*_args: Any, **_kwargs: Any) -> Any:
        raise OAuthIdentityLinkConflictError("google")

    monkeypatch.setattr(IdentityService, "sign_in_with_oauth", _lose)

    response = _sign_in(client)

    assert response.status_code == 409, response.text
    assert failures == []


def test_a_session_that_cannot_be_stored_leaves_the_account_and_its_links_as_they_were(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    user_id = add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch)

    async def _explode(*_args: Any, **_kwargs: Any) -> tuple[str, Any]:
        raise SQLAlchemyError("pruning failed")

    monkeypatch.setattr(DashboardSessionRepository, "prune_expired", _explode)

    assert _sign_in(client).status_code == 500

    assert _links(db_session, user_id) == []
    identity = _identity(db_session, "ada@example.com")
    assert (identity.email_verified_at, identity.oauth_provider) == (None, None)


@pytest.fixture
def signup_configured(
    test_config: GatewayConfig,
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    recorded_mail: RecordingTransport,
) -> None:
    """Let signup mail its verification link, on a deployment that also offers both providers."""
    configure_mail(monkeypatch, test_config)


def sign_up(client: TestClient, *, email: str, password: str) -> None:
    """Set a password through signup and confirm that it was stored.

    Signup answers 200 whether or not it wrote anything.
    Sign-in answers 403 only for a correct password on an unverified address.
    """
    signed_up = client.post(f"{API_ROOT}/auth/signup", json={"email": email, "password": password})
    assert signed_up.status_code == 200, signed_up.text
    locked = client.post(f"{API_ROOT}/auth/session", json={"email": email, "password": password})
    assert locked.status_code == 403, locked.text


def test_a_provider_sign_in_keeps_the_date_an_address_was_first_verified(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    signup_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    """The first verification is when the address became usable, so proving it later does not move that date."""
    monkeypatch.setattr(test_config, "open_signup", False)
    add_member(client, master_key_header, email="ada@example.com")
    first_verified_at = datetime.now(UTC) - timedelta(days=30)
    identity = _identity(db_session, "ada@example.com")
    identity.email_verified_at = first_verified_at
    identity.email_proven_at = None
    # The provider this sign-in uses, so the account is one it may reach.
    identity.oauth_provider = "google"
    db_session.add(identity)
    db_session.commit()
    stub_exchange(monkeypatch)

    provider_sign_in = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert provider_sign_in.status_code == 200, provider_sign_in.text
    proved = _identity(db_session, "ada@example.com")
    assert proved.email_verified_at == first_verified_at
    assert proved.email_proven_at is not None


def test_a_linked_sign_in_proves_an_address_an_operator_link_left_unproved(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    signup_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
    recorded_mail: RecordingTransport,
) -> None:
    # A password chosen through a shared operator link never reached the mailbox, so the owner signing in
    # through their existing provider link takes the account back, as a first sign-in would.
    add_member(client, master_key_header, email="ada@example.com")
    sign_up(client, email="ada@example.com", password=PASSWORD)
    token = token_in(recorded_mail.last)
    verified = client.post(f"{API_ROOT}/auth/verify-email", json={"token": token, "password": PASSWORD})
    assert verified.status_code == 200, verified.text
    stub_exchange(monkeypatch)
    # Linked as a stored row, because a sign-in no longer reaches an account that holds a password.
    _link_directly(db_session, "ada@example.com")

    monkeypatch.setattr(test_config, "mail_transport", "none")
    identity = _identity(db_session, "ada@example.com")
    issued = client.post(f"{API_ROOT}/admin/users/{identity.id}/password-link", headers=master_key_header)
    assert issued.status_code == 201, issued.text
    shared_token = issued.json()["link"].split("token=", 1)[1]
    redeemed = client.post(
        f"{API_ROOT}/auth/password/reset/confirm", json={"token": shared_token, "new_password": UNPROVEN_PASSWORD}
    )
    assert redeemed.status_code == 204, redeemed.text
    unproved_cookie = _signed_in_cookie(client, email="ada@example.com", password=UNPROVEN_PASSWORD)
    db_session.expire_all()
    _give_a_passkey_and_a_reset_link(db_session, _identity(db_session, "ada@example.com"))

    signed_in = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})
    assert signed_in.status_code == 200, signed_in.text
    assert signed_in.json()["password_removed"] is True
    client.cookies.clear()

    client.cookies.set(SESSION_COOKIE_NAME, unproved_cookie)
    assert client.get(f"{API_ROOT}/organizations/me").status_code == 401
    client.cookies.clear()
    password_sign_in = client.post(
        f"{API_ROOT}/auth/session", json={"email": "ada@example.com", "password": UNPROVEN_PASSWORD}
    )
    assert password_sign_in.status_code == 401
    db_session.expire_all()
    after = _identity(db_session, "ada@example.com")
    assert after.email_proven_at is not None
    assert after.hashed_password is None
    assert after.password_reset_token_hash is None
    assert _passkeys(db_session, after) == []


def test_a_linked_sign_in_keeps_a_proven_password(
    client: TestClient,
    master_key_header: dict[str, str],
    signup_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
    recorded_mail: RecordingTransport,
) -> None:
    """An account that holds both a link and a proven password keeps the password at every sign-in.

    Such an account is a stored row rather than one a sign-in can make, and a migration resolves it
    to a single way in. Until then its sign-in must not destroy the credential it still uses.
    """
    add_member(client, master_key_header, email="ada@example.com")
    sign_up(client, email="ada@example.com", password=PASSWORD)
    token = token_in(recorded_mail.last)
    verified = client.post(f"{API_ROOT}/auth/verify-email", json={"token": token, "password": PASSWORD})
    assert verified.status_code == 200, verified.text
    stub_exchange(monkeypatch)
    _link_directly(db_session, "ada@example.com")
    for _ in range(2):
        signed_in = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})
        assert signed_in.status_code == 200, signed_in.text
        assert signed_in.json()["password_removed"] is False
        client.cookies.clear()

    assert _signed_in_cookie(client, email="ada@example.com", password=PASSWORD)


def test_a_second_provider_sign_in_leaves_the_identity_as_the_first_left_it(
    client: TestClient,
    master_key_header: dict[str, str],
    signup_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    # The owner of the address set this password from the session of the first sign-in.
    add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch)
    assert client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"}).status_code == 200
    assert client.put(f"{API_ROOT}/auth/password", json={"new_password": PASSWORD}).status_code == 200
    client.cookies.clear()
    first = _identity(db_session, "ada@example.com")
    left = (first.hashed_password, first.email_verified_at, first.oauth_provider)
    assert left[0] is not None
    db_session.expire_all()

    assert client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c2", "state": "s"}).status_code == 200
    client.cookies.clear()

    second = _identity(db_session, "ada@example.com")
    assert (second.hashed_password, second.email_verified_at, second.oauth_provider) == left
    password_sign_in = client.post(f"{API_ROOT}/auth/session", json={"email": "ada@example.com", "password": PASSWORD})
    assert password_sign_in.status_code == 200, password_sign_in.text


# ---------- the provider's subject names the account, not the address ----------


def test_a_second_identity_at_one_provider_cannot_sign_in_to_a_linked_account(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch, subject="ada-subject")
    assert client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"}).status_code == 200
    client.cookies.clear()
    stub_exchange(monkeypatch, subject="another-subject")

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c2", "state": "s"})

    assert response.status_code == 401, response.text
    assert "signs in with a different Google account" in response.json()["detail"]
    assert SESSION_COOKIE_NAME not in response.cookies


def test_a_linked_account_still_signs_in_after_the_provider_changes_its_address(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_id = add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch, subject="ada-subject")
    assert client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"}).status_code == 200
    client.cookies.clear()
    stub_exchange(monkeypatch, subject="ada-subject", email="ada@elsewhere.example.com")

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c2", "state": "s"})

    assert response.status_code == 200, response.text
    assert response.json()["user_id"] == user_id


def _links(db_session: Session, user_id: str) -> list[tuple[str, str]]:
    """The ``(provider, subject)`` pairs linked to an account, in provider order."""
    rows = db_session.execute(
        select(OAuthIdentityLink.provider, OAuthIdentityLink.subject)
        .where(OAuthIdentityLink.user_id == uuid.UUID(user_id))
        .order_by(OAuthIdentityLink.provider)
    )
    return [(provider, subject) for provider, subject in rows.all()]


def _sign_in(client: TestClient, provider: str = "google") -> Any:
    """Finish a stubbed sign-in and drop the session cookie it set."""
    response = client.post(f"{API_ROOT}/auth/oauth/{provider}/callback", json={"code": "c", "state": "s"})
    client.cookies.clear()
    return response


def test_a_first_sign_in_links_the_account_to_the_provider_identity(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    user_id = add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch, subject="ada-subject")

    assert _sign_in(client).status_code == 200

    assert _links(db_session, user_id) == [("google", "ada-subject")]
    link = db_session.execute(select(OAuthIdentityLink)).scalar_one()
    assert (link.asserted_email, link.email_assertion) == ("ada@example.com", EmailAssertion.VERIFIED)


def test_a_second_provider_does_not_reach_the_account_the_first_signed_in(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    """A second way in is a second account, so GitHub links nothing to the account Google is the way into."""
    user_id = add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch, subject="ada-at-google")
    assert _sign_in(client, "google").status_code == 200
    stub_exchange(monkeypatch, subject="ada-at-github")

    response = _sign_in(client, "github")

    assert response.status_code == 401, response.text
    assert _links(db_session, user_id) == [("google", "ada-at-google")]


def test_a_linked_identity_is_refused_when_the_provider_denies_its_address(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch)
    assert _sign_in(client).status_code == 200
    stub_exchange(monkeypatch, email_verified=EmailAssertion.UNVERIFIED)

    response = _sign_in(client)

    assert response.status_code == 401
    assert "did not confirm that address is yours" in response.json()["detail"]


def test_a_linked_identity_signs_in_when_the_provider_says_nothing_about_its_address(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_id = add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch)
    assert _sign_in(client).status_code == 200
    stub_exchange(monkeypatch, email_verified=EmailAssertion.UNASSERTED)

    response = _sign_in(client)

    assert response.status_code == 200, response.text
    assert response.json()["user_id"] == user_id


def test_an_address_the_provider_says_nothing_about_links_no_account(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    user_id = add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch, email_verified=EmailAssertion.UNASSERTED)

    response = _sign_in(client)

    assert response.status_code == 401
    assert _links(db_session, user_id) == []
    assert _identity(db_session, "ada@example.com").email_verified_at is None


def test_a_deactivated_account_is_refused_through_its_link(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch)
    assert _sign_in(client).status_code == 200
    identity = _identity(db_session, "ada@example.com")
    identity.is_active = False
    db_session.add(identity)
    db_session.commit()

    response = _sign_in(client)

    assert response.status_code == 401
    assert "not registered on this gateway" in response.json()["detail"]


def test_a_refused_second_identity_leaves_the_account_and_its_link_as_they_were(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    user_id = add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch, subject="ada-subject")
    assert _sign_in(client).status_code == 200
    db_session.expire_all()
    before = _identity(db_session, "ada@example.com")
    left = (before.email_verified_at, before.oauth_provider, before.hashed_password)
    db_session.expire_all()
    stub_exchange(monkeypatch, subject="another-subject")

    assert _sign_in(client).status_code == 401

    after = _identity(db_session, "ada@example.com")
    assert (after.email_verified_at, after.oauth_provider, after.hashed_password) == left
    assert _links(db_session, user_id) == [("google", "ada-subject")]


def test_a_refused_provider_sign_in_writes_nothing_to_a_deactivated_identity(
    client: TestClient,
    master_key_header: dict[str, str],
    signup_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    add_member(client, master_key_header, email="ada@example.com")
    sign_up(client, email="ada@example.com", password=UNPROVEN_PASSWORD)
    identity = _identity(db_session, "ada@example.com")
    identity.is_active = False
    db_session.add(identity)
    db_session.commit()
    stub_exchange(monkeypatch)

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert response.status_code == 401
    assert SESSION_COOKIE_NAME not in response.cookies
    db_session.expire_all()
    refused = _identity(db_session, "ada@example.com")
    assert refused.oauth_provider is None
    assert refused.email_verified_at is None
    assert refused.hashed_password is not None
    assert refused.email_verification_token_hash is not None


def _signed_in_cookie(client: TestClient, *, email: str, password: str) -> str:
    signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": email, "password": password})
    assert signed_in.status_code == 200, signed_in.text
    cookie = signed_in.cookies[SESSION_COOKIE_NAME]
    client.cookies.clear()
    return cookie


def _give_a_passkey_and_a_reset_link(db_session: Session, identity: User) -> None:
    db_session.add(
        WebAuthnCredential(
            user_id=identity.id,
            name="Laptop",
            credential_id=f"credential-{identity.id}",
            public_key="public-key",
            rp_id="testserver",
        )
    )
    identity.password_reset_token_hash = sha256(b"outstanding reset").hexdigest()
    identity.password_reset_token_expires_at = datetime.now(UTC) + timedelta(hours=1)
    db_session.add(identity)
    db_session.commit()


def _passkeys(db_session: Session, identity: User) -> list[WebAuthnCredential]:
    db_session.expire_all()
    statement = select(WebAuthnCredential).where(col(WebAuthnCredential.user_id) == identity.id)
    return list(db_session.execute(statement).scalars())


def test_a_provider_sign_in_does_not_end_the_access_an_unproved_password_opened(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    """The provider no longer takes such an account over, so it destroys none of what the password opened.

    The inviter held the link that chose this password, so the mailbox never answered for it. A
    migration resolves the account to one way in; until then a sign-in that cannot reach it leaves
    the credential its owner is still using, rather than destroying it on the way past.
    """
    invitation = _invite(client, master_key_header, email="ada@example.com")
    token = invitation["accept_link"].split("token=")[1]
    accepted = client.post(f"{API_ROOT}/invitations/accept", json={"token": token, "password": UNPROVEN_PASSWORD})
    assert accepted.status_code == 200, accepted.text
    unproved_cookie = _signed_in_cookie(client, email="ada@example.com", password=UNPROVEN_PASSWORD)
    identity = _identity(db_session, "ada@example.com")
    _give_a_passkey_and_a_reset_link(db_session, identity)
    stub_exchange(monkeypatch)

    refused = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert refused.status_code == 401, refused.text
    client.cookies.clear()
    client.cookies.set(SESSION_COOKIE_NAME, unproved_cookie)
    assert client.get(f"{API_ROOT}/organizations/me").status_code == 200
    db_session.expire_all()
    after = _identity(db_session, "ada@example.com")
    assert after.hashed_password is not None
    assert after.password_reset_token_hash is not None
    assert _passkeys(db_session, after) != []


def test_a_refused_provider_sign_in_keeps_the_access_a_proven_password_opened(
    client: TestClient,
    master_key_header: dict[str, str],
    signup_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
    recorded_mail: RecordingTransport,
) -> None:
    """A proved address is the account's own, and still names no way into it that this sign-in proved."""
    add_member(client, master_key_header, email="ada@example.com")
    sign_up(client, email="ada@example.com", password=PASSWORD)
    token = token_in(recorded_mail.last)
    verified = client.post(f"{API_ROOT}/auth/verify-email", json={"token": token, "password": PASSWORD})
    assert verified.status_code == 200, verified.text
    proven_cookie = _signed_in_cookie(client, email="ada@example.com", password=PASSWORD)
    identity = _identity(db_session, "ada@example.com")
    _give_a_passkey_and_a_reset_link(db_session, identity)
    stub_exchange(monkeypatch)

    refused = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert refused.status_code == 401, refused.text
    client.cookies.clear()
    client.cookies.set(SESSION_COOKIE_NAME, proven_cookie)
    assert client.get(f"{API_ROOT}/organizations/me").status_code == 200
    assert len(_passkeys(db_session, identity)) == 1
    db_session.expire_all()
    assert _identity(db_session, "ada@example.com").hashed_password is not None


LINKED = "A Google account was linked to your Otari account"


def _verified_member(client: TestClient, master_key_header: dict[str, str], recorded_mail: RecordingTransport) -> None:
    """A member who signed up with a password and proved the address through the link mailed to it."""
    add_member(client, master_key_header, email="ada@example.com")
    sign_up(client, email="ada@example.com", password=PASSWORD)
    verified = client.post(
        f"{API_ROOT}/auth/verify-email", json={"token": token_in(recorded_mail.last), "password": PASSWORD}
    )
    assert verified.status_code == 200, verified.text
    client.cookies.clear()


def test_linking_a_provider_to_an_account_that_has_a_way_in_mails_its_owner_once(
    client: TestClient,
    master_key_header: dict[str, str],
    signup_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
    recorded_mail: RecordingTransport,
) -> None:
    """A link outlives a password change, so it is a change to how the account signs in like any other.

    The only account a link with no row reaches while it has a way in is one that already names the
    provider and holds no password.
    """
    add_member(client, master_key_header, email="ada@example.com")
    identity = _record_provider_without_a_link(db_session, "ada@example.com", provider="google")
    identity.email_proven_at = identity.email_verified_at
    db_session.add(identity)
    db_session.commit()
    _give_a_passkey_and_a_reset_link(db_session, identity)
    stub_exchange(monkeypatch)

    signed_in, notice = recorded_mail.sent_during(lambda: _sign_in(client))
    assert signed_in.status_code == 200, signed_in.text
    assert signed_in.json()["new_account"] is False
    assert notice.to == "ada@example.com"
    assert notice.message.subject == LINKED
    for fragment in (
        "IP address: testclient",
        "/account",
        "secure the Google account",
        "contact your Otari administrator",
    ):
        assert fragment in notice.message.text, fragment
    # A proved address keeps its passkeys, so the notice claims no removal.
    assert "removed" not in notice.message.text
    assert len(_passkeys(db_session, identity)) == 1

    before = len(recorded_mail.sent)
    assert _sign_in(client).status_code == 200
    assert len(recorded_mail.sent) == before


def test_a_link_that_removes_unproved_passkeys_says_so(
    client: TestClient,
    master_key_header: dict[str, str],
    signup_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
    recorded_mail: RecordingTransport,
) -> None:
    add_member(client, master_key_header, email="ada@example.com")
    identity = _record_provider_without_a_link(db_session, "ada@example.com", provider="google")
    _give_a_passkey_and_a_reset_link(db_session, identity)
    stub_exchange(monkeypatch)

    signed_in, notice = recorded_mail.sent_during(lambda: _sign_in(client))
    assert signed_in.status_code == 200, signed_in.text
    assert notice.message.subject == LINKED
    assert (
        "Because your email address had not been confirmed before, your passkeys have been removed."
        in notice.message.text
    )
    assert _passkeys(db_session, identity) == []


def test_a_refused_provider_sign_in_mails_nothing(
    client: TestClient,
    master_key_header: dict[str, str],
    signup_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    recorded_mail: RecordingTransport,
) -> None:
    """A refusal changes nothing about how the account signs in, so there is nothing to tell its owner."""
    _verified_member(client, master_key_header, recorded_mail)
    stub_exchange(monkeypatch)
    before = len(recorded_mail.sent)

    refused = _sign_in(client)

    assert refused.status_code == 401, refused.text
    assert len(recorded_mail.sent) == before


def test_a_link_that_is_the_accounts_first_way_in_mails_nothing(
    client: TestClient,
    master_key_header: dict[str, str],
    signup_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    recorded_mail: RecordingTransport,
) -> None:
    """Claiming an account an operator added is setting it up, the way a first reset is."""
    add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch)
    before = len(recorded_mail.sent)

    signed_in = _sign_in(client)

    assert signed_in.status_code == 200, signed_in.text
    assert signed_in.json()["new_account"] is True
    assert len(recorded_mail.sent) == before


@pytest.mark.parametrize(("provider", "label"), [("google", "Google"), ("github", "GitHub")])
def test_a_refusal_names_the_provider_the_way_it_writes_its_name(
    client: TestClient, oauth_configured: None, monkeypatch: pytest.MonkeyPatch, provider: str, label: str
) -> None:
    stub_exchange(monkeypatch, email="stranger@example.com")
    unknown = client.post(f"{API_ROOT}/auth/oauth/{provider}/callback", json={"code": "c", "state": "s"})
    stub_exchange(monkeypatch, email_verified=EmailAssertion.UNVERIFIED)
    unverified = client.post(f"{API_ROOT}/auth/oauth/{provider}/callback", json={"code": "c", "state": "s"})

    assert unknown.json()["detail"].startswith(f"That {label} account")
    assert unverified.json()["detail"].startswith(f"{label} did not confirm")


# ---------- which account a provider sign-in with no link row may reach ----------


def test_an_account_that_names_this_provider_and_holds_no_password_signs_in(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    """The cohort the lookup by address still carries signs in, and gains the link row it lacked."""
    user_id = add_member(client, master_key_header, email="ada@example.com")
    _record_provider_without_a_link(db_session, "ada@example.com", provider="google")
    stub_exchange(monkeypatch)

    signed_in = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert signed_in.status_code == 200, signed_in.text
    assert _links(db_session, user_id) == [("google", "ada-subject")]


def test_an_account_that_names_another_provider_is_refused(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    """A second method is a second account, so GitHub does not reach the account Google made."""
    user_id = add_member(client, master_key_header, email="ada@example.com")
    _record_provider_without_a_link(db_session, "ada@example.com", provider="github")
    stub_exchange(monkeypatch)

    refused = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert refused.status_code == 401, refused.text
    assert _links(db_session, user_id) == []
    assert _identity(db_session, "ada@example.com").oauth_provider == "github"


def test_an_account_holding_a_password_is_refused_a_provider_it_never_linked(
    client: TestClient,
    master_key_header: dict[str, str],
    signup_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
    recorded_mail: RecordingTransport,
) -> None:
    """A proved address is not a way into the account that holds it: the password account stays a password account."""
    user_id = add_member(client, master_key_header, email="ada@example.com")
    sign_up(client, email="ada@example.com", password=PASSWORD)
    token = token_in(recorded_mail.last)
    assert client.post(f"{API_ROOT}/auth/verify-email", json={"token": token, "password": PASSWORD}).status_code == 200
    stub_exchange(monkeypatch)

    refused = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert refused.status_code == 401, refused.text
    assert _links(db_session, user_id) == []
    kept = _identity(db_session, "ada@example.com")
    assert kept.oauth_provider is None
    assert kept.hashed_password is not None
    client.cookies.clear()
    still_signs_in = client.post(f"{API_ROOT}/auth/session", json={"email": "ada@example.com", "password": PASSWORD})
    assert still_signs_in.status_code == 200, still_signs_in.text


@pytest.mark.parametrize("open_signup", [True, False], ids=["open-signup", "admin-added"])
def test_an_account_holding_an_unverified_password_is_refused_a_provider_sign_in(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    signup_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
    open_signup: bool,
) -> None:
    """The provider asserting the address no longer takes the account over, so the password it held survives.

    Open signup opens no second door: the address already names an account, so nothing is registered afresh.
    """
    monkeypatch.setattr(test_config, "open_signup", open_signup)
    if not open_signup:
        add_member(client, master_key_header, email="ada@example.com")
    sign_up(client, email="ada@example.com", password=UNPROVEN_PASSWORD)
    stub_exchange(monkeypatch)

    refused = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert refused.status_code == 401, refused.text
    untouched = _identity(db_session, "ada@example.com")
    assert untouched.hashed_password is not None
    assert untouched.email_verified_at is None
    assert untouched.email_proven_at is None
    assert untouched.oauth_provider is None


def test_an_account_naming_no_provider_that_nobody_can_claim_is_refused(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    """A verified address, no password and no provider names no way in, so nothing says this sign-in is its owner's."""
    add_member(client, master_key_header, email="ada@example.com")
    _record_provider_without_a_link(db_session, "ada@example.com", provider=None)
    stub_exchange(monkeypatch)

    refused = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert refused.status_code == 401, refused.text
    assert _identity(db_session, "ada@example.com").oauth_provider is None


def test_an_unclaimed_account_that_names_another_provider_is_refused(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    """Naming a provider is a way in even on an account nobody has verified, so the other one is refused.

    ``sign_in_means`` answers from the password and the address stamp and never the provider, so it
    calls this account unclaimed. Admitting it would leave one account two providers signed in.
    """
    user_id = add_member(client, master_key_header, email="ada@example.com")
    _record_provider_without_a_link(db_session, "ada@example.com", provider="github", verified=False)
    stub_exchange(monkeypatch)

    refused = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert refused.status_code == 401, refused.text
    assert _links(db_session, user_id) == []
    assert _identity(db_session, "ada@example.com").oauth_provider == "github"


@pytest.mark.parametrize(("provider", "label"), [("google", "Google"), ("github", "GitHub")])
def test_a_refused_account_is_told_what_its_own_way_in_is(
    client: TestClient,
    master_key_header: dict[str, str],
    signup_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    label: str,
) -> None:
    """The person proved the address to the provider, so the refusal names what is wrong with their own account.

    The unknown-identity refusal cannot stand in for it: it says the address is
    not registered and asks an administrator to add it, and neither is true here.
    """
    add_member(client, master_key_header, email="ada@example.com")
    sign_up(client, email="ada@example.com", password=UNPROVEN_PASSWORD)
    stub_exchange(monkeypatch)

    refused = client.post(f"{API_ROOT}/auth/oauth/{provider}/callback", json={"code": "c", "state": "s"})

    assert refused.status_code == 401, refused.text
    assert refused.json()["detail"] == (
        f"The account for that address does not sign in with {label}. "
        "Sign in with its password, or reset the password if you have forgotten it or never confirmed the address."
    )


def test_the_refusal_sends_the_person_to_the_provider_their_account_uses(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    """Three reasons, three remedies, and only one of them needs a deployment operator."""
    add_member(client, master_key_header, email="ada@example.com")
    _record_provider_without_a_link(db_session, "ada@example.com", provider="github")
    stub_exchange(monkeypatch)

    refused = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert refused.json()["detail"] == (
        "The account for that address does not sign in with Google. Sign in with the provider that account uses."
    )


def test_an_account_with_no_way_in_is_told_to_ask_the_deployment_operator(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    """A passkey is not read here, so the advice names it rather than claiming the account has nothing."""
    add_member(client, master_key_header, email="ada@example.com")
    _record_provider_without_a_link(db_session, "ada@example.com", provider=None)
    stub_exchange(monkeypatch)

    refused = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "s"})

    assert refused.json()["detail"] == (
        "The account for that address does not sign in with Google. "
        "Sign in with a passkey if the account holds one, or ask whoever administers this deployment to restore it."
    )


# ---------- the terms a deployment publishes ----------

TERMS_URL = "https://example.com/terms"


@pytest.fixture
def terms_published(test_config: GatewayConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """Publish terms on the deployment TestClient serves."""
    monkeypatch.setattr(test_config, "terms_url", TERMS_URL)


def _callback(client: TestClient, *, terms_accepted: bool | None = None) -> Any:
    """Finish a stubbed Google sign-in, sending ``terms_accepted`` only when it is given."""
    body: dict[str, Any] = {"code": "c", "state": "s"}
    if terms_accepted is not None:
        body["terms_accepted"] = terms_accepted
    return client.post(f"{API_ROOT}/auth/oauth/google/callback", json=body)


def _rows(db_session: Session, model: type[Organization] | type[User] | type[OAuthIdentityLink]) -> int:
    return len(db_session.execute(select(model)).scalars().all())


@pytest.mark.parametrize("terms_accepted", [None, False], ids=["absent", "false"])
def test_open_signup_creates_no_account_through_a_provider_without_the_published_terms(
    client: TestClient,
    oauth_configured: None,
    signup_open: None,
    terms_published: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
    terms_accepted: bool | None,
) -> None:
    """The rule the signup form follows, so a provider is not a way around the terms."""
    stub_exchange(monkeypatch, email="stranger@example.com")
    failures: list[str] = []
    monkeypatch.setattr("gateway.api.routes.auth_oauth.record_auth_failure", failures.append)
    before = {model: _rows(db_session, model) for model in (Organization, User, OAuthIdentityLink)}

    response = _callback(client, terms_accepted=terms_accepted)

    assert response.status_code == 400, response.text
    assert response.json()["code"] == "terms_not_accepted"
    assert response.headers["Otari-Error-Code"] == "terms_not_accepted"
    assert SESSION_COOKIE_NAME not in response.cookies
    # The organization provisioned for the account went with it: no orphan tenancy is left behind.
    db_session.expire_all()
    assert {model: _rows(db_session, model) for model in before} == before
    # The person proved who they are, so the refusal is not counted as a failed sign-in.
    assert failures == []


def test_open_signup_records_the_terms_a_provider_sign_up_accepted(
    client: TestClient,
    oauth_configured: None,
    signup_open: None,
    terms_published: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    stub_exchange(monkeypatch, email="stranger@example.com")

    response = _callback(client, terms_accepted=True)

    assert response.status_code == 200, response.text
    assert response.json()["active_organization_id"]
    assert _identity(db_session, "stranger@example.com").terms_accepted_at is not None


def test_a_refused_provider_sign_up_can_be_finished_once_the_terms_are_accepted(
    client: TestClient,
    oauth_configured: None,
    signup_open: None,
    terms_published: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    stub_exchange(monkeypatch, email="stranger@example.com")
    organizations = _rows(db_session, Organization)

    assert _callback(client).status_code == 400
    accepted = _callback(client, terms_accepted=True)

    assert accepted.status_code == 200, accepted.text
    # One tenant, from the sign-in that kept it.
    assert _rows(db_session, Organization) == organizations + 1


def test_an_invitee_first_claim_through_a_provider_needs_the_published_terms(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    terms_published: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    """The first way in to an account an organization added needs the terms, as an invitation's first password does."""
    _invite(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch)

    refused = _callback(client)

    assert refused.status_code == 400, refused.text
    assert refused.json()["code"] == "terms_not_accepted"
    invitee = _identity(db_session, "ada@example.com")
    assert (invitee.email_verified_at, invitee.oauth_provider, invitee.terms_accepted_at) == (None, None, None)
    assert _links(db_session, str(invitee.id)) == []

    accepted = _callback(client, terms_accepted=True)

    assert accepted.status_code == 200, accepted.text
    db_session.expire_all()
    assert _identity(db_session, "ada@example.com").terms_accepted_at is not None


def test_an_invitation_accepted_without_a_password_still_needs_the_terms_at_the_provider(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    terms_published: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    """Accepting without a password records no terms, so the provider sign-in after it is still the first way in."""
    link = _invite(client, master_key_header, email="ada@example.com")["accept_link"]
    accepted = client.post(f"{API_ROOT}/invitations/accept", json={"token": link.split("token=")[1]})
    assert accepted.status_code == 200, accepted.text
    stub_exchange(monkeypatch)

    assert _callback(client).status_code == 400
    signed_in = _callback(client, terms_accepted=True)

    assert signed_in.status_code == 200, signed_in.text
    assert signed_in.json()["active_organization_id"]
    assert _identity(db_session, "ada@example.com").terms_accepted_at is not None


def test_a_linked_account_signs_in_without_the_terms_published_after_it_was_created(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    """Out of scope here: an account that never accepted terms is not asked to on a later sign-in."""
    add_member(client, master_key_header, email="ada@example.com")
    stub_exchange(monkeypatch)
    assert _sign_in(client).status_code == 200
    monkeypatch.setattr(test_config, "terms_url", TERMS_URL)

    again = _callback(client)

    assert again.status_code == 200, again.text
    assert _identity(db_session, "ada@example.com").terms_accepted_at is None


def test_an_account_this_provider_already_signs_in_needs_no_terms(
    client: TestClient,
    master_key_header: dict[str, str],
    oauth_configured: None,
    terms_published: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    """An account somebody already holds is not a new one, so its sign-in asks for no acceptance."""
    add_member(client, master_key_header, email="ada@example.com")
    accepted_at = datetime.now(UTC) - timedelta(days=7)
    identity = _record_provider_without_a_link(db_session, "ada@example.com", provider="google")
    identity.terms_accepted_at = accepted_at
    db_session.add(identity)
    db_session.commit()
    stub_exchange(monkeypatch)

    signed_in = _callback(client)

    assert signed_in.status_code == 200, signed_in.text
    db_session.expire_all()
    assert _identity(db_session, "ada@example.com").terms_accepted_at == accepted_at


def test_without_published_terms_a_provider_sign_up_records_no_acceptance(
    client: TestClient,
    oauth_configured: None,
    signup_open: None,
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    """There is no document to accept, so a ``terms_accepted`` sent anyway records nothing."""
    stub_exchange(monkeypatch, email="stranger@example.com")

    response = _callback(client, terms_accepted=True)

    assert response.status_code == 200, response.text
    assert _identity(db_session, "stranger@example.com").terms_accepted_at is None


# ---------- the state check, with nothing stubbed but the token endpoint ----------


@dataclass
class _TokenEndpoint:
    """What a stubbed token endpoint saw: each form posted, each nonce claimed, each token revoked."""

    posted: list[dict[str, str]] = field(default_factory=list)
    claimed_nonces: list[str | None] = field(default_factory=list)
    revoked: list[str] = field(default_factory=list)


def stub_token_endpoint(monkeypatch: pytest.MonkeyPatch, *, id_token_nonce: str | None = None) -> _TokenEndpoint:
    """Replace the outbound HTTP only, and return what each exchange sent and claimed.

    Patched at ``_token_request`` rather than at ``exchange_code``, which is the
    point of these tests: consuming the pending state happens *inside*
    ``exchange_code``, so stubbing that method removes the very check being
    asserted on. ``stub_exchange`` above patches even higher, at the route's own
    reference, so nothing using it can say anything about state at all.

    ``posted`` holds the form fields sent to the token endpoint, which is where
    ``code_verifier`` shows up. The ID token answers with the nonce of the state
    the exchange claimed, so apron-auth's own nonce check runs against what the
    store gave back, unless ``id_token_nonce`` names another.
    """
    endpoint = _TokenEndpoint()
    consume = oauth_service.DatabaseStateStore.consume

    async def _consume(self: Any, state_key: str) -> Any:
        pending = await consume(self, state_key)
        endpoint.claimed_nonces.append(pending.nonce if pending is not None else None)
        return pending

    async def _token_request(self: Any, data: dict[str, str]) -> dict[str, Any]:
        endpoint.posted.append(data)
        response: dict[str, Any] = {"access_token": "an-access-token", "token_type": "Bearer"}
        nonce = id_token_nonce or endpoint.claimed_nonces[-1]
        if nonce is not None:
            response["id_token"] = _unsigned_id_token(nonce=nonce, aud=self._config.client_id)
        return response

    async def _fetch_identity(self: Any, _tokens: Any) -> Any:
        return SimpleNamespace(subject="ada-subject", email="ada@example.com", name="Ada Lovelace", email_verified=True)

    async def _revoke_token(self: Any, token: Any) -> bool:
        # The library hands revocation a wrapped token; a provider's endpoint receives its value.
        endpoint.revoked.append(token.get_secret_value())
        return True

    monkeypatch.setattr(oauth_service.DatabaseStateStore, "consume", _consume)
    monkeypatch.setattr(StoredStateClient, "_token_request", _token_request)
    monkeypatch.setattr(StoredStateClient, "fetch_identity", _fetch_identity)
    monkeypatch.setattr(StoredStateClient, "revoke_token", _revoke_token)
    return endpoint


def _unsigned_id_token(**claims: Any) -> str:
    """An ID token for the nonce and claims checks; ``fetch_identity`` is stubbed above.

    Carries a future ``exp`` by default, so apron-auth's claims check (OpenID Connect
    Core section 3.1.3.7) accepts it.
    """
    base: dict[str, Any] = {
        "sub": "ada-subject",
        "exp": int((datetime.now(UTC) + timedelta(hours=1)).timestamp()),
    }

    def segment(value: dict[str, Any]) -> str:
        return urlsafe_b64encode(json.dumps(value).encode()).rstrip(b"=").decode()

    return f"{segment({'alg': 'RS256'})}.{segment({**base, **claims})}.signature"


def test_a_code_with_no_authorize_behind_it_is_refused(
    client: TestClient,
    oauth_configured: None,
    master_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The finding this table exists for: a leaked code, spent by whoever holds it.

    Before the pending-state row, the callback exchanged any well-formed code it
    was handed, so anybody who obtained a victim's unspent code could post it
    here and be handed the victim's session. There is nothing to bind it to
    unless the deployment kept a record of the flow it started.
    """
    add_member(client, master_key_header, email="ada@example.com")
    posted = stub_token_endpoint(monkeypatch).posted

    response = client.post(
        f"{API_ROOT}/auth/oauth/google/callback",
        json={"code": "a-leaked-code", "state": "never-minted-here"},
    )

    assert response.status_code == 400, response.text
    assert SESSION_COOKIE_NAME not in response.cookies
    # Refused before the code went anywhere: no token request, and a code that
    # is still the victim's to spend.
    assert posted == []


def test_a_state_is_single_use(
    client: TestClient,
    oauth_configured: None,
    master_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    add_member(client, master_key_header, email="ada@example.com")
    stub_token_endpoint(monkeypatch)
    state = client.get(f"{API_ROOT}/auth/oauth/google/authorize").json()["state"]

    first = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": state})
    replayed = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": state})

    assert first.status_code == 200, first.text
    # The row was deleted as it was claimed, so the replay matches nothing.
    assert replayed.status_code == 400


def test_a_state_minted_for_one_provider_does_not_answer_the_other(
    client: TestClient,
    oauth_configured: None,
    master_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    add_member(client, master_key_header, email="ada@example.com")
    stub_token_endpoint(monkeypatch)
    state = client.get(f"{API_ROOT}/auth/oauth/google/authorize").json()["state"]

    response = client.post(f"{API_ROOT}/auth/oauth/github/callback", json={"code": "c", "state": state})

    assert response.status_code == 400
    # The refusal rolled the claim back with the rest of the request, so the
    # callback the state was minted for still has a flow to finish.
    finished = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": state})
    assert finished.status_code == 200, finished.text


def test_the_exchange_sends_the_verifier_the_authorize_call_minted(
    client: TestClient,
    oauth_configured: None,
    master_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PKCE end to end: the challenge on the consent URL answers to the verifier sent here."""
    add_member(client, master_key_header, email="ada@example.com")
    posted = stub_token_endpoint(monkeypatch).posted
    started = client.get(f"{API_ROOT}/auth/oauth/google/authorize").json()
    query = parse_qs(urlsplit(started["authorization_url"]).query)

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": started["state"]})

    assert response.status_code == 200, response.text
    (form,) = posted
    verifier = form["code_verifier"]
    assert verifier
    # The challenge the provider was given is the SHA-256 of what the exchange
    # sent, which is what makes a code useless to anyone who did not start this.
    expected = urlsafe_b64encode(sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    assert query["code_challenge"] == [expected]
    assert query["code_challenge_method"] == ["S256"]


def test_the_exchange_checks_the_nonce_the_authorize_call_sent(
    client: TestClient,
    oauth_configured: None,
    master_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The nonce on the consent URL survives the round trip through the pending-state row."""
    add_member(client, master_key_header, email="ada@example.com")
    endpoint = stub_token_endpoint(monkeypatch)
    started = client.get(f"{API_ROOT}/auth/oauth/google/authorize").json()
    (nonce,) = parse_qs(urlsplit(started["authorization_url"]).query)["nonce"]

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": started["state"]})

    assert response.status_code == 200, response.text
    assert endpoint.claimed_nonces == [nonce]


def test_an_id_token_carrying_another_nonce_is_a_refused_sign_in(
    client: TestClient,
    oauth_configured: None,
    master_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A token response that does not answer this request is the caller's failure, not the provider's.

    That is what an injected code looks like, so it is counted with the other
    refused sign-ins rather than rendered as an outage, and the tokens it
    carried are revoked.
    """
    add_member(client, master_key_header, email="ada@example.com")
    endpoint = stub_token_endpoint(monkeypatch, id_token_nonce="a-nonce-this-deployment-never-sent")
    failures: list[str] = []
    monkeypatch.setattr("gateway.api.routes.auth_oauth.record_auth_failure", failures.append)
    state = client.get(f"{API_ROOT}/auth/oauth/google/authorize").json()["state"]

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": state})

    assert response.status_code == 400, response.text
    assert SESSION_COOKIE_NAME not in response.cookies
    assert failures == ["invalid_oauth"]
    assert endpoint.revoked == ["an-access-token"]


def test_a_google_state_minted_without_a_nonce_asks_for_a_fresh_sign_in(
    client: TestClient,
    oauth_configured: None,
    master_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    """A sign-in in flight across the upgrade is refused as a stale state, before the code is spent."""
    add_member(client, master_key_header, email="ada@example.com")
    endpoint = stub_token_endpoint(monkeypatch)
    state = client.get(f"{API_ROOT}/auth/oauth/google/authorize").json()["state"]
    db_session.execute(update(OAuthPendingState).values(nonce=None))
    db_session.commit()

    response = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": state})

    assert response.status_code == 400, response.text
    assert SESSION_COOKIE_NAME not in response.cookies
    assert endpoint.posted == []


def test_a_refused_exchange_leaves_the_state_spendable_for_the_retry(
    client: TestClient,
    oauth_configured: None,
    master_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The claim is staged on the request's transaction, so a rollback restores it.

    Same rule ``webauthn_service.consume_challenge`` documents: only a flow that
    completes retires a nonce. The code is spent at the provider either way, so
    what survives is a state the person's own retry can use, not a replayable
    one.
    """
    add_member(client, master_key_header, email="ada@example.com")
    state = client.get(f"{API_ROOT}/auth/oauth/google/authorize").json()["state"]

    async def _boom(self: Any, _data: dict[str, str]) -> Any:
        raise RuntimeError("the provider was unreachable")

    monkeypatch.setattr(StoredStateClient, "_token_request", _boom)
    failed = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": state})

    # An unreachable provider is an upstream failure, not the caller's.
    assert failed.status_code == 502
    stub_token_endpoint(monkeypatch)
    retried = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c2", "state": state})

    assert retried.status_code == 200, retried.text


def test_authorize_sets_the_flow_cookie_the_callback_requires(
    client: TestClient,
    oauth_configured: None,
) -> None:
    started = client.get(f"{API_ROOT}/auth/oauth/google/authorize")

    assert started.status_code == 200, started.text
    cookie = started.headers["set-cookie"]
    assert cookie.startswith("otari_oauth_flow_")
    assert "HttpOnly" in cookie
    assert f"Path={API_ROOT}/auth/oauth;" in cookie
    assert "samesite=lax" in cookie.lower()


def test_a_callback_from_a_browser_that_did_not_start_the_flow_is_refused(
    client: TestClient,
    oauth_configured: None,
    master_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reviewer's vector: the redirect URL, code and state both, read out of a log.

    Holding the whole redirect query is not enough, because the flow cookie
    never left the browser that called ``/authorize``. Without it the callback
    is refused before any outbound call; with a different browser's cookie it is
    refused too.
    """
    add_member(client, master_key_header, email="ada@example.com")
    posted = stub_token_endpoint(monkeypatch).posted
    started = client.get(f"{API_ROOT}/auth/oauth/google/authorize")
    state = started.json()["state"]

    client.cookies.clear()
    without = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": state})
    assert without.status_code == 400, without.text
    assert posted == []

    client.get(f"{API_ROOT}/auth/oauth/google/authorize")  # a different browser's own cookie
    other = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": state})
    assert other.status_code == 400, other.text
    assert posted == []

    # The refusals rolled the claim back, so the browser that started it can still finish.
    client.cookies.extract_cookies(started)
    finished = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": state})
    assert finished.status_code == 200, finished.text


def test_two_tabs_in_one_browser_both_finish(
    client: TestClient,
    oauth_configured: None,
    master_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The browser holds a token per live flow, under a name the state that flow sends derives.

    Two tabs is something a person does without meaning to, and a sign-in the
    browser started and then cannot finish looks like a broken product.
    """
    add_member(client, master_key_header, email="ada@example.com")
    stub_token_endpoint(monkeypatch)
    first = client.get(f"{API_ROOT}/auth/oauth/google/authorize").json()["state"]
    second = client.get(f"{API_ROOT}/auth/oauth/google/authorize").json()["state"]

    assert first != second
    earlier = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c1", "state": first})
    assert earlier.status_code == 200, earlier.text
    later = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c2", "state": second})
    assert later.status_code == 200, later.text


def test_two_tabs_that_start_together_both_finish(
    client: TestClient,
    oauth_configured: None,
    master_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Neither authorize response has landed when the other request is sent."""
    add_member(client, master_key_header, email="ada@example.com")
    stub_token_endpoint(monkeypatch)
    first = client.get(f"{API_ROOT}/auth/oauth/google/authorize")
    client.cookies.clear()
    second = client.get(f"{API_ROOT}/auth/oauth/google/authorize")
    client.cookies.extract_cookies(first)

    for started in (first, second):
        finished = client.post(
            f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": started.json()["state"]}
        )
        assert finished.status_code == 200, finished.text


def test_a_browser_that_starts_one_flow_too_many_loses_its_oldest(
    client: TestClient,
    oauth_configured: None,
    master_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cookies a browser keeps adding need a bound, and the oldest flow is the one to drop."""
    add_member(client, master_key_header, email="ada@example.com")
    posted = stub_token_endpoint(monkeypatch).posted
    # The bound takes more calls to reach than the throttle allows in a minute.
    monkeypatch.setattr(cast(FastAPI, client.app).state, "public_auth_rate_limiter", None)
    states = [client.get(f"{API_ROOT}/auth/oauth/google/authorize").json()["state"] for _ in range(MAX_LIVE_FLOWS + 1)]

    evicted = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c1", "state": states[0]})
    assert evicted.status_code == 400, evicted.text
    assert posted == []
    kept = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c2", "state": states[1]})
    assert kept.status_code == 200, kept.text


def test_a_state_the_cookie_does_not_name_is_left_to_the_library_to_refuse(
    client: TestClient,
    oauth_configured: None,
    master_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nothing here refuses first: the state travels to apron-auth with no token and it decides.

    One binding check in the flow cannot come to differ from a second one, and
    the flow the state names stays live for the browser that started it.
    """
    add_member(client, master_key_header, email="ada@example.com")
    posted = stub_token_endpoint(monkeypatch).posted
    started_elsewhere = client.get(f"{API_ROOT}/auth/oauth/google/authorize")
    elsewhere = started_elsewhere.json()["state"]
    client.cookies.clear()
    client.get(f"{API_ROOT}/auth/oauth/google/authorize")

    refused = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": elsewhere})

    assert refused.status_code == 400, refused.text
    assert posted == []
    client.cookies.clear()
    client.cookies.extract_cookies(started_elsewhere)
    finished = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": elsewhere})
    assert finished.status_code == 200, finished.text


def _flow_cookies(client: TestClient) -> list[str]:
    """The name of each flow cookie the browser holds."""
    return [cookie.name for cookie in client.cookies.jar if cookie.name.startswith("otari_oauth_flow_")]


def test_a_finished_sign_in_takes_its_own_flow_out_of_the_browser(
    client: TestClient,
    oauth_configured: None,
    master_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A redeemed flow's token can buy nothing, so the browser stops holding it."""
    add_member(client, master_key_header, email="ada@example.com")
    stub_token_endpoint(monkeypatch)
    first = client.get(f"{API_ROOT}/auth/oauth/google/authorize").json()["state"]
    (first_cookie,) = _flow_cookies(client)
    second = client.get(f"{API_ROOT}/auth/oauth/google/authorize").json()["state"]
    assert len(_flow_cookies(client)) == 2

    assert client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c1", "state": first}).status_code == 200
    assert first_cookie not in _flow_cookies(client)
    assert len(_flow_cookies(client)) == 1

    assert (
        client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c2", "state": second}).status_code == 200
    )
    assert _flow_cookies(client) == []


def test_a_flow_cookie_holding_another_token_refuses_the_sign_in_and_nothing_else(
    client: TestClient,
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale or planted cookie costs a sign-in to start again, never a failed request."""
    posted = stub_token_endpoint(monkeypatch).posted
    state = client.get(f"{API_ROOT}/auth/oauth/google/authorize").json()["state"]
    (name,) = _flow_cookies(client)
    client.cookies.clear()
    client.cookies.set(name, "a-token-this-deployment-never-minted", path=f"{API_ROOT}/auth/oauth")

    refused = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": state})

    assert refused.status_code == 400, refused.text
    assert posted == []


def test_a_state_that_carries_a_header_is_refused_like_any_unknown_state(
    client: TestClient,
    oauth_configured: None,
) -> None:
    """The callback's state is the caller's own text, and it names the cookie the callback reads."""
    refused = client.post(
        f"{API_ROOT}/auth/oauth/google/callback",
        json={"code": "c", "state": "state\r\nSet-Cookie: otari_session=planted"},
    )

    assert refused.status_code == 400, refused.text
    assert "set-cookie" not in refused.headers


def test_a_callback_stating_no_code_is_refused_rather_than_called_an_outage(
    client: TestClient,
    oauth_configured: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A callback carrying no code to redeem never reached the provider, so it is not the provider failing."""
    posted = stub_token_endpoint(monkeypatch).posted
    state = client.get(f"{API_ROOT}/auth/oauth/google/authorize").json()["state"]

    refused = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "", "state": state})

    assert refused.status_code == 400, refused.text
    assert posted == []


def test_the_refusal_does_not_say_which_way_the_state_was_wrong(
    client: TestClient,
    oauth_configured: None,
    master_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Never minted and already spent answer identically: telling them apart
    # tells an attacker their guess was in the right shape.
    #
    # The sign-in that spends the state has to succeed, which is why this puts
    # an address on the roster first: a refused identity rolls the whole
    # transaction back, and the state it claimed with it.
    add_member(client, master_key_header, email="ada@example.com")
    stub_token_endpoint(monkeypatch)
    state = client.get(f"{API_ROOT}/auth/oauth/google/authorize").json()["state"]
    signed_in = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": state})
    assert signed_in.status_code == 200, signed_in.text

    spent = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": state})
    unknown = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": "nope"})
    client.cookies.clear()
    no_cookie = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "c", "state": state})

    assert spent.status_code == unknown.status_code == no_cookie.status_code
    assert spent.json()["detail"] == unknown.json()["detail"] == no_cookie.json()["detail"]


# ---------- the redirect a provider actually lands on ----------


@pytest.mark.parametrize("provider", ["google", "github"])
def test_the_provider_redirect_path_bounces_into_the_dashboard_hash_route(client: TestClient, provider: str) -> None:
    # A redirect URI may not carry a fragment, so the provider is pointed at an
    # ordinary path and this is what turns it into the hash route the dashboard
    # renders ahead of its auth gate.
    response = client.get(f"/auth/{provider}/callback?code=the-code&state=the-state", follow_redirects=False)

    assert response.status_code == 303
    assert response.headers["location"] == (f"/sign-in/{provider}/callback?code=the-code&state=the-state")


def test_the_provider_redirect_path_carries_an_error_query_through_too(
    client: TestClient,
) -> None:
    response = client.get("/auth/google/callback?error=access_denied&state=s", follow_redirects=False)

    assert response.status_code == 303
    assert response.headers["location"] == "/sign-in/google/callback?error=access_denied&state=s"


def test_the_provider_redirect_path_works_with_no_query_at_all(client: TestClient) -> None:
    response = client.get("/auth/google/callback", follow_redirects=False)

    assert response.status_code == 303
    assert response.headers["location"] == "/sign-in/google/callback"


def test_the_provider_redirect_path_needs_no_credential(client: TestClient) -> None:
    # A person is here because a provider sent them, holding nothing.
    assert client.get("/auth/google/callback", follow_redirects=False).status_code == 303
