"""Passkey-only accounts, and the recent proof a change to an account's sign-in methods needs.

End to end against PostgreSQL, with real ceremonies (``webauthn_helpers``). What is under
test is ``AccountSecurityService`` through its routes: password sign-in can be turned off
once a passkey can sign the account in, the account keeps at least one way in, a change to
how it signs in needs a session that was started or re-proved recently, and an emailed reset
link is how a passwordless account that lost its passkeys gets back in.
"""

from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.orm import Session

from _mail_support import RecordingTransport, configure_mail, token_in
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.core.error_codes import ERROR_CODE_HEADER, LAST_SIGN_IN_METHOD, REAUTHENTICATION_REQUIRED
from gateway.rate_limit import RateLimiter
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME

from .webauthn_helpers import SoftwareAuthenticator, challenge_of

ORIGIN = "http://testserver"
RP_ID = "testserver"
PASSWORD = "a-real-password"  # pragma: allowlist secret
NEW_PASSWORD = "a-recovered-password"  # pragma: allowlist secret
EMAIL = "ada@example.com"


@pytest.fixture
def passkeys_configured(test_config: GatewayConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the deployment's relying party at the address TestClient serves."""
    monkeypatch.setattr(test_config, "public_base_url", ORIGIN)


@pytest.fixture
def authenticator() -> SoftwareAuthenticator:
    return SoftwareAuthenticator(rp_id=RP_ID, origin=ORIGIN)


def _member_signed_in(
    client: TestClient,
    master_key_header: dict[str, str],
    email: str = EMAIL,
    *,
    mail: RecordingTransport | None = None,
) -> None:
    """Invite a member, accept with a password, and sign in with it, leaving the cookie on ``client``.

    With mail configured the invitation is mailed rather than handed back, so ``mail`` is where
    its link is read from.
    """
    invited = client.post(
        f"{API_ROOT}/organizations/me/member-invitations",
        json={"email": email, "role": "member"},
        headers=master_key_header,
    )
    assert invited.status_code == 201, invited.text
    token = token_in(mail.last) if mail is not None else invited.json()["accept_link"].split("token=")[1]
    accepted = client.post(f"{API_ROOT}/invitations/accept", json={"token": token, "password": PASSWORD})
    assert accepted.status_code == 200, accepted.text
    client.cookies.clear()
    signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": email, "password": PASSWORD})
    assert signed_in.status_code == 200, signed_in.text


def _register(client: TestClient, authenticator: SoftwareAuthenticator) -> dict[str, Any]:
    options = client.post(f"{API_ROOT}/auth/webauthn/register/options")
    assert options.status_code == 200, options.text
    created = client.post(
        f"{API_ROOT}/auth/webauthn/register",
        json={"credential": authenticator.register(challenge_of(options.json()))},
    )
    assert created.status_code == 201, created.text
    result: dict[str, Any] = created.json()
    return result


def _passkey_sign_in(client: TestClient, authenticator: SoftwareAuthenticator) -> Any:
    options = client.post(f"{API_ROOT}/auth/webauthn/authenticate/options")
    assert options.status_code == 200, options.text
    assertion = authenticator.authenticate(challenge_of(options.json()))
    return client.post(f"{API_ROOT}/auth/webauthn/authenticate", json={"credential": assertion})


def _age_sessions(db_session: Session, minutes: int = 10) -> None:
    """Make every session look as though it was signed in to ``minutes`` ago and never re-proved."""
    db_session.execute(
        text("UPDATE dashboard_sessions SET created_at = :at, reauthenticated_at = NULL"),
        {"at": datetime.now(UTC) - timedelta(minutes=minutes)},
    )
    db_session.commit()


def _assert_reauthentication_required(response: Any) -> None:
    assert response.status_code == 403, response.text
    assert response.headers[ERROR_CODE_HEADER] == REAUTHENTICATION_REQUIRED


def test_a_fresh_sign_in_is_recent_enough_to_add_a_passkey(
    client: TestClient,
    master_key_header: dict[str, str],
    authenticator: SoftwareAuthenticator,
    passkeys_configured: None,
) -> None:
    _member_signed_in(client, master_key_header)

    passkey = _register(client, authenticator)

    assert passkey["is_usable"] is True


def test_ceremonies_require_user_verification(
    client: TestClient,
    master_key_header: dict[str, str],
    passkeys_configured: None,
) -> None:
    """The options ask for it, and an answer without it is refused whatever the options said."""
    _member_signed_in(client, master_key_header)
    options = client.post(f"{API_ROOT}/auth/webauthn/register/options")
    assert options.json()["authenticatorSelection"]["userVerification"] == "required"
    sign_in_options = client.post(f"{API_ROOT}/auth/webauthn/authenticate/options")
    assert sign_in_options.json()["userVerification"] == "required"

    no_pin = SoftwareAuthenticator(rp_id=RP_ID, origin=ORIGIN, user_verified=False)
    refused = client.post(
        f"{API_ROOT}/auth/webauthn/register",
        json={"credential": no_pin.register(challenge_of(options.json()))},
    )
    assert refused.status_code == 400, refused.text

    verified = SoftwareAuthenticator(rp_id=RP_ID, origin=ORIGIN)
    _register(client, verified)
    verified.user_verified = False
    assert _passkey_sign_in(client, verified).status_code == 401


def test_an_old_session_must_reauthenticate_before_adding_a_passkey(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    authenticator: SoftwareAuthenticator,
    passkeys_configured: None,
) -> None:
    _member_signed_in(client, master_key_header)
    _age_sessions(db_session)

    _assert_reauthentication_required(client.post(f"{API_ROOT}/auth/webauthn/register/options"))

    wrong = client.post(f"{API_ROOT}/auth/password/reauthenticate", json={"current_password": "not-it-at-all"})
    assert wrong.status_code == 400, wrong.text
    # A wrong password is not a sign-out: the session still authenticates.
    assert client.get(f"{API_ROOT}/auth/profile").status_code == 200
    _assert_reauthentication_required(client.post(f"{API_ROOT}/auth/webauthn/register/options"))

    right = client.post(f"{API_ROOT}/auth/password/reauthenticate", json={"current_password": PASSWORD})
    assert right.status_code == 204, right.text

    _register(client, authenticator)


def test_a_passkey_reauthenticates_a_session_and_the_options_name_only_the_callers_passkeys(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    authenticator: SoftwareAuthenticator,
    passkeys_configured: None,
) -> None:
    _member_signed_in(client, master_key_header)
    passkey = _register(client, authenticator)
    _age_sessions(db_session)
    _assert_reauthentication_required(client.delete(f"{API_ROOT}/auth/webauthn/credentials/{passkey['id']}"))

    options = client.post(f"{API_ROOT}/auth/webauthn/reauthenticate/options")
    assert options.status_code == 200, options.text
    assert [entry["id"] for entry in options.json()["allowCredentials"]] == [authenticator.credential_id_b64]
    assert options.json()["userVerification"] == "required"
    proved = client.post(
        f"{API_ROOT}/auth/webauthn/reauthenticate",
        json={"credential": authenticator.authenticate(challenge_of(options.json()))},
    )
    assert proved.status_code == 204, proved.text

    removed = client.delete(f"{API_ROOT}/auth/webauthn/credentials/{passkey['id']}")
    assert removed.status_code == 204, removed.text


def test_another_accounts_passkey_does_not_reauthenticate_a_session(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    passkeys_configured: None,
) -> None:
    eve_key = SoftwareAuthenticator(rp_id=RP_ID, origin=ORIGIN)
    _member_signed_in(client, master_key_header, email="eve@example.com")
    _register(client, eve_key)

    ada_key = SoftwareAuthenticator(rp_id=RP_ID, origin=ORIGIN)
    _member_signed_in(client, master_key_header)
    _register(client, ada_key)
    _age_sessions(db_session)

    options = client.post(f"{API_ROOT}/auth/webauthn/reauthenticate/options")
    assert options.status_code == 200, options.text
    refused = client.post(
        f"{API_ROOT}/auth/webauthn/reauthenticate",
        json={"credential": eve_key.authenticate(challenge_of(options.json()))},
    )

    assert refused.status_code == 400, refused.text
    assert client.get(f"{API_ROOT}/auth/profile").status_code == 200
    _assert_reauthentication_required(client.post(f"{API_ROOT}/auth/webauthn/register/options"))


def test_password_sign_in_turns_off_once_a_passkey_can_sign_in(
    client: TestClient,
    master_key_header: dict[str, str],
    authenticator: SoftwareAuthenticator,
    passkeys_configured: None,
) -> None:
    _member_signed_in(client, master_key_header)
    elsewhere = client.cookies.get(SESSION_COOKIE_NAME)
    client.cookies.clear()
    assert client.post(f"{API_ROOT}/auth/session", json={"email": EMAIL, "password": PASSWORD}).status_code == 200
    _register(client, authenticator)

    removed = client.delete(f"{API_ROOT}/auth/password")
    assert removed.status_code == 204, removed.text

    # The caller stays signed in; the other session ends with the password it may have used.
    profile = client.get(f"{API_ROOT}/auth/profile")
    assert profile.status_code == 200
    assert profile.json()["has_password"] is False
    client.cookies.clear()
    assert elsewhere is not None
    client.cookies.set(SESSION_COOKIE_NAME, elsewhere)
    assert client.get(f"{API_ROOT}/auth/profile").status_code == 401

    client.cookies.clear()
    assert client.post(f"{API_ROOT}/auth/session", json={"email": EMAIL, "password": PASSWORD}).status_code == 401
    assert _passkey_sign_in(client, authenticator).status_code == 200


def test_password_sign_in_stays_on_without_a_passkey(
    client: TestClient,
    master_key_header: dict[str, str],
    passkeys_configured: None,
) -> None:
    _member_signed_in(client, master_key_header)

    refused = client.delete(f"{API_ROOT}/auth/password")

    assert refused.status_code == 409, refused.text
    assert refused.headers[ERROR_CODE_HEADER] == LAST_SIGN_IN_METHOD
    assert client.get(f"{API_ROOT}/auth/profile").json()["has_password"] is True


def test_turning_password_sign_in_off_ends_the_accounts_access_tokens(
    client: TestClient,
    master_key_header: dict[str, str],
    authenticator: SoftwareAuthenticator,
    passkeys_configured: None,
) -> None:
    """A token minted by whoever held the password does not outlive it, as with a password change."""
    _member_signed_in(client, master_key_header)
    minted = client.post(f"{API_ROOT}/auth/access-tokens", json={"name": "agent"})
    assert minted.status_code == 201, minted.text
    bearer = {"Authorization": f"Bearer {minted.json()['token']}"}
    assert client.get(f"{API_ROOT}/organizations/me", headers=bearer).status_code == 200
    _register(client, authenticator)

    assert client.delete(f"{API_ROOT}/auth/password").status_code == 204

    assert client.get(f"{API_ROOT}/organizations/me", headers=bearer).status_code == 401


def test_a_sessions_password_checks_are_throttled_per_account_from_any_address(
    client: TestClient,
    master_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stolen cookie works from any address, so spreading guesses over addresses gains nothing.

    Re-authentication and a password change share the account's budget, so one cannot be used to
    go on guessing once the other is spent.
    """
    _member_signed_in(client, master_key_header)
    cookie = client.cookies.get(SESSION_COOKIE_NAME)
    assert cookie is not None
    monkeypatch.setattr(cast(FastAPI, client.app).state, "public_auth_rate_limiter", RateLimiter(2))

    def from_address(last_octet: int) -> TestClient:
        elsewhere = TestClient(client.app, client=(f"203.0.113.{last_octet}", 50000))
        # On the running app's event loop, which its database pool is bound to; a client of its
        # own would start a loop per request.
        elsewhere.portal = client.portal
        elsewhere.cookies.set(SESSION_COOKIE_NAME, cookie)
        return elsewhere

    wrong = {"current_password": "not-it-at-all"}
    for octet in (1, 2):
        guessed = from_address(octet).post(f"{API_ROOT}/auth/password/reauthenticate", json=wrong)
        assert guessed.status_code == 400, guessed.text

    throttled = from_address(3).post(f"{API_ROOT}/auth/password/reauthenticate", json={"current_password": PASSWORD})
    assert throttled.status_code == 429, throttled.text
    changed = from_address(4).put(
        f"{API_ROOT}/auth/password", json={"current_password": PASSWORD, "new_password": NEW_PASSWORD}
    )
    assert changed.status_code == 429, changed.text
    # Throttled, not signed out, and the password is unchanged.
    assert from_address(5).get(f"{API_ROOT}/auth/profile").status_code == 200
    client.cookies.clear()
    assert client.post(f"{API_ROOT}/auth/session", json={"email": EMAIL, "password": PASSWORD}).status_code == 200


def test_turning_password_sign_in_off_needs_a_recent_proof(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    authenticator: SoftwareAuthenticator,
    passkeys_configured: None,
) -> None:
    _member_signed_in(client, master_key_header)
    _register(client, authenticator)
    _age_sessions(db_session)

    _assert_reauthentication_required(client.delete(f"{API_ROOT}/auth/password"))


def test_the_last_way_in_of_a_passwordless_account_cannot_be_removed(
    client: TestClient,
    master_key_header: dict[str, str],
    authenticator: SoftwareAuthenticator,
    passkeys_configured: None,
) -> None:
    _member_signed_in(client, master_key_header)
    only = _register(client, authenticator)
    assert client.delete(f"{API_ROOT}/auth/password").status_code == 204

    refused = client.delete(f"{API_ROOT}/auth/webauthn/credentials/{only['id']}")
    assert refused.status_code == 409, refused.text
    assert refused.headers[ERROR_CODE_HEADER] == LAST_SIGN_IN_METHOD

    second = _register(client, SoftwareAuthenticator(rp_id=RP_ID, origin=ORIGIN))
    assert client.delete(f"{API_ROOT}/auth/webauthn/credentials/{only['id']}").status_code == 204
    assert client.delete(f"{API_ROOT}/auth/webauthn/credentials/{second['id']}").status_code == 409


def test_a_passkey_this_deployment_cannot_verify_can_always_be_removed(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
    authenticator: SoftwareAuthenticator,
    passkeys_configured: None,
) -> None:
    """An orphan signs nobody in, so removing it takes no way in away."""
    _member_signed_in(client, master_key_header)
    orphan = _register(client, authenticator)
    assert client.delete(f"{API_ROOT}/auth/password").status_code == 204
    monkeypatch.setattr(test_config, "webauthn_rp_id", "elsewhere.example")
    monkeypatch.setattr(test_config, "webauthn_allowed_origins", ["https://elsewhere.example"])

    assert client.delete(f"{API_ROOT}/auth/webauthn/credentials/{orphan['id']}").status_code == 204


def test_the_deployment_operators_password_cannot_be_turned_off(
    client: TestClient,
    master_key_header: dict[str, str],
    authenticator: SoftwareAuthenticator,
    passkeys_configured: None,
) -> None:
    """Its password is what keeps master-key sign-in retired."""
    claimed = client.put(
        f"{API_ROOT}/auth/password",
        json={"email": "operator@example.com", "new_password": PASSWORD},
        headers=master_key_header,
    )
    assert claimed.status_code == 200, claimed.text
    signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": "operator@example.com", "password": PASSWORD})
    assert signed_in.status_code == 200, signed_in.text
    _register(client, authenticator)

    refused = client.delete(f"{API_ROOT}/auth/password")

    assert refused.status_code == 409, refused.text
    assert refused.headers.get(ERROR_CODE_HEADER) != LAST_SIGN_IN_METHOD
    assert client.get(f"{API_ROOT}/auth/profile").json()["has_password"] is True


def test_an_emailed_reset_link_restores_a_passwordless_account(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
    recorded_mail: RecordingTransport,
    authenticator: SoftwareAuthenticator,
    passkeys_configured: None,
) -> None:
    """Lost every passkey with password sign-in off: the mailbox is the way back in."""
    configure_mail(monkeypatch, test_config)
    _member_signed_in(client, master_key_header, mail=recorded_mail)
    _register(client, authenticator)
    assert client.delete(f"{API_ROOT}/auth/password").status_code == 204
    client.cookies.clear()

    requested = client.post(f"{API_ROOT}/auth/password/reset", json={"email": EMAIL})
    assert requested.status_code == 200, requested.text
    # The message says how the account signs in, so somebody who still holds the passkey uses it.
    assert "Sign in the way you did before, with a provider or a passkey" in recorded_mail.last.message.text
    confirmed = client.post(
        f"{API_ROOT}/auth/password/reset/confirm",
        json={"token": token_in(recorded_mail.last), "new_password": NEW_PASSWORD},
    )
    assert confirmed.status_code == 204, confirmed.text

    signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": EMAIL, "password": NEW_PASSWORD})
    assert signed_in.status_code == 200, signed_in.text
    assert client.cookies.get(SESSION_COOKIE_NAME)


def test_a_passwordless_account_needs_a_recent_proof_to_gain_a_password(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    authenticator: SoftwareAuthenticator,
    passkeys_configured: None,
) -> None:
    _member_signed_in(client, master_key_header)
    _register(client, authenticator)
    assert client.delete(f"{API_ROOT}/auth/password").status_code == 204
    _age_sessions(db_session)

    _assert_reauthentication_required(client.put(f"{API_ROOT}/auth/password", json={"new_password": NEW_PASSWORD}))

    options = client.post(f"{API_ROOT}/auth/webauthn/reauthenticate/options")
    assert (
        client.post(
            f"{API_ROOT}/auth/webauthn/reauthenticate",
            json={"credential": authenticator.authenticate(challenge_of(options.json()))},
        ).status_code
        == 204
    )
    restored = client.put(f"{API_ROOT}/auth/password", json={"new_password": NEW_PASSWORD})
    assert restored.status_code == 200, restored.text


def test_a_passwordless_account_needs_a_recent_proof_to_delete_itself(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    authenticator: SoftwareAuthenticator,
    passkeys_configured: None,
) -> None:
    _member_signed_in(client, master_key_header)
    _register(client, authenticator)
    assert client.delete(f"{API_ROOT}/auth/password").status_code == 204
    _age_sessions(db_session)

    _assert_reauthentication_required(
        client.request("DELETE", f"{API_ROOT}/auth/account", json={"confirm_email": EMAIL})
    )


def test_reauthentication_options_need_a_passkey_to_ask_for(
    client: TestClient,
    master_key_header: dict[str, str],
    passkeys_configured: None,
) -> None:
    _member_signed_in(client, master_key_header)

    refused = client.post(f"{API_ROOT}/auth/webauthn/reauthenticate/options")

    assert refused.status_code == 400, refused.text
