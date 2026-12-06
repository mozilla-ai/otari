"""The notice an account's owner is mailed when the ways it signs in change.

End to end against PostgreSQL, with real passkey ceremonies. Each change mails exactly one
notice to the account's address, saying what changed and the IP address it came from; a
refused change, and setting an account up rather than changing it, mail none; and a notice that
does not go out never fails the change.
"""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session
from sqlmodel import col

from _mail_support import RecordingTransport, configure_mail, token_in
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.models.tenancy import User, WebAuthnCredential
from gateway.services.mail import MailDeliveryError, MailEnvelope

from .test_passkey_only_accounts import (
    EMAIL,
    NEW_PASSWORD,
    ORIGIN,
    PASSWORD,
    RP_ID,
    _age_sessions,
    _member_signed_in,
    _register,
)
from .webauthn_helpers import SoftwareAuthenticator, challenge_of

# The address Starlette's TestClient reports as the caller's.
CLIENT_IP = "testclient"


@pytest.fixture
def mail_ready(test_config: GatewayConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the deployment the address TestClient serves, which passkeys and mailed links both need, and a transport."""
    monkeypatch.setattr(test_config, "public_base_url", ORIGIN)
    configure_mail(monkeypatch, test_config)


@pytest.fixture
def authenticator() -> SoftwareAuthenticator:
    return SoftwareAuthenticator(rp_id=RP_ID, origin=ORIGIN)


def _assert_notice(envelope: MailEnvelope, subject: str, *fragments: str) -> None:
    assert envelope.to == EMAIL
    assert envelope.message.subject == subject
    for fragment in (f"IP address: {CLIENT_IP}", "/account", *fragments):
        assert fragment in envelope.message.text, fragment


def test_each_change_to_how_an_account_signs_in_mails_its_owner(
    client: TestClient,
    master_key_header: dict[str, str],
    recorded_mail: RecordingTransport,
    authenticator: SoftwareAuthenticator,
    mail_ready: None,
) -> None:
    _member_signed_in(client, master_key_header, mail=recorded_mail)

    options = client.post(f"{API_ROOT}/auth/webauthn/register/options")
    created, added = recorded_mail.sent_during(
        lambda: client.post(
            f"{API_ROOT}/auth/webauthn/register",
            json={"credential": authenticator.register(challenge_of(options.json())), "name": "Work laptop"},
        )
    )
    assert created.status_code == 201, created.text
    _assert_notice(added, "A passkey was added to your North Router account", 'named "Work laptop"')

    turned_off, off_notice = recorded_mail.sent_during(lambda: client.delete(f"{API_ROOT}/auth/password"))
    assert turned_off.status_code == 204, turned_off.text
    _assert_notice(off_notice, "Password sign-in was turned off for your North Router account")

    turned_on, on_notice = recorded_mail.sent_during(
        lambda: client.put(f"{API_ROOT}/auth/password", json={"new_password": PASSWORD})
    )
    assert turned_on.status_code == 200, turned_on.text
    _assert_notice(on_notice, "A password was added to your North Router account")

    changed, change_notice = recorded_mail.sent_during(
        lambda: client.put(
            f"{API_ROOT}/auth/password", json={"current_password": PASSWORD, "new_password": NEW_PASSWORD}
        )
    )
    assert changed.status_code == 200, changed.text
    _assert_notice(change_notice, "Your North Router password was changed")

    removed, removal_notice = recorded_mail.sent_during(
        lambda: client.delete(f"{API_ROOT}/auth/webauthn/credentials/{created.json()['id']}")
    )
    assert removed.status_code == 204, removed.text
    _assert_notice(removal_notice, "A passkey was removed from your North Router account", 'named "Work laptop"')


REMOVED_PASSKEYS = (
    "Your passkeys have also been removed, because they were added before your email address was confirmed."
)


def _reset(client: TestClient, recorded_mail: RecordingTransport, new_password: str = NEW_PASSWORD) -> MailEnvelope:
    """Sign out, reset ``EMAIL``'s password through a mailed link, and answer with the one notice that sent."""
    client.cookies.clear()
    requested, link = recorded_mail.sent_during(
        lambda: client.post(f"{API_ROOT}/auth/password/reset", json={"email": EMAIL})
    )
    assert requested.status_code == 200, requested.text
    confirmed, notice = recorded_mail.sent_during(
        lambda: client.post(
            f"{API_ROOT}/auth/password/reset/confirm", json={"token": token_in(link), "new_password": new_password}
        )
    )
    assert confirmed.status_code == 204, confirmed.text
    return notice


def _passkey_count(db_session: Session) -> int:
    db_session.expire_all()
    return len(db_session.execute(select(WebAuthnCredential)).scalars().all())


@pytest.mark.parametrize("passkey_only", [False, True], ids=["with_password", "passkey_only"])
def test_a_password_reset_mails_its_owner_after_the_link_that_made_it(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    recorded_mail: RecordingTransport,
    authenticator: SoftwareAuthenticator,
    mail_ready: None,
    passkey_only: bool,
) -> None:
    """A passkey-only account that resets is changing how it signs in, not signing up.

    Accepting an invitation does not prove the mailbox, so the reset is the first proof, and the
    passkey added before it goes. The notice says so rather than leaving the owner to find it gone.
    """
    _member_signed_in(client, master_key_header, mail=recorded_mail)
    if passkey_only:
        _register(client, authenticator)
        assert client.delete(f"{API_ROOT}/auth/password").status_code == 204

    notice = _reset(client, recorded_mail)

    if passkey_only:
        _assert_notice(notice, "Your North Router password was reset", REMOVED_PASSKEYS)
        assert _passkey_count(db_session) == 0
    else:
        _assert_notice(notice, "Your North Router password was reset")
        assert "passkeys have also been removed" not in notice.message.text


def test_a_reset_of_a_proven_address_keeps_its_passkeys_and_claims_no_removal(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    recorded_mail: RecordingTransport,
    authenticator: SoftwareAuthenticator,
    mail_ready: None,
) -> None:
    _member_signed_in(client, master_key_header, mail=recorded_mail)
    _reset(client, recorded_mail)  # The first reset proves the mailbox.
    signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": EMAIL, "password": NEW_PASSWORD})
    assert signed_in.status_code == 200, signed_in.text
    _register(client, authenticator)

    notice = _reset(client, recorded_mail, new_password=PASSWORD)

    _assert_notice(notice, "Your North Router password was reset")
    assert "passkeys have also been removed" not in notice.message.text
    assert _passkey_count(db_session) == 1


def test_a_reset_of_a_password_an_unverified_address_cannot_sign_in_with_mails_nothing(
    client: TestClient,
    master_key_header: dict[str, str],
    recorded_mail: RecordingTransport,
    mail_ready: None,
) -> None:
    """A password on an address nobody verified opens no session, so the reset sets the account up.

    The person told "if it wasn't you" would be the one who just used the link.
    """
    added = client.post(
        f"{API_ROOT}/organizations/me/members", json={"email": EMAIL, "role": "member"}, headers=master_key_header
    )
    assert added.status_code == 201, added.text
    assert client.post(f"{API_ROOT}/auth/signup", json={"email": EMAIL, "password": PASSWORD}).status_code == 200
    refused = client.post(f"{API_ROOT}/auth/session", json={"email": EMAIL, "password": PASSWORD})
    assert refused.status_code != 200, refused.text

    requested, link = recorded_mail.sent_during(
        lambda: client.post(f"{API_ROOT}/auth/password/reset", json={"email": EMAIL})
    )
    assert requested.status_code == 200, requested.text
    before = len(recorded_mail.sent)
    confirmed = client.post(
        f"{API_ROOT}/auth/password/reset/confirm", json={"token": token_in(link), "new_password": NEW_PASSWORD}
    )

    assert confirmed.status_code == 204, confirmed.text
    assert len(recorded_mail.sent) == before
    signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": EMAIL, "password": NEW_PASSWORD})
    assert signed_in.status_code == 200, signed_in.text


def test_a_password_link_an_administrator_passed_on_mails_the_owner_once_redeemed(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    recorded_mail: RecordingTransport,
    monkeypatch: pytest.MonkeyPatch,
    mail_ready: None,
) -> None:
    """Where mailing the link fails, the administrator is handed it to pass on.

    Whoever redeems that link need not be the owner, which makes this the reset its owner most
    needs to hear about.
    """
    _member_signed_in(client, master_key_header, mail=recorded_mail)
    client.cookies.clear()
    account_id = db_session.execute(select(User).where(col(User.email) == EMAIL)).scalar_one().id

    deliver = recorded_mail.deliver

    def refuse(envelope: MailEnvelope) -> None:
        raise MailDeliveryError("the mail server is down")

    monkeypatch.setattr(recorded_mail, "deliver", refuse)
    issued = client.post(f"{API_ROOT}/admin/users/{account_id}/password-link", headers=master_key_header)
    monkeypatch.setattr(recorded_mail, "deliver", deliver)
    assert issued.status_code == 201, issued.text
    assert issued.json()["mail_sent"] is False
    token = issued.json()["link"].rsplit("token=", 1)[-1]

    confirmed, notice = recorded_mail.sent_during(
        lambda: client.post(
            f"{API_ROOT}/auth/password/reset/confirm", json={"token": token, "new_password": NEW_PASSWORD}
        )
    )

    assert confirmed.status_code == 204, confirmed.text
    _assert_notice(notice, "Your North Router password was reset", "You have been signed out of existing sessions.")


def test_a_refused_change_mails_nothing(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    recorded_mail: RecordingTransport,
    authenticator: SoftwareAuthenticator,
    mail_ready: None,
) -> None:
    _member_signed_in(client, master_key_header, mail=recorded_mail)
    signed_in = len(recorded_mail.sent)

    # No passkey yet, so password sign-in is the last way in.
    assert client.delete(f"{API_ROOT}/auth/password").status_code == 409
    assert len(recorded_mail.sent) == signed_in
    passkey = _register(client, authenticator)
    before = len(recorded_mail.sent)

    # A name the account already uses is refused before anything is stored.
    second = SoftwareAuthenticator(rp_id=authenticator.rp_id, origin=authenticator.origin)
    options = client.post(f"{API_ROOT}/auth/webauthn/register/options")
    clash = client.post(
        f"{API_ROOT}/auth/webauthn/register",
        json={"credential": second.register(challenge_of(options.json())), "name": passkey["name"]},
    )
    assert clash.status_code == 409, clash.text

    # A session with no recent proof is refused every change.
    _age_sessions(db_session)
    assert client.delete(f"{API_ROOT}/auth/password").status_code == 403
    assert client.delete(f"{API_ROOT}/auth/webauthn/credentials/{passkey['id']}").status_code == 403
    wrong = client.put(f"{API_ROOT}/auth/password", json={"current_password": "not-it", "new_password": NEW_PASSWORD})
    assert wrong.status_code == 400, wrong.text

    assert len(recorded_mail.sent) == before


def test_claiming_the_deployment_is_setup_and_mails_nothing_but_a_later_change_does(
    client: TestClient,
    master_key_header: dict[str, str],
    recorded_mail: RecordingTransport,
    mail_ready: None,
) -> None:
    assert client.get(f"{API_ROOT}/organizations/me", headers=master_key_header).status_code == 200
    claimed = client.put(
        f"{API_ROOT}/auth/password", headers=master_key_header, json={"email": EMAIL, "new_password": PASSWORD}
    )
    assert claimed.status_code == 200, claimed.text
    assert recorded_mail.sent == []

    changed, notice = recorded_mail.sent_during(
        lambda: client.put(f"{API_ROOT}/auth/password", headers=master_key_header, json={"new_password": NEW_PASSWORD})
    )
    assert changed.status_code == 200, changed.text
    _assert_notice(notice, "Your North Router password was changed")


def test_a_change_stands_when_its_notice_does_not_go_out(
    client: TestClient,
    master_key_header: dict[str, str],
    recorded_mail: RecordingTransport,
    authenticator: SoftwareAuthenticator,
    monkeypatch: pytest.MonkeyPatch,
    mail_ready: None,
) -> None:
    _member_signed_in(client, master_key_header, mail=recorded_mail)
    passkey = _register(client, authenticator)

    def refuse(envelope: MailEnvelope) -> None:
        raise MailDeliveryError("the mail server is down")

    monkeypatch.setattr(recorded_mail, "deliver", refuse)

    assert client.delete(f"{API_ROOT}/auth/password").status_code == 204
    profile = client.get(f"{API_ROOT}/auth/profile")
    assert profile.status_code == 200, profile.text
    assert profile.json()["has_password"] is False
    assert client.put(f"{API_ROOT}/auth/password", json={"new_password": PASSWORD}).status_code == 200
    assert client.delete(f"{API_ROOT}/auth/webauthn/credentials/{passkey['id']}").status_code == 204
