"""Password reset: request a link, then complete it with the token it carries.

Unit rather than integration, the same reasoning ``test_password_sign_in.py``
gives. Mail is recorded rather than delivered, so a reset link is read from the
message the deployment sent.
"""

import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from httpx2 import Response
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import sessionmaker
from sqlmodel import col

from _mail_support import MAIL_CONFIGURED, RecordingTransport, token_in
from _roster_support import SeededMember, invited_identity_for_the_operator, seed_member_for_the_operator
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.main import create_app
from gateway.models.tenancy import DashboardSession, User, WebAuthnCredential
from gateway.repositories.tenancy.user_repository import UserRepository
from gateway.services.password_service import hash_password_async
from gateway.services.tenancy import user_service

MASTER_KEY = "sk-test-master"
PASSWORD = "a-real-password"  # pragma: allowlist secret
NEW_PASSWORD = "a-recovered-password"  # pragma: allowlist secret


def _config(tmp_path: Path, **overrides: object) -> GatewayConfig:
    fields: dict[str, object] = {
        "database_url": f"sqlite:///{tmp_path / 'reset-test.db'}",
        "master_key": MASTER_KEY,
        "require_pricing": False,
        **MAIL_CONFIGURED,
        "public_base_url": "https://gw.example.com",
    }
    fields.update(overrides)
    return GatewayConfig(**fields)  # type: ignore[arg-type]


def _client(tmp_path: Path, **overrides: object) -> TestClient:
    return TestClient(create_app(_config(tmp_path, **overrides)))


def _seed_member(client: TestClient, tmp_path: Path, *, email: str) -> SeededMember:
    """Put a member in the operator's organization, holding the address and no way to sign in.

    That is what a reset claims, and the state every admission leaves behind
    until somebody proves the address.
    """
    return seed_member_for_the_operator(
        client, {"Otari-Key": MASTER_KEY}, f"sqlite:///{tmp_path / 'reset-test.db'}", email=email
    )


def _claimed_and_verified(client: TestClient, tmp_path: Path, mail: RecordingTransport, *, email: str) -> None:
    """Get an identity recorded, signed up, and verified, ready to sign in."""
    _seed_member(client, tmp_path, email=email)

    signup = client.post(f"{API_ROOT}/auth/signup", json={"email": email, "password": PASSWORD})
    assert signup.status_code == 200, signup.text
    token = token_in(mail.last)
    assert client.post(f"{API_ROOT}/auth/verify-email", json={"token": token, "password": PASSWORD}).status_code == 200


def _request_reset(client: TestClient, mail: RecordingTransport, *, email: str) -> tuple[int, int]:
    """The request's status, and how many messages it sent, for a test about whether it mails at all."""
    before = len(mail.sent)
    response = client.post(f"{API_ROOT}/auth/password/reset", json={"email": email})
    return response.status_code, len(mail.sent) - before


def _reset_token(client: TestClient, mail: RecordingTransport, *, email: str) -> str:
    """Request a reset and return the token out of the one message it sent."""
    response, envelope = mail.sent_during(lambda: client.post(f"{API_ROOT}/auth/password/reset", json={"email": email}))
    assert response.status_code == 200, response.text
    return token_in(envelope)


def _sessions(tmp_path: Path, db_name: str) -> list[DashboardSession]:
    engine = create_engine(f"sqlite:///{tmp_path / db_name}")
    with sessionmaker(bind=engine)() as session:
        return list(session.execute(select(DashboardSession)).scalars().all())


def test_reset_round_trips_end_to_end(tmp_path: Path, recorded_mail: RecordingTransport) -> None:
    with _client(tmp_path) as client:
        _claimed_and_verified(client, tmp_path, recorded_mail, email="ada@example.com")

        token = _reset_token(client, recorded_mail, email="ada@example.com")

        confirmed = client.post(
            f"{API_ROOT}/auth/password/reset/confirm", json={"token": token, "new_password": NEW_PASSWORD}
        )
        assert confirmed.status_code == 204, confirmed.text

        assert (
            client.post(
                f"{API_ROOT}/auth/session", json={"email": "ada@example.com", "password": NEW_PASSWORD}
            ).status_code
            == 200
        )
        assert (
            client.post(f"{API_ROOT}/auth/session", json={"email": "ada@example.com", "password": PASSWORD}).status_code
            == 401
        )


def test_reset_works_before_the_address_is_verified(tmp_path: Path, recorded_mail: RecordingTransport) -> None:
    """Forgetting a password predates ever verifying it."""
    with _client(tmp_path) as client:
        _seed_member(client, tmp_path, email="ada@example.com")
        signup = client.post(f"{API_ROOT}/auth/signup", json={"email": "ada@example.com", "password": PASSWORD})
        assert signup.status_code == 200

        token = _reset_token(client, recorded_mail, email="ada@example.com")

        confirmed = client.post(
            f"{API_ROOT}/auth/password/reset/confirm", json={"token": token, "new_password": NEW_PASSWORD}
        )
        assert confirmed.status_code == 204, confirmed.text


def test_reset_revokes_the_identity_s_other_sessions(tmp_path: Path, recorded_mail: RecordingTransport) -> None:
    with _client(tmp_path) as client:
        _claimed_and_verified(client, tmp_path, recorded_mail, email="ada@example.com")
        assert (
            client.post(f"{API_ROOT}/auth/session", json={"email": "ada@example.com", "password": PASSWORD}).status_code
            == 200
        )

        token = _reset_token(client, recorded_mail, email="ada@example.com")
        client.post(f"{API_ROOT}/auth/password/reset/confirm", json={"token": token, "new_password": NEW_PASSWORD})

    assert _sessions(tmp_path, "reset-test.db") == []


def test_a_reused_reset_token_is_refused(tmp_path: Path, recorded_mail: RecordingTransport) -> None:
    """The concrete fix over the platform's stateless reset JWT: single use, enforced."""
    with _client(tmp_path) as client:
        _claimed_and_verified(client, tmp_path, recorded_mail, email="ada@example.com")
        token = _reset_token(client, recorded_mail, email="ada@example.com")

        first = client.post(
            f"{API_ROOT}/auth/password/reset/confirm", json={"token": token, "new_password": NEW_PASSWORD}
        )
        assert first.status_code == 204

        second = client.post(
            f"{API_ROOT}/auth/password/reset/confirm", json={"token": token, "new_password": "yet-another-password"}
        )
        assert second.status_code == 400


def test_an_unknown_reset_token_is_refused(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        response = client.post(
            f"{API_ROOT}/auth/password/reset/confirm", json={"token": "not-a-real-token", "new_password": NEW_PASSWORD}
        )
        assert response.status_code == 400


def test_an_expired_reset_token_is_refused(tmp_path: Path, recorded_mail: RecordingTransport) -> None:
    with _client(tmp_path) as client:
        _claimed_and_verified(client, tmp_path, recorded_mail, email="ada@example.com")
        token = _reset_token(client, recorded_mail, email="ada@example.com")

    engine = create_engine(f"sqlite:///{tmp_path / 'reset-test.db'}")
    with engine.begin() as connection:
        connection.execute(
            text('UPDATE "user" SET password_reset_token_expires_at = :expired WHERE email = :email'),
            {"expired": (datetime.now(UTC) - timedelta(hours=1)).isoformat(), "email": "ada@example.com"},
        )

    with _client(tmp_path) as client:
        response = client.post(
            f"{API_ROOT}/auth/password/reset/confirm", json={"token": token, "new_password": NEW_PASSWORD}
        )
        assert response.status_code == 400


def test_a_reset_token_is_refused_once_the_identity_is_deactivated(
    tmp_path: Path, recorded_mail: RecordingTransport
) -> None:
    """A live token must not outlive the account it was issued to.

    Matches ``authenticate``'s own ``is_active`` check: deactivating someone
    has to end every road back in, not just sign-in.
    """
    with _client(tmp_path) as client:
        _claimed_and_verified(client, tmp_path, recorded_mail, email="ada@example.com")
        token = _reset_token(client, recorded_mail, email="ada@example.com")

    engine = create_engine(f"sqlite:///{tmp_path / 'reset-test.db'}")
    with engine.begin() as connection:
        connection.execute(text('UPDATE "user" SET is_active = 0 WHERE email = :email'), {"email": "ada@example.com"})

    with _client(tmp_path) as client:
        response = client.post(
            f"{API_ROOT}/auth/password/reset/confirm", json={"token": token, "new_password": NEW_PASSWORD}
        )
        assert response.status_code == 400


def _account_id(client: TestClient, *, email: str) -> str:
    accounts = client.get(f"{API_ROOT}/admin/users", headers={"Otari-Key": MASTER_KEY}).json()["data"]
    return str(next(row["id"] for row in accounts if row["email"] == email))


def test_a_reset_link_minted_before_deactivation_stays_dead_after_reactivation(
    tmp_path: Path, recorded_mail: RecordingTransport
) -> None:
    """Deactivating an account clears its pending links, so reactivating it does not bring one back."""
    with _client(tmp_path) as client:
        _claimed_and_verified(client, tmp_path, recorded_mail, email="ada@example.com")
        token = _reset_token(client, recorded_mail, email="ada@example.com")
        account_id = _account_id(client, email="ada@example.com")
        for is_active in (False, True):
            changed = client.patch(
                f"{API_ROOT}/admin/users/{account_id}", json={"is_active": is_active}, headers={"Otari-Key": MASTER_KEY}
            )
            assert changed.status_code == 200, changed.text

        response = client.post(
            f"{API_ROOT}/auth/password/reset/confirm", json={"token": token, "new_password": NEW_PASSWORD}
        )

        assert response.status_code == 400


def test_a_password_change_elsewhere_invalidates_an_outstanding_reset_token(
    tmp_path: Path, recorded_mail: RecordingTransport
) -> None:
    """A reset token minted before a password change has no reason to survive it.

    Without this, a reset link generated and then overtaken by a change
    through another channel (the operator recovers the account before the
    link is opened, an ordinary self-service change) would still work,
    letting whoever holds it undo the change.
    """
    with _client(tmp_path) as client:
        _claimed_and_verified(client, tmp_path, recorded_mail, email="ada@example.com")
        token = _reset_token(client, recorded_mail, email="ada@example.com")

        # The account owner changes their password through the ordinary,
        # session-authenticated channel while the reset link is still live.
        signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": "ada@example.com", "password": PASSWORD})
        assert signed_in.status_code == 200
        changed = client.put(
            f"{API_ROOT}/auth/password",
            json={"current_password": PASSWORD, "new_password": "an-unrelated-change"},
        )
        assert changed.status_code == 200, changed.text

        confirmed = client.post(
            f"{API_ROOT}/auth/password/reset/confirm", json={"token": token, "new_password": NEW_PASSWORD}
        )
        assert confirmed.status_code == 400


def test_request_reset_is_enumeration_safe(tmp_path: Path, recorded_mail: RecordingTransport) -> None:
    with _client(tmp_path) as client:
        _claimed_and_verified(client, tmp_path, recorded_mail, email="ada@example.com")

        known_status, known_sent = _request_reset(client, recorded_mail, email="ada@example.com")
        unknown_status, unknown_sent = _request_reset(client, recorded_mail, email="nobody@example.com")

        assert known_status == unknown_status == 200
        assert (known_sent, unknown_sent) == (1, 0)


@pytest.mark.parametrize(("route", "body"), [("/auth/password/reset", "email"), ("/auth/resend-verification", "email")])
def test_the_address_decides_nothing_about_how_long_the_answer_takes(
    tmp_path: Path, recorded_mail: RecordingTransport, monkeypatch: pytest.MonkeyPatch, route: str, body: str
) -> None:
    """An address that gets a link and one that gets none pay the same price for a password check."""
    checks: list[str] = []

    async def record_the_check(password: str) -> bool:
        checks.append(password)
        return False

    def ask(client: TestClient, email: str) -> int:
        return client.post(f"{API_ROOT}{route}", json={body: email}).status_code

    with _client(tmp_path) as client:
        _claimed_and_verified(client, tmp_path, recorded_mail, email="ada@example.com")
        monkeypatch.setattr(user_service, "verify_absent_password_async", record_the_check)

        assert ask(client, "ada@example.com") == 200
        assert len(checks) == 1
        assert ask(client, "nobody@example.com") == 200
        assert len(checks) == 2


def test_resending_a_link_for_an_unverified_signup_pays_the_same_price_as_an_unknown_address(
    tmp_path: Path, recorded_mail: RecordingTransport, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both mail, so only the password check before the send can tell the address apart."""
    checks: list[str] = []

    async def record_the_check(password: str) -> bool:
        checks.append(password)
        return False

    with _client(tmp_path) as client:
        _seed_member(client, tmp_path, email="ada@example.com")
        signup = client.post(f"{API_ROOT}/auth/signup", json={"email": "ada@example.com", "password": PASSWORD})
        assert signup.status_code == 200, signup.text
        monkeypatch.setattr(user_service, "verify_absent_password_async", record_the_check)

        sent = len(recorded_mail.sent)
        assert client.post(f"{API_ROOT}/auth/resend-verification", json={"email": "ada@example.com"}).status_code == 200
        assert len(recorded_mail.sent) == sent + 1
        assert len(checks) == 1


def test_request_reset_for_a_deactivated_identity_sends_nothing(
    tmp_path: Path, recorded_mail: RecordingTransport
) -> None:
    """Deactivation closes this road too, matching the refusal ``reset_password`` already makes."""
    with _client(tmp_path) as client:
        _claimed_and_verified(client, tmp_path, recorded_mail, email="ada@example.com")

        engine = create_engine(f"sqlite:///{tmp_path / 'reset-test.db'}")
        with engine.begin() as connection:
            connection.execute(
                text('UPDATE "user" SET is_active = 0 WHERE email = :email'), {"email": "ada@example.com"}
            )
        engine.dispose()

        status_code, sent = _request_reset(client, recorded_mail, email="ada@example.com")

        assert status_code == 200
        assert sent == 0


def test_request_reset_for_a_verified_identity_with_no_password_mails_how_it_signs_in_and_no_link(
    tmp_path: Path, recorded_mail: RecordingTransport
) -> None:
    """It signs in with a provider, so it gets no reset link, and a notice saying so rather than silence."""
    with _client(tmp_path) as client:
        _seed_member(client, tmp_path, email="ada@example.com")
        engine = create_engine(f"sqlite:///{tmp_path / 'reset-test.db'}")
        with engine.begin() as connection:
            connection.execute(
                text(
                    "UPDATE \"user\" SET email_verified_at = CURRENT_TIMESTAMP, oauth_provider = 'github' "
                    "WHERE email = :email"
                ),
                {"email": "ada@example.com"},
            )
        engine.dispose()

        status_code, sent = _request_reset(client, recorded_mail, email="ada@example.com")
        notice = recorded_mail.last.message.text
        _, unknown_sent = _request_reset(client, recorded_mail, email="nobody@example.com")

        assert (status_code, sent) == (200, 1)
        assert "You already have an Otari account" in notice
        assert "signs in with GitHub" in notice
        assert "token=" not in notice
        assert unknown_sent == 0

    engine = create_engine(f"sqlite:///{tmp_path / 'reset-test.db'}")
    with engine.begin() as connection:
        token_hash = connection.execute(
            text('SELECT password_reset_token_hash FROM "user" WHERE email = :email'), {"email": "ada@example.com"}
        ).scalar_one()
    engine.dispose()
    assert token_hash is None


def test_request_reset_without_mail_configured_is_refused(tmp_path: Path, recorded_mail: RecordingTransport) -> None:
    with _client(tmp_path) as client:
        _claimed_and_verified(client, tmp_path, recorded_mail, email="ada@example.com")

    with _client(tmp_path, mail_transport="none", public_base_url=None) as client:
        response = client.post(f"{API_ROOT}/auth/password/reset", json={"email": "ada@example.com"})
        assert response.status_code == 503
        # Not the central tenancy handler's generic 5xx body: this refusal has
        # to name what is missing, the same as GET /api/v1/settings/mail's own.
        assert "mail_transport" in response.json()["detail"]


def test_repeated_reset_requests_get_throttled(tmp_path: Path) -> None:
    with TestClient(create_app(_config(tmp_path, dashboard_login_rate_limit_per_minute=2))) as client:
        for _ in range(2):
            response = client.post(f"{API_ROOT}/auth/password/reset", json={"email": "nobody@example.com"})
            assert response.status_code == 200

        throttled = client.post(f"{API_ROOT}/auth/password/reset", json={"email": "nobody@example.com"})
        assert throttled.status_code == 429


def _reset_token_hash(tmp_path: Path, *, email: str) -> str | None:
    engine = create_engine(f"sqlite:///{tmp_path / 'reset-test.db'}")
    with engine.begin() as connection:
        token_hash: str | None = connection.execute(
            text('SELECT password_reset_token_hash FROM "user" WHERE email = :email'), {"email": email}
        ).scalar_one()
    engine.dispose()
    return token_hash


def _complete_reset(client: TestClient, token: str) -> None:
    """Redeem a reset token for the new password, which must be accepted."""
    confirmed = client.post(
        f"{API_ROOT}/auth/password/reset/confirm",
        json={"token": token, "new_password": NEW_PASSWORD},
    )
    assert confirmed.status_code == 204, confirmed.text


def _invited_identity(client: TestClient, tmp_path: Path, *, email: str) -> str:
    """Leave an unclaimed identity an invitation wants, and return the invitation's id."""
    return invited_identity_for_the_operator(
        client, {"Otari-Key": MASTER_KEY}, f"sqlite:///{tmp_path / 'reset-test.db'}", email=email
    )


def test_reset_claims_an_identity_nobody_signed_in_to(tmp_path: Path, recorded_mail: RecordingTransport) -> None:
    """Forgot password is what somebody an admission recorded tries first.

    So it mails a link that claims the account.
    """
    with _client(tmp_path) as client:
        _seed_member(client, tmp_path, email="ada@example.com")

        token = _reset_token(client, recorded_mail, email="ada@example.com")
        _complete_reset(client, token)

        # No separate verification: the reset link already proved the mailbox.
        signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": "ada@example.com", "password": NEW_PASSWORD})
        assert signed_in.status_code == 200, signed_in.text
        assert client.get(f"{API_ROOT}/organizations/me").status_code == 200


def test_reset_claims_an_invitee_and_leaves_the_invitation_waiting(
    tmp_path: Path, recorded_mail: RecordingTransport
) -> None:
    """Claiming the account is not joining, so the invitation is still there to answer afterwards."""
    with _client(tmp_path) as client:
        _invited_identity(client, tmp_path, email="ada@example.com")

        token = _reset_token(client, recorded_mail, email="ada@example.com")
        _complete_reset(client, token)

        signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": "ada@example.com", "password": NEW_PASSWORD})
        assert signed_in.status_code == 200, signed_in.text
        listed = client.get(f"{API_ROOT}/organizations/me/member-invitations", headers={"Otari-Key": MASTER_KEY})
        assert listed.status_code == 200, listed.text
        assert [one["email"] for one in listed.json()["data"]] == ["ada@example.com"]
        assert listed.json()["data"][0]["state"] == "pending"


def test_reset_before_verification_lets_the_identity_sign_in(tmp_path: Path, recorded_mail: RecordingTransport) -> None:
    """A lost verification email is recovered by a reset, whose link proves the same mailbox."""
    with _client(tmp_path) as client:
        _seed_member(client, tmp_path, email="ada@example.com")
        client.post(f"{API_ROOT}/auth/signup", json={"email": "ada@example.com", "password": PASSWORD})

        token = _reset_token(client, recorded_mail, email="ada@example.com")
        _complete_reset(client, token)

        assert (
            client.post(
                f"{API_ROOT}/auth/session", json={"email": "ada@example.com", "password": NEW_PASSWORD}
            ).status_code
            == 200
        )


def test_reset_sends_nothing_for_a_revoked_invitee_where_signup_is_closed(
    tmp_path: Path, recorded_mail: RecordingTransport
) -> None:
    """The rule the signup form and a provider sign-in follow, so a reset is not a third way round it."""
    with _client(tmp_path) as client:
        invitation_id = _invited_identity(client, tmp_path, email="eve@example.com")
        canceled = client.delete(
            f"{API_ROOT}/organizations/me/member-invitations/{invitation_id}", headers={"Otari-Key": MASTER_KEY}
        )
        assert canceled.status_code == 204, canceled.text

        status_code, sent = _request_reset(client, recorded_mail, email="eve@example.com")

        assert status_code == 200
        assert sent == 0
    assert _reset_token_hash(tmp_path, email="eve@example.com") is None


def test_reset_link_stops_working_once_the_invitation_is_revoked_where_signup_is_closed(
    tmp_path: Path, recorded_mail: RecordingTransport
) -> None:
    """Closed signup's rule holds when the link is used, not only when it was mailed."""
    with _client(tmp_path) as client:
        invitation_id = _invited_identity(client, tmp_path, email="eve@example.com")
        token = _reset_token(client, recorded_mail, email="eve@example.com")
        canceled = client.delete(
            f"{API_ROOT}/organizations/me/member-invitations/{invitation_id}", headers={"Otari-Key": MASTER_KEY}
        )
        assert canceled.status_code == 204, canceled.text

        confirmed = client.post(
            f"{API_ROOT}/auth/password/reset/confirm",
            json={"token": token, "new_password": NEW_PASSWORD},
        )
        assert confirmed.status_code == 400, confirmed.text

        signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": "eve@example.com", "password": NEW_PASSWORD})
        assert signed_in.status_code == 401


def test_reset_claims_a_revoked_invitee_where_signup_is_open(tmp_path: Path, recorded_mail: RecordingTransport) -> None:
    """Open signup would let the same address sign up, so refusing the reset would protect nothing."""
    with _client(tmp_path, open_signup=True) as client:
        invitation_id = _invited_identity(client, tmp_path, email="eve@example.com")
        client.delete(
            f"{API_ROOT}/organizations/me/member-invitations/{invitation_id}", headers={"Otari-Key": MASTER_KEY}
        )

        status_code, sent = _request_reset(client, recorded_mail, email="eve@example.com")

        assert status_code == 200
        assert sent == 1


def test_reset_request_says_the_same_thing_for_a_first_password_and_a_forgotten_one(
    tmp_path: Path, recorded_mail: RecordingTransport
) -> None:
    with _client(tmp_path) as client:
        _claimed_and_verified(client, tmp_path, recorded_mail, email="ada@example.com")
        _seed_member(client, tmp_path, email="ida@example.com")

        messages: set[str] = set()
        for email in ("nobody@example.com", "ada@example.com", "ida@example.com"):
            reply = client.post(f"{API_ROOT}/auth/password/reset", json={"email": email})
            messages.add(reply.json()["message"])
        _, mailed = _request_reset(client, recorded_mail, email="ida@example.com")

        assert len(messages) == 1
        assert "set or reset" in messages.pop()
        assert mailed == 1
        assert recorded_mail.last.message.subject == "Set or reset your Otari password"


TERMS_URL = "https://example.com/terms"


def _terms_accepted_at(tmp_path: Path, *, email: str) -> object:
    engine = create_engine(f"sqlite:///{tmp_path / 'reset-test.db'}")
    with engine.begin() as connection:
        accepted = connection.execute(
            text('SELECT terms_accepted_at FROM "user" WHERE email = :email'), {"email": email}
        ).scalar_one()
    engine.dispose()
    return accepted


def test_a_reset_that_claims_an_account_requires_the_published_terms(
    tmp_path: Path, recorded_mail: RecordingTransport
) -> None:
    with _client(tmp_path, terms_url=TERMS_URL) as client:
        _seed_member(client, tmp_path, email="ida@example.com")
        token = _reset_token(client, recorded_mail, email="ida@example.com")

        refused = client.post(
            f"{API_ROOT}/auth/password/reset/confirm", json={"token": token, "new_password": NEW_PASSWORD}
        )
        assert refused.status_code == 400, refused.text
        assert _terms_accepted_at(tmp_path, email="ida@example.com") is None

        # The refusal spent nothing, so the same link completes once the terms are accepted.
        accepted = client.post(
            f"{API_ROOT}/auth/password/reset/confirm",
            json={"token": token, "new_password": NEW_PASSWORD, "terms_accepted": True},
        )
        assert accepted.status_code == 204, accepted.text
    assert _terms_accepted_at(tmp_path, email="ida@example.com") is not None


def _consent_country(tmp_path: Path, *, email: str) -> object:
    engine = create_engine(f"sqlite:///{tmp_path / 'reset-test.db'}")
    with engine.begin() as connection:
        country = connection.execute(
            text('SELECT consent_country FROM "user" WHERE email = :email'), {"email": email}
        ).scalar_one()
    engine.dispose()
    return country


def test_a_reset_with_ip_consent_records_where_it_came_from(tmp_path: Path, recorded_mail: RecordingTransport) -> None:
    with _client(tmp_path, terms_url=TERMS_URL, client_country_header="CF-IPCountry") as client:
        _invited_identity(client, tmp_path, email="ida@example.com")
        token = _reset_token(client, recorded_mail, email="ida@example.com")

        accepted = client.post(
            f"{API_ROOT}/auth/password/reset/confirm",
            json={"token": token, "new_password": NEW_PASSWORD, "terms_accepted": True, "ip_consent": True},
            headers={"CF-IPCountry": "DE"},
        )
        assert accepted.status_code == 204, accepted.text

    assert _consent_country(tmp_path, email="ida@example.com") == "DE"


def test_a_reset_that_accepts_the_terms_without_ip_consent_records_no_origin(
    tmp_path: Path, recorded_mail: RecordingTransport
) -> None:
    with _client(tmp_path, terms_url=TERMS_URL, client_country_header="CF-IPCountry") as client:
        _seed_member(client, tmp_path, email="ida@example.com")
        token = _reset_token(client, recorded_mail, email="ida@example.com")

        accepted = client.post(
            f"{API_ROOT}/auth/password/reset/confirm",
            json={"token": token, "new_password": NEW_PASSWORD, "terms_accepted": True},
            headers={"CF-IPCountry": "DE"},
        )
        assert accepted.status_code == 204, accepted.text

    assert _consent_country(tmp_path, email="ida@example.com") is None


def _give_consent(tmp_path: Path, *, email: str) -> None:
    engine = create_engine(f"sqlite:///{tmp_path / 'reset-test.db'}")
    with engine.begin() as connection:
        connection.execute(
            text(
                'UPDATE "user" SET ip_consented_at = CURRENT_TIMESTAMP, consent_ip = :ip, consent_country = :country '
                "WHERE email = :email"
            ),
            {"ip": "203.0.113.7", "country": "FR", "email": email},
        )
    engine.dispose()


def test_a_reset_that_proves_the_mailbox_erases_a_consent_given_before(
    tmp_path: Path, recorded_mail: RecordingTransport
) -> None:
    with _client(tmp_path, terms_url=TERMS_URL) as client:
        _invited_identity(client, tmp_path, email="ida@example.com")
        _give_consent(tmp_path, email="ida@example.com")
        token = _reset_token(client, recorded_mail, email="ida@example.com")

        accepted = client.post(
            f"{API_ROOT}/auth/password/reset/confirm",
            json={"token": token, "new_password": NEW_PASSWORD, "terms_accepted": True},
        )
        assert accepted.status_code == 204, accepted.text

    assert _consent_country(tmp_path, email="ida@example.com") is None


def test_a_reset_of_a_proven_account_keeps_its_consent(tmp_path: Path, recorded_mail: RecordingTransport) -> None:
    with _client(tmp_path) as client:
        _claimed_and_verified(client, tmp_path, recorded_mail, email="ada@example.com")
        _give_consent(tmp_path, email="ada@example.com")
        token = _reset_token(client, recorded_mail, email="ada@example.com")

        _complete_reset(client, token)

    assert _consent_country(tmp_path, email="ada@example.com") == "FR"


def test_a_reset_does_not_ask_again_for_terms_already_accepted(
    tmp_path: Path, recorded_mail: RecordingTransport
) -> None:
    with _client(tmp_path, terms_url=TERMS_URL) as client:
        _seed_member(client, tmp_path, email="ada@example.com")
        client.post(
            f"{API_ROOT}/auth/signup",
            json={"email": "ada@example.com", "password": PASSWORD, "terms_accepted": True},
        )
        token = _reset_token(client, recorded_mail, email="ada@example.com")

        _complete_reset(client, token)


def _add_passkey(tmp_path: Path, *, email: str) -> None:
    engine = create_engine(f"sqlite:///{tmp_path / 'reset-test.db'}")
    with sessionmaker(bind=engine)() as session:
        identity = session.execute(select(User).where(col(User.email) == email)).scalar_one()
        session.add(
            WebAuthnCredential(
                user_id=identity.id,
                name="Laptop",
                credential_id=f"credential-{identity.id}",
                public_key="public-key",
                rp_id="gw.example.com",
            )
        )
        session.commit()
    engine.dispose()


def _passkey_count(tmp_path: Path) -> int:
    engine = create_engine(f"sqlite:///{tmp_path / 'reset-test.db'}")
    with engine.begin() as connection:
        count = connection.execute(text("SELECT COUNT(*) FROM webauthn_credential")).scalar_one()
    engine.dispose()
    return int(count)


def test_a_reset_that_replaces_an_unproved_address_removes_the_passkeys_registered_under_it(
    tmp_path: Path, recorded_mail: RecordingTransport
) -> None:
    with _client(tmp_path) as client:
        _claimed_and_verified(client, tmp_path, recorded_mail, email="ada@example.com")
        engine = create_engine(f"sqlite:///{tmp_path / 'reset-test.db'}")
        with engine.begin() as connection:
            connection.execute(
                text('UPDATE "user" SET email_proven_at = NULL WHERE email = :email'),
                {"email": "ada@example.com"},
            )
        engine.dispose()
        _add_passkey(tmp_path, email="ada@example.com")

        token = _reset_token(client, recorded_mail, email="ada@example.com")
        _complete_reset(client, token)

    assert _passkey_count(tmp_path) == 0


def test_an_ordinary_reset_keeps_the_passkeys(tmp_path: Path, recorded_mail: RecordingTransport) -> None:
    with _client(tmp_path) as client:
        _claimed_and_verified(client, tmp_path, recorded_mail, email="ada@example.com")
        _add_passkey(tmp_path, email="ada@example.com")

        token = _reset_token(client, recorded_mail, email="ada@example.com")
        _complete_reset(client, token)

    assert _passkey_count(tmp_path) == 1


def _password_link(client: TestClient, account_id: str, *, headers: dict[str, str] | None = None) -> Response:
    return client.post(f"{API_ROOT}/admin/users/{account_id}/password-link", headers=headers)


def _proven_at(tmp_path: Path, *, email: str) -> object:
    engine = create_engine(f"sqlite:///{tmp_path / 'reset-test.db'}")
    with engine.begin() as connection:
        value = connection.execute(
            text('SELECT email_proven_at FROM "user" WHERE email = :email'), {"email": email}
        ).scalar_one()
    engine.dispose()
    return value


def test_an_operator_hands_a_member_a_password_link_where_mail_is_off(
    tmp_path: Path, recorded_mail: RecordingTransport
) -> None:
    """The way back for a member who forgot their password on a deployment that cannot mail a link."""
    with _client(tmp_path) as client:
        _claimed_and_verified(client, tmp_path, recorded_mail, email="ada@example.com")
        account_id = _account_id(client, email="ada@example.com")

    with _client(tmp_path, mail_transport="none", public_base_url=None) as client:
        issued = _password_link(client, account_id, headers={"Otari-Key": MASTER_KEY})
        assert issued.status_code == 201, issued.text
        body = issued.json()
        assert body["mail_sent"] is False
        token = body["link"].split("token=", 1)[1]

        confirmed = client.post(
            f"{API_ROOT}/auth/password/reset/confirm", json={"token": token, "new_password": NEW_PASSWORD}
        )
        assert confirmed.status_code == 204, confirmed.text
        signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": "ada@example.com", "password": NEW_PASSWORD})
        assert signed_in.status_code == 200, signed_in.text

    # The mailbox never saw the link, so the address is verified rather than proved.
    assert _proven_at(tmp_path, email="ada@example.com") is None


def test_an_operator_password_link_is_handed_back_where_the_transport_reaches_nobody(
    tmp_path: Path, recorded_mail: RecordingTransport
) -> None:
    """A deployment that cannot deliver a link reaches no mailbox.

    So the link is handed back rather than claimed as sent, and the password chosen through it
    leaves the address attested rather than proven.
    """
    with _client(tmp_path) as client:
        _claimed_and_verified(client, tmp_path, recorded_mail, email="ada@example.com")
        account_id = _account_id(client, email="ada@example.com")

    with _client(tmp_path, mail_transport="none") as client:
        issued = _password_link(client, account_id, headers={"Otari-Key": MASTER_KEY})
        assert issued.status_code == 201, issued.text
        assert issued.json()["mail_sent"] is False
        assert issued.json()["link"] is not None
        token = issued.json()["link"].split("token=", 1)[1]

        confirmed = client.post(
            f"{API_ROOT}/auth/password/reset/confirm", json={"token": token, "new_password": NEW_PASSWORD}
        )
        assert confirmed.status_code == 204, confirmed.text

    assert _proven_at(tmp_path, email="ada@example.com") is None


def test_an_operator_password_link_is_mailed_where_the_transport_reaches_the_mailbox(
    tmp_path: Path, recorded_mail: RecordingTransport
) -> None:
    """Delivered, so the link is not handed back and the mailbox proves the address."""
    with _client(tmp_path) as client:
        _claimed_and_verified(client, tmp_path, recorded_mail, email="ada@example.com")
        account_id = _account_id(client, email="ada@example.com")

        issued = _password_link(client, account_id, headers={"Otari-Key": MASTER_KEY})
        assert issued.status_code == 201, issued.text
        assert issued.json()["mail_sent"] is True
        assert issued.json()["link"] is None
        token = token_in(recorded_mail.last)

        confirmed = client.post(
            f"{API_ROOT}/auth/password/reset/confirm", json={"token": token, "new_password": NEW_PASSWORD}
        )
        assert confirmed.status_code == 204, confirmed.text

    assert _proven_at(tmp_path, email="ada@example.com") is not None


def test_an_operator_password_link_is_refused_where_it_could_not_help(
    tmp_path: Path, recorded_mail: RecordingTransport
) -> None:
    with _client(tmp_path) as client:
        _claimed_and_verified(client, tmp_path, recorded_mail, email="ada@example.com")
        ada = _account_id(client, email="ada@example.com")
        _seed_member(client, tmp_path, email="grace@example.com")
        _seed_member(client, tmp_path, email="hopper@example.com")
        engine = create_engine(f"sqlite:///{tmp_path / 'reset-test.db'}")
        with engine.begin() as connection:
            connection.execute(
                text('UPDATE "user" SET email_verified_at = CURRENT_TIMESTAMP WHERE email = :email'),
                {"email": "grace@example.com"},
            )
            connection.execute(
                text(
                    "UPDATE \"user\" SET email_verified_at = CURRENT_TIMESTAMP, oauth_provider = 'github' "
                    "WHERE email = :email"
                ),
                {"email": "hopper@example.com"},
            )
        engine.dispose()
        grace = _account_id(client, email="grace@example.com")
        hopper = _account_id(client, email="hopper@example.com")

        no_provider = _password_link(client, grace, headers={"Otari-Key": MASTER_KEY})
        a_provider = _password_link(client, hopper, headers={"Otari-Key": MASTER_KEY})
        unknown = _password_link(client, "00000000-0000-0000-0000-000000000000", headers={"Otari-Key": MASTER_KEY})
        deactivated_status = client.patch(
            f"{API_ROOT}/admin/users/{ada}", json={"is_active": False}, headers={"Otari-Key": MASTER_KEY}
        ).status_code
        deactivated = _password_link(client, ada, headers={"Otari-Key": MASTER_KEY})

    assert deactivated_status == 200
    # Neither refusal states a rule about links, because an unverified claimable account does get one.
    assert no_provider.status_code == 409, no_provider.text
    assert no_provider.json()["detail"] == (
        "This account has no password. Its owner sets one in Account settings once signed in."
    )
    assert a_provider.status_code == 409, a_provider.text
    assert a_provider.json()["detail"] == "This account signs in with GitHub. A password cannot be added to it."
    assert unknown.status_code == 404, unknown.text
    assert deactivated.status_code == 409, deactivated.text
    assert _reset_token_hash(tmp_path, email="grace@example.com") is None


def test_a_member_cannot_issue_a_password_link(tmp_path: Path, recorded_mail: RecordingTransport) -> None:
    """The surface answers a non-operator as if it did not exist, like the rest of /admin."""
    with _client(tmp_path) as client:
        _claimed_and_verified(client, tmp_path, recorded_mail, email="ada@example.com")
        account_id = _account_id(client, email="ada@example.com")
        signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": "ada@example.com", "password": PASSWORD})
        assert signed_in.status_code == 200, signed_in.text

        response = _password_link(client, account_id)

    assert response.status_code == 404, response.text
    assert _reset_token_hash(tmp_path, email="ada@example.com") is None


def test_a_shared_link_retires_the_proof_without_moving_the_verification_date(
    tmp_path: Path, recorded_mail: RecordingTransport
) -> None:
    """``email_verified_at`` records the first verification, so a link no mailbox saw must not move it."""
    with _client(tmp_path) as client:
        _claimed_and_verified(client, tmp_path, recorded_mail, email="hopper@example.com")
        account_id = _account_id(client, email="hopper@example.com")

    engine = create_engine(f"sqlite:///{tmp_path / 'reset-test.db'}")
    with engine.begin() as connection:
        verified_before, proven_before = connection.execute(
            text('SELECT email_verified_at, email_proven_at FROM "user" WHERE email = :email'),
            {"email": "hopper@example.com"},
        ).one()
    assert verified_before is not None
    assert proven_before is not None

    with _client(tmp_path, mail_transport="none", public_base_url=None) as client:
        issued = _password_link(client, account_id, headers={"Otari-Key": MASTER_KEY})
        assert issued.status_code == 201, issued.text
        confirmed = client.post(
            f"{API_ROOT}/auth/password/reset/confirm",
            json={"token": issued.json()["link"].split("token=", 1)[1], "new_password": NEW_PASSWORD},
        )
        assert confirmed.status_code == 204, confirmed.text

    with engine.begin() as connection:
        verified_after, proven_after = connection.execute(
            text('SELECT email_verified_at, email_proven_at FROM "user" WHERE email = :email'),
            {"email": "hopper@example.com"},
        ).one()
    assert verified_after == verified_before
    assert proven_after is None


def test_an_operator_password_link_claims_no_organization_until_the_mailbox_proves_the_address(
    tmp_path: Path, recorded_mail: RecordingTransport
) -> None:
    """A shared link does not prove the address, so open signup founds an organization at the later proof."""
    with _client(tmp_path, open_signup=True) as client:
        seeded = _seed_member(client, tmp_path, email="grace@example.com")
        removed = client.delete(
            f"{API_ROOT}/organizations/me/members/{seeded.organization_member_id}",
            headers={"Otari-Key": MASTER_KEY},
        )
        assert removed.status_code == 200, removed.text
        grace = _account_id(client, email="grace@example.com")

    with _client(tmp_path, open_signup=True, mail_transport="none", public_base_url=None) as client:
        issued = _password_link(client, grace, headers={"Otari-Key": MASTER_KEY})
        assert issued.status_code == 201, issued.text
        token = issued.json()["link"].split("token=", 1)[1]
        confirmed = client.post(
            f"{API_ROOT}/auth/password/reset/confirm", json={"token": token, "new_password": NEW_PASSWORD}
        )
        assert confirmed.status_code == 204, confirmed.text
        signed_in = client.post(
            f"{API_ROOT}/auth/session", json={"email": "grace@example.com", "password": NEW_PASSWORD}
        )
        assert signed_in.json()["active_organization_id"] is None

    with _client(tmp_path, open_signup=True) as client:
        client.post(f"{API_ROOT}/auth/password/reset", json={"email": "grace@example.com"})
        confirmed = client.post(
            f"{API_ROOT}/auth/password/reset/confirm",
            json={"token": token_in(recorded_mail.last), "new_password": "a-proven-password"},
        )
        assert confirmed.status_code == 204, confirmed.text
        signed_in = client.post(
            f"{API_ROOT}/auth/session", json={"email": "grace@example.com", "password": "a-proven-password"}
        )
        assert signed_in.json()["active_organization_id"] is not None
        assert client.get(f"{API_ROOT}/organizations/me").json()["role"] == "owner"


def test_a_reset_hashes_the_password_before_it_takes_the_identity_lock(
    tmp_path: Path, recorded_mail: RecordingTransport, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Completing a reset must not hash a password while holding the identity's row lock.

    The key derivation is slow by design, and on SQLite that row lock is the engine's one write
    lock, so hashing under it holds every other writer in the deployment off for the length of a
    hash. The hash is therefore taken before the transaction that locks the row, as
    ``set_password`` already does.
    """
    events: list[str] = []
    take_the_lock = UserRepository.lock

    async def record_the_hash(password: str) -> str:
        events.append("hash")
        return await hash_password_async(password)

    async def record_the_lock(self: UserRepository, user_id: uuid.UUID) -> None:
        events.append("lock")
        await take_the_lock(self, user_id)

    with _client(tmp_path) as client:
        _claimed_and_verified(client, tmp_path, recorded_mail, email="ada@example.com")
        token = _reset_token(client, recorded_mail, email="ada@example.com")

        monkeypatch.setattr(user_service, "hash_password_async", record_the_hash)
        monkeypatch.setattr(UserRepository, "lock", record_the_lock)
        confirmed = client.post(
            f"{API_ROOT}/auth/password/reset/confirm", json={"token": token, "new_password": NEW_PASSWORD}
        )

    assert confirmed.status_code == 204, confirmed.text
    assert "hash" in events, f"the reset did not hash a password: {events}"
    assert "lock" in events, f"the reset did not lock the identity: {events}"
    assert events.index("hash") < events.index("lock"), (
        f"the password was hashed while the identity's lock was held: {events}"
    )


def test_an_unknown_reset_token_pays_for_no_password_hash(
    tmp_path: Path, recorded_mail: RecordingTransport, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A token naming no identity is refused without paying a key derivation.

    Hashing above the lock must not move the hash above the check that resolves the token, or
    anybody could spend a deployment's CPU with tokens they invented.
    """
    hashes = 0

    async def count_the_hash(password: str) -> str:
        nonlocal hashes
        hashes += 1
        return await hash_password_async(password)

    with _client(tmp_path) as client:
        _claimed_and_verified(client, tmp_path, recorded_mail, email="ada@example.com")

        monkeypatch.setattr(user_service, "hash_password_async", count_the_hash)
        refused = client.post(
            f"{API_ROOT}/auth/password/reset/confirm",
            json={"token": "a-token-nobody-minted", "new_password": NEW_PASSWORD},
        )

    assert refused.status_code == 400, refused.text
    assert hashes == 0, f"an invented token cost {hashes} key derivations"
