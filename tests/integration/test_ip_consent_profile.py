"""``PUT /auth/profile/ip-consent``: the caller gives or withdraws consent to the deployment storing their address.

Giving it stores the address and country of that request; withdrawing it erases both.
"""

import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import Session

from gateway.core.config import API_ROOT, GatewayConfig
from gateway.exceptions.identity_exceptions import AccountRecoveredMeanwhileError
from gateway.models.tenancy import User
from gateway.services.tenancy import update_ip_consent
from gateway.types.client_origin import ClientOrigin


def _consent(client: TestClient, headers: dict[str, str], consent: bool) -> dict[str, object]:
    resp = client.put(
        f"{API_ROOT}/auth/profile/ip-consent",
        json={"consent": consent},
        headers={**headers, "CF-IPCountry": "DE"},
    )
    assert resp.status_code == 200, resp.text
    body: dict[str, object] = resp.json()
    return body


def _identity(db_session: Session, user_id: object) -> User:
    db_session.expire_all()
    identity = db_session.get(User, uuid.UUID(str(user_id)))
    assert identity is not None
    return identity


def test_consent_stores_the_country_and_withdrawing_it_erases_it(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(test_config, "client_country_header", "CF-IPCountry")

    given = _consent(client, master_key_header, True)
    assert given["ip_consented_at"] is not None
    identity = _identity(db_session, given["user_id"])
    assert identity.ip_consented_at is not None
    assert identity.consent_country == "DE"

    withdrawn = _consent(client, master_key_header, False)
    assert withdrawn["ip_consented_at"] is None
    identity = _identity(db_session, withdrawn["user_id"])
    assert (identity.ip_consented_at, identity.consent_ip, identity.consent_country) == (None, None, None)


def test_the_profile_reports_no_consent_until_it_is_given(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    resp = client.get(f"{API_ROOT}/auth/profile", headers=master_key_header)

    assert resp.status_code == 200, resp.text
    assert resp.json()["ip_consented_at"] is None


async def _unproven_account(async_db: AsyncSession) -> User:
    identity = User(email=f"{uuid.uuid4().hex}@example.com", full_name="Ida")
    async_db.add(identity)
    await async_db.commit()
    return identity


def _prove_mailbox_elsewhere(test_db: Session, identity: User) -> None:
    test_db.execute(text('UPDATE "user" SET email_proven_at = now() WHERE id = :id'), {"id": identity.id})
    test_db.commit()


@pytest.mark.asyncio
async def test_a_consent_sent_before_the_mailbox_was_proven_does_not_land_after(
    async_db: AsyncSession, test_db: Session
) -> None:
    identity = await _unproven_account(async_db)
    user_id = identity.id
    _prove_mailbox_elsewhere(test_db, identity)

    with pytest.raises(AccountRecoveredMeanwhileError):
        await update_ip_consent(async_db, identity, consent=True, origin=ClientOrigin("203.0.113.7", "FR"))

    stored = test_db.execute(
        text('SELECT ip_consented_at, consent_ip, consent_country FROM "user" WHERE id = :id'), {"id": user_id}
    ).one()
    assert tuple(stored) == (None, None, None)


@pytest.mark.asyncio
async def test_a_consent_from_the_account_as_it_was_read_is_stored(async_db: AsyncSession) -> None:
    identity = await _unproven_account(async_db)

    updated = await update_ip_consent(async_db, identity, consent=True, origin=ClientOrigin("203.0.113.7", "FR"))

    assert updated.consent_country == "FR"
