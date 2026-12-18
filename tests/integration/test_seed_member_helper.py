"""What ``seed_member`` writes, held against what admitting a member writes.

The fixture exists so a test that merely needs a member does not drive the
application to get one. That is only safe while the two agree, because a
fixture free to invent a state the application never produces would let every
test built on it assert against one.

Compared here: the organization a member lands in, the role they hold, and
whether they are active. Ids and timestamps differ by construction and are not
compared.

NOTE: An admission writes membership rows only. The identity an admission
joins is written by signup, which sets a password and proves the address,
so the unclaimed identity this fixture writes has no admission to be held
against and its columns are stated outright below instead.
"""

import uuid
from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session
from sqlmodel import col

from _mail_support import RecordingTransport, configure_mail
from _roster_support import (
    SeededMember,
    SeedMember,
    operator_organization_id,
    session_from_an_invitation,
    write_invitation_row,
)
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.models.tenancy import OrganizationMember
from gateway.models.tenancy import User as TenancyUser
from gateway.models.users import User as AttributionUser
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME

SEEDED = "seeded@example.com"
ADMITTED = "admitted@example.com"
PASSWORD = "a-real-password"  # pragma: allowlist secret


def _identity(db_session: Session, email: str) -> TenancyUser:
    return db_session.scalars(select(TenancyUser).where(col(TenancyUser.email) == email)).one()


def _membership(db_session: Session, user_id: uuid.UUID, organization_id: uuid.UUID) -> OrganizationMember:
    return db_session.scalars(
        select(OrganizationMember).where(
            col(OrganizationMember.user_id) == user_id,
            col(OrganizationMember.organization_id) == organization_id,
        )
    ).one()


@pytest.fixture
def admitted(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
    recorded_mail: RecordingTransport,
) -> dict[str, Any]:
    """Admit a member the way the application does, and answer the accept response's body.

    Drives the whole journey, so the comparisons below hold the seeding helper's rows against rows
    the endpoints wrote rather than against rows another helper wrote.
    """
    configure_mail(monkeypatch, test_config)
    monkeypatch.setattr(test_config, "public_base_url", "https://otari.example.com")
    token = write_invitation_row(
        db_session, organization_id=operator_organization_id(client, master_key_header), email=ADMITTED
    )
    cookie = session_from_an_invitation(client, email=ADMITTED, password=PASSWORD, token=token)
    accepted = client.post(
        f"{API_ROOT}/invitations/accept", json={"token": token}, cookies={SESSION_COOKIE_NAME: cookie}
    )
    assert accepted.status_code == 200, accepted.text
    body: dict[str, Any] = accepted.json()
    return body


def test_a_seeded_identity_proves_nothing_about_the_address(seed_member: SeedMember, db_session: Session) -> None:
    """Stated outright, so the pair above cannot pass by both sides drifting together."""
    seed_member(email=SEEDED)

    seeded = _identity(db_session, SEEDED)

    assert seeded.email == SEEDED
    assert seeded.email_verified_at is None
    assert seeded.email_proven_at is None
    assert seeded.hashed_password is None


def test_a_seeded_identity_can_own_a_key(seed_member: SeedMember, db_session: Session) -> None:
    """Keys, budgets and usage hang off a request-plane row that nothing joins to the identity.

    Without it the member is listed but cannot be given a key, which is a state
    the endpoint never leaves a member in.
    """
    seeded = seed_member(email=SEEDED)

    owner = db_session.get(AttributionUser, str(seeded.user_id))
    assert owner is not None
    assert owner.alias == SEEDED
    assert owner.deleted_at is None


def test_a_seeded_membership_matches_one_an_admission_writes(
    seed_member: SeedMember,
    admitted: dict[str, Any],
    db_session: Session,
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """The organization a member lands in, the role they hold, and whether they are active."""
    seeded_member: SeededMember = seed_member(email=SEEDED)
    organization_id = operator_organization_id(client, master_key_header)

    seeded = _membership(db_session, seeded_member.user_id, organization_id)
    written = _membership(db_session, _identity(db_session, ADMITTED).id, organization_id)

    assert (seeded.organization_id, seeded.role, seeded.status) == (
        written.organization_id,
        written.role,
        written.status,
    )


def test_the_ids_it_returns_are_the_rows_it_wrote(
    seed_member: SeedMember, db_session: Session, client: TestClient, master_key_header: dict[str, str]
) -> None:
    """Callers read members back by these, so a wrong one fails somewhere else entirely."""
    seeded_member: SeededMember = seed_member(email=SEEDED, role="admin")

    identity = _identity(db_session, SEEDED)
    membership = _membership(db_session, identity.id, operator_organization_id(client, master_key_header))

    assert seeded_member.user_id == identity.id
    assert seeded_member.organization_member_id == membership.id
    assert membership.role == "admin"


def test_seeding_one_address_twice_says_so(seed_member: SeedMember) -> None:
    """A duplicate seed otherwise fails on the unique index, which leaves the session unusable.

    Every later read in that test then reports the broken session rather than
    the duplicate, so the test that caused it is not the one that reports it.
    """
    seed_member(email=SEEDED)

    with pytest.raises(AssertionError, match="already has an identity"):
        seed_member(email=SEEDED)


def test_a_signed_in_member_has_verified_the_address(
    signed_in_member: Callable[..., TenancyUser], db_session: Session
) -> None:
    """Signing in refuses an unverified address, so a member holding a session has verified.

    Unproved all the same: verifying says the address became usable, not that
    whoever controls it took part.
    """
    signed_in_member(email=SEEDED)

    identity = _identity(db_session, SEEDED)

    assert identity.email_verified_at is not None
    assert identity.email_proven_at is None
