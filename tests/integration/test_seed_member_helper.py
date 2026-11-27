"""What ``seed_member`` writes, held against what admitting a member writes.

The fixture exists so a test that merely needs a member does not drive the
application to get one. That is only safe while the two agree, because a
fixture free to invent a state the application never produces would let every
test built on it assert against one.

Compared here: every column that says what the address proved, whether the
account can sign in, which organization it belongs to, what it may do there,
and whether it can own a key. Ids and timestamps differ by construction and
are not compared.

NOTE: The comparison admits its member by accepting an invitation and choosing
no password. That is the one admission that records nothing about the address,
which is the state a seeded member must be in. An admission that sets a
password proves the address and would not compare.
"""

from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session
from sqlmodel import col

from _roster_support import SeededMember
from gateway.core.config import API_ROOT
from gateway.models.tenancy import OrganizationMember
from gateway.models.tenancy import User as TenancyUser
from gateway.models.users import User as AttributionUser

SEEDED = "seeded@example.com"
ADMITTED = "admitted@example.com"


def _identity(db_session: Session, email: str) -> TenancyUser:
    return db_session.scalars(select(TenancyUser).where(col(TenancyUser.email) == email)).one()


def _membership(db_session: Session, user_id: Any) -> OrganizationMember:
    return db_session.scalars(select(OrganizationMember).where(col(OrganizationMember.user_id) == user_id)).one()


@pytest.fixture
def admitted(client: TestClient, master_key_header: dict[str, str]) -> dict[str, Any]:
    invited = client.post(
        f"{API_ROOT}/organizations/me/member-invitations",
        json={"email": ADMITTED, "role": "member"},
        headers=master_key_header,
    )
    assert invited.status_code == 201, invited.text
    accepted = client.post(
        f"{API_ROOT}/invitations/accept",
        json={"token": invited.json()["accept_link"].split("token=")[1]},
    )
    assert accepted.status_code == 200, accepted.text
    body: dict[str, Any] = accepted.json()
    return body


def test_a_seeded_identity_matches_one_an_admission_writes(
    seed_member: Callable[..., SeededMember], admitted: dict[str, Any], db_session: Session
) -> None:
    """Every column that says what the address proved, and whether it can sign in."""
    seed_member(email=SEEDED)

    seeded, written = _identity(db_session, SEEDED), _identity(db_session, ADMITTED)

    assert (seeded.email_verified_at, seeded.email_proven_at) == (written.email_verified_at, written.email_proven_at)
    assert (seeded.hashed_password, seeded.is_active) == (written.hashed_password, written.is_active)
    assert (seeded.full_name, seeded.is_superuser) == (written.full_name, written.is_superuser)


def test_a_seeded_identity_proves_nothing_about_the_address(
    seed_member: Callable[..., SeededMember], db_session: Session
) -> None:
    """Stated outright, so the pair above cannot pass by both sides drifting together."""
    seed_member(email=SEEDED)

    seeded = _identity(db_session, SEEDED)

    assert seeded.email == SEEDED
    assert seeded.email_verified_at is None
    assert seeded.email_proven_at is None
    assert seeded.hashed_password is None


def test_a_seeded_identity_can_own_a_key(seed_member: Callable[..., SeededMember], db_session: Session) -> None:
    """Keys, budgets and usage hang off a request-plane row that nothing joins to the identity.

    Without it the member is listed but cannot be given a key, which is a state
    the endpoint never leaves a member in.
    """
    seeded = seed_member(email=SEEDED)

    owner = db_session.get(AttributionUser, str(seeded.user_id))
    assert owner is not None
    assert owner.alias == SEEDED
    assert owner.deleted_at is None


def test_a_seeded_identity_lands_in_the_same_organization(
    seed_member: Callable[..., SeededMember], admitted: dict[str, Any], db_session: Session
) -> None:
    """The two organization columns an identity carries, which decide what it sees on sign-in."""
    seed_member(email=SEEDED)

    seeded, written = _identity(db_session, SEEDED), _identity(db_session, ADMITTED)

    assert seeded.active_organization_id == written.active_organization_id
    assert seeded.default_organization_id == written.default_organization_id


def test_a_seeded_membership_matches_one_an_admission_writes(
    seed_member: Callable[..., SeededMember], admitted: dict[str, Any], db_session: Session
) -> None:
    """The organization a member lands in, the role they hold, and whether they are active."""
    seeded_member: SeededMember = seed_member(email=SEEDED)

    seeded = _membership(db_session, seeded_member.user_id)
    written = _membership(db_session, _identity(db_session, ADMITTED).id)

    assert (seeded.organization_id, seeded.role, seeded.status) == (
        written.organization_id,
        written.role,
        written.status,
    )


def test_the_ids_it_returns_are_the_rows_it_wrote(
    seed_member: Callable[..., SeededMember], db_session: Session
) -> None:
    """Callers read members back by these, so a wrong one fails somewhere else entirely."""
    seeded_member: SeededMember = seed_member(email=SEEDED, role="admin")

    identity = _identity(db_session, SEEDED)
    membership = _membership(db_session, identity.id)

    assert seeded_member.user_id == identity.id
    assert seeded_member.organization_member_id == membership.id
    assert membership.role == "admin"


def test_seeding_one_address_twice_says_so(seed_member: Callable[..., SeededMember]) -> None:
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
