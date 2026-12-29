"""What may record a sign-in address, and what that recording proves.

``user.email_proven_at`` is the column auto-join and the add-or-invite refusals
read to decide that the holder of an address controls it. Only an authority that
really proves the holder may set it.

Deployment authority does: the master key in a header, and the first-boot
operator claiming an unclaimed deployment. A dashboard session does not, because
a session says who is calling and nothing about which mailbox answers.

NOTE: The password route claims an address only for an account holding none, and
an account that names a provider is refused a password before the claim is made
(``tests/unit/test_adding_a_credential.py``). The one account left on that branch
is the deployment's own operator, so the claim these tests drive is always one
holding deployment authority.

Unit rather than integration: route and service behavior that runs unchanged on
the SQLite file each test stands up.
"""

from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlmodel import col

from gateway.core.config import API_ROOT, GatewayConfig
from gateway.main import create_app
from gateway.models.tenancy import User

MASTER_KEY = "sk-test-master"  # pragma: allowlist secret
OPERATOR_EMAIL = "operator@example.com"
OPERATOR_PASSWORD = "operator-password"  # pragma: allowlist secret


def _db_path(tmp_path: Path) -> str:
    return f"sqlite:///{tmp_path / 'address-authority.db'}"


def _client(tmp_path: Path) -> TestClient:
    config = GatewayConfig(
        database_url=_db_path(tmp_path),
        master_key=MASTER_KEY,
        require_pricing=False,
    )
    return TestClient(create_app(config))


def _operator(tmp_path: Path) -> User:
    engine = create_engine(_db_path(tmp_path))
    with sessionmaker(bind=engine)() as session:
        operator = session.execute(select(User).where(col(User.email) == OPERATOR_EMAIL)).scalars().one()
        session.expunge(operator)
        return operator


def test_the_first_claim_of_a_deployment_proves_the_address_without_the_master_key(tmp_path: Path) -> None:
    """The operator claiming an unclaimed deployment holds deployment authority through a session.

    Pins the first-claim half by itself: no master key is presented, so only that half
    can answer. This is the one path where a cookie-authenticated caller proves an address.
    """
    with _client(tmp_path) as client:
        signed_in = client.post(f"{API_ROOT}/auth/session", json={"master_key": MASTER_KEY})
        assert signed_in.status_code == 200, signed_in.text

        response = client.put(
            f"{API_ROOT}/auth/password",
            json={"email": OPERATOR_EMAIL, "new_password": OPERATOR_PASSWORD},
        )

    assert response.status_code == 200, response.text
    assert _operator(tmp_path).email_proven_at is not None


def test_the_master_key_claiming_an_address_proves_it(tmp_path: Path) -> None:
    """Deployment authority still proves the holder, which first boot depends on."""
    with _client(tmp_path) as client:
        response = client.put(
            f"{API_ROOT}/auth/password",
            json={"email": OPERATOR_EMAIL, "new_password": OPERATOR_PASSWORD},
            headers={"Otari-Key": MASTER_KEY},
        )

    assert response.status_code == 200, response.text
    operator = _operator(tmp_path)
    assert operator.email_verified_at is not None
    assert operator.email_proven_at is not None
