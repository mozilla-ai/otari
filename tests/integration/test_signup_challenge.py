"""A signup challenge refusal precedes every account lookup and writes nothing."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from _mail_support import RecordingTransport, configure_mail
from gateway.api.deps.ports import get_signup_address_port, get_signup_challenge_port
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.models.tenancy import User
from gateway.repositories.tenancy import UserRepository

PASSWORD = "a-real-password"  # pragma: allowlist secret


class Challenge:
    def __init__(self, *, passes: bool) -> None:
        self.answer = passes
        self.seen: list[tuple[str | None, str | None]] = []

    async def passes(self, token: str | None, *, client_ip: str | None) -> bool:
        self.seen.append((token, client_ip))
        return self.answer


class AddressPolicy:
    def __init__(self) -> None:
        self.asked = False

    async def allows_address(self, address: str) -> bool:
        self.asked = True
        return True


def _override(client: TestClient, monkeypatch: pytest.MonkeyPatch, challenge: Challenge) -> AddressPolicy:
    app = client.app
    assert isinstance(app, FastAPI)
    monkeypatch.setitem(app.dependency_overrides, get_signup_challenge_port, lambda: challenge)
    policy = AddressPolicy()
    monkeypatch.setitem(app.dependency_overrides, get_signup_address_port, lambda: policy)
    return policy


@pytest.mark.asyncio
@pytest.mark.parametrize("token", [None, "a-refused-token"])
async def test_refusal_precedes_every_check_and_writes_nothing(
    client: TestClient,
    async_db: AsyncSession,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
    recorded_mail: RecordingTransport,
    token: str | None,
) -> None:
    configure_mail(monkeypatch, test_config)
    monkeypatch.setattr(test_config, "open_signup", True)
    monkeypatch.setattr(test_config, "public_base_url", "https://otari.example.com")
    challenge = Challenge(passes=False)
    policy = _override(client, monkeypatch, challenge)

    async def unexpected_lookup(*_args: object, **_kwargs: object) -> None:
        pytest.fail("A refused challenge must not reach the identity lookup")

    monkeypatch.setattr(UserRepository, "get_by_email", unexpected_lookup)
    users_before = (await async_db.execute(select(func.count()).select_from(User))).scalar_one()
    recorded_mail.sent.clear()

    response = client.post(
        f"{API_ROOT}/auth/signup",
        json={"email": "ada@example.com", "password": PASSWORD, "challenge_token": token},
    )

    assert response.status_code == 403, response.text
    assert response.json()["code"] == "signup_verification_required"
    assert response.headers["Otari-Error-Code"] == "signup_verification_required"
    assert [seen_token for seen_token, _ in challenge.seen] == [token]
    assert not policy.asked
    assert (await async_db.execute(select(func.count()).select_from(User))).scalar_one() == users_before
    assert recorded_mail.sent == []


def test_a_passing_challenge_signs_up_as_before(
    client: TestClient,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
    recorded_mail: RecordingTransport,
) -> None:
    configure_mail(monkeypatch, test_config)
    monkeypatch.setattr(test_config, "open_signup", True)
    monkeypatch.setattr(test_config, "public_base_url", "https://otari.example.com")
    challenge = Challenge(passes=True)
    policy = _override(client, monkeypatch, challenge)

    response = client.post(
        f"{API_ROOT}/auth/signup",
        json={"email": "ada@example.com", "password": PASSWORD, "challenge_token": "a-good-token"},
    )

    assert response.status_code == 200, response.text
    assert [seen_token for seen_token, _ in challenge.seen] == ["a-good-token"]
    assert challenge.seen[0][1] is not None
    assert policy.asked
    assert len(recorded_mail.sent) == 1


def test_an_oversized_token_is_refused_before_the_challenge(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    challenge = Challenge(passes=True)
    _override(client, monkeypatch, challenge)

    response = client.post(
        f"{API_ROOT}/auth/signup",
        json={"email": "ada@example.com", "password": PASSWORD, "challenge_token": "x" * 4097},
    )

    assert response.status_code == 422
    assert challenge.seen == []
