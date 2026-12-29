from datetime import UTC, datetime

import pytest

from gateway.adapters.identity_provider_adapter import _refusal_reaching
from gateway.models.identity import ProviderSignInRefusal
from gateway.models.tenancy import User

STAMPED = datetime(2026, 12, 4, tzinfo=UTC)


def _account(*, password: bool, provider: str | None, verified: bool) -> User:
    return User(
        email="ada@example.com",
        hashed_password="a-hash" if password else None,  # pragma: allowlist secret
        oauth_provider=provider,
        email_verified_at=STAMPED if verified else None,
    )


@pytest.mark.parametrize(
    ("password", "provider", "verified", "expected"),
    [
        (False, None, False, None),
        (False, "google", False, None),
        (False, "github", False, ProviderSignInRefusal.NAMES_ANOTHER_PROVIDER),
        (False, "google", True, None),
        (False, "github", True, ProviderSignInRefusal.NAMES_ANOTHER_PROVIDER),
        (False, None, True, ProviderSignInRefusal.NAMES_NO_WAY_IN),
        (True, None, True, ProviderSignInRefusal.HOLDS_A_PASSWORD),
        (True, None, False, ProviderSignInRefusal.HOLDS_A_PASSWORD),
        (True, "google", True, ProviderSignInRefusal.HOLDS_A_PASSWORD),
        (True, "google", False, ProviderSignInRefusal.HOLDS_A_PASSWORD),
        (True, "github", True, ProviderSignInRefusal.HOLDS_A_PASSWORD),
        (True, "github", False, ProviderSignInRefusal.HOLDS_A_PASSWORD),
    ],
)
def test_the_rule_answers_for_every_combination_it_reads(
    password: bool, provider: str | None, verified: bool, expected: ProviderSignInRefusal | None
) -> None:
    assert _refusal_reaching(_account(password=password, provider=provider, verified=verified), "google") == expected


def test_an_unclaimed_account_naming_another_provider_is_not_reached() -> None:
    unclaimed = _account(password=False, provider="github", verified=False)

    assert unclaimed.sign_in_means.name == "NONE"
    assert _refusal_reaching(unclaimed, "google") is ProviderSignInRefusal.NAMES_ANOTHER_PROVIDER


def test_every_refusal_names_what_the_person_can_do() -> None:
    advice = {refusal: refusal.advice for refusal in ProviderSignInRefusal}

    assert len(set(advice.values())) == len(ProviderSignInRefusal)
    assert all(sentence.endswith(".") for sentence in advice.values())
    assert "password" in advice[ProviderSignInRefusal.HOLDS_A_PASSWORD]
    assert "provider" in advice[ProviderSignInRefusal.NAMES_ANOTHER_PROVIDER]
    assert "passkey" in advice[ProviderSignInRefusal.NAMES_NO_WAY_IN]
