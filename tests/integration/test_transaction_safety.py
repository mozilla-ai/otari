"""Tests for transaction safety: rollback on commit failure and narrowed exception handling."""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.config import API_KEY_HEADER, API_ROOT
from gateway.models.budgets import Budget
from gateway.models.pricing import ModelPricing
from gateway.models.users import User
from gateway.services.budgets._reservations import _cas_reset_user_budget, _is_model_free

from .conftest import drain_last_used_bumps


@contextmanager
def _commits_fail_and_are_rolled_back() -> Iterator[None]:
    """Every commit fails, and every session it failed on has to be rolled back.

    By session, because a background refresh can fail and roll back its own session at the same time.
    """
    failed: list[AsyncSession] = []
    rolled_back: list[AsyncSession] = []
    rollback = AsyncSession.rollback

    async def failing(session: AsyncSession) -> None:
        failed.append(session)
        raise OperationalError("db", {}, Exception("connection lost"))

    async def recorded(session: AsyncSession) -> None:
        rolled_back.append(session)
        await rollback(session)

    def not_rolled_back() -> list[AsyncSession]:
        return [session for session in failed if not any(session is other for other in rolled_back)]

    with patch.object(AsyncSession, "commit", failing), patch.object(AsyncSession, "rollback", recorded):
        yield
        # The request's own rollback is done by now; a background one may still be on its way.
        deadline = time.monotonic() + 2
        while not_rolled_back() and time.monotonic() < deadline:
            time.sleep(0.02)
    assert failed
    assert not_rolled_back() == []


def test_create_user_rollback_on_commit_failure(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """create_user rolls back and returns 500 when commit fails."""
    # Provisioned before the patch, for the reason the delete case below states:
    # this route resolves the caller's organization now, and first-boot
    # provisioning commits outside the handler's own rollback.
    assert client.get(f"{API_ROOT}/organizations/me", headers=master_key_header).status_code == 200

    with _commits_fail_and_are_rolled_back():
        resp = client.post(
            f"{API_ROOT}/users",
            json={"user_id": "fail-user"},
            headers=master_key_header,
        )
    assert resp.status_code == 500


def test_delete_user_rollback_on_commit_failure(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """delete_user returns 500 and leaves the user when its commit fails."""
    client.post(f"{API_ROOT}/users", json={"user_id": "del-fail-user"}, headers=master_key_header)
    # Provisioned before the patch, for the reason the create-key case below
    # states: this route resolves the caller's organization now, and first-boot
    # provisioning commits outside the handler's own rollback.
    assert client.get(f"{API_ROOT}/organizations/me", headers=master_key_header).status_code == 200

    with patch(
        "gateway.api.routes.users.AsyncSession.commit",
        side_effect=OperationalError("db", {}, Exception("connection lost")),
    ):
        resp = client.delete(f"{API_ROOT}/users/del-fail-user", headers=master_key_header)
    assert resp.status_code == 500

    resp = client.get(f"{API_ROOT}/users/del-fail-user", headers=master_key_header)
    assert resp.status_code == 200


def test_create_key_rollback_on_commit_failure(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """create_key rolls back on commit failure."""
    # Provisioned before the patch: the route resolves the caller's organization,
    # and first-boot provisioning commits, which the patch below would otherwise
    # fail outside the handler's own rollback.
    assert client.get(f"{API_ROOT}/organizations/me", headers=master_key_header).status_code == 200
    with _commits_fail_and_are_rolled_back():
        resp = client.post(
            f"{API_ROOT}/keys",
            json={"key_name": "fail-key"},
            headers=master_key_header,
        )
    assert resp.status_code == 500


def test_create_budget_rollback_on_commit_failure(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """create_budget rolls back on commit failure."""
    # Provisioned before the patch, or first-boot provisioning fails on it and the handler never runs.
    assert client.get(f"{API_ROOT}/organizations/me", headers=master_key_header).status_code == 200
    with _commits_fail_and_are_rolled_back():
        resp = client.post(
            f"{API_ROOT}/budgets",
            json={"max_budget": 100.0},
            headers=master_key_header,
        )
    assert resp.status_code == 500


def test_set_pricing_rollback_on_commit_failure(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """set_pricing rolls back on commit failure."""
    with _commits_fail_and_are_rolled_back():
        resp = client.post(
            f"{API_ROOT}/pricing",
            json={
                "model_key": "openai:gpt-4o",
                "input_price_per_million": 2.5,
                "output_price_per_million": 10.0,
            },
            headers=master_key_header,
        )
    assert resp.status_code == 500


@pytest.mark.asyncio
async def test_cas_reset_user_budget_rollback_on_commit_failure(async_db: AsyncSession) -> None:
    """_cas_reset_user_budget rolls back and re-raises when commit fails."""
    from datetime import UTC, datetime, timedelta

    now = datetime.now(UTC)
    # A past reset time makes the CAS UPDATE match the row so the code reaches commit.
    user = User(user_id="reset-fail-user", spend=50.0, next_budget_reset_at=now - timedelta(seconds=1))
    budget = Budget(max_budget=100.0, budget_duration_sec=3600)
    async_db.add_all([user, budget])
    await async_db.commit()

    with (
        patch.object(async_db, "commit", side_effect=OperationalError("db", {}, Exception("disk full"))),
        patch.object(async_db, "rollback", wraps=async_db.rollback) as mock_rollback,
    ):
        with pytest.raises(OperationalError):
            await _cas_reset_user_budget(async_db, user, budget, now)

        mock_rollback.assert_called_once()


@pytest.mark.asyncio
async def test_a_reset_another_request_won_leaves_the_session_readable(async_db: AsyncSession) -> None:
    """Losing the reset race must not expire what the caller reads next.

    A rollback expires every instance in the session, so the caller's next read of
    the user or its budget would be sync IO on an async session (MissingGreenlet).
    """
    from datetime import UTC, datetime, timedelta

    now = datetime.now(UTC)
    budget = Budget(max_budget=100.0, budget_duration_sec=3600)
    user = User(user_id="reset-race-user", spend=50.0, next_budget_reset_at=now - timedelta(seconds=1))
    async_db.add_all([user, budget])
    await async_db.commit()
    # Another request rolls the window first, behind this one's back.
    await async_db.execute(
        update(User)
        .where(User.user_id == "reset-race-user")
        .values(spend=0, next_budget_reset_at=now + timedelta(hours=1))
        .execution_options(synchronize_session=False)
    )
    await async_db.commit()

    returned = await _cas_reset_user_budget(async_db, user, budget, now)

    assert returned.spend == 0
    assert returned.next_budget_reset_at is not None
    assert budget.max_budget == 100


@pytest.mark.asyncio
async def test_is_model_free_catches_value_error(async_db: AsyncSession) -> None:
    """_is_model_free returns False on ValueError from split_model_provider."""
    result = await _is_model_free(async_db, "completely-invalid-model-string-no-provider")
    assert result is False


@pytest.mark.asyncio
async def test_is_model_free_catches_unsupported_provider_error(async_db: AsyncSession) -> None:
    """_is_model_free returns False on UnsupportedProviderError from split_model_provider."""
    result = await _is_model_free(async_db, "unknown:some-model")
    assert result is False


@pytest.mark.asyncio
async def test_is_model_free_accepts_string_provider_from_any_llm(async_db: AsyncSession) -> None:
    """_is_model_free stays fail-closed when any-llm returns a registry-only string provider."""
    with patch(
        "gateway.services.budgets._reservations.AnyLLM.split_model_provider",
        return_value=("registry-only", "model"),
    ):
        result = await _is_model_free(async_db, "registry-only:model")

    assert result is False


@pytest.mark.asyncio
async def test_is_model_free_uses_the_resolved_provider_instance(async_db: AsyncSession) -> None:
    """Policies are named locally, while their selected targets may use instances."""
    pricing = ModelPricing(model_key="otari.ai:Kimi-K3", input_price_per_million=0, output_price_per_million=0)
    lookup = AsyncMock(return_value=pricing)
    with patch("gateway.services.budgets._reservations.find_model_pricing", lookup):
        result = await _is_model_free(async_db, "Kimi-K3", pricing_provider="otari.ai")

    assert result is True
    # ``organization_id`` is passed through so "free" means free at the caller's
    # organization's rate: a model the deployment prices at zero is not free to an
    # organization that overrode it. None is the deployment-wide answer, which is
    # what a caller that resolves no organization gets.
    lookup.assert_awaited_once_with(async_db, "otari.ai", "Kimi-K3", organization_id=None)


@pytest.mark.asyncio
async def test_is_model_free_catches_sqlalchemy_error(async_db: AsyncSession) -> None:
    """_is_model_free returns False on SQLAlchemy errors during pricing lookup."""
    with patch(
        "gateway.services.budgets._reservations.find_model_pricing",
        side_effect=OperationalError("db", {}, Exception("connection lost")),
    ):
        result = await _is_model_free(async_db, "openai:gpt-4o")
        assert result is False


@pytest.mark.asyncio
async def test_is_model_free_does_not_catch_unexpected_errors(async_db: AsyncSession) -> None:
    """_is_model_free does not swallow unexpected non-DB, non-ValueError exceptions."""
    with (
        patch("gateway.services.budgets._reservations.find_model_pricing", side_effect=RuntimeError("unexpected")),
        pytest.raises(RuntimeError, match="unexpected"),
    ):
        await _is_model_free(async_db, "openai:gpt-4o")


def test_auth_commit_failure_does_not_break_verification(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """API key verification succeeds even if the last_used_at commit fails."""
    key_resp = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "auth-fail-key"},
        headers=master_key_header,
    )
    api_key = key_resp.json()["key"]

    with patch(
        "gateway.api.deps.AsyncSession.commit",
        side_effect=OperationalError("db", {}, Exception("connection lost")),
    ):
        resp = client.get(
            f"{API_ROOT}/users",
            headers={API_KEY_HEADER: f"Bearer {api_key}"},
        )
        # Auth should not crash with 500 from the commit failure.
        # The /api/v1/users endpoint requires master key, so we may get 401
        # (API key not accepted as master key), but crucially not 500.
        assert resp.status_code != 500
        drain_last_used_bumps(client)
