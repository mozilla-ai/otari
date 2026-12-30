"""Budgets and API keys declared in config.yml, applied at every start."""

import asyncio
import secrets
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session

from gateway.adapters.api_key_format_adapter import DefaultApiKeyFormatAdapter
from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.core.settings.api_keys import ApiKeyConfig
from gateway.core.settings.budgets import BudgetConfig
from gateway.exceptions.budget_exceptions import DeclaredAccessError
from gateway.main import apply_declared_access
from gateway.models.api_keys import APIKey, DisabledReason
from gateway.models.budgets import SCOPE_API_TOKEN, Budget, ScopedBudget
from gateway.types.key_scope import KeyScopeSet

from .conftest import _to_async_url, build_test_client

MASTER = {API_KEY_HEADER: "Bearer test-master-key"}


def _secret() -> str:
    return "tk-" + secrets.token_urlsafe(48)


SECRET = _secret()
OTHER_SECRET = _secret()

BUDGETS = {
    "end-user-budget-ai": BudgetConfig(max_budget=0.1, reset_alignment="calendar_day", rpm_limit=40, tpm_limit=2000),
    "end-user-budget-memories": BudgetConfig(max_budget=0.05, reset_alignment="calendar_day"),
    "mlpa-global": BudgetConfig(max_budget=100, reset_alignment="calendar_day"),
    "mlpa-global-2": BudgetConfig(max_budget=200, reset_alignment="calendar_month"),
}


def _key(**overrides: Any) -> ApiKeyConfig:
    fields: dict[str, Any] = {
        "secret": SecretStr(SECRET),
        "user_id": "mlpa",
        "is_service_key": True,
        "end_user_budget_ids": ["end-user-budget-ai"],
        "end_user_budget_id": "end-user-budget-ai",
        "ceiling": "mlpa-global",
    }
    fields.update(overrides)
    return ApiKeyConfig(**fields)


def _config(
    base: GatewayConfig, *, budgets: dict[str, BudgetConfig] | None = None, **keys: ApiKeyConfig
) -> GatewayConfig:
    return base.model_copy(update={"budgets": BUDGETS if budgets is None else budgets, "api_keys": keys})


@contextmanager
def _boot(config: GatewayConfig) -> Iterator[TestClient]:
    """Start a gateway on ``config``, and stop it on the way out, as a restart would."""
    started: Generator[TestClient] = build_test_client(config)
    try:
        yield next(started)
    finally:
        started.close()


def _authenticates(client: TestClient, secret: str) -> bool:
    response = client.get(f"{API_ROOT}/models", headers={API_KEY_HEADER: f"Bearer {secret}"})
    assert response.status_code in (200, 401), response.text
    return response.status_code == 200


def _declared_keys(client: TestClient) -> list[dict[str, Any]]:
    response = client.get(f"{API_ROOT}/keys", headers=MASTER)
    assert response.status_code == 200, response.text
    return [key for key in response.json() if key["config_name"] is not None]


def _key_ceilings(client: TestClient, key_id: str) -> list[dict[str, Any]]:
    response = client.get(
        f"{API_ROOT}/scoped-budgets", params={"scope_type": SCOPE_API_TOKEN, "scope_id": key_id}, headers=MASTER
    )
    assert response.status_code == 200, response.text
    return list(response.json())


def test_declared_budgets_and_key_are_created_and_the_secret_authenticates(test_config: GatewayConfig) -> None:
    with _boot(_config(test_config, mlpa=_key())) as client:
        budget = client.get(f"{API_ROOT}/budgets/end-user-budget-ai", headers=MASTER).json()
        assert budget["max_budget"] == 0.1
        assert budget["reset_alignment"] == "calendar_day"
        assert budget["rpm_limit"] == 40
        assert budget["tpm_limit"] == 2000
        assert budget["origin"] == "config"

        (key,) = _declared_keys(client)
        assert key["config_name"] == "mlpa"
        assert key["key_name"] == "mlpa"
        assert key["user_id"] == "mlpa"
        assert key["is_service_key"] is True
        assert key["end_user_budget_id"] == "end-user-budget-ai"
        assert key["end_user_budget_ids"] == ["end-user-budget-ai"]
        assert key["key_prefix"] == SECRET[:10]
        assert key["key_suffix"] == SECRET[-4:]
        # The secret is never echoed back, in the key or anywhere else in the listing.
        assert SECRET not in client.get(f"{API_ROOT}/keys", headers=MASTER).text

        (ceiling,) = _key_ceilings(client, key["id"])
        assert ceiling["budget_id"] == "mlpa-global"

        assert _authenticates(client, SECRET)
        assert not _authenticates(client, OTHER_SECRET)


def test_a_restart_applies_the_same_config_without_a_second_row(test_config: GatewayConfig) -> None:
    config = _config(test_config, mlpa=_key())
    with _boot(config) as client:
        (first,) = _declared_keys(client)
        (first_ceiling,) = _key_ceilings(client, first["id"])

    with _boot(config) as client:
        (second,) = _declared_keys(client)
        assert second["id"] == first["id"]
        (second_ceiling,) = _key_ceilings(client, second["id"])
        assert second_ceiling["id"] == first_ceiling["id"]
        assert _authenticates(client, SECRET)


def test_a_change_made_through_the_api_survives_a_restart(test_config: GatewayConfig) -> None:
    """An emergency shut-off made through the API is not undone by a restart or a new replica."""
    config = _config(test_config, mlpa=_key())
    with _boot(config) as client:
        (key,) = _declared_keys(client)
        assert (
            client.patch(f"{API_ROOT}/budgets/mlpa-global", json={"max_budget": 0}, headers=MASTER).status_code == 200
        )
        assert (
            client.patch(f"{API_ROOT}/keys/{key['id']}", json={"is_active": False}, headers=MASTER).status_code == 200
        )

    with _boot(config) as client:
        assert client.get(f"{API_ROOT}/budgets/mlpa-global", headers=MASTER).json()["max_budget"] == 0
        assert client.get(f"{API_ROOT}/keys/{key['id']}", headers=MASTER).json()["is_active"] is False
        assert not _authenticates(client, SECRET)


def test_changing_an_entry_in_config_writes_it_back_over_the_api_change(test_config: GatewayConfig) -> None:
    with _boot(_config(test_config, mlpa=_key())) as client:
        (key,) = _declared_keys(client)
        client.patch(f"{API_ROOT}/budgets/mlpa-global", json={"max_budget": 0}, headers=MASTER)
        client.patch(f"{API_ROOT}/keys/{key['id']}", json={"is_active": False}, headers=MASTER)

    budgets = {**BUDGETS, "mlpa-global": BudgetConfig(max_budget=50, reset_alignment="calendar_day")}
    with _boot(_config(test_config, budgets=budgets, mlpa=_key(key_name="mlpa-service"))) as client:
        assert client.get(f"{API_ROOT}/budgets/mlpa-global", headers=MASTER).json()["max_budget"] == 50
        assert client.get(f"{API_ROOT}/keys/{key['id']}", headers=MASTER).json()["is_active"] is True
        assert _authenticates(client, SECRET)


def test_a_revoked_declared_key_stays_revoked_when_its_entry_changes(
    test_config: GatewayConfig, test_db: Session
) -> None:
    """Revocation holds until no caller can undo it, so a config.yml change does not rewrite it."""
    with _boot(_config(test_config, mlpa=_key())) as client:
        (key,) = _declared_keys(client)
        assert client.post(f"{API_ROOT}/oauth/apps/revoke", data={"token": SECRET}).status_code == 200
        assert not _authenticates(client, SECRET)

    with _boot(_config(test_config, mlpa=_key(key_name="mlpa-service"))) as client:
        stored = client.get(f"{API_ROOT}/keys/{key['id']}", headers=MASTER).json()
        assert stored["key_name"] == "mlpa-service"
        assert stored["is_active"] is False
        assert not _authenticates(client, SECRET)
    row = test_db.get(APIKey, key["id"])
    assert row is not None
    assert row.disabled_reason is DisabledReason.REVOKED


def test_a_new_secret_for_a_revoked_declared_key_is_not_marked_revoked(
    test_config: GatewayConfig, test_db: Session
) -> None:
    with _boot(_config(test_config, mlpa=_key())) as client:
        (key,) = _declared_keys(client)
        assert client.post(f"{API_ROOT}/oauth/apps/revoke", data={"token": SECRET}).status_code == 200

    with _boot(_config(test_config, mlpa=_key(secret=SecretStr(OTHER_SECRET)))) as client:
        stored = client.get(f"{API_ROOT}/keys/{key['id']}", headers=MASTER).json()
        assert stored["is_active"] is True
        assert stored["disabled_reason"] is None
        assert _authenticates(client, OTHER_SECRET)
        assert not _authenticates(client, SECRET)
    row = test_db.get(APIKey, key["id"])
    assert row is not None
    assert row.disabled_reason is None


def test_a_revoked_declared_key_works_again_under_a_new_secret(test_config: GatewayConfig, test_db: Session) -> None:
    with _boot(_config(test_config, mlpa=_key())) as client:
        (key,) = _declared_keys(client)
        assert client.post(f"{API_ROOT}/oauth/apps/revoke", data={"token": SECRET}).status_code == 200

    with _boot(_config(test_config, mlpa=_key(secret=SecretStr(OTHER_SECRET)))) as client:
        assert _authenticates(client, OTHER_SECRET)

    with _boot(_config(test_config, mlpa=_key(secret=SecretStr(OTHER_SECRET), key_name="mlpa-service"))) as client:
        stored = client.get(f"{API_ROOT}/keys/{key['id']}", headers=MASTER).json()
        assert (stored["key_name"], stored["is_active"], stored["disabled_reason"]) == ("mlpa-service", True, None)
        assert _authenticates(client, OTHER_SECRET)
    row = test_db.get(APIKey, key["id"])
    assert row is not None
    assert (row.is_active, row.disabled_reason) == (True, None)


def test_a_declared_key_deleted_through_the_api_is_created_again(test_config: GatewayConfig) -> None:
    config = _config(test_config, mlpa=_key())
    with _boot(config) as client:
        (key,) = _declared_keys(client)
        assert client.delete(f"{API_ROOT}/keys/{key['id']}", headers=MASTER).status_code in (200, 204)

    with _boot(config) as client:
        (again,) = _declared_keys(client)
        assert again["id"] != key["id"]
        assert _authenticates(client, SECRET)


def test_changing_the_secret_in_config_changes_the_keys_secret(test_config: GatewayConfig) -> None:
    with _boot(_config(test_config, mlpa=_key())) as client:
        (before,) = _declared_keys(client)

    with _boot(_config(test_config, mlpa=_key(secret=SecretStr(OTHER_SECRET)))) as client:
        (after,) = _declared_keys(client)
        assert after["id"] == before["id"]
        assert after["key_suffix"] == OTHER_SECRET[-4:]
        assert _authenticates(client, OTHER_SECRET)
        assert not _authenticates(client, SECRET)


def test_changing_the_end_user_budgets_in_config_is_applied_at_the_next_start(test_config: GatewayConfig) -> None:
    with _boot(_config(test_config, mlpa=_key())):
        pass

    changed = _key(
        end_user_budget_ids=["end-user-budget-ai", "end-user-budget-memories"],
        end_user_budget_id="end-user-budget-memories",
    )
    with _boot(_config(test_config, mlpa=changed)) as client:
        (key,) = _declared_keys(client)
        assert key["end_user_budget_ids"] == ["end-user-budget-ai", "end-user-budget-memories"]
        assert key["end_user_budget_id"] == "end-user-budget-memories"


def test_a_declared_cap_on_end_users_is_applied_and_changed_at_the_next_start(test_config: GatewayConfig) -> None:
    with _boot(_config(test_config, mlpa=_key(max_end_users=2))) as client:
        (key,) = _declared_keys(client)
        assert key["max_end_users"] == 2

    with _boot(_config(test_config, mlpa=_key(max_end_users=None))) as client:
        (key,) = _declared_keys(client)
        assert key["max_end_users"] is None


def test_changing_the_ceiling_in_config_moves_the_one_ceiling(test_config: GatewayConfig) -> None:
    with _boot(_config(test_config, mlpa=_key(ceiling=None))) as client:
        (key,) = _declared_keys(client)
        assert _key_ceilings(client, key["id"]) == []

    with _boot(_config(test_config, mlpa=_key())) as client:
        (attached,) = _key_ceilings(client, key["id"])
        assert attached["budget_id"] == "mlpa-global"

    with _boot(_config(test_config, mlpa=_key(ceiling="mlpa-global-2"))) as client:
        (moved,) = _key_ceilings(client, key["id"])
        assert moved["id"] == attached["id"]
        assert moved["budget_id"] == "mlpa-global-2"

    # Leaving the ceiling out does not remove it.
    with _boot(_config(test_config, mlpa=_key(ceiling=None))) as client:
        (kept,) = _key_ceilings(client, key["id"])
        assert kept["id"] == attached["id"]


def test_a_key_minted_through_the_api_is_taken_over_by_its_secret(test_config: GatewayConfig) -> None:
    with _boot(test_config) as client:
        minted = client.post(f"{API_ROOT}/keys", json={"key_name": "minted", "user_id": "mlpa"}, headers=MASTER).json()

    with _boot(_config(test_config, mlpa=_key(secret=SecretStr(minted["key"])))) as client:
        (key,) = _declared_keys(client)
        assert key["id"] == minted["id"]
        assert key["is_service_key"] is True
        assert _authenticates(client, minted["key"])


def test_a_declaration_removed_from_config_is_kept_and_no_longer_marked(test_config: GatewayConfig) -> None:
    with _boot(_config(test_config, mlpa=_key())) as client:
        (key,) = _declared_keys(client)

    with _boot(test_config) as client:
        assert _declared_keys(client) == []
        kept = client.get(f"{API_ROOT}/keys/{key['id']}", headers=MASTER).json()
        assert kept["config_name"] is None
        assert kept["is_service_key"] is True
        budget = client.get(f"{API_ROOT}/budgets/mlpa-global", headers=MASTER).json()
        assert budget["origin"] is None
        assert _authenticates(client, SECRET)


def test_a_declaration_restored_to_config_is_written_back_over_the_api_change(test_config: GatewayConfig) -> None:
    config = _config(test_config, mlpa=_key())
    with _boot(config) as client:
        (key,) = _declared_keys(client)

    with _boot(test_config) as client:
        client.patch(f"{API_ROOT}/budgets/mlpa-global", json={"max_budget": 0}, headers=MASTER)
        client.patch(f"{API_ROOT}/keys/{key['id']}", json={"is_active": False}, headers=MASTER)

    with _boot(config) as client:
        budget = client.get(f"{API_ROOT}/budgets/mlpa-global", headers=MASTER).json()
        assert budget["max_budget"] == 100
        assert budget["origin"] == "config"
        assert client.get(f"{API_ROOT}/keys/{key['id']}", headers=MASTER).json()["is_active"] is True
        assert _authenticates(client, SECRET)


def test_a_declared_key_cannot_demote_a_service_key_with_live_end_users(
    test_config: GatewayConfig, test_db: Session
) -> None:
    """The API refuses to demote a service key whose owner has an end user, and a declared entry writes the same
    columns straight from config.yml, so it must refuse too rather than leave the end user billed to a plain key."""
    with _boot(_config(test_config, mlpa=_key())) as client:
        (key,) = _declared_keys(client)
        created = client.put(
            f"{API_ROOT}/end-users/alice",
            json={"budget_id": "end-user-budget-ai"},
            headers={API_KEY_HEADER: SECRET},
        )
        assert created.status_code == 201, created.text

    # A renamed entry is a changed one, so the boot writes it over the row rather than leaving it as it is.
    with (
        pytest.raises(DeclaredAccessError, match="api_keys.mlpa"),
        _boot(_config(test_config, mlpa=_key(is_service_key=False, key_name="mlpa-plain"))),
    ):
        pass

    refused = test_db.get(APIKey, key["id"])
    assert refused is not None
    assert refused.is_service_key is True


def test_a_declared_key_demotes_a_service_key_whose_end_users_are_deleted(test_config: GatewayConfig) -> None:
    with _boot(_config(test_config, mlpa=_key())) as client:
        (key,) = _declared_keys(client)
        created = client.put(
            f"{API_ROOT}/end-users/alice",
            json={"budget_id": "end-user-budget-ai"},
            headers={API_KEY_HEADER: SECRET},
        )
        assert created.status_code == 201, created.text
        deleted = client.delete(f"{API_ROOT}/end-users/alice", headers={API_KEY_HEADER: SECRET})
        assert deleted.status_code == 204, deleted.text

    with _boot(_config(test_config, mlpa=_key(is_service_key=False))) as client:
        (demoted,) = _declared_keys(client)
        assert demoted["id"] == key["id"]
        assert demoted["is_service_key"] is False


def test_a_renamed_entry_cannot_demote_a_key_minted_through_the_api(test_config: GatewayConfig) -> None:
    """An entry naming a new config name for a minted key's secret finds that key by its secret, and refuses.

    The stored key holds no config name, because nothing declares it, so the entry's own name finds nothing. Only
    the secret ties them together, and the entry would make it a plain key while its end user is live.
    """
    with _boot(_config(test_config)) as client:
        minted = client.post(
            f"{API_ROOT}/keys",
            json={
                "key_name": "minted",
                "user_id": "mlpa",
                "is_service_key": True,
                "scopes": ["inference:run", "end-users:read", "end-users:write"],
                "end_user_budget_ids": ["end-user-budget-ai"],
                "end_user_budget_id": "end-user-budget-ai",
            },
            headers=MASTER,
        ).json()
        assert minted["is_service_key"] is True
        created = client.put(
            f"{API_ROOT}/end-users/alice",
            json={"budget_id": "end-user-budget-ai"},
            headers={API_KEY_HEADER: f"Bearer {minted['key']}"},
        )
        assert created.status_code == 201, created.text

    with (
        pytest.raises(DeclaredAccessError, match="api_keys.mlpa"),
        _boot(_config(test_config, mlpa=_key(secret=SecretStr(minted["key"]), is_service_key=False))),
    ):
        pass

    with _boot(_config(test_config)) as client:
        stored = client.get(f"{API_ROOT}/keys/{minted['id']}", headers=MASTER).json()
        assert stored["is_service_key"] is True
        assert stored["config_name"] is None


def test_a_declared_entry_that_drops_its_owner_cannot_demote_the_stored_key(test_config: GatewayConfig) -> None:
    """An entry that names no user bills the key to the shared default, whose end users are not the key's.

    The end user the stored key made belongs to the owner it was stored with, so the refusal counts that owner's
    end users rather than the ones the entry would move the key to, which are none.
    """
    with _boot(_config(test_config, mlpa=_key())) as client:
        (key,) = _declared_keys(client)
        created = client.put(
            f"{API_ROOT}/end-users/alice",
            json={"budget_id": "end-user-budget-ai"},
            headers={API_KEY_HEADER: SECRET},
        )
        assert created.status_code == 201, created.text

    with (
        pytest.raises(DeclaredAccessError, match="api_keys.mlpa"),
        _boot(_config(test_config, mlpa=_key(is_service_key=False, user_id=None))),
    ):
        pass

    with _boot(_config(test_config, mlpa=_key())) as client:
        (still,) = _declared_keys(client)
        assert still["id"] == key["id"]
        assert still["user_id"] == "mlpa"
        assert still["is_service_key"] is True


def test_an_unchanged_plain_entry_starts_over_a_key_promoted_through_the_api(test_config: GatewayConfig) -> None:
    """An entry config.yml already wrote, unchanged since, writes nothing, so it cannot fail the start.

    The operator made the declared plain key a service key through the API and it started an end user. The entry
    still says plain, but a start leaves what the API did to the key standing, so there is no demotion to refuse.
    """
    plain = _key(is_service_key=False, end_user_budget_ids=None, end_user_budget_id=None)
    with _boot(_config(test_config, mlpa=plain)) as client:
        (key,) = _declared_keys(client)
        promoted = client.patch(
            f"{API_ROOT}/keys/{key['id']}",
            json={
                "is_service_key": True,
                "scopes": ["inference:run", "end-users:read", "end-users:write"],
                "end_user_budget_ids": ["end-user-budget-ai"],
                "end_user_budget_id": "end-user-budget-ai",
            },
            headers=MASTER,
        )
        assert promoted.status_code == 200, promoted.text
        created = client.put(
            f"{API_ROOT}/end-users/alice",
            json={"budget_id": "end-user-budget-ai"},
            headers={API_KEY_HEADER: SECRET},
        )
        assert created.status_code == 201, created.text

    with _boot(_config(test_config, mlpa=plain)) as client:
        (restarted,) = _declared_keys(client)
        assert restarted["id"] == key["id"]
        assert restarted["is_service_key"] is True


def test_a_key_naming_a_missing_budget_stops_the_start_and_writes_nothing(test_config: GatewayConfig) -> None:
    config = _config(test_config, mlpa=_key(ceiling="no-such-budget"))

    with pytest.raises(DeclaredAccessError, match="api_keys.mlpa"), _boot(config):
        pass

    with _boot(test_config) as client:
        for budget_id in BUDGETS:
            assert client.get(f"{API_ROOT}/budgets/{budget_id}", headers=MASTER).status_code == 404
        assert _declared_keys(client) == []
        assert not _authenticates(client, SECRET)


@pytest.mark.asyncio
async def test_replicas_starting_at_once_create_one_of_each(test_config: GatewayConfig, postgres_url: str) -> None:
    """Every replica applies the declarations; the database holds one key, one ceiling and one row per budget."""
    config = _config(test_config, mlpa=_key())
    engine = create_async_engine(_to_async_url(postgres_url), pool_size=4)
    sessions = async_sessionmaker(engine, expire_on_commit=False)

    async def replica() -> None:
        async with sessions() as session:
            await apply_declared_access(config, session, DefaultApiKeyFormatAdapter(session))

    try:
        await asyncio.gather(*(replica() for _ in range(4)))
        async with sessions() as session:
            keys = (await session.execute(select(APIKey).where(APIKey.config_name == "mlpa"))).scalars().all()
            assert len(keys) == 1
            ceilings = (
                await session.execute(
                    select(func.count())
                    .select_from(ScopedBudget)
                    .where(ScopedBudget.scope_type == SCOPE_API_TOKEN, ScopedBudget.scope_id == keys[0].id)
                )
            ).scalar_one()
            assert ceilings == 1
            budgets = (await session.execute(select(func.count()).select_from(Budget))).scalar_one()
            assert budgets == len(BUDGETS)
    finally:
        await engine.dispose()


def test_a_declared_key_holds_its_scopes_and_a_change_to_them_is_written_back(test_config: GatewayConfig) -> None:
    with _boot(_config(test_config, mlpa=_key())) as client:
        (key,) = _declared_keys(client)
        assert key["scopes"] == KeyScopeSet.unscoped(is_service_key=True).stored

    with _boot(_config(test_config, mlpa=_key(scopes=["inference:run", "end-users:read"]))) as client:
        assert client.get(f"{API_ROOT}/keys/{key['id']}", headers=MASTER).json()["scopes"] == [
            "inference:run",
            "end-users:read",
        ]
        refused = client.delete(f"{API_ROOT}/end-users/alice", headers={API_KEY_HEADER: f"Bearer {SECRET}"})
        assert refused.status_code == 403, refused.text
