"""Import from OpenRouter through the routes: plan, key check and apply, on PostgreSQL.

OpenRouter is the fake in ``tests/_openrouter_support.py``, put in place of the
network by overriding the transport dependency for the test.
"""

import hashlib
import logging
import uuid
from collections.abc import Callable, Generator
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock

import httpx
import httpx2
import pytest
from any_llm.types.model import Model
from fastapi import status
from fastapi.testclient import TestClient
from sqlalchemy import select, update
from sqlalchemy import text as sql_text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session
from sqlmodel import col

from _openrouter_support import (
    DEDICATED_TOKEN,
    MANAGEMENT_TOKEN,
    REGULAR_TOKEN,
    FakeOpenRouter,
)
from gateway.api.deps.account_import import get_openrouter_transport
from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.models.account_import import AccountImportItem, AccountImportRun
from gateway.models.api_keys import APIKey
from gateway.models.budgets import SCOPE_API_TOKEN, Budget, ScopedBudget
from gateway.models.provider_keys import OrgProviderKey, OrgProviderKeyModel
from gateway.models.tenancy import Organization, OrganizationMember
from gateway.models.tenancy import User as TenancyUser
from gateway.models.users import User as EndUser
from gateway.repositories.account_import.account_import_item_repository import AccountImportItemRepository
from gateway.repositories.account_import.account_import_run_repository import AccountImportRunRepository
from gateway.repositories.providers import OrgProviderKeyModelRepository
from gateway.repositories.tenancy.org_provider_key_repository import OrgProviderKeyRepository
from gateway.services import alias_service, model_discovery_service
from gateway.services.account_import._service import MAX_OPEN_PLANS
from gateway.services.api_keys import ApiKeyService
from gateway.services.catalog import reset_selector_index, resolve_catalog_offerings
from gateway.services.model_discovery_service import ProviderDiscovery
from gateway.services.providers import OrgProviderModelService
from gateway.services.secret_box import generate_secret_key
from gateway.services.tenancy import org_provider_key_service
from gateway.services.tenancy.org_provider_key_service import OrgProviderKeyService, reset_org_provider_cache

from .conftest import build_test_client

_MASTER = {API_KEY_HEADER: "Bearer test-master-key"}
_IMPORTS = f"{API_ROOT}/organizations/me/imports/openrouter"
_REGULAR_SHA = hashlib.sha256(REGULAR_TOKEN.encode()).hexdigest()
_OPENAI_BYOK = "provider_key:aaaaaaaa-0000-0000-0000-000000000001"
_ANTHROPIC_BYOK = "provider_key:aaaaaaaa-0000-0000-0000-000000000002"


# What each provider lists to a key it accepts. A key starting ``sk-refused`` is refused.
_LISTED = {
    "openrouter": ["openai/gpt-4o-mini", "anthropic/claude-sonnet-4.5"],
    "openai": ["gpt-4.1-mini", "gpt-4o", "gpt-4o-mini", "o3"],
    "anthropic": ["claude-haiku-4-5"],
}


@pytest.fixture(autouse=True)
def _secret_key_and_discovery(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())

    async def _listed(impl_name: str, *, api_key: str | None = None, **_: object) -> ProviderDiscovery:
        if api_key is not None and api_key.startswith("sk-refused"):
            return ProviderDiscovery(
                provider=impl_name, models=[], error="Incorrect API key provided.", credentials_rejected=True
            )
        models = [Model(id=model, object="model", created=0, owned_by=impl_name) for model in _LISTED[impl_name]]
        return ProviderDiscovery(provider=impl_name, models=models, error=None)

    monkeypatch.setattr("gateway.services.providers._org_provider_model_service.test_provider_credentials", _listed)
    reset_org_provider_cache()
    yield
    reset_org_provider_cache()
    reset_selector_index()


@pytest.fixture
def openrouter(client: TestClient) -> Generator[FakeOpenRouter]:
    fake = FakeOpenRouter()
    client.app.dependency_overrides[get_openrouter_transport] = fake.transport  # type: ignore[attr-defined]
    yield fake
    client.app.dependency_overrides.pop(get_openrouter_transport, None)  # type: ignore[attr-defined]


@pytest.fixture
def workspace_id(client: TestClient) -> str:
    listed = client.get(f"{API_ROOT}/workspaces", headers=_MASTER)
    assert listed.status_code == status.HTTP_200_OK, listed.text
    return str(listed.json()["data"][0]["id"])


def _plan(client: TestClient, workspace_id: str, token: str = REGULAR_TOKEN) -> dict[str, Any]:
    response = client.post(f"{_IMPORTS}/plan", json={"token": token, "workspace_id": workspace_id}, headers=_MASTER)
    assert response.status_code == status.HTTP_200_OK, response.text
    return dict(response.json())


def _apply(client: TestClient, body: dict[str, Any]) -> httpx2.Response:
    return client.post(f"{_IMPORTS}/apply", json=body, headers=_MASTER)


def _imported_keys(db_session: Session) -> list[str]:
    keys = db_session.execute(select(APIKey)).scalars().all()
    return [key.id for key in keys if (key.metadata_ or {}).get("imported_from") == "openrouter"]


def _selected(plan: dict[str, Any]) -> list[str]:
    return [item["id"] for item in plan["items"] if item["default_selected"]]


def test_a_regular_key_imports_as_a_working_key_with_its_budget(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str, db_session: Session
) -> None:
    plan = _plan(client, workspace_id)
    assert plan["token"] == {"kind": "regular", "scope": "key", "label": "sk-or-v1-a1b...a1b2"}
    assert _selected(plan) == [f"key:{_REGULAR_SHA}", f"budget:{_REGULAR_SHA}"]
    assert plan["fallback"]["already_configured"] is False

    applied = _apply(client, {"plan_id": plan["plan_id"], "selected_item_ids": _selected(plan)})
    assert applied.status_code == status.HTTP_200_OK, applied.text
    result = applied.json()
    assert result["status"] == "applied"
    assert result["fallback"]["outcome"] == "not_requested"
    [created] = result["created_keys"]
    assert created["replaces_label"] == "sk-or-v1-a1b...a1b2"
    assert created["budget_id"] is not None
    assert result["test"]["key_item_id"] == f"key:{_REGULAR_SHA}"

    authed = client.get(f"{API_ROOT}/models", headers={API_KEY_HEADER: f"Bearer {created['secret']}"})
    assert authed.status_code == status.HTTP_200_OK, authed.text

    ceiling = db_session.execute(
        select(ScopedBudget).where(
            ScopedBudget.scope_type == SCOPE_API_TOKEN, ScopedBudget.scope_id == created["key_id"]
        )
    ).scalar_one()
    budget = db_session.get(Budget, ceiling.budget_id)
    assert budget is not None
    assert budget.max_budget == 50
    assert budget.reset_alignment == "calendar_month"
    assert ceiling.period_start is not None and ceiling.period_end is not None
    key = db_session.get(APIKey, created["key_id"])
    assert key is not None
    assert (created["key_prefix"], created["key_suffix"]) == (key.key_prefix, key.key_suffix)
    assert created["key_suffix"] == created["secret"][-4:]
    assert key.metadata_ == {"imported_from": "openrouter", "source_label": "sk-or-v1-a1b...a1b2"}
    assert key.reject_user_mismatch is False
    items = db_session.execute(select(AccountImportItem)).scalars().all()
    assert {(item.source_kind, item.source_id) for item in items} == {("key", _REGULAR_SHA), ("budget", _REGULAR_SHA)}
    run = db_session.get(AccountImportRun, uuid.UUID(plan["plan_id"]))
    assert run is not None and (run.status, run.plan) == ("applied", None), "a finished run keeps no plan"


def test_the_same_plan_cannot_be_applied_twice(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str
) -> None:
    plan = _plan(client, workspace_id)
    body = {"plan_id": plan["plan_id"], "selected_item_ids": _selected(plan)}
    assert _apply(client, body).status_code == status.HTTP_200_OK
    again = _apply(client, body)
    assert again.status_code == status.HTTP_409_CONFLICT
    assert again.json()["code"] == "import_already_applied"


def test_a_plan_being_applied_cannot_be_applied_again(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str, db_session: Session
) -> None:
    plan = _plan(client, workspace_id)
    db_session.execute(
        update(AccountImportRun).where(AccountImportRun.id == uuid.UUID(plan["plan_id"])).values(status="applying")
    )
    db_session.commit()
    again = _apply(client, {"plan_id": plan["plan_id"], "selected_item_ids": _selected(plan)})
    assert again.status_code == status.HTTP_409_CONFLICT, again.text
    assert again.json()["code"] == "import_already_applied"
    assert _imported_keys(db_session) == []


def test_a_key_a_concurrent_import_created_first_is_a_conflict_and_the_plan_is_released(
    client: TestClient,
    openrouter: FakeOpenRouter,
    workspace_id: str,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _plan(client, workspace_id)
    assert (
        _apply(client, {"plan_id": first["plan_id"], "selected_item_ids": [f"key:{_REGULAR_SHA}"]}).status_code == 200
    )
    earlier = _imported_keys(db_session)
    # The second plan was read before the first apply recorded its key: the race the ledger then decides.
    monkeypatch.setattr(AccountImportItemRepository, "imported_targets", AsyncMock(return_value={}))
    second = _plan(client, workspace_id)
    refused = _apply(client, {"plan_id": second["plan_id"], "selected_item_ids": _selected(second)})
    assert refused.status_code == status.HTTP_409_CONFLICT, refused.text
    assert refused.json()["code"] == "import_conflict"
    db_session.expire_all()
    assert _imported_keys(db_session) == earlier, "nothing of the conflicting apply committed"
    run = db_session.get(AccountImportRun, uuid.UUID(second["plan_id"]))
    assert run is not None and run.status == "failed", "released, so it may be applied again"


def test_a_second_import_creates_nothing_new(client: TestClient, openrouter: FakeOpenRouter, workspace_id: str) -> None:
    first = _plan(client, workspace_id)
    assert _apply(client, {"plan_id": first["plan_id"], "selected_item_ids": _selected(first)}).status_code == 200

    second = _plan(client, workspace_id)
    assert _selected(second) == []
    applied = _apply(client, {"plan_id": second["plan_id"], "selected_item_ids": []})
    assert applied.status_code == status.HTTP_200_OK, applied.text
    assert applied.json()["created_keys"] == []

    management = _plan(client, workspace_id, MANAGEMENT_TOKEN)
    prod = next(item for item in management["items"] if item["id"] == f"key:{_REGULAR_SHA}")
    assert prod["already_imported"] is True, "a management read matches a key imported with its own token"


def test_the_pasted_key_becomes_the_fallback(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str, db_session: Session
) -> None:
    plan = _plan(client, workspace_id)
    applied = _apply(
        client,
        {
            "plan_id": plan["plan_id"],
            "selected_item_ids": _selected(plan),
            "fallback": {"enabled": True, "key_source": "pasted", "api_key": REGULAR_TOKEN},
        },
    )
    assert applied.status_code == status.HTTP_200_OK, applied.text
    result = applied.json()
    assert result["fallback"]["outcome"] == "created"
    # Spelled the way the application sends it, through the same resolution, never a pinned selector.
    assert result["test"]["model"] == "openai/gpt-4o-mini"
    keys = client.get(f"{API_ROOT}/organizations/me/provider-keys", headers=_MASTER).json()
    listed = keys["data"] if isinstance(keys, dict) else keys
    assert [(key["provider"], key["name"]) for key in listed] == [("openrouter", "OpenRouter (imported)")]
    # OpenRouter's own id of a model the catalog names differently reaches the stored key at once.
    organization_id = db_session.execute(select(col(OrgProviderKey.organization_id))).scalar_one()
    assert resolve_catalog_offerings("anthropic/claude-sonnet-4.5", organization_id=organization_id)[:1] == (
        "openrouter:anthropic/claude-sonnet-4.5",
    )

    again = _plan(client, workspace_id)
    assert again["fallback"]["already_configured"] is True


def test_a_route_added_on_a_later_import_is_tested_with_a_key_an_earlier_one_created(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str, db_session: Session
) -> None:
    first = _plan(client, workspace_id)
    created = _apply(client, {"plan_id": first["plan_id"], "selected_item_ids": _selected(first)})
    assert created.status_code == status.HTTP_200_OK, created.text
    assert created.json()["test"]["model"] is None, "no route yet"

    second = _plan(client, workspace_id)
    routed = _apply(
        client,
        {
            "plan_id": second["plan_id"],
            "selected_item_ids": [],
            "fallback": {"enabled": True, "key_source": "pasted", "api_key": REGULAR_TOKEN},
        },
    )
    assert routed.status_code == status.HTTP_200_OK, routed.text
    result = routed.json()
    assert (result["created_keys"], result["fallback"]["outcome"]) == ([], "created")
    test = result["test"]
    assert (test["key_item_id"], test["existing_key"]) == (f"key:{_REGULAR_SHA}", True)
    assert (test["model"], test["provider"], test["only_route"]) == ("openai/gpt-4o-mini", "openrouter", True)

    db_session.execute(update(APIKey).values(is_active=False))
    db_session.commit()
    third = _plan(client, workspace_id)
    inactive = _apply(client, {"plan_id": third["plan_id"], "selected_item_ids": []})
    assert inactive.status_code == status.HTTP_200_OK, inactive.text
    assert (inactive.json()["test"]["key_item_id"], inactive.json()["test"]["model"]) == (None, None)


def test_the_test_call_takes_only_a_model_the_keys_model_list_allows(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str, db_session: Session
) -> None:
    first = _plan(client, workspace_id)
    assert (
        _apply(client, {"plan_id": first["plan_id"], "selected_item_ids": [f"key:{_REGULAR_SHA}"]}).status_code == 200
    )
    key = db_session.get(APIKey, _imported_keys(db_session)[0])
    assert key is not None and key.allowed_models is None
    # The key inherits its owner's list, which allows the fallback's Anthropic model and not its OpenAI one.
    db_session.execute(
        update(EndUser).where(EndUser.user_id == key.user_id).values(allowed_models=["openrouter:anthropic/*"])
    )
    db_session.commit()
    second = _plan(client, workspace_id)
    fallback = {"enabled": True, "key_source": "pasted", "api_key": REGULAR_TOKEN}
    routed = _apply(client, {"plan_id": second["plan_id"], "selected_item_ids": [], "fallback": fallback})
    assert routed.status_code == status.HTTP_200_OK, routed.text
    test = routed.json()["test"]
    assert test["provider"] == "openrouter"
    assert test["model"] is not None and "gpt-4o-mini" not in test["model"]


def test_the_test_call_takes_the_model_list_its_new_key_was_minted_with(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The owner's list is cleared between the mint and the test call; the new key keeps the list it got.
    lists = iter([["openrouter:anthropic/*"]])

    async def _cleared_after_the_mint(self: ApiKeyService, user_id: str) -> list[str] | None:
        return next(lists, None)

    monkeypatch.setattr(ApiKeyService, "user_allowlist", _cleared_after_the_mint)
    plan = _plan(client, workspace_id)
    fallback = {"enabled": True, "key_source": "pasted", "api_key": REGULAR_TOKEN}
    applied = _apply(
        client, {"plan_id": plan["plan_id"], "selected_item_ids": [f"key:{_REGULAR_SHA}"], "fallback": fallback}
    )
    assert applied.status_code == status.HTTP_200_OK, applied.text
    test = applied.json()["test"]
    assert test["model"] is not None and "gpt-4o-mini" not in test["model"]


@pytest.mark.parametrize(("plan_token", "key_source"), [(MANAGEMENT_TOKEN, "pasted"), (REGULAR_TOKEN, "dedicated")])
def test_a_management_key_cannot_be_the_fallback(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str, plan_token: str, key_source: str
) -> None:
    plan = _plan(client, workspace_id, plan_token)
    fallback = {"enabled": True, "key_source": key_source, "api_key": MANAGEMENT_TOKEN}
    refused = _apply(client, {"plan_id": plan["plan_id"], "selected_item_ids": [], "fallback": fallback})
    assert refused.status_code == status.HTTP_400_BAD_REQUEST
    assert refused.json()["code"] == "import_fallback_key_invalid"


def test_a_dedicated_fallback_key_carries_its_own_label(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str
) -> None:
    plan = _plan(client, workspace_id)
    fallback = {"enabled": True, "key_source": "dedicated", "api_key": DEDICATED_TOKEN}
    applied = _apply(client, {"plan_id": plan["plan_id"], "selected_item_ids": [], "fallback": fallback})
    assert applied.status_code == status.HTTP_200_OK, applied.text
    assert applied.json()["fallback"]["label"] == "sk-or-v1-9c4...9c4d"


def test_the_key_check_says_what_a_key_is(client: TestClient, openrouter: FakeOpenRouter) -> None:
    checked = client.post(f"{_IMPORTS}/key-check", json={"token": DEDICATED_TOKEN}, headers=_MASTER)
    assert checked.status_code == status.HTTP_200_OK, checked.text
    assert checked.json() == {
        "kind": "regular",
        "label": "sk-or-v1-9c4...9c4d",
        "usable_for_fallback": True,
        "limit_usd": "100.00",
        "reset": "monthly",
    }
    management = client.post(f"{_IMPORTS}/key-check", json={"token": MANAGEMENT_TOKEN}, headers=_MASTER)
    assert management.json()["usable_for_fallback"] is False


def test_management_import_creates_provider_keys_with_their_secret(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str
) -> None:
    plan = _plan(client, workspace_id, MANAGEMENT_TOKEN)
    assert plan["token"]["scope"] == "organization"
    staging = next(item for item in plan["items"] if item["title"] == "staging" and item["kind"] == "key")
    weekly_budget = f"budget:{staging['id'].split(':', 1)[1]}"
    applied = _apply(
        client,
        {
            "plan_id": plan["plan_id"],
            "selected_item_ids": [staging["id"], weekly_budget, _OPENAI_BYOK, _ANTHROPIC_BYOK],
            "provider_key_secrets": {_OPENAI_BYOK: "sk-proj-test-1234"},
            "acknowledged_restrictions": [_OPENAI_BYOK],
        },
    )
    assert applied.status_code == status.HTTP_200_OK, applied.text
    result = applied.json()
    outcomes = {entry["item_id"]: entry["outcome"] for entry in result["results"]}
    assert outcomes[_OPENAI_BYOK] == "created"
    assert outcomes[_ANTHROPIC_BYOK] == "skipped"
    remaining = {(entry["item_id"], entry["reason"]) for entry in result["remaining"]}
    assert (_ANTHROPIC_BYOK, "secret_not_provided") in remaining
    assert ("provider_key:aaaaaaaa-0000-0000-0000-000000000003", "needs_settings") in remaining
    # The key's own allowed model, as the application sends it.
    assert result["test"]["model"] == "openai/gpt-4.1-mini"
    assert result["test"]["provider"] == "openai"
    keys = client.get(f"{API_ROOT}/organizations/me/provider-keys", headers=_MASTER).json()
    listed = keys["data"] if isinstance(keys, dict) else keys
    assert [(key["provider"], key["name"]) for key in listed] == [("openai", "Production OpenAI Key")]


def test_a_provider_key_keeps_the_models_it_was_limited_to(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str, db_session: Session
) -> None:
    plan = _plan(client, workspace_id, MANAGEMENT_TOKEN)
    applied = _apply(
        client,
        {
            "plan_id": plan["plan_id"],
            "selected_item_ids": [_OPENAI_BYOK],
            "provider_key_secrets": {_OPENAI_BYOK: "sk-proj-test-1234"},
            "acknowledged_restrictions": [_OPENAI_BYOK],
        },
    )
    assert applied.status_code == status.HTTP_200_OK, applied.text
    offered = set(db_session.execute(select(col(OrgProviderKeyModel.model))).scalars())
    assert offered == {"gpt-4.1-mini", "gpt-4o"}, "openai/gpt-4o:nitro is gpt-4o; nothing else is offered"


def test_a_provider_key_that_fails_its_connection_test_is_not_stored(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str, db_session: Session
) -> None:
    plan = _plan(client, workspace_id, MANAGEMENT_TOKEN)
    applied = _apply(
        client,
        {
            "plan_id": plan["plan_id"],
            "selected_item_ids": [_OPENAI_BYOK, _ANTHROPIC_BYOK],
            "provider_key_secrets": {_OPENAI_BYOK: "sk-refused-1234", _ANTHROPIC_BYOK: "sk-ant-test-1234"},
            "acknowledged_restrictions": [_OPENAI_BYOK, _ANTHROPIC_BYOK],
        },
    )
    assert applied.status_code == status.HTTP_200_OK, applied.text
    result = applied.json()
    by_item = {entry["item_id"]: entry for entry in result["results"]}
    assert by_item[_OPENAI_BYOK]["outcome"] == "failed"
    assert "Incorrect API key" in by_item[_OPENAI_BYOK]["message"]
    assert "sk-refused-1234" not in applied.text
    assert by_item[_ANTHROPIC_BYOK]["outcome"] == "created"
    assert (_OPENAI_BYOK, "failed") in {(entry["item_id"], entry["reason"]) for entry in result["remaining"]}
    assert result["status"] == "partially_applied"
    stored = db_session.execute(select(col(OrgProviderKey.provider), col(OrgProviderKey.name))).all()
    assert stored == [("anthropic", "anthropic sk-...7c21")]


def test_a_provider_key_name_another_key_holds_is_stored_under_the_next_free_name(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str
) -> None:
    held = client.post(
        f"{API_ROOT}/organizations/me/provider-keys",
        json={"provider": "openai", "name": "Production OpenAI Key", "api_key": "sk-other-1234"},
        headers=_MASTER,
    )
    assert held.status_code in {status.HTTP_200_OK, status.HTTP_201_CREATED}, held.text
    plan = _plan(client, workspace_id, MANAGEMENT_TOKEN)
    applied = _apply(
        client,
        {
            "plan_id": plan["plan_id"],
            "selected_item_ids": [_OPENAI_BYOK],
            "provider_key_secrets": {_OPENAI_BYOK: "sk-proj-test-1234"},
            "acknowledged_restrictions": [_OPENAI_BYOK],
        },
    )
    assert applied.status_code == status.HTTP_200_OK, applied.text
    [entry] = applied.json()["results"]
    assert entry["outcome"] == "created"
    keys = client.get(f"{API_ROOT}/organizations/me/provider-keys", headers=_MASTER).json()
    listed = keys["data"] if isinstance(keys, dict) else keys
    assert sorted(key["name"] for key in listed) == ["Production OpenAI Key", "Production OpenAI Key 2"]


def test_a_failed_apply_creates_no_key_and_can_be_applied_again(
    client: TestClient,
    openrouter: FakeOpenRouter,
    workspace_id: str,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _plan(client, workspace_id, MANAGEMENT_TOKEN)
    prod = f"key:{_REGULAR_SHA}"
    body = {
        "plan_id": plan["plan_id"],
        "selected_item_ids": [prod, f"budget:{_REGULAR_SHA}", _OPENAI_BYOK],
        "provider_key_secrets": {_OPENAI_BYOK: "sk-proj-test-1234"},
        "acknowledged_restrictions": [_OPENAI_BYOK],
    }
    original = AccountImportRunRepository.finish

    async def _database_down(*args: object, **kwargs: object) -> None:
        raise OperationalError("UPDATE", {}, Exception("connection lost"))

    # The last write of an apply fails, after every key and budget was staged.
    monkeypatch.setattr(AccountImportRunRepository, "finish", _database_down)
    with pytest.raises(OperationalError):
        _apply(client, body)
    db_session.expire_all()
    assert _imported_keys(db_session) == []
    assert db_session.execute(select(Budget).where(Budget.name.like("% (imported)"))).scalars().all() == []
    run = db_session.get(AccountImportRun, uuid.UUID(plan["plan_id"]))
    assert run is not None and run.status == "failed"

    monkeypatch.setattr(AccountImportRunRepository, "finish", original)
    again = _apply(client, body)
    assert again.status_code == status.HTTP_200_OK, again.text
    result = again.json()
    assert [created["item_id"] for created in result["created_keys"]] == [prod]
    outcomes = {entry["item_id"]: entry["outcome"] for entry in result["results"]}
    assert outcomes[_OPENAI_BYOK] == "already_imported", "the provider key stored the first time is not stored twice"
    assert len(db_session.execute(select(OrgProviderKey)).scalars().all()) == 1


def test_a_stored_provider_key_stays_recorded_when_its_plan_is_purged(
    client: TestClient,
    openrouter: FakeOpenRouter,
    workspace_id: str,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _plan(client, workspace_id, MANAGEMENT_TOKEN)
    database_down = OperationalError("UPDATE", {}, Exception("connection lost"))
    monkeypatch.setattr(AccountImportRunRepository, "finish", AsyncMock(side_effect=database_down))
    with pytest.raises(OperationalError):
        _apply(
            client,
            {
                "plan_id": plan["plan_id"],
                "selected_item_ids": [f"key:{_REGULAR_SHA}", _OPENAI_BYOK],
                "provider_key_secrets": {_OPENAI_BYOK: "sk-proj-test-1234"},
                "acknowledged_restrictions": [_OPENAI_BYOK],
            },
        )
    monkeypatch.undo()
    # The failed run expires; the next plan purges it, as deleting its workspace would.
    db_session.execute(update(AccountImportRun).values(expires_at=datetime.now(UTC) - timedelta(minutes=1)))
    db_session.commit()
    again = _plan(client, workspace_id, MANAGEMENT_TOKEN)
    db_session.expire_all()
    assert db_session.get(AccountImportRun, uuid.UUID(plan["plan_id"])) is None
    [item] = db_session.execute(select(AccountImportItem)).scalars().all()
    assert (item.source_kind, item.run_id) == ("provider_key", None)
    recorded = next(row for row in again["items"] if row["id"] == _OPENAI_BYOK)
    assert (recorded["already_imported"], recorded["existing_target_id"]) == (True, item.target_id)


def test_every_write_goes_to_the_plans_organization(
    client: TestClient,
    openrouter: FakeOpenRouter,
    workspace_id: str,
    db_session: Session,
    signed_in_member: Callable[..., TenancyUser],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    admin = signed_in_member(email="admin@example.com", role="admin")
    home = admin.active_organization_id
    other = Organization(name="Elsewhere", slug=f"elsewhere-{uuid.uuid4().hex[:8]}")
    db_session.add(other)
    db_session.flush()
    db_session.add(OrganizationMember(organization_id=other.id, user_id=admin.id, role="admin", status="active"))
    db_session.commit()
    # As the admin's session, not the deployment's key.
    planned = client.post(f"{_IMPORTS}/plan", json={"token": REGULAR_TOKEN, "workspace_id": workspace_id})
    assert planned.status_code == status.HTTP_200_OK, planned.text
    plan = planned.json()
    add_checked_key = OrgProviderModelService.add_checked_key

    async def _switch_then_store(self: OrgProviderModelService, *, user: TenancyUser, **kwargs: Any) -> Any:
        # The admin switches organization while the apply runs.
        user.active_organization_id = other.id
        return await add_checked_key(self, user=user, **kwargs)

    monkeypatch.setattr(OrgProviderModelService, "add_checked_key", _switch_then_store)
    applied = client.post(
        f"{_IMPORTS}/apply",
        json={
            "plan_id": plan["plan_id"],
            "selected_item_ids": _selected(plan),
            "fallback": {"enabled": True, "key_source": "pasted", "api_key": REGULAR_TOKEN},
        },
    )
    assert applied.status_code == status.HTTP_200_OK, applied.text
    assert applied.json()["fallback"]["outcome"] == "created"
    owners = db_session.execute(select(col(OrgProviderKey.organization_id))).scalars().all()
    assert owners == [home]


def test_a_budget_left_behind_is_imported_later_onto_its_key(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str, db_session: Session
) -> None:
    first = _plan(client, workspace_id)
    key_item = f"key:{_REGULAR_SHA}"
    applied = _apply(client, {"plan_id": first["plan_id"], "selected_item_ids": [key_item]})
    assert applied.status_code == status.HTTP_200_OK, applied.text
    [created] = applied.json()["created_keys"]
    assert created["budget_id"] is None

    second = _plan(client, workspace_id)
    budget = next(item for item in second["items"] if item["id"] == f"budget:{_REGULAR_SHA}")
    later = _apply(client, {"plan_id": second["plan_id"], "selected_item_ids": [budget["id"]]})
    assert later.status_code == status.HTTP_200_OK, later.text
    [entry] = later.json()["results"]
    assert entry["outcome"] == "created"
    ceiling = db_session.execute(
        select(ScopedBudget).where(
            ScopedBudget.scope_type == SCOPE_API_TOKEN, ScopedBudget.scope_id == created["key_id"]
        )
    ).scalar_one()
    assert ceiling.budget_id == entry["target_id"]

    third = _plan(client, workspace_id)
    imported = next(item for item in third["items"] if item["id"] == budget["id"])
    assert (imported["already_imported"], imported["selectable"]) == (True, False)


def test_a_key_that_expired_after_the_plan_is_skipped(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str, db_session: Session
) -> None:
    plan = _plan(client, workspace_id, MANAGEMENT_TOKEN)
    stored = db_session.get(AccountImportRun, uuid.UUID(plan["plan_id"]))
    assert stored is not None
    eval_runner = next(item for item in plan["items"] if item["title"] == "eval-runner" and item["kind"] == "key")
    expired_plan = dict(stored.plan or {})
    past = "2020-01-01T00:00:00Z"
    expired_plan["items"] = [
        {**item, "key": {**item["key"], "expires_at": past}} if item["id"] == eval_runner["id"] else item
        for item in expired_plan["items"]
    ]
    db_session.execute(update(AccountImportRun).where(AccountImportRun.id == stored.id).values(plan=expired_plan))
    db_session.commit()
    applied = _apply(client, {"plan_id": plan["plan_id"], "selected_item_ids": [eval_runner["id"]]})
    assert applied.status_code == status.HTTP_200_OK, applied.text
    result = applied.json()
    assert result["created_keys"] == []
    [entry] = result["results"]
    assert entry["outcome"] == "skipped"
    assert entry["message"] == "This key expired at OpenRouter, so it was not imported."
    assert _imported_keys(db_session) == []


@pytest.mark.parametrize(
    ("selection", "secrets"),
    [
        (["budget:{sha}"], {}),
        (["key:unknown"], {}),
        (["setting:credits"], {}),
        (["key:{sha}"], {"key:{sha}": "sk-1234567890"}),
    ],
)
def test_an_invalid_selection_is_refused(
    client: TestClient,
    openrouter: FakeOpenRouter,
    workspace_id: str,
    selection: list[str],
    secrets: dict[str, str],
) -> None:
    plan = _plan(client, workspace_id)
    refused = _apply(
        client,
        {
            "plan_id": plan["plan_id"],
            "selected_item_ids": [entry.format(sha=_REGULAR_SHA) for entry in selection],
            "provider_key_secrets": {key.format(sha=_REGULAR_SHA): value for key, value in secrets.items()},
        },
    )
    assert refused.status_code == status.HTTP_400_BAD_REQUEST, refused.text
    assert refused.json()["code"] == "import_selection_invalid"


def test_an_expired_plan_is_not_found(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str, db_session: Session
) -> None:
    plan = _plan(client, workspace_id)
    db_session.execute(
        update(AccountImportRun)
        .where(AccountImportRun.id == uuid.UUID(plan["plan_id"]))
        .values(expires_at=datetime.now(UTC) - timedelta(minutes=1))
    )
    db_session.commit()
    refused = _apply(client, {"plan_id": plan["plan_id"], "selected_item_ids": _selected(plan)})
    assert refused.status_code == status.HTTP_404_NOT_FOUND
    assert refused.json()["code"] == "import_plan_not_found"


def test_another_organizations_plan_is_not_found(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str, db_session: Session
) -> None:
    plan = _plan(client, workspace_id)
    other = Organization(name="Elsewhere", slug=f"elsewhere-{uuid.uuid4().hex[:8]}")
    db_session.add(other)
    db_session.flush()
    db_session.execute(
        update(AccountImportRun)
        .where(AccountImportRun.id == uuid.UUID(plan["plan_id"]))
        .values(organization_id=other.id)
    )
    db_session.commit()
    refused = _apply(client, {"plan_id": plan["plan_id"], "selected_item_ids": []})
    assert refused.status_code == status.HTTP_404_NOT_FOUND
    assert refused.json()["code"] == "import_plan_not_found"


@pytest.mark.parametrize("route", ["plan", "key-check", "apply"])
def test_a_member_who_does_not_manage_the_organization_is_refused(
    client: TestClient,
    openrouter: FakeOpenRouter,
    workspace_id: str,
    signed_in_member: Callable[..., TenancyUser],
    route: str,
) -> None:
    signed_in_member(email="member@example.com", role="member")
    body = {"token": REGULAR_TOKEN, "workspace_id": workspace_id, "plan_id": str(uuid.uuid4())}
    fields = {"plan": ("token", "workspace_id"), "key-check": ("token",), "apply": ("plan_id",)}[route]
    refused = client.post(f"{_IMPORTS}/{route}", json={field: body[field] for field in fields})
    assert refused.status_code == status.HTTP_403_FORBIDDEN, refused.text
    assert openrouter.requests == [], "nothing is read for a caller who may not import"


def test_an_admin_demoted_after_planning_cannot_apply(
    client: TestClient,
    openrouter: FakeOpenRouter,
    workspace_id: str,
    db_session: Session,
    signed_in_member: Callable[..., TenancyUser],
) -> None:
    admin = signed_in_member(email="admin@example.com", role="admin")
    planned = client.post(f"{_IMPORTS}/plan", json={"token": REGULAR_TOKEN, "workspace_id": workspace_id})
    assert planned.status_code == status.HTTP_200_OK, planned.text
    db_session.execute(
        update(OrganizationMember).where(col(OrganizationMember.user_id) == admin.id).values(role="member")
    )
    db_session.commit()
    plan = planned.json()
    refused = client.post(f"{_IMPORTS}/apply", json={"plan_id": plan["plan_id"], "selected_item_ids": _selected(plan)})
    assert refused.status_code == status.HTTP_403_FORBIDDEN, refused.text
    assert _imported_keys(db_session) == []


def test_an_unauthenticated_caller_is_refused(client: TestClient, workspace_id: str) -> None:
    refused = client.post(f"{_IMPORTS}/plan", json={"token": REGULAR_TOKEN, "workspace_id": workspace_id})
    assert refused.status_code == status.HTTP_401_UNAUTHORIZED


def test_a_workspace_outside_the_organization_is_not_found(client: TestClient, openrouter: FakeOpenRouter) -> None:
    refused = client.post(
        f"{_IMPORTS}/plan", json={"token": REGULAR_TOKEN, "workspace_id": str(uuid.uuid4())}, headers=_MASTER
    )
    assert refused.status_code == status.HTTP_404_NOT_FOUND


@pytest.mark.parametrize(
    ("answer", "status_code", "code"),
    [
        (httpx.Response(401, json={}), status.HTTP_400_BAD_REQUEST, "import_source_key_rejected"),
        (
            httpx.Response(429, headers={"Retry-After": "0"}, json={}),
            status.HTTP_429_TOO_MANY_REQUESTS,
            "import_source_rate_limited",
        ),
        (httpx.Response(500, text="upstream detail"), status.HTTP_502_BAD_GATEWAY, None),
    ],
)
def test_openrouter_failures_map_to_statuses(
    client: TestClient,
    openrouter: FakeOpenRouter,
    workspace_id: str,
    answer: httpx.Response,
    status_code: int,
    code: str | None,
) -> None:
    openrouter.queue(
        "/key", *[httpx.Response(answer.status_code, headers=answer.headers, content=answer.content) for _ in range(5)]
    )
    refused = client.post(
        f"{_IMPORTS}/plan", json={"token": REGULAR_TOKEN, "workspace_id": workspace_id}, headers=_MASTER
    )
    assert refused.status_code == status_code, refused.text
    assert refused.json().get("code") == code
    assert "upstream detail" not in refused.text


@pytest.mark.parametrize("route", ["plan", "key-check", "apply"])
def test_a_key_no_header_can_carry_is_refused_before_anything_is_sent(
    client: TestClient,
    openrouter: FakeOpenRouter,
    workspace_id: str,
    caplog: pytest.LogCaptureFixture,
    route: str,
) -> None:
    caplog.set_level(logging.DEBUG)
    token = "sk-or-v1-clé-secrète-1234"
    fallback = {"enabled": True, "key_source": "dedicated", "api_key": token}
    body = {"token": token, "workspace_id": workspace_id, "plan_id": str(uuid.uuid4()), "fallback": fallback}
    fields = {"plan": ("token", "workspace_id"), "key-check": ("token",), "apply": ("plan_id", "fallback")}[route]
    refused = client.post(f"{_IMPORTS}/{route}", json={field: body[field] for field in fields}, headers=_MASTER)
    assert refused.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT, refused.text
    assert openrouter.requests == []
    for text in (refused.text, caplog.text):
        assert "secrète" not in text


def test_no_pasted_secret_is_stored_logged_or_echoed(
    client: TestClient,
    openrouter: FakeOpenRouter,
    workspace_id: str,
    db_session: Session,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caplog.set_level(logging.DEBUG)
    openai_secret, refused_secret = "sk-proj-secret-openai-1234", "sk-ant-secret-anthropic-5678"
    secrets = (REGULAR_TOKEN, MANAGEMENT_TOKEN, DEDICATED_TOKEN, openai_secret, refused_secret)
    listed = model_discovery_service.test_provider_credentials

    async def _anthropic_echoes_the_key(impl_name: str, **kwargs: Any) -> ProviderDiscovery:
        if impl_name != "anthropic":
            return ProviderDiscovery(
                provider=impl_name,
                models=[Model(id=m, object="model", created=0, owned_by=impl_name) for m in _LISTED[impl_name]],
                error=None,
            )
        # The real check, so its redaction runs, over a provider whose refusal quotes the key back.
        return await listed(impl_name, **kwargs)

    async def _refusal_quoting_the_key(*, api_key: str, **_: Any) -> None:
        raise RuntimeError(f"Invalid x-api-key: {api_key}")

    monkeypatch.setattr(
        "gateway.services.providers._org_provider_model_service.test_provider_credentials", _anthropic_echoes_the_key
    )
    monkeypatch.setattr(model_discovery_service, "alist_models", _refusal_quoting_the_key)
    responses = [client.post(f"{_IMPORTS}/plan", json={"token": "short"}, headers=_MASTER).text]
    regular = client.post(
        f"{_IMPORTS}/plan", json={"token": REGULAR_TOKEN, "workspace_id": workspace_id}, headers=_MASTER
    )
    responses.append(regular.text)
    applied = _apply(
        client,
        {
            "plan_id": regular.json()["plan_id"],
            "selected_item_ids": _selected(regular.json()),
            "fallback": {"enabled": True, "key_source": "pasted", "api_key": REGULAR_TOKEN},
        },
    )
    responses.append(applied.text)
    management = client.post(
        f"{_IMPORTS}/plan", json={"token": MANAGEMENT_TOKEN, "workspace_id": workspace_id}, headers=_MASTER
    )
    responses.append(management.text)
    with_secrets = _apply(
        client,
        {
            "plan_id": management.json()["plan_id"],
            "selected_item_ids": [_OPENAI_BYOK, _ANTHROPIC_BYOK],
            "provider_key_secrets": {_OPENAI_BYOK: openai_secret, _ANTHROPIC_BYOK: refused_secret},
            "acknowledged_restrictions": [_OPENAI_BYOK, _ANTHROPIC_BYOK],
            "fallback": {"enabled": True, "key_source": "dedicated", "api_key": DEDICATED_TOKEN},
        },
    )
    responses.append(with_secrets.text)
    failed = next(entry for entry in with_secrets.json()["results"] if entry["item_id"] == _ANTHROPIC_BYOK)
    assert failed["outcome"] == "failed" and failed["message"].startswith("The connection test failed")

    stored = [
        repr(run.plan) + " ".join(map(str, vars(run).values()))
        for run in db_session.execute(select(AccountImportRun)).scalars()
    ]
    stored += [
        " ".join(map(str, vars(item).values())) for item in db_session.execute(select(AccountImportItem)).scalars()
    ]
    stored += [repr(key.metadata_) for key in db_session.execute(select(APIKey)).scalars()]
    for secret in secrets:
        for text in [caplog.text, *responses, *stored]:
            assert secret not in text


def test_switched_off_the_routes_and_the_surface_are_gone(test_config: GatewayConfig) -> None:
    config = test_config.model_copy(update={"account_import_enabled": False})
    for client in build_test_client(config):
        assert "account_import" not in client.get(f"{API_ROOT}/bootstrap").json()["surfaces"]
        refused = client.post(f"{_IMPORTS}/plan", json={"token": REGULAR_TOKEN}, headers=_MASTER)
        assert refused.status_code == status.HTTP_404_NOT_FOUND


def test_the_plan_says_what_the_organization_reaches_before_the_import(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str
) -> None:
    fresh = _plan(client, workspace_id)
    assert fresh["fallback"]["connected_providers"] == []
    assert fresh["reachable_now"] is None
    assert fresh["pricing_required"] is False
    held = client.post(
        f"{API_ROOT}/organizations/me/provider-keys",
        json={"provider": "openai", "name": "Our OpenAI key", "api_key": "sk-ours-1234"},
        headers=_MASTER,
    )
    assert held.status_code in {status.HTTP_200_OK, status.HTTP_201_CREATED}, held.text
    plan = _plan(client, workspace_id)
    assert plan["fallback"]["connected_providers"] == ["openai"], "read from the organization's keys at once"
    # The model is read from the routing index, which an apply rebuilds; its test call takes the key already held.
    applied = _apply(client, {"plan_id": plan["plan_id"], "selected_item_ids": _selected(plan)})
    assert applied.status_code == status.HTTP_200_OK, applied.text
    test = applied.json()["test"]
    assert (test["model"], test["provider"], test["pricing_required"]) == ("openai/gpt-4o-mini", "openai", False)
    again = _plan(client, workspace_id, MANAGEMENT_TOKEN)
    reachable = again["reachable_now"]
    assert (reachable["model"], reachable["provider"]) == ("openai/gpt-4o-mini", "openai")
    assert isinstance(reachable["priced"], bool)


def test_a_provider_key_switched_off_in_the_destination_workspace_reaches_nothing_there(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str
) -> None:
    other = client.post(f"{API_ROOT}/workspaces", json={"name": "Still on"}, headers=_MASTER)
    assert other.status_code in {status.HTTP_200_OK, status.HTTP_201_CREATED}, other.text
    # OpenRouter, because the suite's configuration serves OpenAI to every workspace whatever its keys say.
    held = client.post(
        f"{API_ROOT}/organizations/me/provider-keys",
        json={"provider": "openrouter", "name": "Our OpenRouter key", "api_key": "sk-or-v1-ours-1234"},
        headers=_MASTER,
    )
    assert held.status_code in {status.HTTP_200_OK, status.HTTP_201_CREATED}, held.text
    off = client.patch(
        f"{API_ROOT}/workspaces/{workspace_id}/provider-keys/{held.json()['id']}",
        json={"disabled": True},
        headers=_MASTER,
    )
    assert off.status_code == status.HTTP_200_OK, off.text

    plan = _plan(client, workspace_id)
    # An apply rebuilds the routing index the model is read from.
    applied = _apply(client, {"plan_id": plan["plan_id"], "selected_item_ids": _selected(plan)})
    assert applied.status_code == status.HTTP_200_OK, applied.text
    assert (applied.json()["test"]["model"], applied.json()["test"]["provider"]) == (None, None)
    assert _plan(client, workspace_id, MANAGEMENT_TOKEN)["reachable_now"] is None
    elsewhere = _plan(client, str(other.json()["id"]), MANAGEMENT_TOKEN)["reachable_now"]
    assert (elsewhere["model"], elsewhere["provider"]) == ("openai/gpt-4o-mini", "openrouter")


def test_a_restricted_provider_key_is_stored_only_once_its_wider_reach_is_acknowledged(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str
) -> None:
    plan = _plan(client, workspace_id, MANAGEMENT_TOKEN)
    body: dict[str, Any] = {
        "plan_id": plan["plan_id"],
        "selected_item_ids": [_OPENAI_BYOK],
        "provider_key_secrets": {_OPENAI_BYOK: "sk-proj-test-1234"},
    }
    refused = _apply(client, body)
    assert refused.status_code == status.HTTP_400_BAD_REQUEST, refused.text
    assert refused.json()["code"] == "import_selection_invalid"
    assert "every workspace" in refused.json()["detail"]
    not_a_provider_key = _apply(client, {**body, "acknowledged_restrictions": [_OPENAI_BYOK, "setting:presets"]})
    assert not_a_provider_key.status_code == status.HTTP_400_BAD_REQUEST, not_a_provider_key.text
    keys = client.get(f"{API_ROOT}/organizations/me/provider-keys", headers=_MASTER).json()
    assert (keys["data"] if isinstance(keys, dict) else keys) == []

    applied = _apply(client, {**body, "acknowledged_restrictions": [_OPENAI_BYOK]})
    assert applied.status_code == status.HTTP_200_OK, applied.text
    assert [entry["outcome"] for entry in applied.json()["results"]] == ["created"]


def test_provider_keys_past_the_time_budget_are_not_stored(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("gateway.services.account_import._service.PROVIDER_KEY_BUDGET_SECONDS", 0.0)
    plan = _plan(client, workspace_id, MANAGEMENT_TOKEN)
    applied = _apply(
        client,
        {
            "plan_id": plan["plan_id"],
            "selected_item_ids": [_OPENAI_BYOK],
            "provider_key_secrets": {_OPENAI_BYOK: "sk-proj-test-1234"},
            "acknowledged_restrictions": [_OPENAI_BYOK],
        },
    )
    assert applied.status_code == status.HTTP_200_OK, applied.text
    [entry] = applied.json()["results"]
    assert entry["outcome"] == "failed"
    assert entry["message"].startswith("Otari ran out of time testing this key.")
    keys = client.get(f"{API_ROOT}/organizations/me/provider-keys", headers=_MASTER).json()
    assert (keys["data"] if isinstance(keys, dict) else keys) == []


def test_expired_plans_of_every_organization_are_purged(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str, db_session: Session
) -> None:
    stale = _plan(client, workspace_id)
    other = Organization(name="Elsewhere", slug=f"elsewhere-{uuid.uuid4().hex[:8]}")
    db_session.add(other)
    db_session.flush()
    db_session.execute(
        update(AccountImportRun)
        .where(AccountImportRun.id == uuid.UUID(stale["plan_id"]))
        .values(organization_id=other.id, status="failed", expires_at=datetime.now(UTC) - timedelta(minutes=1))
    )
    db_session.commit()
    _plan(client, workspace_id)
    db_session.expire_all()
    assert db_session.get(AccountImportRun, uuid.UUID(stale["plan_id"])) is None


def test_an_organization_keeps_only_its_newest_open_plans(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str, db_session: Session
) -> None:
    plans = [_plan(client, workspace_id)["plan_id"] for _ in range(MAX_OPEN_PLANS + 2)]
    db_session.expire_all()
    kept = {str(run_id) for run_id in db_session.execute(select(col(AccountImportRun.id))).scalars()}
    assert kept == set(plans[-MAX_OPEN_PLANS:])


def test_a_pasted_key_revoked_since_the_plan_is_not_stored_as_the_fallback(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str
) -> None:
    plan = _plan(client, workspace_id)
    openrouter.queue("/key", httpx.Response(401, json={"error": {"code": 401, "message": "User not found"}}))
    body: dict[str, Any] = {
        "plan_id": plan["plan_id"],
        "selected_item_ids": _selected(plan),
        "fallback": {"enabled": True, "key_source": "pasted", "api_key": REGULAR_TOKEN},
    }
    refused = _apply(client, body)
    assert refused.status_code == status.HTTP_400_BAD_REQUEST, refused.text
    assert refused.json()["code"] == "import_fallback_key_invalid"
    assert "no longer accepts" in refused.json()["detail"]
    keys = client.get(f"{API_ROOT}/organizations/me/provider-keys", headers=_MASTER).json()
    assert (keys["data"] if isinstance(keys, dict) else keys) == []

    applied = _apply(client, {**body, "fallback": {"enabled": False}})
    assert applied.status_code == status.HTTP_200_OK, applied.text


def test_an_archived_key_holding_the_fallbacks_name_does_not_stand_in_for_it(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str
) -> None:
    held = client.post(
        f"{API_ROOT}/organizations/me/provider-keys",
        json={"provider": "openrouter", "name": "OpenRouter (imported)", "api_key": "sk-or-v1-old-1234"},
        headers=_MASTER,
    )
    assert held.status_code in {status.HTTP_200_OK, status.HTTP_201_CREATED}, held.text
    archived = client.post(f"{API_ROOT}/organizations/me/provider-keys/{held.json()['id']}/archive", headers=_MASTER)
    assert archived.status_code == status.HTTP_200_OK, archived.text
    plan = _plan(client, workspace_id)
    applied = _apply(
        client,
        {
            "plan_id": plan["plan_id"],
            "selected_item_ids": _selected(plan),
            "fallback": {"enabled": True, "key_source": "pasted", "api_key": REGULAR_TOKEN},
        },
    )
    assert applied.status_code == status.HTTP_200_OK, applied.text
    assert applied.json()["fallback"]["outcome"] == "created"
    keys = client.get(f"{API_ROOT}/organizations/me/provider-keys", headers=_MASTER).json()
    listed = keys["data"] if isinstance(keys, dict) else keys
    assert [(key["provider"], key["name"]) for key in listed] == [("openrouter", "OpenRouter (imported) 2")]


def test_a_provider_key_a_concurrent_import_stored_first_is_not_stored_twice(
    client: TestClient,
    openrouter: FakeOpenRouter,
    workspace_id: str,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = {
        "selected_item_ids": [_OPENAI_BYOK],
        "provider_key_secrets": {_OPENAI_BYOK: "sk-proj-test-1234"},
        "acknowledged_restrictions": [_OPENAI_BYOK],
    }
    first_plan = _plan(client, workspace_id, MANAGEMENT_TOKEN)
    second_plan = _plan(client, workspace_id, MANAGEMENT_TOKEN)
    first = _apply(client, {"plan_id": first_plan["plan_id"], **body})
    assert first.status_code == status.HTTP_200_OK, first.text
    [winner] = first.json()["results"]

    # The second apply checked the ledger before the first recorded its key: the race the ledger then decides.
    original = AccountImportItemRepository.imported_targets
    missed: list[bool] = []

    async def _checked_too_early(
        self: AccountImportItemRepository, *args: Any, **kwargs: Any
    ) -> dict[tuple[str, str], str]:
        if not missed:
            missed.append(True)
            return {}
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(AccountImportItemRepository, "imported_targets", _checked_too_early)
    second = _apply(client, {"plan_id": second_plan["plan_id"], **body})
    assert second.status_code == status.HTTP_200_OK, second.text
    [entry] = second.json()["results"]
    assert (entry["outcome"], entry["target_id"]) == ("already_imported", winner["target_id"])
    db_session.expire_all()
    stored = db_session.execute(select(col(OrgProviderKey.id))).scalars().all()
    assert [str(key_id) for key_id in stored] == [winner["target_id"]]


def test_a_provider_key_whose_record_cannot_be_written_is_removed_so_a_retry_stores_it_once(
    client: TestClient,
    openrouter: FakeOpenRouter,
    workspace_id: str,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = {
        "selected_item_ids": [_OPENAI_BYOK],
        "provider_key_secrets": {_OPENAI_BYOK: "sk-proj-test-1234"},
        "acknowledged_restrictions": [_OPENAI_BYOK],
    }
    original = AccountImportItemRepository.record
    failures = [OperationalError("INSERT", {}, Exception("connection lost"))]

    async def _first_record_fails(self: AccountImportItemRepository, **kwargs: Any) -> None:
        if failures:
            raise failures.pop()
        await original(self, **kwargs)

    monkeypatch.setattr(AccountImportItemRepository, "record", _first_record_fails)
    failed = _apply(client, {"plan_id": _plan(client, workspace_id, MANAGEMENT_TOKEN)["plan_id"], **body})
    assert failed.status_code == status.HTTP_200_OK, failed.text
    [entry] = failed.json()["results"]
    assert entry["outcome"] == "failed"
    db_session.expire_all()
    assert db_session.execute(select(OrgProviderKey)).scalars().all() == []

    retried = _apply(client, {"plan_id": _plan(client, workspace_id, MANAGEMENT_TOKEN)["plan_id"], **body})
    assert retried.status_code == status.HTTP_200_OK, retried.text
    [entry] = retried.json()["results"]
    assert entry["outcome"] == "created"
    db_session.expire_all()
    stored = db_session.execute(select(col(OrgProviderKey.id))).scalars().all()
    assert [str(key_id) for key_id in stored] == [entry["target_id"]]


def test_a_provider_key_limited_to_models_serves_nothing_until_they_are_offered(
    client: TestClient,
    openrouter: FakeOpenRouter,
    workspace_id: str,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = OrgProviderKeyService.restore_key_for_user
    archived_while_offering: list[bool] = []

    async def _restoring(self: OrgProviderKeyService, *, key_id: uuid.UUID, **kwargs: Any) -> Any:
        # Its models are offered by now, and until this restore it serves nothing.
        db_session.expire_all()
        key = db_session.get(OrgProviderKey, key_id)
        offered = db_session.execute(
            select(OrgProviderKeyModel).where(col(OrgProviderKeyModel.org_provider_key_id) == key_id)
        )
        archived_while_offering.append(key is not None and key.archived_at is not None and bool(offered.all()))
        return await original(self, key_id=key_id, **kwargs)

    monkeypatch.setattr(OrgProviderKeyService, "restore_key_for_user", _restoring)
    plan = _plan(client, workspace_id, MANAGEMENT_TOKEN)
    applied = _apply(
        client,
        {
            "plan_id": plan["plan_id"],
            "selected_item_ids": [_OPENAI_BYOK],
            "provider_key_secrets": {_OPENAI_BYOK: "sk-proj-test-1234"},
            "acknowledged_restrictions": [_OPENAI_BYOK],
        },
    )
    assert applied.status_code == status.HTTP_200_OK, applied.text
    assert archived_while_offering == [True]
    db_session.expire_all()
    [key] = db_session.execute(select(OrgProviderKey)).scalars().all()
    assert key.archived_at is None, "restored once its models are offered"


def test_a_provider_key_whose_overlay_reload_fails_once_live_is_recorded_as_created(
    client: TestClient,
    openrouter: FakeOpenRouter,
    workspace_id: str,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_restore = OrgProviderKeyService.restore_key_for_user
    original_reload = org_provider_key_service.refresh_org_provider_cache

    async def _reload_fails(db: Any) -> None:
        # A failed statement, which also leaves the session's transaction aborted.
        await db.execute(sql_text("SELECT * FROM no_such_table"))

    async def _restore_then_reload_fails(self: OrgProviderKeyService, **kwargs: Any) -> Any:
        monkeypatch.setattr(org_provider_key_service, "refresh_org_provider_cache", _reload_fails)
        try:
            return await original_restore(self, **kwargs)
        finally:
            monkeypatch.setattr(org_provider_key_service, "refresh_org_provider_cache", original_reload)

    monkeypatch.setattr(OrgProviderKeyService, "restore_key_for_user", _restore_then_reload_fails)
    plan = _plan(client, workspace_id, MANAGEMENT_TOKEN)
    applied = _apply(
        client,
        {
            "plan_id": plan["plan_id"],
            "selected_item_ids": [_OPENAI_BYOK],
            "provider_key_secrets": {_OPENAI_BYOK: "sk-proj-test-1234"},
            "acknowledged_restrictions": [_OPENAI_BYOK],
        },
    )
    assert applied.status_code == status.HTTP_200_OK, applied.text
    [entry] = applied.json()["results"]
    db_session.expire_all()
    [key] = db_session.execute(select(OrgProviderKey)).scalars().all()
    assert key.archived_at is None, "the restore committed before the reload failed"
    assert (entry["outcome"], entry["target_id"]) == ("created", str(key.id))

    monkeypatch.setattr(OrgProviderKeyService, "restore_key_for_user", original_restore)
    again = _plan(client, workspace_id, MANAGEMENT_TOKEN)
    recorded = next(item for item in again["items"] if item["id"] == _OPENAI_BYOK)
    assert recorded["already_imported"] is True, "recorded, so the next import does not store it twice"


def test_a_failed_test_call_lookup_after_the_commit_still_answers(
    client: TestClient,
    openrouter: FakeOpenRouter,
    workspace_id: str,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _plan(client, workspace_id)
    key_only = _apply(client, {"plan_id": first["plan_id"], "selected_item_ids": [f"key:{_REGULAR_SHA}"]})
    assert key_only.status_code == status.HTTP_200_OK, key_only.text

    async def _database_down(*args: object, **kwargs: object) -> None:
        raise OperationalError("SELECT", {}, Exception("connection lost"))

    # The budget commits onto the earlier key; only finding that key for the test call fails.
    monkeypatch.setattr(ApiKeyService, "summaries_in_workspace", _database_down)
    second = _plan(client, workspace_id)
    later = _apply(client, {"plan_id": second["plan_id"], "selected_item_ids": [f"budget:{_REGULAR_SHA}"]})
    assert later.status_code == status.HTTP_200_OK, later.text
    result = later.json()
    assert [entry["outcome"] for entry in result["results"]] == ["created"]
    assert result["test"]["key_item_id"] is None


def test_a_provider_key_whose_answer_cannot_be_built_is_not_left_serving_unrecorded(
    client: TestClient,
    openrouter: FakeOpenRouter,
    workspace_id: str,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_restore = OrgProviderKeyService.restore_key_for_user
    original_counts = OrgProviderKeyModelRepository.offer_counts_for_keys

    async def _counts_fail(*args: object, **kwargs: object) -> None:
        raise OperationalError("SELECT", {}, Exception("connection lost"))

    async def _restore_then_counts_fail(self: OrgProviderKeyService, **kwargs: Any) -> Any:
        monkeypatch.setattr(OrgProviderKeyModelRepository, "offer_counts_for_keys", _counts_fail)
        try:
            return await original_restore(self, **kwargs)
        finally:
            monkeypatch.setattr(OrgProviderKeyModelRepository, "offer_counts_for_keys", original_counts)

    monkeypatch.setattr(OrgProviderKeyService, "restore_key_for_user", _restore_then_counts_fail)
    plan = _plan(client, workspace_id, MANAGEMENT_TOKEN)
    applied = _apply(
        client,
        {
            "plan_id": plan["plan_id"],
            "selected_item_ids": [_OPENAI_BYOK],
            "provider_key_secrets": {_OPENAI_BYOK: "sk-proj-test-1234"},
            "acknowledged_restrictions": [_OPENAI_BYOK],
        },
    )
    assert applied.status_code == status.HTTP_200_OK, applied.text
    [entry] = applied.json()["results"]
    db_session.expire_all()
    [key] = db_session.execute(select(OrgProviderKey)).scalars().all()
    assert entry["outcome"] == "failed"
    assert key.archived_at is not None, "the restore was undone with the answer it could not build"
    assert db_session.execute(select(AccountImportItem)).scalars().all() == []

    monkeypatch.setattr(OrgProviderKeyModelRepository, "offer_counts_for_keys", _counts_fail)
    with pytest.raises(OperationalError):
        client.post(
            f"{API_ROOT}/organizations/me/provider-keys",
            json={"provider": "anthropic", "name": "Direct", "api_key": "sk-ant-direct-1234"},
            headers=_MASTER,
        )
    db_session.expire_all()
    assert db_session.execute(select(OrgProviderKey).where(col(OrgProviderKey.name) == "Direct")).first() is None


def test_a_provider_key_whose_models_cannot_be_offered_fails_alone(
    client: TestClient,
    openrouter: FakeOpenRouter,
    workspace_id: str,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _offer_fails(self: OrgProviderModelService, **kwargs: object) -> None:
        # Fails inside a block, so the session rolls back and what it loaded, the caller included, expires.
        async with self.uow:
            raise OperationalError("SELECT", {}, Exception("connection lost"))

    monkeypatch.setattr(OrgProviderModelService, "_reprice", _offer_fails)
    plan = _plan(client, workspace_id, MANAGEMENT_TOKEN)
    applied = _apply(
        client,
        {
            "plan_id": plan["plan_id"],
            "selected_item_ids": [_OPENAI_BYOK, f"key:{_REGULAR_SHA}"],
            "provider_key_secrets": {_OPENAI_BYOK: "sk-proj-test-1234"},
            "acknowledged_restrictions": [_OPENAI_BYOK],
        },
    )
    assert applied.status_code == status.HTTP_200_OK, applied.text
    outcomes = {entry["item_id"]: entry["outcome"] for entry in applied.json()["results"]}
    assert outcomes == {_OPENAI_BYOK: "failed", f"key:{_REGULAR_SHA}": "created"}


def test_a_provider_key_whose_lookup_fails_outside_a_block_fails_alone(
    client: TestClient,
    openrouter: FakeOpenRouter,
    workspace_id: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _lookup_fails(self: OrgProviderKeyRepository, **kwargs: object) -> None:
        # Runs before the create's savepoint, so the failed statement leaves the transaction aborted.
        await self.db.execute(sql_text("SELECT * FROM no_such_table"))

    monkeypatch.setattr(OrgProviderKeyRepository, "get_by_org_provider_name", _lookup_fails)
    plan = _plan(client, workspace_id, MANAGEMENT_TOKEN)
    applied = _apply(
        client,
        {
            "plan_id": plan["plan_id"],
            "selected_item_ids": [_OPENAI_BYOK, f"key:{_REGULAR_SHA}"],
            "provider_key_secrets": {_OPENAI_BYOK: "sk-proj-test-1234"},
            "acknowledged_restrictions": [_OPENAI_BYOK],
        },
    )
    assert applied.status_code == status.HTTP_200_OK, applied.text
    outcomes = {entry["item_id"]: entry["outcome"] for entry in applied.json()["results"]}
    assert outcomes == {_OPENAI_BYOK: "failed", f"key:{_REGULAR_SHA}": "created"}


def test_plans_are_trimmed_and_stored_while_the_organization_is_held(
    client: TestClient,
    openrouter: FakeOpenRouter,
    workspace_id: str,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = AccountImportRunRepository.delete_stale_plans
    held: list[bool] = []

    async def _trim(self: AccountImportRunRepository, now: datetime, organization_id: uuid.UUID, **kwargs: Any) -> None:
        # Another transaction asking for the organization now must wait, so a concurrent plan cannot trim too.
        try:
            db_session.execute(
                sql_text("SELECT 1 FROM organization WHERE id = :id FOR NO KEY UPDATE NOWAIT"), {"id": organization_id}
            )
            held.append(False)
        except OperationalError:
            held.append(True)
        finally:
            db_session.rollback()
        await original(self, now, organization_id, **kwargs)

    monkeypatch.setattr(AccountImportRunRepository, "delete_stale_plans", _trim)
    _plan(client, workspace_id)
    assert held == [True]


def test_a_plan_a_newer_one_crowded_out_is_not_found_rather_than_applied(
    client: TestClient,
    openrouter: FakeOpenRouter,
    workspace_id: str,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _plan(client, workspace_id)
    original = AccountImportRunRepository.claim_for_apply

    async def _crowded_out_first(self: AccountImportRunRepository, run_id: uuid.UUID, *args: Any) -> bool:
        # Loaded, then deleted by another admin's newer plans before the claim.
        db_session.execute(sql_text("DELETE FROM account_import_runs WHERE id = :id"), {"id": run_id})
        db_session.commit()
        return await original(self, run_id, *args)

    monkeypatch.setattr(AccountImportRunRepository, "claim_for_apply", _crowded_out_first)
    refused = _apply(client, {"plan_id": plan["plan_id"], "selected_item_ids": _selected(plan)})
    assert refused.status_code == status.HTTP_404_NOT_FOUND, refused.text
    assert refused.json()["code"] == "import_plan_not_found"


def test_a_run_an_apply_never_finished_is_purged_once_long_expired(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str, db_session: Session
) -> None:
    stuck = _plan(client, workspace_id)
    db_session.execute(
        update(AccountImportRun)
        .where(AccountImportRun.id == uuid.UUID(stuck["plan_id"]))
        .values(status="applying", expires_at=datetime.now(UTC) - timedelta(hours=2))
    )
    db_session.commit()
    _plan(client, workspace_id)
    db_session.expire_all()
    assert db_session.get(AccountImportRun, uuid.UUID(stuck["plan_id"])) is None


def test_a_deleted_imported_key_can_be_imported_again(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str, db_session: Session
) -> None:
    first = _plan(client, workspace_id)
    applied = _apply(client, {"plan_id": first["plan_id"], "selected_item_ids": [f"key:{_REGULAR_SHA}"]})
    assert applied.status_code == status.HTTP_200_OK, applied.text
    [created] = applied.json()["created_keys"]
    deleted = client.delete(f"{API_ROOT}/keys/{created['key_id']}", headers=_MASTER)
    assert deleted.status_code == status.HTTP_204_NO_CONTENT, deleted.text

    again = _plan(client, workspace_id)
    key = next(item for item in again["items"] if item["id"] == f"key:{_REGULAR_SHA}")
    assert (key["already_imported"], key["selectable"]) == (False, True)
    reapplied = _apply(client, {"plan_id": again["plan_id"], "selected_item_ids": _selected(again)})
    assert reapplied.status_code == status.HTTP_200_OK, reapplied.text
    assert [entry["outcome"] for entry in reapplied.json()["results"]] == ["created", "created"]


def test_a_dedicated_fallback_label_is_cleaned_and_bounded(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str
) -> None:
    plan = _plan(client, workspace_id)
    hostile = {"data": {"label": "sk-or\n<b>\u202e" + "x" * 5_000, "is_management_key": False}}
    openrouter.queue("/key", httpx.Response(200, json=hostile))
    fallback = {"enabled": True, "key_source": "dedicated", "api_key": DEDICATED_TOKEN}
    applied = _apply(client, {"plan_id": plan["plan_id"], "selected_item_ids": [], "fallback": fallback})
    assert applied.status_code == status.HTTP_200_OK, applied.text
    label = applied.json()["fallback"]["label"]
    assert label.startswith("sk-or <b> x") and len(label) <= 100


def test_a_pasted_key_with_whitespace_around_it_is_read(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str
) -> None:
    plan = _plan(client, workspace_id, f"  {REGULAR_TOKEN}\n")
    assert plan["token"]["kind"] == "regular"


def test_the_test_call_passes_over_a_name_an_alias_claims(
    client: TestClient,
    openrouter: FakeOpenRouter,
    workspace_id: str,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(test_config, "aliases", {**test_config.aliases, "openai/gpt-4o-mini": "anthropic:claude-x"})
    plan = _plan(client, workspace_id)
    fallback = {"enabled": True, "key_source": "pasted", "api_key": REGULAR_TOKEN}
    applied = _apply(client, {"plan_id": plan["plan_id"], "selected_item_ids": _selected(plan), "fallback": fallback})
    assert applied.status_code == status.HTTP_200_OK, applied.text
    test = applied.json()["test"]
    assert test["model"] is not None and test["model"] != "openai/gpt-4o-mini"
    assert test["offering"] is not None and test["offering"].startswith("openrouter:")


def test_the_test_call_passes_over_a_name_the_callers_own_alias_claims(
    client: TestClient,
    openrouter: FakeOpenRouter,
    workspace_id: str,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _plan(client, workspace_id)
    applied = _apply(client, {"plan_id": first["plan_id"], "selected_item_ids": [f"key:{_REGULAR_SHA}"]})
    assert applied.status_code == status.HTTP_200_OK, applied.text
    key = db_session.get(APIKey, applied.json()["created_keys"][0]["key_id"])
    assert key is not None and key.user_id is not None
    claimed = {key.user_id: {"openai/gpt-4o-mini": "anthropic:claude-x"}}
    monkeypatch.setattr(alias_service, "_user_cache", {uuid.UUID(workspace_id): claimed})
    second = _plan(client, workspace_id)
    fallback = {"enabled": True, "key_source": "pasted", "api_key": REGULAR_TOKEN}
    routed = _apply(client, {"plan_id": second["plan_id"], "selected_item_ids": [], "fallback": fallback})
    assert routed.status_code == status.HTTP_200_OK, routed.text
    test = routed.json()["test"]
    assert test["model"] is not None and test["model"] != "openai/gpt-4o-mini"


def test_a_session_test_call_is_held_to_the_callers_model_list(
    client: TestClient, openrouter: FakeOpenRouter, workspace_id: str, db_session: Session
) -> None:
    first = _plan(client, workspace_id)
    applied = _apply(client, {"plan_id": first["plan_id"], "selected_item_ids": [f"key:{_REGULAR_SHA}"]})
    assert applied.status_code == status.HTTP_200_OK, applied.text
    key = db_session.get(APIKey, applied.json()["created_keys"][0]["key_id"])
    assert key is not None and key.user_id is not None
    # The key keeps its own list, which allows OpenAI's model; the caller's own allows only Anthropic's.
    db_session.execute(update(APIKey).where(APIKey.id == key.id).values(allowed_models=["openrouter:openai/*"]))
    db_session.execute(
        update(EndUser).where(EndUser.user_id == key.user_id).values(allowed_models=["openrouter:anthropic/*"])
    )
    db_session.commit()
    second = _plan(client, workspace_id)
    fallback = {"enabled": True, "key_source": "pasted", "api_key": REGULAR_TOKEN}
    routed = _apply(client, {"plan_id": second["plan_id"], "selected_item_ids": [], "fallback": fallback})
    assert routed.status_code == status.HTTP_200_OK, routed.text
    test = routed.json()["test"]
    assert test["existing_key"] is True
    assert test["model"] is not None and "gpt-4o-mini" not in test["model"]
