"""A key lowers its own spending limit, and cannot raise or remove it."""

from collections.abc import Callable
from decimal import Decimal
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from gateway.core.config import API_KEY_HEADER, API_ROOT
from gateway.models.api_keys import APIKey
from gateway.models.budgets import Budget, ScopedBudget
from gateway.repositories.budgets.scoped_budget_repository import ScopedBudgetRepository

from .conftest import ALL_KEY_SCOPES


def _key(client: TestClient, master_key_header: dict[str, str], name: str) -> dict[str, Any]:
    response = client.post(
        f"{API_ROOT}/keys", json={"scopes": ALL_KEY_SCOPES, "key_name": name}, headers=master_key_header
    )
    assert response.status_code == 200, response.text
    created: dict[str, Any] = response.json()
    return created


def _auth(key: dict[str, Any]) -> dict[str, str]:
    return {API_KEY_HEADER: f"Bearer {key['key']}"}


def _cap(
    client: TestClient, master_key_header: dict[str, str], key: dict[str, Any], usd: float, budget_id: str | None = None
) -> str:
    """Cap ``key`` at ``usd`` through the operator's surface, on its own budget unless ``budget_id`` shares one."""
    if budget_id is None:
        created = client.post(f"{API_ROOT}/budgets", json={"max_budget": usd}, headers=master_key_header)
        assert created.status_code == 200, created.text
        budget_id = str(created.json()["budget_id"])
    response = client.post(
        f"{API_ROOT}/scoped-budgets",
        json={"scope_type": "api_token", "scope_id": key["id"], "budget_id": budget_id},
        headers=master_key_header,
    )
    assert response.status_code in (200, 201), response.text
    return budget_id


def _limit(client: TestClient, key: dict[str, Any]) -> float | None:
    body = client.get(f"{API_ROOT}/key/budget", headers=_auth(key)).json()
    own = [limit for limit in body["limits"] if limit["scope"] == "api_token"]
    return own[0]["limit_usd"] if own else None


def _put(client: TestClient, key: dict[str, Any], value: float | None) -> Any:
    return client.put(f"{API_ROOT}/key/budget/limit", json={"limit_usd": value}, headers=_auth(key))


def test_a_key_with_no_limit_may_give_itself_one(client: TestClient, master_key_header: dict[str, str]) -> None:
    key = _key(client, master_key_header, "uncapped")
    assert _limit(client, key) is None

    response = _put(client, key, 5)

    assert response.status_code == 200, response.text
    own = next(limit for limit in response.json()["limits"] if limit["scope"] == "api_token")
    assert (own["limit_usd"], own["remaining_usd"]) == (5.0, 5.0)
    assert _limit(client, key) == 5.0


def test_a_key_may_lower_its_limit_and_keeps_what_it_spent(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    key = _key(client, master_key_header, "lowering")
    _cap(client, master_key_header, key, 10)
    with db_session_factory() as db:
        db.execute(update(ScopedBudget).where(ScopedBudget.scope_id == key["id"]).values(current_spend=Decimal("1.5")))
        db.commit()

    response = _put(client, key, 4)

    assert response.status_code == 200, response.text
    own = next(limit for limit in response.json()["limits"] if limit["scope"] == "api_token")
    assert (own["limit_usd"], own["used_usd"], own["remaining_usd"]) == (4.0, 1.5, 2.5)


def test_keeping_the_same_limit_is_not_a_raise(client: TestClient, master_key_header: dict[str, str]) -> None:
    key = _key(client, master_key_header, "same")
    _cap(client, master_key_header, key, 3)

    assert _put(client, key, 3).status_code == 200


def test_a_key_cannot_raise_its_limit(client: TestClient, master_key_header: dict[str, str]) -> None:
    key = _key(client, master_key_header, "raising")
    _cap(client, master_key_header, key, 3)

    response = _put(client, key, 3.01)

    assert response.status_code == 403
    assert response.json()["code"] == "key_limit_needs_approval"
    assert "otari limit <usd>" in response.json()["detail"]
    assert "otari setup --limit <usd>" in response.json()["detail"]
    assert _limit(client, key) == 3.0


def test_a_key_cannot_remove_its_limit(client: TestClient, master_key_header: dict[str, str]) -> None:
    capped = _key(client, master_key_header, "removing")
    _cap(client, master_key_header, capped, 3)
    uncapped = _key(client, master_key_header, "never-capped")

    for key in (capped, uncapped):
        response = _put(client, key, None)
        assert response.status_code == 403, response.text
        assert response.json()["code"] == "key_limit_needs_approval"
    assert _limit(client, capped) == 3.0
    assert _limit(client, uncapped) is None


def test_a_limit_must_be_a_positive_amount(client: TestClient, master_key_header: dict[str, str]) -> None:
    key = _key(client, master_key_header, "bad-values")
    for value in (0, -1):
        assert _put(client, key, value).status_code == 422


def test_a_key_cannot_lower_a_limit_it_shares_with_another_key(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    """A shared budget is an admin's to change: a copy would leave the key out of the admin's later cuts."""
    first = _key(client, master_key_header, "first")
    second = _key(client, master_key_header, "second")
    shared = _cap(client, master_key_header, first, 10)
    _cap(client, master_key_header, second, 10, budget_id=shared)
    with db_session_factory() as db:
        budgets_before = db.scalar(select(func.count()).select_from(Budget))

    response = _put(client, first, 2)

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "key_limit_shared"
    assert "only an admin can change it" in response.json()["detail"]
    assert _limit(client, first) == 10.0
    assert _limit(client, second) == 10.0
    with db_session_factory() as db:
        assert db.get(Budget, shared).max_budget == Decimal("10")  # type: ignore[union-attr]
        assert db.scalar(select(func.count()).select_from(Budget)) == budgets_before


def test_a_key_still_lowers_a_limit_only_it_uses(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    """The cap a key gave itself is its own, so a second lower edits it in place."""
    key = _key(client, master_key_header, "alone")
    assert _put(client, key, 10).status_code == 200
    with db_session_factory() as db:
        budgets_before = db.scalar(select(func.count()).select_from(Budget))

    assert _put(client, key, 2).status_code == 200

    assert _limit(client, key) == 2.0
    with db_session_factory() as db:
        assert db.scalar(select(func.count()).select_from(Budget)) == budgets_before


def test_a_key_cannot_name_another_key_to_change(client: TestClient, master_key_header: dict[str, str]) -> None:
    mine = _key(client, master_key_header, "mine")
    theirs = _key(client, master_key_header, "theirs")
    _cap(client, master_key_header, theirs, 7)

    body = {"limit_usd": 1, "key_id": theirs["id"], "scope_id": theirs["id"]}
    assert client.put(f"{API_ROOT}/key/budget/limit", json=body, headers=_auth(mine)).status_code == 422
    assert _put(client, mine, 1).status_code == 200

    assert _limit(client, theirs) == 7.0
    assert _limit(client, mine) == 1.0


def _key_with(client: TestClient, master_key_header: dict[str, str], scopes: list[str], name: str) -> dict[str, Any]:
    response = client.post(f"{API_ROOT}/keys", json={"scopes": scopes, "key_name": name}, headers=master_key_header)
    assert response.status_code == 200, response.text
    created: dict[str, Any] = response.json()
    return created


def test_a_key_without_the_usage_scope_cannot_touch_its_limit(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    key = _key_with(client, master_key_header, ["inference:run"], "inference-only")

    assert _put(client, key, 1).status_code == 403


def test_reading_the_limit_is_not_enough_to_change_it(client: TestClient, master_key_header: dict[str, str]) -> None:
    key = _key_with(client, master_key_header, ["inference:run", "usage:read"], "read-only")
    _cap(client, master_key_header, key, 5)

    assert client.get(f"{API_ROOT}/key/budget", headers=_auth(key)).status_code == 200
    assert _put(client, key, 1).status_code == 403
    assert _limit(client, key) == 5.0


def test_a_key_with_usage_write_may_lower_its_limit(client: TestClient, master_key_header: dict[str, str]) -> None:
    key = _key_with(client, master_key_header, ["inference:run", "usage:read", "usage:write"], "writer")
    _cap(client, master_key_header, key, 5)

    assert _put(client, key, 1).status_code == 200
    assert _limit(client, key) == 1.0


def test_the_master_key_has_no_limit_to_set(client: TestClient, master_key_header: dict[str, str]) -> None:
    response = client.put(f"{API_ROOT}/key/budget/limit", json={"limit_usd": 1}, headers=master_key_header)

    assert response.status_code == 401


def _spent_key(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session], name: str
) -> dict[str, Any]:
    key = _key(client, master_key_header, name)
    _cap(client, master_key_header, key, 5)
    client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": "openai:gpt-4o", "input_price_per_million": 2.5, "output_price_per_million": 10.0},
        headers=master_key_header,
    )
    with db_session_factory() as db:
        db.execute(update(ScopedBudget).where(ScopedBudget.scope_id == key["id"]).values(current_spend=Decimal("5")))
        db.commit()
    return key


def _refusals(client: TestClient, key: dict[str, Any], test_messages: list[dict[str, str]]) -> tuple[Any, Any]:
    chat = client.post(
        f"{API_ROOT}/chat/completions", json={"model": "openai:gpt-4o", "messages": test_messages}, headers=_auth(key)
    )
    messages = client.post(
        f"{API_ROOT}/messages",
        json={"model": "openai:gpt-4o", "max_tokens": 16, "messages": test_messages},
        headers=_auth(key),
    )
    return chat, messages


def test_a_spent_key_limit_says_so_on_both_wire_shapes(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    test_messages: list[dict[str, str]],
) -> None:
    key = _spent_key(client, master_key_header, db_session_factory, "spent")
    chat, messages = _refusals(client, key, test_messages)

    assert chat.status_code == messages.status_code == 403
    expected = "This API key reached its $5.00 spending limit. Raise or remove the limit in the dashboard."
    assert chat.json()["detail"] == expected
    assert messages.json()["error"]["message"] == expected
    assert chat.headers["Otari-Error-Code"] == messages.headers["Otari-Error-Code"] == "budget_exceeded"


def test_a_spent_cli_key_says_how_to_raise_its_limit_on_both_wire_shapes(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    test_messages: list[dict[str, str]],
) -> None:
    key = _spent_key(client, master_key_header, db_session_factory, "from-the-cli")
    with db_session_factory() as db:
        db.execute(update(APIKey).where(APIKey.id == key["id"]).values(metadata_={"oauth_client_id": "otari-cli"}))
        db.commit()
    chat, messages = _refusals(client, key, test_messages)

    expected = (
        "This API key reached its $5.00 spending limit. "
        "Run `otari limit <usd>` to raise it, or raise it in the dashboard."
    )
    assert chat.json()["detail"] == expected
    assert messages.json()["error"]["message"] == expected


def test_the_refusal_names_the_limit_the_key_has_after_lowering_it(
    client: TestClient, master_key_header: dict[str, str], test_messages: list[dict[str, str]]
) -> None:
    key = _key(client, master_key_header, "lowered-then-spent")
    client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": "openai:gpt-4o", "input_price_per_million": 2.5, "output_price_per_million": 10.0},
        headers=master_key_header,
    )
    assert _put(client, key, 0.000001).status_code == 200

    chat, messages = _refusals(client, key, test_messages)

    assert chat.status_code == messages.status_code == 403
    prefix = (
        "This API key has $0.000001 of its $0.000001 spending limit left, less than this request's estimated cost of "
    )
    assert chat.json()["detail"].startswith(prefix)
    assert messages.json()["error"]["message"].startswith(prefix)
    assert chat.json()["detail"].endswith(" Raise or remove the limit in the dashboard.")


def _lose_the_race_to(
    monkeypatch: pytest.MonkeyPatch, db_session_factory: Callable[[], Session], key: dict[str, Any], winning_usd: str
) -> None:
    """Make the next ceiling insert for ``key`` lose to a concurrent request that capped the key at ``winning_usd``."""
    real = ScopedBudgetRepository.add_scope_ceiling_if_absent

    async def lose(self: ScopedBudgetRepository, **options: Any) -> bool:
        with db_session_factory() as db:
            winner = Budget(name="winner", max_budget=Decimal(winning_usd))
            db.add(winner)
            db.flush()
            db.add(ScopedBudget(scope_type="api_token", scope_id=key["id"], budget_id=winner.budget_id))
            db.commit()
        return await real(self, **options)

    monkeypatch.setattr(ScopedBudgetRepository, "add_scope_ceiling_if_absent", lose)


def _staged_budgets(db_session_factory: Callable[[], Session], name: str) -> int:
    with db_session_factory() as db:
        return int(db.scalar(select(func.count()).select_from(Budget).where(Budget.name == f"{name} (limit)")) or 0)


def test_a_key_that_loses_the_race_to_a_first_limit_tightens_the_winners_and_leaves_no_orphan(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = _key(client, master_key_header, "racing")
    _lose_the_race_to(monkeypatch, db_session_factory, key, "50")

    response = _put(client, key, 5)

    assert response.status_code == 200, response.text
    assert _limit(client, key) == 5.0
    assert _staged_budgets(db_session_factory, "racing") == 0


def test_a_key_that_loses_the_race_to_a_tighter_limit_is_not_told_its_looser_one_applied(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = _key(client, master_key_header, "racing-looser")
    _lose_the_race_to(monkeypatch, db_session_factory, key, "5")

    response = _put(client, key, 50)

    assert response.status_code == 403, response.text
    assert response.json()["code"] == "key_limit_needs_approval"
    assert _limit(client, key) == 5.0
    assert _staged_budgets(db_session_factory, "racing-looser") == 0
