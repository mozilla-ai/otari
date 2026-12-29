"""A user's budget for one branch: set by hand or read from their history, shown to their own agent and dashboard.

The agent routes take an API key and answer for that key's user alone. The dashboard routes answer for the
signed-in caller alone. Nothing here refuses a request for a budget: it is advice.
"""

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from gateway.api.deps import get_api_key_service, get_user_access
from gateway.core.config import API_ROOT
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.api_keys import APIKey
from gateway.models.tenancy import Organization, Workspace
from gateway.models.usage import UsageLog, UsageTaskBudget, UsageTaskContext
from gateway.models.users import User as GatewayUser
from gateway.repositories.usage_and_telemetry import (
    TaskBudgetRepository,
    TaskContextRepository,
    UsageLogRepository,
    UsageRollupRepository,
)
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME
from gateway.services.usage_and_telemetry import UsageService
from gateway.services.usage_and_telemetry import _service as usage_service_module

from .conftest import ALL_KEY_SCOPES
from .test_account_deletion import PASSWORD, _add_account, _delete, tmp_file_store  # noqa: F401
from .test_organization_usage_scope import _World, world  # noqa: F401

_BUDGET = f"{API_ROOT}/agent-tasks/budget"
_RECEIPTS = f"{API_ROOT}/organizations/me/receipts"
_REPO = "mozilla-ai/otari"
_BRANCH = "feat/budget"


def _key(client: TestClient, master_key_header: dict[str, str], user: str = "alice") -> dict[str, str]:
    client.post(f"{API_ROOT}/users", json={"user_id": user}, headers=master_key_header)
    response = client.post(
        f"{API_ROOT}/keys",
        json={"scopes": ALL_KEY_SCOPES, "key_name": f"{user}-hook", "user_id": user},
        headers=master_key_header,
    )
    assert response.status_code == 200, response.text
    return {"Otari-Key": f"Bearer {response.json()['key']}"}


def _workspace_of(db: Session, user: str) -> uuid.UUID:
    return db.scalars(select(APIKey.workspace_id).where(APIKey.user_id == user)).first()  # type: ignore[return-value]


def _spend(
    db: Session,
    workspace_id: uuid.UUID,
    user: str,
    branch: str,
    cost: str,
    *,
    repo: str = _REPO,
    minutes_ago: int = 60,
) -> None:
    """One session of ``user`` on ``branch`` that spent ``cost`` in one request."""
    trace_id = uuid.uuid4().hex[:32]
    at = datetime.now(UTC) - timedelta(minutes=minutes_ago)
    db.add(
        UsageTaskContext(
            workspace_id=workspace_id, trace_id=trace_id, observed_at=at, user_id=user, repo=repo, branch=branch
        )
    )
    db.add(
        UsageLog(
            id=str(uuid.uuid4()),
            workspace_id=workspace_id,
            user_id=user,
            model="claude-opus-5-5",
            provider="anthropic",
            endpoint="/v1/messages",
            source="gateway",
            source_label=trace_id,
            status="success",
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
            cost=Decimal(cost),
            timestamp=at + timedelta(minutes=1),
        )
    )
    db.commit()


def _history(db: Session, workspace_id: uuid.UUID, user: str, costs: list[str], *, repo: str = _REPO) -> None:
    for index, cost in enumerate(costs):
        _spend(db, workspace_id, user, f"past-{index}", cost, repo=repo)


def _read(client: TestClient, headers: dict[str, str], branch: str = _BRANCH, repo: str = _REPO) -> dict[str, Any]:
    response = client.get(_BUDGET, params={"repo": repo, "branch": branch}, headers=headers)
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


def _set(client: TestClient, headers: dict[str, str], limit: float | None, branch: str = _BRANCH) -> Any:
    return client.put(_BUDGET, json={"repo": _REPO, "branch": branch, "limit_usd": limit}, headers=headers)


def test_a_budget_set_with_a_key_is_read_back_with_the_spend(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    headers = _key(client, master_key_header)
    with db_session_factory() as db:
        _spend(db, _workspace_of(db, "alice"), "alice", _BRANCH, "1.25")

    response = _set(client, headers, 5.5)

    assert response.status_code == 200, response.text
    expected = {
        "repo": _REPO,
        "branch": _BRANCH,
        "spent_usd": pytest.approx(1.25),
        "limit_usd": 5.5,
        "source": "set",
        "suggested_usd": None,
        "history_tasks": 0,
    }
    assert response.json() == expected
    assert _read(client, headers) == expected


def test_a_branch_with_no_session_can_be_given_a_budget_before_the_work_starts(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    headers = _key(client, master_key_header)

    assert _set(client, headers, 3).json()["spent_usd"] == 0
    assert _read(client, headers)["limit_usd"] == 3


def test_setting_a_budget_again_replaces_it(client: TestClient, master_key_header: dict[str, str]) -> None:
    headers = _key(client, master_key_header)
    _set(client, headers, 3)

    _set(client, headers, 9)

    assert _read(client, headers)["limit_usd"] == 9


def test_a_branch_without_a_budget_or_history_has_none(client: TestClient, master_key_header: dict[str, str]) -> None:
    assert _read(client, _key(client, master_key_header)) == {
        "repo": _REPO,
        "branch": _BRANCH,
        "spent_usd": 0,
        "limit_usd": None,
        "source": None,
        "suggested_usd": None,
        "history_tasks": 0,
    }


def test_five_other_branches_suggest_the_third_quartile_of_what_they_cost(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    headers = _key(client, master_key_header)
    with db_session_factory() as db:
        # Another repository and a free branch are no history. Rounded up: 4th of 5 costs is 4.001.
        _history(db, _workspace_of(db, "alice"), "alice", ["1", "2", "3", "4.001", "5", "0"])
        _history(db, _workspace_of(db, "alice"), "alice", ["900"], repo="mozilla-ai/other")
        _spend(db, _workspace_of(db, "alice"), "alice", _BRANCH, "0.5")

    state = _read(client, headers)

    assert state["source"] == "history"
    assert state["limit_usd"] == pytest.approx(4.01)
    assert state["suggested_usd"] == pytest.approx(4.01)
    assert state["history_tasks"] == 5
    assert state["spent_usd"] == pytest.approx(0.5)


def test_the_branch_asked_about_is_no_part_of_its_own_history(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    headers = _key(client, master_key_header)
    with db_session_factory() as db:
        _history(db, _workspace_of(db, "alice"), "alice", ["1", "2", "3", "4"])
        _spend(db, _workspace_of(db, "alice"), "alice", _BRANCH, "50")

    state = _read(client, headers)

    assert (state["limit_usd"], state["source"], state["history_tasks"]) == (None, None, 4)


def test_four_other_branches_are_too_few_to_suggest_a_budget(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    headers = _key(client, master_key_header)
    with db_session_factory() as db:
        _history(db, _workspace_of(db, "alice"), "alice", ["1", "2", "3", "4"])

    state = _read(client, headers)

    assert (state["limit_usd"], state["source"], state["suggested_usd"]) == (None, None, None)


def test_a_budget_set_by_hand_wins_over_history_and_removing_it_brings_history_back(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    headers = _key(client, master_key_header)
    with db_session_factory() as db:
        _history(db, _workspace_of(db, "alice"), "alice", ["1", "2", "3", "4", "5"])

    state = _set(client, headers, 100).json()

    assert (state["limit_usd"], state["source"], state["suggested_usd"]) == (100, "set", 4)

    cleared = _set(client, headers, None)

    assert cleared.status_code == 200
    assert (cleared.json()["limit_usd"], cleared.json()["source"]) == (4, "history")


def test_clearing_a_budget_that_was_never_set_is_not_an_error(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    headers = _key(client, master_key_header)

    response = _set(client, headers, None)

    assert response.status_code == 200
    assert (response.json()["limit_usd"], response.json()["source"]) == (None, None)


def test_the_master_key_has_no_budget_to_read_or_set(client: TestClient, master_key_header: dict[str, str]) -> None:
    assert client.get(_BUDGET, params={"repo": _REPO, "branch": _BRANCH}, headers=master_key_header).status_code == 403
    assert _set(client, master_key_header, 5).status_code == 403


def test_a_key_that_belongs_to_no_user_has_no_budget(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    headers = _key(client, master_key_header)
    with db_session_factory() as db:
        for key in db.scalars(select(APIKey).where(APIKey.user_id == "alice")):
            key.user_id = None
        db.commit()

    assert client.get(_BUDGET, params={"repo": _REPO, "branch": _BRANCH}, headers=headers).status_code == 403
    assert _set(client, headers, 5).status_code == 403


def test_a_key_without_the_agents_scope_cannot_read_or_set_a_budget(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    client.post(f"{API_ROOT}/users", json={"user_id": "carol"}, headers=master_key_header)
    created = client.post(
        f"{API_ROOT}/keys",
        json={"scopes": ["inference:run"], "key_name": "narrow", "user_id": "carol"},
        headers=master_key_header,
    )
    headers = {"Otari-Key": f"Bearer {created.json()['key']}"}

    assert client.get(_BUDGET, params={"repo": _REPO, "branch": _BRANCH}, headers=headers).status_code == 403
    assert _set(client, headers, 5).status_code == 403


def test_one_user_sees_neither_the_budget_nor_the_spend_of_another(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    alice, bob = _key(client, master_key_header, "alice"), _key(client, master_key_header, "bob")
    with db_session_factory() as db:
        _spend(db, _workspace_of(db, "alice"), "alice", _BRANCH, "7")
        _history(db, _workspace_of(db, "alice"), "alice", ["1", "2", "3", "4", "5"])
    _set(client, alice, 20)

    seen = _read(client, bob)

    assert (seen["spent_usd"], seen["limit_usd"], seen["source"], seen["history_tasks"]) == (0, None, None, 0)
    # Bob's own budget for the same branch does not reach Alice either.
    _set(client, bob, 2)
    assert _read(client, alice)["limit_usd"] == 20


@pytest.mark.parametrize("limit", [0, -1, 1_000_001])
def test_a_limit_outside_zero_to_a_million_is_refused(
    client: TestClient, master_key_header: dict[str, str], limit: float
) -> None:
    assert _set(client, _key(client, master_key_header), limit).status_code == 422


def test_a_budget_request_with_an_unknown_or_missing_field_is_refused(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    headers = _key(client, master_key_header)

    assert client.put(_BUDGET, json={"repo": _REPO, "branch": _BRANCH}, headers=headers).status_code == 422
    tiny = {"repo": _REPO, "branch": _BRANCH, "limit_usd": 0.0000001}
    assert client.put(_BUDGET, json=tiny, headers=headers).status_code == 422
    assert (
        client.put(
            _BUDGET, json={"repo": _REPO, "branch": _BRANCH, "limit_usd": 1, "user_id": "bob"}, headers=headers
        ).status_code
        == 422
    )
    assert client.get(_BUDGET, params={"repo": _REPO, "branch": ""}, headers=headers).status_code == 422
    assert (
        client.put(_BUDGET, json={"repo": _REPO, "branch": "a\nb", "limit_usd": 1}, headers=headers).status_code == 422
    )


# The dashboard: the signed-in caller's own budget, in a world of two organizations.


def _gateway_user(db: Session, world: _World, who: str) -> str:  # noqa: F811
    user_id = str(world.users[who])
    if db.get(GatewayUser, user_id) is None:
        db.add(GatewayUser(user_id=user_id))
        db.commit()
    return user_id


def _dashboard(client: TestClient, world: _World, who: str, method: str, url: str, **kwargs: Any) -> Any:  # noqa: F811
    client.cookies.set(SESSION_COOKIE_NAME, world.sessions[who])
    try:
        return client.request(method, url, **kwargs)
    finally:
        client.cookies.clear()


def _put_own(client: TestClient, world: _World, who: str, limit: float | None, branch: str = _BRANCH) -> Any:  # noqa: F811
    body = {"repo": _REPO, "branch": branch, "limit_usd": limit}
    return _dashboard(client, world, who, "PUT", f"{_RECEIPTS}/budget", json=body)


def test_a_caller_cannot_budget_a_branch_no_session_of_theirs_reported(
    client: TestClient,
    world: _World,  # noqa: F811
    db_session_factory: Callable[[], Session],
) -> None:
    with db_session_factory() as db:
        _gateway_user(db, world, "alpha_owner")
        other = _gateway_user(db, world, "alpha_admin")
        # Someone else reported the branch, and the caller's own report of another one does not count.
        _spend(db, world.workspaces["alpha_one"], other, _BRANCH, "1")
        _spend(db, world.workspaces["alpha_one"], str(world.users["alpha_owner"]), "other-branch", "1")

    response = _put_own(client, world, "alpha_owner", 5)

    assert response.status_code == 404
    with db_session_factory() as db:
        assert db.scalars(select(UsageTaskBudget)).all() == []


def test_a_caller_who_reported_a_branch_sets_its_budget_in_the_workspace_they_last_reported_it_in(
    client: TestClient,
    world: _World,  # noqa: F811
    db_session_factory: Callable[[], Session],
) -> None:
    with db_session_factory() as db:
        owner = _gateway_user(db, world, "alpha_owner")
        _spend(db, world.workspaces["alpha_one"], owner, _BRANCH, "1", minutes_ago=300)
        _spend(db, world.workspaces["alpha_two"], owner, _BRANCH, "2", minutes_ago=100)

    response = _put_own(client, world, "alpha_owner", 8)

    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["repo"], body["branch"], body["limit_usd"], body["source"]) == (_REPO, _BRANCH, 8, "set")
    # The budget reads the workspace it was set in, where that workspace's spend is 2.
    assert body["spent_usd"] == pytest.approx(2.0)
    with db_session_factory() as db:
        [stored] = db.scalars(select(UsageTaskBudget)).all()
        assert (stored.workspace_id, stored.user_id, stored.limit_usd) == (
            world.workspaces["alpha_two"],
            owner,
            Decimal(8),
        )

    cleared = _put_own(client, world, "alpha_owner", None)

    assert cleared.status_code == 200
    assert cleared.json()["limit_usd"] is None
    with db_session_factory() as db:
        assert db.scalars(select(UsageTaskBudget)).all() == []


def test_clearing_a_budget_removes_the_one_the_list_shows_even_after_a_later_report_elsewhere(
    client: TestClient,
    world: _World,  # noqa: F811
    db_session_factory: Callable[[], Session],
) -> None:
    with db_session_factory() as db:
        owner = _gateway_user(db, world, "alpha_owner")
        _spend(db, world.workspaces["alpha_one"], owner, _BRANCH, "1", minutes_ago=300)
        assert _put_own(client, world, "alpha_owner", 8).status_code == 200
        _spend(db, world.workspaces["alpha_two"], owner, _BRANCH, "2", minutes_ago=100)

    assert _put_own(client, world, "alpha_owner", None).status_code == 200

    with db_session_factory() as db:
        assert db.scalars(select(UsageTaskBudget)).all() == []


def test_a_caller_cannot_budget_a_branch_they_reported_in_a_workspace_they_cannot_read(
    client: TestClient,
    world: _World,  # noqa: F811
    db_session_factory: Callable[[], Session],
) -> None:
    with db_session_factory() as db:
        member = _gateway_user(db, world, "alpha_member")
        # A member of alpha one alone reported this in alpha two.
        _spend(db, world.workspaces["alpha_two"], member, _BRANCH, "1")

    assert _put_own(client, world, "alpha_member", 5).status_code == 404


def test_the_dashboard_refuses_a_limit_of_zero(client: TestClient, world: _World) -> None:  # noqa: F811
    assert _put_own(client, world, "alpha_owner", 0).status_code == 422


def test_the_list_adds_only_the_callers_own_budget_to_the_branches_they_worked_on(
    client: TestClient,
    world: _World,  # noqa: F811
    db_session_factory: Callable[[], Session],
) -> None:
    one = world.workspaces["alpha_one"]
    with db_session_factory() as db:
        owner = _gateway_user(db, world, "alpha_owner")
        admin = _gateway_user(db, world, "alpha_admin")
        _spend(db, one, owner, "mine", "3")
        _spend(db, one, admin, "mine", "10")
        _spend(db, one, admin, "theirs", "20")
        # A branch only the owner set a budget for, with no spend in the list's window.
        _spend(db, one, owner, "planned", "0", minutes_ago=60 * 24 * 40)
        _history(db, one, owner, ["1", "2", "3", "4", "5"])
    assert _put_own(client, world, "alpha_owner", 6, branch="mine").status_code == 200
    # The admin's own budget on the same branch is nobody else's to read.
    assert _put_own(client, world, "alpha_admin", 99, branch="mine").status_code == 200

    response = _dashboard(client, world, "alpha_owner", "GET", f"{_RECEIPTS}?with_budget=true")

    assert response.status_code == 200, response.text
    items = {item["branch"]: item for item in response.json()["items"]}
    assert items["mine"]["budget"] == {
        "spent_usd": pytest.approx(3.0),
        "limit_usd": 6.0,
        "source": "set",
        "suggested_usd": pytest.approx(4.0),
        "history_tasks": 5,
    }
    # The row counts the admin's spend as well; the budget does not.
    assert items["mine"]["cost"] == pytest.approx(13.0)
    assert items["theirs"]["budget"] is None
    assert items["past-0"]["budget"]["source"] == "history"

    plain = _dashboard(client, world, "alpha_owner", "GET", _RECEIPTS)

    assert all(item["budget"] is None for item in plain.json()["items"])


def test_the_list_reads_a_cheap_branchs_spend_past_the_history_cap(
    client: TestClient,
    world: _World,  # noqa: F811
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(usage_service_module, "_HISTORY_MAX_TASKS", 1)
    one = world.workspaces["alpha_one"]
    with db_session_factory() as db:
        owner = _gateway_user(db, world, "alpha_owner")
        _spend(db, one, owner, "dear", "9")
        _spend(db, one, owner, "cheap", "2")
        _spend(db, one, owner, "unbudgeted", "1")
    assert _put_own(client, world, "alpha_owner", 6, branch="cheap").status_code == 200

    response = _dashboard(client, world, "alpha_owner", "GET", f"{_RECEIPTS}?with_budget=true")

    assert response.status_code == 200, response.text
    budgets = {item["branch"]: item["budget"] for item in response.json()["items"]}
    assert budgets["cheap"]["spent_usd"] == pytest.approx(2.0)
    assert budgets["unbudgeted"] is not None
    assert budgets["unbudgeted"]["spent_usd"] == pytest.approx(1.0)


def test_a_budget_alone_does_not_put_a_branch_in_another_callers_list(
    client: TestClient,
    world: _World,  # noqa: F811
    db_session_factory: Callable[[], Session],
) -> None:
    one = world.workspaces["alpha_one"]
    with db_session_factory() as db:
        owner = _gateway_user(db, world, "alpha_owner")
        admin = _gateway_user(db, world, "alpha_admin")
        _spend(db, one, admin, "shared", "4")
        _spend(db, one, owner, "shared", "1")
    _put_own(client, world, "alpha_owner", 2, branch="shared")

    response = _dashboard(client, world, "alpha_admin", "GET", f"{_RECEIPTS}?with_budget=true")

    [item] = response.json()["items"]
    assert item["budget"]["limit_usd"] is None
    assert item["budget"]["spent_usd"] == pytest.approx(4.0)


# Retention and account deletion.


async def _stored_budgets(db: AsyncSession) -> set[tuple[str, str]]:
    return {(row.user_id, row.branch) for row in (await db.scalars(select(UsageTaskBudget))).all()}


async def _two_budgets(db: AsyncSession, old_user: str, fresh_user: str) -> uuid.UUID:
    organization = Organization(name="Org", slug=f"org-{uuid.uuid4().hex[:8]}")
    db.add(organization)
    await db.flush()
    workspace = Workspace(organization_id=organization.id, name="Work")
    db.add_all([workspace, GatewayUser(user_id=old_user), GatewayUser(user_id=fresh_user)])
    await db.flush()
    now = datetime.now(UTC)
    for user, branch, age in ((old_user, "old", 100), (fresh_user, "fresh", 1)):
        db.add(
            UsageTaskBudget(
                workspace_id=workspace.id,
                user_id=user,
                repo=_REPO,
                branch=branch,
                limit_usd=Decimal(5),
                updated_at=now - timedelta(days=age),
            )
        )
    await db.commit()
    return workspace.id


def _usage_service(db: AsyncSession) -> UsageService:
    uow = UnitOfWork(db)
    return UsageService(
        uow,
        UsageLogRepository(uow),
        TaskContextRepository(uow),
        TaskBudgetRepository(uow),
        rollup=UsageRollupRepository(uow),
        keys=get_api_key_service(uow),
        users=get_user_access(uow),
    )


@pytest.mark.asyncio
async def test_the_retention_sweep_deletes_the_budgets_last_set_before_the_cutoff(async_db: AsyncSession) -> None:
    await _two_budgets(async_db, "u-old", "u-fresh")

    await _usage_service(async_db).expire_task_contexts(observed_before=datetime.now(UTC) - timedelta(days=30))

    assert await _stored_budgets(async_db) == {("u-fresh", "fresh")}


@pytest.mark.asyncio
async def test_reassigning_a_user_deletes_their_budgets_and_keeps_everyone_elses(async_db: AsyncSession) -> None:
    await _two_budgets(async_db, "u-old", "u-fresh")
    async_db.add(GatewayUser(user_id="tombstone"))
    await async_db.commit()

    await _usage_service(async_db).reassign_owner(["u-old"], "tombstone")

    assert await _stored_budgets(async_db) == {("u-fresh", "fresh")}


def test_deleting_an_account_deletes_the_budgets_it_set(
    client: TestClient,
    db_session_factory: Callable[[], Session],
    tmp_file_store: None,  # noqa: F811
) -> None:
    account = _add_account(db_session_factory)
    with db_session_factory() as db:
        db.add(
            UsageTaskBudget(
                workspace_id=account.workspace_id,
                user_id=str(account.identity_id),
                repo=_REPO,
                branch=_BRANCH,
                limit_usd=Decimal(5),
            )
        )
        db.commit()

    assert _delete(client, account, current_password=PASSWORD).status_code == 204

    with db_session_factory() as db:
        assert db.scalars(select(UsageTaskBudget)).all() == []
