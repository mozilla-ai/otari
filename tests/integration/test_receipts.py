"""``GET /api/v1/organizations/me/receipts``: what each branch cost, by scope.

Written against the two-organization world of the usage scope suite. These pin
which context claims a usage row (the newest at or before it, else the first),
what is left out, and that the caller's membership decides which usage is read.
"""

import uuid
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from urllib.parse import urlencode

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from gateway.core.config import API_ROOT
from gateway.models.usage import UsageLog, UsageTaskContext

from .test_organization_usage_scope import _as, _World, world  # noqa: F401

RECEIPTS = f"{API_ROOT}/organizations/me/receipts"
REPO = "mozilla-ai/otari"
_T0 = datetime.now(UTC) - timedelta(hours=6)


def _at(minutes: int) -> datetime:
    return _T0 + timedelta(minutes=minutes)


def _usage(workspace_id: uuid.UUID, trace_id: str | None, minutes: int, cost: str, **fields: Any) -> UsageLog:
    values: dict[str, Any] = {
        "id": str(uuid.uuid4()),
        "workspace_id": workspace_id,
        "model": "claude-opus-5-5",
        "provider": "anthropic",
        "endpoint": "/v1/messages",
        "source": "gateway",
        "source_label": trace_id,
        "status": "success",
        "prompt_tokens": 100,
        "completion_tokens": 10,
        "total_tokens": 110,
        "cost": Decimal(cost),
        "timestamp": _at(minutes),
        **fields,
    }
    return UsageLog(**values)


def _context(workspace_id: uuid.UUID, trace_id: str, minutes: int, branch: str, repo: str = REPO) -> UsageTaskContext:
    return UsageTaskContext(
        workspace_id=workspace_id, trace_id=trace_id, observed_at=_at(minutes), repo=repo, branch=branch
    )


@pytest.fixture
def spent(world: _World, db_session_factory: Callable[[], Session]) -> Iterator[_World]:  # noqa: F811
    """Sessions in all three workspaces. Alpha one holds a session that changes branch."""
    one, two, beta = (world.workspaces[name] for name in ("alpha_one", "alpha_two", "beta_one"))
    session = db_session_factory()
    try:
        session.add_all(
            [
                # s-switch reports fix/login at minute 10 and main at minute 30.
                _context(one, "s-switch", 10, "fix/login"),
                _context(one, "s-switch", 30, "main"),
                # Before the first report: the request that opened the session.
                _usage(one, "s-switch", 5, "1.00"),
                _usage(one, "s-switch", 20, "2.00", model="claude-haiku-5-5"),
                _usage(one, "s-switch", 30, "0.25"),
                _usage(one, "s-switch", 40, "0.50"),
                # An attempt a routing policy recovered from: its cost counts, the request does not.
                _usage(one, "s-switch", 21, "0.10", status="absorbed"),
                # A second session on the same branch.
                _context(one, "s-second", 0, "fix/login"),
                _usage(one, "s-second", 50, "4.00", user_id=str(world.users["alpha_member"])),
                # A session that reported nothing, a row outside any session, and imported usage.
                _usage(one, "s-silent", 15, "100"),
                _usage(one, None, 15, "100"),
                _usage(one, "s-second", 15, "100", source="claude_code"),
                # Before the default window.
                _context(one, "s-old", -60 * 24 * 60, "fix/login"),
                _usage(one, "s-old", -60 * 24 * 60 + 1, "100"),
                # The other workspace of the organization, and the other organization.
                _context(two, "s-two", 0, "feat/receipts"),
                _usage(two, "s-two", 10, "8.00"),
                _context(beta, "s-beta", 0, "fix/login"),
                _usage(beta, "s-beta", 10, "64.00"),
                # The same trace id in another tenant claims nothing here.
                _context(beta, "s-silent", 0, "leak"),
            ]
        )
        session.commit()
        yield world
    finally:
        session.close()


def _receipts(client: TestClient, world: _World, who: str, **query: Any) -> dict[tuple[str, str], dict[str, Any]]:  # noqa: F811
    code, body = _as(client, world, who, f"{RECEIPTS}?{urlencode(query)}")
    assert code == 200, body
    assert isinstance(body, dict)
    return {(item["repo"], item["branch"]): item for item in body["items"]}


def test_a_session_that_changes_branch_is_split_at_the_change(client: TestClient, spent: _World) -> None:
    receipts = _receipts(client, spent, "alpha_owner")

    login, main = receipts[(REPO, "fix/login")], receipts[(REPO, "main")]
    # 1.00 before the first report, 2.00 and the absorbed 0.10 after it, and the second session's 4.00.
    assert login["cost"] == pytest.approx(7.10)
    assert (login["requests"], login["sessions"], login["tokens"]) == (3, 2, 440)
    # The row at the very moment of the change belongs to the new branch.
    assert main["cost"] == pytest.approx(0.75)
    assert (main["requests"], main["sessions"]) == (2, 1)


def test_receipts_are_listed_dearest_first_and_leave_out_what_no_session_claimed(
    client: TestClient, spent: _World
) -> None:
    code, body = _as(client, spent, "alpha_owner", RECEIPTS)

    assert code == 200
    assert isinstance(body, dict)
    assert [(item["branch"], item["cost"]) for item in body["items"]] == [
        ("feat/receipts", pytest.approx(8.0)),
        ("fix/login", pytest.approx(7.10)),
        ("main", pytest.approx(0.75)),
    ]


def test_the_list_is_read_a_page_at_a_time(client: TestClient, spent: _World) -> None:
    _, first = _as(client, spent, "alpha_owner", f"{RECEIPTS}?limit=2")
    _, rest = _as(client, spent, "alpha_owner", f"{RECEIPTS}?limit=2&skip=2")

    assert isinstance(first, dict)
    assert isinstance(rest, dict)
    assert ([item["branch"] for item in first["items"]], first["has_more"]) == (["feat/receipts", "fix/login"], True)
    assert ([item["branch"] for item in rest["items"]], rest["has_more"]) == (["main"], False)


def test_a_member_reads_only_their_own_share_of_a_branch(client: TestClient, spent: _World) -> None:
    receipts = _receipts(client, spent, "alpha_member")
    assert set(receipts) == {(REPO, "fix/login")}
    assert receipts[(REPO, "fix/login")]["cost"] == 4
    code, detail = _detail(client, spent, "alpha_member", repo=REPO, branch="fix/login")
    assert code == 200
    assert [row["trace_id"] for row in detail["sessions"]] == ["s-second"]
    assert _detail(client, spent, "alpha_member", repo=REPO, branch="main")[0] == 404


def test_someone_in_no_workspace_reads_nothing(client: TestClient, spent: _World) -> None:
    assert _receipts(client, spent, "alpha_newcomer") == {}


def test_another_organization_reads_its_own_receipts_alone(client: TestClient, spent: _World) -> None:
    receipts = _receipts(client, spent, "beta_owner")

    assert set(receipts) == {(REPO, "fix/login")}
    assert receipts[(REPO, "fix/login")]["cost"] == pytest.approx(64.0)


def test_a_workspace_narrows_the_scope_and_never_widens_it(client: TestClient, spent: _World) -> None:
    two, beta = spent.workspaces["alpha_two"], spent.workspaces["beta_one"]

    assert set(_receipts(client, spent, "alpha_owner", workspace_id=two)) == {(REPO, "feat/receipts")}
    assert _as(client, spent, "alpha_owner", f"{RECEIPTS}?workspace_id={beta}")[0] == 404
    assert _as(client, spent, "alpha_member", f"{RECEIPTS}?workspace_id={two}")[0] == 404


def test_a_wider_window_reaches_older_spend(client: TestClient, spent: _World) -> None:
    start = (datetime.now(UTC) - timedelta(days=80)).isoformat()

    receipts = _receipts(client, spent, "alpha_owner", start_date=start)

    assert receipts[(REPO, "fix/login")]["cost"] == pytest.approx(107.10)


def _detail(client: TestClient, world: _World, who: str, **query: Any) -> tuple[int, Any]:  # noqa: F811
    return _as(client, world, who, f"{RECEIPTS}/detail?{urlencode(query)}")


def test_a_receipt_splits_its_cost_by_model_and_by_session(client: TestClient, spent: _World) -> None:
    code, body = _detail(client, spent, "alpha_owner", repo=REPO, branch="fix/login")

    assert code == 200, body
    assert (body["cost"], body["requests"]) == (pytest.approx(7.10), 3)
    assert [(row["model"], row["cost"]) for row in body["by_model"]] == [
        ("claude-opus-5-5", pytest.approx(5.10)),
        ("claude-haiku-5-5", pytest.approx(2.00)),
    ]
    # Newest first.
    assert [(row["trace_id"], row["cost"]) for row in body["sessions"]] == [
        ("s-second", pytest.approx(4.00)),
        ("s-switch", pytest.approx(3.10)),
    ]


def test_a_branch_nothing_in_scope_was_spent_on_has_no_receipt(client: TestClient, spent: _World) -> None:
    assert _detail(client, spent, "alpha_owner", repo=REPO, branch="leak")[0] == 404
    assert _detail(client, spent, "alpha_member", repo=REPO, branch="feat/receipts")[0] == 404
    assert _detail(client, spent, "beta_owner", repo=REPO, branch="main")[0] == 404
