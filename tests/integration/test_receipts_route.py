"""A coding agent's hook reports where its session is working, and only its own session can be reported."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from gateway.core.config import API_ROOT
from gateway.models.usage import UsageTaskContext
from gateway.services.traces import SessionRef

from .conftest import ALL_KEY_SCOPES

_SESSION = "77192d4d-b969-44eb-bb05-e7ca84f6dfab"
_URL = f"{API_ROOT}/agent-tasks"


def _key(
    client: TestClient, master_key_header: dict[str, str], user: str = "alice", scopes: list[str] | None = None
) -> dict[str, str]:
    client.post(f"{API_ROOT}/users", json={"user_id": user}, headers=master_key_header)
    response = client.post(
        f"{API_ROOT}/keys",
        json={"scopes": ALL_KEY_SCOPES if scopes is None else scopes, "key_name": f"{user}-hook", "user_id": user},
        headers=master_key_header,
    )
    assert response.status_code == 200, response.text
    return {"Otari-Key": f"Bearer {response.json()['key']}"}


def _report(at: datetime | None = None, **overrides: Any) -> dict[str, Any]:
    return {
        "session_id": _SESSION,
        "harness": "claude-code",
        "repo": "mozilla-ai/otari",
        "branch": "fix/login",
        "observed_at": (at or datetime.now(UTC) - timedelta(minutes=5)).isoformat(),
        **overrides,
    }


def _stored(db_session_factory: Callable[[], Session]) -> list[UsageTaskContext]:
    with db_session_factory() as session:
        return list(session.scalars(select(UsageTaskContext).order_by(UsageTaskContext.observed_at)).all())


def test_a_report_is_kept_on_the_session_the_key_routes_under(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    response = client.post(_URL, json=_report(), headers=_key(client, master_key_header))

    assert response.status_code == 200, response.text
    assert response.json() == {"recorded": True}
    [stored] = _stored(db_session_factory)
    assert (stored.repo, stored.branch, stored.user_id) == ("mozilla-ai/otari", "fix/login", "alice")
    assert stored.trace_id == SessionRef("harness", _SESSION).trace_id(stored.workspace_id, "alice")


def test_a_repeated_report_changes_nothing_and_a_new_branch_adds_a_context(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    headers = _key(client, master_key_header)
    start = datetime.now(UTC) - timedelta(minutes=30)

    first = client.post(_URL, json=_report(start), headers=headers)
    replay = client.post(_URL, json=_report(start), headers=headers)
    same_later = client.post(_URL, json=_report(start + timedelta(minutes=5)), headers=headers)
    switched = client.post(_URL, json=_report(start + timedelta(minutes=10), branch="main"), headers=headers)

    assert [r.json()["recorded"] for r in (first, replay, same_later, switched)] == [True, False, False, True]
    assert [row.branch for row in _stored(db_session_factory)] == ["fix/login", "main"]


def test_a_padded_session_id_names_the_session_its_requests_do(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    client.post(_URL, json=_report(session_id=f"  {_SESSION} "), headers=_key(client, master_key_header))

    [stored] = _stored(db_session_factory)
    assert stored.trace_id == SessionRef("harness", _SESSION).trace_id(stored.workspace_id, "alice")


def test_a_second_branch_at_the_moment_of_the_first_is_not_called_recorded(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    headers = _key(client, master_key_header)
    at = datetime.now(UTC) - timedelta(minutes=5)
    client.post(_URL, json=_report(at), headers=headers)

    response = client.post(_URL, json=_report(at, branch="main"), headers=headers)

    assert response.json() == {"recorded": False}
    assert [row.branch for row in _stored(db_session_factory)] == ["fix/login"]


def test_two_users_with_the_same_session_id_keep_separate_contexts(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    client.post(_URL, json=_report(), headers=_key(client, master_key_header, "alice"))
    client.post(_URL, json=_report(branch="main"), headers=_key(client, master_key_header, "bob"))

    rows = _stored(db_session_factory)
    assert {(row.user_id, row.branch) for row in rows} == {("alice", "fix/login"), ("bob", "main")}
    assert len({row.trace_id for row in rows}) == 2


def test_a_report_from_the_future_is_read_as_now(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    ahead = datetime.now(UTC) + timedelta(days=2)

    client.post(_URL, json=_report(ahead), headers=_key(client, master_key_header))

    [stored] = _stored(db_session_factory)
    assert stored.observed_at <= datetime.now(UTC)


def test_the_master_key_cannot_report_a_task(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    response = client.post(_URL, json=_report(), headers=master_key_header)

    assert response.status_code == 403
    assert _stored(db_session_factory) == []


def test_a_key_without_the_agents_scope_cannot_report_a_task(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    headers = _key(client, master_key_header, scopes=["inference:run"])

    response = client.post(_URL, json=_report(), headers=headers)

    assert response.status_code == 403
    assert _stored(db_session_factory) == []


def test_a_report_with_an_unknown_field_or_an_empty_branch_is_refused(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    headers = _key(client, master_key_header)

    assert client.post(_URL, json=_report(path="/Users/alice/code"), headers=headers).status_code == 422
    assert client.post(_URL, json=_report(branch=""), headers=headers).status_code == 422
    assert client.post(_URL, json=_report(repo="x" * 201), headers=headers).status_code == 422
    for name in ("a\x00b", "   ", "line\nbreak", "tab\tbed", "a\u009bb", "\u0085", "\u00a0", "\u2003\u00a0"):
        assert client.post(_URL, json=_report(branch=name), headers=headers).status_code == 422, name
        assert client.post(_URL, json=_report(repo=name), headers=headers).status_code == 422, name
    assert client.post(_URL, json=_report(branch="feat/ünï 🚀 <b>"), headers=headers).status_code == 200
    assert client.post(_URL, json=_report(session_id="   "), headers=headers).status_code == 422
