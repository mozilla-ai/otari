"""``GET .../traces/activity`` answers for exactly the sessions the session list would give the caller."""

import json
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from gateway.core.config import API_ROOT, GatewayConfig
from gateway.models.tenancy import DashboardSession, Organization, OrganizationMember, User, Workspace, WorkspaceMember
from gateway.models.traces import Trace, TraceSpan
from gateway.models.usage import UsageTaskContext
from gateway.models.users import User as BillingUser
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME, hash_session_token

_ORGANIZATION = f"{API_ROOT}/organizations/me/traces"


def _identity(
    session: Session,
    *,
    email: str,
    name: str,
    organization_id: uuid.UUID,
    role: str,
    workspace_ids: tuple[uuid.UUID, ...] = (),
    workspace_role: str = "member",
    operator: bool = False,
) -> tuple[str, str]:
    """A signed-in member of the organization, as their cookie and the user id their sessions carry."""
    user = User(email=email, full_name=name, active_organization_id=organization_id, is_superuser=operator)
    session.add(user)
    session.commit()
    session.refresh(user)
    session.add(OrganizationMember(organization_id=organization_id, user_id=user.id, role=role, status="active"))
    for workspace_id in workspace_ids:
        session.add(WorkspaceMember(workspace_id=workspace_id, user_id=user.id, role=workspace_role, status="active"))
    token = f"otari-sess-{email}"
    session.add(
        DashboardSession(
            token_hash=hash_session_token(token),
            user_id=user.id,
            created_at=datetime.now(UTC),
            expires_at=datetime.now(UTC) + timedelta(hours=12),
        )
    )
    session.add(BillingUser(user_id=str(user.id), alias=email))
    session.commit()
    return token, str(user.id)


def _trace(
    session: Session,
    workspace_id: uuid.UUID,
    trace_id: str,
    user_id: str,
    *,
    started: datetime,
    tag: str,
    cached: int | None = None,
) -> None:
    """One model call and one branch named after ``tag``, and a tool call and a rule that are in no answer."""
    session.add(
        Trace(
            workspace_id=workspace_id,
            trace_id=trace_id,
            user_id=user_id,
            session_source="harness",
            harness=f"harness-{tag}",
            started_at=started,
            last_activity_at=started + timedelta(minutes=1),
            span_count=3,
        )
    )
    session.flush()
    session.add(
        TraceSpan(
            workspace_id=workspace_id,
            trace_id=trace_id,
            span_id="llm-1",
            kind="llm",
            origin="gateway",
            name="chat",
            outcome="ok",
            model=f"model-{tag}",
            provider="openai",
            input_tokens=10,
            output_tokens=2,
            cache_read_tokens=cached,
            cost_snapshot=Decimal("0.01"),
            start_time=started,
            end_time=started + timedelta(seconds=5),
        )
    )
    session.add(
        TraceSpan(
            workspace_id=workspace_id,
            trace_id=trace_id,
            span_id="call-1",
            kind="tool",
            origin="gateway",
            name="execute_tool",
            tool_name=f"tool-{tag}",
            tool_call_id="toolu_1",
            outcome="ok",
            end_time=started + timedelta(seconds=30),
        )
    )
    session.add(
        TraceSpan(
            workspace_id=workspace_id,
            trace_id=trace_id,
            span_id="gate-1",
            kind="guardrail",
            origin="otlp",
            name=f"gate:rule-{tag}",
            outcome="blocked",
            tool_call_id="toolu_1",
            attributes={"otari.gate.id": f"rule-{tag}", "otari.gate.blocked": True},
            start_time=started + timedelta(seconds=10),
            end_time=started + timedelta(seconds=10),
        )
    )
    session.add(
        UsageTaskContext(
            workspace_id=workspace_id,
            trace_id=trace_id,
            observed_at=started,
            user_id=user_id,
            repo=f"acme/repo-{tag}",
            branch=f"branch-{tag}",
        )
    )
    session.commit()


@pytest.fixture
def world(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> dict[str, str]:
    assert client.get(f"{API_ROOT}/organizations/me", headers=master_key_header).status_code == status.HTTP_200_OK
    recent = datetime.now(UTC) - timedelta(hours=2)
    with db_session_factory() as session:
        alpha, beta = Organization(name="Alpha", slug="alpha-r"), Organization(name="Beta", slug="beta-r")
        session.add_all([alpha, beta])
        session.commit()
        one, two = Workspace(name="One", organization_id=alpha.id), Workspace(name="Two", organization_id=alpha.id)
        theirs = Workspace(name="Theirs", organization_id=beta.id)
        session.add_all([one, two, theirs])
        session.commit()
        member, member_id = _identity(
            session, email="m@a.test", name="Mia Member", organization_id=alpha.id, role="member",
            workspace_ids=(one.id,),
        )  # fmt: skip
        colleague, colleague_id = _identity(
            session, email="c@a.test", name="Cal Colleague", organization_id=alpha.id, role="member",
            workspace_ids=(one.id,),
        )  # fmt: skip
        lead, _ = _identity(
            session, email="l@a.test", name="Lee Lead", organization_id=alpha.id, role="member",
            workspace_ids=(one.id,), workspace_role="admin",
        )  # fmt: skip
        owner, _ = _identity(session, email="ow@a.test", name="Oz Owner", organization_id=alpha.id, role="owner")
        operator, _ = _identity(
            session, email="op@a.test", name="Ops", organization_id=alpha.id, role="owner", operator=True
        )
        _, outsider_id = _identity(session, email="o@b.test", name="Out Sider", organization_id=beta.id, role="owner")
        _trace(session, one.id, "s-mine", member_id, started=recent, tag="mine", cached=6)
        _trace(session, one.id, "s-colleague", colleague_id, started=recent + timedelta(minutes=5), tag="colleague")
        _trace(session, two.id, "s-two", colleague_id, started=recent - timedelta(days=3), tag="two")
        _trace(session, theirs.id, "s-theirs", outsider_id, started=recent, tag="theirs")
        return {
            "member": member,
            "lead": lead,
            "owner": owner,
            "operator": operator,
            "colleague_id": colleague_id,
            "organization_id": str(alpha.id),
            "two": str(two.id),
        }


def _get(client: TestClient, cookie: str, path: str, **params: str) -> Any:
    client.cookies.set(SESSION_COOKIE_NAME, cookie)
    try:
        return client.get(path, params=params)
    finally:
        client.cookies.clear()


def _activity(
    client: TestClient, cookie: str, path: str = f"{_ORGANIZATION}/activity", **params: str
) -> dict[str, Any]:
    response = _get(client, cookie, path, **params)
    assert response.status_code == status.HTTP_200_OK, response.text
    activity: dict[str, Any] = response.json()
    return activity


def _listed(client: TestClient, cookie: str, **params: str) -> list[str]:
    response = _get(client, cookie, _ORGANIZATION, **params)
    assert response.status_code == status.HTTP_200_OK, response.text
    return sorted(item["trace_id"] for item in response.json()["items"])


def test_a_member_gets_nothing_of_a_session_the_list_hides_from_them(client: TestClient, world: dict[str, str]) -> None:
    week = {"start": (datetime.now(UTC) - timedelta(days=7)).isoformat()}

    activity = _activity(client, world["member"], **week)

    assert activity["sessions"]["id"] == _listed(client, world["member"], **week) == ["s-mine"]
    assert activity["organization_id"] == world["organization_id"]
    assert activity["sessions"]["harness"] == ["harness-mine"]
    assert activity["models"] == [{"id": "model-mine", "provider": "openai"}]
    assert activity["tasks"] == [{"repo": "acme/repo-mine", "branch": "branch-mine"}]
    work = activity["work"]
    assert (work["took"], work["failed"], work["ms"]) == ([[50]], [0], [5_000])
    assert (work["tokens_in"], work["tokens_out"], work["cache_read"], work["cost"]) == ([10], [2], [6], [0.01])
    # Naming a workspace they cannot read, or a colleague, widens nothing.
    for params in ({"workspace_id": world["two"]}, {"user_id": world["colleague_id"]}):
        assert _activity(client, world["member"], **week, **params)["sessions"]["id"] == []
    for hidden in ("colleague", "theirs", "-two"):
        assert hidden not in json.dumps(activity)


def test_an_attempt_a_fallback_recovered_counts_for_what_it_cost_and_not_as_a_call(
    client: TestClient, world: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    with db_session_factory() as session:
        answered = session.scalars(select(TraceSpan).filter_by(trace_id="s-mine", kind="llm")).one()
        for name, recovered in (("recovered", True), ("failed", False)):
            session.add(
                TraceSpan(
                    workspace_id=answered.workspace_id,
                    trace_id="s-mine",
                    span_id=name,
                    kind="llm",
                    origin="gateway",
                    name="chat",
                    outcome="error",
                    recovered=recovered,
                    model=f"model-{name}",
                    provider="openai",
                    input_tokens=7,
                    cost_snapshot=Decimal("0.02"),
                    start_time=answered.start_time,
                    end_time=answered.end_time,
                )
            )
        session.commit()

    activity = _activity(client, world["member"])

    work = activity["work"]
    models = [activity["models"][model]["id"] for model in work["model"]]
    assert dict(
        zip(models, zip(work["failed"], work["took"], work["tokens_in"], work["cost"], strict=True), strict=True)
    ) == {
        "model-mine": (0, [50], 10, 0.01),
        "model-recovered": (0, [], 7, 0.02),
        "model-failed": (1, [], 7, 0.02),
    }


def test_an_owner_gets_every_session_of_the_organization_and_no_other(
    client: TestClient, world: dict[str, str]
) -> None:
    week = {"start": (datetime.now(UTC) - timedelta(days=7)).isoformat()}

    activity = _activity(client, world["owner"], **week)

    assert sorted(activity["sessions"]["id"]) == _listed(client, world["owner"], **week)
    assert activity["sessions"]["id"] == ["s-two", "s-mine", "s-colleague"]
    assert [activity["tasks"][task]["branch"] for task in activity["work"]["task"]] == [
        "branch-two",
        "branch-mine",
        "branch-colleague",
    ]
    assert "theirs" not in json.dumps(activity)
    narrowed = _activity(client, world["owner"], **week, workspace_id=world["two"])
    assert narrowed["sessions"]["id"] == ["s-two"]
    assert narrowed["sessions"]["workspace_id"] == [world["two"]]


def test_the_window_is_the_last_day_by_default_and_never_longer_than_retention(
    client: TestClient, world: dict[str, str], test_config: GatewayConfig
) -> None:
    before = datetime.now(UTC).timestamp() * 1000
    activity = _activity(client, world["owner"])

    assert activity["end"] >= int(before)
    assert activity["end"] - activity["start"] == 24 * 3600 * 1000
    assert activity["sessions"]["id"] == ["s-mine", "s-colleague"]
    long_ago = _activity(client, world["owner"], start="2000-01-01T00:00:00Z", end="2999-01-01T00:00:00Z")
    assert long_ago["end"] - long_ago["start"] == test_config.trace_retention_days * 24 * 3600 * 1000
    assert long_ago["end"] <= datetime.now(UTC).timestamp() * 1000


def test_a_start_after_the_end_is_refused(client: TestClient, world: dict[str, str]) -> None:
    response = _get(
        client, world["owner"], f"{_ORGANIZATION}/activity", start="2026-10-08T00:00:00Z", end="2026-10-07T00:00:00Z"
    )

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT, response.text


def test_the_operator_route_serves_the_deployment_and_refuses_a_member(
    client: TestClient, world: dict[str, str]
) -> None:
    activity = _activity(client, world["operator"], f"{API_ROOT}/traces/activity")

    assert activity["organization_id"] is None
    assert activity["sessions"]["id"] == ["s-mine", "s-colleague"]
    assert _get(client, world["member"], f"{API_ROOT}/traces/activity").status_code == status.HTTP_403_FORBIDDEN


def test_tools_are_counted_by_session_for_those_the_list_shows(client: TestClient, world: dict[str, str]) -> None:
    week = {"start": (datetime.now(UTC) - timedelta(days=7)).isoformat()}

    mine = _activity(client, world["member"], f"{_ORGANIZATION}/activity/tools", **week)

    assert mine["organization_id"] == world["organization_id"]
    assert mine["sessions"]["id"] == ["s-mine"]
    assert mine["tools"] == [{"name": "tool-mine", "server": None}]
    assert (mine["runs"]["session"], mine["runs"]["tool"], mine["runs"]["count"]) == ([0], [0], [1])
    assert mine["runs"]["at"][0] % (15 * 60 * 1000) == 0
    everyone = _activity(client, world["owner"], f"{_ORGANIZATION}/activity/tools", **week)
    assert sorted(everyone["sessions"]["id"]) == ["s-colleague", "s-mine", "s-two"]
    refused = _get(client, world["member"], f"{API_ROOT}/traces/activity/tools")
    assert refused.status_code == status.HTTP_403_FORBIDDEN


@contextmanager
def _more_of_mine(db_session_factory: Callable[[], Session]) -> Iterator[tuple[Callable[..., None], datetime]]:
    """Adds spans to ``s-mine``, a ``Bash`` its agent reported unless told otherwise, and says when it began."""
    with db_session_factory() as session:
        call = session.scalars(select(TraceSpan).filter_by(trace_id="s-mine", kind="llm")).one()
        assert call.start_time is not None

        def add(span_id: str, **fields: Any) -> None:
            made: dict[str, Any] = {
                "kind": "tool", "origin": "otlp", "name": "execute_tool", "outcome": "ok", "tool_name": "Bash",
            } | fields  # fmt: skip
            session.add(TraceSpan(workspace_id=call.workspace_id, trace_id="s-mine", span_id=span_id, **made))

        yield add, call.start_time
        session.commit()


def _tools(client: TestClient, world: dict[str, str]) -> dict[tuple[str, str | None], int]:
    tools = _activity(client, world["member"], f"{_ORGANIZATION}/activity/tools")
    counted: dict[tuple[str, str | None], int] = {}
    for tool, count in zip(tools["runs"]["tool"], tools["runs"]["count"], strict=True):
        name, server = tools["tools"][tool]["name"], tools["tools"][tool]["server"]
        counted[(name, server)] = counted.get((name, server), 0) + count
    return counted


def test_a_tool_counts_when_it_ran_and_not_where_it_was_stopped(
    client: TestClient, world: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    with _more_of_mine(db_session_factory) as (add, started):
        add("ran", start_time=started)
        add("again", start_time=started)
        add("blocked", start_time=started, outcome="blocked")
        add("refused", start_time=started)
        add("said-no", kind="step", parent_span_id="refused", attributes={"otari.tool.decision": "reject"})
        add("said-yes", kind="step", parent_span_id="ran", attributes={"otari.tool.decision": "accept"})
        add("long-ago", start_time=started - timedelta(days=2))
        add("of-the-provider", tool_name="web_search", parent_span_id="llm-1")
        add("of-a-server", tool_name="mcp__linear__get_issue", start_time=started)
        add("by-the-gateway", tool_name="get_page", start_time=started, attributes={"otari.mcp.server": "notion"})

    assert _tools(client, world) == {
        ("Bash", None): 2,
        ("web_search", None): 1,
        ("mcp__linear__get_issue", "linear"): 1,
        ("get_page", "notion"): 1,
        ("tool-mine", None): 1,
    }


def test_a_tool_the_gateway_and_the_agent_both_stored_counts_once_and_as_the_agent_says(
    client: TestClient, world: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    with _more_of_mine(db_session_factory) as (add, started):
        at = {"start_time": started}
        # A client can give two calls one id.
        for number in (1, 2):
            add(f"asked-{number}", origin="gateway", tool_call_id="tc-twice", end_time=started)
            add(f"ran-{number}", tool_call_id="tc-twice", **at)
        add("asked-refused", origin="gateway", tool_name="Write", tool_call_id="tc-refused", **at)
        add("refused", tool_name="Write", tool_call_id="tc-refused", **at)
        add("said-no", kind="step", parent_span_id="refused", attributes={"otari.tool.decision": "reject"}, **at)
        add("asked-blocked", origin="gateway", tool_name="Edit", tool_call_id="tc-blocked", **at)
        add("blocked", tool_name="Edit", tool_call_id="tc-blocked", outcome="blocked", **at)
        add("asked-only", origin="gateway", tool_name="Read", tool_call_id="tc-asked", **at)
        add("not-its-run", kind="step", tool_call_id="tc-asked", **at)
        add("asked-with-no-id", origin="gateway", tool_name="Read", **at)

    assert _tools(client, world) == {("Bash", None): 2, ("Read", None): 2, ("tool-mine", None): 1}
