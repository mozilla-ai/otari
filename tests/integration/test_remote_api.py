"""Otari Remote's HTTP API: clients drive sessions, runners claim commands and report events."""

import asyncio
import functools
import json
import subprocess
import threading
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.models.remote import RemoteCommand
from gateway.models.tenancy import User as TenancyUser
from gateway.services.remote import _service as remote_service
from gateway.services.remote._signals import SESSION_SIGNALS
from gateway.services.secret_box import generate_secret_key
from otari_agent.remote.client import RemoteClient, Transcript, attach, pick_agent, pick_runner

from .conftest import build_test_client, declared_test_providers, shared_test_config
from .remote_support import REMOTE, Member, ThroughTestClient, add_member, call, runner_link, until_state

PI = {
    "agent": "pi",
    "label": "Pi",
    "capabilities": {"interrupt": True, "steer": False, "resume": False, "approvals": False},
}
REGISTRATION = {"label": "laptop", "agents": [PI], "projects": ["prj_otari"]}


@pytest.fixture(scope="module")
def test_config(postgres_url: str) -> GatewayConfig:
    return shared_test_config(postgres_url, declared_test_providers()).model_copy(update={"remote_enabled": True})


@pytest.fixture(autouse=True)
def _content_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())


@pytest.fixture
def member(
    client: TestClient, signed_in_member: Callable[..., TenancyUser], db_session: Session
) -> Callable[[str], Member]:
    return functools.partial(add_member, client, signed_in_member, db_session)


def _runner(client: TestClient, member: Member) -> str:
    registered = client.post(f"{REMOTE}/runners", json=REGISTRATION, headers=member.run)
    assert registered.status_code == 201, registered.text
    return str(registered.json()["id"])


def _session(client: TestClient, member: Member, runner_id: str) -> str:
    created = client.post(
        f"{REMOTE}/sessions",
        json={"runner_id": runner_id, "project_id": "prj_otari", "agent": "pi"},
        headers=member.control,
    )
    assert created.status_code == 201, created.text
    return str(created.json()["id"])


def _poll(client: TestClient, member: Member, runner_id: str) -> list[dict[str, Any]]:
    polled = client.post(f"{REMOTE}/runners/{runner_id}/poll", headers=member.run)
    assert polled.status_code == 200, polled.text
    commands: list[dict[str, Any]] = polled.json()["commands"]
    return commands


def _report(client: TestClient, member: Member, runner_id: str, session_id: str, *events: dict[str, Any]) -> Any:
    return client.post(
        f"{REMOTE}/runners/{runner_id}/sessions/{session_id}/events", json={"events": list(events)}, headers=member.run
    )


def _ack(client: TestClient, member: Member, runner_id: str, command: dict[str, Any], **body: Any) -> Any:
    return client.post(
        f"{REMOTE}/runners/{runner_id}/sessions/{command['session_id']}/commands/{command['command_id']}/ack",
        json=body or {"status": "done"},
        headers=member.run,
    )


def _event(event_id: str, event_type: str, payload: dict[str, Any], turn_id: str | None = None) -> dict[str, Any]:
    return {
        "event_id": event_id,
        "type": event_type,
        "occurred_at": datetime.now(UTC).isoformat(),
        "turn_id": turn_id,
        "payload": payload,
    }


def _message(command_id: str, text: str) -> dict[str, str]:
    return {"command_id": command_id, "kind": "message", "text": text}


def _ready(client: TestClient, member: Member) -> tuple[str, str]:
    """A runner, and a session on it whose agent is up: (runner id, session id)."""
    runner_id = _runner(client, member)
    session_id = _session(client, member, runner_id)
    [start] = _poll(client, member, runner_id)
    assert _ack(client, member, runner_id, start).status_code == 200
    assert _report(client, member, runner_id, session_id, _event("evt_ready", "session.ready", {})).status_code == 200
    return runner_id, session_id


def test_a_message_round_trips_from_client_to_runner_and_back(
    client: TestClient, member: Callable[[str], Member]
) -> None:
    alice = member("alice@example.com")
    runner_id = _runner(client, alice)

    [listed] = client.get(f"{REMOTE}/runners", headers=alice.control).json()
    assert listed["id"] == runner_id
    assert listed["reachability"] == "online"
    assert listed["projects"] == ["prj_otari"]
    assert listed["agents"] == [PI]

    session_id = _session(client, alice, runner_id)
    [start] = _poll(client, alice, runner_id)
    assert start == {
        "session_id": session_id,
        "command_id": start["command_id"],
        "kind": "start",
        "project_id": "prj_otari",
        "agent": "pi",
        "model": None,
        "mode": "auto",
        "text": None,
        "approval_id": None,
    }
    assert _poll(client, alice, runner_id) == []
    assert _ack(client, alice, runner_id, start).json()["status"] == "done"
    assert _report(client, alice, runner_id, session_id, _event("evt_ready", "session.ready", {})).json() == {
        "sequences": [2]
    }

    sent = client.post(
        f"{REMOTE}/sessions/{session_id}/commands", json=_message("cmd_first01", "Run the tests"), headers=alice.control
    )
    assert sent.status_code == 202, sent.text
    assert sent.json()["status"] == "queued"
    [message] = _poll(client, alice, runner_id)
    assert (message["kind"], message["text"]) == ("message", "Run the tests")
    turn = "turn_1"
    reported = _report(
        client,
        alice,
        runner_id,
        session_id,
        _event("evt_t1", "turn.started", {"command_id": "cmd_first01", "text": "Run the tests"}, turn),
        _event("evt_m1", "agent.message", {"message_id": "msg_1", "text": "All tests pass."}, turn),
        _event("evt_c1", "turn.completed", {}, turn),
    )
    assert reported.json() == {"sequences": [3, 4, 5]}
    assert _ack(client, alice, runner_id, message).json()["status"] == "done"

    page = client.get(f"{REMOTE}/sessions/{session_id}/events", params={"after": 3}, headers=alice.control).json()
    assert page["last_sequence"] == 5
    assert [(event["sequence"], event["type"]) for event in page["events"]] == [
        (4, "agent.message"),
        (5, "turn.completed"),
    ]
    assert page["events"][0]["payload"] == {"message_id": "msg_1", "text": "All tests pass."}
    snapshot = client.get(f"{REMOTE}/sessions/{session_id}", headers=alice.control).json()
    assert (snapshot["state"], snapshot["runner_reachability"]) == ("ready", "online")


def test_a_signed_in_member_drives_sessions_without_a_key(client: TestClient, member: Callable[[str], Member]) -> None:
    alice = member("alice@example.com")
    runner_id = _runner(client, alice)

    created = client.post(f"{REMOTE}/sessions", json={"runner_id": runner_id, "project_id": "prj_otari", "agent": "pi"})

    assert created.status_code == 201, created.text
    assert [session["id"] for session in client.get(f"{REMOTE}/sessions").json()] == [created.json()["id"]]


def test_each_side_takes_only_its_own_scope_and_never_the_master_key(
    client: TestClient, member: Callable[[str], Member], master_key_header: dict[str, str]
) -> None:
    alice = member("alice@example.com")
    runner_id = _runner(client, alice)
    client.cookies.clear()

    assert client.get(f"{REMOTE}/sessions", headers=alice.run).status_code == 403
    assert client.post(f"{REMOTE}/runners", json=REGISTRATION, headers=alice.control).status_code == 403
    assert client.post(f"{REMOTE}/runners/{runner_id}/poll", headers=alice.control).status_code == 403
    assert client.get(f"{REMOTE}/sessions", headers=master_key_header).status_code == 401
    assert client.post(f"{REMOTE}/runners", json=REGISTRATION, headers=master_key_header).status_code == 401
    assert client.get(f"{REMOTE}/sessions").status_code == 401


def test_another_member_can_neither_see_nor_drive_a_session(
    client: TestClient, member: Callable[[str], Member]
) -> None:
    alice = member("alice@example.com")
    runner_id, session_id = _ready(client, alice)
    bob = member("bob@example.com")
    bob_runner = _runner(client, bob)
    client.cookies.clear()

    assert client.get(f"{REMOTE}/sessions/{session_id}", headers=bob.control).status_code == 404
    assert client.get(f"{REMOTE}/sessions/{session_id}/events", headers=bob.control).status_code == 404
    sent = client.post(
        f"{REMOTE}/sessions/{session_id}/commands", json=_message("cmd_intruder", "rm -rf"), headers=bob.control
    )
    assert sent.status_code == 404
    on_alices_runner = {"runner_id": runner_id, "project_id": "prj_otari", "agent": "pi"}
    assert client.post(f"{REMOTE}/sessions", json=on_alices_runner, headers=bob.control).status_code == 404
    assert client.post(f"{REMOTE}/runners/{runner_id}/poll", headers=bob.run).status_code == 404
    ready = _event("evt_spoof", "session.ready", {})
    assert _report(client, bob, runner_id, session_id, ready).status_code == 404
    assert _report(client, bob, bob_runner, session_id, ready).status_code == 404
    assert client.get(f"{REMOTE}/sessions", headers=bob.control).json() == []
    assert [runner["id"] for runner in client.get(f"{REMOTE}/runners", headers=bob.control).json()] == [bob_runner]


def test_a_session_needs_a_project_and_agent_its_runner_offers(
    client: TestClient, member: Callable[[str], Member]
) -> None:
    alice = member("alice@example.com")
    runner_id = _runner(client, alice)

    for body in (
        {"runner_id": runner_id, "project_id": "prj_elsewhere", "agent": "pi"},
        {"runner_id": runner_id, "project_id": "prj_otari", "agent": "claude"},
    ):
        refused = client.post(f"{REMOTE}/sessions", json=body, headers=alice.control)
        assert refused.status_code == 422
        assert refused.json()["code"] == "remote_session_refused"


def test_one_turn_at_a_time_and_a_resent_command_is_queued_once(
    client: TestClient, member: Callable[[str], Member]
) -> None:
    alice = member("alice@example.com")
    runner_id, session_id = _ready(client, alice)
    commands = f"{REMOTE}/sessions/{session_id}/commands"

    first = client.post(commands, json=_message("cmd_first01", "Run the tests"), headers=alice.control)
    again = client.post(commands, json=_message("cmd_first01", "Run the tests"), headers=alice.control)
    second = client.post(commands, json=_message("cmd_second1", "And lint"), headers=alice.control)
    reused = client.post(commands, json=_message("cmd_first01", "Something else"), headers=alice.control)

    assert again.status_code == 202
    assert again.json() == first.json()
    assert (second.status_code, second.json()["code"]) == (409, "remote_session_busy")
    assert (reused.status_code, reused.json()["code"]) == (409, "remote_command_id_reused")
    assert [command["command_id"] for command in _poll(client, alice, runner_id)] == ["cmd_first01"]


def test_interrupt_and_close_follow_the_session_state(client: TestClient, member: Callable[[str], Member]) -> None:
    alice = member("alice@example.com")
    runner_id, session_id = _ready(client, alice)
    commands = f"{REMOTE}/sessions/{session_id}/commands"

    idle = client.post(commands, json={"command_id": "cmd_stop0001", "kind": "interrupt"}, headers=alice.control)
    assert (idle.status_code, idle.json()["code"]) == (409, "remote_command_refused")

    client.post(commands, json=_message("cmd_first01", "Run the tests"), headers=alice.control)
    started = _event("evt_t1", "turn.started", {"command_id": "cmd_first01", "text": "Run the tests"}, "turn_1")
    _report(client, alice, runner_id, session_id, started)
    running = client.post(commands, json={"command_id": "cmd_stop0002", "kind": "interrupt"}, headers=alice.control)
    close = client.post(commands, json={"command_id": "cmd_close001", "kind": "close"}, headers=alice.control)

    assert running.status_code == 202
    assert close.status_code == 202
    assert [command["kind"] for command in _poll(client, alice, runner_id)] == ["message", "interrupt", "close"]


def test_a_review_is_queued_once_and_one_at_a_time(client: TestClient, member: Callable[[str], Member]) -> None:
    alice = member("alice@example.com")
    runner_id, session_id = _ready(client, alice)
    commands = f"{REMOTE}/sessions/{session_id}/commands"

    first = client.post(commands, json={"command_id": "cmd_review01", "kind": "review"}, headers=alice.control)
    again = client.post(commands, json={"command_id": "cmd_review01", "kind": "review"}, headers=alice.control)
    second = client.post(commands, json={"command_id": "cmd_review02", "kind": "review"}, headers=alice.control)
    assert first.status_code == 202, first.text
    assert again.json() == first.json()
    assert (second.status_code, second.json()["code"]) == (409, "remote_command_refused")

    [review] = _poll(client, alice, runner_id)
    assert review["kind"] == "review"
    invalid = {"command_id": "cmd_review01", "head": "not-a-commit"}
    assert (
        _report(client, alice, runner_id, session_id, _event("evt_bad", "workspace.reviewed", invalid)).status_code
        == 422
    )
    reviewed = {
        "command_id": "cmd_review01",
        "branch": "main",
        "files": [{"path": "app.py", "status": "modified", "insertions": 1, "deletions": 0}],
        "diff": "+x = 2\n",
    }
    assert (
        _report(client, alice, runner_id, session_id, _event("evt_rev", "workspace.reviewed", reviewed)).status_code
        == 200
    )
    assert _ack(client, alice, runner_id, review).json()["status"] == "done"

    page = client.get(f"{REMOTE}/sessions/{session_id}/events", params={"after": 2}, headers=alice.control).json()
    assert [event["type"] for event in page["events"]] == ["workspace.reviewed"]
    assert page["events"][0]["payload"]["files"][0]["path"] == "app.py"
    assert client.get(f"{REMOTE}/sessions/{session_id}", headers=alice.control).json()["state"] == "ready"
    next_review = client.post(commands, json={"command_id": "cmd_review02", "kind": "review"}, headers=alice.control)
    assert next_review.status_code == 202

    client.post(commands, json={"command_id": "cmd_close001", "kind": "close"}, headers=alice.control)
    _report(client, alice, runner_id, session_id, _event("evt_closed", "session.closed", {}))
    closed = client.post(commands, json={"command_id": "cmd_review03", "kind": "review"}, headers=alice.control)
    assert (closed.status_code, closed.json()["code"]) == (409, "remote_command_refused")


def test_a_runner_answers_each_claimed_command_once(client: TestClient, member: Callable[[str], Member]) -> None:
    alice = member("alice@example.com")
    runner_id, session_id = _ready(client, alice)
    client.post(
        f"{REMOTE}/sessions/{session_id}/commands", json=_message("cmd_first01", "Run the tests"), headers=alice.control
    )
    queued = {"session_id": session_id, "command_id": "cmd_first01"}
    assert _ack(client, alice, runner_id, queued).status_code == 409

    [message] = _poll(client, alice, runner_id)
    failed = _ack(client, alice, runner_id, message, status="failed", error="session_busy")
    late = _ack(client, alice, runner_id, message)

    assert (failed.json()["status"], failed.json()["error"]) == ("failed", "session_busy")
    assert late.json() == failed.json()
    resent = client.post(
        f"{REMOTE}/sessions/{session_id}/commands", json=_message("cmd_first01", "Run the tests"), headers=alice.control
    )
    assert resent.json()["status"] == "failed"


def test_a_message_is_sealed_at_rest(client: TestClient, member: Callable[[str], Member], db_session: Session) -> None:
    alice = member("alice@example.com")
    _, session_id = _ready(client, alice)
    client.post(
        f"{REMOTE}/sessions/{session_id}/commands",
        json=_message("cmd_secret1", "The deploy token is hunter2"),
        headers=alice.control,
    )

    stored = db_session.scalars(select(RemoteCommand.sealed_text).where(RemoteCommand.command_id == "cmd_secret1"))
    [sealed] = stored.all()
    assert sealed is not None
    assert b"hunter2" not in sealed


@pytest.fixture
def remote_off(test_config: GatewayConfig) -> Generator[TestClient]:
    yield from build_test_client(test_config.model_copy(update={"remote_enabled": False}))


def test_with_remote_off_the_api_is_not_served(remote_off: TestClient) -> None:
    assert remote_off.get(f"{REMOTE}/sessions").status_code == 404
    assert remote_off.post(f"{REMOTE}/runners", json=REGISTRATION).status_code == 404
    assert "remote" not in remote_off.get(f"{API_ROOT}/bootstrap").json()["surfaces"]


def test_the_dashboard_offers_remote_only_where_it_is_on(client: TestClient) -> None:
    assert "remote" in client.get(f"{API_ROOT}/bootstrap").json()["surfaces"]


def _stream(
    client: TestClient,
    member: Member,
    session_id: str,
    *,
    headers: dict[str, str] | None = None,
    **params: Any,
) -> list[tuple[int, dict[str, Any]]]:
    """Each Server-Sent Event as (id, event), read until the gateway ends the stream."""
    received: list[tuple[int, dict[str, Any]]] = []
    path = f"{REMOTE}/sessions/{session_id}/events/stream"
    with client.stream("GET", path, params=params, headers={**member.control, **(headers or {})}) as response:
        assert response.status_code == 200, response.read()
        assert response.headers["content-type"].startswith("text/event-stream")
        fields: dict[str, str] = {}
        for line in response.iter_lines():
            if line.startswith(("id: ", "data: ")):
                name, _, value = line.partition(": ")
                fields[name] = value
            elif not line and fields:
                received.append((int(fields["id"]), json.loads(fields["data"])))
                fields = {}
    return received


def _turn(turn: str, command_id: str) -> list[dict[str, Any]]:
    return [
        _event(f"evt_{turn}_s", "turn.started", {"command_id": command_id, "text": "Run the tests"}, turn),
        _event(f"evt_{turn}_d", "agent.message.delta", {"message_id": f"msg_{turn}", "text": "All "}, turn),
        _event(f"evt_{turn}_m", "agent.message", {"message_id": f"msg_{turn}", "text": "All tests pass."}, turn),
        _event(f"evt_{turn}_c", "turn.completed", {}, turn),
    ]


def test_a_stream_replays_a_closed_session_and_resumes_after_the_last_event_id(
    client: TestClient, member: Callable[[str], Member]
) -> None:
    alice = member("alice@example.com")
    runner_id, session_id = _ready(client, alice)
    _report(client, alice, runner_id, session_id, *_turn("turn_1", "cmd_first01"))
    _report(client, alice, runner_id, session_id, _event("evt_closed", "session.closed", {}))

    replayed = _stream(client, alice, session_id)
    resumed = _stream(client, alice, session_id, headers={"Last-Event-ID": "4"}, after=2)

    assert [sequence for sequence, _ in replayed] == [1, 2, 3, 4, 5, 6, 7]
    assert [event["sequence"] for _, event in replayed] == [1, 2, 3, 4, 5, 6, 7]
    assert [event["type"] for _, event in replayed][-2:] == ["turn.completed", "session.closed"]
    assert replayed[4][1]["payload"] == {"message_id": "msg_turn_1", "text": "All tests pass."}
    assert resumed == replayed[4:]
    assert _stream(client, alice, session_id, after=7) == []


def test_two_clients_following_one_session_see_the_same_events_as_they_arrive(
    client: TestClient, member: Callable[[str], Member], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The test client hands a streamed body over only once it ends, so the followers are known to be
    open by their watching the session, and the session closes to end them.
    """
    monkeypatch.setattr(remote_service, "STREAM_MAX_S", 10.0)
    watching = threading.Semaphore(0)
    watch = SESSION_SIGNALS.watch

    @contextmanager
    def counted(session_id: str) -> Iterator[asyncio.Event]:
        with watch(session_id) as woken:
            watching.release()
            yield woken

    monkeypatch.setattr(SESSION_SIGNALS, "watch", counted)
    alice = member("alice@example.com")
    runner_id, session_id = _ready(client, alice)

    with ThreadPoolExecutor(max_workers=2) as pool:
        followers = [pool.submit(_stream, client, alice, session_id) for _ in range(2)]
        assert watching.acquire(timeout=10) and watching.acquire(timeout=10)
        _report(client, alice, runner_id, session_id, *_turn("turn_1", "cmd_first01"))
        _report(client, alice, runner_id, session_id, _event("evt_closed", "session.closed", {}))
        phone, laptop = (follower.result(timeout=15) for follower in followers)

    assert phone == laptop
    assert [sequence for sequence, _ in phone] == [1, 2, 3, 4, 5, 6, 7]


def test_only_the_owner_follows_a_session_and_only_with_the_control_scope(
    client: TestClient, member: Callable[[str], Member]
) -> None:
    alice = member("alice@example.com")
    _, session_id = _ready(client, alice)
    bob = member("bob@example.com")
    path = f"{REMOTE}/sessions/{session_id}/events/stream"

    assert client.get(path, headers=bob.control).status_code == 404
    assert client.get(path, headers=alice.run).status_code == 403
    assert client.get(path, headers={**alice.control, "Last-Event-ID": "not-a-sequence"}).status_code == 422


@pytest.mark.asyncio
async def test_otari_runner_start_serves_a_clients_session_and_keeps_its_id_across_restarts(
    client: TestClient, member: Callable[[str], Member], tmp_path: Path
) -> None:
    carol = member("carol@example.com")
    bridge = ThroughTestClient(client)
    link = runner_link(client, carol, tmp_path, bridge)
    serving = asyncio.create_task(link.run())
    async with asyncio.timeout(15):
        while link.runner_id is None:
            await asyncio.sleep(0.01)
    runner_id = link.runner_id

    created = await call(
        client,
        "POST",
        f"{REMOTE}/sessions",
        carol,
        json={"runner_id": runner_id, "project_id": "prj_otari", "agent": "fake"},
    )
    assert created.status_code == 201, created.text
    session_id = created.json()["id"]
    await until_state(client, carol, session_id, "ready")
    sent = await call(
        client, "POST", f"{REMOTE}/sessions/{session_id}/commands", carol, json=_message("cmd_hello01", "hello there")
    )
    assert sent.status_code == 202, sent.text

    async with asyncio.timeout(15):
        while (events := await until_state(client, carol, session_id, "ready"))[-1]["type"] != "turn.completed":
            await asyncio.sleep(0.05)
    types = [event["type"] for event in events]
    assert types[:3] == ["session.created", "session.ready", "turn.started"]
    assert types[-2:] == ["agent.message", "turn.completed"]
    assert {event["type"] for event in events[3:-2]} == {"agent.message.delta"}
    assert events[-2]["payload"]["text"] == "You said: hello there"
    resent = await call(
        client, "POST", f"{REMOTE}/sessions/{session_id}/commands", carol, json=_message("cmd_hello01", "hello there")
    )
    assert resent.json()["status"] == "done"

    serving.cancel()
    with pytest.raises(asyncio.CancelledError):
        await serving
    stopped = await until_state(client, carol, session_id, "failed")
    assert stopped[-1]["payload"] == {"error": "runner_stopped"}
    await bridge.drained()

    restarted = runner_link(client, carol, tmp_path, bridge)
    serving = asyncio.create_task(restarted.run())
    closed = await call(
        client,
        "POST",
        f"{REMOTE}/sessions/{session_id}/commands",
        carol,
        json={"command_id": "cmd_close01", "kind": "close"},
    )
    assert closed.status_code == 202, closed.text
    await until_state(client, carol, session_id, "closed")
    assert restarted.runner_id == runner_id
    runners = (await call(client, "GET", f"{REMOTE}/runners", carol)).json()
    assert [(runner["id"], runner["reachability"]) for runner in runners] == [(runner_id, "online")]
    serving.cancel()
    with pytest.raises(asyncio.CancelledError):
        await serving


@pytest.mark.asyncio
async def test_otari_remote_drives_a_session_on_a_runner_through_the_gateway(
    client: TestClient, member: Callable[[str], Member], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The test client hands a streamed body over only once it ends, so streams end every half second
    and the terminal client reconnects from the last event it showed.
    """
    monkeypatch.setattr(remote_service, "STREAM_MAX_S", 0.5)
    carol = member("carol@example.com")
    link = runner_link(client, carol, tmp_path, ThroughTestClient(client))
    subprocess.run(["git", "init", "-q"], cwd=tmp_path / "work", check=True)
    (tmp_path / "work" / "plan.md").write_text("draft\n")
    serving = asyncio.create_task(link.run())
    async with asyncio.timeout(15):
        while link.runner_id is None:
            await asyncio.sleep(0.01)
    terminal = RemoteClient(
        httpx.AsyncClient(
            base_url=str(client.base_url),
            headers={"Authorization": carol.control[API_KEY_HEADER]},
            transport=ThroughTestClient(client),
        )
    )
    shown: list[str] = []
    transcript = Transcript(lambda text="", nl=True: shown.append(text + ("\n" if nl else "")))

    async def typed() -> Any:
        yield "hello there\n"
        yield "/review\n"
        yield "change: rm -rf build\n"
        async with asyncio.timeout(15):
            while transcript.approval is None:
                await asyncio.sleep(0.05)
        yield "/approve\n"
        yield "/close\n"

    runner = pick_runner(await terminal.runners(), "prj_otari", None)
    session = await terminal.create(runner["id"], "prj_otari", pick_agent(runner, None), None)
    await asyncio.wait_for(attach(terminal, session["id"], typed(), transcript), 30)

    screen = "".join(shown)
    assert screen.startswith(f"[session {session['id']}: fake in prj_otari, approval mode]\n[ready]\n")
    assert "> hello there\nYou said: hello there\n" in screen
    assert "[review: 1 file changed on " in screen
    assert "]\n  ? plan.md\n" in screen
    assert "[bash wants to run: rm -rf build. /approve or /deny]\n" in screen
    assert "[approved]\n[bash rm -rf build]\n" in screen
    assert "You said: change: rm -rf build\n" in screen
    assert screen.endswith("[closed]\n")
    assert (await terminal.session(session["id"]))["state"] == "closed"
    serving.cancel()
    with pytest.raises(asyncio.CancelledError):
        await serving
