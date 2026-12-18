"""The runner's connection to a gateway, against a stub that answers the runner routes.

The events the link sends are checked against the gateway's own contract and lifecycle.
"""

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from click.testing import CliRunner
from pydantic import TypeAdapter

from gateway.models.remote import RemoteEventType, RemoteSessionState
from gateway.schemas.remote import RemoteEvent
from gateway.services.remote import next_session_state
from otari_agent.cli import cli as otari
from otari_agent.remote.fake import FakeAdapter
from otari_agent.remote.link import GatewayError, GatewayLink
from otari_agent.remote.projects import Project

_EVENT: TypeAdapter[RemoteEvent] = TypeAdapter(RemoteEvent)
_BASE_URL = "http://gateway.test"
_TIMEOUT = 10.0


class _Gateway:
    """Answers the runner routes as the gateway does and records, in order, what the runner sends."""

    def __init__(self, *, known_runner: str | None = None, register_status: int = 201) -> None:
        self.known_runner = known_runner
        self.register_status = register_status
        self.failures: list[Exception | int] = []
        self.queued: list[dict[str, Any]] = []
        self.registrations: list[tuple[str, dict[str, Any]]] = []
        self.received: list[tuple[str, str, Any]] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.failures:
            failure = self.failures.pop(0)
            if isinstance(failure, Exception):
                raise failure
            return httpx.Response(failure)
        path = request.url.path.removeprefix("/api/v1/remote")
        body: dict[str, Any] = json.loads(request.content) if request.content else {}
        if path == "/runners":
            self.registrations.append(("POST", body))
            return httpx.Response(self.register_status, json={"id": "rr_new"})
        if request.method == "PUT":
            self.registrations.append(("PUT", body))
            return httpx.Response(200 if path == f"/runners/{self.known_runner}" else 404, json={})
        if path.endswith("/poll"):
            await asyncio.sleep(0.01)
            commands, self.queued = self.queued, []
            return httpx.Response(200, json={"commands": commands})
        parts = path.split("/")
        if path.endswith("/events"):
            for event in body["events"]:
                self.received.append(("event", parts[4], event))
            return httpx.Response(200, json={"sequences": []})
        self.received.append(("ack", parts[6], body))
        return httpx.Response(200, json={})

    @property
    def events(self) -> list[dict[str, Any]]:
        return [item for kind, _, item in self.received if kind == "event"]

    def acks(self) -> dict[str, Any]:
        return {command_id: body for kind, command_id, body in self.received if kind == "ack"}

    def replay(self, session_id: str) -> RemoteSessionState:
        state = RemoteSessionState.CREATED
        events = [event for kind, sid, event in self.received if kind == "event" and sid == session_id]
        for sequence, event in enumerate(events, start=2):
            _EVENT.validate_python({**event, "schema_version": 1, "session_id": session_id, "sequence": sequence})
            state = next_session_state(state, RemoteEventType(event["type"]))
        return state


def _command(kind: str, command_id: str, session_id: str = "rs_one", **fields: Any) -> dict[str, Any]:
    return {"session_id": session_id, "command_id": command_id, "kind": kind, **fields}


async def _serve(link: GatewayLink, until: Callable[[], bool]) -> None:
    """Runs the link until ``until`` holds, then stops it as Ctrl-C would."""
    task = asyncio.create_task(link.run())
    async with asyncio.timeout(_TIMEOUT):
        while not until():
            if task.done():
                task.result()
            await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.fixture
def project(tmp_path: Path) -> Project:
    (tmp_path / "work").mkdir()
    return Project("demo", tmp_path / "work")


def _link(gateway: _Gateway, project: Project, state_path: Path, sleeps: list[float] | None = None) -> GatewayLink:
    async def sleep(seconds: float) -> None:
        if sleeps is not None:
            sleeps.append(seconds)

    client = httpx.AsyncClient(base_url=_BASE_URL, transport=httpx.MockTransport(gateway))
    return GatewayLink(
        client,
        label="laptop",
        projects={project.id: project},
        adapters=[FakeAdapter()],
        state_path=state_path,
        poll_wait=0.1,
        sleep=sleep,
    )


@pytest.mark.asyncio
async def test_a_session_started_from_the_gateway_runs_a_turn_and_reports_it_in_order(
    project: Project, tmp_path: Path
) -> None:
    gateway = _Gateway()
    gateway.queued = [
        _command("start", "cmd_start", project_id="demo", agent="fake"),
        _command("message", "cmd_hello", text="hello there"),
    ]
    link = _link(gateway, project, tmp_path / "runner.json")

    await _serve(link, lambda: any(event["type"] == "turn.completed" for event in gateway.events))

    assert gateway.acks() == {"cmd_start": {"status": "done"}, "cmd_hello": {"status": "done"}}
    order = [item["type"] if kind == "event" else f"ack {sid}" for kind, sid, item in gateway.received]
    assert order.index("ack cmd_start") == order.index("session.ready") + 1
    assert order.index("ack cmd_hello") == order.index("turn.started") + 1
    assert order[-2:] == ["turn.completed", "session.failed"]
    assert gateway.events[-1]["payload"] == {"error": "runner_stopped"}
    assert gateway.replay("rs_one") is RemoteSessionState.FAILED


@pytest.mark.asyncio
async def test_a_decision_from_the_gateway_answers_the_waiting_call_once(project: Project, tmp_path: Path) -> None:
    gateway = _Gateway()
    gateway.queued = [
        _command("start", "cmd_start", project_id="demo", agent="fake", mode="approval"),
        _command("message", "cmd_change", text="change: rm -rf build"),
    ]
    link = _link(gateway, project, tmp_path / "runner.json")

    decided = False

    def decide_once_asked() -> bool:
        nonlocal decided
        asked = [event for event in gateway.events if event["type"] == "approval.requested"]
        if asked and not decided:
            decided = True
            approval_id = asked[0]["payload"]["approval_id"]
            gateway.queued += [
                _command("approve", "cmd_approve", approval_id=approval_id),
                _command("deny", "cmd_deny", approval_id=approval_id),
                _command("set_mode", "cmd_plan", mode="plan"),
                _command("review", "cmd_review"),
            ]
        return {"cmd_approve", "cmd_deny", "cmd_plan", "cmd_review"} <= set(gateway.acks()) and any(
            event["type"] == "turn.completed" for event in gateway.events
        )

    await _serve(link, decide_once_asked)

    acks = gateway.acks()
    assert acks["cmd_approve"] == {"status": "done"}
    assert acks["cmd_deny"] == {"status": "failed", "error": "approval_not_pending"}
    assert acks["cmd_plan"] == {"status": "done"}
    assert acks["cmd_review"] == {"status": "failed", "error": "not_a_repository"}
    types = [event["type"] for event in gateway.events]
    assert types.index("approval.resolved") < types.index("tool.started")
    assert "session.mode_changed" in types
    reviewed = next(event for event in gateway.events if event["type"] == "workspace.reviewed")
    assert reviewed["payload"] == {"command_id": "cmd_review", "error": "not_a_repository"}


@pytest.mark.asyncio
async def test_a_restarted_runner_keeps_its_id_and_fails_the_sessions_it_no_longer_hosts(
    project: Project, tmp_path: Path
) -> None:
    state_path = tmp_path / "runner.json"
    state_path.write_text(json.dumps({"runners": {_BASE_URL: "rr_saved"}}))
    gateway = _Gateway(known_runner="rr_saved")
    gateway.queued = [
        _command("message", "cmd_lost", session_id="rs_old", text="still there?"),
        _command("interrupt", "cmd_stop", session_id="rs_old"),
        _command("close", "cmd_close", session_id="rs_old"),
    ]
    link = _link(gateway, project, state_path)

    await _serve(link, lambda: "cmd_close" in gateway.acks())

    assert link.runner_id == "rr_saved"
    assert [method for method, _ in gateway.registrations] == ["PUT"]
    assert gateway.acks() == {
        "cmd_lost": {"status": "failed", "error": "unknown_session"},
        "cmd_stop": {"status": "failed", "error": "unknown_session"},
        "cmd_close": {"status": "done"},
    }
    assert [(event["type"], event["payload"]) for event in gateway.events] == [
        ("session.failed", {"error": "session_lost"}),
        ("session.closed", {}),
    ]


@pytest.mark.asyncio
async def test_a_runner_the_gateway_forgot_registers_again_and_saves_its_new_id(
    project: Project, tmp_path: Path
) -> None:
    state_path = tmp_path / "runner.json"
    state_path.write_text(json.dumps({"runners": {_BASE_URL: "rr_gone", "https://other.test": "rr_other"}}))
    gateway = _Gateway(known_runner=None)
    link = _link(gateway, project, state_path)

    await _serve(link, lambda: link.runner_id is not None)

    assert [method for method, _ in gateway.registrations] == ["PUT", "POST"]
    assert gateway.registrations[1][1] == {
        "label": "laptop",
        "agents": link.runner.advertised_agents(),
        "projects": ["demo"],
    }
    assert json.loads(state_path.read_text()) == {"runners": {_BASE_URL: "rr_new", "https://other.test": "rr_other"}}


@pytest.mark.asyncio
async def test_the_runner_waits_out_an_unreachable_gateway(project: Project, tmp_path: Path) -> None:
    gateway = _Gateway()
    gateway.failures = [httpx.ConnectError("refused"), 503]
    sleeps: list[float] = []
    link = _link(gateway, project, tmp_path / "runner.json", sleeps)

    await _serve(link, lambda: link.runner_id is not None)

    assert link.runner_id == "rr_new"
    assert sleeps == [1.0, 2.0]


@pytest.mark.asyncio
async def test_a_start_this_runner_cannot_serve_fails_the_session(project: Project, tmp_path: Path) -> None:
    gateway = _Gateway()
    gateway.queued = [_command("start", "cmd_start", project_id="gone", agent="fake")]
    link = _link(gateway, project, tmp_path / "runner.json")

    await _serve(link, lambda: "cmd_start" in gateway.acks())

    assert gateway.acks() == {"cmd_start": {"status": "failed", "error": "unknown_project"}}
    assert gateway.events[0]["payload"] == {"error": "unknown_project"}
    assert gateway.replay("rs_one") is RemoteSessionState.FAILED


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "reason"), [(401, "did not accept"), (403, "remote:run"), (404, "not enabled")])
async def test_a_refused_registration_stops_the_runner_with_its_reason(
    project: Project, tmp_path: Path, status: int, reason: str
) -> None:
    link = _link(_Gateway(register_status=status), project, tmp_path / "runner.json")

    with pytest.raises(GatewayError, match=reason):
        await link.run()


def test_otari_runner_start_needs_a_runner_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OTARI_RUNNER_KEY", raising=False)

    result = CliRunner().invoke(otari, ["runner", "start"])

    assert result.exit_code != 0
    assert "OTARI_RUNNER_KEY" in result.output


@pytest.mark.parametrize("url", ["http://10.0.0.5:8000", "http://gateway.example"])
def test_otari_runner_start_will_not_send_its_key_in_the_clear_to_another_machine(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    monkeypatch.setenv("OTARI_RUNNER_KEY", "tk-not-a-real-key")

    result = CliRunner().invoke(otari, ["runner", "start", "--url", url])

    assert result.exit_code != 0
    assert "--allow-http" in result.output
    assert "tk-not-a-real-key" not in result.output
