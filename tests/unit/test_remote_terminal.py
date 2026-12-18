"""`otari remote`, the terminal client, against a stub gateway that streams one simulated session."""

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from click.testing import CliRunner

from otari_agent.cli import cli as otari
from otari_agent.remote.client import ClientError, RemoteClient, Transcript, attach, pick_agent, pick_runner, plain

_SESSION = "rs_term"
_TIMEOUT = 10.0


class _Gateway:
    """One session whose agent answers each message after ``delay`` seconds, unless interrupted.

    A stream ends after ``per_stream`` events, as the gateway's own streams end, so clients reconnect.
    """

    def __init__(self, *, delay: float = 0.0, per_stream: int = 1000) -> None:
        self.delay = delay
        self.per_stream = per_stream
        self.events: list[dict[str, Any]] = []
        self.commands: list[tuple[str, str | None, int]] = []
        self.cursors: list[int] = []
        self.changed = asyncio.Condition()
        self.turn: asyncio.Task[None] | None = None
        self.decisions: dict[str, asyncio.Future[str]] = {}
        self.decided: list[dict[str, Any]] = []
        self.review: dict[str, Any] = {"error": "not_a_repository"}
        self._record("session.created", {"agent": "fake", "project_id": "demo", "mode": "approval"})
        self._record("session.ready", {})

    def _record(self, event_type: str, payload: dict[str, Any], turn_id: str | None = None) -> None:
        sequence = len(self.events) + 1
        self.events.append(
            {"sequence": sequence, "session_id": _SESSION, "type": event_type, "turn_id": turn_id, "payload": payload}
        )

    async def record(self, event_type: str, payload: dict[str, Any], turn_id: str | None = None) -> None:
        async with self.changed:
            self._record(event_type, payload, turn_id)
            self.changed.notify_all()

    async def _answer(self, command_id: str, text: str) -> None:
        turn = f"turn_{command_id}"
        await self.record("turn.started", {"command_id": command_id, "text": text}, turn)
        try:
            if text.startswith("change:"):
                approval_id = f"apr_{command_id}"
                self.decisions[approval_id] = asyncio.get_running_loop().create_future()
                asked = {"approval_id": approval_id, "tool": "bash", "summary": text.removeprefix("change:").strip()}
                await self.record("approval.requested", {**asked, "expires_at": "2026-12-17T10:05:00Z"}, turn)
                outcome = await self.decisions[approval_id]
                await self.record("approval.resolved", {"approval_id": approval_id, "outcome": outcome}, turn)
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            await self.record("turn.interrupted", {}, turn)
            return
        message = {"message_id": f"msg_{command_id}"}
        await self.record("agent.message.delta", {**message, "text": "You said: "}, turn)
        await self.record("agent.message.delta", {**message, "text": text}, turn)
        await self.record("agent.message", {**message, "text": f"You said: {text}"}, turn)
        await self.record("turn.completed", {}, turn)

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/api/v1/remote")
        if not path.startswith(f"/sessions/{_SESSION}/"):
            return httpx.Response(404, json={"detail": "Session not found"})
        if path.endswith("/events/stream"):
            cursor = int(request.headers.get("Last-Event-ID", "0"))
            self.cursors.append(cursor)
            return httpx.Response(200, content=self._stream(cursor), headers={"content-type": "text/event-stream"})
        if path.endswith("/commands"):
            body = json.loads(request.content)
            self.commands.append((body["kind"], body.get("text"), len(self.events)))
            if body["kind"] == "message":
                if self.turn is not None and not self.turn.done():
                    return httpx.Response(409, json={"detail": "A turn is running or queued"})
                self.turn = asyncio.create_task(self._answer(body["command_id"], body["text"]))
            elif body["kind"] == "interrupt" and self.turn is not None:
                self.turn.cancel()
            elif body["kind"] == "close":
                await self.record("session.closed", {})
            elif body["kind"] == "review":
                await self.record("workspace.reviewed", {"command_id": body["command_id"], **self.review})
            elif body["kind"] in ("approve", "deny", "set_mode"):
                self.decided.append(body)
                decision = self.decisions.get(body.get("approval_id", ""))
                if decision is not None and not decision.done():
                    decision.set_result("approved" if body["kind"] == "approve" else "denied")
            return httpx.Response(202, json={"command_id": body["command_id"], "status": "queued"})
        return httpx.Response(404, json={"detail": "Session not found"})

    async def _stream(self, cursor: int) -> AsyncIterator[bytes]:
        sent = 0
        while sent < self.per_stream:
            async with self.changed:
                await self.changed.wait_for(lambda: len(self.events) > cursor)
                fresh = self.events[cursor:]
            for event in fresh[: self.per_stream - sent]:
                yield f"id: {event['sequence']}\ndata: {json.dumps(event)}\n\n".encode()
                cursor, sent = event["sequence"], sent + 1
                if event["type"] == "session.closed":
                    return


class _Screen:
    def __init__(self) -> None:
        self.text = ""

    def __call__(self, message: str = "", nl: bool = True) -> None:
        self.text += message + ("\n" if nl else "")


async def _typed(*lines: str, pause: float = 0.0, then: asyncio.Event | None = None) -> AsyncIterator[str]:
    for line in lines:
        await asyncio.sleep(pause)
        yield line + "\n"
    if then is not None:
        await then.wait()


def _client(gateway: _Gateway) -> RemoteClient:
    return RemoteClient(httpx.AsyncClient(base_url="http://gw.test", transport=httpx.MockTransport(gateway)))


async def _attached(gateway: _Gateway, lines: AsyncIterator[str], **kwargs: Any) -> str:
    screen = _Screen()
    await asyncio.wait_for(attach(_client(gateway), _SESSION, lines, Transcript(screen), **kwargs), _TIMEOUT)
    return screen.text


@pytest.mark.asyncio
async def test_a_message_is_answered_and_input_ending_detaches_once_it_is() -> None:
    gateway = _Gateway()

    screen = await _attached(gateway, _typed("hello"))

    assert screen == "[session rs_term: fake in demo, approval mode]\n[ready]\n> hello\nYou said: hello\n"
    assert [kind for kind, _, _ in gateway.commands] == ["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("typed", "outcome"), [("/approve", "approved"), ("/deny", "denied")])
async def test_a_waiting_tool_call_is_answered_from_the_terminal(typed: str, outcome: str) -> None:
    gateway = _Gateway()
    screen = _Screen()
    transcript = Transcript(screen)

    async def lines() -> AsyncIterator[str]:
        yield "change: rm -rf build\n"
        async with asyncio.timeout(_TIMEOUT):
            while transcript.approval is None:
                await asyncio.sleep(0.01)
        yield typed + "\n"

    await asyncio.wait_for(attach(_client(gateway), _SESSION, lines(), transcript), _TIMEOUT)

    [asked] = gateway.decisions
    assert [(body["kind"], body["approval_id"]) for body in gateway.decided] == [(typed.removeprefix("/"), asked)]
    assert "[bash wants to run: rm -rf build. /approve or /deny]\n" in screen.text
    assert f"[{outcome}]\n" in screen.text
    assert transcript.approval is None


@pytest.mark.asyncio
async def test_approve_with_nothing_waiting_and_mode_switches_are_checked_before_sending() -> None:
    gateway = _Gateway()

    screen = await _attached(gateway, _typed("/approve", "/mode nope", "/mode plan"))

    assert "[no tool call is waiting for a decision]\n" in screen
    assert "[/mode takes approval, plan or auto]\n" in screen
    assert gateway.decided == [{"command_id": gateway.decided[0]["command_id"], "kind": "set_mode", "mode": "plan"}]


@pytest.mark.asyncio
async def test_lines_typed_during_a_turn_wait_for_it_and_close_ends_the_session() -> None:
    gateway = _Gateway(delay=0.3)

    screen = await _attached(gateway, _typed("one", "two", "/close", pause=0.05))

    assert [(kind, text) for kind, text, _ in gateway.commands] == [
        ("message", "one"),
        ("message", "two"),
        ("close", None),
    ]
    sent_two_after = gateway.commands[1][2]
    assert gateway.events[sent_two_after - 1]["type"] == "turn.completed"
    assert screen.count("[sent when the turn ends]") == 2
    assert screen.endswith("> two\nYou said: two\n[closed]\n")


@pytest.mark.asyncio
async def test_an_interrupt_stops_a_running_turn_and_a_second_one_detaches() -> None:
    gateway = _Gateway(delay=30)
    interrupts: asyncio.Queue[None] = asyncio.Queue()
    forever = asyncio.Event()

    async def press_ctrl_c() -> None:
        while not any(event["type"] == "turn.started" for event in gateway.events):
            await asyncio.sleep(0.01)
        interrupts.put_nowait(None)
        while not any(event["type"] == "turn.interrupted" for event in gateway.events):
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        interrupts.put_nowait(None)

    pressing = asyncio.create_task(press_ctrl_c())
    screen = await _attached(gateway, _typed("long", then=forever), interrupts=interrupts)
    await pressing

    assert [kind for kind, _, _ in gateway.commands] == ["message", "interrupt"]
    assert screen.endswith("> long\n[interrupted]\n")


@pytest.mark.asyncio
async def test_following_reconnects_from_the_last_event_it_showed() -> None:
    gateway = _Gateway(per_stream=2)

    screen = await _attached(gateway, _typed("hello", "/close"))

    assert gateway.cursors[:4] == [0, 2, 4, 6]
    assert screen.count("You said: hello") == 1
    assert screen.endswith("[closed]\n")


@pytest.mark.asyncio
async def test_following_a_session_that_is_not_yours_stops_with_the_gateways_reason() -> None:
    gateway = _Gateway()

    with pytest.raises(ClientError, match="Session not found"):
        async for _ in _client(gateway).follow("rs_other"):
            pass


_REVIEW = {
    "branch": "main",
    "head": "0123456789abcdef0123456789abcdef01234567",
    "files": [
        {"path": "app.py", "status": "modified", "insertions": 1, "deletions": 1},
        {"path": "new\x1b[2J.py", "status": "renamed", "previous_path": "old.py", "insertions": 0, "deletions": 0},
        {"path": "notes.txt", "status": "untracked"},
    ],
    "more_files": 2,
    "diff": "--- a/app.py\n+++ b/app.py\n-x = 1\n+x = 2\x1b]52;c;cGF5bG9hZA==\x07\n",
    "diff_truncated": True,
}


@pytest.mark.asyncio
async def test_a_review_shows_the_files_and_the_diff_it_asked_for() -> None:
    gateway = _Gateway()
    gateway.review = _REVIEW

    screen = await _attached(gateway, _typed("/review"))

    assert screen.endswith(
        "[review: 5 files changed on main at 0123456789ab]\n"
        "  M app.py +1 -1\n"
        "  R old.py -> new[2J.py +0 -0\n"
        "  ? notes.txt\n"
        "[and 2 more files]\n"
        "--- a/app.py\n+++ b/app.py\n-x = 1\n+x = 2]52;c;cGF5bG9hZA==\n"
        "[the diff stops here: it is longer than a review carries]\n"
    )
    assert [kind for kind, _, _ in gateway.commands] == ["review"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("review", "shown"),
    [
        (_REVIEW, "[review: 5 files changed on main at 0123456789ab. /review shows them]\n"),
        ({"branch": "main", "files": [], "diff": ""}, "[review: no changes on main]\n"),
        ({"error": "not_a_repository"}, "[the review failed: not_a_repository]\n"),
    ],
)
async def test_a_review_another_client_asked_for_shows_as_one_line(review: dict[str, Any], shown: str) -> None:
    screen = _Screen()

    Transcript(screen).show({"type": "workspace.reviewed", "payload": {"command_id": "cmd_other_01", **review}})

    assert screen.text == shown


def test_agent_text_cannot_drive_the_terminal() -> None:
    screen = _Screen()
    transcript = Transcript(screen)

    transcript.show(
        {
            "type": "agent.message",
            "payload": {"message_id": "msg_1", "text": "safe\x1b]52;c;cGF5bG9hZA==\x07\r‮evil\x1b[2J"},
        }
    )

    assert screen.text == "safe]52;c;cGF5bG9hZA==evil[2J\n"
    assert plain("tab\tand\nnewline") == "tab\tand\nnewline"


def _runner(
    runner_id: str,
    reachability: str,
    *,
    projects: tuple[str, ...] = ("demo",),
    agents: tuple[str, ...] = ("fake", "pi"),
) -> dict[str, Any]:
    return {
        "id": runner_id,
        "label": runner_id,
        "reachability": reachability,
        "projects": list(projects),
        "agents": [{"agent": agent, "label": agent} for agent in agents],
    }


def test_a_session_starts_on_the_one_online_runner_offering_the_project() -> None:
    runners = [
        _runner("rn_laptop", "online"),
        _runner("rn_old", "offline"),
        _runner("rn_other", "online", projects=("web",)),
    ]

    chosen = pick_runner(runners, "demo", None)

    assert chosen["id"] == "rn_laptop"
    assert pick_agent(chosen, None) == "pi"
    assert pick_agent(chosen, "fake") == "fake"
    with pytest.raises(ClientError, match="does not offer codex"):
        pick_agent(chosen, "codex")


@pytest.mark.parametrize(
    ("runners", "reason"),
    [
        ([_runner("rn_a", "online"), _runner("rn_b", "online")], "--runner"),
        ([_runner("rn_old", "offline")], "offline: rn_old"),
        ([], "Start `otari runner`"),
        ([_runner("rn_a", "online", agents=("fake",))], "No online runner"),
    ],
)
def test_no_runner_is_guessed_when_none_or_several_could_serve(runners: list[dict[str, Any]], reason: str) -> None:
    with pytest.raises(ClientError, match=reason):
        pick_runner(runners, "demo", "pi" if reason == "No online runner" else None)


def test_otari_remote_needs_a_control_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OTARI_REMOTE_KEY", raising=False)

    result = CliRunner().invoke(otari, ["remote", "sessions"])

    assert result.exit_code != 0
    assert "OTARI_REMOTE_KEY" in result.output


def test_otari_remote_will_not_send_its_key_in_the_clear_to_another_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_REMOTE_KEY", "tk-not-a-real-key")

    result = CliRunner().invoke(otari, ["remote", "sessions", "--url", "http://10.0.0.5:8000"])

    assert result.exit_code != 0
    assert "--allow-http" in result.output
    assert "tk-not-a-real-key" not in result.output
