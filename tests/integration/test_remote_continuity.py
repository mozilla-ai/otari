"""One Remote session across clients, disconnects and restarts: a real runner with the fake agent,
the terminal client, and a second client that follows the session as the dashboard does.
"""

import asyncio
import contextlib
import functools
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from gateway.core.config import API_KEY_HEADER, GatewayConfig
from gateway.models.tenancy import User as TenancyUser
from gateway.services.remote import _service as remote_service
from gateway.services.secret_box import generate_secret_key
from otari_agent.remote.client import RemoteClient, Transcript, attach, pick_agent, pick_runner
from otari_agent.remote.link import GatewayLink

from .conftest import declared_test_providers, shared_test_config
from .remote_support import REMOTE, Member, ThroughTestClient, add_member, call, runner_link, until_state

pytestmark = pytest.mark.asyncio


@pytest.fixture(scope="module")
def test_config(postgres_url: str) -> GatewayConfig:
    return shared_test_config(postgres_url, declared_test_providers()).model_copy(update={"remote_enabled": True})


@pytest.fixture(autouse=True)
def _remote(monkeypatch: pytest.MonkeyPatch) -> None:
    """The test client hands a streamed body over only once it ends, so streams end every half second
    and clients reconnect from the last event they got.
    """
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    monkeypatch.setenv("OTARI_FAKE_AGENT_DELAY", "0.05")
    monkeypatch.setattr(remote_service, "STREAM_MAX_S", 0.5)


@pytest.fixture
def member(
    client: TestClient, signed_in_member: Callable[..., TenancyUser], db_session: Session
) -> Callable[[str], Member]:
    return functools.partial(add_member, client, signed_in_member, db_session)


class _LossyBridge(ThroughTestClient):
    """While ``losing``, the gateway still gets each request but its answer is lost. A poll is the
    exception: it never leaves, and one already out is answered, since a lost poll answer would lose
    the commands it claimed.
    """

    losing = False

    def __init__(self, client: TestClient) -> None:
        super().__init__(client)
        self.lost: list[str] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if self.losing and request.url.path.endswith("/poll"):
            raise httpx.ConnectError("unreachable", request=request)
        response = await super().handle_async_request(request)
        if self.losing and not request.url.path.endswith("/poll"):
            self.lost.append(f"{request.method} {request.url.path.rsplit('/', 1)[-1]}")
            raise httpx.ReadError("answer lost", request=request)
        return response


def _remote_client(client: TestClient, member: Member, bridge: ThroughTestClient) -> RemoteClient:
    http = httpx.AsyncClient(
        base_url=str(client.base_url), headers={"Authorization": member.control[API_KEY_HEADER]}, transport=bridge
    )
    return RemoteClient(http)


async def _serving(link: GatewayLink) -> asyncio.Task[None]:
    serving = asyncio.create_task(link.run())
    async with asyncio.timeout(15):
        while link.runner_id is None:
            await asyncio.sleep(0.01)
    return serving


async def _stopped(serving: asyncio.Task[None]) -> None:
    serving.cancel()
    with pytest.raises(asyncio.CancelledError):
        await serving


async def _follow_until(
    follower: RemoteClient, session_id: str, after: int, last: Callable[[dict[str, Any]], bool]
) -> list[dict[str, Any]]:
    """The events a client following from ``after`` gets, up to the first that ``last`` picks."""
    seen: list[dict[str, Any]] = []
    async with asyncio.timeout(30), contextlib.aclosing(follower.follow(session_id, after=after)) as events:
        async for event in events:
            seen.append(event)
            if last(event):
                break
    return seen


def _is(kind: str) -> Callable[[dict[str, Any]], bool]:
    return lambda event: bool(event["type"] == kind)


def _command(command_id: str, kind: str, **fields: str) -> dict[str, str]:
    return {"command_id": command_id, "kind": kind, **fields}


def _first_command(receipt: dict[str, Any]) -> tuple[str, str]:
    """What a resent command's receipt keeps from the first; its status moves on as the runner works."""
    return receipt["command_id"], receipt["created_at"]


async def _send(client: TestClient, member: Member, session_id: str, body: dict[str, str]) -> Any:
    return await call(client, "POST", f"{REMOTE}/sessions/{session_id}/commands", member, json=body)


async def _recorded(client: TestClient, member: Member, session_id: str) -> list[dict[str, Any]]:
    return list((await call(client, "GET", f"{REMOTE}/sessions/{session_id}/events", member)).json()["events"])


async def test_a_session_started_in_the_terminal_continues_on_another_client_and_back(
    client: TestClient, member: Callable[[str], Member], tmp_path: Path
) -> None:
    bob = member("bob@example.com")
    carol = member("carol@example.com")
    serving = await _serving(runner_link(client, carol, tmp_path, ThroughTestClient(client)))
    laptop = _remote_client(client, carol, ThroughTestClient(client))
    phone = _remote_client(client, carol, ThroughTestClient(client))

    runner = pick_runner(await laptop.runners(), "prj_otari", None)
    session_id = (await laptop.create(runner["id"], "prj_otari", pick_agent(runner, None), None))["id"]
    started: list[str] = []
    started_on = Transcript(lambda text="", nl=True: started.append(text + ("\n" if nl else "")))

    async def typed_on_laptop() -> AsyncIterator[str]:
        yield "change: rm -rf build\n"
        async with asyncio.timeout(15):
            while started_on.approval is None:
                await asyncio.sleep(0.01)
        yield "/detach\n"

    await asyncio.wait_for(attach(laptop, session_id, typed_on_laptop(), started_on), 30)
    assert "".join(started).endswith("[bash wants to run: rm -rf build. /approve or /deny]\n")

    asked = await _follow_until(phone, session_id, 0, _is("approval.requested"))
    approval_id = asked[-1]["payload"]["approval_id"]
    theirs = await _send(client, bob, session_id, _command("cmd_bob_approve", "approve", approval_id=approval_id))
    assert theirs.status_code == 404
    approved = await _send(client, carol, session_id, _command("cmd_phone_ok", "approve", approval_id=approval_id))
    assert approved.status_code == 202, approved.text
    replayed = await _send(client, carol, session_id, _command("cmd_phone_ok2", "approve", approval_id=approval_id))
    assert replayed.status_code == 409

    changed = await _follow_until(phone, session_id, asked[-1]["sequence"], _is("turn.completed"))
    assert changed[-2]["payload"]["text"] == "You said: change: rm -rf build"
    summary = _command("cmd_phone_summary", "message", text="summarize the open pull requests")
    first = await _send(client, carol, session_id, summary)
    resent = await _send(client, carol, session_id, summary)
    assert first.status_code == 202
    assert _first_command(resent.json()) == _first_command(first.json())
    summarized = await _follow_until(phone, session_id, changed[-1]["sequence"], _is("turn.completed"))

    recorded = await _recorded(client, carol, session_id)
    assert asked + changed + summarized == recorded
    assert [event["sequence"] for event in recorded] == list(range(1, len(recorded) + 1))
    turns = [event["payload"]["command_id"] for event in recorded if event["type"] == "turn.started"]
    assert turns[1:] == ["cmd_phone_summary"]
    resolved = next(event for event in recorded if event["type"] == "approval.resolved")
    assert resolved["payload"] == {"approval_id": approval_id, "outcome": "approved"}

    back: list[str] = []
    back_on = Transcript(lambda text="", nl=True: back.append(text + ("\n" if nl else "")))

    async def typed_back_on_laptop() -> AsyncIterator[str]:
        yield "/close\n"

    await asyncio.wait_for(attach(laptop, session_id, typed_back_on_laptop(), back_on), 30)
    screen = "".join(back)
    assert "[bash wants to run: rm -rf build. /approve or /deny]\n[approved]\n[bash rm -rf build]\n" in screen
    assert "You said: change: rm -rf build\n> summarize the open pull requests\n" in screen
    assert "You said: summarize the open pull requests\n" in screen
    assert screen.endswith("[closed]\n")
    await _stopped(serving)


async def test_a_runner_killed_while_a_call_waits_fails_its_session_when_it_starts_again(
    client: TestClient, member: Callable[[str], Member], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    carol = member("carol@example.com")
    bridge = ThroughTestClient(client)
    link = runner_link(client, carol, tmp_path, bridge)
    serving = await _serving(link)
    body = {"runner_id": link.runner_id, "project_id": "prj_otari", "agent": "fake"}
    created = await call(client, "POST", f"{REMOTE}/sessions", carol, json=body)
    session_id = created.json()["id"]
    await until_state(client, carol, session_id, "ready")
    await _send(client, carol, session_id, _command("cmd_change01", "message", text="change: rm -rf build"))
    waiting = await until_state(client, carol, session_id, "waiting_approval")
    approval_id = waiting[-1]["payload"]["approval_id"]

    async def killed(sender: asyncio.Task[None]) -> None:
        """Stops the agent, as the end of the runner's process would, and tells the gateway nothing."""
        sender.cancel()
        await link.runner.shutdown(failure="runner_stopped")

    monkeypatch.setattr(link, "_stop", killed)
    await _stopped(serving)
    await bridge.drained()
    assert await _recorded(client, carol, session_id) == waiting

    restarted = runner_link(client, carol, tmp_path, bridge)
    serving = await _serving(restarted)
    failed = await until_state(client, carol, session_id, "failed")

    assert restarted.runner_id == link.runner_id
    assert [event["type"] for event in failed[len(waiting) :]] == ["session.failed"]
    assert failed[-1]["payload"] == {"error": "session_lost"}
    late = await _send(client, carol, session_id, _command("cmd_late_ok1", "approve", approval_id=approval_id))
    assert late.status_code == 409
    retry = _command("cmd_retry_01", "message", text="change: rm -rf build")
    assert (await _send(client, carol, session_id, retry)).status_code == 409
    assert (await _send(client, carol, session_id, _command("cmd_close_01", "close"))).status_code == 202
    await until_state(client, carol, session_id, "closed")
    await _stopped(serving)


async def test_a_turn_whose_answers_are_lost_reaches_the_gateway_and_its_clients_once(
    client: TestClient, member: Callable[[str], Member], tmp_path: Path
) -> None:
    carol = member("carol@example.com")
    bridge = _LossyBridge(client)
    serving = await _serving(runner_link(client, carol, tmp_path, bridge))
    phone = _remote_client(client, carol, bridge)
    runner = pick_runner(await phone.runners(), "prj_otari", None)
    session_id = (await phone.create(runner["id"], "prj_otari", "fake", None, "auto"))["id"]
    ready = await _follow_until(phone, session_id, 0, _is("session.ready"))
    text = " ".join(f"word{index}" for index in range(40))
    count = _command("cmd_count01", "message", text=f"tool: count {text}")
    first = await _send(client, carol, session_id, count)
    following = asyncio.create_task(_follow_until(phone, session_id, ready[-1]["sequence"], _is("turn.completed")))
    async with asyncio.timeout(15):
        while (await _send(client, carol, session_id, count)).json()["status"] != "done":
            await asyncio.sleep(0.05)
    assert (await call(client, "GET", f"{REMOTE}/sessions/{session_id}", carol)).json()["state"] == "running"

    # The runner sends in order and the message's ack follows its turn.started, so losing starts once
    # the ack has landed: an ack retried at the head would hold back every event behind it.
    bridge.losing = True
    async with asyncio.timeout(15):
        while not {"POST events", "GET stream"} <= set(bridge.lost):
            await asyncio.sleep(0.05)
    bridge.losing = False
    rest = await following

    recorded = await _recorded(client, carol, session_id)
    assert ready + rest == recorded
    assert [event["sequence"] for event in recorded] == list(range(1, len(recorded) + 1))
    assert len({event["event_id"] for event in recorded}) == len(recorded)
    deltas = "".join(event["payload"]["text"] for event in recorded if event["type"] == "agent.message.delta")
    assert deltas == f"You said: tool: count {text}"
    assert [event["type"] for event in recorded].count("turn.started") == 1
    resent = await _send(client, carol, session_id, count)
    assert _first_command(resent.json()) == _first_command(first.json())
    await _stopped(serving)
