"""The runner's connection to an Otari gateway.

Every request goes out from this machine: the runner registers, waits for commands with a long
poll, and posts back what each command did and what its session's agent produced. It needs no
listener.
"""

from __future__ import annotations

import asyncio
import functools
import itertools
import json
import logging
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

import httpx

from otari_agent._common import API_ROOT, read_state, write_private
from otari_agent.remote import contract
from otari_agent.remote.adapters import AgentAdapter
from otari_agent.remote.process import AgentProcessError
from otari_agent.remote.projects import Project
from otari_agent.remote.runner import Runner, RunnerError

logger = logging.getLogger(__name__)

REMOTE = f"{API_ROOT}/remote"
POLL_WAIT_S = 25.0
MAX_EVENTS_PER_BATCH = 100
MAX_BACKOFF_S = 30.0
DRAIN_TIMEOUT_S = 10.0


class GatewayError(Exception):
    """The gateway refused the runner in a way that retrying cannot fix."""


@dataclass(frozen=True)
class _Event:
    session_id: str
    event: dict[str, Any]


@dataclass(frozen=True)
class _Ack:
    session_id: str
    command_id: str
    error: str | None


class GatewayLink:
    """Serves one gateway's commands with a ``Runner``.

    A session's commands run one after another, in the order its client sent them, and each is
    acknowledged only after the events it produced: a client that sees a command done can read
    what it did. A command the runner claimed is never run twice, so one interrupted by a crash
    is lost rather than repeated.
    """

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        label: str,
        projects: Mapping[str, Project],
        adapters: Sequence[AgentAdapter],
        state_path: Path,
        poll_wait: float = POLL_WAIT_S,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._client = client
        self._label = label
        self._state_path = state_path
        self._poll_wait = poll_wait
        self._sleep = sleep
        self.runner = Runner(projects, adapters, self._report)
        self.runner_id: str | None = None
        self._outbox: deque[_Event | _Ack] = deque()
        self._wake = asyncio.Event()
        self._draining = False
        self._lanes: dict[str, asyncio.Task[None]] = {}
        self._lost: set[str] = set()

    async def run(self) -> None:
        """Serves commands until cancelled, then stops every agent and sends what is left to send."""
        self.runner_id = await self._register()
        projects = ", ".join(project["project_id"] for project in self.runner.advertised_projects())
        logger.info("Runner %s (%s) is connected, offering %s.", self.runner_id, self._label, projects)
        sender = asyncio.create_task(self._send())
        try:
            while True:
                for command in await self._poll():
                    self._dispatch(command)
                if sender.done():
                    sender.result()
        finally:
            await self._stop(sender)

    async def _register(self) -> str:
        """Takes up the id this runner had on the gateway before, so its sessions stay bound to it."""
        registration = {
            "label": self._label,
            "agents": self.runner.advertised_agents(),
            "projects": [project["project_id"] for project in self.runner.advertised_projects()],
        }
        gateway = str(self._client.base_url)
        saved = self._saved_runners().get(gateway)
        if isinstance(saved, str):
            response = await self._request("PUT", f"{REMOTE}/runners/{saved}", registration)
            if response.status_code == 200:
                return saved
            if response.status_code != 404:
                _refuse(response)
        response = await self._request("POST", f"{REMOTE}/runners", registration)
        if response.status_code != 201:
            _refuse(response)
        runner_id = str(response.json()["id"])
        runners = {**self._saved_runners(), gateway: runner_id}
        write_private(self._state_path, json.dumps({"runners": runners}, indent=2, sort_keys=True) + "\n")
        return runner_id

    def _saved_runners(self) -> dict[str, Any]:
        """The id this machine's runner has on each gateway it registered with."""
        runners = (read_state(self._state_path) or {}).get("runners")
        return runners if isinstance(runners, dict) else {}

    async def _poll(self) -> list[dict[str, Any]]:
        response = await self._request(
            "POST",
            f"{REMOTE}/runners/{self.runner_id}/poll",
            params={"wait": self._poll_wait},
            timeout=self._poll_wait + 15.0,
        )
        if response.status_code != 200:
            _refuse(response)
        return list(response.json()["commands"])

    def _dispatch(self, command: dict[str, Any]) -> None:
        session_id = command["session_id"]
        lane = asyncio.create_task(self._after(self._lanes.get(session_id), command))
        self._lanes[session_id] = lane
        lane.add_done_callback(functools.partial(self._lane_done, session_id))

    def _lane_done(self, session_id: str, lane: asyncio.Task[None]) -> None:
        if self._lanes.get(session_id) is lane:
            del self._lanes[session_id]

    async def _after(self, previous: asyncio.Task[None] | None, command: dict[str, Any]) -> None:
        if previous is not None:
            await asyncio.wait({previous})
        try:
            error = await self._carry_out(command)
        except Exception as exc:
            logger.error("%s: %s failed (%s).", command["session_id"], command["kind"], type(exc).__name__)
            error = "runner_error"
        self._put(_Ack(command["session_id"], command["command_id"], error))

    async def _carry_out(self, command: dict[str, Any]) -> str | None:
        """The command's failure tag, or ``None`` once it is carried out."""
        session_id, kind = command["session_id"], command["kind"]
        logger.info("%s: %s", session_id, kind)
        try:
            if kind == "start":
                await self.runner.create_session(
                    session_id,
                    project_id=command["project_id"],
                    agent=command["agent"],
                    model=command.get("model"),
                    mode=command.get("mode"),
                )
            elif kind == "close":
                if self.runner.hosts(session_id):
                    await self.runner.close(session_id)
                else:
                    self._put(_Event(session_id, contract.runner_event(contract.SESSION_CLOSED, {})))
            elif not self.runner.hosts(session_id):
                self._lose(session_id)
                return "unknown_session"
            elif kind == "message":
                await self.runner.send_message(session_id, command_id=command["command_id"], text=command["text"])
            elif kind == "interrupt":
                await self.runner.interrupt(session_id)
            elif kind in {"approve", "deny"}:
                await self.runner.decide(session_id, command["approval_id"], approved=kind == "approve")
            elif kind == "set_mode":
                await self.runner.set_mode(session_id, command["mode"])
            elif kind == "review":
                await self.runner.review(session_id, command_id=command["command_id"])
            else:
                return "unsupported"
        except RunnerError as exc:
            if kind == "start":
                self._put(_Event(session_id, contract.runner_event(contract.SESSION_FAILED, {"error": exc.code})))
            return exc.code
        except AgentProcessError:
            return "agent_failed"
        return None

    def _lose(self, session_id: str) -> None:
        """A session this runner no longer hosts, as after a restart: its agent is gone, so it fails."""
        if session_id not in self._lost:
            self._lost.add(session_id)
            self._put(_Event(session_id, contract.runner_event(contract.SESSION_FAILED, {"error": "session_lost"})))

    async def _report(self, session_id: str, event: dict[str, Any]) -> None:
        self._put(_Event(session_id, event))

    def _put(self, item: _Event | _Ack) -> None:
        self._outbox.append(item)
        self._wake.set()

    async def _send(self) -> None:
        """Sends the outbox in order, batching a session's consecutive events."""
        while self._outbox or not self._draining:
            if not self._outbox:
                self._wake.clear()
                await self._wake.wait()
                continue
            head = self._outbox[0]
            if isinstance(head, _Ack):
                await self._deliver_ack(head)
                self._outbox.popleft()
                continue
            batch = list(
                itertools.takewhile(
                    lambda item: isinstance(item, _Event) and item.session_id == head.session_id,
                    itertools.islice(self._outbox, MAX_EVENTS_PER_BATCH),
                )
            )
            await self._deliver_events(head.session_id, [item.event for item in batch if isinstance(item, _Event)])
            for _ in batch:
                self._outbox.popleft()

    async def _deliver_events(self, session_id: str, events: list[dict[str, Any]]) -> None:
        response = await self._request(
            "POST", f"{REMOTE}/runners/{self.runner_id}/sessions/{session_id}/events", {"events": events}
        )
        if response.is_error:
            logger.warning("The gateway refused %d events for %s (%d).", len(events), session_id, response.status_code)

    async def _deliver_ack(self, ack: _Ack) -> None:
        body = {"status": "done"} if ack.error is None else {"status": "failed", "error": ack.error}
        response = await self._request(
            "POST",
            f"{REMOTE}/runners/{self.runner_id}/sessions/{ack.session_id}/commands/{ack.command_id}/ack",
            body,
        )
        if response.is_error:
            logger.warning("The gateway refused the answer to %s (%d).", ack.command_id, response.status_code)

    async def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> httpx.Response:
        """Retries until the gateway answers with something other than a server error."""
        delay = 1.0
        while True:
            try:
                response = await self._client.request(
                    method,
                    path,
                    json=body,
                    params=params,
                    timeout=httpx.USE_CLIENT_DEFAULT if timeout is None else timeout,
                )
            except httpx.TransportError as exc:
                logger.warning("The gateway is unreachable (%s); retrying in %.0fs.", type(exc).__name__, delay)
            else:
                if response.status_code < 500 and response.status_code != 429:
                    return response
                logger.warning("The gateway answered %d; retrying in %.0fs.", response.status_code, delay)
            await self._sleep(delay)
            delay = min(delay * 2, MAX_BACKOFF_S)

    async def _stop(self, sender: asyncio.Task[None]) -> None:
        if self._lanes:
            await asyncio.wait(list(self._lanes.values()), timeout=DRAIN_TIMEOUT_S)
        await self.runner.shutdown(failure="runner_stopped")
        self._draining = True
        self._wake.set()
        try:
            await asyncio.wait_for(sender, DRAIN_TIMEOUT_S)
        except TimeoutError:
            logger.warning("Stopped with %d updates the gateway did not receive.", len(self._outbox))


def _refuse(response: httpx.Response) -> NoReturn:
    if response.status_code == 401:
        raise GatewayError("The gateway did not accept the runner's key.")
    if response.status_code == 403:
        raise GatewayError("The runner's key must be a member's API key with the remote:run scope.")
    if response.status_code == 404:
        raise GatewayError("Otari Remote is not enabled on this gateway, or this runner is no longer registered.")
    raise GatewayError(f"The gateway refused the runner ({response.status_code}).")
