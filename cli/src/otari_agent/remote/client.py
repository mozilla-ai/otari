"""The terminal client: follows and drives your own Remote sessions through the gateway."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import re
import urllib.parse
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from typing import Any

import httpx

from otari_agent._common import API_ROOT
from otari_agent.remote import contract

REMOTE = f"{API_ROOT}/remote"
MAX_BACKOFF_S = 30.0
# Agent output reaches a terminal: control characters, escape sequences included, and bidirectional
# overrides could rewrite or disguise what is shown, so they are dropped.
_UNSAFE = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f؜‎‏‪-‮⁦-⁩]")

Echo = Callable[..., None]


class ClientError(Exception):
    pass


def plain(text: str) -> str:
    return _UNSAFE.sub("", text)


def encrypted_or_local(url: str) -> bool:
    parts = urllib.parse.urlsplit(url)
    if parts.scheme == "https":
        return True
    host = parts.hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _refusal(response: httpx.Response) -> ClientError:
    if response.status_code == 401:
        return ClientError("The gateway did not accept the key.")
    if response.status_code == 403:
        return ClientError("The key must be a member's API key with the remote:control scope.")
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = None
    if response.status_code == 404 and not isinstance(detail, str):
        return ClientError("Otari Remote is not enabled on this gateway.")
    return ClientError(detail if isinstance(detail, str) else f"The gateway answered {response.status_code}.")


class RemoteClient:
    def __init__(self, http: httpx.AsyncClient, *, sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> None:
        self._http = http
        self._sleep = sleep

    async def _call(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = await self._http.request(method, f"{REMOTE}{path}", **kwargs)
        except httpx.TransportError as exc:
            raise ClientError(f"The gateway is unreachable ({type(exc).__name__}).") from exc
        if response.is_error:
            raise _refusal(response)
        return response.json()

    async def runners(self) -> list[dict[str, Any]]:
        return list(await self._call("GET", "/runners"))

    async def sessions(self) -> list[dict[str, Any]]:
        return list(await self._call("GET", "/sessions"))

    async def session(self, session_id: str) -> dict[str, Any]:
        return dict(await self._call("GET", f"/sessions/{session_id}"))

    async def create(
        self, runner_id: str, project_id: str, agent: str, model: str | None, mode: str | None = None
    ) -> dict[str, Any]:
        body = {"runner_id": runner_id, "project_id": project_id, "agent": agent, "model": model, "mode": mode}
        return dict(await self._call("POST", "/sessions", json=body))

    async def command(self, session_id: str, kind: str, text: str | None = None, **fields: str) -> dict[str, Any]:
        body: dict[str, Any] = {"command_id": contract.new_id("cmd"), "kind": kind, **fields}
        if text is not None:
            body["text"] = text
        return dict(await self._call("POST", f"/sessions/{session_id}/commands", json=body))

    async def follow(self, session_id: str, *, after: int = 0) -> AsyncGenerator[dict[str, Any]]:
        """The session's events after ``after``, reconnecting from the last one seen whenever the
        stream ends or drops, until the session closes.
        """
        cursor, delay = after, 1.0
        while True:
            try:
                async with self._http.stream(
                    "GET",
                    f"{REMOTE}/sessions/{session_id}/events/stream",
                    headers={"Last-Event-ID": str(cursor)},
                    timeout=httpx.Timeout(30.0, read=60.0),
                ) as response:
                    if response.is_error:
                        await response.aread()
                        raise _refusal(response)
                    async for event in _server_sent(response):
                        cursor, delay = event["sequence"], 1.0
                        yield event
                        if event["type"] == contract.SESSION_CLOSED:
                            return
            except httpx.TransportError:
                await self._sleep(delay)
                delay = min(delay * 2, MAX_BACKOFF_S)


async def _server_sent(response: httpx.Response) -> AsyncIterator[dict[str, Any]]:
    data: list[str] = []
    async for line in response.aiter_lines():
        if line.startswith("data:"):
            data.append(line.removeprefix("data:").removeprefix(" "))
        elif not line and data:
            yield json.loads("\n".join(data))
            data = []


class Transcript:
    """Prints a session's events as a conversation, and keeps what the input side needs to know."""

    def __init__(self, echo: Echo, dim: Callable[[str], str] = str) -> None:
        self._echo = echo
        self._dim = dim
        self._streamed: set[str] = set()
        self._mid_line = False
        self.state = "created"
        self.waiting: set[str] = set()
        self.approval: str | None = None
        self.reviews: set[str] = set()
        self.reviewing: set[str] = set()

    @property
    def running(self) -> bool:
        return self.state in ("running", "waiting_approval", "unknown")

    @property
    def ended(self) -> bool:
        return self.state in ("failed", "closed")

    def show(self, event: dict[str, Any]) -> None:
        kind, payload = event["type"], event.get("payload") or {}
        if kind == contract.AGENT_MESSAGE_DELTA:
            self._streamed.add(payload["message_id"])
            self._echo(plain(payload["text"]), nl=False)
            self._mid_line = True
            return
        if kind == contract.AGENT_MESSAGE:
            if payload["message_id"] in self._streamed:
                self.end_line()
            else:
                self._line(plain(payload["text"]))
            return
        self.end_line()
        if kind == "session.created":
            where = f"{payload.get('agent')} in {payload.get('project_id')}"
            self.note(f"session {event['session_id']}: {where}, {payload.get('mode', contract.MODE_AUTO)} mode")
        elif kind == contract.SESSION_MODE_CHANGED:
            self.note(f"{payload['mode']} mode")
        elif kind == contract.APPROVAL_REQUESTED:
            self.state = "waiting_approval"
            self.approval = payload["approval_id"]
            self.note(f"{plain(payload['tool'])} wants to run: {plain(payload['summary'])}. /approve or /deny")
        elif kind == contract.APPROVAL_RESOLVED:
            self.state = "running"
            if self.approval == payload["approval_id"]:
                self.approval = None
            self.note(_OUTCOMES.get(payload["outcome"], payload["outcome"]))
        elif kind == contract.SESSION_READY:
            self.state = "ready"
            self.note("ready")
        elif kind == contract.TURN_STARTED:
            self.state = "running"
            self.waiting.discard(payload.get("command_id", ""))
            self._line(f"> {plain(payload['text'])}")
        elif kind == contract.TOOL_STARTED:
            summary = payload.get("summary")
            self.note(f"{plain(payload['tool'])} {plain(summary)}" if summary else plain(payload["tool"]))
        elif kind == contract.TOOL_COMPLETED and payload.get("is_error"):
            self.note("the tool failed")
        elif kind in contract.TURN_ENDS:
            self.state = "ready"
            self.approval = None
            if kind == contract.TURN_INTERRUPTED:
                self.note("interrupted")
            elif kind == contract.TURN_FAILED:
                self.note(f"the turn failed: {payload.get('error')}")
        elif kind == contract.SESSION_FAILED:
            self.state = "failed"
            self.note(f"the session failed: {payload.get('error')}")
        elif kind == contract.SESSION_CLOSED:
            self.state = "closed"
            self.note("closed")
        elif kind == "session.runner_lost":
            self.state = "unknown"
            self.note("the runner stopped reporting")
        elif kind == contract.WORKSPACE_REVIEWED:
            self._review(payload)

    def _review(self, payload: dict[str, Any]) -> None:
        """Shows the files and the diff of a review this client asked for, and a line for any other."""
        self.reviewing.discard(payload.get("command_id", ""))
        if payload.get("error"):
            self.note(f"the review failed: {payload['error']}")
            return
        files = payload.get("files") or []
        count = len(files) + payload.get("more_files", 0)
        branch = plain(payload.get("branch") or "")
        where = f" on {branch}" if branch else ""
        at = f" at {payload['head'][:12]}" if payload.get("head") else ""
        if not count:
            self.note(f"review: no changes{where}{at}")
            return
        changed = f"review: {_files(count)} changed{where}{at}"
        if payload.get("command_id") not in self.reviews:
            self.note(f"{changed}. /review shows them")
            return
        self.note(changed)
        for file in files:
            counts = "" if file.get("insertions") is None else f" +{file['insertions']} -{file['deletions']}"
            moved = f"{plain(file['previous_path'])} -> " if file.get("previous_path") else ""
            self._line(f"  {_LETTERS.get(file['status'], '?')} {moved}{plain(file['path'])}{counts}")
        if payload.get("more_files"):
            more = payload["more_files"]
            self.note(f"and {more} more {'file' if more == 1 else 'files'}")
        for line in str(payload.get("diff") or "").splitlines():
            self._line(plain(line))
        if payload.get("diff_truncated"):
            self.note("the diff stops here: it is longer than a review carries")

    def _line(self, text: str) -> None:
        self._echo(text)

    def note(self, text: str) -> None:
        self._echo(self._dim(f"[{text}]"))

    def end_line(self) -> None:
        if self._mid_line:
            self._echo()
            self._mid_line = False


def _files(count: int) -> str:
    return "1 file" if count == 1 else f"{count} files"


_LETTERS = {
    "modified": "M",
    "added": "A",
    "deleted": "D",
    "renamed": "R",
    "copied": "C",
    "type_changed": "T",
    "conflicted": "U",
    "untracked": "?",
}

_OUTCOMES = {
    contract.APPROVED: "approved",
    contract.DENIED: "denied",
    contract.EXPIRED: "no answer in time, so denied",
}

HELP = (
    "Type a message and press Enter. /approve or /deny answers a tool call that waits,"
    " /mode approval|plan|auto sets what may run without asking, /review shows what changed in the project,"
    " /interrupt stops a turn,"
    " /close ends the session, /detach leaves it running."
)


async def attach(
    client: RemoteClient,
    session_id: str,
    lines: AsyncIterator[str],
    transcript: Transcript,
    *,
    interrupts: asyncio.Queue[None] | None = None,
) -> None:
    """Shows the session and sends what is typed until the session closes or the user detaches.

    A message or a close waits for the running turn to end, so lines are carried out in the order
    they were typed; an interrupt or a detach acts at once. When input ends, what was sent finishes
    before this returns. An interrupt from ``interrupts`` stops a running turn, or detaches when none is.
    """
    detach = asyncio.Event()
    input_done = asyncio.Event()
    settled = asyncio.Event()
    outbox: asyncio.Queue[tuple[str, str | None]] = asyncio.Queue()
    closing = False

    async def watch() -> None:
        async for event in client.follow(session_id):
            transcript.show(event)
            if transcript.ended or not (transcript.running or transcript.waiting or transcript.reviewing or closing):
                settled.set()
            else:
                settled.clear()
        settled.set()

    async def send(kind: str, text: str | None = None, **fields: str) -> None:
        nonlocal closing
        try:
            receipt = await client.command(session_id, kind, text, **fields)
        except ClientError as exc:
            transcript.note(str(exc))
            transcript.reviewing.discard(fields.get("command_id", ""))
            if not (transcript.running or transcript.waiting or transcript.reviewing or closing):
                settled.set()
            return
        if kind == "message" and not transcript.ended:
            transcript.waiting.add(receipt["command_id"])
            settled.clear()
        elif kind == "close" and not transcript.ended:
            closing = True
            settled.clear()

    async def sender() -> None:
        while True:
            kind, text = await outbox.get()
            await settled.wait()
            await send(kind, text)
            outbox.task_done()

    async def read() -> None:
        async for raw in lines:
            line = raw.strip()
            if not line:
                continue
            if line == "/detach":
                detach.set()
                return
            if line == "/help":
                transcript.note(HELP)
            elif line == "/interrupt":
                await send("interrupt")
            elif line == "/review":
                review_id = contract.new_id("cmd")
                transcript.reviews.add(review_id)
                transcript.reviewing.add(review_id)
                settled.clear()
                await send("review", command_id=review_id)
            elif line in ("/approve", "/deny"):
                if transcript.approval is None:
                    transcript.note("no tool call is waiting for a decision")
                else:
                    await send(line.removeprefix("/"), approval_id=transcript.approval)
            elif line.startswith("/mode"):
                mode = line.removeprefix("/mode").strip()
                if mode in contract.MODES:
                    await send("set_mode", mode=mode)
                else:
                    transcript.note("/mode takes approval, plan or auto")
            else:
                if transcript.running or transcript.waiting:
                    transcript.note("sent when the turn ends")
                outbox.put_nowait(("close", None) if line == "/close" else ("message", line))
        input_done.set()

    async def interrupted() -> None:
        while interrupts is not None:
            await interrupts.get()
            if transcript.running:
                await send("interrupt")
            else:
                detach.set()

    async def finished_input() -> None:
        await input_done.wait()
        await outbox.join()
        await settled.wait()

    helpers = [asyncio.create_task(job()) for job in (read, sender, interrupted)]
    stops = [asyncio.create_task(job()) for job in (watch, detach.wait, finished_input)]
    try:
        done, _ = await asyncio.wait(stops, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in [*stops, *helpers]:
            task.cancel()
        transcript.end_line()


def pick_runner(runners: list[dict[str, Any]], project_id: str, agent: str | None) -> dict[str, Any]:
    """The one online runner that offers the project (and the agent, when one is named)."""
    offering = [
        runner
        for runner in runners
        if project_id in runner["projects"]
        and (agent is None or any(offered["agent"] == agent for offered in runner["agents"]))
    ]
    online = [runner for runner in offering if runner["reachability"] == "online"]
    if len(online) == 1:
        return online[0]
    if not online:
        listed = ", ".join(f"{runner['label']} ({runner['reachability']})" for runner in offering)
        raise ClientError(
            f"No online runner offers {project_id}" + (f"; offline: {listed}." if listed else ". Start `otari runner`.")
        )
    listed = ", ".join(f"{runner['id']} ({runner['label']})" for runner in online)
    raise ClientError(f"Several runners offer {project_id}; pick one with --runner: {listed}.")


def pick_agent(runner: dict[str, Any], agent: str | None) -> str:
    offered = [entry["agent"] for entry in runner["agents"]]
    if agent is not None:
        if agent not in offered:
            raise ClientError(f"{runner['label']} does not offer {agent}; it offers {', '.join(offered)}.")
        return agent
    if not offered:
        raise ClientError(f"{runner['label']} offers no agents.")
    return "pi" if "pi" in offered else str(offered[0])
