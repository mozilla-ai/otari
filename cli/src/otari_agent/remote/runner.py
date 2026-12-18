"""Sessions on this machine: one agent process each, one turn at a time unless the agent can steer.

Each session's mode decides the tool calls its agent holds: the runner answers them itself, or asks
the session's user and waits, one approval at a time.
"""

from __future__ import annotations

import asyncio
import functools
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from otari_agent.remote import contract
from otari_agent.remote.adapters import AgentAdapter, AgentSession
from otari_agent.remote.process import AgentProcessError
from otari_agent.remote.projects import Project
from otari_agent.remote.review import ReviewError, review

Sink = Callable[[str, dict[str, Any]], Awaitable[None]]
"""Takes a session id and one of its runner events, in order."""

APPROVAL_TTL_S = 600.0


class RunnerError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class _Approval:
    id: str
    turn_id: str
    decided: asyncio.Future[bool]


@dataclass
class _Session:
    id: str
    adapter: AgentAdapter
    mode: str
    project: Path
    agent: AgentSession | None = None
    turn_id: str | None = None
    closing: bool = False
    failed: bool = False
    idle: asyncio.Event = field(default_factory=asyncio.Event)
    pending: _Approval | None = None
    asking: asyncio.Lock = field(default_factory=asyncio.Lock)


class Runner:
    def __init__(
        self,
        projects: Mapping[str, Project],
        adapters: Sequence[AgentAdapter],
        sink: Sink,
        *,
        approval_ttl: float = APPROVAL_TTL_S,
    ) -> None:
        self._projects = dict(projects)
        self._adapters = {adapter.name: adapter for adapter in adapters}
        self._sink = sink
        self._approval_ttl = approval_ttl
        self._sessions: dict[str, _Session] = {}

    def advertised_projects(self) -> list[dict[str, str]]:
        """Ids only: a project's path never leaves this machine."""
        return [{"project_id": project_id} for project_id in sorted(self._projects)]

    def advertised_agents(self) -> list[dict[str, Any]]:
        return [
            {"agent": adapter.name, "label": adapter.label, "capabilities": adapter.capabilities.as_dict()}
            for adapter in self._adapters.values()
        ]

    async def create_session(
        self, session_id: str, *, project_id: str, agent: str, model: str | None, mode: str | None = None
    ) -> None:
        """A session already running here is left as it is, so a repeated create starts no second agent.

        Without a ``mode``, an agent that holds tool calls asks for approval and one that cannot runs them.
        """
        if session_id in self._sessions:
            return
        project = self._projects.get(project_id)
        if project is None:
            raise RunnerError("unknown_project", f"project {project_id} is not configured on this runner")
        adapter = self._adapters.get(agent)
        if adapter is None:
            raise RunnerError("unknown_agent", f"agent {agent} is not available on this runner")
        if mode is None:
            mode = contract.MODE_APPROVAL if adapter.capabilities.approvals else contract.MODE_AUTO
        _check_mode(adapter, mode)
        session = _Session(session_id, adapter, mode, project.path)
        session.idle.set()
        self._sessions[session_id] = session
        try:
            session.agent = await adapter.start(
                cwd=project.path,
                model=model,
                emit=functools.partial(self._emit, session),
                on_exit=functools.partial(self._exited, session),
                gate=functools.partial(self._gate, session),
            )
        except AgentProcessError as exc:
            session.failed = True
            await self._sink(session_id, contract.runner_event(contract.SESSION_FAILED, {"error": exc.code}))
            return
        await self._sink(
            session_id,
            contract.runner_event(contract.SESSION_READY, {"native_session_id": session.agent.native_session_id}),
        )

    async def send_message(self, session_id: str, *, command_id: str, text: str) -> str:
        session, agent = self._live(session_id)
        if session.turn_id is not None and not session.adapter.capabilities.steer:
            raise RunnerError("session_busy", "a turn is running; interrupt it or wait for it to end")
        turn_id = contract.new_id("turn")
        session.turn_id = turn_id
        session.idle.clear()
        await self._sink(
            session_id,
            contract.runner_event(contract.TURN_STARTED, {"command_id": command_id, "text": text}, turn_id=turn_id),
        )
        await agent.send_message(text, turn_id=turn_id)
        return turn_id

    async def interrupt(self, session_id: str) -> None:
        session, agent = self._live(session_id)
        if not session.adapter.capabilities.interrupt:
            raise RunnerError("unsupported", f"{session.adapter.name} cannot be interrupted")
        if session.turn_id is not None:
            await self._settle(session, contract.EXPIRED)
            await agent.interrupt()

    async def decide(self, session_id: str, approval_id: str, *, approved: bool) -> None:
        """Answers the tool call waiting on ``approval_id``; one that stopped waiting is refused."""
        session, _ = self._live(session_id)
        if session.pending is None or session.pending.id != approval_id:
            raise RunnerError("approval_not_pending", f"approval {approval_id} is not waiting for a decision")
        await self._settle(session, contract.APPROVED if approved else contract.DENIED)

    async def set_mode(self, session_id: str, mode: str) -> None:
        """Applies to the calls that follow, and answers a waiting one as the new mode would."""
        session, _ = self._live(session_id)
        _check_mode(session.adapter, mode)
        session.mode = mode
        await self._sink(session_id, contract.runner_event(contract.SESSION_MODE_CHANGED, {"mode": mode}))
        if mode == contract.MODE_AUTO:
            await self._settle(session, contract.APPROVED)
        elif mode == contract.MODE_PLAN:
            await self._settle(session, contract.DENIED)

    async def review(self, session_id: str, *, command_id: str) -> None:
        """Reports what changed in the session's project, or why it could not, as ``workspace.reviewed``."""
        session = self._sessions.get(session_id)
        if session is None:
            raise RunnerError("unknown_session", f"session {session_id} is not running on this runner")
        try:
            payload = await review(session.project)
        except ReviewError as exc:
            await self._sink(
                session_id,
                contract.runner_event(contract.WORKSPACE_REVIEWED, {"command_id": command_id, "error": exc.code}),
            )
            raise RunnerError(exc.code, "the project's changes could not be read") from None
        await self._sink(
            session_id, contract.runner_event(contract.WORKSPACE_REVIEWED, {"command_id": command_id, **payload})
        )

    def hosts(self, session_id: str) -> bool:
        return session_id in self._sessions

    async def close(self, session_id: str, *, failure: str | None = None) -> None:
        """Stops the session's agent. The session closes, or fails with ``failure`` when one is given."""
        session = self._sessions.pop(session_id, None)
        if session is None:
            return
        session.closing = True
        await self._settle(session, contract.EXPIRED)
        if session.agent is not None:
            await session.agent.close()
        session.idle.set()
        if failure is None:
            await self._sink(session_id, contract.runner_event(contract.SESSION_CLOSED, {}))
        elif not session.failed:
            await self._sink(session_id, contract.runner_event(contract.SESSION_FAILED, {"error": failure}))

    async def wait_idle(self, session_id: str, timeout: float) -> None:
        session = self._sessions.get(session_id)
        if session is not None:
            await asyncio.wait_for(session.idle.wait(), timeout)

    async def shutdown(self, *, failure: str | None = None) -> None:
        for session_id in list(self._sessions):
            await self.close(session_id, failure=failure)

    def _live(self, session_id: str) -> tuple[_Session, AgentSession]:
        session = self._sessions.get(session_id)
        if session is None or session.agent is None or session.failed:
            raise RunnerError("unknown_session", f"session {session_id} is not running on this runner")
        return session, session.agent

    async def _emit(self, session: _Session, event: dict[str, Any]) -> None:
        if event["type"] in contract.TURN_ENDS and event.get("turn_id") == session.turn_id:
            await self._settle(session, contract.EXPIRED)
            session.turn_id = None
            session.idle.set()
        await self._sink(session.id, event)

    async def _gate(self, session: _Session, tool: str, summary: str) -> bool:
        """One approval waits at a time: a second call asks once the first is answered."""
        async with session.asking:
            if session.mode == contract.MODE_AUTO:
                return True
            turn_id = session.turn_id
            if session.mode == contract.MODE_PLAN or turn_id is None or session.closing or session.failed:
                return False
            approval = _Approval(contract.new_id("apr"), turn_id, asyncio.get_running_loop().create_future())
            session.pending = approval
            expires_at = datetime.now(UTC) + timedelta(seconds=self._approval_ttl)
            payload = {
                "approval_id": approval.id,
                "tool": tool if contract.IDENTIFIER.match(tool) else "tool",
                "summary": _one_line(summary, fallback=tool),
                "expires_at": expires_at.isoformat(),
            }
            await self._sink(session.id, contract.runner_event(contract.APPROVAL_REQUESTED, payload, turn_id=turn_id))
            await asyncio.wait({approval.decided}, timeout=self._approval_ttl)
            if session.pending is approval:
                await self._settle(session, contract.EXPIRED)
            return approval.decided.result()

    async def _settle(self, session: _Session, outcome: str) -> None:
        """Reports how the waiting approval ended, then lets its tool call go on or refuses it."""
        approval = session.pending
        if approval is None:
            return
        session.pending = None
        await self._sink(
            session.id,
            contract.runner_event(
                contract.APPROVAL_RESOLVED, {"approval_id": approval.id, "outcome": outcome}, turn_id=approval.turn_id
            ),
        )
        approval.decided.set_result(outcome == contract.APPROVED)

    async def _exited(self, session: _Session, returncode: int) -> None:
        if session.closing:
            return
        session.failed = True
        await self._settle(session, contract.EXPIRED)
        if session.turn_id is not None:
            turn_id, session.turn_id = session.turn_id, None
            await self._sink(
                session.id, contract.runner_event(contract.TURN_FAILED, {"error": "agent_exited"}, turn_id=turn_id)
            )
        session.idle.set()
        await self._sink(session.id, contract.runner_event(contract.SESSION_FAILED, {"error": "agent_exited"}))


def _check_mode(adapter: AgentAdapter, mode: str) -> None:
    if mode not in contract.MODES:
        raise RunnerError("unknown_mode", f"{mode} is not a session mode")
    if mode != contract.MODE_AUTO and not adapter.capabilities.approvals:
        raise RunnerError("unsupported", f"{adapter.name} cannot hold a tool call, so it runs only in auto")


def _one_line(text: str, *, fallback: str) -> str:
    line = " ".join(text.split()) or fallback or "tool call"
    return line if len(line) <= contract.MAX_SUMMARY_CHARS else line[: contract.MAX_SUMMARY_CHARS - 3] + "..."
