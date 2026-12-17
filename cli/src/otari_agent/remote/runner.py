"""Sessions on this machine: one agent process each, one turn at a time unless the agent can steer."""

from __future__ import annotations

import asyncio
import functools
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from otari_agent.remote import contract
from otari_agent.remote.adapters import AgentAdapter, AgentSession
from otari_agent.remote.process import AgentProcessError
from otari_agent.remote.projects import Project

Sink = Callable[[str, dict[str, Any]], Awaitable[None]]
"""Takes a session id and one of its runner events, in order."""


class RunnerError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class _Session:
    id: str
    adapter: AgentAdapter
    agent: AgentSession | None = None
    turn_id: str | None = None
    closing: bool = False
    failed: bool = False
    idle: asyncio.Event = field(default_factory=asyncio.Event)


class Runner:
    def __init__(self, projects: Mapping[str, Project], adapters: Sequence[AgentAdapter], sink: Sink) -> None:
        self._projects = dict(projects)
        self._adapters = {adapter.name: adapter for adapter in adapters}
        self._sink = sink
        self._sessions: dict[str, _Session] = {}

    def advertised_projects(self) -> list[dict[str, str]]:
        """Ids only: a project's path never leaves this machine."""
        return [{"project_id": project_id} for project_id in sorted(self._projects)]

    def advertised_agents(self) -> list[dict[str, Any]]:
        return [
            {"agent": adapter.name, "label": adapter.label, "capabilities": adapter.capabilities.as_dict()}
            for adapter in self._adapters.values()
        ]

    async def create_session(self, session_id: str, *, project_id: str, agent: str, model: str | None) -> None:
        """A session already running here is left as it is, so a repeated create starts no second agent."""
        if session_id in self._sessions:
            return
        project = self._projects.get(project_id)
        if project is None:
            raise RunnerError("unknown_project", f"project {project_id} is not configured on this runner")
        adapter = self._adapters.get(agent)
        if adapter is None:
            raise RunnerError("unknown_agent", f"agent {agent} is not available on this runner")
        session = _Session(session_id, adapter)
        session.idle.set()
        self._sessions[session_id] = session
        try:
            session.agent = await adapter.start(
                cwd=project.path,
                model=model,
                emit=functools.partial(self._emit, session),
                on_exit=functools.partial(self._exited, session),
            )
        except AgentProcessError:
            session.failed = True
            await self._sink(
                session_id, contract.runner_event(contract.SESSION_FAILED, {"error": "agent_start_failed"})
            )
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
            await agent.interrupt()

    def hosts(self, session_id: str) -> bool:
        return session_id in self._sessions

    async def close(self, session_id: str, *, failure: str | None = None) -> None:
        """Stops the session's agent. The session closes, or fails with ``failure`` when one is given."""
        session = self._sessions.pop(session_id, None)
        if session is None:
            return
        session.closing = True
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
            session.turn_id = None
            session.idle.set()
        await self._sink(session.id, event)

    async def _exited(self, session: _Session, returncode: int) -> None:
        if session.closing:
            return
        session.failed = True
        if session.turn_id is not None:
            turn_id, session.turn_id = session.turn_id, None
            await self._sink(
                session.id, contract.runner_event(contract.TURN_FAILED, {"error": "agent_exited"}, turn_id=turn_id)
            )
        session.idle.set()
        await self._sink(session.id, contract.runner_event(contract.SESSION_FAILED, {"error": "agent_exited"}))
