"""The adapter for ``fake_agent``: the runner's contract exercised against a real process."""

from __future__ import annotations

import asyncio
import contextlib
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from otari_agent.remote import contract
from otari_agent.remote.adapters import Capabilities, Emit, Gate, OnExit
from otari_agent.remote.process import AgentProcessError, JsonlProcess

READY_TIMEOUT_S = 10.0
_TURN_ENDS = {"completed": contract.TURN_COMPLETED, "interrupted": contract.TURN_INTERRUPTED}


class FakeSession:
    def __init__(
        self,
        process: JsonlProcess,
        messages: AsyncIterator[dict[str, Any]],
        native_session_id: str,
        emit: Emit,
        on_exit: OnExit,
        gate: Gate,
    ) -> None:
        self._process = process
        self._native_session_id = native_session_id
        self._emit = emit
        self._gate = gate
        self._turn_id: str | None = None
        self._call_id: str | None = None
        self._questions: set[asyncio.Task[None]] = set()
        self._pump = asyncio.create_task(self._read(messages, on_exit))

    async def _read(self, messages: AsyncIterator[dict[str, Any]], on_exit: OnExit) -> None:
        async for message in messages:
            await self.translate(message)
        await on_exit(await self._process.wait())

    @property
    def native_session_id(self) -> str | None:
        return self._native_session_id

    async def send_message(self, text: str, *, turn_id: str) -> None:
        self._turn_id = turn_id
        await self._process.send({"type": "prompt", "text": text})

    async def interrupt(self) -> None:
        await self._process.send({"type": "abort"})

    async def close(self) -> None:
        await self._process.stop()
        await self._pump
        for question in self._questions:
            question.cancel()
        await asyncio.gather(*self._questions, return_exceptions=True)

    async def _answer(self, question: str, tool: str, summary: str) -> None:
        allowed = await self._gate(tool, summary)
        with contextlib.suppress(AgentProcessError):
            await self._process.send({"type": "answer", "id": question, "allowed": allowed})

    async def translate(self, message: dict[str, Any]) -> None:
        turn_id = self._turn_id
        if turn_id is None:
            return
        message_id = f"msg_{turn_id.removeprefix('turn_')}"
        kind = message.get("type")
        if kind == "delta":
            await self._emit(
                contract.runner_event(
                    contract.AGENT_MESSAGE_DELTA, {"message_id": message_id, "text": message["text"]}, turn_id=turn_id
                )
            )
        elif kind == "message":
            await self._emit(
                contract.runner_event(
                    contract.AGENT_MESSAGE, {"message_id": message_id, "text": message["text"]}, turn_id=turn_id
                )
            )
        elif kind == "ask":
            # Answered apart from this pump, so the agent's other output and its exit still arrive.
            question = asyncio.create_task(self._answer(str(message["id"]), message["name"], message["summary"]))
            self._questions.add(question)
            question.add_done_callback(self._questions.discard)
        elif kind == "tool_start":
            self._call_id = contract.new_id("call")
            payload = {"call_id": self._call_id, "tool": message["name"], "summary": message["summary"]}
            await self._emit(contract.runner_event(contract.TOOL_STARTED, payload, turn_id=turn_id))
        elif kind == "tool_end" and self._call_id is not None:
            payload = {"call_id": self._call_id, "is_error": bool(message.get("is_error"))}
            await self._emit(contract.runner_event(contract.TOOL_COMPLETED, payload, turn_id=turn_id))
        elif kind == "turn_end" and message.get("outcome") in _TURN_ENDS:
            self._turn_id = None
            await self._emit(contract.runner_event(_TURN_ENDS[message["outcome"]], {}, turn_id=turn_id))


class FakeAdapter:
    name = "fake"
    label = "Fake agent"
    capabilities = Capabilities(interrupt=True, steer=False, resume=False, approvals=True)

    def __init__(self, *, delay: float | None = None) -> None:
        self._delay = delay

    async def start(self, *, cwd: Path, model: str | None, emit: Emit, on_exit: OnExit, gate: Gate) -> FakeSession:
        env = {"OTARI_FAKE_AGENT_DELAY": str(self._delay)} if self._delay is not None else {}
        process = await JsonlProcess.start(
            [sys.executable, "-I", "-m", "otari_agent.remote.fake_agent"], cwd=cwd, env=env
        )
        messages = process.messages()
        try:
            ready = await asyncio.wait_for(anext(messages), READY_TIMEOUT_S)
        except (StopAsyncIteration, TimeoutError):
            await process.stop(grace=1.0)
            raise AgentProcessError("the fake agent did not start") from None
        return FakeSession(process, messages, str(ready.get("session_id")), emit, on_exit, gate)
