"""The adapter for Pi in RPC mode: one ``pi --mode rpc`` process per session.

The records are Pi's documented RPC protocol:
https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/rpc.md
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from otari_agent.remote import contract
from otari_agent.remote.adapters import Capabilities, Emit, Gate, OnExit
from otari_agent.remote.process import AgentProcessError, JsonlProcess

READY_TIMEOUT_S = 60.0
PROMPT_TIMEOUT_S = 60.0
_READY_ID = "otari-ready"
# A model reaches Pi as an argument, so it may not start with "-".
_MODEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,255}$")
_DIALOGS = frozenset({"select", "confirm", "input", "editor"})
_SUMMARY_ARGS = ("command", "path", "file_path", "pattern", "query", "url")
GATE_EXTENSION = Path(__file__).with_name("pi_gate.ts")
# The title ``pi_gate.ts`` gives the confirm dialog it holds a tool call with.
_APPROVAL_TITLE = "otari-remote-approval"


class PiSession:
    def __init__(
        self,
        process: JsonlProcess,
        messages: AsyncIterator[dict[str, Any]],
        native_session_id: str | None,
        emit: Emit,
        on_exit: OnExit,
        gate: Gate,
    ) -> None:
        self._process = process
        self._native_session_id = native_session_id
        self._emit = emit
        self._gate = gate
        self._questions: set[asyncio.Task[None]] = set()
        self._turn_id: str | None = None
        self._message_id: str | None = None
        self._calls: dict[str, str] = {}
        self._errored = False
        self._interrupted = False
        self._requests = 0
        self._responses: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._pump = asyncio.create_task(self._read(messages, on_exit))

    async def _read(self, messages: AsyncIterator[dict[str, Any]], on_exit: OnExit) -> None:
        async for record in messages:
            await self.translate(record)
        for answered in self._responses.values():
            if not answered.done():
                answered.set_exception(AgentProcessError("pi exited", code="agent_exited"))
        await on_exit(await self._process.wait())

    @property
    def native_session_id(self) -> str | None:
        return self._native_session_id

    async def send_message(self, text: str, *, turn_id: str) -> None:
        """Pi answers a prompt once it accepts it; the run itself is reported by its events."""
        self._turn_id = turn_id
        self._message_id = None
        self._errored = self._interrupted = False
        try:
            response = await asyncio.wait_for(self._command({"type": "prompt", "message": text}), PROMPT_TIMEOUT_S)
        except TimeoutError:
            return
        if self._turn_id != turn_id:
            return
        if not response.get("success"):
            await self._end(contract.TURN_FAILED, {"error": "prompt_refused"})
        elif _mapping(response.get("data")).get("disposition") == "handled":
            await self._end(contract.TURN_COMPLETED, {})

    async def interrupt(self) -> None:
        """Pi answers an abort only once it is idle, and reports the aborted run as it settles."""
        self._interrupted = True
        await self._process.send({"type": "abort"})

    async def close(self) -> None:
        await self._process.stop()
        await self._pump
        for question in self._questions:
            question.cancel()
        await asyncio.gather(*self._questions, return_exceptions=True)

    async def _command(self, command: dict[str, Any]) -> dict[str, Any]:
        self._requests += 1
        request_id = f"otari-{self._requests}"
        answered: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._responses[request_id] = answered
        try:
            await self._process.send({**command, "id": request_id})
            return await answered
        finally:
            self._responses.pop(request_id, None)

    async def _end(self, event_type: str, payload: dict[str, Any]) -> None:
        turn_id, self._turn_id = self._turn_id, None
        await self._emit(contract.runner_event(event_type, payload, turn_id=turn_id))

    async def translate(self, record: dict[str, Any]) -> None:
        kind = record.get("type")
        if kind == "response":
            answered = self._responses.get(str(record.get("id")))
            if answered is not None and not answered.done():
                answered.set_result(record)
            return
        if kind == "extension_ui_request":
            await self._dialog(record)
            return
        turn_id = self._turn_id
        if turn_id is None:
            return
        message = _mapping(record.get("message"))
        if kind == "message_start" and message.get("role") == "assistant":
            self._message_id = contract.new_id("msg")
        elif kind == "message_update":
            update = _mapping(record.get("assistantMessageEvent"))
            delta = update.get("delta")
            if update.get("type") == "text_delta" and isinstance(delta, str) and delta:
                await self._emit(
                    contract.runner_event(
                        contract.AGENT_MESSAGE_DELTA,
                        {"message_id": self._current_message(), "text": delta[: contract.MAX_TEXT_CHARS]},
                        turn_id=turn_id,
                    )
                )
        elif kind == "message_end" and message.get("role") == "assistant":
            await self._message_ended(message, turn_id)
        elif kind == "tool_execution_start":
            payload: dict[str, Any] = {
                "call_id": self._call_id(record.get("toolCallId")),
                "tool": _identifier(record.get("toolName"), fallback="tool"),
            }
            summary = _summary(record.get("args"))
            if summary:
                payload["summary"] = summary
            await self._emit(contract.runner_event(contract.TOOL_STARTED, payload, turn_id=turn_id))
        elif kind == "tool_execution_end":
            payload = {"call_id": self._call_id(record.get("toolCallId")), "is_error": bool(record.get("isError"))}
            await self._emit(contract.runner_event(contract.TOOL_COMPLETED, payload, turn_id=turn_id))
        elif kind == "agent_settled":
            if record.get("aborted") or self._interrupted:
                await self._end(contract.TURN_INTERRUPTED, {})
            elif self._errored:
                await self._end(contract.TURN_FAILED, {"error": "agent_error"})
            else:
                await self._end(contract.TURN_COMPLETED, {})

    async def _dialog(self, record: dict[str, Any]) -> None:
        """Answers the gate's approval requests through the runner. No client can answer any other
        dialog, so each is declined rather than left to block Pi.
        """
        dialog_id = record.get("id")
        if record.get("method") not in _DIALOGS or not isinstance(dialog_id, str):
            return
        asked = _approval_request(record)
        if asked is None:
            await self._process.send({"type": "extension_ui_response", "id": dialog_id, "cancelled": True})
            return
        # Answered apart from this pump, so Pi's other output and its exit still arrive while it waits.
        question = asyncio.create_task(self._answer(dialog_id, *asked))
        self._questions.add(question)
        question.add_done_callback(self._questions.discard)

    async def _answer(self, dialog_id: str, tool: str, summary: str) -> None:
        allowed = await self._gate(tool, summary)
        with contextlib.suppress(AgentProcessError):
            await self._process.send({"type": "extension_ui_response", "id": dialog_id, "confirmed": allowed})

    async def _message_ended(self, message: dict[str, Any], turn_id: str) -> None:
        stop = message.get("stopReason")
        self._errored = self._errored or stop == "error"
        self._interrupted = self._interrupted or stop == "aborted"
        content = message.get("content")
        blocks = content if isinstance(content, list) else []
        text = "".join(
            block["text"]
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
        )
        if text.strip():
            await self._emit(
                contract.runner_event(
                    contract.AGENT_MESSAGE,
                    {"message_id": self._current_message(), "text": text[: contract.MAX_TEXT_CHARS]},
                    turn_id=turn_id,
                )
            )
        self._message_id = None

    def _current_message(self) -> str:
        if self._message_id is None:
            self._message_id = contract.new_id("msg")
        return self._message_id

    def _call_id(self, native: object) -> str:
        """Pi's tool call id when the contract takes it, else one made for it."""
        key = str(native)
        if key not in self._calls:
            self._calls[key] = key if contract.IDENTIFIER.fullmatch(key) else contract.new_id("call")[:64]
        return self._calls[key]


class PiAdapter:
    """Runs Pi with ``pi_gate.ts``, which holds each tool call that is not a reading one."""

    name = "pi"
    capabilities = Capabilities(interrupt=True, steer=False, resume=False, approvals=True)

    def __init__(
        self, *, command: Sequence[str] = ("pi",), env: Mapping[str, str] | None = None, label: str = "Pi"
    ) -> None:
        self._command = list(command)
        self._env = dict(env or {})
        self.label = label

    async def start(self, *, cwd: Path, model: str | None, emit: Emit, on_exit: OnExit, gate: Gate) -> PiSession:
        argv = [*self._command, "--mode", "rpc", "--extension", str(GATE_EXTENSION)]
        if model is not None:
            if not _MODEL.fullmatch(model):
                raise AgentProcessError("pi cannot take that model name", code="model_refused")
            argv += ["--model", model]
        process = await JsonlProcess.start(argv, cwd=cwd, env=self._env)
        messages = process.messages()
        try:
            await process.send({"id": _READY_ID, "type": "get_state"})
            state = await asyncio.wait_for(_ready(messages), READY_TIMEOUT_S)
        except (AgentProcessError, TimeoutError):
            await process.stop(grace=2.0)
            raise AgentProcessError("pi did not start") from None
        session_id = _mapping(state.get("data")).get("sessionId")
        return PiSession(process, messages, str(session_id) if session_id else None, emit, on_exit, gate)


async def _ready(messages: AsyncIterator[dict[str, Any]]) -> dict[str, Any]:
    """Pi's answer to the first ``get_state``: Pi announces nothing until it can answer."""
    async for record in messages:
        if record.get("type") == "response" and record.get("id") == _READY_ID:
            if not record.get("success"):
                break
            return record
    raise AgentProcessError("pi exited before it was ready")


def _approval_request(record: dict[str, Any]) -> tuple[str, str] | None:
    """The tool and summary of a gate's confirm dialog, or ``None`` for any other dialog."""
    if record.get("method") != "confirm" or record.get("title") != _APPROVAL_TITLE:
        return None
    try:
        asked = json.loads(str(record.get("message")))
    except ValueError:
        return None
    if not isinstance(asked, dict):
        return None
    tool = _identifier(asked.get("tool"), fallback="tool")
    summary = asked.get("summary")
    return tool, summary if isinstance(summary, str) else ""


def _mapping(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _identifier(value: object, *, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", str(value or ""))[:64]
    return cleaned or fallback


def _summary(args: object) -> str | None:
    """What a tool call works on, such as a command or a path, on one line."""
    if not isinstance(args, dict):
        return None
    for name in _SUMMARY_ARGS:
        value = args.get(name)
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())[: contract.MAX_SUMMARY_CHARS]
    return None
