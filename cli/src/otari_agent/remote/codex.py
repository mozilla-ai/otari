"""The adapter for Codex through its app server: one ``codex app-server`` process per session,
speaking JSON-RPC over stdio. https://developers.openai.com/codex/app-server/

Codex runs only on Otari. Its home holds nothing but the profile ``otari setup`` wrote, so it never
sees the user's own Codex login, and a thread on any other model provider is refused.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from otari_agent.remote import contract
from otari_agent.remote.adapters import Capabilities, Emit, Gate, OnExit
from otari_agent.remote.process import AgentProcessError, JsonlProcess

READY_TIMEOUT_S = 60.0
REQUEST_TIMEOUT_S = 60.0
PROVIDER = "otari"
# Codex asks before every command, and runs an approved one in a sandbox that writes only to the
# project. A read-only sandbox would run an approved command outside any sandbox.
APPROVAL_POLICY = "untrusted"
SANDBOX = "workspace-write"
_MODEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,255}$")
_TOOLS = {"commandExecution": "shell", "fileChange": "edit", "webSearch": "web_search", "imageView": "view_image"}
_FAILED = frozenset({"failed", "declined"})
_TURN_ENDS = {"completed": contract.TURN_COMPLETED, "interrupted": contract.TURN_INTERRUPTED}
_NOT_SUPPORTED = -32601


class CodexSession:
    def __init__(
        self,
        process: JsonlProcess,
        messages: AsyncIterator[dict[str, Any]],
        emit: Emit,
        on_exit: OnExit,
        gate: Gate,
    ) -> None:
        self._process = process
        self._emit = emit
        self._gate = gate
        self._thread_id: str | None = None
        self._turn_id: str | None = None
        self._native_turn: str | None = None
        self._errored = False
        self._ids: dict[str, str] = {}
        self._summaries: dict[str, str] = {}
        self._requests = 0
        self._responses: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._questions: set[asyncio.Task[None]] = set()
        self._pump = asyncio.create_task(self._read(messages, on_exit))

    @property
    def native_session_id(self) -> str | None:
        return self._thread_id

    async def open(self, *, cwd: Path, model: str | None) -> None:
        await self._call(
            "initialize", {"clientInfo": {"name": "otari_remote", "title": "Otari Remote", "version": "1"}}
        )
        await self._process.send({"method": "initialized"})
        params: dict[str, Any] = {
            "cwd": str(cwd),
            "modelProvider": PROVIDER,
            "approvalPolicy": APPROVAL_POLICY,
            "sandbox": SANDBOX,
        }
        if model is not None:
            params["model"] = model
        started = await self._call("thread/start", params)
        if started.get("modelProvider") != PROVIDER:
            raise AgentProcessError("codex is not running on Otari")
        thread_id = _mapping(started.get("thread")).get("id")
        if not isinstance(thread_id, str):
            raise AgentProcessError("codex started no thread")
        self._thread_id = thread_id

    async def send_message(self, text: str, *, turn_id: str) -> None:
        """Codex answers ``turn/start`` once it accepts the turn; the run is reported by notifications."""
        self._turn_id = turn_id
        self._native_turn = None
        self._errored = False
        try:
            started = await self._call(
                "turn/start", {"threadId": self._thread_id, "input": [{"type": "text", "text": text}]}
            )
        except AgentProcessError as exc:
            # An exit is reported by the runner, which fails the turn and the session.
            if exc.code != "agent_exited" and self._turn_id == turn_id:
                await self._end(contract.TURN_FAILED, {"error": "prompt_refused"})
            return
        native = _mapping(started.get("turn")).get("id")
        if self._turn_id == turn_id and isinstance(native, str):
            self._native_turn = native

    async def interrupt(self) -> None:
        if self._native_turn is not None:
            with contextlib.suppress(AgentProcessError):
                await self._call("turn/interrupt", {"threadId": self._thread_id, "turnId": self._native_turn})

    async def close(self) -> None:
        await self._process.stop()
        await self._pump
        for question in self._questions:
            question.cancel()
        await asyncio.gather(*self._questions, return_exceptions=True)

    async def _call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """The result of a request, or ``AgentProcessError`` when Codex answers with an error or exits."""
        self._requests += 1
        request_id = self._requests
        answered: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._responses[request_id] = answered
        try:
            await self._process.send({"id": request_id, "method": method, "params": params})
            record = await asyncio.wait_for(answered, REQUEST_TIMEOUT_S)
        except TimeoutError:
            raise AgentProcessError(f"codex did not answer {method}", code="agent_failed") from None
        finally:
            self._responses.pop(request_id, None)
        if "error" in record:
            raise AgentProcessError(f"codex refused {method}", code="agent_failed")
        return _mapping(record.get("result"))

    async def _read(self, messages: AsyncIterator[dict[str, Any]], on_exit: OnExit) -> None:
        async for record in messages:
            if "method" in record and "id" in record:
                self._ask(record)
            elif "id" in record:
                answered = self._responses.get(record["id"]) if isinstance(record["id"], int) else None
                if answered is not None and not answered.done():
                    answered.set_result(record)
            else:
                await self.translate(str(record.get("method")), _mapping(record.get("params")))
        for answered in self._responses.values():
            if not answered.done():
                answered.set_exception(AgentProcessError("codex exited", code="agent_exited"))
        code = await self._process.wait()
        if self._thread_id is not None:
            await on_exit(code)

    def _ask(self, record: dict[str, Any]) -> None:
        # Answered apart from the pump, so Codex's other output and its exit still arrive while it waits.
        question = asyncio.create_task(
            self._answer(record["id"], str(record["method"]), _mapping(record.get("params")))
        )
        self._questions.add(question)
        question.add_done_callback(self._questions.discard)

    async def _answer(self, request_id: object, method: str, params: dict[str, Any]) -> None:
        """A command or file change waits for the gate. No client can grant wider permissions or answer
        a question, so those are refused; any other request is not supported.
        """
        if method == "item/commandExecution/requestApproval":
            summary = _one_line(params.get("command")) or "a command"
            result: dict[str, Any] = {"decision": "accept" if await self._gate("shell", summary) else "decline"}
        elif method == "item/fileChange/requestApproval":
            summary = self._summaries.get(str(params.get("itemId")), "") or "a file change"
            result = {"decision": "accept" if await self._gate("edit", summary) else "decline"}
        elif method == "item/permissions/requestApproval":
            result = {"permissions": {}}
        elif method == "item/tool/requestUserInput":
            result = {"answers": {}}
        elif method == "mcpServer/elicitation/request":
            result = {"action": "decline"}
        else:
            with contextlib.suppress(AgentProcessError):
                await self._process.send(
                    {"id": request_id, "error": {"code": _NOT_SUPPORTED, "message": "not supported by Otari Remote"}}
                )
            return
        with contextlib.suppress(AgentProcessError):
            await self._process.send({"id": request_id, "result": result})

    async def translate(self, method: str, params: dict[str, Any]) -> None:
        turn_id = self._turn_id
        if turn_id is None:
            return
        item = _mapping(params.get("item"))
        kind = item.get("type")
        if method == "item/agentMessage/delta":
            delta = params.get("delta")
            if isinstance(delta, str) and delta:
                await self._event(
                    contract.AGENT_MESSAGE_DELTA,
                    {"message_id": self._id(params.get("itemId"), "msg"), "text": delta[: contract.MAX_TEXT_CHARS]},
                )
        elif method == "item/started" and kind in _TOOLS:
            summary = _item_summary(item)
            payload: dict[str, Any] = {"call_id": self._id(item.get("id"), "call"), "tool": _TOOLS[str(kind)]}
            if summary:
                payload["summary"] = summary
                self._summaries[str(item.get("id"))] = summary
            await self._event(contract.TOOL_STARTED, payload)
        elif method == "item/started" and kind == "mcpToolCall":
            tool = _identifier(f"{item.get('server')}_{item.get('tool')}")
            await self._event(contract.TOOL_STARTED, {"call_id": self._id(item.get("id"), "call"), "tool": tool})
        elif method == "item/completed" and kind == "agentMessage":
            text = item.get("text")
            if isinstance(text, str) and text.strip():
                await self._event(
                    contract.AGENT_MESSAGE,
                    {"message_id": self._id(item.get("id"), "msg"), "text": text[: contract.MAX_TEXT_CHARS]},
                )
        elif method == "item/completed" and (kind in _TOOLS or kind == "mcpToolCall"):
            failed = item.get("status") in _FAILED or item.get("error") is not None
            await self._event(
                contract.TOOL_COMPLETED, {"call_id": self._id(item.get("id"), "call"), "is_error": failed}
            )
        elif method == "error" and not params.get("willRetry"):
            self._errored = True
        elif method == "turn/completed":
            status = _mapping(params.get("turn")).get("status")
            ending = _TURN_ENDS.get(str(status))
            if ending is None or (self._errored and ending == contract.TURN_COMPLETED):
                await self._end(contract.TURN_FAILED, {"error": "agent_error"})
            else:
                await self._end(ending, {})

    async def _event(self, event_type: str, payload: dict[str, Any]) -> None:
        await self._emit(contract.runner_event(event_type, payload, turn_id=self._turn_id))

    async def _end(self, event_type: str, payload: dict[str, Any]) -> None:
        turn_id, self._turn_id, self._native_turn = self._turn_id, None, None
        await self._emit(contract.runner_event(event_type, payload, turn_id=turn_id))

    def _id(self, native: object, prefix: str) -> str:
        """Codex's item id when the contract takes it, else one made for it."""
        key = str(native)
        if key not in self._ids:
            self._ids[key] = key if contract.IDENTIFIER.fullmatch(key) else contract.new_id(prefix)[:64]
        return self._ids[key]


class CodexAdapter:
    """Runs ``codex app-server`` with ``home`` as its Codex home, which configures Otari as its provider."""

    name = "codex"
    capabilities = Capabilities(interrupt=True, steer=False, resume=False, approvals=True)

    def __init__(
        self,
        *,
        home: Path,
        command: Sequence[str] = ("codex",),
        env: Mapping[str, str] | None = None,
        label: str = "Codex on Otari",
    ) -> None:
        self._command = list(command)
        self._env = {**(env or {}), "CODEX_HOME": str(home)}
        self.label = label

    async def start(self, *, cwd: Path, model: str | None, emit: Emit, on_exit: OnExit, gate: Gate) -> CodexSession:
        if model is not None and not _MODEL.fullmatch(model):
            raise AgentProcessError("codex cannot take that model name", code="model_refused")
        process = await JsonlProcess.start([*self._command, "app-server"], cwd=cwd, env=self._env)
        session = CodexSession(process, process.messages(), emit, on_exit, gate)
        try:
            await asyncio.wait_for(session.open(cwd=cwd, model=model), READY_TIMEOUT_S)
        except (AgentProcessError, TimeoutError) as exc:
            await session.close()
            message = str(exc) if isinstance(exc, AgentProcessError) else "codex did not start"
            raise AgentProcessError(message) from None
        return session


def _item_summary(item: dict[str, Any]) -> str | None:
    """What a tool call works on: a command, the files a change touches, or a search."""
    if item.get("type") == "commandExecution":
        return _one_line(item.get("command"))
    if item.get("type") == "fileChange":
        changes = item.get("changes")
        paths = (
            [str(change.get("path")) for change in changes if isinstance(change, dict)]
            if isinstance(changes, list)
            else []
        )
        return _one_line(", ".join(paths))
    if item.get("type") == "webSearch":
        return _one_line(item.get("query"))
    if item.get("type") == "imageView":
        return _one_line(item.get("path"))
    return None


def _one_line(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return " ".join(value.split())[: contract.MAX_SUMMARY_CHARS]


def _mapping(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _identifier(value: object) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", str(value or ""))[:64]
    return cleaned or "tool"
