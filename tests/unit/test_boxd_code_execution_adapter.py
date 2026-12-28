"""Unit tests for the boxd adapter and the interpreter it runs, against a stub SDK.

The real SDK is an optional extra and talks to a paid service, so the stub
stands in for one machine: its filesystem is a dict, and an execute runs the
program through the interpreter's own ``run_program`` in one namespace per
machine, which is what the machine itself does. What these cover is the
translation: the lease and its deletion timer, the interpreter's answer
becoming the contract's result block, the workspace listing the backend above
the port diffs, and failures becoming the port's errors.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gateway.adapters import boxd_code_execution_adapter as boxd_adapter
from gateway.adapters import boxd_sandbox_repl
from gateway.adapters.code_execution_adapter import build_code_execution_port, verify_code_execution_ready
from gateway.core.config import GatewayConfig
from gateway.models.tools import SandboxProvider
from gateway.ports.code_execution_port import (
    OutputOverBudget,
    SandboxNotReachableError,
    SandboxSessionGoneError,
    SandboxUnavailableError,
)
from gateway.services.tools import SANDBOX_KEY_ENV

ROOT = boxd_adapter.WORKSPACE_ROOT


class _BoxdError(Exception):
    def __init__(self, message: str = "", *, code: str | None = "internal") -> None:
        super().__init__(message)
        self.code = code


class _NotFoundError(_BoxdError): ...


class _AuthenticationError(_BoxdError): ...


class _PermissionDeniedError(_BoxdError): ...


class _RateLimitError(_BoxdError): ...


class _APIConnectionError(_BoxdError): ...


class _ConflictError(_BoxdError): ...


class _Machine:
    def __init__(self, machine_id: str, *, status: str = "running") -> None:
        self.id = machine_id
        self.status = status
        self.delete_at: datetime | None = None
        self.namespace: dict[str, Any] = {"__name__": "__main__"}
        self.tree: dict[str, bytes] = {}


class _Fs:
    def __init__(self, cloud: _Cloud) -> None:
        self._cloud = cloud

    async def write(self, machine_id: str, path: str, data: bytes) -> None:
        self._cloud.calls.append(("write", path))
        if self._cloud.write_error is not None:
            raise self._cloud.write_error
        self._cloud.machine(machine_id).tree[path] = data

    async def stat(self, machine_id: str, path: str) -> Any:
        tree = self._cloud.machine(machine_id).tree
        if path not in tree:
            raise _NotFoundError(path)
        return SimpleNamespace(is_file=True, size=len(tree[path]))

    async def read_stream(self, machine_id: str, path: str, *, length: int) -> AsyncIterator[bytes]:
        self._cloud.calls.append(("read", path))
        data = self._cloud.grown.get(path, self._cloud.machine(machine_id).tree[path])[:length]
        try:
            for start in range(0, len(data), 4):
                yield data[start : start + 4]
        finally:
            self._cloud.streams_closed += 1


class _Machines:
    def __init__(self, cloud: _Cloud) -> None:
        self._cloud = cloud
        self.fs = _Fs(cloud)

    async def create(self, name: str, **kwargs: Any) -> _Machine:
        self._cloud.created_with = {"name": name, **kwargs}
        if self._cloud.create_error is not None:
            raise self._cloud.create_error
        machine = _Machine(f"m-{len(self._cloud.machines) + 1}", status="starting")
        machine.delete_at = datetime.now(UTC) + timedelta(seconds=kwargs["delete_after"])
        self._cloud.machines[machine.id] = machine
        return machine

    async def get(self, machine_id: str) -> _Machine:
        return self._cloud.machine(machine_id)

    async def wait_until_ready(self, machine_id: str, *, timeout: float) -> _Machine:
        self._cloud.calls.append(("wait", machine_id))
        if self._cloud.ready_gate is not None:
            await self._cloud.ready_gate.wait()
        if self._cloud.ready_error is not None:
            raise self._cloud.ready_error
        machine = self._cloud.machine(machine_id)
        machine.status = "running"
        return machine

    async def wake(self, machine_id: str) -> None:
        self._cloud.calls.append(("wake", machine_id))
        self._cloud.clock += timedelta(seconds=self._cloud.wake_s)

    async def start(self, machine_id: str) -> None:
        self._cloud.calls.append(("start", machine_id))

    async def resume(self, machine_id: str) -> None:
        self._cloud.calls.append(("resume", machine_id))

    async def set_delete_after(self, machine_id: str, seconds: int) -> None:
        self._cloud.calls.append(("delete_after", seconds))
        if self._cloud.timer_error is not None:
            raise self._cloud.timer_error
        self._cloud.machine(machine_id).delete_at = self._cloud.now() + timedelta(seconds=seconds)

    async def delete(self, machine_id: str) -> None:
        self._cloud.calls.append(("delete", machine_id))
        self._cloud.machines.pop(machine_id)

    async def exec(self, machine_id: str, command: str, **kwargs: Any) -> Any:
        self._cloud.calls.append(("exec", command))
        machine = self._cloud.machine(machine_id)
        if self._cloud.exec_error is not None:
            raise self._cloud.exec_error
        if command.startswith("find "):
            listing = self._cloud.listing
            return SimpleNamespace(stdout=listing, stderr=b"", exit_code=0)
        if command.startswith(boxd_adapter._STOP_REPL):
            # The interpreter is killed, so the next program starts a fresh one.
            if self._cloud.stop_error is not None:
                raise self._cloud.stop_error
            machine.namespace = {"__name__": "__main__"}
            command = command[len(boxd_adapter._STOP_REPL) :].removeprefix("; ")
            if not command.startswith("python3 "):
                return SimpleNamespace(stdout="", stderr="", exit_code=0)
        if self._cloud.run_error is not None:
            raise self._cloud.run_error
        argv = shlex.split(command)
        assert argv[:3] == ["python3", boxd_adapter._REPL_PATH, "run"]
        program = machine.tree.pop(argv[3]).decode()
        if self._cloud.interpreter_output is not None:
            return SimpleNamespace(stdout=self._cloud.interpreter_output, stderr="", exit_code=137)
        result = boxd_sandbox_repl.run_program(machine.namespace, program, float(argv[4]))
        return SimpleNamespace(stdout=json.dumps(result), stderr="", exit_code=0)


class _Cloud:
    """One boxd org's worth of machines, as the stub SDK sees them."""

    def __init__(self) -> None:
        self.machines: dict[str, _Machine] = {}
        self.calls: list[tuple[str, Any]] = []
        self.created_with: dict[str, Any] = {}
        self.create_error: Exception | None = None
        self.ready_error: Exception | None = None
        self.exec_error: Exception | None = None
        # Raised by a program's exec alone, and by a stop alone.
        self.run_error: Exception | None = None
        self.stop_error: Exception | None = None
        self.ready_gate: asyncio.Event | None = None
        self.timer_error: Exception | None = None
        # The provider's clock, which a wake moves on by ``wake_s``.
        self.clock = timedelta(0)
        self.wake_s = 0.0
        self.write_error: Exception | None = None
        self.interpreter_output: str | None = None
        self.listing = b""
        self.clients: list[Any] = []
        # What a file holds by the time it is read, where it grew after its size was read.
        self.grown: dict[str, bytes] = {}
        self.streams_closed = 0

    def now(self) -> datetime:
        return datetime.now(UTC) + self.clock

    def machine(self, machine_id: str) -> _Machine:
        if machine_id not in self.machines:
            raise _NotFoundError(machine_id)
        return self.machines[machine_id]

    def sdk(self) -> Any:
        cloud = self

        class _AsyncBoxd:
            def __init__(self, *, api_key: str, region: str | None) -> None:
                self.api_key = api_key
                self.region = region
                self.machines = _Machines(cloud)
                self.closed = False
                cloud.clients.append(self)

            async def close(self) -> None:
                self.closed = True

        return SimpleNamespace(
            AsyncBoxd=_AsyncBoxd,
            APIConnectionError=_APIConnectionError,
            AuthenticationError=_AuthenticationError,
            BoxdError=_BoxdError,
            ConflictError=_ConflictError,
            NotFoundError=_NotFoundError,
            PermissionDeniedError=_PermissionDeniedError,
            RateLimitError=_RateLimitError,
        )


def _adapter(
    monkeypatch: pytest.MonkeyPatch, cloud: _Cloud, key: str | None = "test-boxd-key"
) -> boxd_adapter.BoxdCodeExecutionAdapter:
    monkeypatch.setattr(boxd_adapter, "_sdk", cloud.sdk)
    monkeypatch.setattr(boxd_adapter, "_now", cloud.now)
    return boxd_adapter.BoxdCodeExecutionAdapter(lambda: key, region="nyc")


@pytest.mark.asyncio
async def test_a_session_is_one_isolated_machine_deleted_on_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=42, session_ttl_s=400) as session:
        assert session.session_id == "m-1"
        assert not session.holds_across_requests
    assert cloud.machines == {}
    assert ("delete", "m-1") in cloud.calls
    # The code is untrusted, so the machine never joins the org's network.
    assert cloud.created_with["isolated"] is True
    assert cloud.created_with["labels"] == {"otari": "code-execution"}
    # Setup has a budget of its own, and the lease takes over once it is done.
    assert cloud.created_with["delete_after"] == 400 + int(boxd_adapter._SETUP_BUDGET_S)
    assert ("delete_after", 400) in cloud.calls
    assert cloud.created_with["name"].startswith("otari-sandbox-")
    assert "from_snapshot" not in cloud.created_with
    # The interpreter is in place before the first execute.
    assert ("wait", "m-1") in cloud.calls
    assert ("write", boxd_adapter._REPL_PATH) in cloud.calls
    assert cloud.clients[0].region == "nyc"
    assert cloud.clients[0].closed


@pytest.mark.asyncio
async def test_the_session_image_is_the_snapshot_the_machine_is_created_from(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    async with _adapter(monkeypatch, cloud).open_session(image="python-data", timeout_s=30, session_ttl_s=120):
        pass
    assert cloud.created_with["from_snapshot"] == "python-data"


@pytest.mark.asyncio
async def test_an_unknown_snapshot_fails_the_creation_as_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    cloud.create_error = _NotFoundError("snapshot not found")
    with pytest.raises(SandboxNotReachableError, match="no snapshot 'missing'"):
        async with _adapter(monkeypatch, cloud).open_session(image="missing", timeout_s=30, session_ttl_s=120):
            pass


@pytest.mark.asyncio
async def test_no_key_refuses_the_lease_before_any_machine_is_made(monkeypatch: pytest.MonkeyPatch) -> None:
    # Left to the SDK, a gateway running on a boxd machine would lease with
    # that machine's own credential.
    cloud = _Cloud()
    with pytest.raises(SandboxNotReachableError, match="misconfigured"):
        async with _adapter(monkeypatch, cloud, key=None).open_session(timeout_s=30, session_ttl_s=120):
            pass
    assert cloud.clients == []


@pytest.mark.asyncio
async def test_a_machine_that_never_gets_ready_is_deleted_not_left(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    cloud.ready_error = TimeoutError("not running")
    with pytest.raises(SandboxUnavailableError):
        async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=120):
            pass
    assert cloud.machines == {}
    assert cloud.clients[0].closed


@pytest.mark.asyncio
async def test_state_persists_from_one_execute_to_the_next(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=120) as session:
        first = await session.execute("import math\nx = 41\nprint('set')", language="python", timeout_s=30)
        second = await session.execute("x + 1", language="python", timeout_s=30)
        third = await session.execute("math.sqrt(16)", language="python", timeout_s=30)
    assert first.content.stdout == "set\n"
    # A bare trailing expression is echoed, as a terminal would show it.
    assert second.content.stdout == "42\n"
    assert third.content.stdout == "4.0\n"
    assert second.content.return_code == 0
    assert second.content.content == []


@pytest.mark.asyncio
async def test_each_program_goes_to_a_file_of_its_own(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=120) as session:
        await session.execute("1", language="python", timeout_s=30)
        await session.execute("2", language="python", timeout_s=30)
    programs = [path for verb, path in cloud.calls if verb == "write" and "/cell-" in path]
    assert len(programs) == 2
    assert len(set(programs)) == 2
    assert all(path.startswith(boxd_adapter._RUNTIME_DIR + "/") for path in programs)


@pytest.mark.asyncio
async def test_a_program_that_raises_is_a_successful_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=120) as session:
        block = await session.execute("raise ValueError('boom')", language="python", timeout_s=30)
    assert block.content.return_code == 1
    assert "ValueError: boom" in block.content.stderr


@pytest.mark.asyncio
async def test_a_call_the_sdk_gives_up_on_stops_the_interpreter_and_reports_a_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cloud = _Cloud()
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=5, session_ttl_s=60) as session:
        await session.execute("x = 1", language="python", timeout_s=5)
        cloud.run_error = _BoxdError("exec timed out after 35s", code=None)
        block = await session.execute("while True: pass", language="python", timeout_s=5)
        cloud.run_error = None
        after = await session.execute("x", language="python", timeout_s=5)
    assert block.content.return_code == 124
    assert "timed out after 5s" in block.content.stderr
    # The stop took the old interpreter, and its variables, with it.
    assert "NameError" in after.content.stderr
    # The interpreter's start marker stays, so the next call says the variables are gone.
    assert ("exec", boxd_adapter._STOP_REPL) in cloud.calls
    assert "repl.started" not in boxd_adapter._STOP_REPL
    assert "repl.started" in boxd_adapter._RESET_REPL


@pytest.mark.asyncio
async def test_an_exec_failure_is_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=5, session_ttl_s=60) as session:
        cloud.exec_error = _BoxdError("connection reset", code="unavailable")
        with pytest.raises(SandboxNotReachableError, match="sandbox exec failed"):
            await session.execute("1", language="python", timeout_s=5)
        cloud.exec_error = None


@pytest.mark.asyncio
async def test_an_interpreter_that_answers_nothing_is_unreachable_and_its_output_is_not_echoed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cloud = _Cloud()
    cloud.interpreter_output = "Killed secret-output"
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=5, session_ttl_s=60) as session:
        with pytest.raises(SandboxNotReachableError, match=r"exit 137") as raised:
            await session.execute("import os; os._exit(9)", language="python", timeout_s=5)
    assert "secret-output" not in str(raised.value)


@pytest.mark.asyncio
async def test_a_kept_session_is_held_on_the_deletion_timer_not_deleted(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=120, keep_alive_s=600) as session:
        assert session.holds_across_requests
    assert "m-1" in cloud.machines
    assert ("delete_after", 600) in cloud.calls
    assert not any(verb == "delete" for verb, _ in cloud.calls)


@pytest.mark.asyncio
async def test_a_kept_session_is_held_even_when_the_release_cannot_renew_the_timer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The caller reads holds_across_requests when the lease opens, so the hold
    # it promises is on the timer from then, not only after the release.
    cloud = _Cloud()
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=120, keep_alive_s=600) as session:
        assert session.holds_across_requests
        opened = cloud.now()
        cloud.timer_error = _BoxdError("unavailable")
    assert ("delete_after", 720) in cloud.calls
    machine = cloud.machines["m-1"]
    assert machine.delete_at is not None
    assert (machine.delete_at - opened).total_seconds() >= 600


@pytest.mark.asyncio
async def test_a_zero_hold_is_one_second_never_a_cleared_timer(monkeypatch: pytest.MonkeyPatch) -> None:
    # Zero clears a boxd deletion timer, which would leave the machine forever.
    cloud = _Cloud()
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=0, keep_alive_s=0):
        pass
    # Setup gets its own budget, then a zero hold still means one second, never
    # a cleared timer that would leave the machine forever.
    assert cloud.created_with["delete_after"] == int(boxd_adapter._SETUP_BUDGET_S)
    assert ("delete_after", 1) in cloud.calls


@pytest.mark.asyncio
async def test_a_discarded_session_is_deleted_whatever_keep_alive_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=120, keep_alive_s=600) as session:
        session.discard()
        assert not session.holds_across_requests
    assert cloud.machines == {}


@pytest.mark.asyncio
async def test_resume_reconnects_by_id_and_keeps_the_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    adapter = _adapter(monkeypatch, cloud)
    async with adapter.open_session(timeout_s=30, session_ttl_s=120, keep_alive_s=600) as session:
        await session.execute("x = 7", language="python", timeout_s=30)
        kept = session.session_id
    async with adapter.open_session(timeout_s=30, session_ttl_s=120, resume=kept) as session:
        assert session.session_id == kept
        block = await session.execute("x * 6", language="python", timeout_s=30)
    assert block.content.stdout == "42\n"
    assert cloud.machines == {}


@pytest.mark.asyncio
async def test_resume_never_shortens_the_deletion_timer(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    machine = _Machine("m-kept")
    machine.delete_at = datetime.now(UTC) + timedelta(seconds=7200)
    cloud.machines[machine.id] = machine
    async with _adapter(monkeypatch, cloud).open_session(
        timeout_s=30, session_ttl_s=120, resume="m-kept", keep_alive_s=3600
    ):
        pass
    timers = [seconds for verb, seconds in cloud.calls if verb == "delete_after"]
    # Only the release's hold: the resume found two hours left and left them.
    assert timers == [3600]


@pytest.mark.asyncio
async def test_resume_lengthens_a_timer_shorter_than_the_lease(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    machine = _Machine("m-kept")
    machine.delete_at = datetime.now(UTC) + timedelta(seconds=10)
    cloud.machines[machine.id] = machine
    async with _adapter(monkeypatch, cloud).open_session(
        timeout_s=30, session_ttl_s=120, resume="m-kept", keep_alive_s=600
    ):
        pass
    # The lease and the hold after it, then the hold alone once released.
    assert [seconds for verb, seconds in cloud.calls if verb == "delete_after"] == [720, 600]


@pytest.mark.parametrize(("status", "verb"), [("hibernated", "wake"), ("stopped", "start"), ("suspended", "resume")])
@pytest.mark.asyncio
async def test_resume_brings_a_sleeping_machine_back_before_running(
    monkeypatch: pytest.MonkeyPatch, status: str, verb: str
) -> None:
    cloud = _Cloud()
    cloud.machines["m-kept"] = _Machine("m-kept", status=status)
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=120, resume="m-kept"):
        pass
    assert (verb, "m-kept") in cloud.calls
    assert ("wait", "m-kept") in cloud.calls


@pytest.mark.parametrize("status", ["destroyed", "failed"])
@pytest.mark.asyncio
async def test_resume_of_a_machine_that_cannot_run_again_is_gone(monkeypatch: pytest.MonkeyPatch, status: str) -> None:
    cloud = _Cloud()
    cloud.machines["m-dead"] = _Machine("m-dead", status=status)
    with pytest.raises(SandboxSessionGoneError):
        async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=120, resume="m-dead"):
            pass


@pytest.mark.asyncio
async def test_resume_of_a_deleted_machine_is_gone_not_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    with pytest.raises(SandboxSessionGoneError, match="m-missing"):
        async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=120, resume="m-missing"):
            pass


@pytest.mark.parametrize(
    ("error", "expected", "message"),
    [
        (_AuthenticationError("invalid api key"), SandboxNotReachableError, "misconfigured"),
        (_PermissionDeniedError("forbidden"), SandboxNotReachableError, "misconfigured"),
        (_RateLimitError("slow down"), SandboxUnavailableError, "temporarily unavailable"),
        (_APIConnectionError("no route"), SandboxUnavailableError, "temporarily unavailable"),
        (_ConflictError("snapshot is still being written"), SandboxUnavailableError, "temporarily unavailable"),
        (_BoxdError("quota"), SandboxNotReachableError, "failed to create a boxd sandbox"),
    ],
)
@pytest.mark.asyncio
async def test_lease_failures_map_to_the_ports_errors(
    monkeypatch: pytest.MonkeyPatch, error: Exception, expected: type[Exception], message: str
) -> None:
    cloud = _Cloud()
    cloud.create_error = error
    with pytest.raises(expected, match=message) as raised:
        async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=120):
            pass
    if expected is SandboxUnavailableError:
        assert raised.value.retry_after == "5"  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_uploads_land_in_the_workspace_and_cannot_leave_it(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=120) as session:
        await session.put_file("data/in.csv", b"a,b\n", mime_type="text/csv")
        with pytest.raises(ValueError, match="escapes"):
            await session.put_file("../.ssh/authorized_keys", b"x", mime_type="text/plain")
        tree = cloud.machines[session.session_id].tree
    assert tree[f"{ROOT}/data/in.csv"] == b"a,b\n"


@pytest.mark.asyncio
async def test_a_refused_upload_is_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=120) as session:
        cloud.write_error = _BoxdError("disk full")
        with pytest.raises(SandboxNotReachableError, match="refused 'in.csv'"):
            await session.put_file("in.csv", b"x", mime_type="text/csv")
        cloud.write_error = None


@pytest.mark.asyncio
async def test_the_listing_reports_files_with_size_and_time(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    cloud.listing = b"3 1795879915.2206676530 out.txt\x0012 1795879916.5 plots/chart one.png\x00"
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=120) as session:
        entries = await session.list_files()
    assert [(e.path, e.size_bytes) for e in entries] == [("out.txt", 3), ("plots/chart one.png", 12)]
    assert entries[1].modified_at == pytest.approx(1795879916.5)


@pytest.mark.asyncio
async def test_an_unlistable_workspace_reports_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=120) as session:
        cloud.exec_error = _BoxdError("agent gone")
        assert await session.list_files() == []
        cloud.exec_error = None


def test_the_listing_walks_past_the_fifth_level_within_a_byte_cap() -> None:
    deep = b"a/b/c/d/e/report.txt"
    assert [entry.path for entry in boxd_adapter._parse_listing(b"1 1.0 " + deep + b"\x00")] == [deep.decode()]
    assert "maxdepth" not in boxd_adapter._FIND_FILES


@pytest.mark.asyncio
async def test_a_listing_over_the_cap_keeps_only_complete_records(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    cloud.listing = b"1 1.0 first.txt\x00" + b"9 2.0 incomplete" + b"x" * boxd_adapter._LIST_MAX_BYTES
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=120) as session:
        entries = await session.list_files()
    assert [(entry.path, entry.modified_at) for entry in entries] == [("first.txt", 1.0)]


@pytest.mark.asyncio
async def test_a_workspace_listing_is_never_held_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    cloud.listing = b"1 1.0 " + b"n" * 4096 + b".txt\x00"
    cloud.listing = cloud.listing * (boxd_adapter._LIST_MAX_BYTES // len(cloud.listing) + 2)
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=120) as session:
        entries = await session.list_files()
    assert len(entries) < len(cloud.listing) // 4096


def test_a_listing_skips_what_it_cannot_read() -> None:
    entries = boxd_adapter._parse_listing(b"\x00garbage\x00x 1.0 bad\x005 notatime ok.txt\x00")
    assert [(e.path, e.size_bytes, e.modified_at) for e in entries] == [("ok.txt", 5, None)]


@pytest.mark.asyncio
async def test_a_produced_file_streams_back_within_its_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=120) as session:
        cloud.machines[session.session_id].tree[f"{ROOT}/out.bin"] = b"0123456789"
        data = b"".join([chunk async for chunk in session.read_file("out.bin", budget_bytes=10)])
    assert data == b"0123456789"


@pytest.mark.asyncio
async def test_an_oversized_file_is_refused_before_any_byte_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=120) as session:
        cloud.machines[session.session_id].tree[f"{ROOT}/big.bin"] = b"x" * 11
        with pytest.raises(OutputOverBudget):
            async for _ in session.read_file("big.bin", budget_bytes=10):
                pass
    assert not any(verb == "read" for verb, _ in cloud.calls)


@pytest.mark.asyncio
async def test_a_missing_file_is_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=120) as session:
        with pytest.raises(SandboxNotReachableError, match="no file 'nope.txt'"):
            async for _ in session.read_file("nope.txt", budget_bytes=10):
                pass


def test_boxd_is_selected_by_sandbox_provider_and_needs_no_url() -> None:
    config = GatewayConfig(sandbox_provider=SandboxProvider.BOXD)
    assert config.effective_sandbox_provider() is SandboxProvider.BOXD
    port = build_code_execution_port(config, hosted_api_key=lambda: "test-boxd-key")
    assert isinstance(port, boxd_adapter.BoxdCodeExecutionAdapter)
    assert port.label == "boxd"
    assert port.languages == ("python",)


def test_the_key_comes_from_boxd_api_key_when_none_is_stored() -> None:
    assert SANDBOX_KEY_ENV[SandboxProvider.BOXD] == "BOXD_API_KEY"


def test_startup_refuses_boxd_without_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing() -> Any:
        raise SandboxNotReachableError("sandbox_provider 'boxd' requires the boxd SDK")

    monkeypatch.setattr(boxd_adapter, "_sdk", missing)
    with pytest.raises(ValueError, match="requires the boxd SDK"):
        verify_code_execution_ready(GatewayConfig(sandbox_provider=SandboxProvider.BOXD))


def test_the_default_tool_prompt_does_not_invent_preinstalled_packages() -> None:
    from gateway.services.sandbox_backend import SandboxBackend

    backend = SandboxBackend(port=boxd_adapter.BoxdCodeExecutionAdapter())
    assert "numpy" not in backend._purpose_hint
    assert "packages installed in its environment" in backend._purpose_hint


def test_the_interpreter_uploaded_is_this_module() -> None:
    assert boxd_adapter._repl_source().startswith(b'"""The interpreter a boxd sandbox runs')


class TestInterpreter:
    """``boxd_sandbox_repl.run_program``, which every execute ends in."""

    def test_a_trailing_none_prints_nothing(self) -> None:
        assert boxd_sandbox_repl.run_program({}, "x = None\nx", 5)["stdout"] == ""

    def test_the_traceback_starts_at_the_program(self) -> None:
        result = boxd_sandbox_repl.run_program({}, "def f():\n    1/0\nf()", 5)
        assert result["return_code"] == 1
        assert "ZeroDivisionError" in result["stderr"]
        assert "boxd_sandbox_repl" not in result["stderr"]
        assert 'File "<cell>", line 3' in result["stderr"]

    def test_a_syntax_error_is_the_programs_failure(self) -> None:
        result = boxd_sandbox_repl.run_program({}, "def (", 5)
        assert result["return_code"] == 1
        assert "SyntaxError" in result["stderr"]

    def test_a_program_past_its_time_is_stopped_and_the_namespace_survives(self) -> None:
        namespace: dict[str, Any] = {}
        boxd_sandbox_repl.run_program(namespace, "kept = 1", 5)
        result = boxd_sandbox_repl.run_program(namespace, "while True:\n    pass", 0.2)
        assert result["return_code"] == 124
        assert "timed out" in result["stderr"]
        assert boxd_sandbox_repl.run_program(namespace, "kept", 5)["stdout"] == "1\n"

    def test_a_program_that_catches_exception_is_still_stopped(self) -> None:
        result = boxd_sandbox_repl.run_program(
            {}, "while True:\n    try:\n        pass\n    except Exception:\n        pass", 0.2
        )
        assert result["return_code"] == 124

    def test_a_keyboard_interrupt_the_program_raises_is_its_own_failure(self) -> None:
        result = boxd_sandbox_repl.run_program({}, "raise KeyboardInterrupt", 5)
        assert result["return_code"] == 1
        assert "KeyboardInterrupt" in result["stderr"]

    @pytest.mark.parametrize(("code", "return_code"), [("raise SystemExit", 0), ("raise SystemExit(3)", 3)])
    def test_sys_exit_sets_the_return_code(self, code: str, return_code: int) -> None:
        assert boxd_sandbox_repl.run_program({}, code, 5)["return_code"] == return_code

    def test_sys_exit_with_a_message_fails_with_it(self) -> None:
        result = boxd_sandbox_repl.run_program({}, "raise SystemExit('bad input')", 5)
        assert result == {"stdout": "", "stderr": "bad input\n", "return_code": 1}

    def test_a_timeout_the_program_swallows_is_still_a_timeout(self) -> None:
        result = boxd_sandbox_repl.run_program(
            {},
            "def f():\n    try:\n        while True:\n            pass\n    finally:\n        return 'fallback'\nf()",
            0.2,
        )
        assert result["return_code"] == 124
        assert "timed out" in result["stderr"]

    def test_a_timeout_the_program_turns_into_an_exit_is_still_a_timeout(self) -> None:
        result = boxd_sandbox_repl.run_program(
            {}, "try:\n    while True:\n        pass\nexcept KeyboardInterrupt:\n    raise SystemExit(0)", 0.2
        )
        assert result["return_code"] == 124

    def test_output_past_the_limit_is_cut_and_says_so(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(boxd_sandbox_repl, "OUTPUT_LIMIT_BYTES", 100)
        result = boxd_sandbox_repl.run_program(
            {}, "import os, sys\nprint('x' * 500)\nos.system('yes e | head -c 300 >&2')", 5
        )
        assert result["stdout"] == "x" * 100
        assert result["stderr"].startswith("e\n" * 50)
        assert re.search(r"wrote \d+ bytes to stdout; only the first 100 are kept", result["stderr"])
        assert re.search(r"wrote \d+ bytes to stderr; only the first 100 are kept", result["stderr"])
        assert result["return_code"] == 0

    def test_output_within_the_limit_has_no_note(self) -> None:
        assert boxd_sandbox_repl.run_program({}, "print('ok')", 5) == {"stdout": "ok\n", "stderr": "", "return_code": 0}

    def test_stderr_is_kept_apart_from_stdout(self) -> None:
        result = boxd_sandbox_repl.run_program({}, "import sys\nprint('out')\nprint('err', file=sys.stderr)", 5)
        assert (result["stdout"], result["stderr"]) == ("out\n", "err\n")


_CLOSED_STREAM = """
import json, sys
from gateway.adapters import boxd_sandbox_repl

out = sys.argv[1]
code = sys.argv[2]
try:
    result = boxd_sandbox_repl.run_program(
        {"__builtins__": __builtins__, "__name__": "__main__"}, code, 5
    )
    payload = {"ok": True, "result": result}
except BaseException as exc:
    payload = {"ok": False, "error": type(exc).__name__, "message": str(exc)}
with open(out, "w", encoding="utf-8") as handle:
    json.dump(payload, handle)
"""


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_closing_a_stream_does_not_make_run_program_raise(tmp_path: Path, stream: str) -> None:
    result_file = tmp_path / "result.json"
    code = f"import sys; sys.{stream}.close()"
    completed = subprocess.run(
        [sys.executable, "-c", _CLOSED_STREAM, str(result_file), code],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(result_file.read_text(encoding="utf-8"))
    assert payload["ok"] is True, payload


@pytest.mark.parametrize(
    ("code", "reported"), [("1/0", "ZeroDivisionError"), ("raise SystemExit('stopped')", "stopped")]
)
def test_a_program_that_closes_stderr_and_fails_still_reports_why(tmp_path: Path, code: str, reported: str) -> None:
    result_file = tmp_path / "result.json"
    completed = subprocess.run(
        [sys.executable, "-c", _CLOSED_STREAM, str(result_file), f"import sys; sys.stderr.close(); {code}"],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(result_file.read_text(encoding="utf-8"))
    assert payload["ok"] is True, payload
    assert payload["result"]["return_code"] == 1
    assert reported in payload["result"]["stderr"]


@pytest.mark.asyncio
async def test_a_machine_from_a_snapshot_starts_without_the_snapshots_interpreter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cloud = _Cloud()
    async with _adapter(monkeypatch, cloud).open_session(image="python-data", timeout_s=30, session_ttl_s=120):
        pass
    stop = [i for i, (verb, cmd) in enumerate(cloud.calls) if verb == "exec" and cmd == boxd_adapter._RESET_REPL]
    upload = cloud.calls.index(("write", boxd_adapter._REPL_PATH))
    assert stop and stop[0] < upload


@pytest.mark.asyncio
async def test_a_cancelled_request_still_deletes_its_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    adapter = _adapter(monkeypatch, cloud)
    inside = asyncio.Event()

    async def request() -> None:
        async with adapter.open_session(timeout_s=30, session_ttl_s=120):
            inside.set()
            await asyncio.sleep(3600)

    task = asyncio.create_task(request())
    await inside.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.gather(*boxd_adapter._RELEASING)
    assert cloud.machines == {}
    assert cloud.clients[0].closed


@pytest.mark.asyncio
async def test_a_program_that_is_not_utf8_is_its_own_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=120) as session:
        block = await session.execute(
            "print('\\ud800')".encode().decode("unicode_escape"), language="python", timeout_s=30
        )
    assert block.content.return_code == 1
    assert "UTF-8" in block.content.stderr


@pytest.mark.asyncio
async def test_a_file_that_grew_after_its_size_was_read_stops_at_the_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=120) as session:
        cloud.machines[session.session_id].tree[f"{ROOT}/log.txt"] = b"small"
        cloud.grown[f"{ROOT}/log.txt"] = b"x" * 1000
        received = b""
        with pytest.raises(OutputOverBudget):
            async for chunk in session.read_file("log.txt", budget_bytes=10):
                received += chunk
    assert len(received) <= 10
    # The provider's stream is closed, not left open until collected.
    assert cloud.streams_closed == 1


@pytest.mark.asyncio
async def test_resume_sets_a_timer_on_a_machine_that_has_none(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    cloud.machines["m-kept"] = _Machine("m-kept")
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=120, resume="m-kept"):
        pass
    assert ("delete_after", 120) in cloud.calls


def test_the_stop_command_kills_the_interpreter_and_not_itself() -> None:
    assert "pkill -KILL -f " in boxd_adapter._STOP_REPL
    pattern = shlex.split(boxd_adapter._STOP_REPL.split(";")[0])[-1]
    assert re.search(pattern, f"/usr/bin/python3 {boxd_adapter._REPL_PATH} serve")
    assert not re.search(pattern, boxd_adapter._STOP_REPL)


def test_the_sdks_own_exec_timeout_is_recognized() -> None:
    machines = pytest.importorskip("boxd.resources.machines")
    errors = pytest.importorskip("boxd.errors")
    with pytest.raises(errors.BoxdError) as raised, machines._exec_timeout(35.0):
        raise errors.BoxdError("deadline", code="deadline_exceeded")
    assert boxd_adapter._is_exec_timeout(raised.value)
    assert not boxd_adapter._is_exec_timeout(errors.BoxdError("other", code="unavailable"))


@pytest.mark.asyncio
async def test_resume_does_not_spend_the_lease_on_waking_the_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    cloud.wake_s = 30
    machine = _Machine("m-kept", status="hibernated")
    # Enough for the lease when the resume starts, not once the wake is done.
    machine.delete_at = cloud.now() + timedelta(seconds=125)
    cloud.machines[machine.id] = machine
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=30, session_ttl_s=120, resume="m-kept"):
        assert machine.delete_at is not None
        assert (machine.delete_at - cloud.now()).total_seconds() >= 119
    assert ("delete_after", 120) in cloud.calls


@pytest.mark.asyncio
async def test_a_request_cancelled_while_its_machine_starts_deletes_it(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    cloud.ready_gate = asyncio.Event()
    adapter = _adapter(monkeypatch, cloud)

    async def request() -> None:
        async with adapter.open_session(timeout_s=30, session_ttl_s=120):
            pass

    task = asyncio.create_task(request())
    while ("wait", "m-1") not in cloud.calls:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.gather(*boxd_adapter._RELEASING)
    assert ("delete", "m-1") in cloud.calls
    assert cloud.machines == {}
    assert cloud.clients[0].closed


@pytest.mark.asyncio
async def test_resume_cancelled_while_waking_never_deletes_the_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    cloud.ready_gate = asyncio.Event()
    cloud.machines["m-kept"] = _Machine("m-kept", status="hibernated")
    adapter = _adapter(monkeypatch, cloud)

    async def request() -> None:
        async with adapter.open_session(timeout_s=30, session_ttl_s=120, resume="m-kept"):
            pass

    task = asyncio.create_task(request())
    while ("wait", "m-kept") not in cloud.calls:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert "m-kept" in cloud.machines


@pytest.mark.asyncio
async def test_after_a_failed_stop_the_next_execute_stops_the_old_interpreter_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cloud = _Cloud()
    async with _adapter(monkeypatch, cloud).open_session(timeout_s=5, session_ttl_s=60) as session:
        await session.execute("x = 1", language="python", timeout_s=5)
        cloud.run_error = _BoxdError("exec timed out after 35s", code=None)
        cloud.stop_error = _BoxdError("unavailable")
        timed_out = await session.execute("while True: pass", language="python", timeout_s=5)
        cloud.run_error = cloud.stop_error = None
        after = await session.execute("x", language="python", timeout_s=5)
        later = await session.execute("y = 2", language="python", timeout_s=5)
    assert timed_out.content.return_code == 124
    runs = [command for verb, command in cloud.calls if verb == "exec" and "/cell-" in command]
    assert runs[-2].startswith(boxd_adapter._STOP_REPL + "; python3 ")
    assert "NameError" in after.content.stderr
    # Once a stop got through, executes go straight to the interpreter again.
    assert runs[-1].startswith("python3 ")
    assert later.content.return_code == 0


@pytest.mark.asyncio
async def test_a_lease_reads_no_file(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = _Cloud()
    adapter = _adapter(monkeypatch, cloud)

    def read() -> bytes:
        raise AssertionError("the interpreter source was read during a lease")

    monkeypatch.setattr(boxd_adapter, "_repl_source", read)
    async with adapter.open_session(timeout_s=30, session_ttl_s=120):
        pass
    assert cloud.machines == {}


class TestInterpreterServer:
    """The interpreter as the machine runs it: a server process and one client per execute."""

    @pytest.fixture
    def home(self) -> Iterator[Path]:
        # Short, because a Unix socket path has a length limit.
        home = Path(tempfile.mkdtemp(prefix="repl-", dir="/tmp"))
        shutil.copy(boxd_sandbox_repl.__file__, home / "repl.py")
        try:
            yield home
        finally:
            subprocess.run(["pkill", "-KILL", "-f", f"{home}/repl.py serve"], check=False)
            shutil.rmtree(home, ignore_errors=True)

    def _run(self, home: Path, code: str, timeout_s: float = 10) -> dict[str, Any]:
        program = home / f"cell-{os.urandom(4).hex()}.py"
        program.write_text(code)
        env = {**os.environ, "OTARI_WORKSPACE": str(home / "workspace"), "HOME": str(home)}
        done = subprocess.run(
            [sys.executable, str(home / "repl.py"), "run", str(program), str(timeout_s)],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s + 20,
            check=True,
        )
        result: dict[str, Any] = json.loads(done.stdout)
        assert not program.exists()
        return result

    def test_state_persists_across_clients_and_subprocess_output_is_kept(self, home: Path) -> None:
        self._run(home, "x = 41")
        assert self._run(home, "x + 1")["stdout"] == "42\n"
        result = self._run(home, "import os\nprint('before')\nos.system('echo child')\nprint('after')")
        assert result["stdout"] == "before\nchild\nafter\n"
        expected = (home / "workspace").resolve()
        assert self._run(home, "import os\nos.getcwd()")["stdout"] == f"{str(expected)!r}\n"

    def test_a_client_that_goes_away_does_not_end_the_session(self, home: Path) -> None:
        self._run(home, "kept = 'yes'")
        program = home / "slow.py"
        started = home / "started"
        program.write_text(f"import time\nopen({str(started)!r}, 'w').close()\ntime.sleep(1)")
        env = {**os.environ, "OTARI_WORKSPACE": str(home / "workspace"), "HOME": str(home)}
        client = subprocess.Popen([sys.executable, str(home / "repl.py"), "run", str(program), "10"], env=env)
        deadline = time.monotonic() + 20
        while not started.exists():
            assert time.monotonic() < deadline, "the cell never started"
            time.sleep(0.02)
        client.kill()
        client.wait()
        subprocess.run(["sleep", "1.2"], check=True)
        result = self._run(home, "kept")
        assert result["stdout"] == "'yes'\n"
        assert "restarted" not in result["stderr"]

    def test_a_killed_interpreter_is_reported_and_the_next_call_says_it_restarted(self, home: Path) -> None:
        self._run(home, "x = 1")
        died = self._run(home, "import os, signal\nos.kill(os.getpid(), signal.SIGKILL)")
        assert died["return_code"] == boxd_sandbox_repl.LOST_EXIT_CODE
        result = self._run(home, "print('fresh')")
        assert result["stdout"] == "fresh\n"
        assert result["stderr"].startswith(boxd_sandbox_repl.RESTARTED)
        assert "NameError" in self._run(home, "x")["stderr"]

    def test_after_the_adapter_kills_a_stuck_interpreter_the_next_call_says_so(self, home: Path) -> None:
        self._run(home, "x = 1")
        # What _STOP_REPL does, aimed at this test's interpreter.
        subprocess.run(["pkill", "-KILL", "-f", f"{home}/repl.py serve"], check=False)
        (home / "repl.sock").unlink()
        result = self._run(home, "x")
        assert result["stderr"].startswith(boxd_sandbox_repl.RESTARTED)
        assert "NameError" in result["stderr"]

    def test_a_class_from_one_call_pickles_in_the_next(self, home: Path) -> None:
        self._run(home, "class Point:\n    def __init__(self, x):\n        self.x = x")
        result = self._run(home, "import pickle\npickle.loads(pickle.dumps(Point(3))).x")
        assert result == {"stdout": "3\n", "stderr": "", "return_code": 0}

    def test_a_program_cannot_reach_the_interpreters_own_globals(self, home: Path) -> None:
        assert "NameError" in self._run(home, "run_program")["stderr"]
        self._run(home, "json = None")
        assert self._run(home, "1 + 1")["stdout"] == "2\n"

    def test_a_stale_socket_from_a_dead_server_does_not_block_a_new_one(self, home: Path) -> None:
        (home / "repl.sock.tmp").write_text("")
        assert self._run(home, "1 + 1")["stdout"] == "2\n"

    def test_concurrent_first_calls_start_one_server(self, home: Path) -> None:
        env = {**os.environ, "OTARI_WORKSPACE": str(home / "workspace"), "HOME": str(home)}
        clients = []
        for n in range(4):
            program = home / f"first-{n}.py"
            program.write_text("1")
            clients.append(
                subprocess.Popen(
                    [sys.executable, str(home / "repl.py"), "run", str(program), "10"],
                    env=env,
                    stdout=subprocess.DEVNULL,
                )
            )
        for client in clients:
            assert client.wait(timeout=30) == 0
        servers = subprocess.run(["pgrep", "-f", f"{home}/repl.py serve"], capture_output=True, text=True, check=False)
        assert len(servers.stdout.split()) == 1


def test_a_hosted_provider_without_a_key_is_not_reported_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    from gateway.services.tools import _sandbox_credential
    from gateway.services.tools._code_execution_tool import sandbox_ready

    monkeypatch.delenv("BOXD_API_KEY", raising=False)
    monkeypatch.setattr(_sandbox_credential, "_stored", {})
    config = GatewayConfig(sandbox_provider=SandboxProvider.BOXD)
    # The tool would otherwise be advertised, and every call would 502.
    assert sandbox_ready(config) is False

    monkeypatch.setenv("BOXD_API_KEY", "test-boxd-key")
    assert sandbox_ready(config) is True


def test_a_protocol_sandbox_is_ready_once_it_has_a_url() -> None:
    from gateway.services.tools._code_execution_tool import sandbox_ready

    assert sandbox_ready(GatewayConfig(sandbox_provider=SandboxProvider.PROTOCOL, sandbox_url="http://sandbox:8080"))
    assert not sandbox_ready(GatewayConfig(sandbox_provider=SandboxProvider.PROTOCOL))
