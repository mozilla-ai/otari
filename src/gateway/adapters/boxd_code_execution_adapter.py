"""``CodeExecutionPort`` over boxd, a hosted provider of isolated cloud machines.

A deployment sets ``sandbox_provider: boxd`` and needs no sandbox service of
its own. A session is one boxd machine, created isolated (off the organization's
private network, with no in-machine credentials), and the session id is the machine's id, so this
adapter holds no state between calls: any worker can serve any session, and a
kept machine is resumed by that id from any worker.

The machine runs a small Python interpreter (``boxd_sandbox_repl``) that keeps
one namespace for the session's life, which is what makes the session
stateful. Each machine is created with a deletion timer covering the lease, so
one nothing releases is deleted by boxd rather than left running.

The SDK is an optional extra (``boxd``) imported inside
:meth:`BoxdCodeExecutionAdapter.open_session`, so a deployment that does not use
it neither installs it nor pays for the import.
"""

from __future__ import annotations

import asyncio
import json
import posixpath
import shlex
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Coroutine, Mapping
from contextlib import aclosing, asynccontextmanager
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from gateway.adapters import boxd_sandbox_repl
from gateway.log_config import logger
from gateway.ports.code_execution_port import (
    CodeExecutionPort,
    CodeExecutionSession,
    OutputOverBudget,
    SandboxFileEntry,
    SandboxNotReachableError,
    SandboxSessionGoneError,
    SandboxUnavailableError,
)
from gateway.types.code_execution import ResultBlock

# Where a session's files live, and the directory the interpreter runs in, so a
# bare filename in the model's code resolves here.
WORKSPACE_ROOT = "/home/boxd/workspace"
# The interpreter and the programs sent to it, outside the workspace so a
# listing never reports them as files the run produced.
_RUNTIME_DIR = "/home/boxd/.otari-sandbox"
_REPL_PATH = f"{_RUNTIME_DIR}/repl.py"
_MACHINE_LABELS = {"otari": "code-execution"}
# Extra wall-clock an execute's exec gets over what the code is granted, so the
# interpreter reports its own timeout before the call gives up.
_REQUEST_SLACK_S = 30
# How long a new or woken machine may take before exec answers.
_READY_TIMEOUT_S = 180.0
# What a fresh machine may spend starting, resetting a snapshot's interpreter
# and receiving the interpreter before its lease begins.
_SETUP_BUDGET_S = _READY_TIMEOUT_S + _REQUEST_SLACK_S
_LIST_MAX_BYTES = 256 * 1024
_LIST_TIMEOUT_S = 60
_TIMEOUT_EXIT_CODE = boxd_sandbox_repl.TIMEOUT_EXIT_CODE
_RETRY_AFTER_S = "5"
# The languages a session runs. The machine's own ``python3`` runs Python.
_LANGUAGES = ("python",)
# No depth limit: a generated report can sit in a nested output directory, and
# a depth bound drops it from the artifact diff without saying so. The byte cap
# is what bounds the listing instead.
_FIND_FILES = (
    f"find {WORKSPACE_ROOT} -mindepth 1 -type f -printf '%s %T@ %P\\0' 2>/dev/null | "
    f"head -c {_LIST_MAX_BYTES + 1}; true"
)
# Killed outright, so code that ignores SIGTERM cannot keep a stuck interpreter
# alive. The bracket keeps the pattern from matching this command's own shell.
# It keeps the interpreter's start marker, so the next call says the variables
# are gone; _RESET_REPL also clears it, for a machine whose interpreter is not
# this session's.
_STOP_REPL = (
    f"pkill -KILL -f {shlex.quote('[' + _REPL_PATH[0] + ']' + _REPL_PATH[1:] + ' serve')}; "
    # The exit status is the socket's removal, so a stop that could not free it
    # is reported rather than looking like success.
    f"rm -f {_RUNTIME_DIR}/repl.sock; test ! -e {_RUNTIME_DIR}/repl.sock"
)
_RESET_REPL = f"{_STOP_REPL}; rm -f {_RUNTIME_DIR}/repl.started"
# Releases still in flight after the request that started them was cancelled.
_RELEASING: set[asyncio.Task[None]] = set()


class BoxdCodeExecutionAdapter(CodeExecutionPort):
    """Leases boxd machines through the provider's async SDK.

    ``api_key`` is asked for the deployment's key on every lease, so a key
    rotated through the dashboard is the next machine's without a restart. A
    lease with no key is refused rather than left to the SDK, which on a boxd
    machine would find that machine's own credential. ``region`` (or
    ``BOXD_REGION``, which the SDK reads) picks where machines are created.
    """

    def __init__(
        self,
        api_key: Callable[[], str | None] | None = None,
        *,
        region: str | None = None,
        name_prefix: str = "otari-sandbox",
        labels: Mapping[str, str] | None = None,
    ) -> None:
        self._api_key = api_key
        self._region = region
        self._name_prefix = name_prefix
        self._labels = {**_MACHINE_LABELS, **(labels or {})}

    @property
    def label(self) -> str:
        return "boxd"

    @property
    def languages(self) -> tuple[str, ...]:
        return _LANGUAGES

    @asynccontextmanager
    async def open_session(
        self,
        *,
        image: str | None = None,
        timeout_s: float,
        session_ttl_s: float,
        resume: str | None = None,
        keep_alive_s: float | None = None,
    ) -> AsyncIterator[CodeExecutionSession]:
        # ``timeout_s`` is one execute's budget; the machine's deletion timer
        # has to cover every execute a request makes and the file work around them.
        del timeout_s
        # A kept machine's hold is on its timer from the start, so a session
        # that reports it holds really does, whatever happens at release.
        lifetime_s = session_ttl_s + keep_alive_s if keep_alive_s is not None else session_ttl_s
        sdk = _sdk()
        api_key = self._api_key() if self._api_key is not None else None
        if not api_key:
            logger.error("No boxd key: set one on the Tools settings page or in BOXD_API_KEY")
            raise SandboxNotReachableError("sandbox provider misconfigured")
        client = sdk.AsyncBoxd(api_key=api_key, region=self._region)
        # A setup that already made a machine hands the client to its cleanup,
        # which closes it after the delete. Closing it here would abort that
        # delete when the request is cancelled a second time.
        cleanup_owns_client = [False]
        try:
            if resume is not None:
                machine_id = await self._resume(client, sdk, resume, lifetime_s)
            else:
                machine_id = await self._create(client, sdk, image, lifetime_s, cleanup_owns_client)
        except BaseException:
            if not cleanup_owns_client[0]:
                await client.close()
            raise
        session = _BoxdSession(client, sdk, machine_id, holds_across_requests=keep_alive_s is not None)
        try:
            yield session
        finally:
            # Shielded, so a request cancelled mid-run still releases its machine.
            keep = keep_alive_s if session.holds_across_requests else None
            await _shielded(_release_and_close(client, machine_id, keep))

    async def _create(
        self, client: Any, sdk: Any, image: str | None, lifetime_s: float, cleanup_owns_client: list[bool]
    ) -> str:
        """A new machine's id. A failed setup sets ``cleanup_owns_client`` before it cleans up."""
        name = f"{self._name_prefix}-{uuid.uuid4().hex[:12]}"
        snapshot: dict[str, str] = {"from_snapshot": image} if image else {}
        try:
            machine = await client.machines.create(
                name,
                isolated=True,
                labels=self._labels,
                # Readiness, a snapshot's interpreter reset and the upload all
                # happen before the lease starts, so they get a budget of their
                # own rather than spending the lease's.
                delete_after=_seconds(_SETUP_BUDGET_S + lifetime_s),
                **snapshot,
            )
        except sdk.NotFoundError as exc:
            raise SandboxNotReachableError(f"boxd has no snapshot {image!r} to create a sandbox from") from exc
        except Exception as exc:  # noqa: BLE001 - mapped onto the port's errors in one place
            raise _lease_error(sdk, exc, "create") from exc
        try:
            await _wait_until_ready(client, machine.id)
            if image:
                # A snapshot taken while a session ran restores its interpreter
                # too, with that session's variables.
                await client.machines.exec(machine.id, _RESET_REPL, timeout=30)
            await client.machines.fs.write(machine.id, _REPL_PATH, _REPL_SOURCE)
            # Setup is done, so the machine owes only the lease it serves next.
            await client.machines.set_delete_after(machine.id, _seconds(lifetime_s))
        except BaseException as exc:
            # A machine nobody can use is released at once, also when the
            # request is cancelled while it starts. Its cleanup owns the client
            # so a second cancellation cannot abort the delete.
            cleanup_owns_client[0] = True
            await _shielded(_release_and_close(client, str(machine.id), None))
            if isinstance(exc, Exception):
                raise _lease_error(sdk, exc, "start") from exc
            raise
        return str(machine.id)

    async def _resume(self, client: Any, sdk: Any, machine_id: str, lifetime_s: float) -> str:
        try:
            machine = await client.machines.get(machine_id)
        except sdk.NotFoundError as exc:
            raise SandboxSessionGoneError(f"boxd machine {machine_id} is gone") from exc
        except Exception as exc:  # noqa: BLE001 - mapped onto the port's errors in one place
            raise _lease_error(sdk, exc, "resume") from exc
        if machine.status in ("destroyed", "failed"):
            raise SandboxSessionGoneError(f"boxd machine {machine_id} is gone")
        try:
            # The timer only ever moves later here, so this lease is covered
            # whatever was left of the last one.
            delete_at = await _extend_deletion(client, machine_id, getattr(machine, "delete_at", None), lifetime_s)
            if machine.status == "hibernated":
                await client.machines.wake(machine_id)
            elif machine.status == "stopped":
                await client.machines.start(machine_id)
            elif machine.status == "suspended":
                await client.machines.resume(machine_id)
            if machine.status != "running":
                await _wait_until_ready(client, machine_id)
                # Again once it runs, so the time it took to wake is not taken
                # from the lease.
                await _extend_deletion(client, machine_id, delete_at, lifetime_s)
        except sdk.NotFoundError as exc:
            raise SandboxSessionGoneError(f"boxd machine {machine_id} is gone") from exc
        except Exception as exc:  # noqa: BLE001 - mapped onto the port's errors in one place
            raise _lease_error(sdk, exc, "resume") from exc
        return machine_id


async def _wait_until_ready(client: Any, machine_id: str) -> None:
    """Wait for exec to answer, within a deadline that covers the SDK's own probe."""
    async with asyncio.timeout(_READY_TIMEOUT_S + _REQUEST_SLACK_S):
        await client.machines.wait_until_ready(machine_id, timeout=_READY_TIMEOUT_S)


async def _release_and_close(client: Any, machine_id: str, keep_alive_s: float | None) -> None:
    try:
        await _release(client, machine_id, keep_alive_s)
    finally:
        await client.close()


async def _shielded(release: Coroutine[Any, Any, None]) -> None:
    """Run ``release`` to the end even when the request awaiting it is cancelled."""
    task = asyncio.ensure_future(release)
    _RELEASING.add(task)
    task.add_done_callback(_RELEASING.discard)
    await asyncio.shield(task)


async def _extend_deletion(client: Any, machine_id: str, delete_at: Any, seconds: float) -> datetime:
    """Move the deletion timer to ``seconds`` from now, unless it is already later, and return when it fires."""
    wanted = _seconds(seconds)
    now = _now()
    if isinstance(delete_at, datetime) and (delete_at - now).total_seconds() >= wanted:
        return delete_at
    await client.machines.set_delete_after(machine_id, wanted)
    return now + timedelta(seconds=wanted)


async def _release(client: Any, machine_id: str, keep_alive_s: float | None) -> None:
    """Hold the machine for ``keep_alive_s`` on its deletion timer, or delete it now.

    Best effort either way: a failure leaves the timer the machine was created
    or resumed with, which already covers the hold.
    """
    if keep_alive_s is not None:
        try:
            await client.machines.set_delete_after(machine_id, _seconds(keep_alive_s))
        except Exception:  # noqa: BLE001 - the existing timer still bounds it
            logger.warning("boxd machine %s could not be held for reuse", machine_id, exc_info=True)
        return
    try:
        await client.machines.delete(machine_id)
    except Exception:  # noqa: BLE001 - teardown is best effort; the deletion timer reclaims it
        logger.warning("boxd machine %s cleanup failed", machine_id, exc_info=True)


def _lease_error(sdk: Any, exc: Exception, verb: str) -> SandboxNotReachableError:
    """The port's error for an SDK failure while leasing a machine."""
    if isinstance(exc, sdk.AuthenticationError | sdk.PermissionDeniedError):
        # The deployment's own credential, so the message is for its operator
        # and never reaches the caller.
        logger.error("boxd rejected this deployment's credential: %s", exc)
        return SandboxNotReachableError("sandbox provider misconfigured")
    # A conflict is a machine or snapshot mid-change, such as a snapshot still
    # being written: the same lease succeeds shortly.
    if isinstance(exc, sdk.RateLimitError | sdk.APIConnectionError | sdk.ConflictError | TimeoutError):
        logger.warning("boxd could not %s a sandbox for now: %s", verb, exc)
        return SandboxUnavailableError(_RETRY_AFTER_S)
    return SandboxNotReachableError(f"failed to {verb} a boxd sandbox: {exc}")


class _BoxdSession(CodeExecutionSession):
    """One boxd machine, answering the port's six operations."""

    def __init__(self, client: Any, sdk: Any, machine_id: str, *, holds_across_requests: bool = False) -> None:
        self._client = client
        self._sdk = sdk
        self._machine_id = machine_id
        self._holds = holds_across_requests
        # Set when a stuck interpreter could not be stopped, so the next
        # execute stops it before running rather than queueing behind it.
        self._interpreter_stuck = False

    @property
    def session_id(self) -> str:
        return self._machine_id

    @property
    def holds_across_requests(self) -> bool:
        return self._holds

    def discard(self) -> None:
        self._holds = False

    def _absolute(self, path: str) -> str:
        """Resolve a workspace-relative path, refusing anything that leaves it."""
        candidate = posixpath.normpath(posixpath.join(WORKSPACE_ROOT, path))
        if candidate != WORKSPACE_ROOT and not candidate.startswith(WORKSPACE_ROOT + "/"):
            msg = f"path escapes the session workspace: {path!r}"
            raise ValueError(msg)
        return candidate

    async def execute(self, code: str, *, language: str, timeout_s: float) -> ResultBlock:
        del language  # Python is the one language a session runs; the caller refused any other.
        try:
            source = code.encode()
        except UnicodeEncodeError:
            return _result_block(stderr="SyntaxError: the program is not valid UTF-8\n", return_code=1)
        program = f"{_RUNTIME_DIR}/cell-{uuid.uuid4().hex}.py"
        command = shlex.join(["python3", _REPL_PATH, "run", program, str(timeout_s)])
        if self._interpreter_stuck:
            command = f"{_STOP_REPL}; {command}"
        try:
            await self._client.machines.fs.write(self._machine_id, program, source)
            result = await self._client.machines.exec(self._machine_id, command, timeout=timeout_s + _REQUEST_SLACK_S)
            self._interpreter_stuck = False
        except self._sdk.BoxdError as exc:
            if _is_exec_timeout(exc):
                # The interpreter is stuck in code its own timer cannot
                # interrupt. Stopping it costs the session its variables but
                # not its files, and the next execute starts a fresh one.
                await self._stop_interpreter()
                return _result_block(
                    stderr=f"Execution timed out after {int(timeout_s)}s\n", return_code=_TIMEOUT_EXIT_CODE
                )
            raise SandboxNotReachableError(f"sandbox exec failed: {exc}") from exc
        try:
            outcome = json.loads(result.stdout)
            return _result_block(
                stdout=str(outcome["stdout"]), stderr=str(outcome["stderr"]), return_code=int(outcome["return_code"])
            )
        except (ValueError, KeyError, TypeError) as exc:
            # The interpreter itself failed (killed by the code, or out of
            # memory). Its exit status is all that is safe to log.
            msg = f"sandbox interpreter gave no result (exit {result.exit_code})"
            raise SandboxNotReachableError(msg) from exc

    async def _stop_interpreter(self) -> None:
        try:
            result = await self._client.machines.exec(self._machine_id, _STOP_REPL, timeout=30)
            self._interpreter_stuck = getattr(result, "exit_code", 0) != 0
        except Exception:  # noqa: BLE001 - the next execute stops it first
            self._interpreter_stuck = True
            logger.warning("boxd sandbox %s interpreter could not be stopped", self._machine_id, exc_info=True)
        if self._interpreter_stuck:
            logger.warning("boxd sandbox %s interpreter could not be freed", self._machine_id)

    async def put_file(self, path: str, data: bytes, *, mime_type: str) -> None:
        del mime_type  # boxd stores bytes; the type travels with the file row, not the sandbox.
        try:
            await self._client.machines.fs.write(self._machine_id, self._absolute(path), data)
        except self._sdk.BoxdError as exc:
            raise SandboxNotReachableError(f"sandbox refused {path!r}: {exc}") from exc

    async def list_files(self) -> list[SandboxFileEntry]:
        try:
            result = await self._client.machines.exec(
                self._machine_id, _FIND_FILES, timeout=_LIST_TIMEOUT_S, encoding="buffer"
            )
        except Exception as exc:  # noqa: BLE001 - an unlistable workspace reports nothing, as over HTTP
            logger.debug("boxd sandbox %s workspace not listable: %s", self._machine_id, exc)
            return []
        raw = bytes(result.stdout)
        if len(raw) <= _LIST_MAX_BYTES:
            return _parse_listing(raw)
        # The command emits one extra byte to make truncation observable. Parse
        # only complete NUL-terminated records, never a path cut in half.
        kept = raw[:_LIST_MAX_BYTES]
        complete = kept[: kept.rfind(b"\0") + 1] if b"\0" in kept else b""
        logger.warning(
            "boxd sandbox %s workspace listing exceeded %d bytes and was truncated",
            self._machine_id,
            _LIST_MAX_BYTES,
        )
        return _parse_listing(complete)

    async def read_file(self, path: str, *, budget_bytes: int) -> AsyncGenerator[bytes, None]:
        absolute = self._absolute(path)
        try:
            entry = await self._client.machines.fs.stat(self._machine_id, absolute)
        except self._sdk.BoxdError as exc:
            raise SandboxNotReachableError(f"sandbox has no file {path!r}") from exc
        if not entry.is_file:
            raise SandboxNotReachableError(f"sandbox has no file {path!r}")
        if entry.size > budget_bytes:
            raise OutputOverBudget
        received = 0
        try:
            # Never more than the budget plus one byte, so a file that grew
            # after the size was read still cannot be held whole.
            stream = self._client.machines.fs.read_stream(self._machine_id, absolute, length=budget_bytes + 1)
            async with aclosing(stream):
                async for chunk in stream:
                    received += len(chunk)
                    if received > budget_bytes:
                        raise OutputOverBudget
                    yield chunk
        except self._sdk.BoxdError as exc:
            raise SandboxNotReachableError(f"sandbox could not read {path!r}: {exc}") from exc


def _is_exec_timeout(exc: Exception) -> bool:
    """Whether the SDK gave up on an exec because its ``timeout`` ran out."""
    return getattr(exc, "code", None) is None and str(exc).startswith("exec timed out")


def _parse_listing(raw: bytes) -> list[SandboxFileEntry]:
    """The workspace files ``find -printf '%s %T@ %P\\0'`` reported."""
    listed: list[SandboxFileEntry] = []
    for record in raw.split(b"\0"):
        size, _, rest = record.partition(b" ")
        modified, _, name = rest.partition(b" ")
        if not name or not size.isdigit():
            continue
        try:
            modified_at: float | None = float(modified)
        except ValueError:
            modified_at = None
        listed.append(
            SandboxFileEntry(
                path=name.decode("utf-8", errors="surrogateescape"), size_bytes=int(size), modified_at=modified_at
            )
        )
    return listed


def _now() -> datetime:
    return datetime.now(UTC)


def _seconds(value: float) -> int:
    # Never 0: zero clears a boxd deletion timer rather than firing it.
    return max(1, int(value))


@lru_cache(maxsize=1)
def _repl_source() -> bytes:
    return Path(boxd_sandbox_repl.__file__).read_bytes()


# Read when this module is imported, which is startup when boxd is configured,
# so a lease never touches the filesystem.
_REPL_SOURCE = _repl_source()


def _result_block(*, stdout: str = "", stderr: str = "", return_code: int = 0) -> ResultBlock:
    """The contract's result block, built from what the interpreter reported.

    ``content`` stays empty, as it is with the reference backend: which files a
    run produced is worked out above the port, by diffing the workspace.
    """
    return ResultBlock.model_validate(
        {
            "type": "code_execution_tool_result",
            "content": {
                "type": "code_execution_result",
                "stdout": stdout,
                "stderr": stderr,
                "return_code": return_code,
                "content": [],
            },
        }
    )


def verify_ready() -> None:
    """Raise unless this process has the SDK to lease a boxd machine with.

    Called at startup, like the E2B adapter's, so a missing extra is the
    operator's error at boot rather than a 502 per request. The key is not
    checked here: it can be stored through the dashboard after the container
    is built.
    """
    _sdk()


def _sdk() -> Any:
    """The boxd SDK surface this adapter uses, imported on first session."""
    try:
        import boxd
        from boxd import errors
    except ImportError as exc:
        msg = "sandbox_provider 'boxd' requires the boxd SDK. Install the boxd extra: uv sync --extra boxd"
        raise SandboxNotReachableError(msg) from exc

    return SimpleNamespace(
        AsyncBoxd=boxd.AsyncBoxd,
        APIConnectionError=errors.APIConnectionError,
        AuthenticationError=errors.AuthenticationError,
        BoxdError=errors.BoxdError,
        ConflictError=errors.ConflictError,
        NotFoundError=errors.NotFoundError,
        PermissionDeniedError=errors.PermissionDeniedError,
        RateLimitError=errors.RateLimitError,
    )
