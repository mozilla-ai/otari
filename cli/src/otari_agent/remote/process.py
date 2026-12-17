"""An agent process speaking one JSON object per line over stdin and stdout."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
from collections import deque
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any

MAX_LINE_BYTES = 1 << 20
STDERR_LINES_KEPT = 50
# Only these reach the agent from the runner's own environment; anything else it needs, such as a
# gateway key, the adapter passes by name.
INHERITED_ENV = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "TERM", "SHELL")


_SIGKILL = getattr(signal, "SIGKILL", signal.SIGTERM)


class AgentProcessError(Exception):
    def __init__(self, message: str, *, code: str = "agent_start_failed") -> None:
        super().__init__(message)
        self.code = code


class JsonlProcess:
    def __init__(self, process: asyncio.subprocess.Process) -> None:
        self._process = process
        self._stderr: deque[str] = deque(maxlen=STDERR_LINES_KEPT)
        self._stderr_task = asyncio.create_task(self._drain_stderr())
        self.skipped_lines = 0

    @classmethod
    async def start(cls, argv: Sequence[str], *, cwd: Path, env: Mapping[str, str] | None = None) -> JsonlProcess:
        child_env = {name: os.environ[name] for name in INHERITED_ENV if name in os.environ}
        child_env.update(env or {})
        try:
            process = await asyncio.create_subprocess_exec(
                *argv,
                cwd=cwd,
                env=child_env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=MAX_LINE_BYTES,
                start_new_session=True,
            )
        except OSError as exc:
            raise AgentProcessError(f"could not start {argv[0]}: {exc.strerror or exc}") from exc
        return cls(process)

    @property
    def returncode(self) -> int | None:
        return self._process.returncode

    @property
    def stderr_tail(self) -> list[str]:
        return list(self._stderr)

    async def send(self, message: Mapping[str, Any]) -> None:
        stdin = self._process.stdin
        if stdin is None or stdin.is_closing():
            raise AgentProcessError("the agent's input is closed")
        stdin.write(json.dumps(message, separators=(",", ":")).encode() + b"\n")
        try:
            await stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise AgentProcessError("the agent stopped reading its input") from exc

    async def messages(self) -> AsyncIterator[dict[str, Any]]:
        """Ends when the agent closes its output. A line that is not a JSON object is counted and
        skipped; one longer than ``MAX_LINE_BYTES`` ends the stream, as the agent is then unreadable.
        """
        stdout = self._process.stdout
        if stdout is None:
            return
        while True:
            try:
                line = await stdout.readline()
            except ValueError:
                self.skipped_lines += 1
                return
            if not line:
                return
            try:
                message = json.loads(line)
            except ValueError:
                self.skipped_lines += 1
                continue
            if isinstance(message, dict):
                yield message
            else:
                self.skipped_lines += 1

    async def wait(self) -> int:
        return await self._process.wait()

    async def stop(self, grace: float = 5.0) -> int:
        """Closing its input asks the agent to finish; it is terminated after ``grace`` seconds and
        killed after as many again.
        """
        if self._process.returncode is None:
            stdin = self._process.stdin
            if stdin is not None and not stdin.is_closing():
                stdin.close()
            for signum in (None, signal.SIGTERM, _SIGKILL):
                if signum is not None:
                    self._signal(signum)
                try:
                    await asyncio.wait_for(self._process.wait(), grace)
                    break
                except TimeoutError:
                    continue
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(asyncio.shield(self._stderr_task), grace)
        self._stderr_task.cancel()
        return await self._process.wait()

    def _signal(self, signum: int) -> None:
        """The agent leads its own process group, so the tools it started stop with it."""
        with contextlib.suppress(ProcessLookupError, PermissionError):
            if hasattr(os, "killpg"):
                os.killpg(self._process.pid, signum)
            elif signum == _SIGKILL:
                self._process.kill()
            else:
                self._process.terminate()

    async def _drain_stderr(self) -> None:
        stderr = self._process.stderr
        if stderr is None:
            return
        while True:
            try:
                line = await stderr.readline()
            except ValueError:
                continue
            if not line:
                return
            self._stderr.append(line.decode(errors="replace").rstrip()[:500])
