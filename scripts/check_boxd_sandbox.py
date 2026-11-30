"""Check the boxd code-execution adapter against real boxd machines.

    BOXD_API_KEY=... uv run --extra boxd python scripts/check_boxd_sandbox.py --region nyc

Drives ``BoxdCodeExecutionAdapter`` through what the gateway asks of a session:
stateful executes, a failing program, a timeout, a child process's output,
``pip install``, output over the limit, a class pickled across calls, an
interpreter the program killed, uploads, the workspace listing, a 5 MiB file
read back and compared by hash, the output budget, a session held across
requests and resumed (also after the machine hibernated), and a resume of a
released session. Each lease creates a machine and the
adapter deletes it when the lease ends, as it does in the gateway, so a run
leaves nothing behind. The key is the one the gateway would use; the machines
count against that boxd organization. A run that fails partway deletes the
machines it made before it exits.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
import sys
import time
from collections.abc import Awaitable, Callable
from typing import Any

from gateway.adapters.boxd_code_execution_adapter import BoxdCodeExecutionAdapter
from gateway.ports.code_execution_port import CodeExecutionSession, OutputOverBudget, SandboxSessionGoneError

_TTL_S = 900.0
_KEEP_S = 900.0
_FIVE_MIB = 5 * 1024 * 1024


class _Run:
    def __init__(self) -> None:
        self.failed = 0
        self.machines: list[str] = []

    async def check(self, name: str, step: Callable[[], Awaitable[str]]) -> None:
        started = time.monotonic()
        try:
            detail = await step()
        except Exception as exc:  # noqa: BLE001 - a failed check is reported and the run goes on
            self.failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
            return
        print(f"pass {name} ({time.monotonic() - started:.2f}s) {detail}")


async def _stdout(session: CodeExecutionSession, code: str, timeout_s: float = 30) -> str:
    block = await session.execute(code, language="python", timeout_s=timeout_s)
    if block.content.return_code != 0:
        msg = f"return code {block.content.return_code}: {block.content.stderr[-300:]}"
        raise AssertionError(msg)
    return block.content.stdout


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


async def _one_request(run: _Run, adapter: BoxdCodeExecutionAdapter) -> None:
    started = time.monotonic()
    async with adapter.open_session(timeout_s=30, session_ttl_s=_TTL_S) as session:
        run.machines.append(session.session_id)
        print(f"lease {session.session_id} ready in {time.monotonic() - started:.2f}s")

        async def stateful() -> str:
            await _stdout(session, "import math\nx = 41")
            out = await _stdout(session, "x + 1")
            _expect(out == "42\n", f"stdout {out!r}")
            return "x survived between calls"

        async def failing() -> str:
            block = await session.execute("raise ValueError('boom')", language="python", timeout_s=30)
            _expect(block.content.return_code == 1, f"return code {block.content.return_code}")
            _expect("ValueError: boom" in block.content.stderr, block.content.stderr)
            return "return code 1 with the traceback"

        async def timeout() -> str:
            block = await session.execute("import time\ntime.sleep(30)", language="python", timeout_s=3)
            _expect(block.content.return_code == 124, f"return code {block.content.return_code}")
            out = await _stdout(session, "x")
            _expect(out == "41\n", "the namespace did not survive the timeout")
            return "124, and the session kept its variables"

        async def subprocess_output() -> str:
            out = await _stdout(session, "import os\nos.system('echo from a subprocess')")
            _expect(out.startswith("from a subprocess\n"), f"stdout {out!r}")
            return "a child process's output comes back"

        async def pip_install() -> str:
            out = await _stdout(
                session,
                "import subprocess, sys\n"
                "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'six'], check=True)\n"
                "import six\n"
                "six.__name__",
                timeout_s=120,
            )
            _expect(out.rstrip().endswith("'six'"), f"stdout {out[-300:]!r}")
            return "installed and imported in the same session"

        async def restarted() -> str:
            block = await session.execute(
                "import os, signal\nos.kill(os.getpid(), signal.SIGKILL)", language="python", timeout_s=30
            )
            _expect(block.content.return_code == 137, f"return code {block.content.return_code}")
            block = await session.execute("print('fresh')", language="python", timeout_s=30)
            _expect(block.content.stdout == "fresh\n", block.content.stdout)
            _expect("restarted" in block.content.stderr, f"stderr {block.content.stderr!r}")
            await _stdout(session, "import math\nx = 41")
            return "137, then a fresh interpreter that says so"

        async def large_output() -> str:
            block = await session.execute("print('x' * (3 * 1024 * 1024))", language="python", timeout_s=30)
            limit = 1024 * 1024
            _expect(len(block.content.stdout) == limit, f"stdout of {len(block.content.stdout)} characters")
            _expect("only the first" in block.content.stderr, f"stderr {block.content.stderr[-300:]!r}")
            return f"3 MiB printed, {limit} bytes came back with a note"

        async def pickled_class() -> str:
            await _stdout(session, "class Point:\n    def __init__(self, x):\n        self.x = x")
            out = await _stdout(session, "import pickle\npickle.loads(pickle.dumps(Point(3))).x")
            _expect(out == "3\n", f"stdout {out!r}")
            return "a class from one call pickles in the next"

        async def files() -> str:
            await session.put_file("inputs/data.csv", b"a,b\n1,2\n", mime_type="text/csv")
            out = await _stdout(
                session,
                "import csv\n"
                "rows = list(csv.reader(open('inputs/data.csv')))\n"
                "import os\nos.makedirs('out', exist_ok=True)\n"
                "open('out/report.txt', 'w').write(str(len(rows)))\n"
                "len(rows)",
            )
            _expect(out == "2\n", f"stdout {out!r}")
            listed = {entry.path: entry for entry in await session.list_files()}
            _expect(set(listed) == {"inputs/data.csv", "out/report.txt"}, f"listing {sorted(listed)}")
            _expect(listed["out/report.txt"].size_bytes == 1, "size")
            _expect(listed["out/report.txt"].modified_at is not None, "no modification time")
            data = b"".join([chunk async for chunk in session.read_file("out/report.txt", budget_bytes=100)])
            _expect(data == b"2", f"read {data!r}")
            return "upload, listing with size and time, read back"

        async def big_file() -> str:
            payload = os.urandom(_FIVE_MIB)
            await session.put_file("big.bin", payload, mime_type="application/octet-stream")
            out = await _stdout(session, "import hashlib\nhashlib.sha256(open('big.bin','rb').read()).hexdigest()")
            _expect(out.strip().strip("'") == hashlib.sha256(payload).hexdigest(), "hash inside the machine")
            data = b"".join([chunk async for chunk in session.read_file("big.bin", budget_bytes=_FIVE_MIB)])
            _expect(hashlib.sha256(data).digest() == hashlib.sha256(payload).digest(), "hash read back")
            return "5 MiB in and out, sha256 equal"

        async def budget() -> str:
            try:
                async for _ in session.read_file("big.bin", budget_bytes=_FIVE_MIB - 1):
                    pass
            except OutputOverBudget:
                return "refused one byte over"
            raise AssertionError("a file over the budget was read")

        for name, step in [
            ("stateful executes", stateful),
            ("failing program", failing),
            ("timeout", timeout),
            ("subprocess output", subprocess_output),
            ("pip install", pip_install),
            ("large output is cut", large_output),
            ("class pickles across calls", pickled_class),
            ("interpreter killed and restarted", restarted),
            ("files", files),
            ("5 MiB round trip", big_file),
            ("output budget", budget),
        ]:
            await run.check(name, step)


async def _held_across_requests(run: _Run, adapter: BoxdCodeExecutionAdapter, client: Any) -> None:
    async with adapter.open_session(timeout_s=30, session_ttl_s=_TTL_S, keep_alive_s=_KEEP_S) as session:
        kept = session.session_id
        run.machines.append(kept)
        await _stdout(session, "carried = 'across requests'")
        await session.put_file("note.txt", b"kept", mime_type="text/plain")

    async def resumed() -> str:
        async with adapter.open_session(
            timeout_s=30, session_ttl_s=_TTL_S, resume=kept, keep_alive_s=_KEEP_S
        ) as session:
            _expect(session.session_id == kept, "a different machine")
            out = await _stdout(session, "carried")
            _expect(out == "'across requests'\n", f"stdout {out!r}")
        return f"{kept} resumed with its variables"

    async def resumed_after_hibernate() -> str:
        await client.machines.hibernate(kept)
        for _ in range(60):
            if (await client.machines.get(kept)).status == "hibernated":
                break
            await asyncio.sleep(2)
        else:
            raise AssertionError(f"{kept} did not hibernate within 120s")
        started = time.monotonic()
        async with adapter.open_session(timeout_s=30, session_ttl_s=_TTL_S, resume=kept) as session:
            out = await _stdout(session, "carried, open('note.txt').read()")
        _expect(out == "('across requests', 'kept')\n", f"stdout {out!r}")
        return f"woke and ran in {time.monotonic() - started:.2f}s, variables and files kept"

    async def released_is_gone() -> str:
        try:
            async with adapter.open_session(timeout_s=30, session_ttl_s=_TTL_S, resume=kept):
                pass
        except SandboxSessionGoneError:
            return "SandboxSessionGoneError"
        raise AssertionError("a released machine resumed")

    await run.check("held and resumed", resumed)
    await run.check("resumed after hibernating", resumed_after_hibernate)
    await run.check("released session is gone", released_is_gone)


async def _delete_left_behind(client: Any, run: _Run) -> None:
    """Delete any machine this run made that a failed check left in place."""
    from boxd.errors import NotFoundError

    for machine_id in dict.fromkeys(run.machines):
        try:
            await client.machines.delete(machine_id)
        except NotFoundError:
            continue
        except Exception as exc:  # noqa: BLE001 - reported, never in place of the run's own error
            # A machine left behind is billable, so it fails the run rather than
            # letting the last line say every check passed.
            run.failed += 1
            print(f"FAIL cleanup {machine_id}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        print(f"deleted {machine_id}, which a failed check left behind")


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--region", default=os.environ.get("BOXD_REGION"))
    parser.add_argument("--name-prefix", default="otari-sandbox-check")
    parser.add_argument("--label", action="append", default=[], help="key=value, added to each machine")
    args = parser.parse_args()
    key = os.environ.get("BOXD_API_KEY")
    if not key:
        print("BOXD_API_KEY is not set", file=sys.stderr)
        return 2
    labels = dict(item.split("=", 1) for item in args.label)
    adapter = BoxdCodeExecutionAdapter(lambda: key, region=args.region, name_prefix=args.name_prefix, labels=labels)

    from boxd import AsyncBoxd

    run = _Run()
    async with AsyncBoxd(api_key=key, region=args.region) as client:
        try:
            await _one_request(run, adapter)
            await _held_across_requests(run, adapter, client)
        finally:
            await _delete_left_behind(client, run)
    print(f"machines: {' '.join(run.machines)}")
    print("all checks passed" if not run.failed else f"{run.failed} check(s) failed")
    return 1 if run.failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
