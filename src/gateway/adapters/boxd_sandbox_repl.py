"""The interpreter a boxd sandbox runs, uploaded into each machine as one file.

Not imported by the gateway to run code: the boxd adapter reads this module's
source and writes it into the machine, where the machine's own ``python3``
runs it. It therefore uses the standard library alone and nothing newer than
Python 3.10.

``serve`` listens on a Unix socket beside the file and runs every program it
is sent in one ``__main__`` namespace, so variables and imports persist from
one call to the next, as the code-execution contract requires of a session.
``run PATH TIMEOUT`` is what each execute calls: it starts the server when none
answers, sends it the program in PATH, and prints the result as one JSON
object on stdout. The server deletes PATH once it has read it, so a program is
never run twice from the same file.
"""

from __future__ import annotations

import ast
import contextlib
import fcntl
import io
import json
import os
import signal
import site
import socket
import subprocess
import sys
import threading
import time
import traceback
import types
from collections.abc import Iterator
from types import FrameType, SimpleNamespace, TracebackType
from typing import Any

HOME = os.path.dirname(os.path.abspath(__file__))
SOCKET = os.path.join(HOME, "repl.sock")
WORKSPACE = os.environ.get("OTARI_WORKSPACE", os.path.expanduser("~/workspace"))
TIMEOUT_EXIT_CODE = 124
# What a program that took the interpreter down with it reports, as a shell
# reports a process killed by SIGKILL.
LOST_EXIT_CODE = 137
RESTARTED = "The interpreter was restarted, so variables from earlier calls are gone.\n"
_STARTED_MARKER = os.path.join(HOME, "repl.started")
_CELL = "<cell>"
_START_WAIT_S = 10.0
# The most of each stream a result carries. The rest is dropped in the machine,
# so a program that prints without end never reaches the gateway whole.
OUTPUT_LIMIT_BYTES = 1024 * 1024

# Set by the alarm when a program's time is up. The alarm raises
# KeyboardInterrupt, which ``except Exception`` in the program does not catch,
# and this flag tells that interrupt from any other.
_timed_out = False


def _on_alarm(signum: int, frame: FrameType | None) -> None:
    del signum, frame
    global _timed_out  # noqa: PLW0603 - the one flag the alarm and the runner share
    _timed_out = True
    raise KeyboardInterrupt


def _user_traceback(exc: BaseException) -> str:
    """The traceback from the program's own frames, without this module's."""
    tb: TracebackType | None = exc.__traceback__
    while tb is not None and tb.tb_frame.f_code.co_filename != _CELL:
        tb = tb.tb_next
    return "".join(traceback.format_exception(type(exc), exc, tb))


def _bounded_capture(reader: socket.socket, limit: int) -> Any:
    """Drain ``reader`` in the background, keeping only the first ``limit`` bytes.

    The rest is counted and dropped as it arrives, so a program that prints
    without end cannot fill the machine's disk either. Returns an object with
    ``limit``, ``read()`` (the kept text and the bytes written) and
    ``finish()``.
    """
    data = bytearray()
    written = 0
    settled = False

    def drain() -> None:
        nonlocal written
        with reader:
            try:
                while chunk := reader.recv(65536):
                    written += len(chunk)
                    remaining = limit - len(data)
                    if remaining > 0:
                        data.extend(chunk[:remaining])
            except OSError:
                # finish() closed the reader to stop a background descendant.
                pass

    thread = threading.Thread(target=drain, daemon=True)
    thread.start()

    def settle() -> None:
        # A program's own output closes the writer, so EOF arrives at once. A
        # background descendant may still hold it, and must not hang the call.
        nonlocal settled
        if settled:
            return
        thread.join(timeout=0.2)
        if thread.is_alive():
            with contextlib.suppress(OSError):
                reader.shutdown(socket.SHUT_RD)
            reader.close()
            thread.join(timeout=0.2)
        settled = True

    def read() -> tuple[str, int]:
        settle()
        return bytes(data).decode("utf-8", errors="replace"), written

    return SimpleNamespace(limit=limit, read=read, finish=settle)


@contextlib.contextmanager
def _captured(fd: int) -> Iterator[tuple[io.TextIOWrapper, Any]]:
    """Point ``fd`` at a bounded pipe for the block, so a subprocess's output is caught too."""
    reader, writer = socket.socketpair()
    saved = os.dup(fd)
    try:
        os.dup2(writer.fileno(), fd)
    finally:
        writer.close()
    capture = _bounded_capture(reader, OUTPUT_LIMIT_BYTES)
    stream = io.TextIOWrapper(io.FileIO(fd, "w", closefd=False), encoding="utf-8", errors="replace", write_through=True)
    try:
        yield stream, capture
    finally:
        # A program that closed the stream has already ended it. A flush error must not skip
        # putting the descriptor back, or the next program writes into the pipe.
        with contextlib.suppress(ValueError):
            stream.flush()
        os.dup2(saved, fd)
        os.close(saved)
        capture.finish()


def _read(capture: Any, name: str) -> tuple[str, str]:
    """The first :data:`OUTPUT_LIMIT_BYTES` of ``capture``, and a note when that was not all of it."""
    text, size = capture.read()
    if size <= capture.limit:
        return text, ""
    return text, f"The program wrote {size} bytes to {name}; only the first {capture.limit} are kept.\n"


def _write_err(err: io.TextIOWrapper, text: str) -> None:
    """Report on ``err``, or straight to the captured descriptor once the program has closed it."""
    try:
        err.write(text)
    except ValueError:
        os.write(2, text.encode("utf-8", "replace"))


def run_program(namespace: dict[str, Any], source: str, timeout_s: float) -> dict[str, Any]:
    """Run ``source`` in ``namespace`` and report what it printed and how it ended.

    What the program and any process it starts write to stdout and stderr is
    reported, in the order written, up to :data:`OUTPUT_LIMIT_BYTES` of each.
    A bare expression on the last line is echoed, as a REPL does. A program
    that raises is reported with ``return_code`` 1 and its traceback on
    stderr; one that runs past ``timeout_s`` with 124, even where it caught
    the interrupt and ended some other way.
    """
    global _timed_out  # noqa: PLW0603 - reset before each program
    _timed_out = False
    return_code = 0
    timeout_reported = False
    # Kept outside the captures, so the note survives a program that filled
    # stderr past the limit before its time ran out.
    timeout_note = ""
    sys.stdout.flush()
    sys.stderr.flush()
    with _captured(1) as (out, out_capture), _captured(2) as (err, err_capture):
        previous = signal.signal(signal.SIGALRM, _on_alarm)
        signal.setitimer(signal.ITIMER_REAL, max(timeout_s, 0.001))
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                tree = ast.parse(source, _CELL)
                last: ast.Expression | None = None
                if tree.body and isinstance(tail := tree.body[-1], ast.Expr):
                    tree.body.pop()
                    last = ast.Expression(tail.value)
                exec(compile(tree, _CELL, "exec"), namespace)  # noqa: S102 - running the program is the point
                if last is not None:
                    value = eval(compile(last, _CELL, "eval"), namespace)  # noqa: S307 - the program's own last line
                    if value is not None:
                        print(repr(value), file=out)
        except SystemExit as exc:
            if isinstance(exc.code, int):
                return_code = exc.code
            elif exc.code is not None:
                _write_err(err, f"{exc.code}\n")
                return_code = 1
        except BaseException as exc:  # noqa: BLE001 - every failure of the program is its result
            if _timed_out:
                timeout_note = f"Execution timed out after {int(timeout_s)}s\n"
                return_code = TIMEOUT_EXIT_CODE
                timeout_reported = True
            else:
                _write_err(err, _user_traceback(exc))
                return_code = 1
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
        if _timed_out and not timeout_reported:
            timeout_note = f"Execution timed out after {int(timeout_s)}s\n"
            return_code = TIMEOUT_EXIT_CODE
        for stream in (out, err):
            with contextlib.suppress(ValueError):
                stream.flush()
    # Read after the descriptors are restored, or the pipe's writer is still
    # open and every call waits out the drain timeout.
    stdout, stdout_note = _read(out_capture, "stdout")
    stderr, stderr_note = _read(err_capture, "stderr")
    return {
        "stdout": stdout,
        "stderr": timeout_note + stderr + stdout_note + stderr_note,
        "return_code": return_code,
    }


def _receive(conn: socket.socket) -> bytes:
    chunks = []
    while chunk := conn.recv(65536):
        chunks.append(chunk)
    return b"".join(chunks)


def serve() -> None:
    """Answer programs over the socket, one at a time, in one namespace."""
    os.makedirs(WORKSPACE, exist_ok=True)
    os.chdir(WORKSPACE)
    sys.path.insert(0, WORKSPACE)
    # An imported module's bytecode would otherwise land in the workspace and
    # be collected as a file the run produced.
    sys.dont_write_bytecode = True
    # So a package the program installs with ``pip install`` imports in the
    # same session: the user site is only on the path if it exists at startup.
    os.makedirs(site.getusersitepackages(), exist_ok=True)
    site.addsitedir(site.getusersitepackages())
    # The programs' namespace is a module standing in as ``__main__``, so what
    # one call defines is found by name in the next (``pickle`` looks classes
    # up there). This file's own globals stay apart from it.
    main = types.ModuleType("__main__")
    namespace: dict[str, Any] = main.__dict__
    namespace["__builtins__"] = __builtins__
    sys.modules["__main__"] = main
    for stale in (SOCKET, SOCKET + ".tmp"):
        with contextlib.suppress(FileNotFoundError):
            os.unlink(stale)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    # Bound under a temporary name and renamed, so a client never connects to
    # a socket that is not listening yet.
    server.bind(SOCKET + ".tmp")
    # A one-deep accept queue is full as soon as a second client connects, and
    # macOS answers that with ECONNREFUSED rather than queueing it, which used
    # to make a client start a second interpreter.
    server.listen(64)
    os.rename(SOCKET + ".tmp", SOCKET)
    while True:
        conn, _ = server.accept()
        with conn:
            try:
                request = json.loads(_receive(conn))
                with open(request["path"], encoding="utf-8") as f:
                    source = f.read()
                os.unlink(request["path"])
                result = run_program(namespace, source, float(request["timeout"]))
            except BaseException:  # noqa: BLE001 - a bad request, or an alarm landing late, never ends the session
                result = {"stdout": "", "stderr": traceback.format_exc(), "return_code": 1}
            # A client that went away (its call was cancelled) loses this
            # result, and the session goes on.
            with contextlib.suppress(OSError):
                conn.sendall(json.dumps(result).encode())


def _connect() -> socket.socket:
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        client.connect(SOCKET)
    except OSError:
        client.close()
        raise
    return client


def _start_server() -> socket.socket:
    env = dict(os.environ)
    # The machine's Python is the system's, which refuses ``pip install``
    # unless told otherwise. A sandbox's machine is the program's own.
    env.setdefault("PIP_BREAK_SYSTEM_PACKAGES", "1")
    with open(os.path.join(HOME, "repl.log"), "ab") as log:
        subprocess.Popen(  # noqa: S603 - this file, run by this interpreter
            [sys.executable, os.path.abspath(__file__), "serve"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=log,
            env=env,
            start_new_session=True,
            close_fds=True,
        )
    deadline = time.monotonic() + _START_WAIT_S
    while True:
        try:
            return _connect()
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.02)


def _connect_or_start() -> tuple[socket.socket, bool]:
    """A connection to the server, and whether this call had to start it again.

    Under a lock, so two first calls never start two servers.
    """
    with open(os.path.join(HOME, "repl.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            return _connect(), False
        except OSError:
            # The path existing means a server is there or starting: a full
            # accept queue clears as it accepts, so wait rather than replace it.
            if os.path.exists(SOCKET):
                deadline = time.monotonic() + _START_WAIT_S
                while time.monotonic() < deadline:
                    time.sleep(0.02)
                    try:
                        return _connect(), False
                    except OSError:
                        continue
            restarted = os.path.exists(_STARTED_MARKER)
            client = _start_server()
            with open(_STARTED_MARKER, "w"):
                pass
            return client, restarted


def run(path: str, timeout_s: float) -> None:
    """Send the program at ``path`` to the server, starting it if none answers."""
    client, restarted = _connect_or_start()
    with client:
        client.sendall(json.dumps({"path": path, "timeout": timeout_s}).encode())
        client.shutdown(socket.SHUT_WR)
        answer = _receive(client)
    if answer:
        result = json.loads(answer)
    else:
        # The server died while the program ran: the program took it down.
        result = {
            "stdout": "",
            "stderr": "The program ended the interpreter, so variables from earlier calls are gone.\n",
            "return_code": LOST_EXIT_CODE,
        }
    if restarted:
        result["stderr"] = RESTARTED + result["stderr"]
    sys.stdout.write(json.dumps(result))


if __name__ == "__main__":
    if sys.argv[1:2] == ["serve"]:
        serve()
    elif sys.argv[1:2] == ["run"] and len(sys.argv) == 4:
        run(sys.argv[2], float(sys.argv[3]))
    else:
        sys.exit("usage: boxd_sandbox_repl.py serve | run PATH TIMEOUT")
