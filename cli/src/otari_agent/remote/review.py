"""A read-only look at what changed in a project: Git's status and its diff against ``HEAD``, bounded.

Git can run programs a repository configures (an fsmonitor hook, clean and smudge filters, external
diff and textconv drivers), and a session's agent can write that configuration. A review turns each
of them off, takes no optional lock, fetches nothing and leaves submodules alone, so it runs and
writes nothing of the repository's own.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
from pathlib import Path
from typing import Any

from otari_agent.remote import contract

MAX_FILES = 200
MAX_PATH_CHARS = 1024
MAX_DIFF_CHARS = contract.MAX_TEXT_CHARS
REVIEW_TIMEOUT_S = 15.0
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
_INHERITED_ENV = ("PATH", "HOME", "USER", "LOGNAME", "TMPDIR")
_GIT_ENV = {
    "GIT_OPTIONAL_LOCKS": "0",
    "GIT_NO_LAZY_FETCH": "1",
    "GIT_TERMINAL_PROMPT": "0",
    "LC_ALL": "C",
}
_DIFF_OPTIONS = ("--no-color", "--no-ext-diff", "--no-textconv", "--ignore-submodules=all", "-M", "--relative")
# Highest first: a file both staged and changed again shows as what it is against HEAD.
_STATUSES = (
    ("R", "renamed"),
    ("C", "copied"),
    ("A", "added"),
    ("D", "deleted"),
    ("T", "type_changed"),
    ("M", "modified"),
)


class ReviewError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


async def review(project: Path, *, git: str = "git") -> dict[str, Any]:
    """The project's changes as a ``workspace.reviewed`` payload, without its ``command_id``.

    Raises ``ReviewError`` with ``not_a_repository`` outside Git, and ``review_failed`` or
    ``review_timed_out`` when Git does not answer.
    """
    try:
        return await asyncio.wait_for(_review(project, git), REVIEW_TIMEOUT_S)
    except TimeoutError:
        raise ReviewError("review_timed_out") from None


async def _review(project: Path, git: str) -> dict[str, Any]:
    base = [git, "--no-pager", "-c", "core.fsmonitor=false"]
    code, found, _ = await _git(project, [*base, "rev-parse", "--show-prefix"])
    if code != 0:
        raise ReviewError("not_a_repository")
    prefix = found.decode(errors="surrogateescape").strip()
    command = [*base, *await _filters_off(project, base)]

    status = await _checked(
        project,
        [
            *command,
            "status",
            "--porcelain=v2",
            "-z",
            "--branch",
            "--ignore-submodules=all",
            "--untracked-files=normal",
            "--",
            ".",
        ],
    )
    branch, head, entries = _parse_status(status, prefix)
    against = head or EMPTY_TREE
    counts = _parse_numstat(
        await _checked(project, [*command, "diff", against, "--numstat", "-z", *_DIFF_OPTIONS, "--", "."])
    )
    code, diff, cut = await _git(
        project, [*command, "diff", against, *_DIFF_OPTIONS, "--", "."], limit=MAX_DIFF_CHARS * 4
    )
    if code != 0 and not cut:
        raise ReviewError("review_failed")
    text = diff.decode(errors="replace")
    files = [_readable({**entry, **counts.get(entry["path"], {})}) for entry in entries]
    listed = [file for file in files if len(file["path"]) <= MAX_PATH_CHARS][:MAX_FILES]
    return {
        "branch": branch,
        "head": head,
        "files": listed,
        "more_files": len(files) - len(listed),
        "diff": text[:MAX_DIFF_CHARS],
        "diff_truncated": cut or len(text) > MAX_DIFF_CHARS,
    }


async def _filters_off(project: Path, base: list[str]) -> list[str]:
    """``-c`` options emptying every filter any configuration file names."""
    code, found, _ = await _git(project, [*base, "config", "--name-only", "-z", "--get-regexp", r"^filter\."])
    if code not in (0, 1):
        raise ReviewError("review_failed")
    drivers = {name.split(".", 1)[1].rsplit(".", 1)[0] for name in _fields(found) if name.count(".") >= 2}
    return [
        part
        for driver in sorted(drivers)
        for key in ("clean", "smudge", "process")
        for part in ("-c", f"filter.{driver}.{key}=")
    ]


async def _checked(project: Path, argv: list[str]) -> bytes:
    code, out, cut = await _git(project, argv)
    if code != 0 or cut:
        raise ReviewError("review_failed")
    return out


async def _git(project: Path, argv: list[str], *, limit: int = 4 << 20) -> tuple[int, bytes, bool]:
    """Git's exit code and up to ``limit`` bytes of its output; past that, Git is stopped and the
    third value is true.
    """
    env = {name: os.environ[name] for name in _INHERITED_ENV if name in os.environ}
    try:
        process = await asyncio.create_subprocess_exec(
            *argv,
            cwd=project,
            env={**env, **_GIT_ENV},
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        raise ReviewError("git_unavailable") from None
    assert process.stdout is not None
    try:
        out = bytearray()
        while len(out) <= limit and (chunk := await process.stdout.read(1 << 16)):
            out += chunk
        cut = len(out) > limit
        if cut:
            _stop(process)
        return await process.wait(), bytes(out[:limit]), cut
    finally:
        if process.returncode is None:
            _stop(process)
            await process.wait()


def _stop(process: asyncio.subprocess.Process) -> None:
    """Stops Git and whatever it started, which would otherwise hold its output open."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        if hasattr(os, "killpg"):
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()


def _fields(raw: bytes) -> list[str]:
    return [field.decode(errors="surrogateescape") for field in raw.split(b"\0") if field]


def _parse_status(raw: bytes, prefix: str) -> tuple[str | None, str | None, list[dict[str, Any]]]:
    """Git names a path from the repository's top; a review names it from the project, and leaves
    out where a file renamed into the project came from.
    """
    branch = head = None
    entries: list[dict[str, Any]] = []
    fields = iter(_fields(raw))
    for field in fields:
        kind, _, rest = field.partition(" ")
        if kind == "#":
            key, _, value = rest.partition(" ")
            if key == "branch.oid" and value != "(initial)":
                head = value
            elif key == "branch.head" and value != "(detached)":
                branch = value
        elif kind == "?":
            entries.append({"path": rest, "status": "untracked"})
        elif kind == "u":
            entries.append({"path": rest.split(" ", 9)[9], "status": "conflicted"})
        elif kind == "1":
            entries.append({"path": rest.split(" ", 7)[7], "status": _status(rest[:2])})
        elif kind == "2":
            path = rest.split(" ", 8)[8]
            entries.append({"path": path, "status": _status(rest[:2]), "previous_path": next(fields, "")})
    for entry in entries:
        entry["path"] = entry["path"].removeprefix(prefix)
        previous = entry.pop("previous_path", None)
        if previous is not None and previous.startswith(prefix):
            entry["previous_path"] = previous.removeprefix(prefix)
    return branch, head, entries


def _status(xy: str) -> str:
    return next((name for letter, name in _STATUSES if letter in xy), "modified")


def _readable(file: dict[str, Any]) -> dict[str, Any]:
    """A name that is not UTF-8 shows a replacement character for each byte it cannot decode."""
    for key in ("path", "previous_path"):
        if key in file:
            file[key] = file[key].encode(errors="surrogateescape").decode(errors="replace")
    return file


def _parse_numstat(raw: bytes) -> dict[str, dict[str, int | None]]:
    counts: dict[str, dict[str, int | None]] = {}
    fields = iter(_fields(raw))
    for field in fields:
        added, removed, path = field.split("\t", 2)
        if not path:
            next(fields, "")
            path = next(fields, "")
        binary = added == "-"
        counts[path] = {"insertions": None if binary else int(added), "deletions": None if binary else int(removed)}
    return counts
