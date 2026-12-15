"""Report which repository and branch an agent's session is working in, so Otari can price a branch.

`otari hook` calls :func:`report_task` on every tool call. It reads ``HEAD`` as a
file, compares it with what the session last reported, and queues a report only
when the pair changed, so a tool call pays for a few small reads and nothing else.

Off unless ``OTARI_HOOK_REPORT_TASK`` is set, which `otari receipts on` does for
the tools `otari setup` connected: a repository or branch name can say what the
work is, and a session keeps nothing of the kind by default. The value setup
writes holds only while receipts are still on, so `otari receipts off` also
stops a session that is already running.

A report goes to the server and key ``OTARI_URL`` and ``OTARI_API_KEY`` name
together, else to the ones `otari setup` stored. The sender is a detached
process and the only one that reads the key, so the hook never touches the key
store. Nothing is sent to a server that neither names. A report is queued under
the server it was made for, and no other server is ever sent it.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import secrets
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from otari_agent import report

TASKS_PATH = "/api/v1/agent-tasks"
MAX_REPO_LENGTH = 200
MAX_BRANCH_LENGTH = 255
_ON = ("1", "true", "on")
# What `otari receipts on` sets: on for as long as that choice stands, unlike a value someone exported.
MANAGED = "setup"
_OFF = ("off", "0", "false")
_HEAD_REF = "ref: refs/heads/"
# Git matches section and variable names case-insensitively, but a subsection name exactly.
_ORIGIN_SECTION = re.compile(r'^\[\s*(?i:remote)\s+"origin"\s*\]$')
_INCLUDE_SECTION = re.compile(r"^\[\s*include\s*\]$", re.IGNORECASE)
_URL_LINE = re.compile(r"^url\s*=\s*(.+)$", re.IGNORECASE)
_PATH_LINE = re.compile(r"^path\s*=\s*(.+)$", re.IGNORECASE)
_MAX_INCLUDE_DEPTH = 5
_QUERY_OR_FRAGMENT = re.compile(r"[?#].*$")
_DRIVE_PATH = re.compile(r"^[A-Za-z]:[\\/]")
_FILE_SCHEME = "file://"
# How often a hook that has nothing new to report starts a sender for reports still waiting.
_RETRY_EVERY_S = 60
# A state file older than this belongs to a session that ended long ago.
_STATE_MAX_AGE_S = 30 * 24 * 3600


@dataclass(frozen=True)
class TaskContext:
    """The work a session is doing, as Git names it."""

    repo: str
    branch: str


def enabled(env: Mapping[str, str]) -> bool:
    if env.get("OTARI_HOOK_REPORT", "").strip().lower() in _OFF:
        return False
    value = env.get("OTARI_HOOK_REPORT_TASK", "").strip().lower()
    if value == MANAGED:
        from otari_agent._common import receipts_on  # noqa: PLC0415 - only a session setup started pays for it

        return receipts_on()
    return value in _ON


def _git_dirs(root: Path) -> tuple[Path, Path] | None:
    """The directory holding this checkout's ``HEAD`` and the one holding the repository's config.

    They differ in a linked worktree, where ``.git`` is a file naming a directory
    of the main repository, and that directory names the shared one in ``commondir``.
    """
    dot_git = root / ".git"
    if dot_git.is_dir():
        return dot_git, dot_git
    pointer = dot_git.read_text(encoding="utf-8").strip()
    if not pointer.startswith("gitdir:"):
        return None
    git_dir = (root / pointer[len("gitdir:") :].strip()).resolve()
    try:
        common = (git_dir / (git_dir / "commondir").read_text(encoding="utf-8").strip()).resolve()
    except OSError:
        common = git_dir
    return git_dir, common


def _origin_url(common: Path) -> str | None:
    return _config_origin(common / "config", 0)


def _uncommented(line: str) -> str:
    """`line` without its Git comment: ``#`` or ``;`` starts one, except inside double quotes."""
    quoted = escaped = False
    for index, char in enumerate(line):
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == '"':
            quoted = not quoted
        elif char in "#;" and not quoted:
            return line[:index]
    return line


def _config_origin(config: Path, depth: int) -> str | None:
    """The first ``origin`` URL set in `config` or a file it includes: the one Git fetches from."""
    try:
        lines = config.read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError):
        return None
    section = ""
    url = None
    for raw in lines:
        line = _uncommented(raw).strip()
        if line.startswith("["):
            section = "origin" if _ORIGIN_SECTION.match(line) else "include" if _INCLUDE_SECTION.match(line) else ""
        elif section == "origin" and (found := _URL_LINE.match(line)):
            url = url or found.group(1).strip().strip('"')
        elif section == "include" and depth < _MAX_INCLUDE_DEPTH and (found := _PATH_LINE.match(line)):
            target = Path(found.group(1).strip().strip('"'))
            with contextlib.suppress(RuntimeError):
                target = target.expanduser()
            url = url or _config_origin(config.parent / target, depth + 1)
    return url


def repo_name(url: str) -> str | None:
    """Fold a remote URL to ``owner/name``; the host and any credential, query or fragment in it are dropped."""
    if "://" in url:
        url = _QUERY_OR_FRAGMENT.sub("", url)
    local = url.lower().startswith(_FILE_SCHEME) or url.startswith(("/", "\\", ".", "~")) or _DRIVE_PATH.match(url)
    if local or ("://" not in url and ":" not in url):
        # A path on this machine: its parent directories are not an owner, and may hold a username.
        path = url.replace("\\", "/").rstrip("/").rpartition("/")[2]
    elif "://" in url:
        path = url.split("://", 1)[1].partition("/")[2]
    else:
        path = url.rpartition(":")[2]
    parts = [part for part in path.removesuffix("/").removesuffix(".git").split("/") if part]
    return "/".join(parts[-2:]) if parts else None


def read_context(root: Path) -> TaskContext | None:
    """The repository and branch checked out at ``root``, or None on a detached ``HEAD`` or an unreadable one.

    The repository is its ``origin`` remote folded to ``owner/name``, else the name
    of the directory the repository lives in. Never a full path, which would carry
    a username.
    """
    try:
        dirs = _git_dirs(root)
        if dirs is None:
            return None
        git_dir, common = dirs
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    if not head.startswith(_HEAD_REF):
        return None
    branch = head[len(_HEAD_REF) :]
    url = _origin_url(common)
    repo = (repo_name(url) if url else None) or (common.parent.name if common.name == ".git" else root.name)
    if not branch or not repo:
        return None
    return TaskContext(repo=repo[:MAX_REPO_LENGTH], branch=branch[:MAX_BRANCH_LENGTH])


def _otari_dir(home: Path | None) -> Path:
    return (home or Path.home()) / ".otari"


def default_queue(home: Path | None = None) -> Path:
    # A queue of its own: a key the server refuses here must not hold gate reports behind it.
    return _otari_dir(home) / "outbox" / "tasks"


def _server_id(server: str) -> str:
    return hashlib.sha256(server.encode()).hexdigest()[:16]


def queue_for(server: str, home: Path | None = None) -> Path:
    """Where reports for `server` wait, so a sender for another server never finds them."""
    return default_queue(home) / _server_id(server)


def _retry_waiting(home: Path | None) -> None:
    """Start a sender for each server whose reports still wait, at most once per `_RETRY_EVERY_S`."""
    try:
        queues = [path for path in default_queue(home).iterdir() if path.is_dir()]
    except OSError:
        return
    for queue in queues:
        if not report._pending(queue):  # noqa: SLF001
            continue
        marker = queue / ".retry"
        with contextlib.suppress(OSError):
            if time.time() - marker.stat().st_mtime < _RETRY_EVERY_S:
                continue
        with contextlib.suppress(OSError):
            marker.touch()
        report._spawn_sender(queue, module=__name__)  # noqa: SLF001


def _state_file(session_id: str, home: Path | None) -> Path:
    return _otari_dir(home) / "tasks" / hashlib.sha256(session_id.encode()).hexdigest()[:32]


def _prune_states(directory: Path) -> None:
    cutoff = time.time() - _STATE_MAX_AGE_S
    for path in directory.iterdir():
        with contextlib.suppress(OSError):
            if path.stat().st_mtime < cutoff:
                path.unlink(missing_ok=True)


def report_task(
    payload: Mapping[str, Any],
    harness: str,
    root: Path,
    env: Mapping[str, str],
    *,
    home: Path | None = None,
    spawn: bool = True,
) -> bool:
    """Queue the session's repository and branch when they changed since its last report.

    True when a report was queued. Never raises: a report that cannot be made
    must not change what the hook answers.
    """
    try:
        if not enabled(env):
            return False
        session_id = payload.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            return False
        context = read_context(root)
        if context is None:
            return False
        state = _state_file(session_id, home)
        current = f"{context.repo}\n{context.branch}"
        try:
            if state.read_text(encoding="utf-8") == current:
                if spawn:
                    _retry_waiting(home)
                return False
        except OSError:
            pass
        server = _server(env)
        if server is None:
            return False
        queue = queue_for(server, home)
        queue.mkdir(parents=True, exist_ok=True, mode=0o700)
        report._trim(queue)  # noqa: SLF001 - the outbox's own bounds
        report._write_entry(  # noqa: SLF001
            queue,
            f"{time.time_ns()}-{secrets.token_hex(4)}.json",
            {
                "kind": "task",
                "body": {
                    "session_id": session_id,
                    "harness": harness,
                    "repo": context.repo,
                    "branch": context.branch,
                    "observed_at": datetime.now(UTC).isoformat(timespec="milliseconds"),
                },
            },
        )
        # The report is queued: a marker that cannot be written costs a repeat, never the delivery.
        with contextlib.suppress(OSError):
            fresh = not state.parent.exists()
            state.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            state.write_text(current, encoding="utf-8")
            if not fresh and secrets.randbelow(50) == 0:
                _prune_states(state.parent)
        if spawn:
            report._spawn_sender(queue, module=__name__)  # noqa: SLF001
    except Exception:  # noqa: BLE001 - reporting is best-effort by design
        return False
    return True


def _server(env: Mapping[str, str]) -> str | None:
    """The server a report is for: the one the environment names with a key, else the one `otari setup` stored."""
    server = env.get("OTARI_URL", "").strip().rstrip("/")
    if server and env.get("OTARI_API_KEY", "").strip():
        return server
    from otari_agent._common import read_manifest  # noqa: PLC0415 - paid only when there is a report to queue

    stored = str(read_manifest().get("url") or "").rstrip("/")
    return None if not stored or (server and server != stored) else stored


def destination(env: Mapping[str, str]) -> tuple[str, str] | None:
    """The server and key a report goes to: the environment's pair, else what `otari setup` stored."""
    server = _server(env)
    if server is None:
        return None
    key = env.get("OTARI_API_KEY", "").strip()
    if key and server == env.get("OTARI_URL", "").strip().rstrip("/"):
        return server, key
    from otari_agent._common import KeyStore  # noqa: PLC0415 - the sender alone pays for it

    found = KeyStore(server).load()
    return (server, found) if found else None


def send_pending(queue: Path, env: Mapping[str, str], post: Any = None) -> bool:
    """Send every queued report, oldest first; False when the server could not take one yet.

    A report the server refuses for good is dropped. One it may take later stays,
    and sending stops there: no server or key to send with, a network failure, a
    401 or 403 (a corrected key fixes those), 408, 429 or a 5xx. So does a queue
    made for another server than the one this environment names.
    """
    target = destination(env)
    if target is None or queue.name != _server_id(target[0]):
        return False
    server, key = target
    if post is None:
        import httpx  # noqa: PLC0415

        post = httpx.post
    for path in report._pending(queue):  # noqa: SLF001
        try:
            body = json.loads(path.read_text(encoding="utf-8"))["body"]
        except (OSError, ValueError, KeyError, TypeError):
            path.unlink(missing_ok=True)
            continue
        try:
            response = post(
                f"{server}{TASKS_PATH}",
                json=body,
                headers={"Authorization": f"Bearer {key}"},
                timeout=report._SEND_TIMEOUT_S,  # noqa: SLF001
            )
        except Exception:  # noqa: BLE001 - any transport failure leaves the report queued
            return False
        status = response.status_code
        if status in (401, 403, 408, 429) or status >= 500:
            return False
        path.unlink(missing_ok=True)
    return True


if __name__ == "__main__":
    report._send_locked(  # noqa: SLF001
        Path(sys.argv[1]), send=lambda queue: send_pending(queue, os.environ)
    )
