"""Tell an agent what its task may cost: the budget of the branch its session works in.

`otari hook` calls :func:`hook_answer` where it reports the branch, so the two
share one switch: `otari receipts on`. The budget is read from a file on this
machine and never from the network, so a tool call pays for a few small reads.
The file is written by a detached process, by `otari task`, and once by the
launch that starts a session: the hook itself never reads the key. A hook that
finds the file old asks for a new one and shows what it has, so the spend an
agent sees can be one refresh behind.

The budget is advice. Otari refuses no request for it: the key's own spending
limit is the only wall.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import secrets
import sys
import threading
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from otari_agent import report, task_context
from otari_agent.task_context import TaskContext

BUDGET_PATH = "/api/v1/agent-tasks/budget"
# How old the spend an agent is shown may be before the hook asks for it again.
_REFRESH_EVERY_S = 10
# How long an answer that held no budget stands: an Otari without the route, or a key that may not read it.
_REFUSED_FOR_S = 600
_FILE_MAX_AGE_S = 30 * 24 * 3600
# The longest a launch waits for the budget before it starts the agent without one.
_LAUNCH_TIMEOUT_S = 2
# The shares of a budget an agent hears about once each, between prompts.
_THRESHOLDS = (50, 80, 100)
# Two reads further apart than this say nothing about what the agent's next step costs.
_STEP_WITHIN_S = 600
_SPENT = 100
_PROMPT = "UserPromptSubmit"
_BEFORE_TOOL = "PreToolUse"
# A branch name goes into the agent's context, so only one that reads as a name is shown.
_PLAIN_NAME = re.compile(r"^[\w./@+-]{1,100}$")
_SOURCES = {"set": "set by the user", "history": "estimated from what past branches cost"}


def budget_dir(server: str, home: Path | None = None) -> Path:
    """Where the budgets read from `server` are kept, and where requests for a new read wait."""
    return task_context._otari_dir(home) / "budgets" / task_context._server_id(server)  # noqa: SLF001


def _task_key(context: TaskContext) -> str:
    return hashlib.sha256(f"{context.repo}\n{context.branch}".encode()).hexdigest()[:32]


def _state_path(directory: Path, context: TaskContext) -> Path:
    return directory / f"{_task_key(context)}.state"


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _read_at(path: Path) -> tuple[dict[str, Any], float]:
    """What `path` holds and when it was written, both from one open file: a writer can replace the path in between."""
    try:
        with open(path, encoding="utf-8") as handle:
            written = os.fstat(handle.fileno()).st_mtime
            value = json.load(handle)
    except (OSError, ValueError):
        return {}, 0.0
    return (value if isinstance(value, dict) else {}), written


def _version(path: Path) -> tuple[int, int]:
    """Which write of `path` is there now, all zeros when there is none: each write replaces the file.

    Compared for equality only: a file's time comes from a coarser clock than `time.time()` and can read earlier.
    """
    try:
        found = path.stat()
    except OSError:
        return 0, 0
    return found.st_ino, found.st_mtime_ns


def _age(path: Path) -> float:
    try:
        return time.time() - path.stat().st_mtime
    except OSError:
        return float("inf")


def _number(value: Any) -> float | None:
    # JSON can hold a number too large for a float: it reads as infinity, which is not an amount.
    plain = isinstance(value, (int, float)) and not isinstance(value, bool)
    return float(value) if plain and math.isfinite(value) and value >= 0 else None


@contextlib.contextmanager
def _exclusive(directory: Path, name: str, *, wait: bool) -> Iterator[bool]:
    """Hold a lock named for `name`; yields False when `wait` is off and another process holds it.

    Where there is no flock, or the lock file cannot be made, nothing is held and
    the caller goes ahead: the lock only narrows a race, and the writes it guards
    are each atomic on their own.
    """
    try:
        import fcntl  # noqa: PLC0415
    except ImportError:
        yield True
        return
    try:
        handle = open(directory / f"{name}.lock", "w")  # noqa: SIM115 - closed below
    except OSError:
        yield True
        return
    with handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except OSError:
            # Only a hook that did not wait can find the lock held; a lock that fails any other way is not held.
            yield wait
            return
        yield True


def _write_if_not_superseded(
    directory: Path,
    name: str,
    body: Mapping[str, Any],
    *,
    replaces: tuple[int, int] | None,
) -> None:
    # A state that is gone was pruned, not superseded.
    if replaces is not None and _version(directory / name) not in (replaces, (0, 0)):
        return
    report._write_entry(directory, name, dict(body))  # noqa: SLF001


def state_version(server: str, context: TaskContext, *, home: Path | None = None) -> tuple[int, int]:
    """The state kept for a branch as a read of its budget begins, for `write_state`'s `replaces`."""
    return _version(_state_path(budget_dir(server, home), context))


def write_state(
    server: str,
    context: TaskContext,
    body: Mapping[str, Any],
    *,
    home: Path | None = None,
    replaces: tuple[int, int] | None = None,
) -> None:
    """Keep what Otari answered about a branch's budget, for the hook to show.

    `replaces` is the `state_version` from when the read that gave `body` began.
    A state saved since is newer than that read, so it stays.
    """
    directory = budget_dir(server, home)
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    name = _state_path(directory, context).name
    with _exclusive(directory, name, wait=True):
        _write_if_not_superseded(directory, name, body, replaces=replaces)


def forget_history_budgets(home: Path | None = None) -> None:
    """Drop the budgets read from history out of every state kept here, so a hook stops acting on them at once."""
    root = task_context._otari_dir(home) / "budgets"  # noqa: SLF001
    for path in root.glob("*/*.state"):
        with _exclusive(path.parent, path.name, wait=True):
            kept = _read(path)
            if kept.get("source") == "history":
                report._write_entry(path.parent, path.name, shown(kept, auto_off=True))  # noqa: SLF001


def _fresh(directory: Path, context: TaskContext, state: Mapping[str, Any]) -> bool:
    wait = _REFRESH_EVERY_S if "spent_usd" in state else _REFUSED_FOR_S
    return _age(_state_path(directory, context)) < wait


def _ask(directory: Path, context: TaskContext, state: Mapping[str, Any], *, spawn: bool) -> None:
    """Queue a request for a new read when the one kept is old, and start the process that makes it."""
    request = directory / f"{_task_key(context)}.json"
    if _fresh(directory, context, state) or _age(request) < _REFRESH_EVERY_S:
        return
    report._write_entry(directory, request.name, {"repo": context.repo, "branch": context.branch})  # noqa: SLF001
    if secrets.randbelow(50) == 0:
        _prune(directory)
    if spawn:
        report._spawn_sender(directory, module=__name__)  # noqa: SLF001


def _prune(directory: Path) -> None:
    cutoff = time.time() - _FILE_MAX_AGE_S
    for path in directory.iterdir():
        with contextlib.suppress(OSError):
            if path.name != ".lock" and path.stat().st_mtime < cutoff:
                path.unlink(missing_ok=True)


def _usd(amount: float) -> str:
    return f"${amount:,.2f}"


def _named(branch: str) -> str:
    return f"branch `{branch}`" if _PLAIN_NAME.match(branch) else "this branch"


def _level(percent: float) -> int:
    """The highest threshold `percent` has reached, or 0."""
    return max((threshold for threshold in _THRESHOLDS if percent >= threshold), default=0)


def _heard(path: Path, task: str) -> dict[str, Any]:
    """What this session was already told about `task`: the highest threshold, and the budgets it was paused at."""
    kept = _read(path)
    return kept if kept.get("task") == task and isinstance(kept.get("level"), int) else {"level": 0}


def _step(heard: Mapping[str, Any], spent: float, read_at: float) -> float:
    """How much the spend last grew between two reads this session saw close together: what its next step may cost."""
    seen, before = _number(heard.get("seen")), _number(heard.get("read"))
    apart = max(read_at - before, time.time() - read_at) if before is not None else 0.0
    if seen is None or before is None or apart > _STEP_WITHIN_S:
        return 0.0
    return spent - seen if spent > seen else _number(heard.get("step")) or 0.0


def _pause(branch: str, spent: float, limit: float) -> str:
    if spent < limit:
        found = (
            f"about {_usd(spent)} of the {_usd(limit)} budget for {_named(branch)} is spent, and the next step "
            "will probably pass it"
        )
        tell = "how much of the budget is left"
    else:
        found = f"the {_usd(limit)} budget for {_named(branch)} is spent (about {_usd(spent)} so far)"
        tell = "the budget is spent"
    return (
        f"Otari task budget: {found}. "
        f"This tool call was held back once so you stop here. Do not retry it yet. Tell the user {tell}, "
        "say what is left to do, and ask whether to continue. The user can raise the budget with "
        "`otari task budget <usd>`. If the user says to continue, carry on: the next call is not held back."
    )


def _note(branch: str, spent: float, limit: float | None, source: Any, *, at_prompt: bool) -> str:
    where = _named(branch)
    if limit is None:
        return f"Otari: the work on {where} cost about {_usd(spent)} so far. No task budget is set."
    exhausted = limit <= 0 or spent >= limit
    percent = _SPENT if exhausted else min(int(spent / limit * 100), _SPENT - 1)
    if exhausted:
        return (
            f"Otari task budget: the {_usd(limit)} budget for {where} is spent (about {_usd(spent)} so far). "
            "Finish the current step so the code is not left broken. Then stop and ask the user whether to "
            "continue. The user can raise the budget with `otari task budget <usd>`."
        )
    if at_prompt:
        origin = _SOURCES.get(source, "set by the user")
        return (
            f"Otari task budget for {where}: {_usd(limit)} ({origin}). Spent so far: about {_usd(spent)} "
            f"({percent}%). Plan the work to fit. Do not skip tests or checks to save money. If the budget "
            "cannot cover the work, say so and ask before you continue."
        )
    return (
        f"Otari task budget: about {_usd(spent)} of the {_usd(limit)} budget for {where} is spent ({percent}%). "
        "Keep the remaining work inside the budget, without skipping tests or checks. If it cannot fit, say so "
        "and ask before you continue."
    )


def hook_answer(
    payload: Mapping[str, Any],
    root: Path,
    env: Mapping[str, str],
    *,
    home: Path | None = None,
    spawn: bool = True,
) -> dict[str, Any] | None:
    """What the hook answers the agent about its task's budget on this call, or None for nothing.

    Every prompt gets the budget and the spend, and a session whose prompt came
    before the first read gets it at its first tool call. After a tool call, the agent
    hears once each time the spend passes a threshold. Before one, the call is
    denied once when the budget ran out since the last prompt, or when the spend
    grew so fast that the next step would pass it, so the agent
    stops in the middle of a long turn and asks. A budget the user raises can
    pause the session again. Never raises: an answer that cannot be made must
    not change what the hook does.
    """
    try:
        if not task_context.enabled(env):
            return None
        session_id, event = payload.get("session_id"), payload.get("hook_event_name")
        if not isinstance(session_id, str) or not session_id or not isinstance(event, str):
            return None
        context = task_context.read_context(root)
        server = task_context._server(env) if context is not None else None  # noqa: SLF001
        if context is None or server is None:
            return None
        directory = budget_dir(server, home)
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        task = _task_key(context)
        # One record per task, so a pause on one branch is not forgotten by a notice on another.
        heard_path = directory / f"{hashlib.sha256(session_id.encode()).hexdigest()[:32]}.{task}.heard"
        answer: dict[str, Any] = {"hookEventName": event}
        # Two hooks of one session can overlap: the one that finds the marker taken leaves the notice to the other.
        with _exclusive(directory, heard_path.name, wait=False) as owned:
            if not owned:
                return None
            # Read under the lock: a hook that read before it and wrote after another would put an older spend back.
            state, read_at = _read_at(_state_path(directory, context))
            # A refresh that cannot be queued must not cost the agent the budget already read.
            with contextlib.suppress(OSError):
                _ask(directory, context, state, spawn=spawn)
            spent = _number(state.get("spent_usd"))
            if spent is None:
                return None
            limit = _number(state.get("limit_usd"))
            # A budget of zero is spent, as the notice says; none at all is not.
            is_spent = limit is not None and (limit <= 0 or spent >= limit)
            level = _SPENT if is_spent else _level(spent / limit * 100) if limit else 0
            heard = _heard(heard_path, task)
            kept = heard.get("paused")
            # Every amount that paused the session, so a budget set back to one of them does not pause it again.
            paused: list[Any] = kept if isinstance(kept, list) else []
            step = _step(heard, spent, read_at)
            if (heard.get("seen"), heard.get("read")) != (spent, read_at):
                heard = {**heard, "task": task, "seen": spent, "read": read_at, "step": step}
                with contextlib.suppress(OSError):
                    report._write_entry(directory, heard_path.name, heard)  # noqa: SLF001

            def remember(amounts: list[Any]) -> bool:
                try:
                    report._write_entry(  # noqa: SLF001
                        directory,
                        heard_path.name,
                        {**heard, "task": task, "level": level, "paused": amounts, "told": True},
                    )
                except OSError:
                    return False
                return True

            if event == _BEFORE_TOOL:
                near = limit is not None and step > 0 and spent + step >= limit
                if limit is None or not (is_spent or near) or limit in paused:
                    return None
                # The session was asked about this budget, so it hears nothing more of it between prompts.
                level = _SPENT
                # A pause that cannot be recorded would repeat on every call, so then there is none.
                if not remember([*paused, limit]):
                    return None
                answer["permissionDecision"] = "deny"
                answer["permissionDecisionReason"] = _pause(context.branch, spent, limit)
                return {"hookSpecificOutput": answer}
            # A session whose prompt came before the first read has not been told the budget yet: tell it now.
            if event != _PROMPT and level <= heard["level"] and heard.get("told"):
                return None
            answer["additionalContext"] = _note(
                context.branch, spent, limit, state.get("source"), at_prompt=event == _PROMPT or not heard.get("told")
            )
            # A prompt that says the budget is spent is the pause: the user is there to answer it.
            saved = remember([*paused, limit] if is_spent and event == _PROMPT and limit not in paused else paused)
            # A notice that cannot be recorded would repeat on every tool call.
            if not saved and event != _PROMPT:
                return None
    except Exception:  # noqa: BLE001 - the answer is best-effort by design
        return None
    return {"hookSpecificOutput": answer}


def _auto_off() -> bool:
    from otari_agent._common import read_manifest  # noqa: PLC0415 - the refresher alone pays for it

    return (read_manifest().get("task_budget") or {}).get("auto") is False


def shown(body: Mapping[str, Any], *, auto_off: bool) -> dict[str, Any]:
    """The part of Otari's answer the hook shows; without a budget read from history when that is turned off."""
    kept = {name: body.get(name) for name in ("repo", "branch", "spent_usd", "limit_usd", "source")}
    if auto_off and kept["source"] == "history":
        kept["limit_usd"] = kept["source"] = None
    return kept


def _fetch(get: Any, server: str, key: str, context: TaskContext, timeout: float) -> dict[str, Any] | None:
    """The state to keep for `context`, empty when the answer is not a budget; None when Otari may answer later."""
    try:
        response = get(
            f"{server}{BUDGET_PATH}",
            params={"repo": context.repo, "branch": context.branch},
            headers={"Authorization": f"Bearer {key}"},
            timeout=timeout,
        )
    except Exception:  # noqa: BLE001 - any transport failure is an answer that may come later
        return None
    status = response.status_code
    if status in (408, 429) or status >= 500:  # noqa: PLR2004
        return None
    body: Any = {}
    if status == 200:  # noqa: PLR2004
        with contextlib.suppress(ValueError):
            body = response.json()
    usable = isinstance(body, dict) and "spent_usd" in body and _number(body["spent_usd"]) is not None
    usable = usable and (body.get("limit_usd") is None or _number(body["limit_usd"]) is not None)
    return shown(body, auto_off=_auto_off()) if usable else {}


def read_before_launch(start: Path, env: Mapping[str, str], *, home: Path | None = None, get: Any = None) -> None:
    """Read the budget of the branch checked out at `start` once, so a session's first prompt carries it.

    `env` is what the session's hook will see. Returns after `_LAUNCH_TIMEOUT_S`
    at most, whether or not the read is done. Never raises: a read that cannot
    be made leaves the budget to the hook's own refresh.
    """

    def read() -> None:
        with contextlib.suppress(Exception):
            _read_for_launch(start, env, home, get)

    # A timeout of the request bounds each chunk of a slow answer and not the whole of it, so the wait is bounded here.
    worker = threading.Thread(target=read, daemon=True)
    try:
        worker.start()
    except RuntimeError:
        # The system can refuse a new thread.
        return
    worker.join(_LAUNCH_TIMEOUT_S)


def _read_for_launch(start: Path, env: Mapping[str, str], home: Path | None, get: Any) -> None:
    if not task_context.enabled(env):
        return
    root = task_context.repository_root(start)
    if root is None or not task_context.has_origin(root):
        return
    context = task_context.read_context(root)
    target = task_context.destination(env) if context is not None else None
    if context is None or target is None:
        return
    server, key = target
    directory = budget_dir(server, home)
    if _fresh(directory, context, _read(_state_path(directory, context))):
        return
    if get is None:
        import httpx  # noqa: PLC0415

        get = httpx.get
    seen = state_version(server, context, home=home)
    state = _fetch(get, server, key, context, _LAUNCH_TIMEOUT_S)
    if state is not None:
        write_state(server, context, state, home=home, replaces=seen)


def refresh_pending(queue: Path, env: Mapping[str, str], get: Any = None) -> bool:
    """Read the budget of every branch a hook asked about; False when Otari could not answer yet.

    An answer that is not a budget is kept as an empty one, so the hook asks
    again later and not on every tool call: an Otari without the route, or a key
    that may not read it. A network failure, 408, 429 or a 5xx leaves the
    request for the next process, and the other requests are still made. So does a queue made for another server than
    the one this environment names.
    """
    target = task_context.destination(env)
    if target is None or queue.name != task_context._server_id(target[0]):  # noqa: SLF001
        return False
    server, key = target
    if get is None:
        import httpx  # noqa: PLC0415

        get = httpx.get
    answered = True
    for path in report._pending(queue):  # noqa: SLF001
        try:
            asked = json.loads(path.read_text(encoding="utf-8"))
            context = TaskContext(repo=str(asked["repo"]), branch=str(asked["branch"]))
        except (OSError, ValueError, KeyError, TypeError):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                # A request that can be neither read nor removed must end the pass, or the sender repeats it forever.
                answered = False
            continue
        name = _state_path(queue, context).name
        seen = _version(queue / name)
        state = _fetch(get, server, key, context, report._SEND_TIMEOUT_S)  # noqa: SLF001
        if state is None:
            answered = False
            continue
        try:
            with _exclusive(queue, name, wait=True):
                # Only the CLI writes a state meanwhile: what it saved after this read began is newer than the read.
                _write_if_not_superseded(queue, name, state, replaces=seen)
            path.unlink(missing_ok=True)
        except OSError:
            # A file that cannot be written or removed here must not stop the reads for the other branches.
            answered = False
    return answered


if __name__ == "__main__":
    report._send_locked(  # noqa: SLF001
        Path(sys.argv[1]), send=lambda queue: refresh_pending(queue, os.environ)
    )
