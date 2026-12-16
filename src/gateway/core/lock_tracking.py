"""Whether this task's transaction holds a database lock.

A write takes locks the database holds until the transaction ends: row locks on PostgreSQL,
and on SQLite the engine's single write lock, which stops every other writer in the
deployment. Work that is slow by design must not run under one.

NOTE: the answer is False until ``install_lock_tracking`` has run in this process.
"""

import asyncio
from contextvars import ContextVar
from typing import Any, NamedTuple

from sqlalchemy import event
from sqlalchemy.engine import Connection, Engine


class _HeldLocks(NamedTuple):
    """The connections on which one task has taken a lock."""

    task: asyncio.Task[Any] | None
    connections: set[Connection]


# NOTE: the set is mutated in place and never replaced. SQLAlchemy closes a session in a context of
# its own, where rebinding a ContextVar is discarded but a mutation is not. The owning task is
# recorded because a task inherits a copy of this context, and the transactions it opens are its own
# rather than this one's.
_locked: ContextVar[_HeldLocks | None] = ContextVar("otari_held_locks", default=None)

_WRITE_VERBS = ("INSERT", "UPDATE", "DELETE", "REPLACE")
_LOCKING_CLAUSES = ("FOR UPDATE", "FOR NO KEY UPDATE", "FOR SHARE", "FOR KEY SHARE")


class LockHeldError(RuntimeError):
    """Work that must not run under a database lock was attempted while one was held."""


def is_lock_held() -> bool:
    """Whether any transaction open in this task holds a database lock."""
    held = _locked.get()
    return bool(held is not None and held.connections)


def _get_locked_connections() -> set[Connection] | None:
    """The connections this task has locked, or None where no task owns the statement.

    NOTE: a synchronous caller, such as a migration, runs no task to attribute a lock to.
    """
    try:
        task = asyncio.current_task()
    except RuntimeError:
        return None
    held = _locked.get()
    if held is None or held.task is not task:
        held = _HeldLocks(task, set())
        _locked.set(held)
    return held.connections


def _takes_a_lock(statement: str) -> bool:
    # Long enough for the longest verb below, so a shorter slice cannot truncate one.
    head = statement.lstrip()[:7].upper()
    if head.startswith(_WRITE_VERBS):
        return True
    return head.startswith("SELECT") and any(clause in statement for clause in _LOCKING_CLAUSES)


def _watch_statement(
    connection: Connection,
    _cursor: Any,
    statement: str,
    _parameters: Any,
    _context: Any,
    _executemany: bool,
) -> None:
    if not _takes_a_lock(statement):
        return
    locked = _get_locked_connections()
    if locked is not None:
        locked.add(connection)


def _clear(connection: Connection) -> None:
    held = _locked.get()
    if held is not None:
        held.connections.discard(connection)


def install_lock_tracking() -> None:
    """Listen on every engine. Idempotent."""
    if not event.contains(Engine, "before_cursor_execute", _watch_statement):
        event.listen(Engine, "before_cursor_execute", _watch_statement)
        event.listen(Engine, "commit", _clear)
        event.listen(Engine, "rollback", _clear)
