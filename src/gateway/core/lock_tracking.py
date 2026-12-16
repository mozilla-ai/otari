"""Whether this task's transaction holds a database lock.

A write takes locks the database holds until the transaction ends: row locks on PostgreSQL,
and on SQLite the engine's single write lock, which stops every other writer in the
deployment. Work that is slow by design must not run under one.

NOTE: the answer is False until ``install_lock_tracking`` has run in this process.
"""

import asyncio
from contextvars import ContextVar
from typing import Any, NamedTuple

from sqlalchemy import ClauseElement, Delete, Insert, TextClause, Update, event
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.sql import visitors
from sqlalchemy.sql.functions import Function


class _HeldLocks(NamedTuple):
    """The connections on which one task has taken a lock."""

    task: asyncio.Task[Any] | None
    connections: set[Connection]


# NOTE: the set is mutated in place and never replaced. SQLAlchemy closes a session in a context of
# its own, where rebinding a ContextVar is discarded but a mutation is not. The owning task is
# recorded because a task inherits a copy of this context, and the transactions it opens are its own
# rather than this one's.
_locked: ContextVar[_HeldLocks | None] = ContextVar("otari_held_locks", default=None)

_WRITE_VERBS = ("DELETE", "INSERT", "REPLACE", "UPDATE")
_ADVISORY_LOCK_FUNCTIONS = frozenset(
    {
        "pg_advisory_lock",
        "pg_advisory_lock_shared",
        "pg_advisory_xact_lock",
        "pg_advisory_xact_lock_shared",
        "pg_try_advisory_lock",
        "pg_try_advisory_lock_shared",
        "pg_try_advisory_xact_lock",
        "pg_try_advisory_xact_lock_shared",
    }
)


class LockHeldError(RuntimeError):
    """Work that must not run under a database lock was attempted while one was held."""


_refusing = False


def is_work_under_a_lock_refused() -> bool:
    """Whether such work raises rather than being reported."""
    return _refusing


def refuse_work_under_a_lock(refused: bool = True) -> None:
    """Make work that must not run under a lock raise ``LockHeldError``.

    NOTE: a deployment leaves this off. Failing the request is worse than the delay it prevents,
    and on an enumeration-safe path it would answer a known address differently from an unknown
    one. A test suite turns it on, so a site nobody wrote a test for fails loudly.
    """
    global _refusing
    _refusing = refused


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


def _calls_an_advisory_lock(statement: ClauseElement) -> bool:
    found = False

    def visit(element: Function[Any]) -> None:
        nonlocal found
        found = found or element.name in _ADVISORY_LOCK_FUNCTIONS

    visitors.traverse(statement, {}, {"function": visit})
    return found


def _takes_a_lock(statement: ClauseElement, dialect: str) -> bool:
    """Whether running ``statement`` on ``dialect`` leaves a lock held until the transaction ends."""
    if isinstance(statement, Insert | Update | Delete):
        return True
    if isinstance(statement, TextClause):
        # Raw text carries no structure to ask, so its leading verb is all there is to read. Long
        # enough for the longest verb, so a shorter slice cannot truncate one.
        return statement.text.lstrip()[:7].upper().startswith(_WRITE_VERBS)
    if dialect != "postgresql":
        # SQLite renders no locking clause and has no advisory locks, so neither takes one there.
        return False
    return getattr(statement, "_for_update_arg", None) is not None or _calls_an_advisory_lock(statement)


def _watch_statement(
    connection: Connection,
    statement: ClauseElement,
    _multiparams: Any,
    _params: Any,
    _execution_options: Any,
) -> None:
    if not _takes_a_lock(statement, connection.dialect.name):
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
    if not event.contains(Engine, "before_execute", _watch_statement):
        event.listen(Engine, "before_execute", _watch_statement)
        event.listen(Engine, "commit", _clear)
        event.listen(Engine, "rollback", _clear)
