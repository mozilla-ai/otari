"""Whether this task's transaction holds a database lock.

A write takes locks the database holds until the transaction ends: row locks on PostgreSQL,
and on SQLite the engine's single write lock, which stops every other writer in the
deployment. Work that is slow by design must not run under one.

NOTE: the answer is False until ``install_lock_tracking`` has run in this process.
"""

from contextvars import ContextVar
from typing import Any

from sqlalchemy import event
from sqlalchemy.engine import Connection, Engine

# Per task, because a transaction belongs to one task, and so does the work this gates.
_lock_held: ContextVar[bool] = ContextVar("otari_lock_held", default=False)

_WRITE_VERBS = ("INSERT", "UPDATE", "DELETE", "REPLACE")
_LOCKING_CLAUSES = ("FOR UPDATE", "FOR NO KEY UPDATE", "FOR SHARE", "FOR KEY SHARE")


class LockHeldError(RuntimeError):
    """Work that must not run under a database lock was attempted while one was held."""


def is_lock_held() -> bool:
    """Whether this task's open transaction holds a database lock."""
    return _lock_held.get()


def _takes_a_lock(statement: str) -> bool:
    # Long enough for the longest verb below, so a shorter slice cannot truncate one.
    head = statement.lstrip()[:7].upper()
    if head.startswith(_WRITE_VERBS):
        return True
    return head.startswith("SELECT") and any(clause in statement for clause in _LOCKING_CLAUSES)


def _watch_statement(
    _connection: Connection,
    _cursor: Any,
    statement: str,
    _parameters: Any,
    _context: Any,
    _executemany: bool,
) -> None:
    if _takes_a_lock(statement):
        _lock_held.set(True)


def _clear(_connection: Connection) -> None:
    _lock_held.set(False)


def install_lock_tracking() -> None:
    """Listen on every engine. Idempotent."""
    if not event.contains(Engine, "before_cursor_execute", _watch_statement):
        event.listen(Engine, "before_cursor_execute", _watch_statement)
        event.listen(Engine, "commit", _clear)
        event.listen(Engine, "rollback", _clear)
