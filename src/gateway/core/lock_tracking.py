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

# Per task, because a transaction belongs to one task, and so does the work this gates. Per
# connection within the task, because a deployment runs more than one pool over one database,
# and a commit on one pool ends no transaction on another.
_locked: ContextVar[frozenset[Connection]] = ContextVar("otari_locked_connections", default=frozenset())

_WRITE_VERBS = ("INSERT", "UPDATE", "DELETE", "REPLACE")
_LOCKING_CLAUSES = ("FOR UPDATE", "FOR NO KEY UPDATE", "FOR SHARE", "FOR KEY SHARE")


class LockHeldError(RuntimeError):
    """Work that must not run under a database lock was attempted while one was held."""


def is_lock_held() -> bool:
    """Whether any transaction open in this task holds a database lock."""
    return bool(_locked.get())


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
    if _takes_a_lock(statement):
        _locked.set(_locked.get() | {connection})


def _clear(connection: Connection) -> None:
    _locked.set(_locked.get() - {connection})


def install_lock_tracking() -> None:
    """Listen on every engine. Idempotent."""
    if not event.contains(Engine, "before_cursor_execute", _watch_statement):
        event.listen(Engine, "before_cursor_execute", _watch_statement)
        event.listen(Engine, "commit", _clear)
        event.listen(Engine, "rollback", _clear)
