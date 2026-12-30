"""Waiting, in a test, until another transaction is blocked on a PostgreSQL row lock."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable, Sequence

from sqlalchemy import text
from sqlalchemy.orm import Session


def lock_waiters(session_factory: Callable[[], Session]) -> int:
    """How many sessions on this test's database are waiting for a lock right now."""
    session = session_factory()
    try:
        return int(
            session.execute(
                text(
                    "SELECT count(*) FROM pg_stat_activity "
                    "WHERE datname = current_database() AND wait_event_type = 'Lock'"
                )
            ).scalar_one()
        )
    finally:
        session.close()


async def until_a_session_waits_on_a_lock(
    session_factory: Callable[[], Session],
    *,
    within: float = 10.0,
    thread: threading.Thread | None = None,
    failures: Sequence[BaseException] = (),
) -> None:
    """Return once another session is blocked on a lock; fail if none is within ``within`` seconds.

    Polled from a thread, so the event loop serving the other request keeps running. When the blocker is a
    ``thread``, fail with its recorded ``failures``, or report that it finished, instead of waiting out the deadline.
    """
    deadline = time.monotonic() + within
    while True:
        if failures:
            raise failures[0]
        if thread is not None and not thread.is_alive():
            raise AssertionError("The waiting thread finished without coming to wait on a lock")
        if await asyncio.to_thread(lock_waiters, session_factory):
            return
        if time.monotonic() > deadline:
            raise AssertionError("No session came to wait on a lock")
        await asyncio.sleep(0.02)
