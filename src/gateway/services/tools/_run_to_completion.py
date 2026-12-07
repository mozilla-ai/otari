"""A coroutine run to completion through a request's cancellation, so a served call still settles.

Every request that ends in a charge for work already done runs that settlement on the request's session, and
the session closes when the handler returns. A client that drops the connection cancels the request, so a
settlement that took the cancellation would lose its writes with it: the usage row, the organization's charge,
the released hold. A shield alone is not enough. A cancellation caught inside one is raised again at the next
checkpoint, and a plain ``asyncio.Task.cancel`` goes through the shield to the work itself.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from typing import TypeVar

import anyio
import anyio.lowlevel

T = TypeVar("T")

# The work in flight, held here because the loop keeps no other reference while its await is cancelled.
_RUNNING: set[asyncio.Task[object]] = set()


async def run_to_completion(work: Awaitable[T]) -> T:
    """Await ``work`` to its end however the caller is cancelled, then fail as the caller would have.

    ``work`` runs as a task of its own, so a cancellation reaches this coroutine and never the writes it makes.
    The first cancellation caught is raised once ``work`` has finished, so a dropped request still reports the
    drop. Every cancellation after that one is uncancelled as it is caught, so an anyio scope around this
    coroutine still recognizes the one it asked for and absorbs it. ``work``'s own failure is raised before any
    of them. Call this with the request's session still open, since the work writes on it.
    """
    task: asyncio.Task[T] = asyncio.ensure_future(work)
    _RUNNING.add(task)
    task.add_done_callback(_RUNNING.discard)
    dropped: asyncio.CancelledError | None = None
    try:
        with anyio.CancelScope(shield=True):
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError as exc:
                    if dropped is None:
                        dropped = exc
                    else:
                        # The scope counts each cancellation it delivered against the one it absorbs, and a
                        # count left over makes its exit raise a cancellation nobody asked for.
                        current = asyncio.current_task()
                        if current is not None:
                            current.uncancel()
        result = task.result()
    finally:
        _RUNNING.discard(task)
    if dropped is not None:
        raise dropped
    # A cancellation that arrived while the work was shielded is redelivered here, and one that arrived for a
    # scope around this call is left for that scope to catch.
    await anyio.lowlevel.checkpoint()
    return result
