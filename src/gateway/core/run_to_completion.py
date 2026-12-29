"""Work that must land though its caller is cancelled, as a job past its time limit is, or a streamed
answer whose client is gone; a shield alone is not enough.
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
    """``work`` runs as its own task and is shielded; the first cancellation is raised after it
    finishes. Call with the session still open.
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
        result = task.result()
    finally:
        _RUNNING.discard(task)
    if dropped is not None:
        raise dropped
    # Redelivers a cancellation that arrived during the shield; anyio never cancels into a shielded
    # scope, so the caller's scope must see it here.
    await anyio.lowlevel.checkpoint()
    return result
