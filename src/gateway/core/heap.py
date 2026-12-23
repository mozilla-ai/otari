"""Keeps what the process holds for its whole life out of the garbage collector's full passes.

A full collection walks every tracked object with the event loop stopped, and the route table and model catalogs are
most of them. An exempt object is still freed when its last reference goes, but a reference cycle among exempt objects
waits for the next ``settle_heap``.
"""

import asyncio
import gc

EXEMPT_AFTER_SECONDS = (5.0, 85.0)
"""Once startup's own work is done, then once the caches that fill while serving have."""

_serving = 0


def _exempt_what_is_left() -> None:
    gc.collect()
    gc.freeze()


def settle_heap() -> None:
    """Collect everything, exempt or not, then exempt what is left. Outside ``keep_heap_settled`` this does nothing.

    It stops the event loop to walk the whole process, so call it when long-lived data has been replaced, never on a
    request.
    """
    if _serving:
        gc.unfreeze()
        _exempt_what_is_left()


async def keep_heap_settled() -> None:
    """Runs while an app serves; once the last one stops, nothing stays exempt."""
    global _serving
    _serving += 1
    try:
        for wait in EXEMPT_AFTER_SECONDS:
            await asyncio.sleep(wait)
            _exempt_what_is_left()
        await asyncio.Event().wait()
    finally:
        _serving -= 1
        if not _serving:
            gc.unfreeze()
