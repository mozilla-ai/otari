"""Keeps what the process holds for its whole life out of the garbage collector's full passes.

A full collection walks every tracked object with the event loop stopped, and the route table and model catalogs are
most of them. An exempt object is still freed when its last reference goes, but a reference cycle among exempt objects
waits for the next settle.
"""

import asyncio
import gc

SETTLE_AFTER_SECONDS = 5.0
"""Startup's own work is done by then."""

_serving = 0


def settle_heap() -> None:
    """Collect everything, then exempt what is left. Outside ``keep_heap_settled`` this does nothing.

    It is itself a full pass, so call it when long-lived data has been replaced, never on a request.
    """
    if _serving:
        gc.unfreeze()
        gc.collect()
        gc.freeze()


async def keep_heap_settled() -> None:
    """Runs while an app serves; once the last one stops, nothing stays exempt."""
    global _serving
    _serving += 1
    try:
        await asyncio.sleep(SETTLE_AFTER_SECONDS)
        settle_heap()
        await asyncio.Event().wait()
    finally:
        _serving -= 1
        if not _serving:
            gc.unfreeze()
