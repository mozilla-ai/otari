"""Keeps what the process holds for its whole life out of the garbage collector's full passes.

A full collection walks every tracked object with the event loop stopped, and the route table and model catalogs are
most of them. An exempt object is still freed when its last reference goes, but a reference cycle among exempt objects
is not, so exempting is for when long-lived data has just been loaded, never for a timer.
"""

import asyncio
import gc

SETTLE_AFTER_SECONDS = (5.0, 85.0)
"""Once startup's own work is done, then once the periodic caches have filled, the selector index among them."""

_serving = False


def settle_heap() -> None:
    """Exempt everything alive now. Outside ``keep_heap_settled`` nothing is exempted."""
    if _serving:
        gc.collect()
        gc.freeze()


async def keep_heap_settled() -> None:
    """Runs while the app serves; what it exempted is collected as usual once it stops."""
    global _serving
    _serving = True
    try:
        for wait in SETTLE_AFTER_SECONDS:
            await asyncio.sleep(wait)
            settle_heap()
        await asyncio.Event().wait()
    finally:
        _serving = False
        gc.unfreeze()
