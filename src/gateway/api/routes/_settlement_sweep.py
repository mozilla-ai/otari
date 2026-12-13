"""The loop the video and batch settlement sweeps share: settle each record, ending one past its give-up."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime, timedelta
from typing import Protocol

from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.log_config import logger


class _Settleable(Protocol):
    @property
    def id(self) -> str: ...
    @property
    def provider(self) -> str: ...
    @property
    def created_at(self) -> datetime: ...


async def settle_each[R: _Settleable](
    records: Sequence[R],
    *,
    noun: str,
    settle: Callable[[R], Awaitable[bool]],
    end_uncharged: Callable[[R], Awaitable[bool]],
    now: datetime,
    give_up_after: timedelta,
) -> int:
    """Settle each record on its own transaction; how many are now settled or ended.

    One that fails is logged and left for a later sweep, unless it is older than
    ``give_up_after``: then it ends uncharged and is logged for an operator to
    reconcile. ``noun`` names a record in those logs.
    """
    finished = 0
    for record in records:
        settled = False
        try:
            settled = await settle(record)
        except asyncio.CancelledError:
            raise
        except DATABASE_ERRORS as exc:
            logger.warning("Could not settle %s %s: %s", noun, record.id, describe_database_error(exc))
        except Exception as exc:
            logger.warning("Could not settle %s %s on %s (%s)", noun, record.id, record.provider, type(exc).__name__)
        if not settled and record.created_at < now - give_up_after:
            settled = await _give_up(record, noun=noun, end_uncharged=end_uncharged, give_up_after=give_up_after)
        finished += settled
    return finished


async def _give_up[R: _Settleable](
    record: R, *, noun: str, end_uncharged: Callable[[R], Awaitable[bool]], give_up_after: timedelta
) -> bool:
    """End a record the sweep could not settle in ``give_up_after``, uncharged; True once it is ended."""
    try:
        ended = await end_uncharged(record)
    except DATABASE_ERRORS as exc:
        logger.warning("Could not end %s %s: %s", noun, record.id, describe_database_error(exc))
        return False
    if ended:
        logger.error(
            "%s %s on %s could not be settled within %s; it ends uncharged. Reconcile it upstream.",
            noun.capitalize(),
            record.id,
            record.provider,
            give_up_after,
        )
    return ended
