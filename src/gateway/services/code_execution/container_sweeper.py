"""The provider reclaims the sandbox itself; this drops the rows nobody resumes again, which would
otherwise accumulate per conversation forever.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work
from gateway.log_config import logger
from gateway.repositories.code_execution import delete_container_rows, expired_container_ids

SWEEP_INTERVAL_S = 300.0
# Passes per tick are capped so a large backlog drains over several ticks instead of holding one
# session open.
_MAX_SWEEP_PASSES = 10


async def sweep_expired_containers(uow: UnitOfWork, *, batch_size: int) -> int:
    """Does not commit; the caller's block does."""
    ids = await expired_container_ids(uow, now=datetime.now(UTC), batch_size=batch_size)
    if ids:
        await delete_container_rows(uow, ids)
        logger.info("container sweep: dropped %d expired container(s)", len(ids))
    return len(ids)


async def run_sandbox_container_sweeper(interval: float = SWEEP_INTERVAL_S, *, batch_size: int = 200) -> None:
    """Every error is swallowed and retried next tick: a database blip must not kill the sweeper,
    because nothing would restart it.
    """
    while True:
        await asyncio.sleep(interval)
        try:
            async with create_unit_of_work() as uow:
                for _ in range(_MAX_SWEEP_PASSES):
                    async with uow:
                        dropped = await sweep_expired_containers(uow, batch_size=batch_size)
                    if dropped < batch_size:
                        break
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Container sweep failed; retrying in %ss", interval, exc_info=True)
