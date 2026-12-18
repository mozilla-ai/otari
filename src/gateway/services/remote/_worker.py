import asyncio
from collections.abc import Callable

from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work
from gateway.log_config import logger
from gateway.services.remote._service import RemoteSessionService

RETENTION_INTERVAL_S = 3600.0
LIVENESS_INTERVAL_S = 30.0


async def run_remote_retention(
    build_service: Callable[[UnitOfWork], RemoteSessionService],
    *,
    retention_days: int,
    interval: float = RETENTION_INTERVAL_S,
) -> None:
    while True:
        try:
            async with create_unit_of_work() as uow:
                deleted = await build_service(uow).purge_idle(retention_days)
            if deleted:
                logger.info("Remote retention deleted %s idle sessions", deleted)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Remote retention failed; retrying in %ss", interval, exc_info=True)
        await asyncio.sleep(interval)


async def run_remote_liveness(
    build_service: Callable[[UnitOfWork], RemoteSessionService], *, interval: float = LIVENESS_INTERVAL_S
) -> None:
    """Marks the sessions in a turn whose runner went offline, so their clients stop showing them as working."""
    while True:
        try:
            async with create_unit_of_work() as uow:
                lost = await build_service(uow).mark_runners_lost()
            if lost:
                logger.info("Remote marked %s sessions as having lost their runner", len(lost))
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Remote liveness check failed; retrying in %ss", interval, exc_info=True)
        await asyncio.sleep(interval)
