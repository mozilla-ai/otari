import asyncio
from collections.abc import Callable

from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work
from gateway.log_config import logger
from gateway.services.remote._service import RemoteSessionService

RETENTION_INTERVAL_S = 3600.0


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
