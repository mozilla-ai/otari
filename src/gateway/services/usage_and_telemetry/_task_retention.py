import asyncio
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work
from gateway.log_config import logger
from gateway.services.usage_and_telemetry._service import UsageService


class TaskContextRetention:
    def __init__(
        self, build_service: Callable[[UnitOfWork], UsageService], *, max_age_days: int, interval: float
    ) -> None:
        self._build_service = build_service
        self._max_age = timedelta(days=max_age_days)
        self._interval = interval

    async def run(self) -> None:
        while True:
            await asyncio.sleep(self._interval)
            await self.sweep()

    async def sweep(self) -> None:
        try:
            async with create_unit_of_work() as uow:
                removed = await self._build_service(uow).expire_task_contexts(
                    observed_before=datetime.now(UTC) - self._max_age
                )
        except DATABASE_ERRORS as exc:
            logger.warning(
                "Task context retention failed (%s); retrying in %ss", describe_database_error(exc), self._interval
            )
            return
        except Exception as exc:  # noqa: BLE001 - the loop must outlive any one sweep
            # The type alone: the text can carry bound parameters.
            logger.warning("Task context retention failed (%s); retrying in %ss", type(exc).__name__, self._interval)
            return
        if removed:
            logger.info("Task context retention removed %d contexts", removed)
