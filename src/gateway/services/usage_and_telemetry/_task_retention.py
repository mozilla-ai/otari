"""Delete a session's task contexts once its first one is past retention."""

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work
from gateway.log_config import logger
from gateway.services.usage_and_telemetry._service import UsageService


class TaskContextRetention:
    """Expire sessions whose first task context is older than ``max_age_days``, once per ``interval`` seconds."""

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
        """One pass. A failure is logged and left for the next pass, so the worker never ends on one."""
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
        if removed:
            logger.info("Task context retention removed %d contexts", removed)
