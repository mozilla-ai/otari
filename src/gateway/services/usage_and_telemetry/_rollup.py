"""Keep the hourly usage rollup complete: recent hours rebuilt, older history filled in."""

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime

from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work
from gateway.log_config import logger
from gateway.services.usage_and_telemetry._service import UsageService

# Rebuilt on every pass. Writers keep cells exact as rows land, so this only has
# to catch a row no writer added, such as one written by a deployment that
# predates the rollup while a new one rolls out.
RECENT_HOURS = 6
# Filled per pass going back, so the first fill reads a week of the usage log at a
# time rather than all of it at once. A week of the busiest deployment reads in
# seconds.
BACKFILL_HOURS = 24 * 7


class UsageRollupRefresh:
    """Refresh the hourly usage rollup once per ``interval`` seconds."""

    def __init__(self, build_service: Callable[[UnitOfWork], UsageService], *, interval: float) -> None:
        self._build_service = build_service
        self._interval = interval

    async def run(self) -> None:
        while True:
            await self.refresh()
            await asyncio.sleep(self._interval)

    async def refresh(self) -> None:
        """One pass. A failure is logged and left for the next pass, so the worker never ends on one."""
        try:
            async with create_unit_of_work() as uow:
                await self._build_service(uow).refresh_rollup(
                    now=datetime.now(UTC), recent_hours=RECENT_HOURS, backfill_hours=BACKFILL_HOURS
                )
        except DATABASE_ERRORS as exc:
            logger.warning(
                "Usage rollup refresh failed (%s); retrying in %ss", describe_database_error(exc), self._interval
            )
        except Exception:
            # Raised out, this would end the worker for the life of the process (see main._run_feature_worker).
            logger.exception("Usage rollup refresh failed; retrying in %ss", self._interval)
