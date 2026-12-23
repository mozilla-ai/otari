"""Keep the hourly usage rollup complete: closed hours built, older history filled in."""

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work
from gateway.log_config import logger
from gateway.services.usage_and_telemetry._service import UsageService

# How long after an hour closes it is built: a usage row is stamped when its
# request settles, and the batch log writer holds rows for seconds before writing them.
SETTLE = timedelta(minutes=5)
# Rebuilt on every pass, for a row that lands in an hour after it was built.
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
        # One interval in: SQLite has a single writer, which startup is using, and by then a rolling
        # deploy has replaced the replicas whose imports predate the rollup.
        while True:
            await asyncio.sleep(self._interval)
            await self.refresh()

    async def refresh(self) -> None:
        """One pass. A failure is logged and left for the next pass, so the worker never ends on one."""
        try:
            async with create_unit_of_work() as uow:
                await self._build_service(uow).refresh_rollup(
                    now=datetime.now(UTC), settle=SETTLE, recent_hours=RECENT_HOURS, backfill_hours=BACKFILL_HOURS
                )
        except DATABASE_ERRORS as exc:
            logger.warning(
                "Usage rollup refresh failed (%s); retrying in %ss", describe_database_error(exc), self._interval
            )
        except Exception:
            # Raised out, this would end the worker for the life of the process (see main._run_feature_worker).
            logger.exception("Usage rollup refresh failed; retrying in %ss", self._interval)
