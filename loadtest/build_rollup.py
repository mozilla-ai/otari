"""Build the hourly usage rollup over every usage row, as the worker's passes would once
its backfill is done. ``run.sh`` pipes it to ``python -`` in the replica, so it runs
the build under test; a build that predates the rollup has none to build.
"""

import asyncio
from datetime import UTC, datetime

from gateway.api.deps.usage_and_telemetry import get_usage_service
from gateway.core.config import load_config
from gateway.core.database import init_db
from gateway.core.unit_of_work import create_unit_of_work

try:
    from gateway.repositories.usage_and_telemetry import UsageLogRepository, UsageRollupRepository
    from gateway.services.usage_and_telemetry._rollup import BACKFILL_HOURS, RECENT_HOURS, SETTLE
except ImportError:
    raise SystemExit(0) from None

_LOCK_RETRIES = 60
_LOCK_RETRY_S = 0.5


async def main() -> None:
    init_db(load_config("/app/config.yml"))
    reached = None
    skipped = 0
    while True:
        async with create_unit_of_work() as uow:
            service = get_usage_service(uow)
            ran = await service.refresh_rollup(
                now=datetime.now(UTC), settle=SETTLE, recent_hours=RECENT_HOURS, backfill_hours=BACKFILL_HOURS
            )
        if ran is False:
            skipped += 1
            if skipped > _LOCK_RETRIES:
                raise RuntimeError("usage rollup lock stayed held")
            await asyncio.sleep(_LOCK_RETRY_S)
            continue
        skipped = 0
        async with create_unit_of_work() as uow, uow:
            coverage = await UsageRollupRepository(uow).coverage()
            oldest = await UsageLogRepository(uow).oldest_hour()
        if oldest is None or (coverage is not None and (coverage.from_hour <= oldest or coverage.from_hour == reached)):
            break
        reached = coverage.from_hour if coverage is not None else None
    print(f"usage rollup built: {coverage}")


asyncio.run(main())
