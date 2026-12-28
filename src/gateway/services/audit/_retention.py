import asyncio
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work
from gateway.log_config import logger
from gateway.services.audit._service import AuditService

_BATCH = 5000


async def run_audit_retention(
    build_service: Callable[[UnitOfWork], AuditService], *, retention_days: int, interval: float
) -> None:
    while True:
        await asyncio.sleep(interval)
        removed = 0
        try:
            before = datetime.now(UTC) - timedelta(days=retention_days)
            while True:
                async with create_unit_of_work() as uow:
                    batch = await build_service(uow).purge(before=before, batch=_BATCH)
                removed += batch
                if batch < _BATCH:
                    break
        except asyncio.CancelledError:
            raise
        except DATABASE_ERRORS as exc:
            logger.warning(
                "Audit retention could not remove events (%s); retrying in %ss", describe_database_error(exc), interval
            )
        except Exception as exc:
            # An escaping error would end this worker, and nothing restarts it.
            logger.warning(
                "Audit retention could not remove events (%s); retrying in %ss", type(exc).__name__, interval
            )
        if removed:
            logger.info("Audit retention removed %d events", removed)
