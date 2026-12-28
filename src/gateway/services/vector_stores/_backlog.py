import asyncio
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work
from gateway.log_config import logger
from gateway.metrics import REGISTRY, Collector, GaugeMetricFamily
from gateway.models.vector_stores import VectorStoreJobKind
from gateway.repositories.vector_stores import VectorStoreRepositories

REFRESH_SECONDS = 15.0
# An autoscaler must see no number rather than an old one while the database cannot be read.
_STALE_AFTER_SECONDS = 4 * REFRESH_SECONDS


@dataclass(frozen=True)
class Backlog:
    """What waits across every process sharing the database, and how long the oldest has been ready."""

    files_waiting: int
    files_running: int
    files_oldest_seconds: float
    reindex_waiting: int
    reindex_running: int
    reindex_oldest_seconds: float
    removals_waiting: int
    removals_oldest_seconds: float


class _BacklogCollector(Collector):
    def __init__(self, monotonic: Callable[[], float] = time.monotonic) -> None:
        self._monotonic = monotonic
        self._latest: tuple[float, Backlog] | None = None

    def report(self, backlog: Backlog, *, read_at: float) -> None:
        self._latest = (read_at, backlog)

    def clear(self) -> None:
        self._latest = None

    def collect(self) -> Iterator[GaugeMetricFamily]:
        if self._latest is None:
            return
        read_at, backlog = self._latest
        if self._monotonic() - read_at > _STALE_AFTER_SECONDS:
            return
        yield GaugeMetricFamily(
            "gateway_vector_store_ingestion_waiting",
            "Files a worker could start on now, across the whole deployment",
            value=backlog.files_waiting,
        )
        yield GaugeMetricFamily(
            "gateway_vector_store_ingestion_running",
            "Files being ingested, across the whole deployment",
            value=backlog.files_running,
        )
        yield GaugeMetricFamily(
            "gateway_vector_store_ingestion_oldest_waiting_seconds",
            "How long the file waiting longest has been ready for a worker, 0 with none waiting",
            value=backlog.files_oldest_seconds,
        )
        yield GaugeMetricFamily(
            "gateway_vector_store_reindex_waiting",
            "Files of re-indexes a worker could start on now, across the whole deployment",
            value=backlog.reindex_waiting,
        )
        yield GaugeMetricFamily(
            "gateway_vector_store_reindex_running",
            "Files being brought to another index of their store, across the whole deployment",
            value=backlog.reindex_running,
        )
        yield GaugeMetricFamily(
            "gateway_vector_store_reindex_oldest_waiting_seconds",
            "How long the file of a re-index waiting longest has been ready for a worker, 0 with none waiting",
            value=backlog.reindex_oldest_seconds,
        )
        yield GaugeMetricFamily(
            "gateway_vector_store_removals_waiting",
            "Removals from vector databases due now, across the whole deployment",
            value=backlog.removals_waiting,
        )
        yield GaugeMetricFamily(
            "gateway_vector_store_removals_oldest_waiting_seconds",
            "How long the removal waiting longest has been due, 0 with none waiting",
            value=backlog.removals_oldest_seconds,
        )


BACKLOG_COLLECTOR = _BacklogCollector()
REGISTRY.register(BACKLOG_COLLECTOR)


def _now() -> datetime:
    return datetime.now(UTC)


class VectorStoreBacklog:
    def __init__(
        self,
        units: Callable[[], AbstractAsyncContextManager[UnitOfWork]],
        *,
        lease: timedelta,
        clock: Callable[[], datetime] = _now,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._units = units
        self._lease = lease
        self._clock = clock
        self._monotonic = monotonic

    async def read(self) -> Backlog:
        now = self._clock()
        async with self._units() as uow, uow:
            repos = VectorStoreRepositories.on(uow)
            files = await repos.jobs.backlog(now=now, lease=self._lease)
            reindexed = await repos.jobs.backlog(now=now, lease=self._lease, kind=VectorStoreJobKind.REINDEX_FILE)
            removals_waiting, removal_due = await repos.leftovers.backlog(now)
        return Backlog(
            files_waiting=files.waiting,
            files_running=files.running,
            files_oldest_seconds=_age(files.ready_since, now),
            reindex_waiting=reindexed.waiting,
            reindex_running=reindexed.running,
            reindex_oldest_seconds=_age(reindexed.ready_since, now),
            removals_waiting=removals_waiting,
            removals_oldest_seconds=_age(removal_due, now),
        )

    async def refresh(self) -> None:
        while True:
            try:
                # Before the queries: the counts are as old as the start of a slow read.
                read_at = self._monotonic()
                BACKLOG_COLLECTOR.report(await self.read(), read_at=read_at)
            except DATABASE_ERRORS as exc:
                logger.warning("Could not count waiting vector store work: %s", describe_database_error(exc))
            except Exception as exc:
                logger.warning("Could not count waiting vector store work (%s)", type(exc).__name__)
            await asyncio.sleep(REFRESH_SECONDS)


def _age(since: datetime | None, now: datetime) -> float:
    return 0.0 if since is None else max(0.0, (now - since).total_seconds())


async def run_vector_store_backlog(config: GatewayConfig) -> None:
    await VectorStoreBacklog(
        create_unit_of_work, lease=timedelta(seconds=config.vector_store_ingestion_lease_sec)
    ).refresh()


def reset_vector_store_backlog() -> None:
    BACKLOG_COLLECTOR.clear()
