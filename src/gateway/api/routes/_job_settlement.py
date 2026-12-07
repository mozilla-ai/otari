"""The worker that bills the deferred jobs nobody reads back: video jobs and batches."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from gateway.api.routes._batch_settlement import sweep_unsettled_batches
from gateway.api.routes._video_settlement import sweep_unsettled_videos
from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.log_config import logger

if TYPE_CHECKING:
    from gateway.container import Container
    from gateway.core.config import GatewayConfig

_Sweep = Callable[["GatewayConfig", "Container"], Awaitable[int]]


async def run_job_settlement_sweeper(interval: float, config: GatewayConfig, container: Container) -> None:
    """Settle unsettled video jobs and batches until shutdown, retrying failures on the next tick."""
    sweeps: tuple[tuple[str, _Sweep], ...] = (
        ("video jobs", lambda c, k: sweep_unsettled_videos(c, k, now=datetime.now(UTC))),
        ("batches", lambda c, k: sweep_unsettled_batches(c, k, now=datetime.now(UTC))),
    )
    while True:
        await asyncio.sleep(interval)
        for name, sweep in sweeps:
            try:
                settled = await sweep(config, container)
                if settled:
                    logger.info("Job settlement sweep settled or ended %d %s", settled, name)
            except asyncio.CancelledError:
                raise
            except DATABASE_ERRORS as exc:
                logger.warning(
                    "Job settlement sweep of %s failed; retrying in %ss: %s",
                    name,
                    interval,
                    describe_database_error(exc),
                )
            except Exception:
                # An escaping error would end this worker, and nothing restarts it.
                logger.warning("Job settlement sweep of %s failed; retrying in %ss", name, interval, exc_info=True)
