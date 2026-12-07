"""Settle the video jobs nobody comes back for.

A video is billed when a read finds it completed, but the provider charges for
it whether or not anyone reads it back. This sweep asks the provider about
every recent job that is neither charged nor ended, and settles it as a read
would: a completed job is billed once, and a failed one ends with its hold.
A job past the window is left alone; its hold lapses on the billing port's own
timer.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from any_llm import aretrieve_video

from gateway.api.deps import build_video_job_service
from gateway.api.routes._passthrough import resolve_provider_by_name
from gateway.api.routes.videos import settle_job
from gateway.core.database import DATABASE_ERRORS, describe_database_error, release_session
from gateway.core.unit_of_work import create_unit_of_work_with_session
from gateway.log_config import logger
from gateway.ports.billing_port import BillingPort
from gateway.ports.model_provider_port import ModelProviderPort
from gateway.services.workspace_scope import organization_for_workspace_id

if TYPE_CHECKING:
    from gateway.container import Container
    from gateway.core.config import GatewayConfig
    from gateway.models.inference import VideoJobRecord

# A job younger than this is left to the caller polling it, who usually settles it first.
SETTLE_AFTER = timedelta(minutes=2)
# How far back the sweep looks. A provider keeps a job about a day, and the hold lasts past this.
SETTLE_WITHIN = timedelta(hours=24)
SWEEP_BATCH = 50


async def run_video_settlement_sweeper(interval: float, config: GatewayConfig, container: Container) -> None:
    """Settle unsettled video jobs until shutdown, retrying failures on the next tick."""
    while True:
        await asyncio.sleep(interval)
        try:
            settled = await sweep_unsettled_videos(config, container, now=datetime.now(UTC))
            if settled:
                logger.info("Video settlement sweep settled or ended %d jobs", settled)
        except asyncio.CancelledError:
            raise
        except Exception:
            # An escaping error would end this worker, and nothing restarts it.
            logger.warning("Video settlement sweep failed; retrying in %ss", interval, exc_info=True)


async def sweep_unsettled_videos(
    config: GatewayConfig, container: Container, *, now: datetime, limit: int = SWEEP_BATCH
) -> int:
    """Ask the provider about up to ``limit`` unsettled jobs and settle each it reports finished.

    Returns how many it looked at that are now settled or ended. Each job is
    settled on its own transaction, so one that fails is retried next time
    without holding back the rest.
    """
    async with create_unit_of_work_with_session() as (session, uow):
        jobs = build_video_job_service(container, uow, session)
        records = await jobs.unsettled(
            started_before=now - SETTLE_AFTER, started_after=now - SETTLE_WITHIN, limit=limit
        )
    finished = 0
    for record in records:
        try:
            finished += await _settle_one(config, container, record)
        except asyncio.CancelledError:
            raise
        except DATABASE_ERRORS as exc:
            logger.warning("Could not settle video job %s: %s", record.id, describe_database_error(exc))
        except Exception as exc:
            logger.warning("Could not settle video job %s on %s (%s)", record.id, record.provider, type(exc).__name__)
    return finished


async def _settle_one(config: GatewayConfig, container: Container, record: VideoJobRecord) -> bool:
    """Ask about one job and settle it as a read would; True once it is charged or ended."""
    async with create_unit_of_work_with_session() as (session, uow):
        jobs = build_video_job_service(container, uow, session)
        if record.workspace_id is None:
            # Its workspace was deleted: nothing names an organization to charge.
            await jobs.end_uncharged(record.id, release_hold=None)
            return True
        organization_id = await organization_for_workspace_id(session, record.workspace_id)
        provider, kwargs, deployment_paid = await resolve_provider_by_name(
            config,
            record.provider,
            port=container.resolve(ModelProviderPort, session, uow=uow),
            organization_id=organization_id,
            country_gate=None,
            workspace_id=record.workspace_id,
        )
        await release_session(session)
        job = jobs.remembered(record)
        if job is None:
            job = await aretrieve_video(provider, record.id, **kwargs)
            if job.status == "completed":
                await jobs.remember_completed(record, job)
        if job.status not in ("completed", "failed"):
            return False
        await settle_job(
            record,
            job,
            db=session,
            jobs=jobs,
            billing=container.resolve(BillingPort, session),
            provider=provider,
            workspace_id=record.workspace_id,
            organization_id=organization_id,
            deployment_paid=deployment_paid,
        )
        return True
