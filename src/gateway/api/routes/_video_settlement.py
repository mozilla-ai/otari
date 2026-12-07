"""Settle the video jobs nobody comes back for.

A video is billed when a read finds it completed, but the provider charges for
it whether or not anyone reads it back. This sweep asks the provider about
every deployment-paid job that is neither charged nor ended, least recently
tried first, and settles it as a read would: a completed job is billed once,
and a failed one ends with its hold. A completion already stored settles from
the job's record without asking the provider or resolving its credential. A
job the sweep still cannot settle once it is older than ``GIVE_UP_AFTER`` ends
uncharged and is logged for an operator to reconcile. Its hold is not released
there: ``GIVE_UP_AFTER`` outlasts the hold, which the billing port releases
once it lapses (``hold_for_call``).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from any_llm import LLMProvider, aretrieve_video
from any_llm.exceptions import InvalidRequestError, UnsupportedProviderError

from gateway.api.deps import build_video_job_service
from gateway.api.routes._passthrough import resolve_provider_by_name
from gateway.api.routes.videos import settle_job
from gateway.core.database import DATABASE_ERRORS, describe_database_error, release_session
from gateway.core.unit_of_work import create_unit_of_work_with_session
from gateway.log_config import logger
from gateway.ports.billing_port import BillingPort
from gateway.ports.model_provider_port import ModelProviderPort
from gateway.services.providers import hosted_implementation
from gateway.services.workspace_scope import organization_for_workspace_id

if TYPE_CHECKING:
    from gateway.container import Container
    from gateway.core.config import GatewayConfig
    from gateway.models.inference import VideoJobRecord

# A job younger than this is left to the caller polling it, who usually settles it first.
SETTLE_AFTER = timedelta(minutes=2)
# Past any outage the sweep could catch up from, and past the job's hold (``VIDEO_HOLD``).
GIVE_UP_AFTER = timedelta(days=7)
SWEEP_BATCH = 50


async def sweep_unsettled_videos(
    config: GatewayConfig, container: Container, *, now: datetime, limit: int = SWEEP_BATCH
) -> int:
    """Ask the provider about up to ``limit`` unsettled jobs and settle each it reports finished.

    Returns how many it looked at that are now settled or ended. Each job is
    settled on its own transaction, so one that fails is retried on a later
    sweep, after the jobs tried less recently.
    """
    async with create_unit_of_work_with_session() as (session, uow):
        jobs = build_video_job_service(container, uow, session)
        records = await jobs.due_for_settlement(started_before=now - SETTLE_AFTER, limit=limit, now=now)
    finished = 0
    for record in records:
        settled = False
        try:
            settled = await _settle_one(config, container, record)
        except asyncio.CancelledError:
            raise
        except DATABASE_ERRORS as exc:
            logger.warning("Could not settle video job %s: %s", record.id, describe_database_error(exc))
        except Exception as exc:
            logger.warning("Could not settle video job %s on %s (%s)", record.id, record.provider, type(exc).__name__)
        if not settled and record.created_at < now - GIVE_UP_AFTER:
            settled = await _give_up(container, record)
        finished += settled
    return finished


async def _give_up(container: Container, record: VideoJobRecord) -> bool:
    """End a job the sweep could not settle in ``GIVE_UP_AFTER``, uncharged; True once it is ended."""
    try:
        async with create_unit_of_work_with_session() as (session, uow):
            ended = await build_video_job_service(container, uow, session).end_uncharged(record.id, release_hold=None)
    except DATABASE_ERRORS as exc:
        logger.warning("Could not end video job %s: %s", record.id, describe_database_error(exc))
        return False
    if ended:
        logger.error(
            "Video job %s on %s could not be settled within %s; it ends uncharged. Reconcile it upstream.",
            record.id,
            record.provider,
            GIVE_UP_AFTER,
        )
    return ended


async def _settle_one(config: GatewayConfig, container: Container, record: VideoJobRecord) -> bool:
    """Ask about one job and settle it as a read would; True once it is charged or ended."""
    async with create_unit_of_work_with_session() as (session, uow):
        jobs = build_video_job_service(container, uow, session)
        if record.workspace_id is None:
            # Its workspace was deleted: nothing names an organization to charge.
            ended = await jobs.end_uncharged(record.id, release_hold=None)
            if ended:
                logger.error(
                    "Video job %s ends uncharged: its workspace was deleted. Reconcile it upstream.", record.id
                )
            return ended
        organization_id = await organization_for_workspace_id(session, record.workspace_id)
        job = jobs.remembered(record)
        # A stored completion settles by what the job recorded, so no live credential is needed for it.
        recorded = _recorded_implementation(record) if job is not None else None
        if recorded is not None:
            provider, deployment_paid = recorded, True
        else:
            provider, kwargs, deployment_paid = await resolve_provider_by_name(
                config,
                record.provider,
                port=container.resolve(ModelProviderPort, session, uow=uow),
                organization_id=organization_id,
                country_gate=None,
                workspace_id=record.workspace_id,
            )
        await release_session(session)
        if job is None:
            try:
                job = await aretrieve_video(provider, record.id, **kwargs)
            except InvalidRequestError:
                # A provider that has forgotten the job, as a read finds it: its stored completion still settles it.
                job = jobs.as_recorded(record)
                if job is None:
                    raise
            if job.status == "completed":
                await jobs.remember_completed(record, job)
        return await settle_job(
            record,
            job,
            jobs=jobs,
            billing=container.resolve(BillingPort, session),
            provider=provider,
            workspace_id=record.workspace_id,
            organization_id=organization_id,
            deployment_paid=deployment_paid,
        )


def _recorded_implementation(record: VideoJobRecord) -> LLMProvider | None:
    """The implementation a deployment-paid job was started on, from its record; None when the record cannot say."""
    if not record.deployment_paid:
        return None
    try:
        return LLMProvider.from_string(hosted_implementation(record.provider) or record.provider)
    except UnsupportedProviderError:
        return None
