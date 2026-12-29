from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol

from any_llm.types.video import VideoJob, VideoOutput

from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.inference_exceptions import VideoJobNotFoundError
from gateway.log_config import logger
from gateway.repositories.inference import VideoJobRepository
from gateway.services.inference._video_download import download_output as _download_output
from gateway.services.pricing import PriceFacts, charged_as_reported, price_video, reported_video_cost

if TYPE_CHECKING:
    import uuid

    from any_llm import LLMProvider

    from gateway.models.inference import VideoJobRecord
    from gateway.services.pricing import UsageCharge
    from gateway.services.pricing_service import ResolvedPricing


def _price_length(record: VideoJobRecord, found: ResolvedPricing | None, seconds: int) -> UsageCharge | None:
    if found is None or seconds < 0:
        return None
    facts = PriceFacts(
        at=record.created_at,
        resolution=record.resolution,
        aspect_ratio=record.aspect_ratio,
        duration=seconds,
        input_video=record.input_video,
        generate_audio=record.generate_audio,
    )
    return price_video(found.pricing, seconds, facts=facts)


# A rate priced further than this share from what the provider charged is taken to be stale or
# wrong.
STRAY_CHARGE_MARGIN = Decimal("0.1")


def _stray_charge(billed: Decimal, reported: float | None) -> Decimal | None:
    charged = reported_video_cost(reported)
    if charged is None or abs(billed - charged) <= charged * STRAY_CHARGE_MARGIN:
        return None
    return charged


# asyncpg's refused or reset connection arrives as a bare OSError.
_WRITE_ERRORS: tuple[type[BaseException], ...] = (*DATABASE_ERRORS, OSError)

# The longest default a served provider renders, so neither the reservation nor the bill is short.
ESTIMATED_VIDEO_SECONDS = 8


@dataclass(frozen=True)
class CompletedVideoUsage:
    video_id: str
    workspace_id: uuid.UUID
    api_key_id: str | None
    user_id: str
    model: str
    provider: str
    endpoint: str
    counts_toward_budget: bool
    deployment_paid: bool
    charge: UsageCharge | None
    pricing: ResolvedPricing | None

    @property
    def cost(self) -> Decimal | None:
        return None if self.charge is None else self.charge.cost


class VideoUsageRecorder(Protocol):
    async def record(self, usage: CompletedVideoUsage) -> None: ...

    async def recorded(self, usage: CompletedVideoUsage) -> None: ...


class VideoRateLookup(Protocol):
    async def __call__(
        self, provider: str, model: str, *, organization_id: uuid.UUID | None, deployment_paid: bool
    ) -> ResolvedPricing | None: ...


class VideoJobService:
    def __init__(
        self,
        uow: UnitOfWork,
        jobs: VideoJobRepository,
        *,
        usage: VideoUsageRecorder,
        fold_spend: Callable[[str, Decimal], Awaitable[None]],
        rate: VideoRateLookup,
    ) -> None:
        self._uow = uow
        self._jobs = jobs
        self._usage = usage
        self._fold_spend = fold_spend
        self._rate = rate

    @staticmethod
    def authorize(
        record: VideoJobRecord | None,
        video_id: str,
        *,
        user_ids: Collection[str | None],
        workspace_id: uuid.UUID | None,
        is_master_key: bool,
    ) -> VideoJobRecord:
        """The workspace must match too, so a key in one workspace cannot reach a job the same user
        started in another.
        """
        if record is not None:
            if is_master_key:
                return record
            if record.user_id in user_ids and record.workspace_id is not None and record.workspace_id == workspace_id:
                return record
        raise VideoJobNotFoundError(video_id)

    async def record(
        self,
        *,
        video_id: str,
        provider: str,
        model: str,
        user_id: str,
        api_key_id: str | None,
        workspace_id: uuid.UUID | None,
        seconds: int | None,
        counts_toward_budget: bool,
        resolution: str | None,
        aspect_ratio: str | None,
        input_video: bool | None,
        generate_audio: bool | None,
        created_at: datetime,
        deployment_paid: bool,
        held: Decimal | None = None,
        hold_id: str | None = None,
        on_tenant_credential: bool = False,
    ) -> None:
        """A record write that fails twice is logged and raised, since a job the gateway cannot find
        again must not be handed to the caller as started.
        """
        for attempt in (1, 2):
            try:
                async with self._uow:
                    await self._jobs.add(
                        video_id=video_id,
                        provider=provider,
                        model=model,
                        user_id=user_id,
                        api_key_id=api_key_id,
                        workspace_id=workspace_id,
                        seconds=seconds,
                        counts_toward_budget=counts_toward_budget,
                        resolution=resolution,
                        aspect_ratio=aspect_ratio,
                        input_video=input_video,
                        generate_audio=generate_audio,
                        created_at=created_at,
                        deployment_paid=deployment_paid,
                        held=held if held else None,
                        hold_id=hold_id if held else None,
                        on_tenant_credential=on_tenant_credential,
                    )
            except _WRITE_ERRORS as exc:
                if attempt == 2:
                    logger.error(
                        "The record of video job '%s' on %s could not be written; the job runs upstream unrecorded, "
                        "uncharged, with its hold of %s left to lapse (workspace=%s deployment_paid=%s). "
                        "Reconcile it upstream: %s",
                        video_id,
                        provider,
                        held,
                        workspace_id,
                        deployment_paid,
                        describe_database_error(exc),
                    )
                    raise
            else:
                return

    async def find(self, video_id: str) -> VideoJobRecord | None:
        async with self._uow:
            return await self._jobs.find(video_id)

    async def page(
        self,
        *,
        user_id: str | None,
        end_user_of: str | None,
        workspace_id: uuid.UUID | None,
        limit: int,
    ) -> list[VideoJobRecord]:
        async with self._uow:
            return await self._jobs.page(
                user_id=user_id, end_user_of=end_user_of, workspace_id=workspace_id, limit=limit
            )

    async def remember_completed(self, record: VideoJobRecord, job: VideoJob) -> None:
        """Inline data is not kept, so a job with no output address is not remembered as final and
        each read asks the provider.
        """
        output = next((item for item in job.outputs if item.url is not None), None)
        async with self._uow:
            await self._jobs.remember_completed(
                record.id,
                seconds=job.seconds,
                cost=reported_video_cost(job.cost),
                output_url=None if output is None else output.url,
                output_mime_type=None if output is None else output.mime_type,
                completed_at=datetime.now(UTC),
            )

    async def remember_output(self, record: VideoJobRecord, job: VideoJob) -> VideoOutput | None:
        """A provider's address can expire (Together's links do), so a kept address may no longer
        serve the video.
        """
        video_id = record.id
        output = next((item for item in job.outputs if item.url is not None), None)
        if output is None or output.url is None or output.url == record.output_url:
            return None
        try:
            async with self._uow:
                await self._jobs.remember_output(video_id, output_url=output.url, output_mime_type=output.mime_type)
        except DATABASE_ERRORS as exc:
            logger.warning("Could not keep a fresh address for video %s: %s", video_id, describe_database_error(exc))
        return output

    @staticmethod
    def remembered(record: VideoJobRecord) -> VideoJob | None:
        if record.completed_at is None or record.output_url is None:
            return None
        outputs = [VideoOutput(url=record.output_url, mime_type=record.output_mime_type or "video/mp4")]
        return VideoJob(
            id=record.id,
            model=record.model,
            status="completed",
            created_at=int(record.created_at.timestamp()),
            completed_at=int(record.completed_at.timestamp()),
            seconds=record.completed_seconds,
            outputs=outputs,
            cost=None if record.completed_cost is None else float(record.completed_cost),
        )

    @staticmethod
    def as_recorded(record: VideoJobRecord) -> VideoJob | None:
        """A job whose video came back inline reads as completed with its stored length and charge,
        but has no address to download.
        """
        if record.completed_at is None:
            return None
        return VideoJob(
            id=record.id,
            model=record.model,
            status="completed",
            created_at=int(record.created_at.timestamp()),
            completed_at=int(record.completed_at.timestamp()),
            seconds=record.completed_seconds,
            cost=None if record.completed_cost is None else float(record.completed_cost),
        )

    @staticmethod
    async def download_output(
        output: VideoOutput,
        provider: LLMProvider,
        kwargs: dict[str, Any],
        *,
        allow_private_hosts: bool = False,
        operator_instance: bool = False,
    ) -> bytes:
        return await _download_output(
            output,
            provider,
            kwargs,
            allow_private_hosts=allow_private_hosts,
            operator_instance=operator_instance,
        )

    async def settle_completed(
        self,
        record: VideoJobRecord,
        *,
        reported_seconds: int | None,
        reported_cost: float | None,
        endpoint: str,
        workspace_id: uuid.UUID,
        organization_id: uuid.UUID | None,
        deployment_paid: bool,
        charge_deployment: Callable[[Decimal | None], Awaitable[None]] | None = None,
        release_hold: Callable[[Decimal, str], Awaitable[None]] | None = None,
    ) -> bool:
        """A job the rate has to price and no rate does stays unclaimed, so a later read bills it
        once a rate exists.
        """
        if record.accounted_at is not None:
            return False
        seconds = reported_seconds if reported_seconds is not None else record.seconds
        # A charge the provider states prices only a job of no stated length, so no rate prices it.
        found: ResolvedPricing | None = None
        charge = charged_as_reported(reported_cost) if seconds is None else None
        if charge is None:
            found = await self._rate(
                record.provider, record.model, organization_id=organization_id, deployment_paid=deployment_paid
            )
            charge = _price_length(record, found, ESTIMATED_VIDEO_SECONDS if seconds is None else seconds)
        if charge is None:
            logger.warning(
                "Video job %s on %s:%s completed with no per-second video price; it stays unbilled until one is set",
                record.id,
                record.provider,
                record.model,
            )
            return False
        stray = None if found is None else _stray_charge(charge.cost, reported_cost)
        if stray is not None:
            logger.warning(
                "Video job %s on %s:%s was billed %s at the stored rate, but the provider charged %s; "
                "the rate may be stale or wrong",
                record.id,
                record.provider,
                record.model,
                charge.cost,
                stray,
            )
        usage = CompletedVideoUsage(
            video_id=record.id,
            workspace_id=workspace_id,
            api_key_id=record.api_key_id,
            user_id=record.user_id,
            model=record.model,
            provider=record.provider,
            endpoint=endpoint,
            counts_toward_budget=record.counts_toward_budget,
            deployment_paid=deployment_paid,
            charge=charge,
            pricing=found,
        )
        charge_cost = None if charge_deployment is None else partial(charge_deployment, usage.cost)
        return await self.settle_once(record.id, usage, charge_deployment=charge_cost, release_hold=release_hold)

    async def settle_once(
        self,
        video_id: str,
        usage: CompletedVideoUsage,
        *,
        charge_deployment: Callable[[], Awaitable[None]] | None = None,
        release_hold: Callable[[Decimal, str], Awaitable[None]] | None = None,
    ) -> bool:
        """The claim, the usage row and the spend fold are one transaction, so a failed settlement
        leaves the job unclaimed.
        """
        async with self._uow:
            if not await self._jobs.claim_accounting(video_id):
                return False
            if release_hold is not None and (taken := await self._jobs.take_hold(video_id)) is not None:
                await release_hold(*taken)
            if charge_deployment is not None:
                await charge_deployment()
            await self._usage.record(usage)
            cost = usage.cost
            if cost and usage.counts_toward_budget:
                await self._fold_spend(usage.user_id, cost)
        await self._usage.recorded(usage)
        return True

    async def end_uncharged(
        self, video_id: str, *, release_hold: Callable[[Decimal, str], Awaitable[None]] | None
    ) -> bool:
        async with self._uow:
            if not await self._jobs.end(video_id):
                return False
            if release_hold is not None and (taken := await self._jobs.take_hold(video_id)) is not None:
                await release_hold(*taken)
        return True

    async def due_for_settlement(self, *, started_before: datetime, limit: int, now: datetime) -> list[VideoJobRecord]:
        async with self._uow:
            records = await self._jobs.unsettled(started_before=started_before, limit=limit)
            await self._jobs.mark_attempted([record.id for record in records], at=now)
        return records
