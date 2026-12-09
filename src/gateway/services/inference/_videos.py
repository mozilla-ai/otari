"""Video jobs: who may read one, the record of who started it, and billing a completed one once."""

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
    """What ``seconds`` of the job cost at the rate ``found``, under the rules its request meets."""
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


# How far, as a share of what the provider charged, a rate's price may sit from
# it before the rate is taken to be stale or wrong.
STRAY_CHARGE_MARGIN = Decimal("0.1")


def _stray_charge(billed: Decimal, reported: float | None) -> Decimal | None:
    """What the provider charged where ``billed`` sits further from it than the margin, else ``None``."""
    charged = reported_video_cost(reported)
    if charged is None or abs(billed - charged) <= charged * STRAY_CHARGE_MARGIN:
        return None
    return charged


# The length a job is taken to be when nobody states one: the longest default a
# served provider renders, so neither the reservation nor the bill is short.
ESTIMATED_VIDEO_SECONDS = 8


@dataclass(frozen=True)
class CompletedVideoUsage:
    """What the row settling a completed video job carries: who it bills, and what it was priced at."""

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
        """What the job cost, or ``None`` when it could not be priced."""
        return None if self.charge is None else self.charge.cost


class VideoUsageRecorder(Protocol):
    """Writes the usage row that settles a completed video job, in the claim's transaction, and tells of it after."""

    async def record(self, usage: CompletedVideoUsage) -> None:
        """Stage the row in the open transaction, raising when it cannot be."""
        ...

    async def recorded(self, usage: CompletedVideoUsage) -> None:
        """Report the row once its transaction has committed. Never raises."""
        ...


class VideoRateLookup(Protocol):
    """Finds the rate a video job settles at: the model's price list, under its organization's overrides."""

    async def __call__(
        self, provider: str, model: str, *, organization_id: uuid.UUID | None, deployment_paid: bool
    ) -> ResolvedPricing | None: ...


class VideoJobService:
    """The video jobs started here: who may read one, their records, and the one-time settlement of a completed one."""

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
        """The job's record for one of its users or the master key; an unknown or foreign id is not found.

        ``user_ids`` are the users the caller bills: a key's own user, and the
        end users a service key started the job for. Both the owning user and
        the owning workspace have to match, as for a batch: the workspace half
        keeps a key in one workspace from reaching a job the same user started
        in another, and from dispatching that job's calls on the other
        workspace's organization credential. A job whose workspace was deleted
        since has none to match, so only the master key reads it.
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
        """Keep the record of a job the provider accepted, with what its price's rules may ask.

        ``created_at`` is when the request started, the time the job is billed at.
        ``deployment_paid`` says the deployment paid for the credential that
        started it, which its settlement charges by. ``held`` is the hold its
        start claimed on its organization's funds under ``hold_id``, which its
        settlement ends. ``on_tenant_credential`` says the job ran on an
        organization's key, or on an endpoint it named, which its output is read
        under from then on.

        A write that fails is tried once more. One that fails again is logged
        with the job's id, workspace and hold, so an operator can reconcile the
        job upstream, and raised: a job the gateway cannot find again must not
        be handed to the caller as started. Its hold is kept until it lapses,
        since the provider still renders the job.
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
            except DATABASE_ERRORS as exc:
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
        """The job's record, or None when no job with that id was started here."""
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
        """The newest ``limit`` jobs of ``user_id``, and of the end users of ``end_user_of``, in ``workspace_id``."""
        async with self._uow:
            return await self._jobs.page(
                user_id=user_id, end_user_of=end_user_of, workspace_id=workspace_id, limit=limit
            )

    async def remember_completed(self, record: VideoJobRecord, job: VideoJob) -> None:
        """Keep what a completed job reported, with its length, the charge, and the first output's address.

        Inline data is not kept, and a job with no output address is not
        remembered as final: the record still bills it and knows its length,
        but each read asks the provider, which keeps the bytes it returned
        inline.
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
        """Keep the address a fresh report of a completed job gives its video, and return that output.

        A provider's address can expire (Together's links do), so the one a
        record kept may no longer serve the video while the provider still has
        it. None when the report holds no address other than the one kept. An
        address that cannot be kept is still returned, since it serves this
        download; a later one asks the provider again.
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
        """The completed job the record remembers, or None when the provider has to be asked.

        A record whose completion carried no output address remembers only
        that the job completed, which a provider that returned the video
        inline, or returned none at all, can do, so the provider is asked for
        the job itself.
        """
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
        """The completion the record alone states, for a provider that no longer knows the job.

        A job whose video the provider returned inline, and that has since
        forgotten the job, reads as completed with its stored length and
        charge. It has no output address, so the bytes cannot be downloaded.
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
        """The bytes of one output, fetched only from an address the gateway may reach.

        ``operator_instance`` says the provider is a Gemini instance the
        deployment configured, which downloads through its own endpoint.
        """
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
        """Bill a completed job once and tell whether this call did.

        A job is priced at the model's per-second rate for the length the
        provider reports, else the length the request asked for. Where nobody
        states a length, it is billed what the provider charged for it, else
        the length its reservation assumed at the per-second rate. A job the
        rate has to price and no rate does stays unclaimed, so a later read
        bills it once a rate exists. A rate's price far from what the provider
        charged is warned of, since the rate is then likely stale or wrong.
        ``charge_deployment`` is given the cost before the row is written,
        where the deployment paid for the job, and ``release_hold`` ends the
        hold its start claimed first.
        """
        if record.accounted_at is not None:
            return False
        seconds = reported_seconds if reported_seconds is not None else record.seconds
        # A charge the provider states prices only a job of no stated length, so no rate prices it and none is named.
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
        """Settle the job for the one caller that claims its accounting, and tell whether this caller did.

        The claim, the usage row and the spend fold are one transaction, so a
        settlement that fails leaves the job unclaimed for a later caller, and
        no caller sees a claimed job without its row. ``charge_deployment``
        charges a deployment-paid job's cost to its organization first, where
        there is an organization to charge, after ``release_hold`` ends the
        hold its start claimed.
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
        """End a job that will not be charged, and the hold its start claimed, in one transaction.

        True to the one caller that ends it; False for a job already ended or charged.
        """
        async with self._uow:
            if not await self._jobs.end(video_id):
                return False
            if release_hold is not None and (taken := await self._jobs.take_hold(video_id)) is not None:
                await release_hold(*taken)
        return True

    async def due_for_settlement(self, *, started_before: datetime, limit: int, now: datetime) -> list[VideoJobRecord]:
        """The jobs the settlement sweep asks about next, marked as tried at ``now`` in the same commit."""
        async with self._uow:
            records = await self._jobs.unsettled(started_before=started_before, limit=limit)
            await self._jobs.mark_attempted([record.id for record in records], at=now)
        return records
