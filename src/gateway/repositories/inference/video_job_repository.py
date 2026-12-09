"""Data access for the video jobs callers start here."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Never, cast

from sqlalchemy import func, or_, select, text, update
from sqlalchemy.engine import CursorResult

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.inference import SWEPT_VIDEO_JOBS, VideoJobRecord
from gateway.repositories.base_repository import BaseRepository
from gateway.repositories.users_repository import live_end_user_ids_of

if TYPE_CHECKING:
    import uuid
    from decimal import Decimal


class VideoJobRepository(BaseRepository[VideoJobRecord, Never, Never]):
    """Add, find and page video job records, and claim one's accounting, in the open block of a Unit of Work."""

    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, VideoJobRecord)

    async def add(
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
        on_tenant_credential: bool | None = None,
    ) -> VideoJobRecord:
        """Stage the record of a job the provider accepted."""
        record = VideoJobRecord(
            id=video_id,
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
            held=held,
            hold_id=hold_id,
            on_tenant_credential=on_tenant_credential,
        )
        self.db.add(record)
        await self.db.flush()
        return record

    async def find(self, video_id: str) -> VideoJobRecord | None:
        """The job's record, read fresh rather than from the session's identity map."""
        result = await self.db.execute(
            select(VideoJobRecord).where(VideoJobRecord.id == video_id).execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def page(
        self,
        *,
        user_id: str | None,
        end_user_of: str | None,
        workspace_id: uuid.UUID | None,
        limit: int,
    ) -> list[VideoJobRecord]:
        """The newest ``limit`` jobs of ``user_id``, and of the live end users of ``end_user_of``, in ``workspace_id``.

        The end user ids stay a subquery, so a statement's parameters never grow with how many there are.
        """
        statement = select(VideoJobRecord)
        if user_id is not None:
            readers = VideoJobRecord.user_id == user_id
            if end_user_of is not None:
                end_users = live_end_user_ids_of(end_user_of)
                readers = or_(readers, VideoJobRecord.user_id.in_(end_users))
            statement = statement.where(readers)
        if workspace_id is not None:
            statement = statement.where(VideoJobRecord.workspace_id == workspace_id)
        statement = statement.order_by(VideoJobRecord.created_at.desc(), VideoJobRecord.id).limit(limit)
        return list((await self.db.execute(statement)).scalars().all())

    async def remember_completed(
        self,
        video_id: str,
        *,
        seconds: int | None,
        cost: Decimal | None,
        output_url: str | None,
        output_mime_type: str | None,
        completed_at: datetime,
    ) -> None:
        """Keep what the completed job reported on its record, with the first completion time it was given."""
        await self.db.execute(
            update(VideoJobRecord)
            .where(VideoJobRecord.id == video_id)
            .values(
                completed_at=func.coalesce(VideoJobRecord.completed_at, completed_at),
                completed_seconds=seconds,
                completed_cost=cost,
                output_url=output_url,
                output_mime_type=output_mime_type,
            )
            .execution_options(synchronize_session=False)
        )

    async def remember_output(self, video_id: str, *, output_url: str, output_mime_type: str) -> None:
        """Replace the video address a completed job's record keeps."""
        await self.db.execute(
            update(VideoJobRecord)
            .where(VideoJobRecord.id == video_id)
            .values(output_url=output_url, output_mime_type=output_mime_type)
            .execution_options(synchronize_session=False)
        )

    async def claim_accounting(self, video_id: str) -> bool:
        """Mark the job billed, returning True to the one caller that moves ``accounted_at`` off NULL.

        A job already ended is not claimed, so one the sweep gave up on and an
        operator reconciled is never charged again. The UPDATE takes the row
        lock, so a concurrent claim or end on the same job waits and then sees
        it taken.
        """
        statement = (
            update(VideoJobRecord)
            .where(
                VideoJobRecord.id == video_id,
                VideoJobRecord.accounted_at.is_(None),
                VideoJobRecord.ended_at.is_(None),
            )
            .values(accounted_at=datetime.now(UTC))
            .execution_options(synchronize_session=False)
        )
        result = cast("CursorResult[Any]", await self.db.execute(statement))
        return bool(result.rowcount)

    async def take_hold(self, video_id: str) -> tuple[Decimal, str] | None:
        """Clear the job's hold, returning it and its name to the one caller that clears it; None when none is left.

        The read locks the row, so a concurrent caller waits and then finds it cleared.
        """
        found = (
            await self.db.execute(
                select(VideoJobRecord.held, VideoJobRecord.hold_id)
                .where(VideoJobRecord.id == video_id, VideoJobRecord.held.is_not(None))
                .with_for_update()
            )
        ).one_or_none()
        if found is None or found.held is None:
            return None
        await self.db.execute(
            update(VideoJobRecord)
            .where(VideoJobRecord.id == video_id)
            .values(held=None, hold_id=None)
            .execution_options(synchronize_session=False)
        )
        return found.held, found.hold_id or ""

    async def end(self, video_id: str) -> bool:
        """Mark a job that will not be charged as ended, returning True to the one caller that does.

        A job already charged is not ended, so the sweep stops asking about it either way.
        """
        statement = (
            update(VideoJobRecord)
            .where(
                VideoJobRecord.id == video_id,
                VideoJobRecord.ended_at.is_(None),
                VideoJobRecord.accounted_at.is_(None),
            )
            .values(ended_at=datetime.now(UTC))
            .execution_options(synchronize_session=False)
        )
        result = cast("CursorResult[Any]", await self.db.execute(statement))
        return bool(result.rowcount)

    async def unsettled(self, *, started_before: datetime, limit: int) -> list[VideoJobRecord]:
        """Up to ``limit`` deployment-paid jobs started before ``started_before``, neither charged nor ended.

        The least recently tried come first, a job never tried before any, so a
        job that keeps failing leaves room for the rest. ``SWEPT_VIDEO_JOBS`` is
        also the predicate of the index that serves this.
        """
        statement = (
            select(VideoJobRecord)
            .where(text(SWEPT_VIDEO_JOBS), VideoJobRecord.created_at < started_before)
            .order_by(
                VideoJobRecord.settle_attempted_at.asc().nulls_first(), VideoJobRecord.created_at, VideoJobRecord.id
            )
            .limit(limit)
        )
        return list((await self.db.execute(statement)).scalars().all())

    async def mark_attempted(self, video_ids: list[str], *, at: datetime) -> None:
        """Record that the settlement sweep picked these jobs at ``at``."""
        if not video_ids:
            return
        await self.db.execute(
            update(VideoJobRecord)
            .where(VideoJobRecord.id.in_(video_ids))
            .values(settle_attempted_at=at)
            .execution_options(synchronize_session=False)
        )
