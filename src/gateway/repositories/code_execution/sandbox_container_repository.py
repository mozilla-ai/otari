from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast

from sqlalchemy import CursorResult, delete, or_, select, update

from gateway.core.unit_of_work import UnitOfWork, session_for
from gateway.models.tools import SandboxContainer


@dataclass(frozen=True)
class SandboxContainerRow:
    id: str
    user_id: str
    workspace_id: uuid.UUID
    provider: str
    provider_session_id: str
    created_at: datetime
    last_used_at: datetime
    expires_at: datetime
    hard_expires_at: datetime
    in_use_until: datetime | None = None
    session_image: str | None = None


def _as_utc(value: datetime) -> datetime:
    # SQLite hands datetimes back naive; they were stored as UTC.
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def _row(model: SandboxContainer) -> SandboxContainerRow:
    return SandboxContainerRow(
        id=model.id,
        user_id=model.user_id,
        workspace_id=model.workspace_id,
        provider=model.provider,
        provider_session_id=model.provider_session_id,
        created_at=_as_utc(model.created_at),
        last_used_at=_as_utc(model.last_used_at),
        expires_at=_as_utc(model.expires_at),
        hard_expires_at=_as_utc(model.hard_expires_at),
        in_use_until=_as_utc(model.in_use_until) if model.in_use_until is not None else None,
        session_image=model.session_image,
    )


async def get_container_row(uow: UnitOfWork, container_id: str) -> SandboxContainerRow | None:
    db = session_for(uow)
    model = (await db.execute(select(SandboxContainer).where(SandboxContainer.id == container_id))).scalar_one_or_none()
    return _row(model) if model is not None else None


async def upsert_container_row(uow: UnitOfWork, row: SandboxContainerRow) -> None:
    """created_at and hard_expires_at are kept on a resume, so the hard clock never restarts."""
    db = session_for(uow)
    existing = (await db.execute(select(SandboxContainer).where(SandboxContainer.id == row.id))).scalar_one_or_none()
    if existing is None:
        db.add(
            SandboxContainer(
                id=row.id,
                user_id=row.user_id,
                workspace_id=row.workspace_id,
                provider=row.provider,
                provider_session_id=row.provider_session_id,
                created_at=row.created_at,
                last_used_at=row.last_used_at,
                expires_at=row.expires_at,
                hard_expires_at=row.hard_expires_at,
                in_use_until=None,
                session_image=row.session_image,
            )
        )
    else:
        existing.provider_session_id = row.provider_session_id
        existing.last_used_at = row.last_used_at
        existing.expires_at = row.expires_at
        existing.in_use_until = None
    await db.flush()


async def claim_container_row(uow: UnitOfWork, container_id: str, *, now: datetime, until: datetime) -> bool:
    """One conditional update so racing requests cannot both win; a claim never given back is
    retaken once in_use_until is past.
    """
    db = session_for(uow)
    result = cast(
        "CursorResult[Any]",
        await db.execute(
            update(SandboxContainer)
            .where(
                SandboxContainer.id == container_id,
                or_(SandboxContainer.in_use_until.is_(None), SandboxContainer.in_use_until <= now),
            )
            .values(in_use_until=until)
        ),
    )
    await db.flush()
    return bool(result.rowcount)


async def release_container_claim(uow: UnitOfWork, container_id: str, *, claimed_until: datetime) -> None:
    """Only the claim that wrote ``claimed_until`` is cleared: once it lapses, a successor's claim
    holds a later time and survives.
    """
    db = session_for(uow)
    await db.execute(
        update(SandboxContainer)
        .where(SandboxContainer.id == container_id, SandboxContainer.in_use_until == claimed_until)
        .values(in_use_until=None)
    )
    await db.flush()


async def delete_container_rows(uow: UnitOfWork, container_ids: Sequence[str]) -> None:
    if not container_ids:
        return
    db = session_for(uow)
    await db.execute(delete(SandboxContainer).where(SandboxContainer.id.in_(list(container_ids))))
    await db.flush()


async def expired_container_ids(uow: UnitOfWork, *, now: datetime, batch_size: int) -> list[str]:
    db = session_for(uow)
    result = await db.execute(
        select(SandboxContainer.id)
        .where(or_(SandboxContainer.expires_at <= now, SandboxContainer.hard_expires_at <= now))
        .order_by(SandboxContainer.expires_at)
        .limit(batch_size)
    )
    return list(result.scalars().all())
