from collections.abc import Iterable, Sequence
from datetime import datetime
from typing import Never

from sqlalchemy import select

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.remote import RemoteSessionEvent
from gateway.repositories.base_repository import BaseRepository


class RemoteSessionEventRepository(BaseRepository[RemoteSessionEvent, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, RemoteSessionEvent)

    async def add(
        self,
        *,
        session_id: str,
        sequence: int,
        event_id: str,
        type: str,
        turn_id: str | None,
        occurred_at: datetime,
        sealed_payload: bytes,
    ) -> None:
        self.db.add(
            RemoteSessionEvent(
                session_id=session_id,
                sequence=sequence,
                event_id=event_id,
                type=type,
                turn_id=turn_id,
                occurred_at=occurred_at,
                sealed_payload=sealed_payload,
            )
        )
        await self.db.flush()

    async def sequences_of(self, session_id: str, event_ids: Iterable[str]) -> dict[str, int]:
        result = await self.db.execute(
            select(RemoteSessionEvent.event_id, RemoteSessionEvent.sequence).where(
                RemoteSessionEvent.session_id == session_id, RemoteSessionEvent.event_id.in_(list(event_ids))
            )
        )
        return {event_id: sequence for event_id, sequence in result.tuples()}

    async def list_after(self, session_id: str, after: int, *, limit: int) -> Sequence[RemoteSessionEvent]:
        result = await self.db.execute(
            select(RemoteSessionEvent)
            .where(RemoteSessionEvent.session_id == session_id, RemoteSessionEvent.sequence > after)
            .order_by(RemoteSessionEvent.sequence)
            .limit(limit)
        )
        return result.scalars().all()
