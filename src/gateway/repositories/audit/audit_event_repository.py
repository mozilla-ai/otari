from collections.abc import Sequence
from datetime import datetime
from typing import Never

from sqlalchemy import delete, false, select

from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.audit import AuditEvent
from gateway.repositories.base_repository import BaseRepository
from gateway.types.audit import AuditQuery


class AuditEventRepository(BaseRepository[AuditEvent, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, AuditEvent)

    async def page(self, query: AuditQuery, *, limit: int) -> Sequence[AuditEvent]:
        """Newest first."""
        statement = select(AuditEvent)
        if not query.all_organizations:
            statement = statement.where(AuditEvent.organization_id == query.organization_id)
        if query.workspace_id is not None:
            statement = statement.where(AuditEvent.workspace_id == query.workspace_id)
        if query.resource_type is not None:
            statement = statement.where(AuditEvent.resource_type == query.resource_type)
        if query.resource_id is not None:
            statement = statement.where(AuditEvent.resource_id == query.resource_id)
        if query.actor_user_id is not None:
            statement = statement.where(AuditEvent.actor_user_id == query.actor_user_id)
        if query.since is not None:
            statement = statement.where(AuditEvent.occurred_at >= query.since)
        if query.until is not None:
            statement = statement.where(AuditEvent.occurred_at < query.until)
        if query.before_id is not None:
            statement = statement.where(AuditEvent.id < query.before_id)
        result = await self.db.execute(statement.order_by(AuditEvent.id.desc()).limit(limit))
        return result.scalars().all()

    async def delete_before(self, cutoff: datetime, *, batch: int) -> int:
        """One batch, so a long backlog never holds one long transaction."""
        if dialect_name(self.db) == "sqlite":
            await self.db.execute(delete(AuditEvent).where(false()))
        ids = select(AuditEvent.id).where(AuditEvent.occurred_at < cutoff).order_by(AuditEvent.id).limit(batch)
        if dialect_name(self.db) == "postgresql":
            ids = ids.with_for_update(skip_locked=True)
        doomed = list((await self.db.execute(ids)).scalars())
        if doomed:
            await self.db.execute(delete(AuditEvent).where(AuditEvent.id.in_(doomed)))
        return len(doomed)
