import uuid
from collections.abc import AsyncIterator, Collection, Sequence
from dataclasses import replace
from datetime import datetime
from typing import Protocol

from gateway.core.unit_of_work import UnitOfWork
from gateway.repositories.audit import AuditRepositories
from gateway.types.audit import AuditEntry, AuditPage, AuditQuery

EXPORT_BATCH_SIZE = 1000


class Person(Protocol):
    @property
    def id(self) -> uuid.UUID: ...

    @property
    def email(self) -> str | None: ...


class People(Protocol):
    """Read when listed, so an event shows its actor's current email and none once the account is gone."""

    async def get_by_ids(self, user_ids: Collection[uuid.UUID]) -> Sequence[Person]: ...


class AuditService:
    def __init__(self, uow: UnitOfWork, repositories: AuditRepositories, people: People) -> None:
        self._uow = uow
        self._events = repositories.events
        self._people = people

    async def page(self, query: AuditQuery, *, limit: int) -> AuditPage:
        async with self._uow:
            events = await self._events.page(query, limit=limit + 1)
            actors = {event.actor_user_id for event in events[:limit] if event.actor_user_id is not None}
            emails = {person.id: person.email for person in await self._people.get_by_ids(actors)}
        entries = [
            AuditEntry(event, emails.get(event.actor_user_id) if event.actor_user_id else None)
            for event in events[:limit]
        ]
        return AuditPage(entries=entries, next_cursor=entries[-1].event.id if len(events) > limit else None)

    async def export(self, query: AuditQuery) -> AsyncIterator[Sequence[AuditEntry]]:
        """Every matching event, newest first, a batch at a time."""
        while True:
            page = await self.page(query, limit=EXPORT_BATCH_SIZE)
            if page.entries:
                yield page.entries
            if page.next_cursor is None:
                return
            query = replace(query, before_id=page.next_cursor)

    async def purge(self, *, before: datetime, batch: int) -> int:
        async with self._uow:
            return await self._events.delete_before(before, batch=batch)
