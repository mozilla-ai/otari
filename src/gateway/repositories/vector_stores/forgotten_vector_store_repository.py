"""Data access for the records a forgotten vector store leaves behind."""

import uuid
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Never

from sqlalchemy import select

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import ForgottenVectorStore
from gateway.repositories.base_repository import BaseRepository
from gateway.repositories.vector_stores.vector_store_repository import PageCut, ordering, past


class ForgottenVectorStoreRepository(BaseRepository[ForgottenVectorStore, Never, Never]):
    """Repository for ``forgotten_vector_stores`` rows. They are written once and never changed."""

    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, ForgottenVectorStore)

    async def add(self, **values: Any) -> ForgottenVectorStore:
        """Stage the record."""
        row = ForgottenVectorStore(**values)
        self.db.add(row)
        await self.db.flush()
        await self.db.refresh(row)
        return row

    async def cursor_of(
        self, record_id: uuid.UUID, workspace_id: uuid.UUID | None
    ) -> tuple[datetime, uuid.UUID] | None:
        """The ``(forgotten_at, id)`` a page cursor names, or None when it names no record in scope."""
        query = select(ForgottenVectorStore.forgotten_at, ForgottenVectorStore.id).where(
            ForgottenVectorStore.id == record_id
        )
        if workspace_id is not None:
            query = query.where(ForgottenVectorStore.workspace_id == workspace_id)
        row = (await self.db.execute(query)).one_or_none()
        return None if row is None else (row[0], row[1])

    async def page(self, workspace_id: uuid.UUID | None, cut: PageCut) -> Sequence[ForgottenVectorStore]:
        """One page of records, of one workspace or of every one, ``limit + 1`` at most."""
        query = select(ForgottenVectorStore)
        if workspace_id is not None:
            query = query.where(ForgottenVectorStore.workspace_id == workspace_id)
        columns = (ForgottenVectorStore.forgotten_at, ForgottenVectorStore.id)
        if cut.after is not None:
            query = query.where(past(*columns, cut.after, ascending=cut.ascending))
        if cut.before is not None:
            query = query.where(past(*columns, cut.before, ascending=not cut.ascending))
        query = query.order_by(*ordering(*columns, ascending=cut.fetch_ascending))
        result = await self.db.execute(query.limit(cut.limit + 1))
        return result.scalars().all()
