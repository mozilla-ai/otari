"""Data access for the records a forgotten vector store leaves behind."""

import uuid
from collections.abc import Sequence
from typing import Any, Never

from sqlalchemy import select

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import ForgottenVectorStore
from gateway.repositories.base_repository import BaseRepository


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

    async def for_workspace(self, workspace_id: uuid.UUID) -> Sequence[ForgottenVectorStore]:
        """A workspace's records, newest first."""
        result = await self.db.execute(
            select(ForgottenVectorStore)
            .where(ForgottenVectorStore.workspace_id == workspace_id)
            .order_by(ForgottenVectorStore.forgotten_at.desc(), ForgottenVectorStore.id)
        )
        return result.scalars().all()
