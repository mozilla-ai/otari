from typing import Any, Never

from sqlalchemy import select

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import VectorStoreLeftover
from gateway.repositories.base_repository import BaseRepository


class VectorStoreLeftoverRepository(BaseRepository[VectorStoreLeftover, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, VectorStoreLeftover)

    async def add(self, **values: Any) -> None:
        self.db.add(VectorStoreLeftover(**values))
        await self.db.flush()

    async def store_was_deleted(self, store_id: str) -> bool:
        result = await self.db.execute(
            select(VectorStoreLeftover.id)
            .where(VectorStoreLeftover.vector_store_id == store_id, VectorStoreLeftover.file_id.is_(None))
            .limit(1)
        )
        return result.scalar_one_or_none() is not None
