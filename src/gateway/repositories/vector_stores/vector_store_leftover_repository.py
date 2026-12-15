"""Data access for what a finished removal may have left in a tenant's vector database."""

from typing import Any, Never

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import VectorStoreLeftover
from gateway.repositories.base_repository import BaseRepository


class VectorStoreLeftoverRepository(BaseRepository[VectorStoreLeftover, Never, Never]):
    """Repository for ``vector_store_leftovers`` rows. Written once by a removal; nothing reads them yet."""

    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, VectorStoreLeftover)

    async def add(self, **values: Any) -> None:
        """Stage the record."""
        self.db.add(VectorStoreLeftover(**values))
        await self.db.flush()
