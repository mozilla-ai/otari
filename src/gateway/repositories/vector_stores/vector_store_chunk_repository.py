"""Data access for the chunk ids written to a tenant's vector database, per file and index version."""

from collections.abc import Sequence
from typing import Never

from sqlalchemy import select

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import VectorStoreChunk
from gateway.repositories.base_repository import BaseRepository


class VectorStoreChunkRepository(BaseRepository[VectorStoreChunk, Never, Never]):
    """Repository for ``vector_store_chunks`` rows. Ingestion writes them; deletion reads them."""

    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, VectorStoreChunk)

    async def ids_for_file(self, vector_store_id: str, file_id: str) -> Sequence[str]:
        """Every chunk id recorded for a file, across index versions, in the order they were written."""
        result = await self.db.execute(
            select(VectorStoreChunk.chunk_id)
            .where(VectorStoreChunk.vector_store_id == vector_store_id, VectorStoreChunk.file_id == file_id)
            .order_by(VectorStoreChunk.index_version, VectorStoreChunk.ordinal)
        )
        return result.scalars().all()
