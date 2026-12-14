"""Data access for the chunk ids written to a tenant's vector database, per file and index version."""

from collections.abc import Sequence
from typing import Never

from sqlalchemy import delete, select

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

    async def record(
        self, vector_store_id: str, file_id: str, index_version: int, chunk_ids: Sequence[tuple[str, int]]
    ) -> None:
        """Stage the ids of chunks just written, as ``(chunk_id, ordinal)``, replacing any recorded before.

        A retried batch records the same ids again, so they are replaced rather than refused as duplicates.
        """
        if not chunk_ids:
            return
        await self.db.execute(
            delete(VectorStoreChunk)
            .where(
                VectorStoreChunk.vector_store_id == vector_store_id,
                VectorStoreChunk.file_id == file_id,
                VectorStoreChunk.index_version == index_version,
                VectorStoreChunk.chunk_id.in_([chunk_id for chunk_id, _ordinal in chunk_ids]),
            )
            .execution_options(synchronize_session=False)
        )
        self.db.add_all(
            VectorStoreChunk(
                vector_store_id=vector_store_id,
                file_id=file_id,
                index_version=index_version,
                chunk_id=chunk_id,
                ordinal=ordinal,
            )
            for chunk_id, ordinal in chunk_ids
        )
        await self.db.flush()

    async def forget_file(self, vector_store_id: str, file_id: str) -> None:
        """Stage the removal of every chunk id recorded for a file, once its chunks are gone from the database."""
        await self.db.execute(
            delete(VectorStoreChunk)
            .where(VectorStoreChunk.vector_store_id == vector_store_id, VectorStoreChunk.file_id == file_id)
            .execution_options(synchronize_session=False)
        )
