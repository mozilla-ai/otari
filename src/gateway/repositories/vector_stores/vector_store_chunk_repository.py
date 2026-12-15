"""Data access for the chunk ids written to a tenant's vector database, per file and index version."""

import uuid
from collections.abc import Iterable, Sequence
from typing import Never

from sqlalchemy import delete, select

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import VectorStoreChunk
from gateway.repositories.base_repository import BaseRepository

# The most ids one ``IN`` list binds, well under SQLite's 32,766 bound parameters, so a batch of any size the
# settings allow (2,048 chunks, each cut into up to 16 parts) is deleted in several statements rather than refused.
_IDS_PER_STATEMENT = 1000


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

    async def generations_for_file(self, vector_store_id: str, file_id: str) -> list[uuid.UUID]:
        """Every generation that recorded chunk ids for a file."""
        result = await self.db.execute(
            select(VectorStoreChunk.generation)
            .where(
                VectorStoreChunk.vector_store_id == vector_store_id,
                VectorStoreChunk.file_id == file_id,
                VectorStoreChunk.generation.is_not(None),
            )
            .distinct()
        )
        return [generation for generation in result.scalars().all() if generation is not None]

    async def ids_for_generations(
        self, vector_store_id: str, file_id: str, generations: Iterable[uuid.UUID]
    ) -> Sequence[str]:
        """The chunk ids recorded for a file by any of ``generations``."""
        wanted = list(generations)
        if not wanted:
            return []
        result = await self.db.execute(
            select(VectorStoreChunk.chunk_id)
            .where(
                VectorStoreChunk.vector_store_id == vector_store_id,
                VectorStoreChunk.file_id == file_id,
                VectorStoreChunk.generation.in_(wanted),
            )
            .order_by(VectorStoreChunk.index_version, VectorStoreChunk.ordinal)
        )
        return result.scalars().all()

    async def ids_from_ordinal(
        self, vector_store_id: str, file_id: str, generation: uuid.UUID, ordinal: int
    ) -> Sequence[str]:
        """The chunk ids ``generation`` recorded for a file at ``ordinal`` or after it."""
        result = await self.db.execute(
            select(VectorStoreChunk.chunk_id).where(
                VectorStoreChunk.vector_store_id == vector_store_id,
                VectorStoreChunk.file_id == file_id,
                VectorStoreChunk.generation == generation,
                VectorStoreChunk.ordinal >= ordinal,
            )
        )
        return result.scalars().all()

    async def forget(self, vector_store_id: str, file_id: str, chunk_ids: Sequence[str]) -> None:
        """Stage the removal of these recorded chunk ids of a file, once their chunks are gone."""
        for start in range(0, len(chunk_ids), _IDS_PER_STATEMENT):
            await self.db.execute(
                delete(VectorStoreChunk)
                .where(
                    VectorStoreChunk.vector_store_id == vector_store_id,
                    VectorStoreChunk.file_id == file_id,
                    VectorStoreChunk.chunk_id.in_(chunk_ids[start : start + _IDS_PER_STATEMENT]),
                )
                .execution_options(synchronize_session=False)
            )

    async def record(
        self,
        vector_store_id: str,
        file_id: str,
        index_version: int,
        generation: uuid.UUID,
        chunk_ids: Sequence[tuple[str, int]],
    ) -> None:
        """Stage the ids of chunks about to be written, as ``(chunk_id, ordinal)``, replacing any recorded before.

        A retried batch records the same ids again, so they are replaced rather than refused as duplicates.
        """
        if not chunk_ids:
            return
        ids = [chunk_id for chunk_id, _ordinal in chunk_ids]
        for start in range(0, len(ids), _IDS_PER_STATEMENT):
            await self.db.execute(
                delete(VectorStoreChunk)
                .where(
                    VectorStoreChunk.vector_store_id == vector_store_id,
                    VectorStoreChunk.file_id == file_id,
                    VectorStoreChunk.index_version == index_version,
                    VectorStoreChunk.chunk_id.in_(ids[start : start + _IDS_PER_STATEMENT]),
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
                generation=generation,
            )
            for chunk_id, ordinal in dict(chunk_ids).items()
        )
        await self.db.flush()

    async def forget_generations(self, vector_store_id: str, file_id: str, generations: Iterable[uuid.UUID]) -> None:
        """Stage the removal of the chunk ids ``generations`` recorded for a file, once those chunks are gone."""
        wanted = list(generations)
        if not wanted:
            return
        await self.db.execute(
            delete(VectorStoreChunk)
            .where(
                VectorStoreChunk.vector_store_id == vector_store_id,
                VectorStoreChunk.file_id == file_id,
                VectorStoreChunk.generation.in_(wanted),
            )
            .execution_options(synchronize_session=False)
        )
