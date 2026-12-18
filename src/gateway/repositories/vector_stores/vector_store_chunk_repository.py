import uuid
from collections.abc import Iterable, Sequence
from typing import Never

from sqlalchemy import delete, select

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import VectorStoreChunk
from gateway.repositories.base_repository import BaseRepository

# Well under SQLite's 32,766 bound parameters, so a batch of 2,048 chunks cut into up to 16 parts
# each is deleted in several statements.
_IDS_PER_STATEMENT = 1000


class VectorStoreChunkRepository(BaseRepository[VectorStoreChunk, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, VectorStoreChunk)

    async def generations_for_file(self, vector_store_id: str, file_id: str) -> list[uuid.UUID]:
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
        """A retried batch records the same ids again, so they are replaced rather than refused as
        duplicates.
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
