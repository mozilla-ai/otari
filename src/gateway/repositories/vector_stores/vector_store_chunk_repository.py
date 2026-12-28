import uuid
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Never

from sqlalchemy import delete, select

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import VectorStoreChunk
from gateway.repositories.base_repository import BaseRepository

# Well under SQLite's 32,766 bound parameters, so a batch of 2,048 chunks cut into up to 16 parts
# each is deleted in several statements.
_IDS_PER_STATEMENT = 1000


@dataclass
class WrittenChunks:
    """Chunks of one file in one index, by generation and by id: a database deletes by one or the other."""

    generations: set[uuid.UUID] = field(default_factory=set)
    ids: list[str] = field(default_factory=list)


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

    async def written(
        self,
        vector_store_id: str,
        file_id: str,
        *,
        besides: Collection[uuid.UUID],
        index_version: int | None = None,
        generation: uuid.UUID | None = None,
    ) -> dict[int, WrittenChunks]:
        """The file's recorded chunks, less the generations ``besides``, by the version of the index that holds them."""
        query = select(VectorStoreChunk.index_version, VectorStoreChunk.generation, VectorStoreChunk.chunk_id).where(
            VectorStoreChunk.vector_store_id == vector_store_id,
            VectorStoreChunk.file_id == file_id,
            VectorStoreChunk.generation.is_not(None),
            VectorStoreChunk.generation.not_in(besides),
        )
        if index_version is not None:
            query = query.where(VectorStoreChunk.index_version == index_version)
        if generation is not None:
            query = query.where(VectorStoreChunk.generation == generation)
        written: dict[int, WrittenChunks] = {}
        for version, written_as, chunk_id in await self.db.execute(
            query.order_by(VectorStoreChunk.index_version, VectorStoreChunk.ordinal)
        ):
            chunks = written.setdefault(version, WrittenChunks())
            if written_as is not None:
                chunks.generations.add(written_as)
            chunks.ids.append(chunk_id)
        return written

    async def in_index(
        self, vector_store_id: str, index_version: int, file_ids: Sequence[str]
    ) -> dict[str, WrittenChunks]:
        """Every chunk of these files recorded in one index, by file."""
        written: dict[str, WrittenChunks] = {}
        for start in range(0, len(file_ids), _IDS_PER_STATEMENT):
            result = await self.db.execute(
                select(VectorStoreChunk.file_id, VectorStoreChunk.generation, VectorStoreChunk.chunk_id).where(
                    VectorStoreChunk.vector_store_id == vector_store_id,
                    VectorStoreChunk.index_version == index_version,
                    VectorStoreChunk.file_id.in_(file_ids[start : start + _IDS_PER_STATEMENT]),
                    VectorStoreChunk.generation.is_not(None),
                )
            )
            for file_id, generation, chunk_id in result:
                chunks = written.setdefault(file_id, WrittenChunks())
                if generation is not None:
                    chunks.generations.add(generation)
                chunks.ids.append(chunk_id)
        return written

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

    async def in_order(self, vector_store_id: str, file_id: str, generation: uuid.UUID) -> list[tuple[int, str]]:
        """The ordinal and id of every chunk recorded under the generation. A chunk cut in parts has several ids."""
        result = await self.db.execute(
            select(VectorStoreChunk.ordinal, VectorStoreChunk.chunk_id)
            .where(
                VectorStoreChunk.vector_store_id == vector_store_id,
                VectorStoreChunk.file_id == file_id,
                VectorStoreChunk.generation == generation,
            )
            .order_by(VectorStoreChunk.ordinal, VectorStoreChunk.chunk_id)
        )
        return [(ordinal, chunk_id) for ordinal, chunk_id in result.all()]

    async def forget_index(self, vector_store_id: str, index_version: int) -> None:
        """Forget every chunk recorded in this index, once it is being dropped."""
        await self.db.execute(
            delete(VectorStoreChunk)
            .where(VectorStoreChunk.vector_store_id == vector_store_id, VectorStoreChunk.index_version == index_version)
            .execution_options(synchronize_session=False)
        )

    async def ids_from_ordinal(
        self, vector_store_id: str, file_id: str, generation: uuid.UUID, ordinal: int
    ) -> list[tuple[str, int]]:
        result = await self.db.execute(
            select(VectorStoreChunk.chunk_id, VectorStoreChunk.ordinal).where(
                VectorStoreChunk.vector_store_id == vector_store_id,
                VectorStoreChunk.file_id == file_id,
                VectorStoreChunk.generation == generation,
                VectorStoreChunk.ordinal >= ordinal,
            )
        )
        return [(chunk_id, at) for chunk_id, at in result.all()]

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
