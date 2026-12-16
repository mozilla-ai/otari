"""The vector-stores domain's repositories, as one service receives them."""

from dataclasses import dataclass
from typing import Self

from gateway.core.unit_of_work import UnitOfWork
from gateway.repositories.vector_stores.forgotten_vector_store_repository import ForgottenVectorStoreRepository
from gateway.repositories.vector_stores.vector_database_connection_repository import (
    VectorDatabaseConnectionRepository,
)
from gateway.repositories.vector_stores.vector_store_chunk_repository import VectorStoreChunkRepository
from gateway.repositories.vector_stores.vector_store_file_repository import VectorStoreFileRepository
from gateway.repositories.vector_stores.vector_store_job_repository import VectorStoreJobRepository
from gateway.repositories.vector_stores.vector_store_leftover_repository import VectorStoreLeftoverRepository
from gateway.repositories.vector_stores.vector_store_repository import VectorStoreRepository


@dataclass(frozen=True)
class VectorStoreRepositories:
    """The vector-stores domain's repositories, all on one Unit of Work."""

    connections: VectorDatabaseConnectionRepository
    stores: VectorStoreRepository
    files: VectorStoreFileRepository
    chunks: VectorStoreChunkRepository
    jobs: VectorStoreJobRepository
    forgotten: ForgottenVectorStoreRepository
    leftovers: VectorStoreLeftoverRepository

    @classmethod
    def on(cls, uow: UnitOfWork) -> Self:
        """Build every repository on this Unit of Work."""
        return cls(
            connections=VectorDatabaseConnectionRepository(uow),
            stores=VectorStoreRepository(uow),
            files=VectorStoreFileRepository(uow),
            chunks=VectorStoreChunkRepository(uow),
            jobs=VectorStoreJobRepository(uow),
            forgotten=ForgottenVectorStoreRepository(uow),
            leftovers=VectorStoreLeftoverRepository(uow),
        )
