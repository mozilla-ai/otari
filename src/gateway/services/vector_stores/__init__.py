"""The vector-stores domain: vector stores in OpenAI's shapes, whose chunks live in a database the tenant runs."""

from gateway.services.vector_stores._creators import VectorStoreCreators
from gateway.services.vector_stores._database import (
    AnyVectorDatabases,
    ResolvedDatabase,
    VectorDatabaseOpener,
    close_database_clients,
)
from gateway.services.vector_stores._ingestion import (
    ActingKey,
    Embedder,
    EmbeddingInputTooLongError,
    EmbeddingTargetMovedError,
    IngestedFiles,
    IngestionRefusedError,
    IngestionRetryableError,
    VectorStoreIngestion,
)
from gateway.services.vector_stores._service import (
    PageRequest,
    ReadableFiles,
    StoreCaller,
    VectorStoreService,
    WorkspaceChecks,
    adopt_operator_database_name,
)

__all__ = [
    "VectorStoreCreators",
    "ActingKey",
    "AnyVectorDatabases",
    "Embedder",
    "EmbeddingInputTooLongError",
    "EmbeddingTargetMovedError",
    "IngestedFiles",
    "IngestionRefusedError",
    "IngestionRetryableError",
    "PageRequest",
    "ReadableFiles",
    "ResolvedDatabase",
    "StoreCaller",
    "VectorDatabaseOpener",
    "VectorStoreIngestion",
    "VectorStoreService",
    "WorkspaceChecks",
    "adopt_operator_database_name",
    "close_database_clients",
]
