"""The vector-stores domain: vector stores in OpenAI's shapes, whose chunks live in a database the tenant runs."""

from gateway.services.vector_stores._database import AnyVectorDatabases, ResolvedDatabase, VectorDatabaseOpener
from gateway.services.vector_stores._ingestion import (
    Embedder,
    EmbeddingInputTooLongError,
    IngestedFiles,
    IngestionRefusedError,
    IngestionRetryableError,
    VectorStoreIngestion,
)
from gateway.services.vector_stores._search import (
    EmbeddedQuery,
    QueryEmbedder,
    QueryEmbeddingUsage,
    SearchOptions,
    ServedFiles,
    StoreSearchHit,
    StoreSearchResult,
    VectorStoreSearch,
)
from gateway.services.vector_stores._service import (
    PageRequest,
    ReadableFiles,
    StoreCaller,
    VectorStoreService,
    WorkspaceChecks,
)

__all__ = [
    "AnyVectorDatabases",
    "EmbeddedQuery",
    "Embedder",
    "EmbeddingInputTooLongError",
    "IngestedFiles",
    "IngestionRefusedError",
    "IngestionRetryableError",
    "PageRequest",
    "QueryEmbedder",
    "QueryEmbeddingUsage",
    "ReadableFiles",
    "ResolvedDatabase",
    "SearchOptions",
    "ServedFiles",
    "StoreCaller",
    "StoreSearchHit",
    "StoreSearchResult",
    "VectorDatabaseOpener",
    "VectorStoreIngestion",
    "VectorStoreSearch",
    "VectorStoreService",
    "WorkspaceChecks",
]
