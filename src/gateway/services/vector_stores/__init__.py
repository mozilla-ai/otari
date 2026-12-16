"""The vector-stores domain: vector stores in OpenAI's shapes, whose chunks live in a database the tenant runs."""

from gateway.services.vector_stores._database import (
    AnyVectorDatabases,
    ResolvedDatabase,
    VectorDatabaseOpener,
    close_database_clients,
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
    "AnyVectorDatabases",
    "PageRequest",
    "ReadableFiles",
    "ResolvedDatabase",
    "StoreCaller",
    "VectorDatabaseOpener",
    "VectorStoreService",
    "WorkspaceChecks",
    "adopt_operator_database_name",
    "close_database_clients",
]
