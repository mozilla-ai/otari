"""How a request reaches the vector store service, and which opener reaches the tenant's database."""

from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps._base import UnitOfWorkDep, get_config
from gateway.api.deps.organizations import WorkspaceAccessDep
from gateway.core.config import GatewayConfig
from gateway.core.database import get_db
from gateway.repositories.files import FileRepositories
from gateway.repositories.vector_stores import VectorStoreRepositories
from gateway.services.files import FileService, LiveFiles
from gateway.services.vector_stores import (
    AnyVectorDatabases,
    VectorDatabaseOpener,
    VectorStoreSearch,
    VectorStoreService,
)


def get_vector_database_opener() -> VectorDatabaseOpener:
    """The opener that reaches a tenant's vector database. A test overrides this dependency with a fake."""
    return AnyVectorDatabases()


async def _optional_files(
    request: Request,
    config: Annotated[GatewayConfig, Depends(get_config)],
    db: Annotated[AsyncSession, Depends(get_db)],
    uow: UnitOfWorkDep,
) -> FileService | None:
    # Imported here because the package root imports this module.
    from gateway.api.deps import get_optional_file_service  # noqa: PLC0415

    return await get_optional_file_service(request, config, db, uow)


def get_vector_store_service(
    uow: UnitOfWorkDep,
    workspaces: WorkspaceAccessDep,
    files: Annotated[FileService | None, Depends(_optional_files)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    databases: Annotated[VectorDatabaseOpener, Depends(get_vector_database_opener)],
) -> VectorStoreService:
    """Build the request's vector store service on the request's Unit of Work."""
    return VectorStoreService(
        uow,
        VectorStoreRepositories.on(uow),
        workspaces=workspaces,
        files=files,
        config=config,
        databases=databases,
    )


VectorStoreServiceDep = Annotated[VectorStoreService, Depends(get_vector_store_service)]


def get_vector_store_search(
    uow: UnitOfWorkDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
    databases: Annotated[VectorDatabaseOpener, Depends(get_vector_database_opener)],
) -> VectorStoreSearch:
    """Build the request's vector store search on the request's Unit of Work."""
    return VectorStoreSearch(
        uow,
        VectorStoreRepositories.on(uow),
        config=config,
        databases=databases,
        files=LiveFiles(FileRepositories.on(uow)),
    )


VectorStoreSearchDep = Annotated[VectorStoreSearch, Depends(get_vector_store_search)]
