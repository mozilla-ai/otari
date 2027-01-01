import os
import socket
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.applications import Starlette

from gateway.api.deps._base import UnitOfWorkDep, get_config
from gateway.api.deps.api_keys import ApiKeyServiceDep
from gateway.api.deps.organizations import WorkspaceAccessDep
from gateway.api.deps.ports import BillingPortDep
from gateway.core.config import GatewayConfig
from gateway.core.database import get_db
from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work
from gateway.models.api_keys import APIKey
from gateway.repositories.api_keys import detached_copy
from gateway.repositories.files import FileRepositories
from gateway.repositories.vector_stores import VectorStoreRepositories
from gateway.repositories.vector_stores.vector_database_connection_repository import (
    VectorDatabaseConnectionRepository,
)
from gateway.repositories.vector_stores.vector_store_leftover_repository import VectorStoreLeftoverRepository
from gateway.services.files import FileBackends, FileRemovalListener, FileService, LiveFiles
from gateway.services.tools import VectorStoreFileSearch
from gateway.services.vector_stores import (
    AnyVectorDatabases,
    Embedder,
    IngestedFiles,
    QueryEmbedder,
    ReindexSlots,
    StoreCaller,
    VectorDatabaseOpener,
    VectorStoreCreators,
    VectorStoreFileRemovals,
    VectorStoreReindexes,
    VectorStoreReindexing,
    VectorStoreSearch,
    VectorStoreService,
    WorkspaceReindexes,
)


def get_vector_database_opener() -> VectorDatabaseOpener:
    return AnyVectorDatabases()


async def _optional_files(
    request: Request,
    config: Annotated[GatewayConfig, Depends(get_config)],
    db: Annotated[AsyncSession, Depends(get_db)],
    uow: UnitOfWorkDep,
    billing: BillingPortDep,
) -> FileService | None:
    # Imported here because the package root imports this module.
    from gateway.api.deps import get_optional_file_service  # noqa: PLC0415

    return await get_optional_file_service(request, config, db, uow, billing)


def vector_database_secrets(uow: UnitOfWork) -> VectorDatabaseConnectionRepository:
    return VectorStoreRepositories.on(uow).connections


def kept_database_secrets(uow: UnitOfWork) -> VectorStoreLeftoverRepository:
    return VectorStoreRepositories.on(uow).leftovers


def file_removal_listener(uow: UnitOfWork, config: GatewayConfig) -> FileRemovalListener:
    """What removes a file's chunks from every vector store it is attached to once the file stops being served."""
    return VectorStoreFileRemovals(VectorStoreRepositories.on(uow), config)


def created_vector_stores(uow: UnitOfWork) -> VectorStoreCreators:
    """What clears a deleted account from the vector stores it created and the files it attached."""
    return VectorStoreCreators(VectorStoreRepositories.on(uow))


def get_vector_store_service(
    uow: UnitOfWorkDep,
    workspaces: WorkspaceAccessDep,
    files: Annotated[FileService | None, Depends(_optional_files)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    databases: Annotated[VectorDatabaseOpener, Depends(get_vector_database_opener)],
) -> VectorStoreService:
    return VectorStoreService(
        uow,
        VectorStoreRepositories.on(uow),
        workspaces=workspaces,
        files=files,
        config=config,
        databases=databases,
    )


VectorStoreServiceDep = Annotated[VectorStoreService, Depends(get_vector_store_service)]


def key_kept(api_key: APIKey) -> APIKey:
    """A copy that outlives a rollback of the request's session."""
    return detached_copy(api_key, allowed_models=api_key.allowed_models)


def key_outside_budgets(api_key: APIKey) -> APIKey:
    """A copy to price a call with that no budget refuses. It must never pay for one."""
    copy = key_kept(api_key)
    copy.exclude_from_budget = True
    return copy


def get_vector_store_reindexes(
    uow: UnitOfWorkDep, keys: ApiKeyServiceDep, config: Annotated[GatewayConfig, Depends(get_config)]
) -> VectorStoreReindexes:
    return VectorStoreReindexes(uow, VectorStoreRepositories.on(uow), keys=keys, config=config)


VectorStoreReindexesDep = Annotated[VectorStoreReindexes, Depends(get_vector_store_reindexes)]


def get_workspace_reindexes(uow: UnitOfWorkDep, keys: ApiKeyServiceDep) -> WorkspaceReindexes:
    return WorkspaceReindexes(uow, VectorStoreRepositories.on(uow), keys=keys)


WorkspaceReindexesDep = Annotated[WorkspaceReindexes, Depends(get_workspace_reindexes)]


def _app_file_backends(app: Starlette) -> FileBackends | None:
    storage = getattr(app.state, "file_store", None)
    provider_files = getattr(app.state, "provider_files", None)
    if storage is None or provider_files is None:
        return None
    return FileBackends(storage=storage, provider_files=provider_files)


def _worker_name() -> str:
    return f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"


def build_vector_store_ingestion(
    app: Starlette,
    config: GatewayConfig,
    embedder: Embedder,
    *,
    databases: VectorDatabaseOpener | None = None,
    worker: str | None = None,
    clock: Callable[[], datetime] | None = None,
    slots: ReindexSlots | None = None,
) -> VectorStoreReindexing:
    """``slots`` is shared by the workers of one process."""
    # Imported here because the package root imports this module.
    from gateway.api.deps import build_file_service  # noqa: PLC0415

    @asynccontextmanager
    async def files() -> AsyncIterator[IngestedFiles | None]:
        backends = _app_file_backends(app)
        if backends is None:
            yield None
            return
        async with create_unit_of_work() as uow:
            yield build_file_service(uow, backends, config)

    return VectorStoreReindexing(
        units=create_unit_of_work,
        files=files,
        embedder=embedder,
        databases=databases or AnyVectorDatabases(),
        config=config,
        worker=worker or _worker_name(),
        slots=slots,
        **({"clock": clock} if clock is not None else {}),
    )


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


def build_file_search(
    uow: UnitOfWork,
    config: GatewayConfig,
    databases: VectorDatabaseOpener,
    embedder: QueryEmbedder,
    caller: StoreCaller,
) -> VectorStoreFileSearch:
    """Build one file search tool call's store search on ``uow``, embedding through ``embedder`` as ``caller``."""
    return VectorStoreFileSearch(
        get_vector_store_search(uow, config, databases),
        embedder,
        caller,
        deadline=config.file_search_call_timeout,
    )
