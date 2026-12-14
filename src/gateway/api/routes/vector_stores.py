"""Vector stores in OpenAI's shapes, and each workspace's vector database connection.

Thin over ``services/vector_stores``. Two routers:

- ``router`` serves OpenAI's ``/vector_stores`` paths, so a stock OpenAI client
  works against them. They take an API key only: a store belongs to the key's
  workspace, every lookup is confined to it, and the files a key attaches are the
  ones the Files API serves it. The master key names no workspace and no owner,
  so it is refused rather than guessed at.
- ``connection_router`` serves Otari's own
  ``/workspaces/{workspace_id}/vector-database``, for a session or the master key,
  where any member reads the connection and the workspace's owners and admins
  change it. The database's key is never returned.

Chunk text and vectors live in the tenant's database. Attaching a file queues
it for the ingestion worker; searching reads the chunks back from that database
and hands their text to the caller without keeping it.
"""

import uuid
from dataclasses import replace
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query, Request, Response, status

from gateway.api.deps import (
    BudgetServiceDep,
    CallingKey,
    CurrentIdentity,
    PortSessionDep,
    get_config,
    get_log_writer,
    verify_master_key,
)
from gateway.api.deps.vector_stores import VectorStoreSearchDep, VectorStoreServiceDep
from gateway.api.key_scopes import key_scope, may_read_files
from gateway.api.routes._vector_store_search import PassthroughQueryEmbedder
from gateway.core.config import GatewayConfig
from gateway.exceptions.vector_stores_exceptions import VectorStoresDisabledError
from gateway.models.api_keys import APIKey
from gateway.schemas.vector_stores import (
    VectorDatabaseConnectionPublic,
    VectorDatabaseConnectionUpdate,
    VectorDatabaseConnectionWrite,
    VectorStoreCreateRequest,
    VectorStoreDeleted,
    VectorStoreFileCreateRequest,
    VectorStoreFileDeleted,
    VectorStoreFileList,
    VectorStoreFileObject,
    VectorStoreFileUpdateRequest,
    VectorStoreList,
    VectorStoreObject,
    VectorStoreSearchContent,
    VectorStoreSearchRequest,
    VectorStoreSearchResult,
    VectorStoreSearchResultsPage,
    VectorStoreUpdateRequest,
)
from gateway.services.inference import client_country
from gateway.services.log_writer import LogWriter
from gateway.services.vector_stores import PageRequest, SearchOptions, StoreCaller
from gateway.types.key_scope import KeyScope


async def _require_files_enabled(config: Annotated[GatewayConfig, Depends(get_config)]) -> None:
    """Refuse every verb where the deployment serves no files, before the caller is authenticated."""
    if not config.files_api_enabled:
        raise VectorStoresDisabledError


router = APIRouter(prefix="/vector_stores", tags=["vector-stores"], dependencies=[Depends(_require_files_enabled)])

connection_router = APIRouter(
    prefix="/workspaces/{workspace_id}/vector-database",
    tags=["vector-stores"],
    dependencies=[Depends(verify_master_key)],
)

_READ = key_scope(KeyScope.VECTOR_STORES_READ)
_WRITE = key_scope(KeyScope.VECTOR_STORES_WRITE)

Limit = Annotated[int, Query(ge=1, le=PageRequest.MAX_LIMIT, description="How many to return, 1 to 100.")]
Order = Annotated[Literal["asc", "desc"], Query(description="Sort by created_at.")]
Cursor = Annotated[str | None, Query(description="An id from a previous page.")]


def _caller(api_key: APIKey) -> StoreCaller:
    """The key's workspace, and the user whose files it may attach: the key's own.

    A key with no user owns no file, so the empty owner matches none and an attach answers 404.
    """
    return StoreCaller(
        workspace_id=api_key.workspace_id,
        user_id=api_key.user_id or "",
        may_read_files=may_read_files(api_key),
        api_key_id=api_key.id,
        may_run_inference=KeyScope.INFERENCE_RUN in api_key.scopes,
    )


def _attaching_caller(api_key: APIKey, request: Request, config: GatewayConfig) -> StoreCaller:
    """The caller, with the request's country: the files it attaches are embedded later, checked against it."""
    client = request.client
    country = client_country(
        request.headers,
        client.host if client is not None else None,
        header=config.client_country_header,
        database=config.client_country_database,
    )
    return replace(_caller(api_key), client_country=country)


@router.post("", openapi_extra=_WRITE)
async def create_vector_store(
    api_key: CallingKey,
    service: VectorStoreServiceDep,
    body: VectorStoreCreateRequest,
    request: Request,
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> VectorStoreObject:
    """Create a vector store in the key's workspace, pinned to an embedding model.

    The model is ``embedding_model``, else the default of the workspace's vector database connection, else the
    deployment's. When its dimension is known the store's collection is created in the database at once.
    ``file_ids`` are attached as ``POST /vector_stores/{id}/files`` would.
    """
    return await service.create_store(_attaching_caller(api_key, request, config), body)


@router.get("", openapi_extra=_READ)
async def list_vector_stores(
    api_key: CallingKey,
    service: VectorStoreServiceDep,
    limit: Limit = PageRequest.DEFAULT_LIMIT,
    order: Order = "desc",
    after: Cursor = None,
    before: Cursor = None,
) -> VectorStoreList:
    """List the key's workspace's vector stores."""
    return await service.list_stores(
        _caller(api_key), PageRequest(limit=limit, order=order, after=after, before=before)
    )


@router.get("/{vector_store_id}", openapi_extra=_READ)
async def get_vector_store(
    api_key: CallingKey, service: VectorStoreServiceDep, vector_store_id: str
) -> VectorStoreObject:
    """Retrieve a vector store."""
    return await service.get_store(_caller(api_key), vector_store_id)


@router.post("/{vector_store_id}", openapi_extra=_WRITE)
async def modify_vector_store(
    api_key: CallingKey, service: VectorStoreServiceDep, vector_store_id: str, body: VectorStoreUpdateRequest
) -> VectorStoreObject:
    """Change a vector store's name, metadata or expiry. Its embedding model cannot be changed (400)."""
    return await service.update_store(_caller(api_key), vector_store_id, body)


@router.delete(
    "/{vector_store_id}",
    openapi_extra=_WRITE,
    responses={502: {"description": "The vector database could not be reached; nothing was deleted."}},
)
async def delete_vector_store(
    api_key: CallingKey, service: VectorStoreServiceDep, vector_store_id: str
) -> VectorStoreDeleted:
    """Delete a vector store: its collection in the vector database first, then Otari's records of it.

    If the database cannot be reached the answer is 502 and the store is kept, so the delete can be retried.
    The files themselves stay in the Files API.
    """
    return await service.delete_store(_caller(api_key), vector_store_id)


@router.post(
    "/{vector_store_id}/search",
    openapi_extra=_READ,
    responses={
        400: {"description": "An option or filter Otari does not serve, or a query it refuses."},
        403: {"description": "The key lacks files:read or inference:run, or the embeddings call was refused."},
        404: {"description": "No such vector store in the key's workspace."},
        409: {
            "description": (
                "The store's collection or the query's vector cannot serve this search (dimension or keyword index)."
            )
        },
        502: {
            "description": (
                "The vector database is no longer configured, refused the request, could not be reached or has lost "
                "the collection; or the embedding model returned no vector."
            )
        },
        504: {"description": "The vector database part of the search ran past its deadline."},
    },
)
async def search_vector_store(
    api_key: CallingKey,
    search: VectorStoreSearchDep,
    vector_store_id: str,
    body: VectorStoreSearchRequest,
    raw_request: Request,
    response: Response,
    db: PortSessionDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
    log_writer: Annotated[LogWriter, Depends(get_log_writer)],
    budgets: BudgetServiceDep,
) -> VectorStoreSearchResultsPage:
    """Search a vector store for the chunks most relevant to ``query``. One result per matching chunk, best first.

    The key needs ``files:read`` and ``inference:run`` as well (403 otherwise): results carry the files' text,
    and the query is embedded with the store's embedding model and billed as the key's own embeddings call,
    under the same budgets and model rules. Any key of the workspace that may search reads the text of every
    file attached to the store, whoever attached it, as long as the Files API still serves the file (a deleted or
    expired file is not searched). Hybrid search runs
    where the database supports it, vector search otherwise; ``search_mode`` says which ran. Filters support
    ``eq`` and ``in``, joined by ``and`` and ``or``; other operators answer 400. Only chunks of completed files
    are returned. ``rewrite_query: true``, a query longer than 8000 characters and a list of more than one query
    answer 400. Every ``ranker`` means the database's own order: Otari does not re-rank.
    """
    options = body.ranking_options
    result = await search.search(
        _caller(api_key),
        vector_store_id,
        body.query,
        SearchOptions(
            max_num_results=body.max_num_results,
            filters=body.filters,
            score_threshold=0.0 if options is None else options.score_threshold,
            ranker="auto" if options is None else options.ranker,
            rewrite_query=body.rewrite_query,
            mode=body.search_mode,
        ),
        PassthroughQueryEmbedder(
            raw_request=raw_request,
            response=response,
            api_key=api_key,
            db=db,
            config=config,
            log_writer=log_writer,
            budgets=budgets,
        ),
    )
    return VectorStoreSearchResultsPage(
        search_query=[body.query] if isinstance(body.query, str) else list(body.query),
        data=[
            VectorStoreSearchResult(
                file_id=hit.file_id,
                filename=hit.filename,
                score=hit.score,
                attributes=hit.attributes,
                content=[VectorStoreSearchContent(text=hit.text)],
            )
            for hit in result.hits
        ],
        search_mode=result.mode,
    )


@router.post("/{vector_store_id}/files", openapi_extra=_WRITE)
async def create_vector_store_file(
    api_key: CallingKey,
    service: VectorStoreServiceDep,
    vector_store_id: str,
    body: VectorStoreFileCreateRequest,
    request: Request,
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> VectorStoreFileObject:
    """Attach a file to a vector store. The file must be one the Files API serves this key, and the key must
    hold ``files:read`` and ``inference:run`` (403 otherwise), since the file is embedded on its behalf.

    The file is queued for ingestion and answered as ``in_progress``. Attaching again a file whose ingestion
    failed on something that may pass, with no ``chunking_strategy`` or ``attributes``, resumes it after the
    chunks already embedded.
    """
    return await service.attach_file(_attaching_caller(api_key, request, config), vector_store_id, body)


@router.get("/{vector_store_id}/files", openapi_extra=_READ)
async def list_vector_store_files(
    api_key: CallingKey,
    service: VectorStoreServiceDep,
    vector_store_id: str,
    limit: Limit = PageRequest.DEFAULT_LIMIT,
    order: Order = "desc",
    after: Cursor = None,
    before: Cursor = None,
    filter: Annotated[
        Literal["in_progress", "completed", "failed", "cancelled"] | None,
        Query(description="Only files at this status."),
    ] = None,
) -> VectorStoreFileList:
    """List the files attached to a vector store."""
    return await service.list_files(
        _caller(api_key),
        vector_store_id,
        PageRequest(limit=limit, order=order, after=after, before=before),
        status=filter,
    )


@router.get("/{vector_store_id}/files/{file_id}", openapi_extra=_READ)
async def get_vector_store_file(
    api_key: CallingKey, service: VectorStoreServiceDep, vector_store_id: str, file_id: str
) -> VectorStoreFileObject:
    """Retrieve a file attached to a vector store."""
    return await service.get_file(_caller(api_key), vector_store_id, file_id)


@router.post("/{vector_store_id}/files/{file_id}", openapi_extra=_WRITE)
async def update_vector_store_file(
    api_key: CallingKey,
    service: VectorStoreServiceDep,
    vector_store_id: str,
    file_id: str,
    request: VectorStoreFileUpdateRequest,
) -> VectorStoreFileObject:
    """Replace the attributes of a file attached to a vector store."""
    return await service.update_file(_caller(api_key), vector_store_id, file_id, request)


@router.delete(
    "/{vector_store_id}/files/{file_id}",
    openapi_extra=_WRITE,
    responses={502: {"description": "The vector database could not be reached; nothing was removed."}},
)
async def delete_vector_store_file(
    api_key: CallingKey, service: VectorStoreServiceDep, vector_store_id: str, file_id: str
) -> VectorStoreFileDeleted:
    """Remove a file from a vector store: its chunks in the vector database first, then Otari's records of them.

    If the database cannot be reached the answer is 502 and the file stays attached, so the removal can be
    retried. The file itself stays in the Files API.
    """
    return await service.remove_file(_caller(api_key), vector_store_id, file_id)


@connection_router.get("")
async def get_vector_database_connection(
    service: VectorStoreServiceDep, current_identity: CurrentIdentity, workspace_id: uuid.UUID
) -> VectorDatabaseConnectionPublic:
    """The workspace's vector database connection, without its key. Any member of the workspace may read it."""
    return await service.get_connection(user=current_identity, workspace_id=workspace_id)


@connection_router.put("")
async def put_vector_database_connection(
    service: VectorStoreServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
    body: VectorDatabaseConnectionWrite,
) -> VectorDatabaseConnectionPublic:
    """Connect the workspace's vector database, or replace the connection. Workspace owners and admins only.

    ``api_base`` must reach public addresses only. A connection that vector stores use cannot move to another
    database; only its key and defaults can change.
    """
    return await service.put_connection(user=current_identity, workspace_id=workspace_id, request=body)


@connection_router.patch("")
async def update_vector_database_connection(
    service: VectorStoreServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
    body: VectorDatabaseConnectionUpdate,
) -> VectorDatabaseConnectionPublic:
    """Change the fields sent. Workspace owners and admins only.

    A new ``api_base`` on a connection that holds a key needs that key in the same request.
    """
    return await service.update_connection(user=current_identity, workspace_id=workspace_id, request=body)


@connection_router.delete("", status_code=status.HTTP_204_NO_CONTENT)
async def delete_vector_database_connection(
    service: VectorStoreServiceDep, current_identity: CurrentIdentity, workspace_id: uuid.UUID
) -> None:
    """Remove the workspace's connection. Refused (409) while vector stores use it. Workspace owners and admins only."""
    await service.delete_connection(user=current_identity, workspace_id=workspace_id)


@connection_router.post("/test")
async def test_vector_database_connection(
    service: VectorStoreServiceDep, current_identity: CurrentIdentity, workspace_id: uuid.UUID
) -> VectorDatabaseConnectionPublic:
    """Ask the database what it can do and record the answer. Workspace owners and admins only.

    An unreachable database is a failed test, not an error: ``last_probe.ok`` is false and ``last_probe.error``
    names the kind of failure.
    """
    return await service.test_connection(user=current_identity, workspace_id=workspace_id)
