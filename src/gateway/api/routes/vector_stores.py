"""Vector stores in OpenAI's shapes, and each workspace's vector database connection.

Thin over ``services/vector_stores``. Two routers:

- ``router`` serves OpenAI's ``/vector_stores`` paths, so a stock OpenAI client
  works against them. They take an API key only: a store belongs to the key's
  workspace, every lookup is confined to it, a private store is reached only by
  keys of the user who created it, and the files a key attaches are the ones the
  Files API serves it. The master key names no workspace and no owner, so it is
  refused rather than guessed at.
- ``connection_router`` serves Otari's own
  ``/workspaces/{workspace_id}/vector-database``, for a session or the master key,
  where any member reads the connection and the workspace's owners and admins
  change it. The database's key is never returned.
- ``forget_router`` serves ``/workspaces/{workspace_id}/vector-stores``, where the
  workspace's owners and admins list, delete and forget any of its stores,
  private ones included, and read none of their files.

Chunk text and vectors live in the tenant's database. Attaching a file queues
it; the ingestion worker (``_vector_store_ingestion``) embeds it, on the
attaching key's behalf, and marks it ``completed`` or ``failed``.
"""

import uuid
from dataclasses import replace
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query, Request, status

from gateway.api.deps import (
    CallingKey,
    CurrentIdentity,
    get_config,
    require_deployment_operator,
    verify_master_key,
)
from gateway.api.deps.vector_stores import VectorStoreServiceDep
from gateway.api.key_scopes import key_scope, may_read_files
from gateway.core.config import GatewayConfig
from gateway.exceptions.vector_stores_exceptions import VectorStoresDisabledError
from gateway.models.api_keys import APIKey
from gateway.schemas.vector_stores import (
    ForgottenVectorStoreList,
    ForgottenVectorStorePublic,
    ManagedVectorStoreList,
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
    VectorStoreUpdateRequest,
)
from gateway.services.inference import client_country
from gateway.services.vector_stores import PageRequest, StoreCaller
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

# A workspace owner's or admin's view of every store, private ones included, and their ways out: delete, and forget
# for a store whose database is gone for good. Forget is not on the API-key routes: a key that may delete a store may
# not also decide its chunks can be abandoned.
forget_router = APIRouter(
    prefix="/workspaces/{workspace_id}/vector-stores",
    tags=["vector-stores"],
    dependencies=[Depends(verify_master_key)],
)

# Every workspace's records, for the deployment's operator, since a deleted workspace's members can no longer read
# its own.
operator_router = APIRouter(
    prefix="/forgotten-vector-stores",
    tags=["vector-stores"],
    dependencies=[Depends(require_deployment_operator)],
)

_READ = key_scope(KeyScope.VECTOR_STORES_READ)
_WRITE = key_scope(KeyScope.VECTOR_STORES_WRITE)

Limit = Annotated[int, Query(ge=1, le=PageRequest.MAX_LIMIT, description="How many to return, 1 to 100.")]
Order = Annotated[Literal["asc", "desc"], Query(description="Sort by created_at.")]
Cursor = Annotated[str | None, Query(description="An id from a previous page.")]


def _caller(api_key: APIKey) -> StoreCaller:
    """The key's workspace, and its user: whose files it may attach and whose private stores it reaches.

    A key with no user owns no file and no private store: it reaches the workspace's shared stores alone.
    """
    return StoreCaller(
        workspace_id=api_key.workspace_id,
        user_id=api_key.user_id,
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

    The store is private to the key's user unless ``visibility`` is ``workspace``, an Otari addition an OpenAI
    client sends through ``extra_body``. A key with no user can only create a shared store (400 otherwise).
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
    """List the vector stores the key reaches: the workspace's shared ones, and its user's private ones."""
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
    """Change a vector store's name, metadata, expiry or visibility. Its embedding model cannot be changed (400).

    Only the store's creator may change ``visibility``; anyone else may not (403), and nothing is changed. Sending
    the visibility the store already has changes nothing and is accepted from anyone who reaches it. A shared store
    turns private only once every file in it is the creator's own in the Files API (409 otherwise): remove the files
    others attached first.
    """
    return await service.update_store(_caller(api_key), vector_store_id, body)


@router.delete(
    "/{vector_store_id}",
    openapi_extra=_WRITE,
    responses={
        502: {
            "description": "The vector database could not be reached or did not confirm the delete. Otari kept "
            "its records and could not confirm what the database did."
        }
    },
)
async def delete_vector_store(
    api_key: CallingKey, service: VectorStoreServiceDep, vector_store_id: str
) -> VectorStoreDeleted:
    """Delete a vector store: its collection in the vector database first, then Otari's records of it.

    The store is marked as being deleted first, which stops its ingestion, and its collection is dropped at once.
    A write sent before may still create it again; Otari records that it may, but cleans nothing up yet. If the
    database cannot be reached or does not confirm the drop, the answer is 502 and Otari keeps its records of the
    store, still marked: make the same delete request again to finish it. Until then attaching a file answers 409.
    A store with no recorded collection holds no chunks, so it is deleted whether or not its database answers; a
    collection that may be there all the same is dropped if it can be, and logged if not. The files themselves
    stay in the Files API.
    """
    return await service.delete_store(_caller(api_key), vector_store_id)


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
    hold ``vector-stores:write``, ``files:read`` and ``inference:run`` (403 otherwise), since the file is
    embedded on its behalf.

    The file is queued for ingestion and answered as ``in_progress``. Attaching again a file whose ingestion
    failed on something that may pass (a timeout, an outage, a spent budget) resumes it after the chunks
    already embedded, while they are kept (``vector_store_ingestion_kept_chunks_days``). Omit both
    ``chunking_strategy`` and ``attributes`` to resume: a request with either one answers 409. A resume starts
    from the first chunk, so every chunk is embedded, and billed, again, when a write anywhere in the last
    attempt went unconfirmed, when the worker died on the file's last try, or when the file's text, attributes or
    chunking changed since the last chunks were kept.

    Attaching again answers 409 after every other failure: the file itself was refused; the key is gone, revoked,
    expired, short of a scope or now another user's; a country list or the provider refused the call; the model
    refuses the store's dimension or no longer resolves; or the store's collection is missing or does not match. It
    also does once the retention sweep has started deleting the kept chunks. Remove the file and attach it anew. A
    file or store whose removal is under way answers 409 until that removal is finished.

    A store is pinned to the model its embedding model name first reached for a file. Once that model no longer
    resolves on the deployment (its provider instance removed, say), each file fails at its next embedding call,
    Otari tries to delete its chunks, and attaching it again answers 409 like any failure that cannot pass. A file
    that fails this way part way through was already billed for the batches embedded before it.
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
    """Replace the attributes of a file attached to a vector store.

    This changes Otari's record of the file. The file's chunks in the vector database keep the attributes it had
    when they were written: remove the file and attach it again to change those.
    """
    return await service.update_file(_caller(api_key), vector_store_id, file_id, request)


@router.delete(
    "/{vector_store_id}/files/{file_id}",
    openapi_extra=_WRITE,
    responses={
        502: {
            "description": "The vector database could not be reached or did not confirm the removal. Otari kept "
            "its records and could not confirm what the database did."
        }
    },
)
async def delete_vector_store_file(
    api_key: CallingKey, service: VectorStoreServiceDep, vector_store_id: str, file_id: str
) -> VectorStoreFileDeleted:
    """Remove a file from a vector store: its chunks in the vector database first, then Otari's records of them.

    The file is marked as being removed first, which stops its ingestion, and its chunks are deleted at once. A
    write sent before may still land and stay there; Otari records that it may, but cleans nothing up yet.
    If the database cannot be reached or does not confirm the removal, the answer is 502 and Otari keeps the file
    attached, still marked: make the same request again to finish it. Until then attaching it again answers 409.
    The file itself stays in the Files API.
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


@forget_router.get("")
async def list_managed_vector_stores(
    service: VectorStoreServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
    limit: Limit = PageRequest.DEFAULT_LIMIT,
    order: Order = "desc",
    after: Cursor = None,
    before: Cursor = None,
) -> ManagedVectorStoreList:
    """Every vector store of the workspace, private ones included. Workspace owners and admins only.

    Says that each store exists, who created it and how much it holds, so a manager can delete or forget one its
    creator can no longer reach. It serves no file of any store, and a private store's ``name`` is null: managers
    have no route to a private store's contents.
    """
    return await service.list_managed_stores(
        user=current_identity,
        workspace_id=workspace_id,
        page=PageRequest(limit=limit, order=order, after=after, before=before),
    )


@forget_router.delete(
    "/{vector_store_id}",
    responses={
        502: {
            "description": "The vector database could not be reached or did not confirm the delete. Otari kept "
            "its records and could not confirm what the database did."
        }
    },
)
async def delete_managed_vector_store(
    service: VectorStoreServiceDep, current_identity: CurrentIdentity, workspace_id: uuid.UUID, vector_store_id: str
) -> VectorStoreDeleted:
    """Delete any vector store of the workspace, private ones included. Workspace owners and admins only.

    The same delete as ``DELETE /vector_stores/{id}``: the collection in the vector database first, then Otari's
    records, and a 502 that keeps the records when the database does not confirm the drop.
    """
    return await service.delete_managed_store(
        user=current_identity, workspace_id=workspace_id, store_id=vector_store_id
    )


@forget_router.post("/{vector_store_id}/forget")
async def forget_vector_store(
    service: VectorStoreServiceDep, current_identity: CurrentIdentity, workspace_id: uuid.UUID, vector_store_id: str
) -> ForgottenVectorStorePublic:
    """Remove Otari's records of a store without reaching its vector database. Workspace owners and admins only.

    For a store whose database is gone for good, which ``DELETE /vector_stores/{id}`` refuses (502) to delete. The
    store, its files, chunk ids and jobs are removed, so its connection and workspace can be deleted afterward.
    Nothing in the database is deleted: the answer, kept and listed under ``/forgotten``, names the collections
    where chunks may remain and the connection with its address, or, for a store on a former deployment database,
    only the provider. A store on the deployment's database while that is still configured is refused (409).
    """
    return await service.forget_store(user=current_identity, workspace_id=workspace_id, store_id=vector_store_id)


@forget_router.get("/forgotten")
async def list_forgotten_vector_stores(
    service: VectorStoreServiceDep,
    current_identity: CurrentIdentity,
    workspace_id: uuid.UUID,
    limit: Limit = PageRequest.DEFAULT_LIMIT,
    order: Order = "desc",
    after: Cursor = None,
    before: Cursor = None,
) -> ForgottenVectorStoreList:
    """One page of the records forgotten stores left in the workspace. Any member of the workspace may read them.

    Owners and admins read every record; anyone else, those of shared stores and of the private stores they created.

    Once the workspace is deleted its records are read through ``GET /forgotten-vector-stores``, by the operator.
    """
    return await service.list_forgotten(
        user=current_identity,
        workspace_id=workspace_id,
        page=PageRequest(limit=limit, order=order, after=after, before=before),
    )


@operator_router.get("")
async def list_all_forgotten_vector_stores(
    service: VectorStoreServiceDep,
    workspace_id: Annotated[uuid.UUID | None, Query(description="Only this workspace's records.")] = None,
    limit: Limit = PageRequest.DEFAULT_LIMIT,
    order: Order = "desc",
    after: Cursor = None,
    before: Cursor = None,
) -> ForgottenVectorStoreList:
    """One page of every workspace's forgotten-store records, deleted workspaces' included. The operator only.

    For whoever cleans up the databases those stores were on: each record names the collections where chunks may
    remain and the provider. A store on a workspace's own database also names the connection and its address. A
    store on a former deployment database names neither (``connection_id`` and ``api_base`` are null): the operator
    identifies that database from the deployment's own configuration.
    """
    return await service.list_all_forgotten(
        PageRequest(limit=limit, order=order, after=after, before=before), workspace_id=workspace_id
    )
