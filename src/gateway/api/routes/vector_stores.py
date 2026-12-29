"""OpenAI-shaped vector store routes take an API key only and confine every lookup to its workspace,
so the master key is refused. The workspace's owners and admins list, delete and forget any store on
``forget_router``, which serves nothing of a store's files.
"""

import uuid
from dataclasses import replace
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Query, Request, Response, status

from gateway.api.deps import (
    BudgetServiceDep,
    CallingKey,
    CurrentIdentity,
    PortSessionDep,
    UnitOfWorkDep,
    get_config,
    get_log_writer,
    require_deployment_operator,
    verify_master_key,
)
from gateway.api.deps.vector_stores import (
    VectorStoreReindexesDep,
    VectorStoreSearchDep,
    VectorStoreServiceDep,
    WorkspaceReindexesDep,
)
from gateway.api.key_scopes import key_scope, may_read_files
from gateway.api.routes._vector_store_reindex import PassthroughReindexPayments
from gateway.api.routes._vector_store_search import PassthroughQueryEmbedder
from gateway.core.config import GatewayConfig
from gateway.exceptions.vector_stores_exceptions import VectorStoresDisabledError
from gateway.models.api_keys import APIKey
from gateway.schemas.vector_stores import (
    ForgottenVectorStoreList,
    ForgottenVectorStorePublic,
    ManagedVectorStoreList,
    ReindexStatus,
    ReindexTarget,
    StoreStanding,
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
    VectorStoreReindexCreateRequest,
    VectorStoreReindexEstimate,
    VectorStoreReindexFileList,
    VectorStoreReindexList,
    VectorStoreReindexObject,
    VectorStoreReindexResumeRequest,
    VectorStoreSearchContent,
    VectorStoreSearchRequest,
    VectorStoreSearchResult,
    VectorStoreSearchResultsPage,
    VectorStoreUpdateRequest,
    WorkspaceReindexEstimate,
    WorkspaceReindexResume,
    WorkspaceReindexStart,
)
from gateway.services.inference import client_country
from gateway.services.log_writer import LogWriter
from gateway.services.vector_stores import PageRequest, SearchOptions, StoreCaller
from gateway.types.key_scope import KeyScope


async def _require_files_enabled(config: Annotated[GatewayConfig, Depends(get_config)]) -> None:
    if not config.files_api_enabled:
        raise VectorStoresDisabledError


router = APIRouter(prefix="/vector_stores", tags=["vector-stores"], dependencies=[Depends(_require_files_enabled)])

connection_router = APIRouter(
    prefix="/workspaces/{workspace_id}/vector-database",
    tags=["vector-stores"],
    dependencies=[Depends(verify_master_key)],
)

# A key that may delete a store may not also decide its chunks can be abandoned, so this is not on
# the API-key routes.
forget_router = APIRouter(
    prefix="/workspaces/{workspace_id}/vector-stores",
    tags=["vector-stores"],
    dependencies=[Depends(verify_master_key)],
)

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
    """A key with no user owns no file and no private store: it reaches the shared stores alone."""
    return StoreCaller(
        workspace_id=api_key.workspace_id,
        user_id=api_key.user_id,
        may_read_files=may_read_files(api_key),
        api_key_id=api_key.id,
        may_run_inference=KeyScope.INFERENCE_RUN in api_key.scopes,
    )


def _paying_caller(api_key: APIKey, request: Request, config: GatewayConfig) -> StoreCaller:
    client = request.client
    country = client_country(
        request.headers,
        client.host if client is not None else None,
        header=config.client_country_header,
        database=config.client_country_database,
    )
    return replace(_caller(api_key), client_country=country)


def _reindex_payments(
    api_key: CallingKey,
    raw_request: Request,
    response: Response,
    db: PortSessionDep,
    uow: UnitOfWorkDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
    log_writer: Annotated[LogWriter, Depends(get_log_writer)],
    budgets: BudgetServiceDep,
) -> PassthroughReindexPayments:
    return PassthroughReindexPayments(
        raw_request=raw_request,
        response=response,
        api_key=api_key,
        db=db,
        uow=uow,
        config=config,
        log_writer=log_writer,
        budgets=budgets,
    )


ReindexPaymentsDep = Annotated[PassthroughReindexPayments, Depends(_reindex_payments)]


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
    client sends through ``extra_body``.
    The model is ``embedding_model``, else the default of the workspace's vector database connection, else the
    deployment's. When its dimension is known the store's collection is created in the database at once.
    ``file_ids`` are attached as ``POST /vector_stores/{id}/files`` would.
    """
    return await service.create_store(_paying_caller(api_key, request, config), body)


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


# The routes under /reindexes come before those under /{vector_store_id}, which would match them.
@router.post(
    "/reindexes",
    openapi_extra=_WRITE,
    responses={
        400: {"description": "The model does not resolve or makes no embeddings."},
        402: {"description": "The model has no price where one is required, or the balance is too low."},
        403: {
            "description": (
                "The key lacks files:read or inference:run, may not use the model, or a budget does not cover all the "
                "stores left to move. Nothing was started."
            )
        },
        429: {"description": "The key is over its rate limit. Retry-After gives the wait in seconds."},
    },
)
async def create_workspace_reindex(
    api_key: CallingKey,
    reindexes: WorkspaceReindexesDep,
    payments: ReindexPaymentsDep,
    body: VectorStoreReindexCreateRequest,
    request: Request,
    config: Annotated[GatewayConfig, Depends(get_config)],
    limit: Limit = PageRequest.DEFAULT_LIMIT,
) -> WorkspaceReindexStart:
    """Move every vector store the key reaches to another embedding model: the workspace's shared ones, and its user's
    private ones.

    Starts one re-index per store, as ``POST /vector_stores/{id}/reindexes`` does, all paid by this key. The start is
    refused, and nothing begins, when the stores left to move do not fit the dollar and token limits that apply to the
    key together. A store already on the model is left as it is, and so is one already being re-indexed, to this model
    or another.

    Calling again starts only what is left, so it is safe to repeat. With very many stores one call can end before all
    are started: ``store_counts.to_move`` is then above zero, and the same call carries on. ``refusals`` says
    why for each store that could not be started. When a call starts none and gives nothing but ``server_error``, retry
    a few times, then stop. The answer has the first ``limit`` stores, newest first;
    ``POST /vector_stores/reindexes/estimate`` gives the others, with ``after``.
    """
    return await reindexes.start(_paying_caller(api_key, request, config), body, payments, limit=limit)


@router.post(
    "/reindexes/estimate",
    openapi_extra=_READ,
    responses={
        400: {"description": "The model does not resolve or makes no embeddings."},
        403: {"description": "The key may not use the model."},
        404: {"description": "The key reaches no such vector store as after or before names."},
        429: {"description": "The key is over its rate limit. Retry-After gives the wait in seconds."},
    },
)
async def estimate_workspace_reindex(
    api_key: CallingKey,
    reindexes: WorkspaceReindexesDep,
    payments: ReindexPaymentsDep,
    body: ReindexTarget,
    limit: Limit = PageRequest.DEFAULT_LIMIT,
    order: Order = "desc",
    after: Cursor = None,
    before: Cursor = None,
    filter: Annotated[StoreStanding | None, Query(description="Only stores that stand this way.")] = None,
) -> WorkspaceReindexEstimate:
    """What moving every vector store the key reaches to this model would cost and take. Starts nothing and spends
    nothing.

    The totals are of the stores still to move, and ``data`` lists every store a page at a time, each with how it
    stands. Asked again after a start, it says how many stores are on the model, moving, or still to move. The model is
    checked for this key as at a start, budgets and balance aside, unless nothing is left to move and stores are on it
    or moving to it.
    """
    return await reindexes.estimate(
        _caller(api_key),
        body,
        PageRequest(limit=limit, order=order, after=after, before=before),
        payments,
        standing=filter,
    )


@router.post(
    "/reindexes/resume",
    openapi_extra=_WRITE,
    responses={
        402: {"description": "The balance is too low. Nothing was resumed."},
        403: {
            "description": (
                "The key lacks files:read or inference:run, or a budget does not cover all that is left to embed. "
                "Nothing was resumed."
            )
        },
        429: {"description": "The key is over its rate limit. Retry-After gives the wait in seconds."},
    },
)
async def resume_workspace_reindexes(
    api_key: CallingKey,
    reindexes: WorkspaceReindexesDep,
    payments: ReindexPaymentsDep,
    request: Request,
    config: Annotated[GatewayConfig, Depends(get_config)],
    body: VectorStoreReindexResumeRequest | None = None,
) -> WorkspaceReindexResume:
    """Carry on with every paused re-index of the stores the key reaches, whatever model each moves to.

    Each is resumed as ``POST /vector_stores/{id}/reindexes/{reindex_id}/resume`` does, with the same options for all,
    and this key pays from here on. The call is refused, and nothing resumes, when what they still have to embed does
    not fit the dollar and token limits that apply to the key together. A re-index to a model the key may not use, or
    that has no price where one is required, stays paused with the reason in ``data``, and the others go on.

    Calling again resumes only what is paused then, so it is safe to repeat. With very many stores one call can end
    before all are resumed: ``left`` is then above zero, and the same call carries on. Stop when ``left`` is zero or has
    not fallen from one call to the next: some then pause again each time, and may cost each time. List them with
    ``GET /vector_stores/reindexes?filter=paused`` and act on the ``error`` of each, for example by resuming that one
    with ``skip_failed_files``.
    """
    return await reindexes.resume(
        _paying_caller(api_key, request, config), body or VectorStoreReindexResumeRequest(), payments
    )


@router.get("/reindexes", openapi_extra=_READ)
async def list_workspace_reindexes(
    api_key: CallingKey,
    reindexes: VectorStoreReindexesDep,
    limit: Limit = PageRequest.DEFAULT_LIMIT,
    order: Order = "desc",
    after: Cursor = None,
    before: Cursor = None,
    filter: Annotated[ReindexStatus | None, Query(description="Only re-indexes at this status.")] = None,
) -> VectorStoreReindexList:
    """List the re-indexes of every vector store the key reaches, those that ended included.

    ``filter=paused`` lists those that wait for somebody, each with why in ``error``.
    """
    return await reindexes.list_all_runs(
        _caller(api_key), PageRequest(limit=limit, order=order, after=after, before=before), status=filter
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
    """Change a vector store's name, metadata, expiry or visibility. Its embedding model is changed by
    a re-index instead (400 here).

    Only the store's creator may change ``visibility``; anyone else may not (403), and nothing is changed. Sending
    the visibility the store already has changes nothing and is accepted from anyone who reaches it. A shared store
    turns private only once every file in it is the creator's own in the Files API (409 otherwise): remove the files
    others attached first.
    """
    return await service.update_store(_caller(api_key), vector_store_id, body)


@router.delete("/{vector_store_id}", openapi_extra=_WRITE)
async def delete_vector_store(
    api_key: CallingKey, service: VectorStoreServiceDep, vector_store_id: str
) -> VectorStoreDeleted:
    """Delete a vector store. Answers without reaching the vector database.

    Otari's records of the store go at once, which stops its ingestion. A worker then drops its collections in the
    vector database, once more after any write already sent could have landed, and retries a failed drop for a
    day before listing it under the workspace's forgotten stores. The files themselves stay in the Files API.
    """
    return await service.delete_store(_caller(api_key), vector_store_id)


@router.post(
    "/{vector_store_id}/search",
    openapi_extra=_READ,
    responses={
        400: {"description": "An option or filter Otari does not serve, or a query it refuses."},
        403: {"description": "The key lacks files:read or inference:run, or the embeddings call was refused."},
        404: {"description": "The key reaches no such vector store."},
        409: {
            "description": (
                "The store is being deleted, its embedding model no longer resolves, or its collection or the "
                "query's vector cannot serve this search (dimension or keyword index)."
            )
        },
        429: {"description": "The key is over its rate limit. Retry-After gives the wait in seconds."},
        502: {
            "description": (
                "The vector database is no longer configured or has changed, refused the request, could not be "
                "reached or has lost the collection; or the embedding model returned no vector."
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
    and the query is embedded with the model the store is pinned to and billed as the key's own embeddings call,
    under the same budgets and model rules. A key that reaches the store reads the text of every
    file attached to it, whoever attached it, as long as the Files API still serves the file (a deleted or
    expired file is not searched). Hybrid search runs
    where the database supports it, vector search otherwise; ``search_mode`` says which ran. Filters support
    ``eq`` and ``in``, joined by ``and`` and ``or``, on the
    attributes each file has now; other operators answer 400. Only chunks of completed files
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
        incomplete=result.incomplete,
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
    hold ``vector-stores:write``, ``files:read`` and ``inference:run`` (403 otherwise), since the file is
    embedded on its behalf.

    The file is queued for ingestion and answered as ``in_progress``. Attaching again a file whose ingestion
    failed on something that may pass (a timeout, an outage, a spent budget) resumes it after the chunks
    already embedded, while they are kept (``vector_store_ingestion_kept_chunks_days``). Omit both
    ``chunking_strategy`` and ``attributes`` to resume: a request with either one answers 409. A resume starts
    from the first chunk, so every chunk is embedded, and billed, again, when the file's text, attributes or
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
    return await service.attach_file(_paying_caller(api_key, request, config), vector_store_id, body)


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


@router.delete("/{vector_store_id}/files/{file_id}", openapi_extra=_WRITE)
async def delete_vector_store_file(
    api_key: CallingKey, service: VectorStoreServiceDep, vector_store_id: str, file_id: str
) -> VectorStoreFileDeleted:
    """Remove a file from a vector store. Answers without reaching the vector database.

    The attachment goes at once, which stops its ingestion, and the file can be attached again straight away. A
    worker then deletes the chunks it wrote, once more after any write already sent could have landed, and retries
    a failed delete for a day before listing it under the workspace's forgotten stores. A file attached again is
    written under a new generation, which that delete never touches. The file itself stays in the Files API.
    """
    return await service.remove_file(_caller(api_key), vector_store_id, file_id)


_NO_SUCH_REINDEX: dict[int | str, dict[str, Any]] = {
    404: {"description": "The key reaches no such vector store or re-index."}
}
_ESTIMATE_REFUSALS: dict[int | str, dict[str, Any]] = {
    400: {"description": "The store already uses that model, or the model does not resolve or makes no embeddings."},
    403: {"description": "The key may not use the model."},
    404: {"description": "The key reaches no such vector store."},
    409: {"description": "The store is being deleted."},
    429: {"description": "The key is over its rate limit. Retry-After gives the wait in seconds."},
}
_REINDEX_REFUSALS: dict[int | str, dict[str, Any]] = {
    400: {"description": "The store already uses that model, or the model does not resolve or makes no embeddings."},
    402: {"description": "The model has no price where one is required, or the balance is too low."},
    403: {
        "description": (
            "The key lacks files:read or inference:run, may not use the model, or a budget does not cover the whole "
            "re-index."
        )
    },
    404: {"description": "The key reaches no such vector store or re-index."},
    409: {
        "description": (
            "The store is being deleted or re-indexed to another model, or the re-index is not in a state for this."
        )
    },
    429: {"description": "The key is over its rate limit. Retry-After gives the wait in seconds."},
}
_ROLL_BACK_REFUSALS: dict[int | str, dict[str, Any]] = {
    **_REINDEX_REFUSALS,
    400: {"description": "The earlier model does not resolve any more, or makes no embeddings."},
    403: {
        "description": (
            "The key lacks files:read or inference:run, may not use the earlier model, or a budget does not cover the "
            "files added since, or making the earlier index where the store had no file before."
        )
    },
    409: {
        "description": (
            "The re-index has not completed, its old index was deleted or its time is over, the store has changed "
            "index again since or already uses the earlier model, another re-index is under way, or the store is being "
            "deleted."
        )
    },
}


@router.post("/{vector_store_id}/reindexes", openapi_extra=_WRITE, responses=_REINDEX_REFUSALS)
async def create_vector_store_reindex(
    api_key: CallingKey,
    reindexes: VectorStoreReindexesDep,
    payments: ReindexPaymentsDep,
    vector_store_id: str,
    body: VectorStoreReindexCreateRequest,
    request: Request,
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> VectorStoreReindexObject:
    """Move a vector store to another embedding model while it stays searchable.

    Workers embed every file again into a second index, and the store changes to it once all are there. Until then
    searches use the old one, and nothing about the store changes. Any key that may change the store may start this.
    It needs ``files:read`` and ``inference:run`` too (403 otherwise): this key pays for the embedding calls, each
    billed as its own. The start is refused when the whole re-index, at about four bytes per token, does not fit the
    dollar and token limits that apply to the key. A limit on requests is only checked for one more request: the
    re-index makes many, and pauses when they run out.

    A store is re-indexed once at a time. Asking again for the model it is already moving to answers that re-index as
    it is, its ``skip_failed_files`` included; asking for another answers 409. A file that cannot be brought over
    pauses the re-index, unless ``skip_failed_files`` allows for it. The old index is kept for
    ``vector_store_reindex_kept_index_days`` after the change.
    """
    return await reindexes.start(_paying_caller(api_key, request, config), vector_store_id, body, payments)


@router.post("/{vector_store_id}/reindexes/estimate", openapi_extra=_READ, responses=_ESTIMATE_REFUSALS)
async def estimate_vector_store_reindex(
    api_key: CallingKey,
    reindexes: VectorStoreReindexesDep,
    payments: ReindexPaymentsDep,
    vector_store_id: str,
    body: ReindexTarget,
) -> VectorStoreReindexEstimate:
    """What re-indexing a vector store to this model would cost and take. Starts nothing and spends nothing.

    The model is checked for this key as at a start, budgets and balance aside, so the price of a re-index it
    cannot afford is still answered. A model with no known price answers a null cost, where a deployment that requires
    prices would refuse the start (402). For a re-index already under way with this model, answers what is left of it.
    """
    return await reindexes.estimate(_caller(api_key), vector_store_id, body, payments)


@router.get("/{vector_store_id}/reindexes", openapi_extra=_READ, responses=_NO_SUCH_REINDEX)
async def list_vector_store_reindexes(
    api_key: CallingKey,
    reindexes: VectorStoreReindexesDep,
    vector_store_id: str,
    limit: Limit = PageRequest.DEFAULT_LIMIT,
    order: Order = "desc",
    after: Cursor = None,
    before: Cursor = None,
) -> VectorStoreReindexList:
    """List a vector store's re-indexes, those that ended included."""
    return await reindexes.list_runs(
        _caller(api_key), vector_store_id, PageRequest(limit=limit, order=order, after=after, before=before)
    )


@router.get("/{vector_store_id}/reindexes/{reindex_id}", openapi_extra=_READ, responses=_NO_SUCH_REINDEX)
async def get_vector_store_reindex(
    api_key: CallingKey, reindexes: VectorStoreReindexesDep, vector_store_id: str, reindex_id: str
) -> VectorStoreReindexObject:
    """Retrieve a re-index: how far it is, and why it is paused or failed."""
    return await reindexes.get(_caller(api_key), vector_store_id, reindex_id)


@router.get("/{vector_store_id}/reindexes/{reindex_id}/files", openapi_extra=_READ, responses=_NO_SUCH_REINDEX)
async def list_vector_store_reindex_files(
    api_key: CallingKey,
    reindexes: VectorStoreReindexesDep,
    vector_store_id: str,
    reindex_id: str,
    limit: Limit = PageRequest.DEFAULT_LIMIT,
    order: Order = "desc",
    after: Cursor = None,
    before: Cursor = None,
    filter: Annotated[
        Literal["in_progress", "completed", "failed", "cancelled"] | None,
        Query(description="Only files at this status in the re-index."),
    ] = None,
) -> VectorStoreReindexFileList:
    """List the files of a re-index with how each fared, and for a failed one why.

    ``filter=failed`` lists what a resume decides on: ``skipped`` tells the files already left out from the others.
    """
    return await reindexes.list_files(
        _caller(api_key),
        vector_store_id,
        reindex_id,
        PageRequest(limit=limit, order=order, after=after, before=before),
        status=filter,
    )


@router.post("/{vector_store_id}/reindexes/{reindex_id}/resume", openapi_extra=_WRITE, responses=_REINDEX_REFUSALS)
async def resume_vector_store_reindex(
    api_key: CallingKey,
    reindexes: VectorStoreReindexesDep,
    payments: ReindexPaymentsDep,
    vector_store_id: str,
    reindex_id: str,
    request: Request,
    config: Annotated[GatewayConfig, Depends(get_config)],
    body: VectorStoreReindexResumeRequest | None = None,
) -> VectorStoreReindexObject:
    """Carry on with a paused re-index. Files already brought over are not embedded again.

    This key pays from here on, whoever started the re-index, and is checked as at the start, for the files still
    left; with nothing left to embed, its budgets are not. Files that failed are tried again, or left out with
    ``skip_failed_files``: the store then changes without them, and each shows as failed in it until it is attached
    again. Files skipped by an earlier resume stay skipped, unless ``retry_skipped_files`` brings them back.
    """
    return await reindexes.resume(
        _paying_caller(api_key, request, config),
        vector_store_id,
        reindex_id,
        body or VectorStoreReindexResumeRequest(),
        payments,
    )


@router.post(
    "/{vector_store_id}/reindexes/{reindex_id}/cancel",
    openapi_extra=_WRITE,
    responses={
        **_NO_SUCH_REINDEX,
        409: {"description": "The re-index has completed or failed, or the store is being deleted."},
    },
)
async def cancel_vector_store_reindex(
    api_key: CallingKey, reindexes: VectorStoreReindexesDep, vector_store_id: str, reindex_id: str
) -> VectorStoreReindexObject:
    """Stop a re-index. The store keeps the model and index it has, and a worker deletes the unfinished one.

    One that was taking the store back leaves the index it was going back to, for as long as that is kept, with the
    files added to it so far. What was embedded stays billed. Cancelling twice changes nothing.
    """
    return await reindexes.cancel(_caller(api_key), vector_store_id, reindex_id)


@router.post("/{vector_store_id}/reindexes/{reindex_id}/roll_back", openapi_extra=_WRITE, responses=_ROLL_BACK_REFUSALS)
async def roll_back_vector_store_reindex(
    api_key: CallingKey,
    reindexes: VectorStoreReindexesDep,
    payments: ReindexPaymentsDep,
    vector_store_id: str,
    reindex_id: str,
    request: Request,
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> VectorStoreReindexObject:
    """Take the store back to the model and index it had before a completed re-index, while that index is kept.

    Answers a new re-index whose ``rolls_back`` is this one, to follow, resume or cancel as any other. Files added
    since are embedded with the earlier model first, paid by the calling key; with none, the store changes at a
    worker's next step. Files the re-index had left out are searchable again without being ingested again. The index
    the store leaves is kept as long as the other was, so this can be rolled back too. Asking twice answers the same
    re-index.
    """
    return await reindexes.roll_back(_paying_caller(api_key, request, config), vector_store_id, reindex_id, payments)


@router.post(
    "/{vector_store_id}/reindexes/{reindex_id}/delete_old_index",
    openapi_extra=_WRITE,
    responses={
        **_NO_SUCH_REINDEX,
        409: {
            "description": (
                "The re-index has not completed, the store went back to its old index, another re-index of it is under "
                "way, or the store is being deleted."
            )
        },
    },
)
async def delete_vector_store_reindex_old_index(
    api_key: CallingKey, reindexes: VectorStoreReindexesDep, vector_store_id: str, reindex_id: str
) -> VectorStoreReindexObject:
    """Delete the index a completed re-index left, before its time. Answers without reaching the vector database.

    A worker then drops the collection. A file still to be brought over from the old index, such as one that finished
    ingesting while the store changed, fails in the store and can be attached again. While the store is re-indexed
    again, the old index can still be needed, and this answers 409. Asking twice changes nothing.
    """
    return await reindexes.delete_old_index(_caller(api_key), vector_store_id, reindex_id)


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
    database; only its key, its CA certificate and defaults can change. The password in a PostgreSQL ``api_base`` is
    taken out of it and kept as ``api_key`` is.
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


@forget_router.delete("/{vector_store_id}")
async def delete_managed_vector_store(
    service: VectorStoreServiceDep, current_identity: CurrentIdentity, workspace_id: uuid.UUID, vector_store_id: str
) -> VectorStoreDeleted:
    """Delete any vector store of the workspace, private ones included. Workspace owners and admins only.

    The same delete as ``DELETE /vector_stores/{id}``: Otari's records go at once, and a worker drops the
    collections afterwards.
    """
    return await service.delete_managed_store(
        user=current_identity, workspace_id=workspace_id, store_id=vector_store_id
    )


@forget_router.post("/{vector_store_id}/forget")
async def forget_vector_store(
    service: VectorStoreServiceDep, current_identity: CurrentIdentity, workspace_id: uuid.UUID, vector_store_id: str
) -> ForgottenVectorStorePublic:
    """Remove Otari's records of a store without reaching its vector database. Workspace owners and admins only.

    For a store whose database is gone for good, without the day a delete spends retrying it. The store, its
    files, chunk ids and jobs are removed.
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
