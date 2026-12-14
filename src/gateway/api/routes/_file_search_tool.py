"""The Responses route's file search: the vector stores of the calling key's workspace, searched as that key.

``RouteFileSearch`` is the ``FileSearchSource`` the route hands the pipeline.
Its port looks every declared store up in the key's workspace through the
vector store service, so a store of another workspace answers exactly as one
that does not exist, and searches through ``VectorStoreSearch``.

Each search runs on a session of its own: a streamed response outlives the
request's session. The query is embedded by ``run_passthrough`` as the key's
own embeddings call on the incoming request, as the search route does, so the
key's rate limit, model allowlist, country rules and budgets apply, the
embedding is reserved and settled, and it is written as one usage row under
the embeddings label. No response headers are set: a stream has sent them.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException, status
from pydantic import TypeAdapter, ValidationError

from gateway.api.deps import PortSessionDep, build_budget_service, get_unit_of_work
from gateway.api.deps.vector_stores import get_vector_store_search
from gateway.api.key_scopes import may_read_files
from gateway.api.routes._passthrough import run_passthrough
from gateway.api.routes.embeddings import (
    USAGE_ENDPOINT,
    call_embedding_provider,
    embedding_estimate,
    refuse_non_embedding,
)
from gateway.core.database import create_session
from gateway.exceptions import TenancyError
from gateway.exceptions.tools_exceptions import FileSearchDeclarationError, FileSearchStoreNotFoundError
from gateway.exceptions.vector_stores_exceptions import (
    FileReadingRequiredError,
    InferenceRequiredError,
    NoVectorDatabaseError,
    QueryEmbeddingEmptyError,
    VectorDatabaseTimeoutError,
    VectorDatabaseUnavailableError,
    VectorStoreIndexMismatchError,
    VectorStoreNotFoundError,
    VectorStoresDisabledError,
    VectorStoreSearchRefusedError,
)
from gateway.schemas.vector_stores import SearchFilter
from gateway.services.inference import EMBEDDINGS_BILLING
from gateway.services.tools import AdmittedFileSearch, FileSearchFailedError, FileSearchHit, FileSearchResult
from gateway.services.vector_stores import (
    EmbeddedQuery,
    QueryEmbeddingUsage,
    SearchOptions,
    StoreCaller,
    VectorStoreSearch,
)
from gateway.types.key_scope import KeyScope

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from fastapi import Request

    from gateway.core.config import GatewayConfig
    from gateway.models.api_keys import APIKey
    from gateway.services.budgets import BudgetService
    from gateway.services.log_writer import LogWriter
    from gateway.services.tools import FileSearchOptions
    from gateway.services.vector_stores import VectorDatabaseOpener, VectorStoreService

# The ``include`` value that asks for each file search call's results, which no provider is sent.
FILE_SEARCH_RESULTS_INCLUDE = "file_search_call.results"
_FILTER = TypeAdapter(SearchFilter)

# What the model is told went wrong, by the search's own error. Order matters: a timeout is an unavailable database.
_FAILURE_TAGS: tuple[tuple[type[Exception], str], ...] = (
    (VectorStoreNotFoundError, "store_not_found"),
    (InferenceRequiredError, "inference_not_allowed"),
    (FileReadingRequiredError, "files_read_not_allowed"),
    (QueryEmbeddingEmptyError, "embedding_failed"),
    (NoVectorDatabaseError, "no_vector_database"),
    (VectorStoreSearchRefusedError, "search_refused"),
    (VectorStoreIndexMismatchError, "index_mismatch"),
    (VectorDatabaseTimeoutError, "database_timeout"),
    (VectorDatabaseUnavailableError, "database_unavailable"),
)
_EMBEDDING_REFUSALS = {
    status.HTTP_402_PAYMENT_REQUIRED: "embedding_budget_exceeded",
    status.HTTP_429_TOO_MANY_REQUESTS: "embedding_rate_limited",
}


def _failure_tag(exc: Exception) -> str:
    for cls, tag in _FAILURE_TAGS:
        if isinstance(exc, cls):
            return tag
    if isinstance(exc, HTTPException):
        return _EMBEDDING_REFUSALS.get(exc.status_code, "embedding_refused")
    if isinstance(exc, TenancyError):
        return "embedding_refused"
    return "internal_error"


def _search_filter(filters: Mapping[str, Any] | None) -> SearchFilter | None:
    """The declared filter in the search service's model, or a 400 naming what does not fit it."""
    if filters is None:
        return None
    try:
        return _FILTER.validate_python(dict(filters))
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        raise FileSearchDeclarationError(f"filters.{where}: {first['msg']}") from None


def _search_options(options: FileSearchOptions) -> SearchOptions:
    return SearchOptions(
        max_num_results=options.max_num_results,
        filters=_search_filter(options.filters),
        score_threshold=options.score_threshold,
        ranker=options.ranker,
    )


def _caller(api_key: APIKey) -> StoreCaller:
    return StoreCaller(
        workspace_id=api_key.workspace_id,
        user_id=api_key.user_id or "",
        may_read_files=may_read_files(api_key),
        api_key_id=api_key.id,
        may_run_inference=KeyScope.INFERENCE_RUN in api_key.scopes,
    )


class _ToolQueryEmbedder:
    """Embeds a file search query as the calling key's own embeddings request, on the search's session."""

    def __init__(
        self,
        *,
        raw_request: Request,
        api_key: APIKey,
        db: PortSessionDep,
        config: GatewayConfig,
        log_writer: LogWriter,
        budgets: BudgetService,
    ) -> None:
        self._raw_request = raw_request
        self._api_key = api_key
        self._db = db
        self._config = config
        self._log_writer = log_writer
        self._budgets = budgets

    async def embed_query(self, model: str, text: str) -> EmbeddedQuery:
        inputs = [text]
        outcome = await run_passthrough(
            endpoint=USAGE_ENDPOINT,
            raw_request=self._raw_request,
            response=None,
            auth_result=(self._api_key, False),
            db=self._db,
            config=self._config,
            log_writer=self._log_writer,
            model=model,
            user=None,
            budgets=self._budgets,
            call_provider=partial(call_embedding_provider, selector=model, inputs=inputs),
            refuse_model=partial(refuse_non_embedding, model),
            estimate=embedding_estimate(inputs),
            enforce_require_pricing=True,
            billing=EMBEDDINGS_BILLING,
        )
        data = sorted(outcome.result.data, key=lambda item: item.index)
        usage = outcome.result.usage
        return EmbeddedQuery(
            vector=list(data[0].embedding),
            usage=QueryEmbeddingUsage(
                model=model, prompt_tokens=usage.prompt_tokens if usage is not None else 0, cost_usd=outcome.cost
            ),
        )


class _KeyFileSearch:
    """Searches the stores of one key's workspace, as that key."""

    def __init__(self, api_key: APIKey, source: RouteFileSearch) -> None:
        self._api_key = api_key
        self._caller = _caller(api_key)
        self._source = source

    async def admit(self, store_ids: Sequence[str], options: FileSearchOptions) -> None:
        try:
            VectorStoreSearch.check_options(_search_options(options))
        except VectorStoreSearchRefusedError as exc:
            raise FileSearchDeclarationError(str(exc)) from None
        for store_id in store_ids:
            try:
                await self._source.stores.get_store(self._caller, store_id)
            except (VectorStoreNotFoundError, VectorStoresDisabledError):
                raise FileSearchStoreNotFoundError(store_id) from None

    async def search(self, store_id: str, query: str, options: FileSearchOptions) -> FileSearchResult:
        source = self._source
        try:
            async with create_session() as db:
                search = get_vector_store_search(get_unit_of_work(db), source.config, source.databases)
                embedder = _ToolQueryEmbedder(
                    raw_request=source.raw_request,
                    api_key=self._api_key,
                    db=db,
                    config=source.config,
                    log_writer=source.log_writer,
                    budgets=build_budget_service(db),
                )
                result = await search.search(self._caller, store_id, query, _search_options(options), embedder)
        except Exception as exc:  # noqa: BLE001 - every failure reaches the model as a tag, never as its text
            # An embedding made before the failure was settled and written by the embeddings call itself;
            # VectorStoreSearch.charged_usage(exc) reports that same charge, so nothing more is recorded here.
            raise FileSearchFailedError(_failure_tag(exc)) from None
        return FileSearchResult(
            hits=[
                FileSearchHit(
                    file_id=hit.file_id,
                    filename=hit.filename,
                    score=hit.score,
                    text=hit.text,
                    attributes=hit.attributes,
                    chunk_index=hit.chunk_index,
                )
                for hit in result.hits
            ]
        )


class RouteFileSearch:
    """The file search a Responses request may run, and whether its ``include`` asks for the results."""

    def __init__(
        self,
        *,
        stores: VectorStoreService,
        include: object,
        raw_request: Request,
        config: GatewayConfig,
        log_writer: LogWriter,
        databases: VectorDatabaseOpener,
    ) -> None:
        self.stores = stores
        self.raw_request = raw_request
        self.config = config
        self.log_writer = log_writer
        self.databases = databases
        self._include_results = isinstance(include, list) and FILE_SEARCH_RESULTS_INCLUDE in include

    @property
    def include_results(self) -> bool:
        return self._include_results

    def port_for(self, api_key: APIKey) -> _KeyFileSearch:
        return _KeyFileSearch(api_key, self)


def file_search_request_fields(fields: dict[str, Any]) -> dict[str, Any]:
    """``fields`` as a provider is sent them for a request the gateway runs file search for.

    ``include`` loses ``file_search_call.results``, which only the gateway answers, and a
    ``tool_choice`` that forces file search forces the gateway's function instead.
    """
    include = fields.get("include")
    if isinstance(include, list) and FILE_SEARCH_RESULTS_INCLUDE in include:
        kept = [item for item in include if item != FILE_SEARCH_RESULTS_INCLUDE]
        if kept:
            fields["include"] = kept
        else:
            fields.pop("include")
    choice = fields.get("tool_choice")
    if isinstance(choice, dict) and choice.get("type") in ("file_search", AdmittedFileSearch.TOOL_NAME):
        fields["tool_choice"] = {"type": "function", "name": AdmittedFileSearch.TOOL_NAME}
    return fields
