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

import asyncio
from functools import partial
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException, status
from pydantic import TypeAdapter, ValidationError

from gateway.api.deps import PortSessionDep, build_budget_service, get_unit_of_work
from gateway.api.deps.vector_stores import get_vector_store_search
from gateway.api.key_scopes import may_read_files
from gateway.api.routes._passthrough import run_passthrough
from gateway.api.routes.embeddings import (
    call_embedding_provider,
    embedding_estimate,
    refuse_non_embedding,
)
from gateway.core.database import create_session
from gateway.core.error_codes import BUDGET_EXCEEDED, error_code_of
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
from gateway.models.usage import FILE_SEARCH_EMBEDDING_ENDPOINT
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
# A store the call's deadline ran out before it reached.
TIMEOUT_TAG = "timeout"
_EMBEDDING_REFUSALS = {
    status.HTTP_402_PAYMENT_REQUIRED: "embedding_budget_exceeded",
    status.HTTP_429_TOO_MANY_REQUESTS: "embedding_rate_limited",
}


def _failure_tag(exc: Exception) -> str:
    for cls, tag in _FAILURE_TAGS:
        if isinstance(exc, cls):
            return tag
    if isinstance(exc, HTTPException):
        if error_code_of(exc.headers) == BUDGET_EXCEEDED:
            return "embedding_budget_exceeded"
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
    """Embeds a file search call's query as the calling key's own embeddings request, on the call's session.

    One embedder serves one call, and embeds its query once per embedding model: stores that
    share a model share the one embedding and its one charge. A refusal is kept too, so a
    store after it is refused alike rather than asked and charged again.
    """

    def __init__(
        self,
        *,
        raw_request: Request,
        api_key: APIKey,
        db: PortSessionDep,
        config: GatewayConfig,
        log_writer: LogWriter,
        budgets: BudgetService,
        user: str | None,
        request_id: str | None,
    ) -> None:
        self._raw_request = raw_request
        self._api_key = api_key
        self._user = user
        self._request_id = request_id
        self._db = db
        self._config = config
        self._log_writer = log_writer
        self._budgets = budgets
        self._answers: dict[tuple[str, str], EmbeddedQuery | Exception] = {}

    async def embed_query(self, model: str, text: str) -> EmbeddedQuery:
        key = (model, text)
        if key not in self._answers:
            try:
                self._answers[key] = await self._embed(model, text)
            except Exception as exc:
                self._answers[key] = exc
                raise
        answer = self._answers[key]
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def _embed(self, model: str, text: str) -> EmbeddedQuery:
        inputs = [text]
        outcome = await run_passthrough(
            endpoint=FILE_SEARCH_EMBEDDING_ENDPOINT,
            raw_request=self._raw_request,
            response=None,
            auth_result=(self._api_key, False),
            db=self._db,
            config=self._config,
            log_writer=self._log_writer,
            model=model,
            user=self._user,
            budgets=self._budgets,
            call_provider=partial(call_embedding_provider, selector=model, inputs=inputs),
            refuse_model=partial(refuse_non_embedding, model),
            estimate=embedding_estimate(inputs),
            enforce_require_pricing=True,
            billing=EMBEDDINGS_BILLING,
            within_request=self._request_id,
        )
        data = sorted(outcome.result.data, key=lambda item: item.index)
        usage = outcome.result.usage
        # An answer with no vector was still billed; the search refuses an empty vector as embedding_failed.
        return EmbeddedQuery(
            vector=list(data[0].embedding) if data else [],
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

    async def owned(self, store_ids: Sequence[str]) -> frozenset[str]:
        # A deployment that serves no files holds no vector stores, so every id is someone else's.
        if not self._source.config.files_api_enabled:
            return frozenset()
        return await self._source.stores.owned_store_ids(self._caller, store_ids)

    async def admit(self, store_ids: Sequence[str], options: FileSearchOptions) -> None:
        if not self._source.config.files_api_enabled:
            # As the vector store routes refuse every call where files are off.
            raise VectorStoresDisabledError
        try:
            VectorStoreSearch.check_options(_search_options(options))
        except VectorStoreSearchRefusedError as exc:
            raise FileSearchDeclarationError(str(exc)) from None
        owned = await self._source.stores.owned_store_ids(self._caller, store_ids)
        for store_id in store_ids:
            if store_id not in owned:
                raise FileSearchStoreNotFoundError(store_id)

    async def search(self, store_ids: Sequence[str], query: str, options: FileSearchOptions) -> list[FileSearchResult]:
        source = self._source
        search_options = _search_options(options)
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
                    user=source.user,
                    request_id=source.request_id,
                )
                results: list[FileSearchResult] = []
                try:
                    # One after another, on the one session, so stores sharing a model share its embedding.
                    async with asyncio.timeout(source.config.file_search_call_timeout):
                        for store_id in store_ids:
                            results.append(  # noqa: PERF401 - each store is awaited in turn, under the deadline
                                await self._search_one(search, embedder, store_id, query, search_options)
                            )
                except TimeoutError:
                    searched = {result.store_id for result in results}
                    results += [
                        FileSearchResult(hits=[], store_id=store_id, failure_tag=TIMEOUT_TAG)
                        for store_id in store_ids
                        if store_id not in searched
                    ]
        except Exception as exc:  # noqa: BLE001 - every failure reaches the model as a tag, never as its text
            raise FileSearchFailedError(_failure_tag(exc)) from None
        return results

    async def _search_one(
        self, search: VectorStoreSearch, embedder: _ToolQueryEmbedder, store_id: str, query: str, options: SearchOptions
    ) -> FileSearchResult:
        try:
            result = await search.search(self._caller, store_id, query, options, embedder)
        except Exception as exc:  # noqa: BLE001 - every failure reaches the model as a tag, never as its text
            # An embedding made before the failure was settled and written by the embeddings call itself;
            # VectorStoreSearch.charged_usage(exc) reports that same charge, so nothing more is recorded here.
            return FileSearchResult(hits=[], store_id=store_id, failure_tag=_failure_tag(exc))
        hits = [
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
        return FileSearchResult(hits=hits, store_id=store_id)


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
        user: str | None,
        request_id: str | None,
    ) -> None:
        self.stores = stores
        self.user = user
        self.request_id = request_id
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
    ``tool_choice`` that names file search, alone or in an ``allowed_tools`` list, names the
    gateway's function instead.
    """
    include = fields.get("include")
    if isinstance(include, list) and FILE_SEARCH_RESULTS_INCLUDE in include:
        kept = [item for item in include if item != FILE_SEARCH_RESULTS_INCLUDE]
        if kept:
            fields["include"] = kept
        else:
            fields.pop("include")
    choice = fields.get("tool_choice")
    if _names_file_search(choice):
        fields["tool_choice"] = _GATEWAY_FUNCTION
    elif isinstance(choice, dict) and choice.get("type") == "allowed_tools" and isinstance(choice.get("tools"), list):
        fields["tool_choice"] = {
            **choice,
            "tools": [_GATEWAY_FUNCTION if _names_file_search(tool) else tool for tool in choice["tools"]],
        }
    return fields


_GATEWAY_FUNCTION = {"type": "function", "name": AdmittedFileSearch.TOOL_NAME}


def _names_file_search(entry: object) -> bool:
    return isinstance(entry, dict) and entry.get("type") in ("file_search", AdmittedFileSearch.TOOL_NAME)
