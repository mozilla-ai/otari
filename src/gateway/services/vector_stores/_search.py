"""Searching a vector store: embed the query with the store's model, ask the tenant's database, keep what Otari served.

One call, ``VectorStoreSearch.search``, takes a caller, a store, a query, the
options and an embedder, and returns typed hits plus the embedding usage the
query cost, so the search route and a model's file search tool share it. The
embedder decides how that usage is charged; this module only reports it.

A hit counts only when the job that wrote it (the chunk's ``ingestion_id``)
is one of this store's ingestion jobs that succeeded, for a file still attached
and completed on the store's current index, and still served by the Files API
(neither deleted nor expired). A file whose ingestion failed part
way can leave chunks in the tenant's database that look like good ones, so this
is checked against Otari's records after the database answers, asking the
database for more than the caller wants so the count still fills when some are
dropped, up to ``MAX_FETCH``.

Neither the query nor any chunk's text is logged, recorded or kept: the text
passes from the tenant's database to the caller.
"""

import asyncio
import time
import uuid
from collections.abc import AsyncIterator, Collection, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal, Protocol

from opentelemetry import trace

import any_vector
from any_vector import (
    AnyVector,
    AnyVectorError,
    Capability,
    CapabilityNotSupportedError,
    DimensionMismatchError,
    Filter,
    Hit,
    KeywordIndexError,
    ProviderTimeoutError,
)
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.shared_exceptions import SecretBoxUnavailableTenancyError
from gateway.exceptions.vector_stores_exceptions import (
    FileReadingRequiredError,
    InferenceRequiredError,
    NoVectorDatabaseError,
    QueryEmbeddingEmptyError,
    VectorDatabaseTimeoutError,
    VectorDatabaseUnavailableError,
    VectorStoreIndexMismatchError,
    VectorStoreNotFoundError,
    VectorStoreSearchRefusedError,
)
from gateway.log_config import logger
from gateway.metrics import REGISTRY, Counter, Histogram
from gateway.repositories.vector_stores import VectorStoreRepositories
from gateway.schemas.vector_stores import SearchFilter
from gateway.services.vector_stores._database import (
    ResolvedDatabase,
    VectorDatabaseOpener,
    failure_reason,
    failure_tag,
    operator_database,
    tenant_database,
)
from gateway.services.vector_stores._filters import translate_filter
from gateway.services.vector_stores._service import StoreCaller

# The chunk metadata keys ingestion writes, which search reads back.
_FILE_ID_KEY = "file_id"
_INGESTION_ID_KEY = "ingestion_id"
_FILENAME_KEY = "filename"
_CHUNK_INDEX_KEY = "chunk_index"

# The most chunks one search asks the database for, and how many times the caller's count each round asks.
MAX_FETCH = 200
_FETCH_FACTORS = (2, 8)

# Refusals of the collection's shape. A distance-only mismatch, which a later any-vector names on its own, is one.
_SHAPE_ERRORS: tuple[type[Exception], ...] = tuple(
    cls for cls in (DimensionMismatchError, getattr(any_vector, "DistanceMismatchError", None)) if isinstance(cls, type)
)

# The rankers OpenAI names. Otari does not re-rank, so each means the same: the database's own order.
_RANKERS = frozenset({"auto", "none", "default-2024-11-15"})
# The longest query searched, in characters. About 2,000 tokens of English, inside the 8,191 tokens OpenAI's
# embedding models take, so a model should rarely refuse one; short enough that the keyword half of a hybrid
# search stays a query rather than a document.
MAX_QUERY_CHARS = 8000
# How long closing the database client may take once the search is over, deadline or not.
_CLOSE_SECONDS = 5.0
# How many of a store's completed files one look at the Files API checks, when asking whether any is still served.
_LIVE_CHECK_PAGE = 500

SearchMode = Literal["hybrid", "vector"]

tracer = trace.get_tracer(__name__)

SEARCHES = Counter(
    "gateway_vector_store_searches",
    "Vector store searches, by outcome (served, empty, refused, failed) and the search that ran (hybrid, vector, none)",
    ["outcome", "mode"],
    registry=REGISTRY,
)
SEARCH_SECONDS = Histogram(
    "gateway_vector_store_search_database_seconds",
    "Time the tenant's vector database took to answer one search's search calls, every over-fetch round included",
    ["mode"],
    registry=REGISTRY,
)


@dataclass(frozen=True)
class QueryEmbeddingUsage:
    """What embedding the query cost: the model, its prompt tokens, and the cost where it was priced."""

    model: str
    prompt_tokens: int
    cost_usd: Decimal | None


@dataclass(frozen=True)
class EmbeddedQuery:
    vector: list[float]
    usage: QueryEmbeddingUsage


class QueryEmbedder(Protocol):
    """Embeds a query with a store's model, as the caller is charged for it."""

    async def embed_query(self, model: str, text: str) -> EmbeddedQuery: ...


class ServedFiles(Protocol):
    """The files domain's answer to which files it still serves; ``gateway.services.files.LiveFiles`` is one.

    Called inside an open block of the search's Unit of Work.
    """

    async def live_among(self, file_ids: Collection[str]) -> set[str]: ...


@dataclass(frozen=True)
class SearchOptions:
    """How to search, in OpenAI's terms, plus ``mode``: ``auto`` picks hybrid where it can, else vector."""

    max_num_results: int = 10
    filters: SearchFilter | None = None
    score_threshold: float = 0.0
    ranker: str = "auto"
    rewrite_query: bool = False
    mode: Literal["auto", "hybrid", "vector"] = "auto"


@dataclass(frozen=True)
class StoreSearchHit:
    """One chunk that matched. ``attributes`` are the file's as Otari records them now."""

    file_id: str
    filename: str
    score: float
    attributes: dict[str, Any] | None
    text: str
    chunk_index: int | None


@dataclass(frozen=True)
class StoreSearchResult:
    """The hits, best first; which search ran (None where nothing was searched); and what the query cost.

    ``fetched`` is how many chunks the database returned in the last round and
    ``dropped`` how many of those Otari did not serve.
    """

    hits: list[StoreSearchHit]
    mode: SearchMode | None
    usage: QueryEmbeddingUsage | None
    fetched: int = 0
    dropped: int = 0


@dataclass(frozen=True)
class _Target:
    store_id: str
    collection: str
    index_version: int
    embedding_model: str
    embedding_dimension: int | None
    database: ResolvedDatabase


def query_text(query: str | Sequence[str]) -> str:
    """The one query string to search for: a string, or a list holding exactly one.

    Raises:
        VectorStoreSearchRefusedError: an empty query, one longer than ``MAX_QUERY_CHARS``, or a list of more than one.
    """
    if isinstance(query, str):
        text = query
    elif not query:
        raise VectorStoreSearchRefusedError("query must hold one string; the list is empty")
    elif len(query) == 1:
        text = query[0]
    else:
        raise VectorStoreSearchRefusedError("query takes one string; a list of several queries is not supported")
    if not text.strip():
        raise VectorStoreSearchRefusedError("query must not be blank")
    if len(text) > MAX_QUERY_CHARS:
        raise VectorStoreSearchRefusedError(f"query is at most {MAX_QUERY_CHARS} characters")
    return text


def _fetch_limits(wanted: int) -> list[int]:
    limits: list[int] = []
    for factor in (*_FETCH_FACTORS, None):
        limit = MAX_FETCH if factor is None else min(wanted * factor, MAX_FETCH)
        if not limits or limit > limits[-1]:
            limits.append(limit)
    return limits


def _score(hit: Hit) -> float:
    """The hit's score in OpenAI's range: higher is better, between 0 and 1."""
    return min(max(hit.score, 0.0), 1.0)


def _check_options(options: SearchOptions) -> None:
    if options.rewrite_query:
        raise VectorStoreSearchRefusedError("rewrite_query is not supported; send false or leave it out")
    if options.ranker not in _RANKERS:
        raise VectorStoreSearchRefusedError(
            f"ranking_options.ranker {options.ranker!r} is not supported; send auto, none or default-2024-11-15"
        )
    if options.mode == "hybrid" and options.score_threshold > 0:
        raise VectorStoreSearchRefusedError(
            "ranking_options.score_threshold cannot apply to hybrid search, whose scores are a rank fusion and not "
            "a similarity; use search_mode vector or auto"
        )


class _CallRefusedError(AnyVectorError):
    """any-vector refused a search call's arguments before sending it."""


class _Deadline:
    """One time budget for the database part of a search, spent across the stretches that call the database."""

    def __init__(self, seconds: float) -> None:
        self._left = seconds

    @asynccontextmanager
    async def running(self) -> AsyncIterator[None]:
        """Run the block within what is left of the budget, raising ``TimeoutError`` when it runs out."""
        started = time.monotonic()
        try:
            async with asyncio.timeout(max(self._left, 0.0)):
                yield
        finally:
            self._left -= time.monotonic() - started


async def _close(client: AnyVector) -> None:
    """Close the client within ``_CLOSE_SECONDS``, whatever the search's own outcome; a failure is only logged."""
    try:
        async with asyncio.timeout(_CLOSE_SECONDS):
            await client.aclose()
    except Exception as exc:  # noqa: BLE001 - closing must not replace the search's answer
        logger.warning("Closing a vector database client failed: %s", type(exc).__name__)


SearchFailure = VectorDatabaseUnavailableError | VectorStoreIndexMismatchError | VectorStoreSearchRefusedError


def _outcome(span: trace.Span, outcome: str, mode: SearchMode | None) -> None:
    span.set_attribute("vector_store.outcome", outcome)
    SEARCHES.labels(outcome=outcome, mode=mode or "none").inc()


def _failed(
    span: trace.Span,
    exc: AnyVectorError | ValueError | TimeoutError,
    *,
    mode: SearchMode | None,
    usage: QueryEmbeddingUsage | None,
) -> SearchFailure:
    """Record a database failure and return its HTTP answer, carrying what the query's embedding was charged."""
    if isinstance(exc, TimeoutError):
        answer: SearchFailure = VectorDatabaseTimeoutError()
        tag = "deadline"
    else:
        answer = _database_failure(exc)
        tag = failure_tag(exc)
    answer.charged = usage
    outcome = "refused" if isinstance(answer, VectorStoreSearchRefusedError) else "failed"
    logger.warning("A vector store search failed: %s", tag)
    span.set_attribute("vector_store.error", tag)
    span.set_status(trace.StatusCode.ERROR, outcome)
    _outcome(span, outcome, mode)
    return answer


def _mismatched(span: trace.Span, mode: SearchMode, usage: QueryEmbeddingUsage) -> VectorStoreIndexMismatchError:
    """The answer for a query vector whose length is not the store's dimension, carrying its charge."""
    answer = VectorStoreIndexMismatchError("the embedding model gave a vector of another dimension than the store's")
    answer.charged = usage
    span.set_attribute("vector_store.error", "dimension")
    span.set_status(trace.StatusCode.ERROR, "failed")
    _outcome(span, "failed", mode)
    return answer


def _database_failure(exc: AnyVectorError | ValueError) -> SearchFailure:
    """The HTTP answer for a database failure during a search, naming only the kind of failure."""
    if isinstance(exc, _CallRefusedError):
        return VectorDatabaseUnavailableError("the database call was refused as malformed")
    if isinstance(exc, ProviderTimeoutError):
        return VectorDatabaseTimeoutError()
    if isinstance(exc, _SHAPE_ERRORS):
        return VectorStoreIndexMismatchError(
            "its vectors have another dimension or distance than the store's embedding model gives"
        )
    if isinstance(exc, KeywordIndexError):
        return VectorStoreIndexMismatchError(f"its keyword index cannot serve hybrid search ({exc.tag})")
    if isinstance(exc, CapabilityNotSupportedError):
        return VectorStoreSearchRefusedError("the vector database cannot run hybrid search; use search_mode vector")
    return VectorDatabaseUnavailableError(failure_reason(exc))


class VectorStoreSearch:
    """Searches a vector store, built with the domain's repositories on a Unit of Work and the database opener."""

    @staticmethod
    def check_options(options: SearchOptions) -> None:
        """Refuse options a search would refuse, the filter's size caps included, with no I/O and no charge.

        Raises:
            VectorStoreSearchRefusedError: an option or the filter cannot be served.
        """
        _check_options(options)
        if options.filters is not None:
            translate_filter(options.filters)

    @staticmethod
    def charged_usage(exc: BaseException) -> QueryEmbeddingUsage | None:
        """What a failed search had already been charged for embedding its query, or None when nothing was embedded."""
        charged = getattr(exc, "charged", None)
        return charged if isinstance(charged, QueryEmbeddingUsage) else None

    def __init__(
        self,
        uow: UnitOfWork,
        repositories: VectorStoreRepositories,
        *,
        config: GatewayConfig,
        databases: VectorDatabaseOpener,
        files: ServedFiles,
    ) -> None:
        self._uow = uow
        self._repos = repositories
        self._config = config
        self._databases = databases
        self._files = files

    async def search(
        self,
        caller: StoreCaller,
        store_id: str,
        query: str | Sequence[str],
        options: SearchOptions,
        embedder: QueryEmbedder,
    ) -> StoreSearchResult:
        """Search one store of the caller's workspace.

        Everything that can be refused is refused before the query is embedded,
        so a refused search costs nothing. A store with no collection yet, or no
        completed file the Files API still serves, answers empty without embedding. Once the query is
        embedded, the result carries its usage on every path, an empty one
        included, and a database failure raised after it carries the usage as
        ``charged`` (read it with ``VectorStoreSearch.charged_usage``).

        Raises:
            FileReadingRequiredError: the caller may not read files, whose text search returns (403).
            InferenceRequiredError: the caller may not run inference, which embedding the query is (403).
            QueryEmbeddingEmptyError: the embedding model returned no vector (502).
            VectorStoreSearchRefusedError: an option or filter Otari does not serve (400).
            VectorStoreNotFoundError: no such store in the caller's workspace (404).
            VectorStoreIndexMismatchError: the collection or the query's vector cannot serve this search (409).
            VectorDatabaseUnavailableError: the database is not configured, refused, could not be reached or has
                lost the collection (502).
            VectorDatabaseTimeoutError: the database part ran past ``vector_store_search_timeout_sec`` (504).
        """
        text = query_text(query)
        _check_options(options)
        search_filter = None if options.filters is None else translate_filter(options.filters)
        if not caller.may_read_files:
            raise FileReadingRequiredError("Searching a vector store, which returns its files' text,")
        if not caller.may_run_inference:
            raise InferenceRequiredError("Searching a vector store")
        async with self._uow:
            target, searchable = await self._target(caller, store_id)
        if target is None or not searchable:
            SEARCHES.labels(outcome="empty", mode="none").inc()
            return StoreSearchResult(hits=[], mode=None, usage=None)

        deadline = _Deadline(self._config.vector_store_search_timeout_sec)
        with tracer.start_as_current_span("vector_store.search") as span:
            span.set_attribute("vector_store.id", target.store_id)
            span.set_attribute("vector_store.max_num_results", options.max_num_results)
            span.set_attribute("vector_store.filtered", search_filter is not None)
            try:
                client = self._databases.open(target.database)
            except (AnyVectorError, ValueError) as exc:
                raise _failed(span, exc, mode=None, usage=None) from None
            try:
                result = await self._run(span, client, deadline, target, text, search_filter, options, embedder)
            finally:
                await _close(client)
            span.set_attribute("vector_store.mode", result.mode or "none")
            span.set_attribute("vector_store.fetched", result.fetched)
            span.set_attribute("vector_store.dropped", result.dropped)
            span.set_attribute("vector_store.returned", len(result.hits))
            _outcome(span, "served", result.mode)
        return result

    async def _run(
        self,
        span: trace.Span,
        client: AnyVector,
        deadline: _Deadline,
        target: _Target,
        text: str,
        search_filter: Filter | None,
        options: SearchOptions,
        embedder: QueryEmbedder,
    ) -> StoreSearchResult:
        """Pick the search, embed the query, then search; database errors are caught around database calls only."""
        try:
            async with deadline.running():
                mode = await self._mode(client, options)
        except VectorStoreSearchRefusedError:
            _outcome(span, "refused", None)
            raise
        except (AnyVectorError, TimeoutError) as exc:
            raise _failed(span, exc, mode=None, usage=None) from None
        try:
            embedded = await embedder.embed_query(target.embedding_model, text)
        except Exception as exc:
            # The embedder's own refusals (a budget, a model the key may not use) pass through untouched.
            status = getattr(exc, "status_code", 500)
            outcome = "refused" if isinstance(status, int) and status < 500 else "failed"
            span.set_attribute("vector_store.error", "embedding")
            _outcome(span, outcome, mode)
            raise
        usage = embedded.usage
        if not embedded.vector:
            _outcome(span, "failed", mode)
            empty = QueryEmbeddingEmptyError()
            empty.charged = usage
            raise empty
        if target.embedding_dimension is not None and len(embedded.vector) != target.embedding_dimension:
            raise _mismatched(span, mode, usage)
        try:
            async with deadline.running():
                return await self._gather(client, target, embedded, text, mode, search_filter, options)
        except VectorStoreSearchRefusedError as exc:
            exc.charged = usage
            _outcome(span, "refused", mode)
            raise
        except (AnyVectorError, TimeoutError) as exc:
            raise _failed(span, exc, mode=mode, usage=usage) from None

    async def _target(self, caller: StoreCaller, store_id: str) -> tuple[_Target | None, bool]:
        """The store's served index and its database, read inside a block; None where it has no collection yet."""
        store = await self._repos.stores.in_workspace(store_id, caller.workspace_id)
        if store is None:
            raise VectorStoreNotFoundError
        if not store.collection_created:
            return None, False
        try:
            if store.connection_id is None:
                database = operator_database(self._config)
            else:
                connection = await self._repos.connections.in_workspace(store.connection_id, store.workspace_id)
                if connection is None:  # pragma: no cover - RESTRICT keeps a store's connection while it exists
                    raise NoVectorDatabaseError
                database = tenant_database(connection, use_recorded_capabilities=True)
        except NoVectorDatabaseError:
            # The store has a collection, so a database served it once; it is the deployment that lost it.
            raise VectorDatabaseUnavailableError("the deployment's vector database is no longer configured") from None
        except SecretBoxUnavailableTenancyError:
            raise VectorDatabaseUnavailableError("the deployment cannot decrypt the database's key") from None
        target = _Target(
            store_id=store.id,
            collection=store.collection_name,
            index_version=store.index_version,
            embedding_model=store.embedding_model,
            embedding_dimension=store.embedding_dimension,
            database=database,
        )
        return target, await self._any_served(store.id, store.index_version)

    async def _any_served(self, store_id: str, index_version: int) -> bool:
        """Whether one of the store's completed files on this index is still served by the Files API."""
        after: str | None = None
        while True:
            page = await self._repos.files.completed_file_ids(
                store_id, index_version, after=after, limit=_LIVE_CHECK_PAGE
            )
            if not page:
                return False
            if await self._files.live_among(page):
                return True
            if len(page) < _LIVE_CHECK_PAGE:
                return False
            after = page[-1]

    @staticmethod
    async def _mode(client: AnyVector, options: SearchOptions) -> SearchMode:
        """Which search to run: hybrid where asked or, for ``auto``, where the database can and no threshold is set."""
        if options.mode == "vector":
            return "vector"
        hybrid = Capability.HYBRID_SEARCH in await client.capabilities()
        if options.mode == "hybrid":
            if not hybrid:
                raise VectorStoreSearchRefusedError(
                    "the vector database cannot run hybrid search; use search_mode vector or auto"
                )
            return "hybrid"
        return "hybrid" if hybrid and options.score_threshold <= 0 else "vector"

    async def _gather(
        self,
        client: AnyVector,
        target: _Target,
        embedded: EmbeddedQuery,
        text: str,
        mode: SearchMode,
        search_filter: Filter | None,
        options: SearchOptions,
    ) -> StoreSearchResult:
        wanted = options.max_num_results
        threshold = options.score_threshold
        kept: list[StoreSearchHit] = []
        raw: list[Hit] = []
        served_count = 0
        database_seconds = 0.0
        try:
            for limit in _fetch_limits(wanted):
                started = time.monotonic()
                try:
                    raw = await self._ask(client, target, embedded.vector, text, mode, limit, search_filter)
                except (KeywordIndexError, CapabilityNotSupportedError) as exc:
                    if options.mode == "hybrid" or mode != "hybrid":
                        raise
                    # The database cannot serve keywords as asked; auto falls back to the vectors alone.
                    reason = exc.tag if isinstance(exc, KeywordIndexError) else "capability"
                    logger.warning("Hybrid search fell back to vector search: %s", reason)
                    mode = "vector"
                    raw = await self._ask(client, target, embedded.vector, text, mode, limit, search_filter)
                finally:
                    database_seconds += time.monotonic() - started
                served = await self._served(target, raw)
                served_count = len(served)
                kept = [hit for hit in served if mode == "hybrid" or hit.score >= threshold]
                if len(kept) >= wanted or len(raw) < limit:
                    break
                if threshold > 0 and raw and _score(raw[-1]) < threshold:
                    # Hits come best first, so asking for more finds only lower scores.
                    break
        finally:
            SEARCH_SECONDS.labels(mode=mode).observe(database_seconds)
        return StoreSearchResult(
            hits=kept[:wanted],
            mode=mode,
            usage=embedded.usage,
            fetched=len(raw),
            dropped=len(raw) - served_count,
        )

    @staticmethod
    async def _ask(
        client: AnyVector,
        target: _Target,
        vector: list[float],
        text: str,
        mode: SearchMode,
        limit: int,
        search_filter: Filter | None,
    ) -> list[Hit]:
        try:
            if mode == "hybrid":
                return await client.hybrid_search(target.collection, vector, text, limit=limit, filter=search_filter)
            return await client.search(target.collection, vector, limit=limit, filter=search_filter)
        except ValueError:
            # any-vector refuses a malformed argument before sending anything.
            raise _CallRefusedError from None

    async def _served(self, target: _Target, hits: Sequence[Hit]) -> list[StoreSearchHit]:
        """The hits Otari serves, in order: written by a succeeded job of a file still attached, completed and live."""
        claimed: list[tuple[Hit, uuid.UUID, str]] = []
        for hit in hits:
            file_id = hit.metadata.get(_FILE_ID_KEY)
            generation = hit.metadata.get(_INGESTION_ID_KEY)
            if not isinstance(file_id, str) or not isinstance(generation, str):
                continue
            try:
                claimed.append((hit, uuid.UUID(generation), file_id))
            except ValueError:
                continue
        if not claimed:
            return []
        async with self._uow:
            jobs = await self._repos.jobs.succeeded_among(target.store_id, {job for _hit, job, _file in claimed})
            files = await self._repos.files.completed_among(
                target.store_id,
                {file_id for _hit, job, file_id in claimed if jobs.get(job) == file_id},
                target.index_version,
            )
            live = await self._files.live_among(set(files)) if files else set()
            attributes = {file_id: row.attributes for file_id, row in files.items() if file_id in live}
        served: list[StoreSearchHit] = []
        for hit, job, file_id in claimed:
            if jobs.get(job) != file_id or file_id not in attributes:
                continue
            filename = hit.metadata.get(_FILENAME_KEY)
            chunk_index = hit.metadata.get(_CHUNK_INDEX_KEY)
            served.append(
                StoreSearchHit(
                    file_id=file_id,
                    filename=filename if isinstance(filename, str) else "",
                    score=_score(hit),
                    attributes=attributes[file_id],
                    text=hit.text,
                    chunk_index=chunk_index if isinstance(chunk_index, int) else None,
                )
            )
        return served
