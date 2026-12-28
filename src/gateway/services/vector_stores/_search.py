"""Searching a vector store: embed the query with the store's model, ask the tenant's database, keep what Otari served.

One call, ``VectorStoreSearch.search``, takes a caller, a store, a query, the
options and an embedder, and returns typed hits plus the embedding usage the
query cost, so the search route and a model's file search tool share it. The
embedder decides how that usage is charged; this module only reports it.

A hit counts only when its generation (the chunk's ``ingestion_id``) is the
published one of its file, and that file is completed in the index the
search started on, not being removed, and still served by the Files API (neither deleted
nor expired). Any other chunk in the tenant's database can look like a good
one: a failed file's, a superseded attempt's, a late write's. So the database
is asked for the live generations only, unless there are more than
``MAX_GENERATIONS`` of them, or finding them takes more than ``MAX_FILES_EXAMINED``
rows or ``MAX_WALK_SECONDS`` of reading Otari's records. Every
hit is checked against Otari's records again once the database answers, since
embedding the query takes time in which a file can go or the store turn private.

A filter on attributes picks files from Otari's own records, so it matches the
attributes a file has now and not the copy its chunks were written with. It only
narrows the live files; the database never sees it. The database is asked for more than the caller
wants so the count still fills when some are dropped, up to ``MAX_FETCH``.

Search takes no row lock. It reads the store, its connection and its files in
short blocks, and no block is open while the query is embedded or the tenant's
database is called.

Neither the query nor any chunk's text is logged, recorded or kept: the text
passes from the tenant's database to the caller.
"""

import asyncio
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal, Protocol

from opentelemetry import trace

from any_vector import (
    AnyVector,
    AnyVectorError,
    Capability,
    CapabilityNotSupportedError,
    DimensionMismatchError,
    DistanceMismatchError,
    Filter,
    Hit,
    KeywordIndexError,
    ProviderTimeoutError,
    in_,
)
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.vector_stores_exceptions import (
    FileReadingRequiredError,
    InferenceRequiredError,
    QueryEmbeddingEmptyError,
    VectorDatabaseTimeoutError,
    VectorDatabaseUnavailableError,
    VectorStoreBeingRemovedError,
    VectorStoreIndexMismatchError,
    VectorStoreModelUnavailableError,
    VectorStoreNotFoundError,
    VectorStoreSearchRefusedError,
)
from gateway.log_config import logger
from gateway.metrics import REGISTRY, Counter, Histogram
from gateway.models.vector_stores import VectorStore, VectorStoreFileStatus
from gateway.repositories.vector_stores import PublishedFile, VectorStoreRepositories
from gateway.schemas.vector_stores import SearchFilter
from gateway.services.vector_stores._database import (
    CLOSE_SECONDS,
    FILE_ID_KEY,
    GENERATION_KEY,
    ResolvedDatabase,
    VectorDatabaseOpener,
    database_of_store,
    failure_reason,
    failure_tag,
)
from gateway.services.vector_stores._filters import check_filter
from gateway.services.vector_stores._ingestion import EmbeddingTargetMovedError
from gateway.services.vector_stores._service import StoreCaller, could_be_an_id

# The chunk metadata keys ingestion writes, which search reads back.
_FILENAME_KEY = "filename"
_CHUNK_INDEX_KEY = "chunk_index"

# The most chunks one search asks the database for, and how many times the caller's count each round asks.
MAX_FETCH = 200
_FETCH_FACTORS = (2, 8)

# The rankers OpenAI names. Otari does not re-rank, so each means the same: the database's own order.
_RANKERS = frozenset({"auto", "none", "default-2024-11-15"})
# The longest query searched, in characters. About 2,000 tokens of English, inside the 8,191 tokens OpenAI's
# embedding models take, so a model should rarely refuse one; short enough that the keyword half of a hybrid
# search stays a query rather than a document.
MAX_QUERY_CHARS = 8000
# The most live generations, one per matching file, the database is asked to filter on. A search of more files runs
# without that filter, and Otari drops what is not live or does not match from the answer.
MAX_GENERATIONS = 1000
# How much reading Otari's records of a store's files one search does to find the files to name: at most this many
# rows, and no more pages once this much database time is spent. Past either the search over-fetches as above
# ``MAX_GENERATIONS``. A store of small attributes is read whole in a tenth of the time.
MAX_FILES_EXAMINED = 10_000
MAX_WALK_SECONDS = 1.0
# How much database time checking what the vector database returned may take across rounds before no more rounds are
# asked for; the hits already checked are served, and the answer is ``incomplete``.
MAX_CHECK_SECONDS = 1.0
_FILES_PAGE = 500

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
    """Embeds a query with the model a store is pinned to, as the caller is charged for it."""

    async def admit(self) -> None:
        """Count the search against the caller's rate limit, or raise its refusal. Called once, before any read."""
        ...

    async def resolves(self, target: str) -> bool:
        """Whether ``target`` (an ``instance:model``) still reaches exactly itself for the caller."""
        ...

    async def embed_query(
        self, target: str, text: str, *, dimensions: int | None, before_sending: Callable[[], Awaitable[None]]
    ) -> EmbeddedQuery:
        """Embed ``text`` with ``target``, asking for ``dimensions`` when given.

        ``before_sending`` is awaited once, after every refusal the caller can get (a
        budget, a model they may not use) and before the text is sent. What it raises
        ends the call uncharged and reaches the caller of ``embed_query`` unchanged.

        Raises:
            EmbeddingTargetMovedError: the call would have reached another model. Nothing was sent or charged.
        """
        ...


class ServedFiles(Protocol):
    """The files domain's answer to which files it still serves; ``gateway.services.files.LiveFiles`` is one.

    Called inside an open block of the search's Unit of Work.
    """

    async def live_among(self, file_ids: Collection[str], *, workspace_id: uuid.UUID) -> set[str]: ...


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
class UnsearchedFiles:
    """A store's files a search cannot find: those still being indexed, and those whose indexing failed."""

    indexing: int = 0
    failed: int = 0


@dataclass(frozen=True)
class StoreSearchResult:
    """The hits, best first; which search ran (None where nothing was searched); and what the query cost.

    ``incomplete`` says more may match: the search reached ``MAX_FETCH`` chunks short
    of what was asked, or a file was ingested again while it ran. ``fetched`` is how
    many chunks the database returned in the last round and ``dropped`` how many of
    those Otari did not serve.
    """

    hits: list[StoreSearchHit]
    mode: SearchMode | None
    usage: QueryEmbeddingUsage | None
    incomplete: bool = False
    fetched: int = 0
    dropped: int = 0


@dataclass(frozen=True)
class _Index:
    """The store's current index when the search began. The search keeps to it if the store moves to another."""

    collection: str
    version: int
    # What the store calls its model, for messages, and the ``instance:model`` its chunks were embedded with.
    model_name: str
    embedding_target: str
    embedding_dimension: int | None
    dimension_requested: bool

    @classmethod
    def of(cls, store: VectorStore) -> "_Index | None":
        # The pin is written before the first chunk is, so a store without one holds none.
        if not store.collection_created or store.embedding_target is None:
            return None
        return cls(
            collection=store.collection_name,
            version=store.index_version,
            model_name=store.embedding_model,
            embedding_target=store.embedding_target,
            embedding_dimension=store.embedding_dimension,
            dimension_requested=store.embedding_dimension_requested,
        )


@dataclass(frozen=True)
class _Target:
    store_id: str
    index: _Index
    database: ResolvedDatabase
    # The live generation of each file the search is for, by file id, or None when there were too many to name.
    named: Mapping[str, str] | None
    # The caller's filter on the files' attributes, applied again to what the database returns.
    matching: SearchFilter | None

    def database_filter(self) -> Filter | None:
        return None if self.named is None else in_(GENERATION_KEY, list(self.named.values()))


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


class _UnexpectedError(AnyVectorError):
    """Opening or readying the database failed in a way any-vector does not name."""


class _DeadlineError(AnyVectorError):
    """The database part of a search used up its time."""


@dataclass
class _Opened:
    """The database a search opened, filled in as it goes so that whatever was opened is closed."""

    client: AnyVector | None = None
    mode: SearchMode | None = None
    failure: Exception | None = None


class _Deadline:
    """One time budget for the database part of a search, spent across the stretches that call the database."""

    def __init__(self, seconds: float) -> None:
        self._left = seconds

    @asynccontextmanager
    async def running(self) -> AsyncIterator[None]:
        """Run the block within what is left of the budget, raising ``_DeadlineError`` when it runs out."""
        started = time.monotonic()
        try:
            async with asyncio.timeout(max(self._left, 0.0)):
                yield
        except TimeoutError:
            raise _DeadlineError from None
        finally:
            self._left -= time.monotonic() - started


async def _close(client: AnyVector) -> None:
    """Close the client within ``CLOSE_SECONDS``, whatever the search's own outcome; a failure is only logged."""
    try:
        async with asyncio.timeout(CLOSE_SECONDS):
            await client.aclose()
    except Exception as exc:  # noqa: BLE001 - closing must not replace the search's answer
        logger.warning("Closing a vector database client failed: %s", type(exc).__name__)


SearchFailure = VectorDatabaseUnavailableError | VectorStoreIndexMismatchError | VectorStoreSearchRefusedError


def _outcome(span: trace.Span, outcome: str, mode: SearchMode | None) -> None:
    span.set_attribute("vector_store.outcome", outcome)
    SEARCHES.labels(outcome=outcome, mode=mode or "none").inc()


def _failed(
    span: trace.Span,
    exc: AnyVectorError | ValueError,
    *,
    mode: SearchMode | None,
    usage: QueryEmbeddingUsage | None,
) -> SearchFailure:
    """Record a database failure and return its HTTP answer, carrying what the query's embedding was charged."""
    if isinstance(exc, _DeadlineError):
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
    if isinstance(exc, DimensionMismatchError | DistanceMismatchError):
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
            check_filter(options.filters)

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
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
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
        """Search one store the caller reaches.

        Everything that can be refused is refused before the query is embedded,
        so a refused search costs nothing, and the caller's own limits are checked
        before the tenant's database is opened: the rate limit before the store is
        read, the budget once there is a query to pay for. A store the caller does not reach is
        refused as a missing one before anything else is read or called. A store
        with no chunk written yet, or no live file the filter matches, answers
        empty without embedding. Once the query is embedded, the result carries its usage on every path, an empty one
        included, and a database failure raised after it carries the usage as
        ``charged`` (read it with ``VectorStoreSearch.charged_usage``).

        Raises:
            FileReadingRequiredError: the caller may not read files, whose text search returns (403).
            InferenceRequiredError: the caller may not run inference, which embedding the query is (403).
            QueryEmbeddingEmptyError: the embedding model returned no vector (502).
            VectorStoreSearchRefusedError: an option or filter Otari does not serve (400).
            VectorStoreNotFoundError: the caller reaches no such store (404).
            VectorStoreBeingRemovedError: a delete of the store has started (409).
            VectorStoreModelUnavailableError: the model the store is pinned to no longer resolves (409).
            VectorStoreIndexMismatchError: the collection or the query's vector cannot serve this search (409).
            VectorDatabaseUnavailableError: the database is not configured, refused, could not be reached or has
                lost the collection (502).
            VectorDatabaseTimeoutError: the database part ran past ``vector_store_search_timeout_sec`` (504).
        """
        text = query_text(query)
        self.check_options(options)
        if not caller.may_read_files:
            raise FileReadingRequiredError("Searching a vector store, which returns its files' text,")
        if not caller.may_run_inference:
            raise InferenceRequiredError("Searching a vector store")
        await embedder.admit()
        target = await self._target(caller, store_id, options.filters)
        if target is None:
            SEARCHES.labels(outcome="empty", mode="none").inc()
            return StoreSearchResult(hits=[], mode=None, usage=None)
        if not await embedder.resolves(target.index.embedding_target):
            SEARCHES.labels(outcome="refused", mode="none").inc()
            raise self._model_gone(target)

        deadline = _Deadline(self._config.vector_store_search_timeout_sec)
        with tracer.start_as_current_span("vector_store.search") as span:
            span.set_attribute("vector_store.id", target.store_id)
            span.set_attribute("vector_store.max_num_results", options.max_num_results)
            span.set_attribute("vector_store.filtered", options.filters is not None)
            opened = _Opened()
            try:
                result = await self._run(span, opened, deadline, caller, target, text, options, embedder)
            finally:
                if opened.client is not None:
                    await _close(opened.client)
            span.set_attribute("vector_store.mode", result.mode or "none")
            span.set_attribute("vector_store.fetched", result.fetched)
            span.set_attribute("vector_store.dropped", result.dropped)
            span.set_attribute("vector_store.returned", len(result.hits))
            _outcome(span, "served", result.mode)
        return result

    async def unsearched_files(self, caller: StoreCaller, store_ids: Collection[str]) -> dict[str, UnsearchedFiles]:
        """For each of ``store_ids`` the caller reaches and is not deleting, how many of its files a search
        cannot find yet or at all."""
        async with self._uow:
            reached = await self._repos.stores.reachable_among(store_ids, caller.audience)
            tallies = await self._repos.files.tallies(
                [store_id for store_id, removing in reached.items() if not removing]
            )
        return {
            store_id: UnsearchedFiles(
                indexing=tally.by_status.get(VectorStoreFileStatus.IN_PROGRESS, 0),
                failed=tally.by_status.get(VectorStoreFileStatus.FAILED, 0),
            )
            for store_id, tally in tallies.items()
        }

    async def _run(
        self,
        span: trace.Span,
        opened: _Opened,
        deadline: _Deadline,
        caller: StoreCaller,
        target: _Target,
        text: str,
        options: SearchOptions,
        embedder: QueryEmbedder,
    ) -> StoreSearchResult:
        """Embed the query, picking the search on the way, then search."""

        async def prepare() -> None:
            try:
                await self._prepare(span, opened, deadline, target, options)
            except Exception as exc:
                opened.failure = exc
                raise

        try:
            dimensions = target.index.embedding_dimension if target.index.dimension_requested else None
            embedded = await embedder.embed_query(
                target.index.embedding_target, text, dimensions=dimensions, before_sending=prepare
            )
        except EmbeddingTargetMovedError:
            _outcome(span, "refused", opened.mode)
            raise self._model_gone(target) from None
        except Exception as exc:
            if exc is opened.failure:
                raise
            # The embedder's own refusals (a budget, a model the key may not use) pass through untouched.
            status = getattr(exc, "status_code", 500)
            outcome = "refused" if isinstance(status, int) and status < 500 else "failed"
            span.set_attribute("vector_store.error", "embedding")
            _outcome(span, outcome, opened.mode)
            raise
        client, mode = opened.client, opened.mode
        if client is None or mode is None:
            msg = "the embedder sent the query without awaiting before_sending"
            raise RuntimeError(msg)
        usage = embedded.usage
        if not embedded.vector:
            _outcome(span, "failed", mode)
            empty = QueryEmbeddingEmptyError()
            empty.charged = usage
            raise empty
        if target.index.embedding_dimension is not None and len(embedded.vector) != target.index.embedding_dimension:
            raise _mismatched(span, mode, usage)
        try:
            return await self._gather(client, deadline, caller, target, embedded, text, opened, options)
        except (VectorStoreSearchRefusedError, VectorStoreNotFoundError, VectorStoreBeingRemovedError) as exc:
            exc.charged = usage
            _outcome(span, "refused", opened.mode)
            raise
        except AnyVectorError as exc:
            raise _failed(span, exc, mode=opened.mode, usage=usage) from None

    async def _prepare(
        self, span: trace.Span, opened: _Opened, deadline: _Deadline, target: _Target, options: SearchOptions
    ) -> None:
        """Open the store's database, pick the search and ready the collection for it."""
        try:
            opened.client = client = self._databases.open(target.database)
            async with deadline.running():
                mode = await self._mode(client, options)
                # Qdrant in strict mode refuses a filter on a key it does not index, and a collection made before
                # chunks carried a generation may not index it. A missing collection is found here too, unbilled.
                await client.ensure_indexes(target.index.collection, [GENERATION_KEY])
        except VectorStoreSearchRefusedError:
            _outcome(span, "refused", None)
            raise
        except (AnyVectorError, ValueError) as exc:
            raise _failed(span, exc, mode=None, usage=None) from None
        except Exception as exc:
            # This runs inside the embedding call, which would take anything else for the model's own failure.
            logger.error("Opening a vector database for a search failed: %s", type(exc).__name__)
            raise _failed(span, _UnexpectedError(), mode=None, usage=None) from None
        opened.mode = mode

    @staticmethod
    def _model_gone(target: _Target) -> VectorStoreModelUnavailableError:
        # The caller is told the store's own name for the model; only the log names the provider instance.
        logger.debug(
            "The embedding model %s a vector store is pinned to no longer resolves", target.index.embedding_target
        )
        return VectorStoreModelUnavailableError(target.index.model_name)

    async def _reached(self, caller: StoreCaller, store_id: str) -> VectorStore:
        """The store as it is now, read inside a block, if the caller still reaches it and it is not being deleted."""
        store = await self._repos.stores.reachable(store_id, caller.audience) if could_be_an_id(store_id) else None
        if store is None:
            raise VectorStoreNotFoundError
        if store.removing_at is not None:
            raise VectorStoreBeingRemovedError
        return store

    async def _target(self, caller: StoreCaller, store_id: str, matching: SearchFilter | None) -> _Target | None:
        """What to search; None where the store holds nothing to find.

        Each page of files is read in a block of its own, so a long read gives its
        connection back between pages. Only the time those blocks take counts
        against ``MAX_WALK_SECONDS``. A file that changes after its page was read is
        treated as one that changes while the query is embedded: ``_served`` decides.
        """
        generations: dict[str, str] = {}
        examined = 0
        spent = 0.0
        after: str | None = None
        index: _Index | None = None
        while True:
            async with self._uow:
                started = self._clock()
                store = await self._reached(caller, store_id)
                index = index or _Index.of(store)
                if index is None:
                    return None
                page, live = await self._page(store, index, matching, after)
                generations.update(live)
                examined += len(page)
                too_many = len(generations) > MAX_GENERATIONS
                last = len(page) < _FILES_PAGE
                if last and not generations:
                    return None
                spent += self._clock() - started
                # A page is not cut short, so the walk can run past its budget by the page it is reading.
                if too_many or last or examined >= MAX_FILES_EXAMINED or spent >= MAX_WALK_SECONDS:
                    named = generations if last and not too_many else None
                    return await self._target_of(store, index, named, matching)
                after = page[-1].file_id

    async def _page(
        self, store: VectorStore, index: _Index, matching: SearchFilter | None, after: str | None
    ) -> tuple[Sequence[PublishedFile], dict[str, str]]:
        """A page of the store's published files, and the live generation of each that matches, by file id."""
        page = await self._repos.files.published(
            store.id, index.version, matching=matching, after=after, limit=_FILES_PAGE
        )
        matches = {row.file_id: str(row.published_generation) for row in page if row.matches}
        live = await self._files.live_among(matches, workspace_id=store.workspace_id) if matches else set()
        return page, {file_id: generation for file_id, generation in matches.items() if file_id in live}

    async def _target_of(
        self,
        store: VectorStore,
        index: _Index,
        named: Mapping[str, str] | None,
        matching: SearchFilter | None,
    ) -> _Target:
        connection = None
        if store.connection_id is not None:
            connection = await self._repos.connections.in_workspace(store.connection_id, store.workspace_id)
        return _Target(
            store_id=store.id,
            index=index,
            database=database_of_store(self._config, store, connection),
            named=named,
            matching=matching,
        )

    @staticmethod
    async def _mode(client: AnyVector, options: SearchOptions) -> SearchMode:
        """Which search to run: hybrid where asked or, for ``auto``, where the database can and no threshold is set."""
        if options.mode == "vector" or (options.mode == "auto" and options.score_threshold > 0):
            return "vector"
        hybrid = Capability.HYBRID_SEARCH in await client.capabilities()
        if options.mode == "hybrid":
            if not hybrid:
                raise VectorStoreSearchRefusedError(
                    "the vector database cannot run hybrid search; use search_mode vector or auto"
                )
            return "hybrid"
        return "hybrid" if hybrid else "vector"

    async def _gather(
        self,
        client: AnyVector,
        deadline: _Deadline,
        caller: StoreCaller,
        target: _Target,
        embedded: EmbeddedQuery,
        text: str,
        opened: _Opened,
        options: SearchOptions,
    ) -> StoreSearchResult:
        """Search, over-fetching as needed; a fall back to vector search is recorded on ``opened`` for the caller."""
        mode: SearchMode = opened.mode or "vector"
        wanted = options.max_num_results
        search_filter = target.database_filter()
        threshold = options.score_threshold
        kept: list[StoreSearchHit] = []
        raw: list[Hit] = []
        served_count = 0
        incomplete = True
        replaced = False
        database_seconds = 0.0
        checking = 0.0
        try:
            for limit in _fetch_limits(wanted):
                started = time.monotonic()
                try:
                    raw = await self._ask(client, deadline, target, embedded.vector, text, mode, limit, search_filter)
                except (KeywordIndexError, CapabilityNotSupportedError) as exc:
                    if options.mode == "hybrid" or mode != "hybrid":
                        raise
                    # The database cannot serve keywords as asked; auto falls back to the vectors alone.
                    reason = exc.tag if isinstance(exc, KeywordIndexError) else "capability"
                    logger.warning("Hybrid search fell back to vector search: %s", reason)
                    mode = opened.mode = "vector"
                    raw = await self._ask(client, deadline, target, embedded.vector, text, mode, limit, search_filter)
                finally:
                    database_seconds += time.monotonic() - started
                served, replaced, took = await self._served(caller, target, raw)
                checking += took
                served_count = len(served)
                kept = [hit for hit in served if mode == "hybrid" or hit.score >= threshold]
                # Hits come best first, so once the last scores below the threshold, asking for more finds nothing.
                below = threshold > 0 and bool(raw) and _score(raw[-1]) < threshold
                if len(kept) >= wanted or len(raw) < limit or below:
                    incomplete = False
                    break
                if checking >= MAX_CHECK_SECONDS:
                    break
        finally:
            SEARCH_SECONDS.labels(mode=mode).observe(database_seconds)
        return StoreSearchResult(
            hits=kept[:wanted],
            mode=mode,
            usage=embedded.usage,
            incomplete=incomplete or replaced,
            fetched=len(raw),
            dropped=len(raw) - served_count,
        )

    @staticmethod
    async def _ask(
        client: AnyVector,
        deadline: _Deadline,
        target: _Target,
        vector: list[float],
        text: str,
        mode: SearchMode,
        limit: int,
        search_filter: Filter | None,
    ) -> list[Hit]:
        try:
            async with deadline.running():
                if mode == "hybrid":
                    return await client.hybrid_search(
                        target.index.collection, vector, text, limit=limit, filter=search_filter
                    )
                return await client.search(target.index.collection, vector, limit=limit, filter=search_filter)
        except ValueError:
            # any-vector refuses a malformed argument before sending anything.
            raise _CallRefusedError from None

    async def _served(
        self, caller: StoreCaller, target: _Target, hits: Sequence[Hit]
    ) -> tuple[list[StoreSearchHit], bool, float]:
        """The live hits, in order, as Otari's records stand now that the database has answered.

        The second value says a file was ingested again since the search picked its
        generations, so its new chunks were not looked for. The third is the database
        time the check took.
        """
        claimed = [
            (hit, file_id, hit.metadata.get(GENERATION_KEY))
            for hit in hits
            if isinstance(file_id := hit.metadata.get(FILE_ID_KEY), str)
        ]
        async with self._uow:
            started = self._clock()
            store = await self._reached(caller, target.store_id)
            files = await self._repos.files.published_among(
                target.store_id,
                {file_id for _hit, file_id, _generation in claimed} | set(target.named or ()),
                target.index.version,
                matching=target.matching,
            )
            live = await self._files.live_among(set(files), workspace_id=store.workspace_id) if files else set()
            published = {
                file_id: (str(row.published_generation), row.attributes)
                for file_id, row in files.items()
                if file_id in live
            }
            took = self._clock() - started
        served: list[StoreSearchHit] = []
        replaced = False
        for hit, file_id, generation in claimed:
            marker, attributes = published.get(file_id, (None, None))
            if marker is None:
                continue
            if generation != marker:
                # Where no generation was named, an old one is only what a finished replacement left to be cleaned.
                replaced = replaced or target.named is not None
                continue
            filename = hit.metadata.get(_FILENAME_KEY)
            chunk_index = hit.metadata.get(_CHUNK_INDEX_KEY)
            served.append(
                StoreSearchHit(
                    file_id=file_id,
                    filename=filename if isinstance(filename, str) else "",
                    score=_score(hit),
                    attributes=attributes,
                    text=hit.text,
                    chunk_index=chunk_index if isinstance(chunk_index, int) else None,
                )
            )
        # A named file published again since has new chunks this search did not ask for, even with no old hit back.
        replaced = replaced or any(
            published.get(file_id, (generation,))[0] != generation
            for file_id, generation in (target.named or {}).items()
        )
        return served, replaced, took
