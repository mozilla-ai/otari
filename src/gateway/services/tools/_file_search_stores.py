"""How one file search call searches the vector stores it names, given a search and an embedder for the call.

Stores are searched one after another under the call's deadline, so stores that
share an embedding model share one embedding and its one charge. Every failure
reaches the model as a tag, never as its text.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException, status
from pydantic import TypeAdapter, ValidationError

from gateway.core.error_codes import BUDGET_EXCEEDED, error_code_of
from gateway.core.run_to_completion import run_to_completion
from gateway.exceptions import TenancyError
from gateway.exceptions.tools_exceptions import FileSearchDeclarationError, FileSearchStoreNotFoundError
from gateway.exceptions.vector_stores_exceptions import (
    FileReadingRequiredError,
    InferenceRequiredError,
    NoVectorDatabaseError,
    QueryEmbeddingEmptyError,
    VectorDatabaseTimeoutError,
    VectorDatabaseUnavailableError,
    VectorStoreBeingRemovedError,
    VectorStoreIndexMismatchError,
    VectorStoreModelUnavailableError,
    VectorStoreNotFoundError,
    VectorStoreSearchRefusedError,
    WorkspacePostgresDisabledError,
)
from gateway.log_config import logger
from gateway.schemas.vector_stores import SearchFilter, ShownAttributes, ShownText
from gateway.services.tools._file_search_seam import FileSearchHit, FileSearchResult

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from gateway.services.tools._file_search_seam import FileSearchOptions
    from gateway.services.vector_stores import (
        EmbeddedQuery,
        QueryEmbedder,
        SearchOptions,
        StoreCaller,
        StoreSearchHit,
        VectorStoreSearch,
    )

_FILTER = TypeAdapter(SearchFilter)
_SHOWN_TEXT = TypeAdapter(ShownText)
_SHOWN_ATTRIBUTES = TypeAdapter(ShownAttributes | None)

# What the model is told went wrong, by the search's own error. Order matters: a timeout is an unavailable database.
_FAILURE_TAGS: tuple[tuple[type[Exception], str], ...] = (
    (VectorStoreNotFoundError, "store_not_found"),
    (VectorStoreBeingRemovedError, "store_being_removed"),
    (VectorStoreModelUnavailableError, "embedding_model_unavailable"),
    (InferenceRequiredError, "inference_not_allowed"),
    (FileReadingRequiredError, "files_read_not_allowed"),
    (QueryEmbeddingEmptyError, "embedding_failed"),
    (NoVectorDatabaseError, "no_vector_database"),
    (VectorStoreSearchRefusedError, "search_refused"),
    (VectorStoreIndexMismatchError, "index_mismatch"),
    (VectorDatabaseTimeoutError, "database_timeout"),
    (WorkspacePostgresDisabledError, "database_not_allowed"),
    (VectorDatabaseUnavailableError, "database_unavailable"),
)
# A store the call's deadline ran out before it reached.
TIMEOUT_TAG = "timeout"
_EMBEDDING_REFUSALS = {
    status.HTTP_402_PAYMENT_REQUIRED: "embedding_budget_exceeded",
    status.HTTP_429_TOO_MANY_REQUESTS: "embedding_rate_limited",
}


class _SharedEmbeddings:
    """One call's embedder: stores that share a model share its one embedding and its one charge.

    A refusal is kept too, so a store after it is refused alike rather than asked
    and charged again. What ``before_sending`` raises is one store's own failure
    (opening its database), so it is never kept for another.
    """

    def __init__(self, embedder: QueryEmbedder) -> None:
        self._embedder = embedder
        self._answers: dict[tuple[str, str, int | None], EmbeddedQuery | Exception] = {}

    async def admit(self) -> None:
        await self._embedder.admit()

    async def resolves(self, target: str) -> bool:
        return await self._embedder.resolves(target)

    async def embed_query(
        self, target: str, text: str, *, dimensions: int | None, before_sending: Callable[[], Awaitable[None]]
    ) -> EmbeddedQuery:
        key = (target, text, dimensions)
        answer = self._answers.get(key)
        if isinstance(answer, Exception):
            raise answer
        if answer is not None:
            await before_sending()
            return answer
        own: list[BaseException] = []
        task = asyncio.current_task()
        cancelling = task.cancelling() if task is not None else 0

        def overtaken() -> None:
            # The shield holds back the call's cancellation; until the embedding is sent, it still stops it.
            if task is not None and task.cancelling() > cancelling:
                raise asyncio.CancelledError

        async def prepare() -> None:
            overtaken()
            try:
                await before_sending()
            except BaseException as exc:
                own.append(exc)
                raise
            overtaken()

        try:
            # The call's deadline cannot cancel an embedding once sent: the provider bills it, so it is charged.
            answer = await run_to_completion(
                self._embedder.embed_query(target, text, dimensions=dimensions, before_sending=prepare)
            )
        except Exception as exc:
            if exc not in own:
                self._answers[key] = exc
            # run_to_completion raises the work's failure in place of a cancellation it held back, and a
            # deadline cancels only once: the cancellation is raised here so the deadline still ends the call.
            if task is not None and task.cancelling() > cancelling:
                raise asyncio.CancelledError from exc
            raise
        self._answers[key] = answer
        return answer


def _shown_hit(hit: StoreSearchHit) -> FileSearchHit:
    """``hit`` as JSON can carry it: text read from a row or a database may hold half a surrogate pair."""
    return FileSearchHit(
        file_id=hit.file_id,
        filename=_SHOWN_TEXT.validate_python(hit.filename),
        score=hit.score,
        text=_SHOWN_TEXT.validate_python(hit.text),
        attributes=_SHOWN_ATTRIBUTES.validate_python(hit.attributes),
        chunk_index=hit.chunk_index,
    )


class VectorStoreFileSearch:
    """Searches the vector stores one file search call names, as ``caller``, through one search and one embedder."""

    @staticmethod
    def failure_tag(exc: Exception) -> str:
        """What the model is told about ``exc``: a tag, never the exception's text."""
        for cls, tag in _FAILURE_TAGS:
            if isinstance(exc, cls):
                return tag
        if isinstance(exc, HTTPException):
            if error_code_of(exc.headers) == BUDGET_EXCEEDED:
                return "embedding_budget_exceeded"
            if exc.status_code >= status.HTTP_500_INTERNAL_SERVER_ERROR:
                return "embedding_failed"
            return _EMBEDDING_REFUSALS.get(exc.status_code, "embedding_refused")
        if isinstance(exc, TenancyError):
            return "embedding_refused"
        return "internal_error"

    @staticmethod
    def options(options: FileSearchOptions) -> SearchOptions:
        """The declaration's options in the search's terms.

        Raises:
            FileSearchDeclarationError: the filter does not fit the search's model, or search would refuse an option.
        """
        # Imported here: vector_stores imports files, which imports this package.
        from gateway.services.vector_stores import SearchOptions, VectorStoreSearch  # noqa: PLC0415

        search_options = SearchOptions(
            max_num_results=options.max_num_results,
            filters=_search_filter(options.filters),
            score_threshold=options.score_threshold,
            ranker=options.ranker,
        )
        try:
            VectorStoreSearch.check_options(search_options)
        except VectorStoreSearchRefusedError as exc:
            raise FileSearchDeclarationError(str(exc)) from None
        return search_options

    @staticmethod
    def check_reached(store_ids: Sequence[str], reached: Mapping[str, bool]) -> None:
        """Refuse ``store_ids`` unless every one is in ``reached`` (id to whether its deletion has started).

        Every id is checked for reach before any for deletion, so the answer never tells of a store the caller
        cannot reach.

        Raises:
            FileSearchStoreNotFoundError: an id names no store the caller reaches.
            VectorStoreBeingRemovedError: a store the caller reaches is being deleted.
        """
        for store_id in store_ids:
            if store_id not in reached:
                raise FileSearchStoreNotFoundError(store_id)
        if any(reached[store_id] for store_id in store_ids):
            raise VectorStoreBeingRemovedError

    def __init__(
        self, search: VectorStoreSearch, embedder: QueryEmbedder, caller: StoreCaller, *, deadline: float
    ) -> None:
        self._search = search
        self._embedder = _SharedEmbeddings(embedder)
        self._caller = caller
        self._deadline = deadline

    async def run(self, store_ids: Sequence[str], query: str, options: SearchOptions) -> list[FileSearchResult]:
        """One result per store, in order; a store the deadline did not reach fails with ``timeout``.

        Each store that answered carries how many of its files could not be searched, when the deadline leaves
        time to count them.
        """
        results: list[FileSearchResult] = []
        try:
            async with asyncio.timeout(self._deadline):
                for store_id in store_ids:
                    results.append(await self._one(store_id, query, options))  # noqa: PERF401 - in turn, under the deadline
                results = await self._with_unsearched(results)
        except TimeoutError:
            searched = {result.store_id for result in results}
            results += [
                FileSearchResult(hits=[], store_id=store_id, failure_tag=TIMEOUT_TAG)
                for store_id in store_ids
                if store_id not in searched
            ]
        return results

    async def _with_unsearched(self, results: list[FileSearchResult]) -> list[FileSearchResult]:
        answered = [result.store_id for result in results if result.failure_tag is None]
        if not answered:
            return results
        try:
            counts = await self._search.unsearched_files(self._caller, answered)
        except Exception as exc:  # noqa: BLE001 - the counts are a hint; the passages found stand without them
            logger.warning("Counting a file search's unsearched files failed: %s", type(exc).__name__)
            return results
        counted: list[FileSearchResult] = []
        for result in results:
            files = counts.get(result.store_id) if result.failure_tag is None else None
            counted.append(
                result if files is None else replace(result, files_indexing=files.indexing, files_failed=files.failed)
            )
        return counted

    async def _one(self, store_id: str, query: str, options: SearchOptions) -> FileSearchResult:
        try:
            result = await self._search.search(self._caller, store_id, query, options, self._embedder)
            hits = [_shown_hit(hit) for hit in result.hits]
        except Exception as exc:  # noqa: BLE001 - every failure reaches the model as a tag, never as its text
            # An embedding made before the failure was settled and written by the embeddings call itself;
            # VectorStoreSearch.charged_usage(exc) reports that same charge, so nothing more is recorded here.
            return FileSearchResult(hits=[], store_id=store_id, failure_tag=self.failure_tag(exc))
        return FileSearchResult(hits=hits, store_id=store_id, incomplete=result.incomplete)


def _search_filter(filters: Mapping[str, Any] | None) -> SearchFilter | None:
    """The declared filter in the search's model, or a 400 naming what does not fit it."""
    if filters is None:
        return None
    try:
        return _FILTER.validate_python(dict(filters))
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        raise FileSearchDeclarationError(f"filters.{where}: {first['msg']}") from None
