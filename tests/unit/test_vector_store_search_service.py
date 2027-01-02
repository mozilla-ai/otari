"""``VectorStoreSearch.search`` called directly, as the file search tool will: scopes, and the usage it reports.

The repositories, the Unit of Work and the database client are stand-ins, so each
test picks where the search fails and reads what the caller is told it was charged.
"""

import asyncio
import logging
import re
import uuid
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, cast

import pytest
from fastapi import HTTPException

from any_vector import (
    Capability,
    CapabilityNotSupportedError,
    Hit,
    In,
    KeywordIndexError,
    NotFoundError,
    ProviderError,
    ProviderTimeoutError,
    in_,
)
from gateway.core.config import GatewayConfig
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
from gateway.metrics import REGISTRY
from gateway.schemas.vector_stores import ComparisonFilter, CompoundFilter, SearchFilter
from gateway.services.vector_stores import (
    EmbeddedQuery,
    EmbeddingTargetMovedError,
    QueryEmbeddingUsage,
    SearchOptions,
    StoreCaller,
    VectorStoreSearch,
)
from gateway.services.vector_stores import _search as search_module
from gateway.services.vector_stores._database import operator_identity

_USAGE = QueryEmbeddingUsage(model="openai:text-embedding-3-small", prompt_tokens=7, cost_usd=Decimal("0.000001"))
_STORE = "vs_1"
_URL = "http://localhost:6333"
_COLLECTION = "otari_vs_1_v1"
_LIVE = uuid.uuid4()


def _selects(asked: SearchFilter | None, attributes: dict[str, Any]) -> bool:
    if asked is None:
        return True
    if isinstance(asked, CompoundFilter):
        return (all if asked.type == "and" else any)(_selects(clause, attributes) for clause in asked.filters)
    return asked.key in attributes and attributes[asked.key] == asked.value


def _hit(file_id: str = "file-1", generation: uuid.UUID = _LIVE, score: float = 0.8, **metadata: Any) -> Hit:
    return Hit(
        id=f"{file_id}-{score}",
        score=score,
        text=f"text of {file_id}",
        metadata={"file_id": file_id, "ingestion_id": str(generation), **metadata},
    )


class _Unit:
    async def __aenter__(self) -> "_Unit":
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None


class _Client:
    """A database holding one collection; it answers NotFoundError for any other, as Qdrant does."""

    def __init__(
        self,
        *,
        fail_with: Exception | None = None,
        hybrid_fails_with: Exception | None = None,
        capabilities_fail_with: Exception | None = None,
        hits: Sequence[Hit] = (),
        collection: str = _COLLECTION,
        stall: bool = False,
        stall_on_close: bool = False,
    ) -> None:
        self.fail_with = fail_with
        self.hybrid_fails_with = hybrid_fails_with
        self.capabilities_fail_with = capabilities_fail_with
        self.collections = {collection: list(hits)}
        self.stall = stall
        self.stall_on_close = stall_on_close
        self.indexed: list[list[str]] = []
        self.filters: list[Any] = []
        self.missing_before_embedding = False
        self.searched = 0
        self.hybrid_calls = 0
        self.closed = False
        self.opened = 0

    async def aclose(self) -> None:
        if self.stall_on_close:
            await asyncio.sleep(3600)
        self.closed = True

    async def capabilities(self) -> frozenset[Capability]:
        if self.capabilities_fail_with is not None:
            raise self.capabilities_fail_with
        return frozenset(Capability)

    async def ensure_indexes(self, collection: str, keys: Sequence[str]) -> None:
        self.indexed.append(list(keys))
        if self.missing_before_embedding:
            raise NotFoundError("qdrant", 404)

    async def search(self, collection: str, vector: list[float], *, limit: int, filter: Any = None) -> list[Hit]:
        self.searched += 1
        self.filters.append(filter)
        if self.stall:
            await asyncio.sleep(3600)
        if self.fail_with is not None:
            raise self.fail_with
        if collection not in self.collections:
            raise NotFoundError("qdrant", 404)
        # Only generations are ever named: nothing else in a chunk's metadata is the search's to filter on.
        named = None if filter is None else cast(In, filter).values
        hits = [hit for hit in self.collections[collection] if named is None or hit.metadata["ingestion_id"] in named]
        return hits[:limit]

    async def hybrid_search(
        self, collection: str, vector: list[float], text: str, *, limit: int, filter: Any = None
    ) -> list[Hit]:
        self.hybrid_calls += 1
        if self.hybrid_fails_with is not None:
            raise self.hybrid_fails_with
        return await self.search(collection, vector, limit=limit, filter=filter)


class _Opener:
    def __init__(self, client: _Client) -> None:
        self.client = client

    def open(self, database: Any) -> Any:
        self.client.opened += 1
        return self.client


class _Embedder:
    def __init__(self, vector: list[float] | None = None, fail_with: Exception | None = None) -> None:
        self.vector = [1.0, 0.0] if vector is None else vector
        self.fail_with = fail_with
        self.calls = 0
        self.resolvable = True
        self.admitted = 0
        self.throttled = False
        # Raised before the query would be sent, as a spent budget is.
        self.refuse_with: Exception | None = None
        self.asked: list[tuple[str, int | None]] = []
        # Runs while the query is being embedded: what changes in the meantime.
        self.meanwhile: Callable[[], None] | None = None

    async def resolves(self, target: str) -> bool:
        return self.resolvable

    async def admit(self) -> None:
        self.admitted += 1
        if self.throttled:
            raise HTTPException(status_code=429, detail="Rate limit exceeded")

    async def embed_query(
        self, target: str, text: str, *, dimensions: int | None, before_sending: Callable[[], Awaitable[None]]
    ) -> EmbeddedQuery:
        if self.refuse_with is not None:
            raise self.refuse_with
        await before_sending()
        self.calls += 1
        self.asked.append((target, dimensions))
        if self.meanwhile is not None:
            self.meanwhile()
        if self.fail_with is not None:
            raise self.fail_with
        return EmbeddedQuery(vector=self.vector, usage=_USAGE)


@dataclass
class _World:
    """Otari's records: the store, its completed files and which files the Files API still serves.

    ``published`` maps a store and file to the index version and generation the file was published at.
    """

    published: dict[tuple[str, str], tuple[int, uuid.UUID]] = field(
        default_factory=lambda: {(_STORE, "file-1"): (1, _LIVE)}
    )
    live: set[str] = field(default_factory=lambda: {"file-1"})
    index_version: int = 1
    workspace_id: uuid.UUID = field(default_factory=uuid.uuid4)
    # Each file's attributes as Otari records them now; ``{"team": "docs"}`` for a file not named.
    attributes: dict[str, dict[str, Any]] = field(default_factory=dict)
    store: dict[str, Any] = field(default_factory=dict)
    # How many pages of files a search read, and how many times it checked what the database returned.
    pages: int = 0
    checks: int = 0

    def repositories(self) -> Any:
        fields = {
            "id": _STORE,
            "workspace_id": self.workspace_id,
            "connection_id": None,
            "operator_database": operator_identity("qdrant", _URL),
            "collection_created": True,
            "collection_name": _COLLECTION,
            "index_version": self.index_version,
            "embedding_model": "handbook-model",
            "embedding_target": "openai:text-embedding-3-small",
            "embedding_dimension": 2,
            "embedding_dimension_requested": False,
            "removing_at": None,
        }

        async def reachable(store_id: str, audience: Any) -> Any:
            # Read afresh each time, so a test can change the store while the query is embedded.
            return (
                SimpleNamespace(**fields | self.store) if store_id == _STORE and self.store != {"gone": True} else None
            )

        def rows(store_id: str, index_version: int, matching: SearchFilter | None) -> list[Any]:
            return [
                SimpleNamespace(
                    file_id=file_id,
                    published_generation=generation,
                    attributes=self.attributes.get(file_id, {"team": "docs"}),
                    matches=_selects(matching, self.attributes.get(file_id, {"team": "docs"})),
                )
                for (owner, file_id), (version, generation) in sorted(self.published.items())
                if owner == store_id and version == index_version
            ]

        async def published(
            store_id: str, index_version: int, *, matching: SearchFilter | None, after: str | None, limit: int
        ) -> list[Any]:
            self.pages += 1
            found = rows(store_id, index_version, matching)
            return [row for row in found if after is None or row.file_id > after][:limit]

        async def published_among(
            store_id: str, file_ids: Any, index_version: int, *, matching: SearchFilter | None
        ) -> dict[str, Any]:
            self.checks += 1
            found = rows(store_id, index_version, matching)
            return {row.file_id: row for row in found if row.file_id in file_ids and row.matches}

        return SimpleNamespace(
            stores=SimpleNamespace(reachable=reachable),
            files=SimpleNamespace(published=published, published_among=published_among),
            connections=None,
        )

    async def live_among(self, file_ids: Collection[str], *, workspace_id: uuid.UUID) -> set[str]:
        assert workspace_id == self.workspace_id
        return set(file_ids) & self.live


def _search(
    client: _Client,
    world: _World | None = None,
    *,
    timeout: float = 30.0,
    database: bool = True,
    clock: Callable[[], float] = lambda: 0.0,
) -> VectorStoreSearch:
    """A search whose reading of Otari's records takes no time, unless ``clock`` says it does."""
    world = world or _World()
    settings: dict[str, Any] = {"vector_store_search_timeout_sec": timeout}
    if database:
        settings |= {"vector_store_database_provider": "qdrant", "vector_store_database_url": _URL}
    config = GatewayConfig(database_url="sqlite+aiosqlite:///:memory:", **settings)
    return VectorStoreSearch(
        cast(Any, _Unit()),
        world.repositories(),
        config=config,
        databases=cast(Any, _Opener(client)),
        files=world,
        clock=clock,
    )


def _caller(**fields: Any) -> StoreCaller:
    return StoreCaller(workspace_id=uuid.uuid4(), user_id="u", may_read_files=True, **fields)


_VECTOR = SearchOptions(mode="vector")


@pytest.mark.asyncio
async def test_a_served_search_reports_its_usage() -> None:
    result = await _search(_Client(hits=[_hit()])).search(_caller(), _STORE, "q", _VECTOR, _Embedder())
    assert result.usage == _USAGE
    assert [h.file_id for h in result.hits] == ["file-1"]


@pytest.mark.asyncio
async def test_a_collection_found_missing_after_embedding_is_an_error_that_carries_the_charge() -> None:
    client = _Client(hits=[_hit()], collection="otari_vs_1_v0")
    with pytest.raises(VectorDatabaseUnavailableError, match="collection was not found") as caught:
        await _search(client).search(_caller(), _STORE, "q", _VECTOR, _Embedder())
    assert VectorStoreSearch.charged_usage(caught.value) == _USAGE


@pytest.mark.asyncio
async def test_a_collection_found_missing_while_choosing_the_search_is_the_same_error_and_costs_nothing() -> None:
    embedder = _Embedder()
    client = _Client(capabilities_fail_with=NotFoundError("qdrant", 404))
    with pytest.raises(VectorDatabaseUnavailableError, match="collection was not found") as caught:
        await _search(client).search(_caller(), _STORE, "q", SearchOptions(), embedder)
    assert VectorStoreSearch.charged_usage(caught.value) is None
    assert embedder.calls == 0


@pytest.mark.parametrize(
    ("error", "raised"),
    [
        (ProviderTimeoutError("qdrant"), VectorDatabaseTimeoutError),
        (ProviderError("qdrant", None, "network"), VectorDatabaseUnavailableError),
        (ProviderError("qdrant", 400, "dimension_mismatch"), VectorDatabaseUnavailableError),
    ],
)
@pytest.mark.asyncio
async def test_a_database_failure_after_embedding_carries_what_was_charged(
    error: Exception, raised: type[Exception]
) -> None:
    with pytest.raises(raised) as caught:
        await _search(_Client(fail_with=error)).search(_caller(), _STORE, "q", _VECTOR, _Embedder())
    assert VectorStoreSearch.charged_usage(caught.value) == _USAGE


@pytest.mark.asyncio
async def test_a_shape_mismatch_after_embedding_carries_what_was_charged() -> None:
    from any_vector import DimensionMismatchError  # noqa: PLC0415

    with pytest.raises(VectorStoreIndexMismatchError) as caught:
        await _search(_Client(fail_with=DimensionMismatchError("qdrant", 400))).search(
            _caller(), _STORE, "q", _VECTOR, _Embedder()
        )
    assert VectorStoreSearch.charged_usage(caught.value) == _USAGE


@pytest.mark.asyncio
async def test_an_embedding_error_passes_through_untouched_and_nothing_is_searched() -> None:
    client = _Client()
    with pytest.raises(ValueError, match="sdk"):
        await _search(client).search(_caller(), _STORE, "q", _VECTOR, _Embedder(fail_with=ValueError("sdk")))
    assert client.searched == 0


@pytest.mark.asyncio
async def test_an_empty_vector_is_an_upstream_failure_that_carries_the_charge() -> None:
    client = _Client()
    with pytest.raises(QueryEmbeddingEmptyError) as caught:
        await _search(client).search(_caller(), _STORE, "q", _VECTOR, _Embedder(vector=[]))
    assert VectorStoreSearch.charged_usage(caught.value) == _USAGE
    assert client.searched == 0


@pytest.mark.parametrize(
    ("caller", "raised"),
    [
        ({"may_read_files": False}, FileReadingRequiredError),
        ({"may_run_inference": False}, InferenceRequiredError),
    ],
)
@pytest.mark.asyncio
async def test_search_needs_file_reading_and_inference_before_anything_is_embedded(
    caller: dict[str, Any], raised: type[Exception]
) -> None:
    embedder = _Embedder()
    fields = {"may_read_files": True, **caller}
    with pytest.raises(raised):
        await _search(_Client()).search(
            StoreCaller(workspace_id=uuid.uuid4(), user_id="u", **fields), _STORE, "q", _VECTOR, embedder
        )
    assert embedder.calls == 0


def test_charged_usage_is_none_for_an_error_raised_before_embedding() -> None:
    assert VectorStoreSearch.charged_usage(VectorDatabaseUnavailableError("database error: network")) is None
    assert VectorStoreSearch.charged_usage(RuntimeError("other")) is None


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (SearchOptions(rewrite_query=True), "rewrite_query"),
        (SearchOptions(ranker="bm25"), "ranker"),
        (SearchOptions(mode="hybrid", score_threshold=0.5), "score_threshold"),
        (SearchOptions(filters=ComparisonFilter(key="year", type="gt", value=2020)), "'gt'"),
        (
            SearchOptions(filters=ComparisonFilter(key="tag", type="in", value=[f"t{i}" for i in range(101)])),
            "at most 100 values",
        ),
        (
            SearchOptions(
                filters=CompoundFilter(
                    type="and",
                    filters=[
                        ComparisonFilter(key="lang", type="eq", value="en"),
                        ComparisonFilter(key="score", type="ne", value=0.5),
                    ],
                )
            ),
            "filters.filters[1]",
        ),
    ],
)
def test_check_options_refuses_what_a_search_would_refuse(options: SearchOptions, message: str) -> None:
    with pytest.raises(VectorStoreSearchRefusedError, match=re.escape(message)):
        VectorStoreSearch.check_options(options)


def test_check_options_passes_options_a_search_serves() -> None:
    VectorStoreSearch.check_options(SearchOptions())
    VectorStoreSearch.check_options(
        SearchOptions(
            ranker="default-2024-11-15",
            score_threshold=0.2,
            filters=ComparisonFilter(key="tag", type="in", value=[f"t{i}" for i in range(100)]),
        )
    )


@pytest.mark.asyncio
async def test_a_file_the_files_api_no_longer_serves_is_dropped_from_the_hits() -> None:
    world = _World(
        published={(_STORE, "file-1"): (1, _LIVE), (_STORE, "file-2"): (1, gone := uuid.uuid4())}, live={"file-1"}
    )
    client = _Client(hits=[_hit("file-2", gone, 0.9), _hit("file-1", _LIVE, 0.5)])
    result = await _search(client, world).search(_caller(), _STORE, "q", _VECTOR, _Embedder())
    assert [hit.file_id for hit in result.hits] == ["file-1"]
    # The database is asked for the live generations alone, so the deleted file's chunk never comes back.
    assert result.fetched == 1


@pytest.mark.asyncio
async def test_a_store_whose_files_are_all_gone_answers_empty_without_embedding() -> None:
    embedder = _Embedder()
    client = _Client(hits=[_hit()])
    result = await _search(client, _World(live=set())).search(_caller(), _STORE, "q", _VECTOR, embedder)
    assert result.hits == []
    assert result.usage is None
    assert embedder.calls == 0
    assert client.searched == 0


@pytest.mark.asyncio
async def test_a_file_completed_on_another_index_version_is_neither_searchable_nor_served() -> None:
    world = _World(published={(_STORE, "file-1"): (0, _LIVE)})
    embedder = _Embedder()
    result = await _search(_Client(hits=[_hit()]), world).search(_caller(), _STORE, "q", _VECTOR, embedder)
    assert result.hits == []
    assert embedder.calls == 0


@pytest.mark.asyncio
async def test_a_store_moved_to_its_next_index_between_two_pages_is_searched_on_the_one_it_started_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(search_module, "_FILES_PAGE", 1)
    first, second = uuid.uuid4(), uuid.uuid4()
    world = _World(
        published={(_STORE, "file-1"): (1, first), (_STORE, "file-2"): (1, second)}, live={"file-1", "file-2"}
    )
    client = _Client(hits=[_hit("file-1", first, 0.9), _hit("file-2", second, 0.8)])
    embedder = _Embedder()
    repositories = world.repositories()
    read_page = repositories.files.published

    async def then_switch(*args: Any, **kwargs: Any) -> Any:
        page = await read_page(*args, **kwargs)
        world.store = {
            "index_version": 2,
            "collection_name": "otari_next",
            "embedding_model": "next-model",
            "embedding_target": "openai:text-embedding-3-large",
            "embedding_dimension": 3,
        }
        return page

    repositories.files.published = then_switch
    monkeypatch.setattr(world, "repositories", lambda: repositories)

    result = await _search(client, world).search(_caller(), _STORE, "q", _VECTOR, embedder)

    assert [hit.file_id for hit in result.hits] == ["file-1", "file-2"]
    assert embedder.asked == [("openai:text-embedding-3-small", None)]


@pytest.mark.asyncio
async def test_a_generation_published_for_another_store_is_not_served(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search_module, "MAX_GENERATIONS", 0)
    other = uuid.uuid4()
    world = _World(published={(_STORE, "file-1"): (1, _LIVE), ("vs_2", "file-1"): (1, other)})
    client = _Client(hits=[_hit("file-1", other, 0.9), _hit("file-1", _LIVE, 0.4)])
    result = await _search(client, world).search(_caller(), _STORE, "q", _VECTOR, _Embedder())
    assert [hit.score for hit in result.hits] == [0.4]


def _two_teams() -> tuple[_World, _Client, uuid.UUID]:
    sales = uuid.uuid4()
    world = _World(
        published={(_STORE, "file-1"): (1, _LIVE), (_STORE, "file-2"): (1, sales)},
        live={"file-1", "file-2"},
        attributes={"file-1": {"team": "docs"}, "file-2": {"team": "sales"}},
    )
    # The chunks say otherwise: they were written before the attributes changed.
    hits = [_hit("file-2", sales, 0.9, team="docs"), _hit("file-1", _LIVE, 0.5, team="sales")]
    return world, _Client(hits=hits), sales


_DOCS = SearchOptions(mode="vector", filters=ComparisonFilter(key="team", type="eq", value="docs"))


@pytest.mark.asyncio
async def test_a_filter_selects_files_by_their_current_attributes_and_the_database_gets_their_generations() -> None:
    world, client, _ = _two_teams()
    result = await _search(client, world).search(_caller(), _STORE, "q", _DOCS, _Embedder())
    assert [(hit.file_id, hit.attributes) for hit in result.hits] == [("file-1", {"team": "docs"})]
    assert client.filters == [in_("ingestion_id", [str(_LIVE)])]


@pytest.mark.asyncio
async def test_a_filter_matching_no_file_answers_empty_before_anything_is_embedded_or_opened() -> None:
    world, client, _ = _two_teams()
    embedder = _Embedder()
    options = SearchOptions(filters=ComparisonFilter(key="team", type="eq", value="nobody"))
    result = await _search(client, world).search(_caller(), _STORE, "q", options, embedder)
    assert (result.hits, result.usage, result.incomplete) == ([], None, False)
    assert (embedder.calls, client.indexed, client.searched) == (0, [], 0)


@pytest.mark.asyncio
async def test_a_file_that_stops_matching_while_the_query_is_embedded_is_dropped() -> None:
    world, client, _ = _two_teams()
    embedder = _Embedder()
    embedder.meanwhile = lambda: world.attributes.update({"file-1": {"team": "sales"}})
    result = await _search(client, world).search(_caller(), _STORE, "q", _DOCS, embedder)
    assert result.hits == []


@pytest.mark.asyncio
async def test_past_the_limit_the_filter_is_applied_to_what_the_database_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(search_module, "MAX_GENERATIONS", 0)
    world, client, _ = _two_teams()
    result = await _search(client, world).search(_caller(), _STORE, "q", _DOCS, _Embedder())
    assert client.filters == [None]
    assert [hit.file_id for hit in result.hits] == ["file-1"]
    assert result.incomplete is False


@pytest.mark.parametrize(("wanted", "threshold", "incomplete"), [(2, 0.0, True), (1, 0.0, False), (2, 0.8, False)])
@pytest.mark.asyncio
async def test_a_search_that_stops_at_its_bound_short_of_what_was_asked_says_so(
    monkeypatch: pytest.MonkeyPatch, wanted: int, threshold: float, incomplete: bool
) -> None:
    """``(2, 0.8)``: every chunk past the bound scores below the threshold, so nothing was missed."""
    monkeypatch.setattr(search_module, "MAX_GENERATIONS", 0)
    stale = [_hit("file-1", uuid.uuid4(), 0.7) for _ in range(search_module.MAX_FETCH)]
    client = _Client(hits=[_hit(score=0.9), *stale])
    options = SearchOptions(mode="vector", max_num_results=wanted, score_threshold=threshold)
    result = await _search(client).search(_caller(), _STORE, "q", options, _Embedder())
    assert len(result.hits) == 1
    assert result.incomplete is incomplete


@pytest.mark.asyncio
async def test_a_stalled_database_runs_into_the_deadline_and_the_error_carries_the_charge() -> None:
    client = _Client(hits=[_hit()], stall=True)
    with pytest.raises(VectorDatabaseTimeoutError) as caught:
        await asyncio.wait_for(
            _search(client, timeout=0.05).search(_caller(), _STORE, "q", _VECTOR, _Embedder()), timeout=5
        )
    assert VectorStoreSearch.charged_usage(caught.value) == _USAGE
    assert client.closed


@pytest.mark.asyncio
async def test_a_client_that_stalls_while_closing_does_not_hold_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search_module, "CLOSE_SECONDS", 0.05)
    client = _Client(hits=[_hit()], stall_on_close=True)
    result = await asyncio.wait_for(_search(client).search(_caller(), _STORE, "q", _VECTOR, _Embedder()), timeout=5)
    assert [hit.file_id for hit in result.hits] == ["file-1"]


@pytest.mark.asyncio
async def test_a_query_vector_of_another_dimension_is_refused_with_the_charge_before_searching() -> None:
    client = _Client(hits=[_hit()])
    with pytest.raises(VectorStoreIndexMismatchError) as caught:
        await _search(client).search(_caller(), _STORE, "q", _VECTOR, _Embedder(vector=[1.0, 0.0, 0.0]))
    assert VectorStoreSearch.charged_usage(caught.value) == _USAGE
    assert client.searched == 0


@pytest.mark.parametrize(
    "error",
    [CapabilityNotSupportedError("qdrant", "hybrid_search"), KeywordIndexError("qdrant", 400, "keyword_index_missing")],
)
@pytest.mark.asyncio
async def test_auto_falls_back_to_vector_search_when_hybrid_is_refused(error: Exception) -> None:
    client = _Client(hits=[_hit()], hybrid_fails_with=error)
    result = await _search(client).search(_caller(), _STORE, "q", SearchOptions(), _Embedder())
    assert result.mode == "vector"
    assert [hit.file_id for hit in result.hits] == ["file-1"]


@pytest.mark.asyncio
async def test_forced_hybrid_refused_by_the_database_is_a_billed_refusal() -> None:
    client = _Client(hits=[_hit()], hybrid_fails_with=CapabilityNotSupportedError("qdrant", "hybrid_search"))
    with pytest.raises(VectorStoreSearchRefusedError) as caught:
        await _search(client).search(_caller(), _STORE, "q", SearchOptions(mode="hybrid"), _Embedder())
    assert VectorStoreSearch.charged_usage(caught.value) == _USAGE


@pytest.mark.asyncio
async def test_a_store_whose_operator_database_is_gone_is_unavailable_not_a_conflict() -> None:
    embedder = _Embedder()
    with pytest.raises(VectorDatabaseUnavailableError, match="no longer configured"):
        await _search(_Client(hits=[_hit()]), database=False).search(_caller(), _STORE, "q", _VECTOR, embedder)
    assert embedder.calls == 0


@pytest.mark.asyncio
async def test_an_empty_query_list_says_so() -> None:
    with pytest.raises(VectorStoreSearchRefusedError, match="the list is empty"):
        await _search(_Client()).search(_caller(), _STORE, [], _VECTOR, _Embedder())


def _searches(outcome: str, mode: str) -> float:
    return REGISTRY.get_sample_value("gateway_vector_store_searches_total", {"outcome": outcome, "mode": mode}) or 0.0


@pytest.mark.asyncio
async def test_an_embedder_refusal_is_counted() -> None:
    refusal = HTTPException(status_code=403, detail="model not allowed")
    before = _searches("refused", "vector"), _searches("refused", "none")
    with pytest.raises(HTTPException):
        await _search(_Client()).search(_caller(), _STORE, "q", _VECTOR, _Embedder(fail_with=refusal))
    early = _Embedder()
    early.refuse_with = refusal
    with pytest.raises(HTTPException):
        await _search(_Client()).search(_caller(), _STORE, "q", _VECTOR, early)
    assert (_searches("refused", "vector"), _searches("refused", "none")) == (before[0] + 1, before[1] + 1)


@pytest.mark.asyncio
async def test_a_failure_logs_no_query_text_and_no_traceback(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    with pytest.raises(VectorDatabaseUnavailableError):
        await _search(_Client(fail_with=ProviderError("qdrant", None, "network"))).search(
            _caller(), _STORE, "secret query words", _VECTOR, _Embedder()
        )
    for record in caplog.records:
        assert "secret query words" not in record.getMessage()
        assert record.exc_text is None or "secret query words" not in record.exc_text


@pytest.mark.asyncio
async def test_the_database_is_asked_for_live_generations_only_unless_there_are_too_many(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _Client(hits=[_hit("file-1", uuid.uuid4(), 0.9), _hit()])
    await _search(client).search(_caller(), _STORE, "q", _VECTOR, _Embedder())
    assert client.filters == [in_("ingestion_id", [str(_LIVE)])]

    monkeypatch.setattr(search_module, "MAX_GENERATIONS", 0)
    result = await _search(client).search(_caller(), _STORE, "q", _VECTOR, _Embedder())
    assert client.filters[1:] == [None]
    assert [hit.score for hit in result.hits] == [0.8]
    assert result.dropped == 1


@pytest.mark.asyncio
async def test_more_files_than_one_page_are_all_searched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search_module, "_FILES_PAGE", 2)
    generations = {f"file-{n}": uuid.uuid4() for n in range(5)}
    world = _World(
        published={(_STORE, file_id): (1, generation) for file_id, generation in generations.items()},
        live=set(generations),
    )
    client = _Client(hits=[_hit(file_id, generation) for file_id, generation in generations.items()])
    result = await _search(client, world).search(_caller(), _STORE, "q", _VECTOR, _Embedder())
    assert {hit.file_id for hit in result.hits} == set(generations)


@pytest.mark.asyncio
async def test_a_search_indexes_the_generation_and_no_attribute() -> None:
    client = _Client(hits=[_hit()])
    await _search(client).search(_caller(), _STORE, "q", _DOCS, _Embedder())
    assert client.indexed == [["ingestion_id"]]


@pytest.mark.asyncio
async def test_a_collection_missing_before_the_query_is_embedded_costs_nothing() -> None:
    client, embedder = _Client(), _Embedder()
    client.missing_before_embedding = True
    with pytest.raises(VectorDatabaseUnavailableError, match="collection was not found") as caught:
        await _search(client).search(_caller(), _STORE, "q", _VECTOR, embedder)
    assert embedder.calls == 0
    assert VectorStoreSearch.charged_usage(caught.value) is None


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.asyncio
async def test_the_query_is_embedded_with_the_pinned_model_as_the_files_were(requested: bool) -> None:
    embedder = _Embedder()
    world = _World(store={"embedding_dimension_requested": requested})
    await _search(_Client(hits=[_hit()]), world).search(_caller(), _STORE, "q", _VECTOR, embedder)
    assert embedder.asked == [("openai:text-embedding-3-small", 2 if requested else None)]


@pytest.mark.asyncio
async def test_a_store_with_no_pinned_model_holds_nothing_to_search() -> None:
    embedder = _Embedder()
    world = _World(store={"embedding_target": None})
    result = await _search(_Client(hits=[_hit()]), world).search(_caller(), _STORE, "q", _VECTOR, embedder)
    assert (result.hits, result.usage, embedder.calls) == ([], None, 0)


@pytest.mark.parametrize("when", ["before", "at the call"])
@pytest.mark.asyncio
async def test_a_pinned_model_that_no_longer_resolves_is_named_as_the_store_names_it(when: str) -> None:
    client = _Client(hits=[_hit()])
    embedder = _Embedder(fail_with=EmbeddingTargetMovedError() if when == "at the call" else None)
    embedder.resolvable = when != "before"
    with pytest.raises(VectorStoreModelUnavailableError, match="handbook-model") as caught:
        await _search(client).search(_caller(), _STORE, "q", _VECTOR, embedder)
    assert "openai" not in str(caught.value)
    assert client.searched == 0


@pytest.mark.asyncio
async def test_a_store_moved_to_another_operator_database_is_not_searched_there() -> None:
    embedder = _Embedder()
    world = _World(store={"operator_database": operator_identity("qdrant", "http://old:6333")})
    with pytest.raises(VectorDatabaseUnavailableError, match="has changed"):
        await _search(_Client(hits=[_hit()]), world).search(_caller(), _STORE, "q", _VECTOR, embedder)
    assert embedder.calls == 0


@pytest.mark.parametrize(
    ("change", "raised"),
    [({"gone": True}, VectorStoreNotFoundError), ({"removing_at": "now"}, VectorStoreBeingRemovedError)],
)
@pytest.mark.asyncio
async def test_a_store_lost_while_the_query_is_embedded_serves_nothing(
    change: dict[str, Any], raised: type[Exception]
) -> None:
    world, embedder = _World(), _Embedder()
    embedder.meanwhile = lambda: world.store.update(change)
    with pytest.raises(raised) as caught:
        await _search(_Client(hits=[_hit()]), world).search(_caller(), _STORE, "q", _VECTOR, embedder)
    assert VectorStoreSearch.charged_usage(caught.value) == _USAGE


@pytest.mark.asyncio
async def test_a_file_republished_while_the_query_is_embedded_serves_no_old_chunk() -> None:
    world, embedder = _World(), _Embedder()
    embedder.meanwhile = lambda: world.published.update({(_STORE, "file-1"): (1, uuid.uuid4())})
    result = await _search(_Client(hits=[_hit()]), world).search(_caller(), _STORE, "q", _VECTOR, embedder)
    assert result.hits == []
    assert result.usage == _USAGE
    # The file has new chunks this search did not look for.
    assert result.incomplete is True


@pytest.mark.asyncio
async def test_a_file_the_files_api_deletes_while_the_query_is_embedded_is_dropped() -> None:
    world, embedder = _World(), _Embedder()
    embedder.meanwhile = world.live.clear
    result = await _search(_Client(hits=[_hit()]), world).search(_caller(), _STORE, "q", _VECTOR, embedder)
    assert result.hits == []
    assert result.dropped == 1


@pytest.mark.parametrize("live", [{"file-1"}, set()], ids=["a store with files", "a store with none"])
@pytest.mark.asyncio
async def test_a_throttled_caller_is_refused_before_the_store_or_its_database_is_read(live: set[str]) -> None:
    world, client, embedder = _World(live=live), _Client(hits=[_hit()]), _Embedder()
    embedder.throttled = True
    for store_id in (_STORE, "vs_missing"):
        with pytest.raises(HTTPException) as caught:
            await _search(client, world).search(_caller(), store_id, "q", _VECTOR, embedder)
        assert caught.value.status_code == 429
    assert (world.pages, client.opened, embedder.calls) == (0, 0, 0)


@pytest.mark.asyncio
async def test_every_search_counts_once_against_the_callers_limit_an_empty_one_included() -> None:
    embedder = _Embedder()
    await _search(_Client(hits=[_hit()])).search(_caller(), _STORE, "q", _VECTOR, embedder)
    await _search(_Client(), _World(live=set())).search(_caller(), _STORE, "q", _VECTOR, embedder)
    assert embedder.admitted == 2


@pytest.mark.asyncio
async def test_a_refusal_made_before_the_query_is_sent_opens_no_database() -> None:
    client, embedder = _Client(hits=[_hit()]), _Embedder()
    embedder.refuse_with = HTTPException(status_code=402, detail="over budget")
    with pytest.raises(HTTPException, match="over budget"):
        await _search(client).search(_caller(), _STORE, "q", _VECTOR, embedder)
    assert client.opened == 0


@pytest.mark.asyncio
async def test_time_spent_on_otaris_own_records_is_not_the_databases(monkeypatch: pytest.MonkeyPatch) -> None:
    """The deadline is 0.2 seconds and the check of the hits takes longer, which is no fault of the database."""
    real = _World.live_among

    async def slow(self: _World, file_ids: Collection[str], *, workspace_id: uuid.UUID) -> set[str]:
        await asyncio.sleep(0.3)
        return await real(self, file_ids, workspace_id=workspace_id)

    monkeypatch.setattr(_World, "live_among", slow)
    result = await _search(_Client(hits=[_hit()]), timeout=0.2).search(_caller(), _STORE, "q", _VECTOR, _Embedder())
    assert [hit.file_id for hit in result.hits] == ["file-1"]


def _many(count: int) -> tuple[_World, _Client]:
    generations = {f"file-{n:05}": uuid.uuid4() for n in range(count)}
    world = _World(
        published={(_STORE, file_id): (1, generation) for file_id, generation in generations.items()},
        live=set(generations),
    )
    return world, _Client(hits=[_hit(file_id, generation) for file_id, generation in list(generations.items())[:5]])


@pytest.mark.parametrize(("over", "named"), [(0, True), (1, False)])
@pytest.mark.asyncio
async def test_files_are_named_up_to_the_limit_and_not_past_it(over: int, named: bool) -> None:
    world, client = _many(search_module.MAX_GENERATIONS + over)
    result = await _search(client, world).search(_caller(), _STORE, "q", _DOCS, _Embedder())
    assert len(result.hits) == 5
    (asked,) = client.filters
    assert (asked is not None) == named
    if named:
        assert len(asked.values) == search_module.MAX_GENERATIONS


@pytest.mark.parametrize(("examined", "named"), [(5, True), (6, False)])
@pytest.mark.asyncio
async def test_a_store_with_more_files_than_a_search_examines_is_searched_without_naming_them(
    monkeypatch: pytest.MonkeyPatch, examined: int, named: bool
) -> None:
    """Counted over every file read, so files that do not match or are no longer served use it up too."""
    monkeypatch.setattr(search_module, "MAX_FILES_EXAMINED", 6)
    monkeypatch.setattr(search_module, "_FILES_PAGE", 2)
    world, client = _many(examined)
    world.live = {"file-00000", "file-00001"}
    world.attributes = {"file-00001": {"team": "sales"}}
    result = await _search(client, world).search(_caller(), _STORE, "q", _DOCS, _Embedder())
    assert [hit.file_id for hit in result.hits] == ["file-00000"]
    assert (client.filters[0] is not None) == named
    assert world.pages == 3


@pytest.mark.asyncio
async def test_a_missing_model_is_not_logged_as_a_warning_on_every_search(caplog: pytest.LogCaptureFixture) -> None:
    embedder = _Embedder()
    embedder.resolvable = False
    with pytest.raises(VectorStoreModelUnavailableError):
        await _search(_Client()).search(_caller(), _STORE, "q", _VECTOR, embedder)
    assert [record for record in caplog.records if record.levelno >= logging.INFO] == []


@pytest.mark.asyncio
async def test_each_page_of_files_is_read_in_a_block_of_its_own(monkeypatch: pytest.MonkeyPatch) -> None:
    """A block holds a database connection, which other requests wait for."""
    monkeypatch.setattr(search_module, "_FILES_PAGE", 2)
    world, client = _many(5)
    per_block: list[int] = []

    class Unit:
        async def __aenter__(self) -> None:
            per_block.append(-world.pages)

        async def __aexit__(self, *_: object) -> None:
            per_block[-1] += world.pages

    search = _search(client, world)
    monkeypatch.setattr(search, "_uow", Unit())
    result = await search.search(_caller(), _STORE, "q", _DOCS, _Embedder())
    assert len(result.hits) == 5
    # The last block re-checks what the database returned.
    assert per_block == [1, 1, 1, 0]


@pytest.mark.parametrize(
    ("store", "raised"),
    [({"gone": True}, VectorStoreNotFoundError), ({"removing_at": 1}, VectorStoreBeingRemovedError)],
)
@pytest.mark.asyncio
async def test_a_store_lost_between_two_pages_of_files_is_refused_uncharged(
    monkeypatch: pytest.MonkeyPatch, store: dict[str, Any], raised: type[Exception]
) -> None:
    monkeypatch.setattr(search_module, "_FILES_PAGE", 2)
    world, client = _many(5)
    embedder = _Embedder()
    real = _World.live_among

    async def then_lost(self: _World, file_ids: Collection[str], *, workspace_id: uuid.UUID) -> set[str]:
        found = await real(self, file_ids, workspace_id=workspace_id)
        self.store = store
        return found

    monkeypatch.setattr(_World, "live_among", then_lost)
    with pytest.raises(raised):
        await _search(client, world).search(_caller(), _STORE, "q", _DOCS, embedder)
    assert (world.pages, client.opened, embedder.calls) == (1, 0, 0)


@pytest.mark.asyncio
async def test_an_unexpected_error_from_the_database_client_names_only_its_kind(
    caplog: pytest.LogCaptureFixture,
) -> None:
    embedder = _Embedder()
    client = _Client(capabilities_fail_with=RuntimeError("https://secret.example refused"))
    with pytest.raises(VectorDatabaseUnavailableError) as caught:
        await _search(client).search(_caller(), _STORE, "q", SearchOptions(), embedder)
    assert "secret.example" not in str(caught.value) + caplog.text
    assert "RuntimeError" in caplog.text
    assert embedder.calls == 0


class _Clock:
    """Moves on only while Otari's records are read: ``per_page`` for each page of files, ``per_check`` for each
    check of what the database returned."""

    def __init__(self, world: _World, per_page: float, per_check: float = 0.0) -> None:
        self._world = world
        self._per_page = per_page
        self._per_check = per_check

    def __call__(self) -> float:
        return self._world.pages * self._per_page + self._world.checks * self._per_check


@pytest.mark.parametrize(("per_page", "named", "pages"), [(0.33, True, 4), (0.34, False, 3)])
@pytest.mark.asyncio
async def test_reading_the_files_stops_once_its_time_is_spent_and_the_search_still_serves_only_live_matches(
    monkeypatch: pytest.MonkeyPatch, per_page: float, named: bool, pages: int
) -> None:
    """Six files, two a page. The third page ends at 0.99 seconds, so a fourth finds the walk done, or at 1.02,
    past the 1-second budget, which ends the walk there."""
    monkeypatch.setattr(search_module, "_FILES_PAGE", 2)
    world, client = _many(6)
    world.live = {"file-00000", "file-00001", "file-00002", "file-00003", "file-00004"}
    world.attributes = {"file-00001": {"team": "sales"}, "file-00004": {"team": "sales"}}
    client.collections[_COLLECTION] = [
        _hit(file_id, generation) for (_store, file_id), (_v, generation) in sorted(world.published.items())
    ]
    result = await _search(client, world, clock=_Clock(world, per_page)).search(
        _caller(), _STORE, "q", _DOCS, _Embedder()
    )
    assert [hit.file_id for hit in result.hits] == ["file-00000", "file-00002", "file-00003"]
    assert result.incomplete is False
    assert (client.filters[0] is not None) == named
    assert world.pages == pages


@pytest.mark.asyncio
async def test_a_store_read_within_its_time_is_searched_as_before() -> None:
    world, client = _many(5)
    result = await _search(client, world, clock=_Clock(world, 0.99)).search(_caller(), _STORE, "q", _DOCS, _Embedder())
    assert client.filters[0] is not None
    assert len(result.hits) == 5
    assert world.pages == 1


@pytest.mark.parametrize(("per_check", "rounds"), [(0.49, 3), (0.5, 2)])
@pytest.mark.asyncio
async def test_checking_what_the_database_returned_stops_asking_for_more_once_its_time_is_spent(
    per_check: float, rounds: int
) -> None:
    """Each round finds only chunks of files Otari does not serve, so without a bound it would run all three."""
    world = _World()
    ghosts = [_hit(f"ghost-{n:03}", score=0.9) for n in range(300)]
    client = _Client(hits=[*ghosts, _hit("file-1", score=0.1)])
    result = await _search(client, world, clock=_Clock(world, 0.0, per_check)).search(
        _caller(), _STORE, "q", SearchOptions(mode="vector", max_num_results=1), _Embedder()
    )
    assert world.checks == rounds
    assert result.hits == []
    assert result.incomplete is True


@pytest.mark.asyncio
async def test_a_page_counts_only_the_time_spent_inside_its_block(monkeypatch: pytest.MonkeyPatch) -> None:
    """Waiting for a connection is not reading: here the clock moves only while a block is being opened."""
    monkeypatch.setattr(search_module, "_FILES_PAGE", 2)
    world, client = _many(6)
    waited = [0.0]

    class Unit:
        async def __aenter__(self) -> None:
            waited[0] += 10.0

        async def __aexit__(self, *_: object) -> None:
            return None

    search = _search(client, world, clock=lambda: waited[0])
    monkeypatch.setattr(search, "_uow", Unit())
    await search.search(_caller(), _STORE, "q", _DOCS, _Embedder())
    assert client.filters[0] is not None
    assert world.pages == 4


@pytest.mark.parametrize(
    ("change", "incomplete"),
    [("replaced", True), ("detached", False), ("nothing", False)],
)
@pytest.mark.asyncio
async def test_a_named_file_replaced_while_the_query_is_embedded_makes_the_page_incomplete_even_with_no_old_hit(
    change: str, incomplete: bool
) -> None:
    """The replaced file's old chunks are gone by the time the database is asked, so no hit of it comes back."""
    world, embedder = _World(), _Embedder()
    world.published[(_STORE, "file-2")] = (1, uuid.uuid4())
    world.live.add("file-2")
    client = _Client(hits=[_hit("file-2", world.published[(_STORE, "file-2")][1])])

    def meanwhile() -> None:
        if change == "replaced":
            world.published[(_STORE, "file-1")] = (1, uuid.uuid4())
        elif change == "detached":
            del world.published[(_STORE, "file-1")]

    embedder.meanwhile = meanwhile
    result = await _search(client, world).search(
        _caller(), _STORE, "q", SearchOptions(mode="vector", max_num_results=5), embedder
    )
    assert [hit.file_id for hit in result.hits] == ["file-2"]
    assert client.filters[0] is not None
    assert result.incomplete is incomplete


def _database_seconds(mode: str) -> float:
    return REGISTRY.get_sample_value("gateway_vector_store_search_database_seconds_count", {"mode": mode}) or 0.0


@pytest.mark.asyncio
async def test_a_failure_after_auto_falls_back_to_vector_search_is_counted_as_vector_everywhere() -> None:
    client = _Client(
        hits=[_hit()],
        hybrid_fails_with=KeywordIndexError("qdrant", 400, "keyword_index_missing"),
        fail_with=ProviderError("qdrant", None, "network"),
    )
    before = _searches("failed", "vector"), _searches("failed", "hybrid"), _database_seconds("vector")
    with pytest.raises(VectorDatabaseUnavailableError):
        await _search(client).search(_caller(), _STORE, "q", SearchOptions(), _Embedder())
    after = _searches("failed", "vector"), _searches("failed", "hybrid"), _database_seconds("vector")
    assert after == (before[0] + 1, before[1], before[2] + 1)


@pytest.mark.asyncio
async def test_auto_with_a_score_threshold_runs_vector_search_without_asking_what_the_database_can_do() -> None:
    client = _Client(hits=[_hit()], capabilities_fail_with=ProviderError("qdrant", None, "network"))
    options = SearchOptions(score_threshold=0.5)
    result = await _search(client).search(_caller(), _STORE, "q", options, _Embedder())
    assert result.mode == "vector"
    for mode in ("auto", "hybrid"):
        with pytest.raises(VectorDatabaseUnavailableError):
            await _search(client).search(_caller(), _STORE, "q", SearchOptions(mode=mode), _Embedder())


@pytest.mark.parametrize("value", [float("inf"), float("nan"), 0.0])
def test_the_search_timeout_is_a_finite_positive_number(value: float) -> None:
    with pytest.raises(ValueError, match="vector_store_search_timeout_sec"):
        GatewayConfig(database_url="sqlite+aiosqlite:///:memory:", vector_store_search_timeout_sec=value)
