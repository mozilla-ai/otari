"""``VectorStoreSearch.search`` called directly, as the file search tool will: scopes, and the usage it reports.

The repositories, the Unit of Work and the database client are stand-ins, so each
test picks where the search fails and reads what the caller is told it was charged.
"""

import asyncio
import logging
import re
import uuid
from collections.abc import Collection, Sequence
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
    KeywordIndexError,
    NotFoundError,
    ProviderError,
    ProviderTimeoutError,
)
from gateway.core.config import GatewayConfig
from gateway.exceptions.vector_stores_exceptions import (
    FileReadingRequiredError,
    InferenceRequiredError,
    QueryEmbeddingEmptyError,
    VectorDatabaseTimeoutError,
    VectorDatabaseUnavailableError,
    VectorStoreIndexMismatchError,
    VectorStoreSearchRefusedError,
)
from gateway.metrics import REGISTRY
from gateway.schemas.vector_stores import ComparisonFilter, CompoundFilter
from gateway.services.vector_stores import (
    EmbeddedQuery,
    QueryEmbeddingUsage,
    SearchOptions,
    StoreCaller,
    VectorStoreSearch,
)
from gateway.services.vector_stores import _search as search_module

_USAGE = QueryEmbeddingUsage(model="openai:text-embedding-3-small", prompt_tokens=7, cost_usd=Decimal("0.000001"))
_STORE = "vs_1"
_COLLECTION = "otari_vs_1_v1"
_JOB = uuid.uuid4()


def _matches(search_filter: Any, metadata: dict[str, Any]) -> bool:
    if search_filter.op == "eq":
        return bool(metadata.get(search_filter.key) == search_filter.value)
    if search_filter.op == "in":
        return metadata.get(search_filter.key) in search_filter.values
    clauses = [_matches(clause, metadata) for clause in search_filter.clauses]
    return all(clauses) if search_filter.op == "and" else any(clauses)


def _hit(file_id: str = "file-1", job: uuid.UUID = _JOB, score: float = 0.8, **metadata: Any) -> Hit:
    return Hit(
        id=f"{file_id}-{score}",
        score=score,
        text=f"text of {file_id}",
        metadata={"file_id": file_id, "ingestion_id": str(job), **metadata},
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
        self.searched = 0
        self.hybrid_calls = 0
        self.closed = False

    async def aclose(self) -> None:
        if self.stall_on_close:
            await asyncio.sleep(3600)
        self.closed = True

    async def capabilities(self) -> frozenset[Capability]:
        if self.capabilities_fail_with is not None:
            raise self.capabilities_fail_with
        return frozenset(Capability)

    async def search(self, collection: str, vector: list[float], *, limit: int, filter: Any = None) -> list[Hit]:
        self.searched += 1
        if self.stall:
            await asyncio.sleep(3600)
        if self.fail_with is not None:
            raise self.fail_with
        if collection not in self.collections:
            raise NotFoundError("qdrant", 404)
        hits = [hit for hit in self.collections[collection] if filter is None or _matches(filter, hit.metadata)]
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
        return self.client


class _Embedder:
    def __init__(self, vector: list[float] | None = None, fail_with: Exception | None = None) -> None:
        self.vector = [1.0, 0.0] if vector is None else vector
        self.fail_with = fail_with
        self.calls = 0

    async def embed_query(self, model: str, text: str) -> EmbeddedQuery:
        self.calls += 1
        if self.fail_with is not None:
            raise self.fail_with
        return EmbeddedQuery(vector=self.vector, usage=_USAGE)


@dataclass
class _World:
    """Otari's records: the store, its jobs, its files and which files the Files API still serves.

    ``jobs`` maps a job to the store and file it ingested; ``attached`` maps a store and file to the index
    version the file completed on.
    """

    jobs: dict[uuid.UUID, tuple[str, str]] = field(default_factory=lambda: {_JOB: (_STORE, "file-1")})
    attached: dict[tuple[str, str], int] = field(default_factory=lambda: {(_STORE, "file-1"): 1})
    live: set[str] = field(default_factory=lambda: {"file-1"})
    index_version: int = 1

    def repositories(self) -> Any:
        store = SimpleNamespace(
            id=_STORE,
            workspace_id=uuid.uuid4(),
            connection_id=None,
            collection_created=True,
            collection_name=_COLLECTION,
            index_version=self.index_version,
            embedding_model="openai:text-embedding-3-small",
            embedding_dimension=2,
        )

        async def in_workspace(store_id: str, workspace_id: uuid.UUID) -> Any:
            return store if store_id == _STORE else None

        async def completed_file_ids(store_id: str, index_version: int, *, after: str | None, limit: int) -> list[str]:
            ids = sorted(
                file_id
                for (owner, file_id), version in self.attached.items()
                if owner == store_id and version == index_version and (after is None or file_id > after)
            )
            return ids[:limit]

        async def succeeded_among(store_id: str, job_ids: Any) -> dict[uuid.UUID, str]:
            return {job: file_id for job, (owner, file_id) in self.jobs.items() if owner == store_id and job in job_ids}

        async def completed_among(store_id: str, file_ids: Any, index_version: int) -> dict[str, Any]:
            return {
                file_id: SimpleNamespace(attributes={"team": "docs"})
                for (owner, file_id), version in self.attached.items()
                if owner == store_id and file_id in file_ids and version == index_version
            }

        return SimpleNamespace(
            stores=SimpleNamespace(in_workspace=in_workspace),
            files=SimpleNamespace(completed_file_ids=completed_file_ids, completed_among=completed_among),
            jobs=SimpleNamespace(succeeded_among=succeeded_among),
            connections=None,
        )

    async def live_among(self, file_ids: Collection[str]) -> set[str]:
        return set(file_ids) & self.live


def _search(
    client: _Client, world: _World | None = None, *, timeout: float = 30.0, database: bool = True
) -> VectorStoreSearch:
    world = world or _World()
    settings: dict[str, Any] = {"vector_store_search_timeout_sec": timeout}
    if database:
        settings |= {"vector_store_database_provider": "qdrant", "vector_store_database_url": "http://localhost:6333"}
    config = GatewayConfig(database_url="sqlite+aiosqlite:///:memory:", **settings)
    return VectorStoreSearch(
        cast(Any, _Unit()),
        world.repositories(),
        config=config,
        databases=cast(Any, _Opener(client)),
        files=world,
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
                        ComparisonFilter(key="score", type="eq", value=0.5),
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
        jobs={_JOB: (_STORE, "file-1"), (gone := uuid.uuid4()): (_STORE, "file-2")},
        attached={(_STORE, "file-1"): 1, (_STORE, "file-2"): 1},
        live={"file-1"},
    )
    client = _Client(hits=[_hit("file-2", gone, 0.9), _hit("file-1", _JOB, 0.5)])
    result = await _search(client, world).search(_caller(), _STORE, "q", _VECTOR, _Embedder())
    assert [hit.file_id for hit in result.hits] == ["file-1"]
    assert result.dropped == 1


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
    world = _World(attached={(_STORE, "file-1"): 0})
    embedder = _Embedder()
    result = await _search(_Client(hits=[_hit()]), world).search(_caller(), _STORE, "q", _VECTOR, embedder)
    assert result.hits == []
    assert embedder.calls == 0


@pytest.mark.asyncio
async def test_a_chunk_claimed_by_a_succeeded_job_of_another_store_is_not_served() -> None:
    other = uuid.uuid4()
    world = _World(jobs={_JOB: (_STORE, "file-1"), other: ("vs_2", "file-1")})
    client = _Client(hits=[_hit("file-1", other, 0.9), _hit("file-1", _JOB, 0.4)])
    result = await _search(client, world).search(_caller(), _STORE, "q", _VECTOR, _Embedder())
    assert [hit.score for hit in result.hits] == [0.4]


@pytest.mark.asyncio
async def test_the_filter_reaches_the_database() -> None:
    world = _World(
        jobs={_JOB: (_STORE, "file-1"), (job2 := uuid.uuid4()): (_STORE, "file-2")},
        attached={(_STORE, "file-1"): 1, (_STORE, "file-2"): 1},
        live={"file-1", "file-2"},
    )
    client = _Client(hits=[_hit("file-2", job2, 0.9, team="sales"), _hit("file-1", _JOB, 0.5, team="docs")])
    options = SearchOptions(mode="vector", filters=ComparisonFilter(key="team", type="eq", value="docs"))
    result = await _search(client, world).search(_caller(), _STORE, "q", options, _Embedder())
    assert [hit.file_id for hit in result.hits] == ["file-1"]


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
    monkeypatch.setattr(search_module, "_CLOSE_SECONDS", 0.05)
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
    before = _searches("refused", "vector")
    with pytest.raises(HTTPException):
        await _search(_Client()).search(_caller(), _STORE, "q", _VECTOR, _Embedder(fail_with=refusal))
    assert _searches("refused", "vector") == before + 1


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
