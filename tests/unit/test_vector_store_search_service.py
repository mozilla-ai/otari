"""``VectorStoreSearch.search`` called directly, as the file search tool will: scopes, and the usage it reports.

The repositories, the Unit of Work and the database client are stand-ins, so each
test picks where the search fails and reads what the caller is told it was charged.
"""

import re
import uuid
from collections.abc import Sequence
from decimal import Decimal
from types import SimpleNamespace, TracebackType
from typing import Any, cast

import pytest

from any_vector import Capability, Hit, NotFoundError, ProviderError, ProviderTimeoutError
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
from gateway.schemas.vector_stores import ComparisonFilter, CompoundFilter
from gateway.services.vector_stores import (
    EmbeddedQuery,
    QueryEmbeddingUsage,
    SearchOptions,
    StoreCaller,
    VectorStoreSearch,
)

_USAGE = QueryEmbeddingUsage(model="openai:text-embedding-3-small", prompt_tokens=7, cost_usd=Decimal("0.000001"))
_JOB = uuid.uuid4()


class _Unit:
    async def __aenter__(self) -> "_Unit":
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None


class _Client:
    def __init__(self, *, fail_with: Exception | None = None, hits: Sequence[Hit] = ()) -> None:
        self.fail_with = fail_with
        self.hits = list(hits)
        self.searched = 0

    async def __aenter__(self) -> "_Client":
        return self

    async def __aexit__(self, *exc: type[BaseException] | BaseException | TracebackType | None) -> None:
        return None

    async def capabilities(self) -> frozenset[Capability]:
        return frozenset(Capability)

    async def search(self, collection: str, vector: list[float], *, limit: int, filter: Any = None) -> list[Hit]:
        self.searched += 1
        if self.fail_with is not None:
            raise self.fail_with
        return self.hits[:limit]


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


def _repositories() -> Any:
    store = SimpleNamespace(
        id="vs_1",
        workspace_id=uuid.uuid4(),
        connection_id=None,
        collection_created=True,
        collection_name="otari_vs_1_v1",
        index_version=1,
        embedding_model="openai:text-embedding-3-small",
    )

    async def in_workspace(store_id: str, workspace_id: uuid.UUID) -> Any:
        return store

    async def any_completed(store_id: str) -> bool:
        return True

    async def succeeded_among(store_id: str, job_ids: Any) -> dict[uuid.UUID, str]:
        return {_JOB: "file-1"} if _JOB in job_ids else {}

    async def completed_among(store_id: str, file_ids: Any, index_version: int) -> dict[str, Any]:
        return {"file-1": SimpleNamespace(attributes={"team": "docs"})} if "file-1" in file_ids else {}

    return SimpleNamespace(
        stores=SimpleNamespace(in_workspace=in_workspace),
        files=SimpleNamespace(any_completed=any_completed, completed_among=completed_among),
        jobs=SimpleNamespace(succeeded_among=succeeded_among),
        connections=None,
    )


def _search(client: _Client) -> VectorStoreSearch:
    config = GatewayConfig(
        database_url="sqlite+aiosqlite:///:memory:",
        vector_store_database_provider="qdrant",
        vector_store_database_url="http://localhost:6333",
    )
    return VectorStoreSearch(cast(Any, _Unit()), _repositories(), config=config, databases=cast(Any, _Opener(client)))


def _caller(**fields: Any) -> StoreCaller:
    return StoreCaller(workspace_id=uuid.uuid4(), user_id="u", may_read_files=True, **fields)


_VECTOR = SearchOptions(mode="vector")


@pytest.mark.asyncio
async def test_a_served_search_reports_its_usage() -> None:
    hit = Hit(id="c1", score=0.8, text="text", metadata={"file_id": "file-1", "ingestion_id": str(_JOB)})
    result = await _search(_Client(hits=[hit])).search(_caller(), "vs_1", "q", _VECTOR, _Embedder())
    assert result.usage == _USAGE
    assert [h.file_id for h in result.hits] == ["file-1"]


@pytest.mark.asyncio
async def test_a_collection_found_missing_after_embedding_still_reports_the_usage() -> None:
    result = await _search(_Client(fail_with=NotFoundError("qdrant", 404))).search(
        _caller(), "vs_1", "q", _VECTOR, _Embedder()
    )
    assert result.hits == []
    assert result.usage == _USAGE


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
        await _search(_Client(fail_with=error)).search(_caller(), "vs_1", "q", _VECTOR, _Embedder())
    assert VectorStoreSearch.charged_usage(caught.value) == _USAGE


@pytest.mark.asyncio
async def test_a_shape_mismatch_after_embedding_carries_what_was_charged() -> None:
    from any_vector import DimensionMismatchError  # noqa: PLC0415

    with pytest.raises(VectorStoreIndexMismatchError) as caught:
        await _search(_Client(fail_with=DimensionMismatchError("qdrant", 400))).search(
            _caller(), "vs_1", "q", _VECTOR, _Embedder()
        )
    assert VectorStoreSearch.charged_usage(caught.value) == _USAGE


@pytest.mark.asyncio
async def test_an_embedding_error_passes_through_untouched_and_nothing_is_searched() -> None:
    client = _Client()
    with pytest.raises(ValueError, match="sdk"):
        await _search(client).search(_caller(), "vs_1", "q", _VECTOR, _Embedder(fail_with=ValueError("sdk")))
    assert client.searched == 0


@pytest.mark.asyncio
async def test_an_empty_vector_is_an_upstream_failure_that_carries_the_charge() -> None:
    client = _Client()
    with pytest.raises(QueryEmbeddingEmptyError) as caught:
        await _search(client).search(_caller(), "vs_1", "q", _VECTOR, _Embedder(vector=[]))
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
            StoreCaller(workspace_id=uuid.uuid4(), user_id="u", **fields), "vs_1", "q", _VECTOR, embedder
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
