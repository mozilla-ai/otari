"""Vector store search end to end: the route, the embeddings scaffold and the bookkeeping on Postgres.

The tenant's database is a fake that ranks points by cosine similarity and
evaluates any-vector's filters; any-llm's embedding call is patched. Everything
between is real: the scopes, the store lookup, the budget and the usage row the
query's embedding writes, and the check of each hit against the published generations. Files
and jobs are written to the database directly, as ingestion would leave them,
so a test can put a failed file's chunks beside a completed file's.
"""

from __future__ import annotations

import logging
import math
import re
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest
from any_llm.types.completion import CreateEmbeddingResponse, Embedding, Usage
from fastapi.testclient import TestClient
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from any_vector import (
    And,
    AnyVector,
    AuthenticationError,
    Capability,
    CapabilityNotSupportedError,
    DimensionMismatchError,
    Eq,
    Filter,
    Hit,
    In,
    KeywordIndexError,
    NotFoundError,
    Or,
    Point,
    ProviderError,
    ProviderTimeoutError,
    in_,
)
from any_vector.providers.qdrant import PREFETCH_FACTOR, PREFETCH_MIN
from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.adapters.rate_limit_store_adapter import InMemoryRateLimitStore
from gateway.api.deps.vector_stores import get_vector_database_opener
from gateway.api.routes import _passthrough
from gateway.core.config import API_ROOT
from gateway.models.api_keys import APIKey
from gateway.models.files import FileObject, new_file_id
from gateway.models.tenancy import Organization, Workspace
from gateway.models.usage import UsageLog
from gateway.models.users import User
from gateway.models.vector_stores import (
    VectorDatabaseConnection,
    VectorStore,
    VectorStoreFile,
    VectorStoreFilePublication,
    VectorStoreJob,
)
from gateway.rate_limit import UserRateLimiter
from gateway.repositories.vector_stores.vector_store_file_repository import VectorStoreFileRepository
from gateway.repositories.vector_stores.vector_store_repository import VectorStoreRepository
from gateway.services.secret_box import generate_secret_key
from gateway.services.vector_stores import ResolvedDatabase
from gateway.services.vector_stores import _search as _search_module
from gateway.services.vector_stores._search import MAX_FETCH

from ._vector_database_fake import FakeState, FakeVectorDatabase
from .conftest import ALL_KEY_SCOPES

_STORES = f"{API_ROOT}/vector_stores"
_MODEL = "openai:text-embedding-3-small"
_DIMENSION = 4
_QUERY = "what does the handbook say about parental leave"
_QUERY_VECTOR = [1.0, 0.0, 0.0, 0.0]
_WORD = re.compile(r"[a-z]+")


def _vector_at(similarity: float) -> list[float]:
    """A unit vector whose cosine similarity with the query vector is ``similarity``."""
    return [similarity, math.sqrt(max(0.0, 1.0 - similarity * similarity)), 0.0, 0.0]


def _matches(metadata: dict[str, Any], condition: Filter) -> bool:
    if isinstance(condition, Eq):
        value = metadata.get(condition.key)
        return type(value) is type(condition.value) and value == condition.value
    if isinstance(condition, In):
        value = metadata.get(condition.key)
        return any(type(value) is type(item) and value == item for item in condition.values)
    if isinstance(condition, And):
        return all(_matches(metadata, clause) for clause in condition.clauses)
    assert isinstance(condition, Or)
    return any(_matches(metadata, clause) for clause in condition.clauses)


def _keys(condition: Filter) -> set[str]:
    if isinstance(condition, And | Or):
        return {key for clause in condition.clauses for key in _keys(clause)}
    return {condition.key}


@dataclass
class SearchState(FakeState):
    # Every search the database ran: which kind, the limit asked and the filter.
    searches: list[tuple[str, int, Filter | None]] = field(default_factory=list)
    # Raised by the next searches instead of answering.
    search_error: Exception | None = None
    strict: bool = False
    # Raised by hybrid searches only, as a collection with no scoring keyword index would.
    hybrid_error: Exception | None = None


class SearchFakeDatabase(FakeVectorDatabase):
    _state: SearchState

    def _ranked(self, collection: str, vector: list[float], filter: Filter | None) -> list[Hit]:
        points = self._collection(collection)
        if self._state.strict and filter is not None:
            # As Qdrant does in strict mode: no filter on a key the collection does not index.
            if unindexed := _keys(filter) - self._state.indexes.get(collection, set()):
                raise ProviderError("fake", 400, f"unindexed_{sorted(unindexed)[0]}")
        if self._state.search_error is not None:
            raise self._state.search_error
        norm = math.sqrt(sum(x * x for x in vector))
        hits = []
        for point in points.values():
            if filter is not None and not _matches(point.metadata, filter):
                continue
            score = sum(a * b for a, b in zip(vector, point.vector, strict=True)) / norm
            hits.append(Hit(id=point.id, score=score, text=point.text, metadata=point.metadata))
        return sorted(hits, key=lambda hit: hit.score, reverse=True)

    async def _search(self, collection: str, vector: list[float], limit: int, filter: Filter | None) -> list[Hit]:
        self._state.searches.append(("vector", limit, filter))
        return self._ranked(collection, vector, filter)[:limit]

    async def _hybrid_search(
        self, collection: str, vector: list[float], query: str, limit: int, filter: Filter | None
    ) -> list[Hit]:
        """As Qdrant does it: each side prefetches its own candidates, fused by reciprocal rank.

        The keyword side ranks by how many of the query's words a chunk holds. Since each side's
        candidates depend on the limit, the fused order can change with the limit, as on a real server.
        """
        self._state.searches.append(("hybrid", limit, filter))
        if self._state.hybrid_error is not None:
            raise self._state.hybrid_error
        candidates = max(limit * PREFETCH_FACTOR, PREFETCH_MIN)
        by_vector = self._ranked(collection, vector, filter)
        words = set(_WORD.findall(query.lower()))
        overlap = {hit.id: len(words & set(_WORD.findall(hit.text.lower()))) for hit in by_vector}
        by_keyword = sorted((hit for hit in by_vector if overlap[hit.id]), key=lambda hit: -overlap[hit.id])
        fused: dict[str, float] = {}
        hits: dict[str, Hit] = {}
        for side in (by_vector[:candidates], by_keyword[:candidates]):
            for rank, hit in enumerate(side, 1):
                fused[hit.id] = fused.get(hit.id, 0.0) + 1 / (60 + rank)
                hits[hit.id] = hit
        order = sorted(fused, key=lambda point_id: -fused[point_id])[:limit]
        return [hits[point_id].model_copy(update={"score": fused[point_id]}) for point_id in order]


@dataclass
class SearchFakeDatabases:
    state: SearchState = field(default_factory=SearchState)

    def open(self, database: ResolvedDatabase) -> AnyVector:
        self.state.opened.append(database)
        capabilities = None if database.capabilities is None else list(database.capabilities)
        return SearchFakeDatabase(
            self.state, api_base=database.api_base, api_key=database.api_key, capabilities=capabilities
        )


class Embeddings:
    """Stands in for any-llm's embedding call, recording every input it embedded."""

    def __init__(self) -> None:
        self.inputs: list[list[str]] = []
        self.models: list[str] = []
        self.dimensions: list[int | None] = []
        # Runs while the query is being embedded: what happens to the store in the meantime.
        self.meanwhile: Callable[[], None] | None = None

    async def __call__(self, **kwargs: Any) -> CreateEmbeddingResponse:
        inputs = kwargs["inputs"]
        self.inputs.append([inputs] if isinstance(inputs, str) else list(inputs))
        self.models.append(kwargs["model"])
        self.dimensions.append(kwargs.get("dimensions"))
        if self.meanwhile is not None:
            self.meanwhile()
        return CreateEmbeddingResponse(
            data=[Embedding(embedding=_QUERY_VECTOR, index=0, object="embedding")],
            model="text-embedding-3-small",
            object="list",
            usage=Usage(prompt_tokens=9, total_tokens=9),
        )


@pytest.fixture(autouse=True)
def _secret_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())


@pytest.fixture
def fake_db(client: TestClient, tmp_path: Path) -> Iterator[SearchFakeDatabases]:
    app = cast(Any, client.app)
    app.state.file_store = LocalDirFileStore(str(tmp_path))
    databases = SearchFakeDatabases()
    app.dependency_overrides[get_vector_database_opener] = lambda: databases
    yield databases
    app.dependency_overrides.pop(get_vector_database_opener, None)


@pytest.fixture
def embeddings() -> Iterator[Embeddings]:
    fake = Embeddings()
    with patch("gateway.api.routes.embeddings.aembedding", new=fake):
        yield fake


@pytest.fixture
def workspace_id(api_key_obj: dict[str, Any], test_db: Session) -> str:
    key = test_db.get(APIKey, api_key_obj["id"])
    assert key is not None and key.workspace_id is not None
    return str(key.workspace_id)


def _connect(client: TestClient, headers: dict[str, str], workspace_id: str, dimension: int | None) -> None:
    response = client.put(
        f"{API_ROOT}/workspaces/{workspace_id}/vector-database",
        json={
            "provider": "qdrant",
            "api_base": "https://1.1.1.1:6333",
            "api_key": "qdrant-fake-secret-1234",
            "default_embedding_model": _MODEL,
            "default_embedding_dimension": dimension,
        },
        headers=headers,
    )
    assert response.status_code == 200, response.text


@pytest.fixture
def store(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: SearchFakeDatabases,
) -> str:
    """A store whose collection exists in the fake database."""
    _connect(client, master_key_header, workspace_id, _DIMENSION)
    created = client.post(_STORES, json={"name": "handbook"}, headers=api_key_header)
    assert created.status_code == 200, created.text
    store_id: str = created.json()["id"]
    assert f"otari_{store_id}_v1" in fake_db.state.collections
    return store_id


@dataclass
class Chunk:
    text: str
    similarity: float
    metadata: dict[str, Any] = field(default_factory=dict)


def _add_file(
    test_db: Session,
    databases: SearchFakeDatabases,
    store_id: str,
    chunks: list[Chunk],
    *,
    status: str = "completed",
    job_status: str = "succeeded",
    attributes: dict[str, Any] | None = None,
    filename: str = "handbook.txt",
    file_id: str | None = None,
    owner: str | None = None,
) -> tuple[str, uuid.UUID]:
    """A file attached to the store, one ingestion job, and its chunks in the database, as ingestion leaves them.

    Returns the file's id and the generation its chunks carry, published when the file is ``completed``.

    The file is uploaded by a key of the store's workspace, as the Files API records it.
    """
    file_id = file_id or new_file_id()
    generation = uuid.uuid4()
    store = test_db.get(VectorStore, store_id)
    assert store is not None
    store.embedding_target = _MODEL
    owner = (
        owner
        or test_db.execute(
            select(APIKey.user_id)
            .where(APIKey.workspace_id == store.workspace_id, APIKey.user_id.is_not(None))
            .limit(1)
        ).scalar_one()
    )
    test_db.add(
        FileObject(
            id=file_id,
            user_id=owner,
            workspace_id=store.workspace_id,
            filename=filename,
            mime_type="text/plain",
            bytes=10,
            storage_ref=f"ref-{file_id}",
        )
    )
    test_db.flush()
    test_db.add(
        VectorStoreFile(
            vector_store_id=store_id,
            file_id=file_id,
            attached_by=owner,
            status=status,
            published_generation=generation if status == "completed" else None,
            attributes=attributes,
            chunking_strategy={"type": "static", "static": {"max_chunk_size_tokens": 400, "chunk_overlap_tokens": 60}},
        )
    )
    test_db.flush()
    test_db.add(VectorStoreJob(generation=generation, vector_store_id=store_id, file_id=file_id, status=job_status))
    test_db.commit()
    _write_chunks(databases, store_id, file_id, generation, chunks, attributes=attributes, filename=filename)
    return file_id, generation


def _write_chunks(
    databases: SearchFakeDatabases,
    store_id: str,
    file_id: str,
    generation: uuid.UUID | str,
    chunks: list[Chunk],
    *,
    attributes: dict[str, Any] | None = None,
    filename: str = "handbook.txt",
    index_version: int = 1,
) -> None:
    collection = databases.state.collections[f"otari_{store_id}_v{index_version}"]
    for index, chunk in enumerate(chunks):
        point_id = f"{file_id}/{generation}/{index}"
        collection[point_id] = Point(
            id=point_id,
            vector=_vector_at(chunk.similarity),
            text=chunk.text,
            metadata={
                **(attributes or {}),
                "file_id": file_id,
                "ingestion_id": str(generation),
                "vector_store_id": store_id,
                "chunk_index": index,
                "filename": filename,
                **chunk.metadata,
            },
        )


def _search(client: TestClient, headers: dict[str, str], store_id: str, **body: Any) -> Any:
    return client.post(f"{_STORES}/{store_id}/search", json={"query": _QUERY, **body}, headers=headers)


def _key(client: TestClient, master_key_header: dict[str, str], **fields: Any) -> dict[str, str]:
    created = client.post(f"{API_ROOT}/keys", json={"key_name": "another", **fields}, headers=master_key_header)
    assert created.status_code == 200, created.text
    return {next(iter(master_key_header)): f"Bearer {created.json()['key']}"}


def _usage_rows(test_db: Session) -> list[UsageLog]:
    test_db.expire_all()
    return list(test_db.execute(select(UsageLog).where(UsageLog.endpoint == "/v1/embeddings")).scalars())


def test_search_returns_one_result_per_chunk_best_first_and_bills_the_query(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    leave, _ = _add_file(
        test_db,
        fake_db,
        store,
        [Chunk("Parental leave is sixteen weeks.", 0.9), Chunk("Leave is requested in the portal.", 0.7)],
        attributes={"team": "people", "year": 2026},
        filename="leave.md",
    )
    travel, _ = _add_file(test_db, fake_db, store, [Chunk("Book travel two weeks ahead.", 0.8)], filename="travel.md")

    response = _search(client, api_key_header, store, search_mode="vector")

    assert response.status_code == 200, response.text
    page = response.json()
    assert page["object"] == "vector_store.search_results.page"
    assert page["search_query"] == [_QUERY]
    assert page["has_more"] is False
    assert page["next_page"] is None
    assert page["search_mode"] == "vector"
    assert page["incomplete"] is False
    assert [(r["file_id"], r["content"][0]["text"]) for r in page["data"]] == [
        (leave, "Parental leave is sixteen weeks."),
        (travel, "Book travel two weeks ahead."),
        (leave, "Leave is requested in the portal."),
    ]
    first = page["data"][0]
    assert first["filename"] == "leave.md"
    assert first["attributes"] == {"team": "people", "year": 2026}
    assert first["content"] == [{"type": "text", "text": "Parental leave is sixteen weeks."}]
    assert first["score"] == pytest.approx(0.9)
    assert page["data"][1]["attributes"] is None

    # The query was embedded once, with the store's model, and billed as the key's own embeddings call.
    assert embeddings.inputs == [[_QUERY]]
    assert embeddings.models == ["text-embedding-3-small"]
    (row,) = _usage_rows(test_db)
    assert row.api_key_id == api_key_obj["id"]
    assert row.prompt_tokens == 9
    assert row.status == "success"


def test_hybrid_runs_where_the_database_supports_it_and_vector_search_otherwise(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk("first", 0.9), Chunk("second", 0.5)])

    hybrid = _search(client, api_key_header, store).json()
    assert hybrid["search_mode"] == "hybrid"
    assert [r["content"][0]["text"] for r in hybrid["data"]] == ["first", "second"]
    # Neither chunk shares a word with the query, so only the vector side ranks them.
    assert hybrid["data"][0]["score"] == pytest.approx(1 / 61)
    assert fake_db.state.searches[-1][0] == "hybrid"

    forced = _search(client, api_key_header, store, search_mode="vector").json()
    assert forced["search_mode"] == "vector"
    assert fake_db.state.searches[-1][0] == "vector"

    fake_db.state.capabilities = frozenset(Capability) - {Capability.HYBRID_SEARCH}
    fallback = _search(client, api_key_header, store).json()
    assert fallback["search_mode"] == "vector"
    assert fake_db.state.searches[-1][0] == "vector"

    embedded = len(embeddings.inputs)
    refused = _search(client, api_key_header, store, search_mode="hybrid")
    assert refused.status_code == 400
    assert "hybrid" in refused.json()["detail"]
    assert len(embeddings.inputs) == embedded


def test_a_keyword_index_that_cannot_serve_falls_back_to_vector_search_unless_hybrid_was_asked(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk("first", 0.9)])
    fake_db.state.hybrid_error = KeywordIndexError("fake", 400, "keyword_index_missing")

    auto = _search(client, api_key_header, store)
    assert auto.status_code == 200, auto.text
    assert auto.json()["search_mode"] == "vector"
    assert [kind for kind, _limit, _filter in fake_db.state.searches] == ["hybrid", "vector"]

    forced = _search(client, api_key_header, store, search_mode="hybrid")
    assert forced.status_code == 409
    assert "keyword_index_missing" in forced.json()["detail"]


@pytest.mark.parametrize("named", [True, False], ids=["live generations named", "too many to name"])
def test_chunks_of_no_published_generation_are_never_served(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    named: bool,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    if not named:
        monkeypatch.setattr(_search_module, "MAX_GENERATIONS", 0)
    good, published = _add_file(test_db, fake_db, store, [Chunk("good one", 0.5), Chunk("good two", 0.4)])
    # A file whose ingestion failed part way, its chunks kept for a resume, scoring above every good chunk.
    _add_file(
        test_db,
        fake_db,
        store,
        [Chunk(f"failed {n}", 0.99 - n / 100) for n in range(5)],
        status="failed",
        job_status="failed",
    )
    # A file still being ingested.
    _add_file(test_db, fake_db, store, [Chunk("running", 0.98)], status="in_progress", job_status="running")
    # Left behind in the completed file by an earlier attempt, or written late by one that was taken over.
    _write_chunks(fake_db, store, good, uuid.uuid4(), [Chunk("stale generation", 0.97)])
    # Claiming a generation published in this store, but for another file.
    _write_chunks(fake_db, store, "file-not-attached", published, [Chunk("wrong file", 0.96)])
    # Written by nobody Otari knows.
    _write_chunks(fake_db, store, good, "not-a-uuid", [Chunk("no generation", 0.95)])

    page = _search(client, api_key_header, store, search_mode="vector", max_num_results=2).json()

    assert [r["content"][0]["text"] for r in page["data"]] == ["good one", "good two"]
    # Unnamed, the first round's four hits were all dropped, so a second, larger round filled the count.
    assert [limit for _kind, limit, _filter in fake_db.state.searches] == ([4] if named else [4, 16])


def test_a_published_generation_counts_only_on_the_stores_index(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    file_id, _ = _add_file(test_db, fake_db, store, [Chunk("only chunk", 0.9)])
    assert len(_search(client, api_key_header, store).json()["data"]) == 1

    row = test_db.get(VectorStoreFile, (store, file_id))
    assert row is not None
    row.index_version = 2
    test_db.commit()
    assert _search(client, api_key_header, store).json()["data"] == []


def _build_next_index(
    test_db: Session, databases: SearchFakeDatabases, store_id: str, file_id: str, chunks: list[Chunk]
) -> uuid.UUID:
    """The file, ready in the store's next index while its own row still names the first."""
    generation = uuid.uuid4()
    databases.state.collections[f"otari_{store_id}_v2"] = {}
    _write_chunks(databases, store_id, file_id, generation, chunks, index_version=2)
    test_db.add(
        VectorStoreFilePublication(
            vector_store_id=store_id,
            file_id=file_id,
            index_version=2,
            generation=generation,
            chunk_count=len(chunks),
            usage_bytes=10,
        )
    )
    test_db.commit()
    return generation


def _switch(test_db: Session, store_id: str) -> None:
    row = test_db.get(VectorStore, store_id)
    assert row is not None
    row.index_version, row.collection_name = 2, f"otari_{store_id}_v2"
    test_db.commit()


@pytest.mark.parametrize("named", [True, False])
def test_a_file_ready_in_the_next_index_is_served_from_it_once_the_store_moves_and_not_before(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
    named: bool,
) -> None:
    if not named:
        monkeypatch.setattr(_search_module, "MAX_GENERATIONS", 0)
    file_id, _ = _add_file(test_db, fake_db, store, [Chunk("first index", 0.9)])
    _build_next_index(test_db, fake_db, store, file_id, [Chunk("next index", 0.9)])

    def texts() -> list[str]:
        response = _search(client, api_key_header, store)
        assert response.status_code == 200, response.text
        return [result["content"][0]["text"] for result in response.json()["data"]]

    assert texts() == ["first index"]
    _switch(test_db, store)
    assert texts() == ["next index"]


@pytest.mark.parametrize("named", [True, False])
def test_a_search_under_way_when_the_store_moves_finishes_on_the_index_it_started_on(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
    named: bool,
) -> None:
    if not named:
        monkeypatch.setattr(_search_module, "MAX_GENERATIONS", 0)
    file_id, _ = _add_file(test_db, fake_db, store, [Chunk("first index", 0.9)])
    _build_next_index(test_db, fake_db, store, file_id, [Chunk("next index", 0.9)])
    embeddings.meanwhile = lambda: _switch(test_db, store)

    page = _search(client, api_key_header, store).json()

    assert [result["content"][0]["text"] for result in page["data"]] == ["first index"]


def test_what_an_earlier_version_published_counts_over_an_older_record_of_the_same_index(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    """An instance of the version before the publications table writes the file's row alone."""
    file_id, _ = _add_file(test_db, fake_db, store, [Chunk("as the file says", 0.9)])
    stale = uuid.uuid4()
    _write_chunks(fake_db, store, file_id, stale, [Chunk("stale", 0.99)])
    test_db.add(
        VectorStoreFilePublication(
            vector_store_id=store, file_id=file_id, index_version=1, generation=stale, chunk_count=1, usage_bytes=5
        )
    )
    test_db.commit()

    page = _search(client, api_key_header, store).json()

    assert [result["content"][0]["text"] for result in page["data"]] == ["as the file says"]


def test_over_fetching_stops_at_its_bound(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    monkeypatch.setattr(_search_module, "MAX_GENERATIONS", 0)
    _add_file(test_db, fake_db, store, [Chunk("buried", 0.1)])
    _add_file(
        test_db,
        fake_db,
        store,
        [Chunk(f"failed {n}", 0.9) for n in range(MAX_FETCH + 20)],
        status="failed",
        job_status="failed",
    )

    page = _search(client, api_key_header, store, search_mode="vector", max_num_results=2).json()

    # The good chunk ranks below the bound, so it is not found, and no round asked past the bound.
    assert page["data"] == []
    assert page["incomplete"] is True
    assert [limit for _kind, limit, _filter in fake_db.state.searches] == [4, 16, MAX_FETCH]


def test_over_fetching_stops_once_the_database_has_nothing_more(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk("one", 0.9)])
    _add_file(test_db, fake_db, store, [Chunk("failed", 0.95)], status="failed", job_status="failed")

    page = _search(client, api_key_header, store, search_mode="vector", max_num_results=5).json()

    assert [r["content"][0]["text"] for r in page["data"]] == ["one"]
    assert [limit for _kind, limit, _filter in fake_db.state.searches] == [10]


def test_score_threshold_drops_weaker_chunks_and_runs_vector_search(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk("strong", 0.8), Chunk("middling", 0.55), Chunk("weak", 0.3)])

    page = _search(client, api_key_header, store, ranking_options={"score_threshold": 0.5}).json()

    assert page["search_mode"] == "vector"
    assert [r["content"][0]["text"] for r in page["data"]] == ["strong", "middling"]
    assert all(r["score"] >= 0.5 for r in page["data"])
    # The database ran out below the threshold, so no second round was asked for.
    assert len(fake_db.state.searches) == 1

    refused = _search(client, api_key_header, store, search_mode="hybrid", ranking_options={"score_threshold": 0.5})
    assert refused.status_code == 400
    assert "score_threshold" in refused.json()["detail"]


def _eq(key: str, value: Any) -> dict[str, Any]:
    return {"type": "eq", "key": key, "value": value}


@pytest.mark.parametrize("named", [True, False], ids=["matching files named", "too many to name"])
def test_a_filter_on_any_kind_of_value_narrows_the_files_searched(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    named: bool,
) -> None:
    if not named:
        monkeypatch.setattr(_search_module, "MAX_GENERATIONS", 0)
    # A collection that refuses a filter on anything it does not index, and indexes no attribute.
    fake_db.state.strict = True
    people, people_generation = _add_file(
        test_db, fake_db, store, [Chunk("people", 0.5)], attributes={"team": "people", "year": 2026, "draft": True}
    )
    sales, _ = _add_file(test_db, fake_db, store, [Chunk("sales", 0.9)], attributes={"team": "sales", "year": 2025})
    ops, _ = _add_file(test_db, fake_db, store, [Chunk("ops", 0.8)], attributes={"team": "ops", "year": "2026"})

    def found(filters: dict[str, Any]) -> list[str]:
        response = _search(client, api_key_header, store, search_mode="vector", filters=filters)
        assert response.status_code == 200, response.text
        return [r["file_id"] for r in response.json()["data"]]

    assert found(_eq("team", "people")) == [people]
    assert fake_db.state.searches[-1][2] == (in_("ingestion_id", [str(people_generation)]) if named else None)
    # The integer 2026 is not the string "2026".
    assert found(_eq("year", 2026)) == [people]
    assert found(_eq("year", "2026")) == [ops]
    assert found(_eq("draft", True)) == [people]
    assert found({"type": "or", "filters": [_eq("year", 2026), {"type": "in", "key": "team", "value": ["sales"]}]}) == [
        sales,
        people,
    ]


def test_a_filter_that_matches_no_file_answers_empty_without_charging(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk("people", 0.5)], attributes={"team": "people"})
    fake_db.state.opened.clear()

    for filters in (_eq("team", "nobody"), _eq("no_such_attribute", "people")):
        response = _search(client, api_key_header, store, filters=filters)
        assert response.status_code == 200, response.text
        assert response.json()["data"] == []
        assert response.json()["search_mode"] is None
        assert response.json()["incomplete"] is False

    assert embeddings.inputs == []
    assert fake_db.state.opened == []
    assert _usage_rows(test_db) == []


def test_a_filter_never_brings_back_a_file_search_does_not_serve(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    attributes = {"team": "people"}
    _add_file(
        test_db, fake_db, store, [Chunk("failed", 0.9)], status="failed", job_status="failed", attributes=attributes
    )
    _add_file(
        test_db,
        fake_db,
        store,
        [Chunk("running", 0.9)],
        status="in_progress",
        job_status="running",
        attributes=attributes,
    )
    going, _ = _add_file(test_db, fake_db, store, [Chunk("going", 0.9)], attributes=attributes)
    row = test_db.get(VectorStoreFile, (store, going))
    assert row is not None
    row.removing_at = datetime.now(UTC)
    test_db.commit()
    deleted, _ = _add_file(test_db, fake_db, store, [Chunk("deleted", 0.9)], attributes=attributes)
    assert client.delete(f"{API_ROOT}/files/{deleted}", headers=api_key_header).status_code == 200

    everything = {"type": "or", "filters": [_eq("team", "people"), _eq("team", "people")]}
    assert _search(client, api_key_header, store, filters=everything).json()["data"] == []
    assert embeddings.inputs == []

    kept, _ = _add_file(test_db, fake_db, store, [Chunk("kept", 0.1)], attributes=attributes)
    page = _search(client, api_key_header, store, filters=everything).json()
    assert [r["file_id"] for r in page["data"]] == [kept]


@pytest.mark.parametrize("operator", ["ne", "gt", "gte", "lt", "lte", "nin"])
def test_an_unsupported_filter_operator_is_refused_before_anything_is_charged(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
    operator: str,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk("chunk", 0.9)], attributes={"year": 2026})
    value: Any = [2026] if operator == "nin" else 2026

    response = _search(client, api_key_header, store, filters={"type": operator, "key": "year", "value": value})

    assert response.status_code == 400
    assert f"'{operator}'" in response.json()["detail"]
    assert embeddings.inputs == []
    assert fake_db.state.searches == []
    assert _usage_rows(test_db) == []


@pytest.mark.parametrize(
    ("body", "words"),
    [
        ({"query": ["one", "two"]}, "one string"),
        ({"query": "   "}, "blank"),
        ({"rewrite_query": True}, "rewrite_query"),
        ({"query": "x" * 8001}, "at most 8000 characters"),
        ({"filters": {"type": "in", "key": "team", "value": [str(n) for n in range(101)]}}, "at most 100 values"),
    ],
)
def test_options_otari_does_not_serve_are_refused(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    body: dict[str, Any],
    words: str,
) -> None:
    response = _search(client, api_key_header, store, **body)
    assert response.status_code == 400
    assert words in response.json()["detail"]
    assert embeddings.inputs == []


def test_a_query_list_of_one_and_the_rankers_otari_takes_are_served(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk("chunk", 0.9)])
    for ranker in ("auto", "none", "default-2024-11-15"):
        response = _search(client, api_key_header, store, query=["leave"], ranking_options={"ranker": ranker})
        assert response.status_code == 200, response.text
        assert response.json()["search_query"] == ["leave"]
    assert embeddings.inputs == [["leave"]] * 3


def test_another_workspaces_key_finds_no_store(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk("secret", 0.9)])
    organization = test_db.query(Organization).first()
    assert organization is not None
    workspace = Workspace(name="Elsewhere", organization_id=organization.id)
    test_db.add(workspace)
    test_db.commit()
    created = client.post(
        f"{API_ROOT}/keys", json={"key_name": "elsewhere", "scopes": ALL_KEY_SCOPES}, headers=master_key_header
    ).json()
    row = test_db.get(APIKey, created["id"])
    assert row is not None
    row.workspace_id = workspace.id
    test_db.commit()
    foreign = {next(iter(api_key_header)): f"Bearer {created['key']}"}

    response = _search(client, foreign, store)

    assert response.status_code == 404
    assert "secret" not in response.text
    assert embeddings.inputs == []
    assert _search(client, foreign, "vs_does_not_exist").status_code == 404


def test_another_users_key_in_the_workspace_searches_on_its_own_bill(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk("shared", 0.9)])
    assert (
        client.post(f"{_STORES}/{store}", json={"visibility": "workspace"}, headers=api_key_header).status_code == 200
    )
    other = _key(client, master_key_header, user_id="other-user", scopes=ALL_KEY_SCOPES)

    response = _search(client, other, store)

    assert response.status_code == 200, response.text
    assert len(response.json()["data"]) == 1
    (row,) = _usage_rows(test_db)
    assert row.user_id == "other-user"
    assert row.api_key_id != api_key_obj["id"]


def test_search_needs_the_read_scope_the_files_scope_and_the_inference_scope(
    client: TestClient,
    master_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk("chunk", 0.9)])

    no_files = _search(client, _key(client, master_key_header, scopes=["vector-stores:read", "inference:run"]), store)
    assert no_files.status_code == 403
    assert "files:read" in no_files.json()["detail"]
    assert no_files.headers["Otari-Error-Code"] == "key_scope_missing"
    assert no_files.json()["code"] == "key_scope_missing"
    assert no_files.headers["WWW-Authenticate"] == 'Bearer error="insufficient_scope", scope="files:read"'

    no_inference = _search(client, _key(client, master_key_header, scopes=["vector-stores:read", "files:read"]), store)
    assert no_inference.status_code == 403
    assert "inference:run" in no_inference.json()["detail"]
    assert no_inference.headers["Otari-Error-Code"] == "key_scope_missing"
    assert no_inference.headers["WWW-Authenticate"] == 'Bearer error="insufficient_scope", scope="inference:run"'

    no_route = _search(client, _key(client, master_key_header, scopes=["files:read", "inference:run"]), store)
    assert no_route.status_code == 403

    every = _search(
        client, _key(client, master_key_header, scopes=["vector-stores:read", "files:read", "inference:run"]), store
    )
    assert every.status_code == 200, every.text

    assert _search(client, master_key_header, store).status_code == 401
    assert embeddings.inputs == [[_QUERY]]
    assert len(_usage_rows(test_db)) == 1


def test_a_budget_refusal_refuses_the_search_as_the_embeddings_route_would(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk("chunk", 0.9)])
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 0.0}, headers=master_key_header)
    assert budget.status_code == 200, budget.text
    pinned = client.patch(
        f"{API_ROOT}/users/default", json={"budget_id": budget.json()["budget_id"]}, headers=master_key_header
    )
    assert pinned.status_code == 200, pinned.text

    fake_db.state.opened.clear()
    direct = client.post(f"{API_ROOT}/embeddings", json={"model": _MODEL, "input": "x"}, headers=api_key_header)
    response = _search(client, api_key_header, store)

    assert fake_db.state.opened == []
    assert direct.status_code >= 400
    assert response.status_code == direct.status_code
    assert response.json()["detail"] == direct.json()["detail"]
    assert embeddings.inputs == []
    assert fake_db.state.searches == []


def test_the_keys_model_allowlist_applies_to_the_query_embedding(
    client: TestClient,
    master_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk("chunk", 0.9)])
    narrow = _key(client, master_key_header, scopes=ALL_KEY_SCOPES, allowed_models=["anthropic:*"])

    direct = client.post(f"{API_ROOT}/embeddings", json={"model": _MODEL, "input": "x"}, headers=narrow)
    response = _search(client, narrow, store)

    assert direct.status_code == 403
    assert response.status_code == 403
    assert embeddings.inputs == []
    assert fake_db.state.searches == []


def test_a_store_with_no_collection_yet_answers_empty_without_charging(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id, None)
    store_id = client.post(_STORES, json={}, headers=api_key_header).json()["id"]
    assert test_db.get(VectorStore, store_id) is not None

    response = _search(client, api_key_header, store_id)

    assert response.status_code == 200, response.text
    assert response.json()["data"] == []
    assert response.json()["search_mode"] is None
    assert embeddings.inputs == []
    assert _usage_rows(test_db) == []


def test_a_store_with_no_completed_file_answers_empty_without_charging(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk("pending", 0.9)], status="in_progress", job_status="running")

    response = _search(client, api_key_header, store)

    assert response.status_code == 200, response.text
    assert response.json()["data"] == []
    assert embeddings.inputs == []
    assert fake_db.state.searches == []


@pytest.mark.parametrize("when", ["before", "during"])
def test_a_collection_gone_from_the_database_is_a_502_billed_only_once_the_query_is_embedded(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
    when: str,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk("chunk", 0.9)])
    if when == "before":
        del fake_db.state.collections[f"otari_{store}_v1"]
    else:
        fake_db.state.search_error = NotFoundError("fake", 404)

    response = _search(client, api_key_header, store, search_mode="vector")

    assert response.status_code == 502, response.text
    assert "collection was not found" in response.json()["detail"]
    if when == "before":
        assert embeddings.inputs == []
        assert _usage_rows(test_db) == []
        return
    assert embeddings.inputs == [[_QUERY]]
    (row,) = _usage_rows(test_db)
    assert row.prompt_tokens == 9
    # The error answers under the request id the usage row was written with, so the two can be matched.
    assert response.headers["Otari-Request-ID"] == row.request_group_id


def test_an_unreachable_database_is_a_502_with_no_internals(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk("chunk", 0.9)])
    fake_db.state.unreachable = True

    response = _search(client, api_key_header, store, search_mode="vector")

    assert response.status_code == 502
    detail = response.json()["detail"]
    assert "network" in detail
    assert "1.1.1.1" not in detail
    assert "qdrant-fake-secret" not in detail
    # Found out while making sure the collection is indexed, before the query was embedded.
    assert _usage_rows(test_db) == []


def test_an_embedding_failure_is_not_reported_as_the_databases(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk("chunk", 0.9)])

    async def broken(**kwargs: Any) -> CreateEmbeddingResponse:
        raise ValueError("the provider SDK choked")

    with patch("gateway.api.routes.embeddings.aembedding", new=broken):
        response = _search(client, api_key_header, store, search_mode="vector")

    assert response.status_code == 502, response.text
    assert "vector database" not in response.text
    assert fake_db.state.searches == []


def test_an_embedding_with_no_vector_is_a_clean_upstream_error(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk("chunk", 0.9)])

    async def empty(**kwargs: Any) -> CreateEmbeddingResponse:
        return CreateEmbeddingResponse(
            data=[], model="text-embedding-3-small", object="list", usage=Usage(prompt_tokens=9, total_tokens=9)
        )

    with patch("gateway.api.routes.embeddings.aembedding", new=empty):
        response = _search(client, api_key_header, store, search_mode="vector")

    assert response.status_code == 502
    assert fake_db.state.searches == []


@pytest.mark.parametrize(
    ("error", "status", "words"),
    [
        (AuthenticationError("fake", 401), 502, "refused the key"),
        (ProviderTimeoutError("fake"), 504, "in time"),
        (DimensionMismatchError("fake", 400, expected=4, actual=8), 409, "dimension"),
        (ProviderError("fake", 429, "rate_limited"), 502, "rate_limited"),
        (ProviderError("fake", 200, "foreign_point"), 502, "foreign_point"),
        (ProviderError("fake", 500, "server_error"), 502, "server_error"),
        (CapabilityNotSupportedError("fake", "hybrid_search"), 400, "hybrid"),
        (KeywordIndexError("fake", 400, "keyword_language_mismatch"), 409, "keyword_language_mismatch"),
    ],
)
def test_each_database_error_has_a_deliberate_answer(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
    error: Exception,
    status: int,
    words: str,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk("chunk", 0.9)])
    fake_db.state.search_error = error

    response = _search(client, api_key_header, store, search_mode="hybrid")

    assert response.status_code == status, response.text
    assert words in response.json()["detail"]
    # Each failed after the query was embedded, and that embedding stays billed.
    assert len(_usage_rows(test_db)) == 1


def test_neither_the_query_nor_chunk_text_reaches_the_log(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk("Confidential salary bands for 2027.", 0.9)])
    caplog.set_level(logging.DEBUG)

    assert _search(client, api_key_header, store).status_code == 200
    fake_db.state.hybrid_error = KeywordIndexError("fake", 400, "keyword_index_missing")
    assert _search(client, api_key_header, store).status_code == 200
    fake_db.state.search_error = ProviderError("fake", 500, "server_error")
    assert _search(client, api_key_header, store).status_code == 502

    assert any("vector store search" in record.getMessage() for record in caplog.records)
    for record in caplog.records:
        message = record.getMessage()
        assert _QUERY not in message
        assert "Confidential salary" not in message
        # A traceback is logged text as well.
        assert record.exc_text is None or (_QUERY not in record.exc_text and "Confidential" not in record.exc_text)
    (row, *_rest) = _usage_rows(test_db)
    assert _QUERY not in str(row.error_message or "")


def test_a_file_deleted_through_the_files_api_is_no_longer_searched(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    kept, _job = _add_file(test_db, fake_db, store, [Chunk("Kept file text.", 0.5)])
    gone, _gone_job = _add_file(test_db, fake_db, store, [Chunk("Deleted file text.", 0.9)])
    deleted = client.delete(f"{API_ROOT}/files/{gone}", headers=api_key_header)
    assert deleted.status_code == 200, deleted.text

    response = _search(client, api_key_header, store, search_mode="vector")

    assert response.status_code == 200, response.text
    assert [(r["file_id"], r["content"][0]["text"]) for r in response.json()["data"]] == [(kept, "Kept file text.")]

    # Once the store's only served file is deleted too, nothing is embedded.
    assert client.delete(f"{API_ROOT}/files/{kept}", headers=api_key_header).status_code == 200
    response = _search(client, api_key_header, store, search_mode="vector")
    assert response.status_code == 200, response.text
    assert response.json()["data"] == []
    assert len(embeddings.inputs) == 1


def test_an_expired_file_is_no_longer_searched(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    file_id, _job = _add_file(test_db, fake_db, store, [Chunk("Expired file text.", 0.9)])
    record = test_db.get(FileObject, file_id)
    assert record is not None
    record.expires_at = datetime.now(UTC) - timedelta(minutes=1)
    test_db.commit()

    response = _search(client, api_key_header, store, search_mode="vector")

    assert response.status_code == 200, response.text
    assert response.json()["data"] == []
    assert embeddings.inputs == []
    assert _usage_rows(test_db) == []


# What a key that does not reach a store is told, and what a search of it does.


@pytest.fixture
def private_store(
    client: TestClient,
    master_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    workspace_id: str,
    test_db: Session,
) -> tuple[str, dict[str, str]]:
    """A private store of Alice's with a file in it, and her key."""
    _connect(client, master_key_header, workspace_id, _DIMENSION)
    alice = _key(client, master_key_header, user_id="alice", scopes=ALL_KEY_SCOPES)
    created = client.post(_STORES, json={"name": "diary"}, headers=alice)
    assert created.status_code == 200, created.text
    assert created.json()["visibility"] == "private"
    _add_file(test_db, fake_db, created.json()["id"], [Chunk("Alice's own words.", 0.9)], owner="alice")
    return created.json()["id"], alice


@pytest.mark.parametrize(
    "who",
    ["a colleague", "anyone once its creator is gone", "its creator elsewhere", "a key with no user", "master key"],
)
def test_a_store_the_key_does_not_reach_answers_byte_for_byte_as_a_missing_one(
    client: TestClient,
    master_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    private_store: tuple[str, dict[str, str]],
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    who: str,
) -> None:
    store_id, alice = private_store
    assert len(_search(client, alice, store_id).json()["data"]) == 1

    if who == "master key":
        headers = master_key_header
    elif who == "its creator elsewhere":
        home = test_db.query(Organization).first()
        assert home is not None
        elsewhere = Workspace(name="Elsewhere", organization_id=home.id)
        test_db.add(elsewhere)
        test_db.commit()
        headers = _key(
            client, master_key_header, user_id="alice", scopes=ALL_KEY_SCOPES, workspace_id=str(elsewhere.id)
        )
    else:
        headers = _key(client, master_key_header, user_id="bob", scopes=ALL_KEY_SCOPES)
    if who == "a key with no user":
        test_db.execute(select(APIKey).where(APIKey.user_id == "bob")).scalar_one().user_id = None
        test_db.commit()
    if who == "anyone once its creator is gone":
        store = test_db.get(VectorStore, store_id)
        assert store is not None
        store.created_by = None
        test_db.commit()

    embeddings.inputs.clear()
    fake_db.state.opened.clear()
    fake_db.state.searches.clear()
    # Nothing past the one query for the store may run, or the time taken would tell the two apart.
    for later in ("_page", "_run"):
        monkeypatch.setattr(_search_module.VectorStoreSearch, later, None)
    billed = len(_usage_rows(test_db))

    hidden = _search(client, headers, store_id)
    for absent in (_search(client, headers, f"vs_{uuid.uuid4().hex}"), _search(client, headers, "vs_%00")):
        assert (hidden.status_code, hidden.content) == (absent.status_code, absent.content)
        assert hidden.headers.keys() == absent.headers.keys()

    # The master key names no workspace, so every vector store route refuses it before any store is looked up.
    assert hidden.status_code == (401 if who == "master key" else 404)
    assert embeddings.inputs == []
    assert fake_db.state.opened == []
    assert len(_usage_rows(test_db)) == billed


def test_a_key_with_no_user_reaches_a_shared_store_and_fails_as_it_does_on_the_embeddings_route(
    client: TestClient,
    master_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    private_store: tuple[str, dict[str, str]],
    test_db: Session,
) -> None:
    """Reach is not what stops it: the query's embedding has nobody to bill."""
    store_id, alice = private_store
    assert client.post(f"{_STORES}/{store_id}", json={"visibility": "workspace"}, headers=alice).status_code == 200
    nobody = _key(client, master_key_header, user_id="bob", scopes=ALL_KEY_SCOPES)
    row = test_db.execute(select(APIKey).where(APIKey.user_id == "bob")).scalar_one()
    row.user_id = None
    test_db.commit()

    direct = client.post(f"{API_ROOT}/embeddings", json={"model": _MODEL, "input": "x"}, headers=nobody)
    response = _search(client, nobody, store_id)

    assert direct.json()["detail"] == "API key has no associated user"
    # The embeddings route adds OpenAI's error object; the vector store routes keep the gateway's own shape.
    assert response.status_code == direct.status_code
    assert response.json() == {key: value for key, value in direct.json().items() if key != "error"}


def test_a_store_turned_private_while_the_query_is_embedded_serves_nothing(
    client: TestClient,
    master_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    private_store: tuple[str, dict[str, str]],
    test_db: Session,
) -> None:
    store_id, alice = private_store
    assert client.post(f"{_STORES}/{store_id}", json={"visibility": "workspace"}, headers=alice).status_code == 200
    bob = _key(client, master_key_header, user_id="bob", scopes=ALL_KEY_SCOPES)
    assert _search(client, bob, store_id).status_code == 200

    def turn_private() -> None:
        store = test_db.get(VectorStore, store_id)
        assert store is not None
        store.visibility = "private"
        test_db.commit()

    embeddings.meanwhile = turn_private
    response = _search(client, bob, store_id)

    assert response.status_code == 404, response.text
    assert "Alice" not in response.text
    assert len([row for row in _usage_rows(test_db) if row.user_id == "bob"]) == 2


# Removal.


def test_a_removed_file_is_not_searched_before_its_chunks_go_and_a_store_being_deleted_is_refused(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    kept, _ = _add_file(test_db, fake_db, store, [Chunk("kept", 0.5)])
    going, _ = _add_file(test_db, fake_db, store, [Chunk("going", 0.9)])
    # The removal answers before a worker deletes the chunks, which are still in the database meanwhile.
    assert client.delete(f"{_STORES}/{store}/files/{going}", headers=api_key_header).status_code == 200

    page = _search(client, api_key_header, store).json()
    assert [r["file_id"] for r in page["data"]] == [kept]

    # A delete that answered 502 before this version left its store marked.
    test_db.execute(update(VectorStore).where(VectorStore.id == store).values(removing_at=datetime.now(UTC)))
    test_db.commit()
    embeddings.inputs.clear()

    response = _search(client, api_key_header, store)
    assert response.status_code == 409, response.text
    assert "being deleted" in response.json()["detail"]
    assert embeddings.inputs == []


def test_a_file_marked_for_removal_while_the_query_is_embedded_is_dropped(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    file_id, _ = _add_file(test_db, fake_db, store, [Chunk("going", 0.9)])

    def mark() -> None:
        row = test_db.get(VectorStoreFile, (store, file_id))
        assert row is not None
        row.removing_at = datetime.now(UTC)
        test_db.commit()

    embeddings.meanwhile = mark
    response = _search(client, api_key_header, store)
    assert response.status_code == 200, response.text
    assert response.json()["data"] == []


@pytest.mark.parametrize("status", ["in_progress", "failed", "cancelled"])
def test_a_published_generation_counts_only_while_its_file_is_completed(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
    status: str,
) -> None:
    file_id, _ = _add_file(test_db, fake_db, store, [Chunk("chunk", 0.9)])
    row = test_db.get(VectorStoreFile, (store, file_id))
    assert row is not None
    row.status = status
    test_db.commit()

    response = _search(client, api_key_header, store)

    assert response.json()["data"] == []
    assert embeddings.inputs == []


@pytest.mark.parametrize("changed", ["the store's deletion starts", "the file is ingested again"])
def test_the_check_after_embedding_reads_the_records_again_even_if_the_first_read_is_still_held(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    changed: str,
) -> None:
    file_id, _ = _add_file(test_db, fake_db, store, [Chunk("old text", 0.9)])
    # A session answers a second read from a row something still refers to, unless told to read it fresh.
    held: list[Any] = []
    for repository, name in ((VectorStoreRepository, "reachable"), (VectorStoreFileRepository, "published")):
        real = getattr(repository, name)

        async def holding(*args: Any, _real: Any = real, **kwargs: Any) -> Any:
            held.append(found := await _real(*args, **kwargs))
            return found

        monkeypatch.setattr(repository, name, holding)

    def change() -> None:
        row: Any = (
            test_db.get(VectorStore, store)
            if changed.startswith("the store")
            else test_db.get(VectorStoreFile, (store, file_id))
        )
        if changed.startswith("the store"):
            row.removing_at = datetime.now(UTC)
        else:
            row.published_generation = uuid.uuid4()
        test_db.commit()

    embeddings.meanwhile = change
    response = _search(client, api_key_header, store)

    assert "old text" not in response.text
    assert response.status_code == (409 if changed.startswith("the store") else 200), response.text


# The pinned model.


def test_the_query_is_embedded_with_the_pinned_model_whatever_the_stores_name_reaches_now(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk("chunk", 0.9)])
    row = test_db.get(VectorStore, store)
    assert row is not None
    row.embedding_model = "openai:text-embedding-3-large"
    row.embedding_dimension_requested = True
    test_db.commit()

    assert _search(client, api_key_header, store).status_code == 200
    assert embeddings.models == ["text-embedding-3-small"]
    # The store's files were embedded at a dimension its creator asked for, so the query is too.
    assert embeddings.dimensions == [_DIMENSION]


def test_a_store_whose_pinned_model_no_longer_resolves_is_refused_before_anything_is_called(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk("chunk", 0.9)])
    row = test_db.get(VectorStore, store)
    assert row is not None
    row.embedding_target = "retired-instance:text-embedding-3-small"
    test_db.commit()
    fake_db.state.opened.clear()

    response = _search(client, api_key_header, store)

    assert response.status_code == 409, response.text
    assert _MODEL in response.json()["detail"]
    assert "retired-instance" not in response.text
    assert embeddings.inputs == []
    assert fake_db.state.opened == []
    assert _usage_rows(test_db) == []


# Limits.


@pytest.mark.parametrize("files", [True, False], ids=["a store with a file", "a store with none"])
def test_a_throttled_key_gets_the_429_before_any_database_is_opened_and_each_search_counts_once(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    files: bool,
) -> None:
    if files:
        _add_file(test_db, fake_db, store, [Chunk("chunk", 0.9)])
    monkeypatch.setattr(
        cast(Any, client.app).state, "rate_limiter", UserRateLimiter(InMemoryRateLimitStore(), 2), raising=False
    )
    for left in ("1", "0"):
        served = _search(client, api_key_header, store)
        assert served.status_code == 200, served.text
        assert served.headers["X-RateLimit-Remaining"] == left
    fake_db.state.opened.clear()
    embedded = len(embeddings.inputs)

    throttled = _search(client, api_key_header, store)
    direct = client.post(f"{API_ROOT}/embeddings", json={"model": _MODEL, "input": "x"}, headers=api_key_header)

    assert throttled.status_code == direct.status_code == 429
    assert throttled.json() == {key: value for key, value in direct.json().items() if key != "error"}
    assert fake_db.state.opened == []
    assert len(embeddings.inputs) == embedded


@pytest.mark.parametrize("where", ["open", "capabilities", "ensure_indexes"])
def test_an_unexpected_database_error_is_not_counted_against_the_embedding_model(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    where: str,
) -> None:
    """The database is opened inside the embeddings call, which blames what it does not know on the model."""
    _add_file(test_db, fake_db, store, [Chunk("chunk", 0.9)])
    attempts: list[Any] = []
    monkeypatch.setattr(_passthrough, "record_attempt", lambda *args, **kwargs: attempts.append(args))

    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("secret detail")

    monkeypatch.setattr(SearchFakeDatabases if where == "open" else SearchFakeDatabase, where, broken)

    response = _search(client, api_key_header, store)

    assert response.status_code == 502, response.text
    assert "vector database" in response.json()["detail"]
    assert "secret detail" not in response.text
    assert embeddings.inputs == []
    assert attempts == []
    assert _usage_rows(test_db) == []
    assert test_db.query(User).filter(User.reserved != 0).count() == 0


# Filters and what changes after ingestion.


def test_a_collection_that_refuses_unindexed_filters_is_indexed_by_generation_and_by_no_attribute(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    file_id, _ = _add_file(test_db, fake_db, store, [Chunk("chunk", 0.9)], attributes={"team": "people"})
    # A collection made before chunks carried a generation does not index it.
    fake_db.state.indexes[f"otari_{store}_v1"] = {"file_id"}
    fake_db.state.strict = True

    response = _search(client, api_key_header, store, filters=_eq("team", "people"))

    assert response.status_code == 200, response.text
    assert [r["file_id"] for r in response.json()["data"]] == [file_id]
    assert fake_db.state.indexes[f"otari_{store}_v1"] == {"file_id", "ingestion_id"}


@pytest.mark.parametrize("named", [True, False], ids=["matching files named", "too many to name"])
def test_a_filter_matches_the_attributes_a_file_has_now(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    named: bool,
) -> None:
    if not named:
        monkeypatch.setattr(_search_module, "MAX_GENERATIONS", 0)
    file_id, _ = _add_file(test_db, fake_db, store, [Chunk("chunk", 0.9)], attributes={"team": "people"})

    def change(attributes: dict[str, Any] | None) -> None:
        changed = client.post(
            f"{_STORES}/{store}/files/{file_id}", json={"attributes": attributes}, headers=api_key_header
        )
        assert changed.status_code == 200, changed.text

    def teams(value: str) -> list[dict[str, Any]]:
        page = _search(client, api_key_header, store, filters=_eq("team", value)).json()
        return [result["attributes"] for result in page["data"]]

    change({"team": "sales"})
    assert teams("people") == []
    assert teams("sales") == [{"team": "sales"}]
    change(None)
    assert teams("sales") == []


def test_an_attribute_changed_while_the_query_is_embedded_is_the_one_that_counts(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    file_id, _ = _add_file(test_db, fake_db, store, [Chunk("chunk", 0.9)], attributes={"team": "people"})

    def move() -> None:
        row = test_db.get(VectorStoreFile, (store, file_id))
        assert row is not None
        row.attributes = {"team": "sales"}
        test_db.commit()

    embeddings.meanwhile = move
    response = _search(client, api_key_header, store, filters=_eq("team", "people"))
    assert response.status_code == 200, response.text
    assert response.json()["data"] == []


def test_text_the_database_cannot_hold_is_refused_as_an_attribute_and_in_a_filter(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    """PostgreSQL fails every read inside a JSON value holding half a surrogate pair, so one would break the store."""
    file_id, _ = _add_file(test_db, fake_db, store, [Chunk("chunk", 0.9)], attributes={"team": "people"})

    def post(path: str, body: str) -> int:
        headers = {**api_key_header, "Content-Type": "application/json"}
        status: int = client.post(f"{_STORES}/{store}{path}", content=body, headers=headers).status_code
        return status

    for bad in (r"\ud800", r"\u0000"):
        assert post(f"/files/{file_id}", f'{{"attributes": {{"team": "{bad}"}}}}') == 422
        assert post(f"/files/{file_id}", f'{{"attributes": {{"{bad}": "x"}}}}') == 422
        assert post("/search", f'{{"query": "q", "filters": {{"key": "team", "value": "{bad}"}}}}') == 422
        assert post("/search", f'{{"query": "q", "filters": {{"key": "{bad}", "value": "x"}}}}') == 422
    # A whole pair is an ordinary character.
    assert post(f"/files/{file_id}", r'{"attributes": {"team": "\ud83d\ude00"}}') == 200
    page = _search(client, api_key_header, store, filters=_eq("team", "\U0001f600")).json()
    assert [r["file_id"] for r in page["data"]] == [file_id]


def test_text_a_release_before_this_one_stored_is_read_searched_and_filtered_without_failing(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    """Half a surrogate pair cannot be encoded in an answer, so it is shown as the replacement character."""
    attributes = {"team": "docs", "note": "cut \ud83d", "\ude00": 1}
    file_id, _ = _add_file(test_db, fake_db, store, [Chunk("chunk", 0.9)])
    attached = test_db.execute(select(VectorStoreFile).where(VectorStoreFile.file_id == file_id)).scalar_one()
    attached.attributes = attributes
    row = test_db.get(VectorStore, store)
    assert row is not None
    row.metadata_ = {"owner": "cut \ud83d"}
    test_db.commit()
    shown = {"team": "docs", "note": "cut \ufffd", "\ufffd": 1}

    for path in ("", "?limit=5"):
        assert client.get(f"{_STORES}/{store}{path}", headers=api_key_header).json()["metadata"] == {
            "owner": "cut \ufffd"
        }
    assert client.get(_STORES, headers=api_key_header).status_code == 200
    one = client.get(f"{_STORES}/{store}/files/{file_id}", headers=api_key_header)
    assert one.status_code == 200, one.text
    assert one.json()["attributes"] == shown
    listed = client.get(f"{_STORES}/{store}/files", headers=api_key_header)
    assert [item["attributes"] for item in listed.json()["data"]] == [shown]
    for filters in (None, _eq("team", "docs")):
        found = _search(client, api_key_header, store, **({} if filters is None else {"filters": filters}))
        assert found.status_code == 200, found.text
        assert [result["attributes"] for result in found.json()["data"]] == [shown]


def test_a_file_of_another_workspace_is_not_searched_even_if_it_was_attached(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    """Attaching refuses such a file, so this stands in for a row that got there some other way."""
    file_id, _ = _add_file(test_db, fake_db, store, [Chunk("theirs", 0.9)])
    home = test_db.query(Organization).first()
    assert home is not None
    elsewhere = Workspace(name="Elsewhere", organization_id=home.id)
    test_db.add(elsewhere)
    test_db.flush()
    record = test_db.get(FileObject, file_id)
    assert record is not None
    record.workspace_id = elsewhere.id
    test_db.commit()

    response = _search(client, api_key_header, store)

    assert response.status_code == 200, response.text
    assert response.json()["data"] == []
    assert embeddings.inputs == []


def test_a_query_that_cannot_be_encoded_is_refused_before_it_is_embedded(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    _add_file(test_db, fake_db, store, [Chunk("chunk", 0.9)])
    headers = {**api_key_header, "Content-Type": "application/json"}
    for query in (r'"a\ud800"', r'["a\ud800"]'):
        response = client.post(f"{_STORES}/{store}/search", content=f'{{"query": {query}}}', headers=headers)
        assert response.status_code == 422, response.text
    assert embeddings.inputs == []
    assert _usage_rows(test_db) == []


# Locks.


def test_search_waits_on_nobody_who_holds_the_store_its_files_or_its_connection(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    """As a worker, a change of visibility or an account deletion would hold them, for the whole search."""
    _add_file(test_db, fake_db, store, [Chunk("chunk", 0.9)])
    for model in (VectorDatabaseConnection, VectorStore, VectorStoreFile, VectorStoreJob, FileObject):
        assert test_db.execute(select(model).with_for_update()).scalars().all()
    with ThreadPoolExecutor(1) as pool:
        searching = pool.submit(_search, client, api_key_header, store)
        try:
            response = searching.result(timeout=20)
        finally:
            # Inside the pool's block, whose end waits for the search.
            test_db.rollback()
    assert response.status_code == 200, response.text
    assert len(response.json()["data"]) == 1


def test_a_filter_number_that_decodes_to_zero_is_zero(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: SearchFakeDatabases,
    embeddings: Embeddings,
    store: str,
    test_db: Session,
) -> None:
    """JSON numbers too small for a float arrive as 0 before any check sees them."""
    zero, _ = _add_file(test_db, fake_db, store, [Chunk("zero", 0.9)], attributes={"n": 0})
    _add_file(test_db, fake_db, store, [Chunk("one", 0.8)], attributes={"n": 1})
    headers = {**api_key_header, "Content-Type": "application/json"}
    for literal in ("1e-324", "-1e-324", "0.0"):
        body = f'{{"query": "q", "search_mode": "vector", "filters": {{"type": "eq", "key": "n", "value": {literal}}}}}'
        response = client.post(f"{_STORES}/{store}/search", content=body, headers=headers)
        assert response.status_code == 200, response.text
        assert [hit["file_id"] for hit in response.json()["data"]] == [zero]
