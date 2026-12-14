"""Vector store ingestion end to end: the worker against Postgres, the Files API and a fake tenant database.

The worker is built the way the lifespan builds it, on the test's app, and
driven one job at a time on the app's own event loop. Its embedding calls go
through the embeddings route's scaffold, with only any-llm's call patched, so
the budget, the usage rows and the key checks are the real ones.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import httpx
import pytest
from any_llm.types.completion import CreateEmbeddingResponse, Embedding, Usage
from fastapi.testclient import TestClient
from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.api.deps.vector_stores import get_vector_database_opener
from gateway.api.main import run_vector_store_ingestion
from gateway.api.routes._vector_store_ingestion import build_vector_store_ingestion
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.models.api_keys import APIKey
from gateway.models.usage import UsageLog
from gateway.models.vector_stores import VectorStore, VectorStoreChunk, VectorStoreFile, VectorStoreJob
from gateway.services.secret_box import generate_secret_key
from gateway.services.vector_stores import AnyVectorDatabases, VectorDatabaseOpener, VectorStoreIngestion
from gateway.services.vector_stores import _database
from gateway.services.vector_stores._database import OwnedDatabaseTransport

from ._vector_database_fake import FakeDatabases

_STORES = f"{API_ROOT}/vector_stores"
_MODEL = "openai:text-embedding-3-small"
_DIMENSION = 8
# About 300 estimated tokens: four chunks at the smallest static size (100 tokens, 20 overlap).
_TEXT = " ".join(f"Paragraph {n} talks about subject {n}, and nothing else of note." for n in range(30))
_SMALL_CHUNKS = {"type": "static", "static": {"max_chunk_size_tokens": 100, "chunk_overlap_tokens": 20}}


@pytest.fixture(autouse=True)
def _secret_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())


@pytest.fixture
def fake_db(client: TestClient, tmp_path: Path) -> Iterator[FakeDatabases]:
    app = cast(Any, client.app)
    app.state.file_store = LocalDirFileStore(str(tmp_path))
    databases = FakeDatabases()
    app.dependency_overrides[get_vector_database_opener] = lambda: databases
    yield databases
    app.dependency_overrides.pop(get_vector_database_opener, None)


@pytest.fixture
def workspace_id(api_key_obj: dict[str, Any], test_db: Session) -> str:
    key = test_db.get(APIKey, api_key_obj["id"])
    assert key is not None and key.workspace_id is not None
    return str(key.workspace_id)


class Embeddings:
    """Stands in for any-llm's embedding call: a vector per input, and a record of every input embedded."""

    def __init__(self, dimension: int = _DIMENSION) -> None:
        self.dimension = dimension
        self.inputs: list[list[str]] = []
        self.before: Callable[[], None] | None = None

    async def __call__(self, **kwargs: Any) -> CreateEmbeddingResponse:
        inputs = kwargs["inputs"]
        inputs = [inputs] if isinstance(inputs, str) else list(inputs)
        self.inputs.append(inputs)
        if self.before is not None:
            self.before()
        data = [
            Embedding(embedding=[float(len(text) % 7 + 1)] * self.dimension, index=i, object="embedding")
            for i, text in enumerate(inputs)
        ]
        return CreateEmbeddingResponse(
            data=data, model="text-embedding-3-small", object="list", usage=Usage(prompt_tokens=10, total_tokens=10)
        )

    @property
    def embedded(self) -> list[str]:
        return [text for batch in self.inputs for text in batch]


@pytest.fixture
def embeddings() -> Iterator[Embeddings]:
    fake = Embeddings()
    with patch("gateway.api.routes.embeddings.aembedding", new=fake):
        yield fake


class Clock:
    def __init__(self) -> None:
        self.now = datetime.now(UTC)

    def __call__(self) -> datetime:
        return self.now


def _worker(
    client: TestClient,
    databases: VectorDatabaseOpener,
    *,
    name: str = "worker-1",
    clock: Clock | None = None,
    **settings: Any,
) -> VectorStoreIngestion:
    app = cast(Any, client.app)
    config: GatewayConfig = app.state.config
    if settings:
        config = config.model_copy(update=settings)
    return build_vector_store_ingestion(app, config, databases=databases, worker=name, clock=clock)


def _run(client: TestClient, worker: VectorStoreIngestion) -> bool:
    portal = client.portal
    assert portal is not None
    return portal.call(worker.run_once)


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


def _store(client: TestClient, headers: dict[str, str]) -> str:
    created = client.post(_STORES, json={"name": "handbook"}, headers=headers)
    assert created.status_code == 200, created.text
    store_id: str = created.json()["id"]
    return store_id


def _attach(
    client: TestClient,
    headers: dict[str, str],
    store_id: str,
    *,
    content: bytes = _TEXT.encode(),
    name: str = "notes.txt",
    attributes: dict[str, Any] | None = None,
) -> str:
    uploaded = client.post(
        f"{API_ROOT}/files", headers=headers, files={"file": (name, content, "text/plain")}, data={"purpose": "assistants"}
    )
    assert uploaded.status_code == 200, uploaded.text
    file_id: str = uploaded.json()["id"]
    body: dict[str, Any] = {"file_id": file_id, "chunking_strategy": _SMALL_CHUNKS}
    if attributes is not None:
        body["attributes"] = attributes
    attached = client.post(f"{_STORES}/{store_id}/files", json=body, headers=headers)
    assert attached.status_code == 200, attached.text
    assert attached.json()["status"] == "in_progress"
    return file_id


def _file(client: TestClient, headers: dict[str, str], store_id: str, file_id: str) -> dict[str, Any]:
    response = client.get(f"{_STORES}/{store_id}/files/{file_id}", headers=headers)
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


def _points(databases: FakeDatabases, store_id: str) -> dict[str, Any]:
    return dict(databases.state.collections.get(f"otari_{store_id}_v1", {}))


@pytest.fixture
def ready(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
) -> str:
    """A store on a connected database whose dimension is known, so its collection exists."""
    _connect(client, master_key_header, workspace_id, _DIMENSION)
    return _store(client, api_key_header)


def test_a_file_is_chunked_embedded_billed_and_written(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    file_id = _attach(client, api_key_header, ready, attributes={"team": "docs", "year": 2026, "bad-key": "x"})
    worker = _worker(client, fake_db, vector_store_ingestion_embedding_batch=2)

    assert _run(client, worker) is True
    assert _run(client, worker) is False

    attached = _file(client, api_key_header, ready, file_id)
    assert attached["status"] == "completed", attached
    assert attached["last_error"] is None
    assert attached["usage_bytes"] > 0
    points = _points(fake_db, ready)
    assert len(points) >= 3
    assert len(embeddings.embedded) == len(points)
    texts = sorted(points.values(), key=lambda point: point.metadata["chunk_index"])
    assert [point.metadata["chunk_index"] for point in texts] == list(range(len(points)))
    first = texts[0]
    assert first.text.startswith("Paragraph 0")
    assert first.metadata["file_id"] == file_id
    assert first.metadata["vector_store_id"] == ready
    assert first.metadata["team"] == "docs" and first.metadata["year"] == 2026
    assert "bad-key" not in first.metadata
    assert first.metadata["filename"] == "notes.txt"
    assert _TEXT[first.metadata["start_char"] : first.metadata["end_char"]] == first.text
    assert first.id == VectorStoreIngestion.chunk_id(ready, file_id, 1, 0)

    recorded = test_db.execute(select(VectorStoreChunk.chunk_id).where(VectorStoreChunk.file_id == file_id)).scalars()
    assert set(recorded) == set(points)
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert job.status == "succeeded"
    assert job.api_key_id == api_key_obj["id"]

    # Billed as the key's own embeddings calls: one usage row per batch, on the key.
    rows = test_db.execute(select(UsageLog).where(UsageLog.api_key_id == api_key_obj["id"])).scalars().all()
    assert len(rows) == len(embeddings.inputs) == -(-len(points) // 2)
    assert {row.endpoint for row in rows} == {"/v1/embeddings"}
    assert all(row.status == "success" for row in rows)

    store = client.get(f"{_STORES}/{ready}", headers=api_key_header).json()
    assert store["file_counts"]["completed"] == 1
    assert store["status"] == "completed"
    # No chunk text in Otari's own tables.
    assert first.text not in json.dumps([job.checkpoint, job.last_error])


def test_a_retried_upsert_overwrites_and_is_not_billed_twice(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    clock = Clock()
    worker = _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=1)
    calls = {"n": 0}

    def fail_second_write() -> None:
        # The second batch's write fails, as an unreachable database's would.
        calls["n"] += 1
        if calls["n"] == 2:
            fake_db.state.failing_upserts = 1

    embeddings.before = fail_second_write
    assert _run(client, worker) is True
    test_db.expire_all()
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert job.status == "queued"
    assert job.attempts == 1
    assert job.checkpoint == {"index_version": 1, "next_ordinal": 1}
    assert _file(client, api_key_header, ready, file_id)["status"] == "in_progress"

    # Not before its backoff has passed.
    assert _run(client, worker) is False
    clock.now += timedelta(minutes=1)
    assert _run(client, worker) is True

    assert _file(client, api_key_header, ready, file_id)["status"] == "completed"
    points = _points(fake_db, ready)
    # Every chunk once, and the first batch embedded once: the retry resumed after it.
    assert len(set(points)) == len(points) == len(set(embeddings.embedded))
    assert embeddings.embedded.count(embeddings.inputs[0][0]) == 1
    assert len(embeddings.embedded) == len(points) + 1  # the batch whose write failed was embedded again


def test_a_budget_refusal_fails_the_file_before_anything_is_written(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
) -> None:
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 0.0}, headers=master_key_header)
    assert budget.status_code == 200, budget.text
    pinned = client.patch(
        f"{API_ROOT}/users/default", json={"budget_id": budget.json()["budget_id"]}, headers=master_key_header
    )
    assert pinned.status_code == 200, pinned.text
    file_id = _attach(client, api_key_header, ready)

    assert _run(client, _worker(client, fake_db)) is True

    failed = _file(client, api_key_header, ready, file_id)
    assert failed["status"] == "failed"
    assert failed["last_error"]["code"] == "server_error"
    assert "budget" in failed["last_error"]["message"].lower()
    assert embeddings.inputs == []
    assert _points(fake_db, ready) == {}
    store = client.get(f"{_STORES}/{ready}", headers=api_key_header).json()
    assert store["file_counts"]["failed"] == 1


def test_a_budget_refusal_part_way_deletes_what_was_written(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 0.0}, headers=master_key_header)
    budget_id = budget.json()["budget_id"]

    def refuse_from_now_on() -> None:
        # After the first call is admitted, the user is pinned to a budget with nothing left.
        test_db.execute(update(_user_table()).where(_user_table().c.user_id == "default").values(budget_id=budget_id))
        test_db.commit()

    embeddings.before = refuse_from_now_on
    assert _run(client, _worker(client, fake_db, vector_store_ingestion_embedding_batch=1)) is True

    failed = _file(client, api_key_header, ready, file_id)
    assert failed["status"] == "failed", failed
    assert "budget" in failed["last_error"]["message"].lower()
    assert len(embeddings.inputs) == 1
    assert _points(fake_db, ready) == {}
    assert test_db.execute(select(VectorStoreChunk).where(VectorStoreChunk.file_id == file_id)).first() is None


def _user_table() -> Any:
    from gateway.models.users import User

    return User.__table__


def test_a_file_removed_mid_job_leaves_no_chunks(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    file_id = _attach(client, api_key_header, ready)

    def remove() -> None:
        # As the remove route does once it has cleaned the database: the row goes, and its job with it.
        test_db.execute(delete(VectorStoreFile).where(VectorStoreFile.file_id == file_id))
        test_db.commit()

    embeddings.before = remove
    assert _run(client, _worker(client, fake_db, vector_store_ingestion_embedding_batch=1)) is True

    assert _points(fake_db, ready) == {}
    assert test_db.execute(select(VectorStoreJob)).first() is None
    assert len(embeddings.inputs) == 1


def test_a_store_deleted_mid_job_has_its_collection_dropped(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id, None)
    store_id = _store(client, api_key_header)
    _attach(client, api_key_header, store_id)

    def delete_store() -> None:
        # Deleted while its collection did not exist yet, so the delete dropped nothing.
        test_db.execute(delete(VectorStore).where(VectorStore.id == store_id))
        test_db.commit()

    fake_db.state.after_create = delete_store
    assert _run(client, _worker(client, fake_db)) is True

    assert fake_db.state.collections == {}


def test_two_workers_never_take_the_same_job(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    first = _attach(client, api_key_header, ready, name="a.txt")
    second = _attach(client, api_key_header, ready, name="b.txt")
    one, two = _worker(client, fake_db, name="one"), _worker(client, fake_db, name="two")

    async def both() -> list[bool]:
        return list(await asyncio.gather(one.run_once(), two.run_once()))

    portal = client.portal
    assert portal is not None
    assert portal.call(both) == [True, True]
    assert portal.call(both) == [False, False]

    jobs = test_db.execute(select(VectorStoreJob)).scalars().all()
    assert {job.file_id for job in jobs} == {first, second}
    assert all(job.attempts == 1 and job.status == "succeeded" for job in jobs)
    assert {job.claimed_by for job in jobs} == {"one", "two"}


def test_a_job_whose_worker_died_is_taken_over_after_its_lease(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    clock = Clock()
    claimed_at = clock.now
    test_db.execute(
        update(VectorStoreJob)
        .where(VectorStoreJob.file_id == file_id)
        .values(status="running", attempts=1, claimed_by="dead", claimed_at=claimed_at, heartbeat_at=claimed_at)
    )
    test_db.commit()
    worker = _worker(client, fake_db, clock=clock)

    assert _run(client, worker) is False  # its lease still holds
    clock.now += timedelta(seconds=301)
    assert _run(client, worker) is True

    test_db.expire_all()
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert (job.status, job.attempts, job.claimed_by) == ("succeeded", 2, "worker-1")
    assert _file(client, api_key_header, ready, file_id)["status"] == "completed"


def test_a_job_that_died_on_its_last_attempt_fails(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    old = datetime.now(UTC) - timedelta(hours=1)
    test_db.execute(
        update(VectorStoreJob)
        .where(VectorStoreJob.file_id == file_id)
        .values(status="running", attempts=5, claimed_by="dead", claimed_at=old, heartbeat_at=old)
    )
    test_db.commit()

    assert _run(client, _worker(client, fake_db)) is True

    failed = _file(client, api_key_header, ready, file_id)
    assert failed["status"] == "failed"
    assert failed["last_error"]["code"] == "server_error"
    assert embeddings.inputs == []


def test_a_store_without_a_dimension_creates_its_collection_once(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id, None)
    store_id = _store(client, api_key_header)
    assert fake_db.state.collections == {}
    first = _attach(client, api_key_header, store_id, name="a.txt")
    second = _attach(client, api_key_header, store_id, name="b.txt")
    one, two = _worker(client, fake_db, name="one"), _worker(client, fake_db, name="two")

    async def both() -> list[bool]:
        return list(await asyncio.gather(one.run_once(), two.run_once()))

    portal = client.portal
    assert portal is not None
    assert portal.call(both) == [True, True]

    assert list(fake_db.state.collections) == [f"otari_{store_id}_v1"]
    assert fake_db.state.dimensions[f"otari_{store_id}_v1"] == _DIMENSION
    test_db.expire_all()
    store = test_db.get(VectorStore, store_id)
    assert store is not None and store.collection_created and store.embedding_dimension == _DIMENSION
    for file_id in (first, second):
        assert _file(client, api_key_header, store_id, file_id)["status"] == "completed"
    assert client.get(f"{_STORES}/{store_id}", headers=api_key_header).json()["embedding_dimension"] == _DIMENSION


def test_a_model_of_another_dimension_fails_the_file(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
) -> None:
    embeddings.dimension = _DIMENSION * 2
    file_id = _attach(client, api_key_header, ready)

    assert _run(client, _worker(client, fake_db)) is True

    failed = _file(client, api_key_header, ready, file_id)
    assert failed["status"] == "failed"
    assert "dimensions" in failed["last_error"]["message"]
    assert _points(fake_db, ready) == {}


@pytest.mark.parametrize(
    ("content", "name"),
    [(b"   \n\n  ", "blank.txt"), (b"\x00\x01\x02binary\x00" * 50, "blob.bin")],
    ids=["no-text", "binary"],
)
def test_a_file_without_text_fails_as_unsupported(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    content: bytes,
    name: str,
) -> None:
    file_id = _attach(client, api_key_header, ready, content=content, name=name)

    assert _run(client, _worker(client, fake_db)) is True

    failed = _file(client, api_key_header, ready, file_id)
    assert failed["status"] == "failed"
    assert failed["last_error"]["code"] == "unsupported_file"
    assert embeddings.inputs == []


def test_limits_fail_the_file_as_invalid_before_any_embedding(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
) -> None:
    too_big = _attach(client, api_key_header, ready, name="big.txt")
    assert _run(client, _worker(client, fake_db, vector_store_ingestion_max_file_bytes=10)) is True
    assert _file(client, api_key_header, ready, too_big)["last_error"]["code"] == "invalid_file"

    too_many = _attach(client, api_key_header, ready, name="many.txt")
    assert _run(client, _worker(client, fake_db, vector_store_ingestion_max_chunks_per_file=1)) is True
    refused = _file(client, api_key_header, ready, too_many)
    assert refused["last_error"]["code"] == "invalid_file"
    assert "chunks" in refused["last_error"]["message"]
    assert embeddings.inputs == []


def test_an_unreachable_database_is_retried_then_fails_the_file(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    clock = Clock()
    worker = _worker(client, fake_db, clock=clock, vector_store_ingestion_max_attempts=2)
    fake_db.state.unreachable = True

    assert _run(client, worker) is True
    assert _file(client, api_key_header, ready, file_id)["status"] == "in_progress"
    clock.now += timedelta(hours=1)
    assert _run(client, worker) is True

    failed = _file(client, api_key_header, ready, file_id)
    assert failed["status"] == "failed"
    assert failed["last_error"]["code"] == "server_error"
    assert "vector database" in failed["last_error"]["message"]
    assert "1.1.1.1" not in failed["last_error"]["message"]


def test_a_deleted_key_fails_its_files(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    test_db.execute(update(VectorStoreJob).values(api_key_id=None))
    test_db.commit()

    assert _run(client, _worker(client, fake_db)) is True

    failed = _file(client, master_key_header | api_key_header, ready, file_id)
    assert failed["status"] == "failed"
    assert "deleted" in failed["last_error"]["message"]
    assert embeddings.inputs == []


def test_the_worker_does_not_run_without_its_app(client: TestClient) -> None:
    config = cast(Any, client.app).state.config
    portal = client.portal
    assert portal is not None
    assert portal.call(run_vector_store_ingestion, config, None) is None


class _Qdrant:
    """Answers the calls any-vector's Qdrant provider makes to create a collection and write points."""

    def __init__(self) -> None:
        self.collections: dict[str, dict[str, Any]] = {}
        self.calls: list[tuple[str, str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        method, path = request.method, request.url.path
        self.calls.append((method, path))
        parts = path.strip("/").split("/")
        if path == "/":
            return httpx.Response(200, json={"version": "1.19.0"})
        if path == "/collections":
            names = [{"name": name} for name in self.collections]
            return httpx.Response(200, json={"result": {"collections": names}})
        name = parts[1]
        if len(parts) == 2 and method == "PUT":
            size = json.loads(request.content)["vectors"]["size"]
            self.collections[name] = {"size": size, "schema": {}, "points": {}}
            return httpx.Response(200, json={"result": True})
        if name not in self.collections:
            return httpx.Response(404, json={"status": {"error": "Not found"}})
        stored = self.collections[name]
        if len(parts) == 2:
            vectors = {"size": stored["size"], "distance": "Cosine"}
            return httpx.Response(
                200, json={"result": {"config": {"params": {"vectors": vectors}}, "payload_schema": stored["schema"]}}
            )
        if parts[2:] == ["index"] and method == "PUT":
            stored["schema"][json.loads(request.content)["field_name"]] = {"data_type": "keyword"}
            return httpx.Response(200, json={"result": {}})
        if parts[2:] == ["points", "count"] and method == "POST":
            return httpx.Response(200, json={"result": {"count": len(stored["points"])}})
        if parts[2:] == ["points"] and method == "PUT":
            for point in json.loads(request.content)["points"]:
                stored["points"][point["id"]] = point
            return httpx.Response(200, json={"result": {"status": "completed"}})
        return httpx.Response(400, json={"status": {"error": f"unexpected {method} {path}"}})


def test_ingestion_writes_through_the_pinned_tenant_client(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    embeddings: Embeddings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real opener and the real pinned transport, with only the network behind it replaced."""
    cast(Any, client.app).state.file_store = LocalDirFileStore(str(tmp_path))
    server = _Qdrant()
    monkeypatch.setattr(
        _database,
        "_new_client",
        lambda: httpx.AsyncClient(
            transport=OwnedDatabaseTransport(transport_factory=lambda: httpx.MockTransport(server)),
            follow_redirects=False,
        ),
    )
    monkeypatch.setattr(_database, "_clients", type(_database._clients)())
    _connect(client, master_key_header, workspace_id, None)
    store_id = _store(client, api_key_header)
    file_id = _attach(client, api_key_header, store_id)

    assert _run(client, _worker(client, AnyVectorDatabases())) is True

    assert _file(client, api_key_header, store_id, file_id)["status"] == "completed"
    (collection,) = server.collections.values()
    assert collection["size"] == _DIMENSION
    payloads = [point["payload"] for point in collection["points"].values()]
    assert payloads and all(payload["metadata"]["file_id"] == file_id for payload in payloads)
    assert ("PUT", f"/collections/otari_{store_id}_v1/points") in server.calls
