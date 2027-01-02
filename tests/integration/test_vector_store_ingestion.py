"""Vector store ingestion end to end: the worker against Postgres, the Files API and a fake tenant database.

The worker is built the way the lifespan builds it, on the test's app, and
driven one job at a time on the app's own event loop. Its embedding calls go
through the embeddings route's scaffold, with only any-llm's call patched, so
the budget, the usage rows and the key checks are the real ones.
"""

from __future__ import annotations

import asyncio
import contextvars
import ctypes
import dataclasses
import hashlib
import inspect
import io
import json
import math
import re
import threading
import time
import uuid
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import httpx
import pytest
from any_llm.exceptions import ContextLengthExceededError, ProviderError, RateLimitError, UnsupportedParameterError
from any_llm.types.completion import CreateEmbeddingResponse, Embedding, Usage
from fastapi.testclient import TestClient
from sqlalchemy import delete, select, update
from sqlalchemy import text as sql
from sqlalchemy.exc import DBAPIError, OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import Session

from any_vector import (
    AnyVector,
    AuthenticationError,
    Capability,
    DimensionMismatchError,
    Point,
    ProviderTimeoutError,
    WriteNotConfirmedError,
)
from any_vector import ProviderError as VectorDatabaseError
from gateway import main
from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.api.deps import build_vector_store_ingestion
from gateway.api.deps.vector_stores import get_vector_database_opener
from gateway.api.main import run_vector_store_ingestion
from gateway.api.routes import _passthrough
from gateway.api.routes._vector_store_ingestion import GatewayEmbedder
from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.exceptions.vector_stores_exceptions import VectorDatabaseUnavailableError
from gateway.log_config import logger as gateway_logger
from gateway.models.api_keys import APIKey
from gateway.models.tenancy import Organization, Workspace
from gateway.models.usage import UsageLog
from gateway.models.users import User
from gateway.models.vector_stores import (
    VectorStore,
    VectorStoreChunk,
    VectorStoreFile,
    VectorStoreFilePublication,
    VectorStoreJob,
    VectorStoreJobStatus,
    VectorStoreLeftover,
    VectorStoreReindex,
)
from gateway.repositories.vector_stores.vector_store_file_repository import VectorStoreFileRepository
from gateway.repositories.vector_stores.vector_store_job_repository import VectorStoreJobRepository
from gateway.repositories.vector_stores.vector_store_repository import VectorStoreRepository
from gateway.services import file_extractors, provider_kwargs
from gateway.services.secret_box import generate_secret_key
from gateway.services.vector_stores import (
    AnyVectorDatabases,
    VectorDatabaseOpener,
    VectorStoreIngestion,
    _database,
    _ingestion,
)
from gateway.services.vector_stores._database import OwnedDatabaseTransport
from gateway.services.vector_stores._idle import work_queued
from gateway.types.key_scope import KeyScopeSet

from ._vector_database_fake import FakeDatabases, run_removals, run_removals_to_the_end
from .conftest import ALL_KEY_SCOPES

_STORES = f"{API_ROOT}/vector_stores"
_MODEL = "openai:text-embedding-3-small"
_DIMENSION = 8
# About 300 estimated tokens: four chunks at the smallest static size (100 tokens, 20 overlap).
_TEXT = " ".join(f"Paragraph {n} talks about subject {n}, and nothing else of note." for n in range(30))
_SMALL_CHUNKS = {"type": "static", "static": {"max_chunk_size_tokens": 100, "chunk_overlap_tokens": 20}}


@pytest.fixture(autouse=True)
def _secret_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    # A write tried again in process does not wait between tries here.
    monkeypatch.setattr(_ingestion, "_WRITE_RETRY_WAITS", (0.0, 0.0))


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


_SMALL = "openai:text-embedding-3-small"


def _vector_of(text: str, dimension: int = _DIMENSION, model: str = _SMALL) -> list[float]:
    """``model``'s vector for ``text``: a different one for each text and model, so a point shows which text it
    embeds and which model embedded it."""
    digest = hashlib.sha256(f"{model}\n{text}".encode()).digest()
    return [digest[n % len(digest)] / 255 + 0.01 for n in range(dimension)]


class Embeddings:
    """Stands in for any-llm's embedding call: a vector per input, and a record of every input embedded."""

    def __init__(self, dimension: int = _DIMENSION) -> None:
        self.dimension = dimension
        self.inputs: list[list[str]] = []
        # The model each call reached, as any-llm was asked for it.
        self.models: list[str] = []
        self.before: Callable[[], None | Awaitable[None]] | None = None
        # The model refuses, as too long, any call holding an input longer than this many characters.
        self.max_chars: int | None = None
        self.refused: list[list[str]] = []
        # Raised by every call, as a provider's failure would be.
        self.error: Exception | None = None
        # The ``dimensions`` each call asked for, and whether the model refuses that parameter as any-llm says.
        self.dimensions: list[int | None] = []
        self.refuses_dimensions = False
        # The indexes the next call answers with in place of 0..n-1, as a faulty provider might.
        self.indexes: list[int] | None = None
        # Faults the next calls answer with, one per call, as a faulty provider might: "empty" (the first vector
        # empty), "ragged" (the last vector one value short), "nan" (a value not a number), "null" (a value missing),
        # or None (none).
        self.faults: list[str | None] = []

    async def __call__(self, **kwargs: Any) -> CreateEmbeddingResponse:
        inputs = kwargs["inputs"]
        inputs = [inputs] if isinstance(inputs, str) else list(inputs)
        model = f"{kwargs.get('provider')}:{kwargs['model']}"
        self.models.append(model)
        self.dimensions.append(kwargs.get("dimensions"))
        if self.refuses_dimensions and kwargs.get("dimensions") is not None:
            self.refused.append(inputs)
            raise UnsupportedParameterError("dimensions", "openai", "This model does not take dimensions.")
        if self.error is not None:
            self.refused.append(inputs)
            raise self.error
        if self.max_chars is not None and any(len(text) > self.max_chars for text in inputs):
            self.refused.append(inputs)
            raise ContextLengthExceededError(
                "This model's maximum context length is 8192 tokens", provider_name="openai"
            )
        self.inputs.append(inputs)
        if self.before is not None:
            waiting = self.before()
            if inspect.isawaitable(waiting):
                await waiting
        indexes, self.indexes = self.indexes or list(range(len(inputs))), None
        data = [
            Embedding(embedding=_vector_of(text, self.dimension, model), index=index, object="embedding")
            for index, text in zip(indexes, inputs, strict=True)
        ]
        fault = self.faults.pop(0) if self.faults else None
        if fault == "empty":
            data[0] = Embedding(embedding=[], index=indexes[0], object="embedding")
        elif fault == "ragged":
            data[-1] = Embedding(embedding=data[-1].embedding[:-1], index=indexes[-1], object="embedding")
        elif fault == "nan":
            data[0] = Embedding(embedding=[math.nan, *data[0].embedding[1:]], index=indexes[0], object="embedding")
        elif fault == "null":
            data[0].embedding[0] = cast(float, None)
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
    return build_vector_store_ingestion(
        app, config, GatewayEmbedder(app, config), databases=databases, worker=name, clock=clock
    )


def _run(client: TestClient, worker: VectorStoreIngestion) -> bool:
    portal = client.portal
    assert portal is not None
    return portal.call(worker.run_once)


def _sweep(client: TestClient, worker: VectorStoreIngestion) -> bool:
    portal = client.portal
    assert portal is not None
    return portal.call(worker.sweep_kept)


class _Deadline:
    """The per-job time limit, made to run out when a test says so rather than after a wall-clock delay.

    A worker built with ``vector_store_ingestion_job_timeout_sec=_Deadline.SECONDS`` gets a limit too long to
    reach; :meth:`expire` ends the latest such limit at once, from the loop or from any thread.
    """

    SECONDS = 4242

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._limits: list[tuple[asyncio.AbstractEventLoop, asyncio.Timeout]] = []
        real = asyncio.timeout

        def timeout(delay: float | None) -> asyncio.Timeout:
            limit = real(delay)
            if delay == self.SECONDS:
                self._limits.append((asyncio.get_running_loop(), limit))
            return limit

        monkeypatch.setattr(asyncio, "timeout", timeout)

    def expire(self) -> None:
        loop, limit = self._limits[-1]
        loop.call_soon_threadsafe(lambda: limit.reschedule(loop.time()))


def _wait_until(check: Callable[[], bool], *, seconds: float = 10) -> None:
    """Poll ``check`` until it holds, failing after ``seconds``."""
    deadline = time.monotonic() + seconds
    while not check():
        if time.monotonic() > deadline:
            pytest.fail(f"still not true after {seconds} seconds")
        time.sleep(0.01)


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
    chunking: dict[str, Any] = _SMALL_CHUNKS,
) -> str:
    uploaded = client.post(
        f"{API_ROOT}/files",
        headers=headers,
        files={"file": (name, content, "text/plain")},
        data={"purpose": "assistants"},
    )
    assert uploaded.status_code == 200, uploaded.text
    file_id: str = uploaded.json()["id"]
    body: dict[str, Any] = {"file_id": file_id, "chunking_strategy": chunking}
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


def _failed_row(test_db: Session, store_id: str, file_id: str) -> VectorStoreFile:
    """The attachment as stored, failed: read from the database, since the key that made it may no longer read it."""
    test_db.expire_all()
    row = test_db.get(VectorStoreFile, (store_id, file_id))
    assert row is not None and row.status == "failed", row and row.status
    return row


def _take_over(test_db: Session, file_id: str) -> None:
    """Give the file's job to another worker, as one that found its lease run out would take it."""
    test_db.execute(
        update(VectorStoreJob)
        .where(VectorStoreJob.file_id == file_id)
        .values(attempts=VectorStoreJob.attempts + 1, claimed_by="another-worker")
    )
    test_db.commit()


def _assert_taken_over(test_db: Session, file_id: str) -> None:
    """The job is still the other worker's (``_take_over``): the first one neither ended it nor handed it back."""
    test_db.expire_all()
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert (job.status, job.claimed_by, job.attempts) == ("running", "another-worker", 2)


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

    recorded = test_db.execute(select(VectorStoreChunk.chunk_id).where(VectorStoreChunk.file_id == file_id)).scalars()
    assert set(recorded) == set(points)
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert job.status == "succeeded"
    assert job.api_key_id == api_key_obj["id"]
    assert first.id == VectorStoreIngestion.chunk_id(ready, file_id, job.generation, 1, 0)
    assert first.metadata["ingestion_id"] == str(job.generation)
    # Every call went to the workspace's own database, with its own key.
    assert {(opened.api_base, opened.api_key) for opened in fake_db.state.opened} == {
        ("https://1.1.1.1:6333", "qdrant-fake-secret-1234")
    }
    row = test_db.execute(select(VectorStoreFile).where(VectorStoreFile.file_id == file_id)).scalar_one()
    assert row.published_generation == job.generation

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


@pytest.mark.parametrize("failure", ["failing_upserts", "partial_upserts", "unconfirmed_upserts"])
def test_a_failed_write_is_tried_again_with_the_vectors_already_paid_for(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    failure: str,
) -> None:
    """A write that failed, landed in part, or landed unconfirmed is tried again in process: no new embedding."""
    file_id = _attach(client, api_key_header, ready)
    worker = _worker(client, fake_db, vector_store_ingestion_embedding_batch=2)
    calls = {"n": 0}

    def fail_second_write() -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            setattr(fake_db.state, failure, 1)

    embeddings.before = fail_second_write
    assert _run(client, worker) is True

    assert _file(client, api_key_header, ready, file_id)["status"] == "completed"
    points = _points(fake_db, ready)
    assert len(embeddings.embedded) == len(points)
    assert sorted(point.metadata["chunk_index"] for point in points.values()) == list(range(len(points)))
    assert fake_db.state.upserts == len(embeddings.inputs) + 1


def test_a_retried_job_resumes_after_its_recorded_batches(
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

    def fail_second_embedding() -> None:
        # The second batch's embedding fails, as a provider's outage would, before anything of it is written.
        calls["n"] += 1
        if calls["n"] == 2:
            raise ProviderError("The provider is unavailable", provider_name="openai")

    embeddings.before = fail_second_embedding
    assert _run(client, worker) is True
    embeddings.before = None
    test_db.expire_all()
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert job.status == "queued"
    assert job.attempts == 1
    assert job.checkpoint is not None
    assert {key: job.checkpoint[key] for key in ("index_version", "next_ordinal")} == {
        "index_version": 1,
        "next_ordinal": 1,
    }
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
    assert len(embeddings.embedded) == len(points) + 1  # the batch whose embedding failed was embedded again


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
    # Fixed wording: whoever reads the store need not see the budget's own refusal, which can name its spend.
    assert failed["last_error"]["message"] == (
        "The embedding calls were refused: a budget that applies to this key is spent. "
        "Attach the file again to try once more."
    )
    assert embeddings.inputs == []
    assert _points(fake_db, ready) == {}
    store = client.get(f"{_STORES}/{ready}", headers=api_key_header).json()
    assert store["file_counts"]["failed"] == 1


def test_a_budget_refusal_part_way_keeps_what_was_paid_for_and_attaching_again_resumes(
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
    worker = _worker(client, fake_db, vector_store_ingestion_embedding_batch=1)
    assert _run(client, worker) is True

    failed = _file(client, api_key_header, ready, file_id)
    assert failed["status"] == "failed", failed
    assert "budget" in failed["last_error"]["message"].lower()
    assert "kept for 7 days: attach the file again" in failed["last_error"]["message"]
    kept = _points(fake_db, ready)
    assert len(kept) == len(embeddings.inputs) == 1
    # The kept chunk is reported as the failed file's, in bytes and count.
    assert failed["usage_bytes"] == len(next(iter(kept.values())).text.encode())
    row = test_db.execute(select(VectorStoreFile).where(VectorStoreFile.file_id == file_id)).scalar_one()
    assert row.chunk_count == 1
    assert test_db.execute(select(VectorStoreChunk).where(VectorStoreChunk.file_id == file_id)).first() is not None

    # The budget is lifted, and the file attached again with nothing of its own: it carries on.
    embeddings.before = None
    test_db.execute(update(_user_table()).where(_user_table().c.user_id == "default").values(budget_id=None))
    test_db.commit()
    again = client.post(f"{_STORES}/{ready}/files", json={"file_id": file_id}, headers=api_key_header)
    assert again.status_code == 200, again.text
    assert again.json()["status"] == "in_progress"
    assert _run(client, worker) is True

    assert _file(client, api_key_header, ready, file_id)["status"] == "completed"
    points = _points(fake_db, ready)
    assert set(kept) <= set(points)
    # The chunk embedded before the refusal was not embedded again.
    assert len(embeddings.embedded) == len(points)


def test_attaching_again_a_file_that_failed_for_good_is_refused(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
) -> None:
    file_id = _attach(client, api_key_header, ready, content=b"   ", name="blank.txt")
    assert _run(client, _worker(client, fake_db)) is True
    assert _file(client, api_key_header, ready, file_id)["status"] == "failed"

    again = client.post(f"{_STORES}/{ready}/files", json={"file_id": file_id}, headers=api_key_header)

    assert again.status_code == 409


def _user_table() -> Any:
    from gateway.models.users import User

    return User.__table__


@pytest.mark.parametrize("at_call", [1, 2], ids=["before-any-write", "after-a-write"])
def test_a_file_removed_mid_job_leaves_no_chunks(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    at_call: int,
) -> None:
    """Only an attempt that recorded a chunk has any to delete: one that recorded none sends the database nothing."""
    file_id = _attach(client, api_key_header, ready)

    def remove() -> None:
        if len(embeddings.inputs) != at_call:
            return
        # As the remove route does once it has cleaned the database: the row goes, and its job with it.
        test_db.execute(delete(VectorStoreFile).where(VectorStoreFile.file_id == file_id))
        test_db.commit()

    embeddings.before = remove
    assert _run(client, _worker(client, fake_db, vector_store_ingestion_embedding_batch=1)) is True

    assert _points(fake_db, ready) == {}
    assert test_db.execute(select(VectorStoreJob)).first() is None
    assert len(embeddings.inputs) == at_call
    assert fake_db.state.upserts == len(fake_db.state.filtered_deletes) == at_call - 1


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
        # Deleted while its collection did not exist yet, so the delete dropped nothing, and recorded as the route does.
        test_db.execute(delete(VectorStore).where(VectorStore.id == store_id))
        test_db.add(
            VectorStoreLeftover(
                workspace_id=uuid.UUID(workspace_id),
                vector_store_id=store_id,
                collection_names=[f"otari_{store_id}_v1"],
                generations=[],
            )
        )
        test_db.commit()

    fake_db.state.after_create = delete_store
    assert _run(client, _worker(client, fake_db)) is True

    test_db.expire_all()
    assert test_db.get(VectorStore, store_id) is None
    assert fake_db.state.creates == 1
    assert fake_db.state.collections == {}


def test_two_workers_never_take_the_same_job(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    """Two workers compete for one job: one takes it, the other finds nothing."""
    file_id = _attach(client, api_key_header, ready)
    one, two = _worker(client, fake_db, name="one"), _worker(client, fake_db, name="two")

    async def both() -> list[bool]:
        return list(await asyncio.gather(one.run_once(), two.run_once()))

    portal = client.portal
    assert portal is not None
    assert sorted(portal.call(both)) == [False, True]

    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert (job.status, job.attempts) == ("succeeded", 1)
    assert len(embeddings.embedded) == len(_points(fake_db, ready))


def test_two_workers_take_two_jobs_one_each(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    first = _attach(client, api_key_header, ready, name="a.txt")
    second = _attach(client, api_key_header, ready, name="b.txt")
    # With no cap on a workspace's share, as a deployment with one workspace runs.
    uncapped: dict[str, Any] = {"vector_store_ingestion_max_running_per_workspace": 0}
    one, two = _worker(client, fake_db, name="one", **uncapped), _worker(client, fake_db, name="two", **uncapped)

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


def test_jobs_are_taken_in_the_order_they_became_ready(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    """A job whose lease expired long ago comes before one queued since, so takeovers cannot starve."""
    stale = _attach(client, api_key_header, ready, name="stale.txt")
    queued = _attach(client, api_key_header, ready, name="queued.txt")
    clock = Clock()
    long_ago = clock.now - timedelta(hours=2)
    test_db.execute(
        update(VectorStoreJob)
        .where(VectorStoreJob.file_id == stale)
        .values(status="running", attempts=1, claimed_by="dead", claimed_at=long_ago, heartbeat_at=long_ago)
    )
    test_db.execute(
        update(VectorStoreJob).where(VectorStoreJob.file_id == queued).values(run_after=clock.now - timedelta(hours=1))
    )
    test_db.commit()

    assert _run(client, _worker(client, fake_db, clock=clock)) is True

    assert _file(client, api_key_header, ready, stale)["status"] == "completed"
    assert _file(client, api_key_header, ready, queued)["status"] == "in_progress"


def test_an_attempt_that_runs_too_long_is_stopped_and_retried(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    deadline = _Deadline(monkeypatch)
    cancelled = []

    async def hang() -> None:
        deadline.expire()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    embeddings.before = hang
    assert _run(client, _worker(client, fake_db, vector_store_ingestion_job_timeout_sec=_Deadline.SECONDS)) is True

    assert cancelled == [True]  # the limit stopped the embedding call itself
    test_db.expire_all()
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert job.status == "queued"
    assert job.last_error is not None and "longer than" in job.last_error
    assert _file(client, api_key_header, ready, file_id)["status"] == "in_progress"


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


def test_a_delete_an_older_versions_dead_worker_sent_removes_nothing_the_takeover_publishes(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    clock = Clock()
    worker = _retried_after_one_batch(client, fake_db, embeddings, clock)
    sent = set(_points(fake_db, ready))
    # The older version's claim counts the attempt and leaves the checkpoint as it found it.
    test_db.execute(
        update(VectorStoreJob)
        .where(VectorStoreJob.file_id == file_id)
        .values(status="running", attempts=2, claimed_by="older", claimed_at=clock.now, heartbeat_at=clock.now)
    )
    test_db.commit()
    clock.now += timedelta(hours=1)

    assert _run(client, worker) is True
    for chunk_id in sent:
        fake_db.state.collections[f"otari_{ready}_v1"].pop(chunk_id, None)
    _assert_published_exactly(fake_db, test_db, ready, file_id)


def _stop_once_reached(client: TestClient, worker: VectorStoreIngestion, reached: asyncio.Event, what: str) -> None:
    """Run one job and cancel it, as shutdown does, once ``reached`` is set. Fails at once, with how the worker
    ended, when it ends before."""

    async def stop() -> None:
        run = asyncio.create_task(worker.run_once())
        waiting = asyncio.create_task(reached.wait())
        try:
            done, _ = await asyncio.wait({run, waiting}, timeout=30, return_when=asyncio.FIRST_COMPLETED)
            if run in done:
                outcome = run.exception() or run.result()
                pytest.fail(f"the worker ended before {what}: {outcome!r}")
            if not done:
                pytest.fail(f"{what} not reached within 30 seconds")
        finally:
            for task in (run, waiting):
                task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await task

    portal = client.portal
    assert portal is not None
    portal.call(stop)


def _stop_mid_job(client: TestClient, worker: VectorStoreIngestion, embeddings: Embeddings, *, at_call: int) -> None:
    """Run one job and cancel it, as shutdown does, while its ``at_call``-th embedding call is waiting."""
    reached = asyncio.Event()
    calls = {"n": 0}

    async def hang_at_call() -> None:
        calls["n"] += 1
        if calls["n"] == at_call:
            reached.set()
            await asyncio.sleep(3600)

    embeddings.before = hang_at_call

    try:
        _stop_once_reached(client, worker, reached, f"embedding call {at_call}")
    finally:
        embeddings.before = None


def test_a_job_stopped_at_shutdown_is_handed_back_without_spending_an_attempt(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    worker = _worker(client, fake_db, vector_store_ingestion_embedding_batch=1)

    _stop_mid_job(client, worker, embeddings, at_call=2)

    test_db.expire_all()
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    # The attempt does not count, but its number is not given out again.
    assert (job.status, job.attempts, job.uncounted_attempts, job.claimed_by) == ("queued", 1, 1, None)
    assert job.checkpoint is not None and job.checkpoint["next_ordinal"] == 1
    # Picked up at once by the next worker, and carried on.
    assert _run(client, worker) is True
    assert _file(client, api_key_header, ready, file_id)["status"] == "completed"
    test_db.expire_all()
    assert test_db.execute(select(VectorStoreJob.attempts)).scalar_one() == 2


@pytest.mark.parametrize("ending", ["_retry_or_fail", "_fail"])
def test_a_job_stopped_at_shutdown_while_its_failure_is_recorded_is_handed_back(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
) -> None:
    """Shutdown lands while the attempt's failure is being recorded, and that never commits: the job is handed
    back at once rather than left running until its lease runs out."""
    file_id = _attach(client, api_key_header, ready)
    monkeypatch.setattr(_ingestion, "_SETTLE_SECONDS", 0.05)
    embeddings.error = (
        ProviderError("The provider is unavailable", provider_name="openai")
        if ending == "_retry_or_fail"
        else ProviderError("This model does not make embeddings", provider_name="openai", status_code=400)
    )
    reached = asyncio.Event()

    async def never_commits(*args: Any, **kwargs: Any) -> None:
        reached.set()
        await asyncio.sleep(3600)

    monkeypatch.setattr(VectorStoreIngestion, ending, never_commits)
    worker = _worker(client, fake_db)

    _stop_once_reached(client, worker, reached, f"its {ending}")

    test_db.expire_all()
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert (job.status, job.uncounted_attempts, job.claimed_by) == ("queued", 1, None)


def test_a_job_stopped_while_its_failures_cleanup_runs_starts_again_from_the_first_chunk(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shutdown lands once a permanent failure has deleted the batches its checkpoint counts and before the failure
    is recorded. The attempt that takes the job back embeds every chunk again, rather than publish the file
    without the deleted ones."""
    file_id = _attach(client, api_key_header, ready)
    monkeypatch.setattr(_ingestion, "_SETTLE_SECONDS", 0.05)
    settings: dict[str, Any] = {"vector_store_ingestion_embedding_batch": 1}
    refusal = ProviderError("No such model", provider_name="openai", status_code=400)

    def refuse_the_third_batch() -> None:
        if len(embeddings.inputs) == 2:
            embeddings.error = refusal

    embeddings.before = refuse_the_third_batch
    reached = asyncio.Event()
    clean_up = VectorStoreIngestion._delete_file_chunks
    cleaned: list[tuple[int, bool]] = []

    async def stopped_once_deleted(self: VectorStoreIngestion, *args: Any) -> bool:
        written = len(_points(fake_db, ready))
        cleaned.append((written, await clean_up(self, *args)))
        reached.set()
        await asyncio.sleep(3600)
        return True

    with monkeypatch.context() as patched:
        patched.setattr(VectorStoreIngestion, "_delete_file_chunks", stopped_once_deleted)
        _stop_once_reached(client, _worker(client, fake_db, **settings), reached, "the cleanup")
    assert cleaned == [(2, True)]
    assert _points(fake_db, ready) == {}

    embeddings.before = embeddings.error = None
    embeddings.inputs.clear()
    assert _run(client, _worker(client, fake_db, **settings)) is True

    done = _file(client, api_key_header, ready, file_id)
    assert done["status"] == "completed"
    test_db.expire_all()
    row = test_db.get(VectorStoreFile, (ready, file_id))
    assert row is not None
    points = _points(fake_db, ready)
    assert row.chunk_count == len(points) == len(embeddings.embedded) > 2
    assert {point.metadata["ingestion_id"] for point in points.values()} == {str(row.published_generation)}


def test_a_job_that_died_on_its_last_attempt_fails_and_keeps_what_it_wrote_until_the_sweep(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    _stop_mid_job(client, _worker(client, fake_db, vector_store_ingestion_embedding_batch=1), embeddings, at_call=3)
    assert len(_points(fake_db, ready)) == 2
    # Its worker died holding its fifth attempt, the last one.
    old = datetime.now(UTC) - timedelta(hours=1)
    test_db.execute(
        update(VectorStoreJob)
        .where(VectorStoreJob.file_id == file_id)
        .values(
            status="running",
            attempts=5,
            uncounted_attempts=0,
            claimed_by="dead",
            claimed_at=old,
            heartbeat_at=old,
            checkpoint={**(_published(test_db, file_id)[1].checkpoint or {}), "claim": 5},
        )
    )
    test_db.commit()
    embedded = len(embeddings.embedded)

    assert _run(client, _worker(client, fake_db)) is True

    failed = _file(client, api_key_header, ready, file_id)
    assert failed["status"] == "failed"
    assert failed["last_error"]["code"] == "server_error"
    assert "attach the file again to carry on" in failed["last_error"]["message"]
    assert len(embeddings.embedded) == embedded
    test_db.expire_all()
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    # What the dead attempt wrote stays until the retention sweep, which its deadline lets find it.
    assert job.kept_until is not None and len(_points(fake_db, ready)) == 2
    assert job.checkpoint is not None and job.checkpoint["next_ordinal"] == 2
    assert failed["usage_bytes"] > 0
    assert len(test_db.execute(select(VectorStoreChunk).where(VectorStoreChunk.file_id == file_id)).all()) == 2


def _old_and_new_workers(
    client: TestClient, fake_db: FakeDatabases
) -> tuple[VectorStoreIngestion, VectorStoreIngestion]:
    """Two workers whose clocks are an hour apart, so the new one finds the old one's lease long run out."""
    later = Clock()
    later.now += timedelta(hours=1)
    old = _worker(client, fake_db, name="old", clock=Clock(), vector_store_ingestion_embedding_batch=1)
    new = _worker(client, fake_db, name="new", clock=later, vector_store_ingestion_embedding_batch=1)
    return old, new


def _assert_published_exactly(fake_db: FakeDatabases, test_db: Session, store_id: str, file_id: str) -> uuid.UUID:
    """The published generation holds exactly what the completing attempt wrote, one representation per chunk.

    Its live points are the ids recorded under it, and each chunk is there once: whole, or as the parts of one
    split, never both and never two splits. Returns the published generation.
    """
    test_db.expire_all()
    row = test_db.execute(
        select(VectorStoreFile).where(VectorStoreFile.vector_store_id == store_id, VectorStoreFile.file_id == file_id)
    ).scalar_one()
    assert row.status == "completed" and row.published_generation is not None
    published = row.published_generation
    live = {
        point_id: point
        for point_id, point in _points(fake_db, store_id).items()
        if point.metadata["file_id"] == file_id and point.metadata["ingestion_id"] == str(published)
    }
    recorded = set(
        test_db.execute(
            select(VectorStoreChunk.chunk_id).where(
                VectorStoreChunk.vector_store_id == store_id,
                VectorStoreChunk.file_id == file_id,
                VectorStoreChunk.generation == published,
            )
        ).scalars()
    )
    assert set(live) == recorded
    by_ordinal: dict[int, list[str]] = {}
    for point in live.values():
        by_ordinal.setdefault(point.metadata["chunk_index"], []).append(point.metadata.get("chunk_part", ""))
    assert sorted(by_ordinal) == list(range(row.chunk_count))
    for parts in by_ordinal.values():
        # A whole chunk alone, or leaves of one halving tree: no part is a prefix of another, and they tile it.
        assert parts == [""] or ("" not in parts and _tiles(parts)), parts
    return published


def _tiles(parts: list[str]) -> bool:
    """Whether halving paths ("0", "10", "11") are the leaves of one split: their sizes add up to the whole."""
    return (
        len(set(parts)) == len(parts)
        and abs(sum(2.0 ** -len(part) for part in parts) - 1) < 1e-9
        and not any(a != b and b.startswith(a) for a in parts for b in parts)
    )


def _recorded(test_db: Session, file_id: str) -> set[str]:
    test_db.expire_all()
    return set(test_db.execute(select(VectorStoreChunk.chunk_id).where(VectorStoreChunk.file_id == file_id)).scalars())


def _published(test_db: Session, file_id: str) -> tuple[VectorStoreFile, VectorStoreJob]:
    test_db.expire_all()
    row = test_db.execute(select(VectorStoreFile).where(VectorStoreFile.file_id == file_id)).scalar_one()
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    return row, job


@pytest.mark.parametrize("by_filter", [True, False], ids=["by-filter", "by-id"])
def test_a_write_that_lands_after_a_takeover_completed_changes_nothing_it_published(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    by_filter: bool,
) -> None:
    """The old worker's write is on its way when its lease runs out; the new worker carries on from that batch and
    completes before the write lands. It holds the same chunks under the same ids, so nothing published changes."""
    if not by_filter:
        fake_db.state.capabilities = frozenset(Capability) - {Capability.DELETE_BY_FILTER}
    file_id = _attach(client, api_key_header, ready)
    first = _published(test_db, file_id)[1].generation
    old, new = _old_and_new_workers(client, fake_db)
    upserts = {"n": 0}
    ran: list[bool] = []
    published: dict[str, Any] = {}

    async def take_over_while_the_second_write_is_on_its_way() -> None:
        upserts["n"] += 1
        if upserts["n"] != 2:
            return
        ran.append(await asyncio.wait_for(new.run_once(), timeout=30))
        published.update(_points(fake_db, ready))

    fake_db.state.before_upsert = take_over_while_the_second_write_is_on_its_way
    assert _run(client, old) is True
    assert ran == [True]

    row, job = _published(test_db, file_id)
    assert row.status == "completed" and row.published_generation == job.generation
    assert row.published_generation == first
    assert _points(fake_db, ready) == published and len(published) == row.chunk_count
    _assert_published_exactly(fake_db, test_db, ready, file_id)
    # Only the batch whose write was on its way was embedded twice.
    assert len(embeddings.embedded) == len(published) + 1
    assert client.delete(f"{_STORES}/{ready}/files/{file_id}", headers=api_key_header).status_code == 200
    run_removals(client, fake_db)
    assert _points(fake_db, ready) == {}


@pytest.mark.parametrize("takeover", ["during-the-cleanup", "before-the-cleanup"])
@pytest.mark.parametrize("by_filter", [True, False], ids=["by-filter", "by-id"])
def test_a_cleanup_that_lands_after_a_takeover_completed_deletes_nothing_it_published(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    by_filter: bool,
    takeover: str,
) -> None:
    """The old worker fails for good, and the new worker completes the file before the old one's cleanup lands.

    Taken over while the cleanup is on its way, or before the old worker reads which generations to delete.
    """
    if not by_filter:
        fake_db.state.capabilities = frozenset(Capability) - {Capability.DELETE_BY_FILTER}
    file_id = _attach(client, api_key_header, ready)
    old, new = _old_and_new_workers(client, fake_db)
    upserts = {"n": 0}
    deletes = {"n": 0}
    ran: list[bool] = []
    published: dict[str, Any] = {}

    async def complete_with_the_new_worker() -> None:
        ran.append(await asyncio.wait_for(new.run_once(), timeout=30))
        published.update(_points(fake_db, ready))

    async def refuse_the_second_write() -> None:
        upserts["n"] += 1
        if upserts["n"] == 2:
            if takeover == "before-the-cleanup":
                await complete_with_the_new_worker()
            raise DimensionMismatchError("fake", None, expected=_DIMENSION, actual=_DIMENSION + 1)

    async def take_over_while_the_cleanup_is_on_its_way() -> None:
        deletes["n"] += 1
        if deletes["n"] == 1 and takeover == "during-the-cleanup":
            await complete_with_the_new_worker()

    fake_db.state.before_upsert = refuse_the_second_write
    fake_db.state.before_delete = take_over_while_the_cleanup_is_on_its_way
    assert _run(client, old) is True
    assert ran == [True]

    row, job = _published(test_db, file_id)
    assert row.status == "completed" and row.published_generation == job.generation
    assert published and _points(fake_db, ready) == published
    assert {p.metadata["ingestion_id"] for p in published.values()} == {str(job.generation)}
    assert len(published) == row.chunk_count


def test_a_file_removed_and_attached_again_mid_job_keeps_the_new_attachments_chunks(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    """The old job's cleanup deletes its own generation only, even after the new job has written all of its."""
    file_id = _attach(client, api_key_header, ready)
    old = _worker(client, fake_db, name="old", vector_store_ingestion_embedding_batch=1)
    new = _worker(client, fake_db, name="new", vector_store_ingestion_embedding_batch=1)
    calls = {"n": 0}
    ran: list[bool] = []

    async def replace_and_ingest_the_new_attachment() -> None:
        calls["n"] += 1
        if calls["n"] != 2:
            return
        # As the remove route does, then a new attach: a new attachment and a new job for the same file.
        test_db.execute(delete(VectorStoreFile).where(VectorStoreFile.file_id == file_id))
        test_db.add(
            VectorStoreFile(
                vector_store_id=ready, file_id=file_id, status="in_progress", chunking_strategy=_SMALL_CHUNKS
            )
        )
        test_db.flush()
        test_db.add(VectorStoreJob(vector_store_id=ready, file_id=file_id, api_key_id=api_key_obj["id"]))
        test_db.commit()
        ran.append(await new.run_once())

    embeddings.before = replace_and_ingest_the_new_attachment
    assert _run(client, old) is True
    assert ran == [True]

    assert _file(client, api_key_header, ready, file_id)["status"] == "completed"
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    row = test_db.execute(select(VectorStoreFile).where(VectorStoreFile.file_id == file_id)).scalar_one()
    points = _points(fake_db, ready)
    assert len(points) == row.chunk_count >= 3
    assert {point.metadata["ingestion_id"] for point in points.values()} == {str(job.generation)}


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
    # Both files of one workspace at once, so with no cap on its share of the workers.
    uncapped: dict[str, Any] = {"vector_store_ingestion_max_running_per_workspace": 0}
    one, two = _worker(client, fake_db, name="one", **uncapped), _worker(client, fake_db, name="two", **uncapped)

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


def test_a_store_made_after_the_default_model_changed_gets_its_collection_from_its_first_file(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    test_db: Session,
) -> None:
    """A new default model clears the old model's dimension, so the store waits for ingestion to learn it."""
    url = f"{API_ROOT}/workspaces/{workspace_id}/vector-database"
    response = client.put(
        url,
        json={
            "provider": "qdrant",
            "api_base": "https://1.1.1.1:6333",
            "api_key": "qdrant-fake-secret-1234",
            "default_embedding_model": "openai:text-embedding-3-large",
            "default_embedding_dimension": _DIMENSION * 2,
        },
        headers=master_key_header,
    )
    assert response.status_code == 200, response.text
    patched = client.patch(url, json={"default_embedding_model": _MODEL}, headers=master_key_header)
    assert patched.json()["default_embedding_dimension"] is None
    store_id = _store(client, api_key_header)
    assert client.get(f"{_STORES}/{store_id}", headers=api_key_header).json()["embedding_dimension"] is None
    file_id = _attach(client, api_key_header, store_id)

    assert _run(client, _worker(client, fake_db)) is True

    assert _file(client, api_key_header, store_id, file_id)["status"] == "completed"
    assert fake_db.state.dimensions[f"otari_{store_id}_v1"] == _DIMENSION
    test_db.expire_all()
    store = test_db.get(VectorStore, store_id)
    assert store is not None and store.collection_created and store.embedding_dimension == _DIMENSION


def test_a_store_on_the_deployments_database_is_not_written_once_that_database_changed(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """As the routes refuse it: the chunks would land in another database than the store's."""
    config = cast(Any, client.app).state.config
    for name, value in {
        "vector_store_database_provider": "qdrant",
        "vector_store_database_url": "http://10.0.0.1:6333",
        "vector_store_default_embedding_model": _MODEL,
        "vector_store_default_embedding_dimension": _DIMENSION,
    }.items():
        monkeypatch.setattr(config, name, value)
    store_id = _store(client, api_key_header)
    file_id = _attach(client, api_key_header, store_id)

    worker = _worker(client, fake_db, vector_store_database_url="http://10.0.0.2:6333")
    assert _run(client, worker) is True

    failed = _file(client, api_key_header, store_id, file_id)
    assert failed["status"] == "failed"
    assert "has changed since the store was created" in failed["last_error"]["message"]
    assert embeddings.inputs == []
    assert _points(fake_db, store_id) == {}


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


def test_a_file_exactly_at_each_limit_is_ingested(
    client: TestClient, api_key_header: dict[str, str], fake_db: FakeDatabases, embeddings: Embeddings, ready: str
) -> None:
    content = _TEXT.encode()
    first = _attach(client, api_key_header, ready, name="bytes.txt")
    assert _run(client, _worker(client, fake_db, vector_store_ingestion_max_file_bytes=len(content))) is True
    assert _file(client, api_key_header, ready, first)["status"] == "completed"

    chunks = len(_points(fake_db, ready))
    second = _attach(client, api_key_header, ready, name="chunks.txt")
    assert _run(client, _worker(client, fake_db, vector_store_ingestion_max_chunks_per_file=chunks)) is True
    assert _file(client, api_key_header, ready, second)["status"] == "completed"


def _second_key(client: TestClient, headers: dict[str, str]) -> tuple[str, dict[str, str]]:
    created = client.post(f"{API_ROOT}/keys", json={"key_name": "second", "scopes": ALL_KEY_SCOPES}, headers=headers)
    assert created.status_code == 200, created.text
    return created.json()["id"], {API_KEY_HEADER: f"Bearer {created.json()['key']}"}


def test_each_workspaces_chunks_go_to_its_own_database_with_its_own_key(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    organization = test_db.query(Organization).first()
    assert organization is not None
    other = Workspace(name="Other", organization_id=organization.id)
    test_db.add(other)
    test_db.flush()
    other_id = str(other.id)
    key_id, other_header = _second_key(client, master_key_header)
    test_db.execute(update(APIKey).where(APIKey.id == key_id).values(workspace_id=other.id))
    test_db.commit()
    connected = client.put(
        f"{API_ROOT}/workspaces/{other_id}/vector-database",
        json={
            "provider": "qdrant",
            "api_base": "https://8.8.8.8:6333",
            "api_key": "other-fake-secret-5678",
            "default_embedding_model": _MODEL,
            "default_embedding_dimension": _DIMENSION,
        },
        headers=master_key_header,
    )
    assert connected.status_code == 200, connected.text
    other_store = _store(client, other_header)
    _attach(client, api_key_header, ready)
    _attach(client, other_header, other_store)

    worker = _worker(client, fake_db)
    assert [_run(client, worker) for _ in range(3)] == [True, True, False]

    assert set(fake_db.state.written_to) == {
        ("https://1.1.1.1:6333", "qdrant-fake-secret-1234", f"otari_{ready}_v1"),
        ("https://8.8.8.8:6333", "other-fake-secret-5678", f"otari_{other_store}_v1"),
    }


def test_a_resumed_file_gets_its_tries_back_and_is_billed_to_the_key_that_resumed_it(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cast(Any, client.app).state.config, "client_country_header", "cf-ipcountry")
    file_id = _attach(client, api_key_header | {"CF-IPCountry": "FR"}, ready)
    fake_db.state.failing_upserts = len(_ingestion._WRITE_RETRY_WAITS) + 1
    worker = _worker(client, fake_db, vector_store_ingestion_max_attempts=1)
    assert _run(client, worker) is True
    assert _file(client, api_key_header, ready, file_id)["status"] == "failed"
    calls = len(embeddings.inputs)

    key_id, second = _second_key(client, master_key_header)
    raised = work_queued.raised
    resumed = client.post(
        f"{_STORES}/{ready}/files", json={"file_id": file_id}, headers=second | {"CF-IPCountry": "DE"}
    )
    assert resumed.status_code == 200, resumed.text
    assert work_queued.raised > raised
    assert _run(client, worker) is True

    assert _file(client, second, ready, file_id)["status"] == "completed"
    test_db.expire_all()
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert (job.attempts, job.uncounted_attempts, job.api_key_id, job.client_country) == (2, 1, key_id, "DE")
    billed = [row.api_key_id for row in test_db.execute(select(UsageLog)).scalars()]
    assert billed.count(api_key_obj["id"]) == calls
    assert billed.count(key_id) == len(embeddings.inputs) - calls > 0


def test_a_file_waiting_for_its_next_try_and_a_removal_not_yet_due_count_as_unfinished(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
) -> None:
    clock = Clock()
    worker = _worker(client, fake_db, clock=clock)
    portal = client.portal
    assert portal is not None
    assert not portal.call(worker.any_unfinished)
    file_id = _attach(client, api_key_header, ready)
    clock.now = datetime.now(UTC)
    fake_db.state.failing_upserts = len(_ingestion._WRITE_RETRY_WAITS) + 1
    assert _run(client, worker) is True
    assert _run(client, worker) is False
    assert portal.call(worker.any_unfinished)
    clock.now += timedelta(hours=1)
    assert _run(client, worker) is True
    assert not portal.call(worker.any_unfinished)

    assert not portal.call(worker.any_unremoved)
    assert client.delete(f"{_STORES}/{ready}/files/{file_id}", headers=api_key_header).status_code == 200
    clock.now = datetime.now(UTC)
    assert portal.call(worker.remove_once) is True
    assert portal.call(worker.remove_once) is False
    assert portal.call(worker.any_unremoved)


def test_a_worker_reports_on_its_job_while_a_step_hangs(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    worker = _worker(client, fake_db)
    worker._limits = dataclasses.replace(worker._limits, lease=timedelta(milliseconds=150))
    seen: list[tuple[datetime | None, datetime | None]] = []

    def reported() -> datetime | None:
        test_db.expire_all()
        at: datetime | None = test_db.execute(
            select(VectorStoreJob.heartbeat_at).where(VectorStoreJob.file_id == file_id)
        ).scalar_one()
        return at

    async def hang_until_two_reports() -> None:
        for _ in range(2):
            before = await asyncio.to_thread(reported)
            async with asyncio.timeout(10):
                while (now := await asyncio.to_thread(reported)) == before:
                    await asyncio.sleep(0.01)
            seen.append((before, now))

    embeddings.before = hang_until_two_reports
    assert _run(client, worker) is True

    assert len(seen) >= 2
    assert all(before is not None and now is not None and now > before for before, now in seen)
    assert _file(client, api_key_header, ready, file_id)["status"] == "completed"


def test_a_worker_whose_job_was_taken_embeds_no_further_batch(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It finds out before the next call, not at its next write."""
    file_id = _attach(client, api_key_header, ready)
    worker = _worker(client, fake_db, vector_store_ingestion_embedding_batch=1)

    async def written(*_args: Any) -> None:
        """Writes nothing, so no write finds the job gone."""

    async def take_the_job() -> None:
        await asyncio.to_thread(_take_over, test_db, file_id)

    async def unpinned(_self: Any, _claim: Any, _target: Any, _hash: str, _batch: Any, pieces: Any) -> Any:
        return pieces

    monkeypatch.setattr(VectorStoreIngestion, "_write", written)
    monkeypatch.setattr(VectorStoreIngestion, "_pin", unpinned)
    embeddings.before = take_the_job
    assert _run(client, worker) is True

    _assert_taken_over(test_db, file_id)
    assert len(embeddings.inputs) == 1


def test_a_write_cut_off_by_shutdown_costs_the_next_attempt_only_that_batch(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    first = _published(test_db, file_id)[1].generation
    monkeypatch.setattr(_ingestion, "_SETTLE_SECONDS", 0.05)
    reached = asyncio.Event()

    async def outlast_the_stop() -> None:
        if fake_db.state.upserts == 2:
            reached.set()
            await asyncio.sleep(3600)

    fake_db.state.before_upsert = outlast_the_stop
    worker = _worker(client, fake_db, vector_store_ingestion_embedding_batch=1)
    _stop_once_reached(client, worker, reached, "the second write")

    job = _published(test_db, file_id)[1]
    assert (job.status, job.uncounted_attempts, job.generation) == ("queued", 1, first)
    assert job.checkpoint is not None and job.checkpoint["next_ordinal"] == 1

    fake_db.state.before_upsert = None
    assert _run(client, worker) is True
    assert _assert_published_exactly(fake_db, test_db, ready, file_id) == first
    assert len(embeddings.embedded) == len(_points(fake_db, ready)) + 1


def test_a_forgotten_stores_collection_is_never_dropped_by_a_worker_that_also_created_it(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    test_db: Session,
) -> None:
    """Two files of a store with no collection yet both create it, which any-vector answers alike. One completes,
    the store is forgotten, and the other finds it gone."""
    _connect(client, master_key_header, workspace_id, None)
    store_id = _store(client, api_key_header)
    _attach(client, api_key_header, store_id, name="slow.txt")
    quick_id = _attach(client, api_key_header, store_id, name="quick.txt")
    kept: dict[str, Any] = {}
    ran: list[bool] = []
    forgets: list[int] = []

    async def complete_the_other_and_forget() -> None:
        fake_db.state.before_create = None
        ran.append(await _worker(client, fake_db, name="quick").run_once())
        kept.update(_points(fake_db, store_id))
        forgotten = await asyncio.to_thread(
            client.post,
            f"{API_ROOT}/workspaces/{workspace_id}/vector-stores/{store_id}/forget",
            headers=master_key_header,
        )
        forgets.append(forgotten.status_code)

    fake_db.state.before_create = complete_the_other_and_forget
    assert _run(client, _worker(client, fake_db, name="slow")) is True
    assert (ran, forgets) == ([True], [200])

    assert fake_db.state.creates == 2
    assert {point.metadata["file_id"] for point in kept.values()} == {quick_id}
    assert _points(fake_db, store_id) == kept


def test_forgetting_a_store_names_a_collection_a_worker_has_just_created(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    test_db: Session,
) -> None:
    """It stays, so whoever forgets the store is told of it, though the worker had not recorded it yet."""
    _connect(client, master_key_header, workspace_id, None)
    store_id = _store(client, api_key_header)
    _attach(client, api_key_header, store_id)
    named: list[tuple[int, str]] = []

    def forget() -> None:
        forgotten = client.post(
            f"{API_ROOT}/workspaces/{workspace_id}/vector-stores/{store_id}/forget", headers=master_key_header
        )
        named.append((forgotten.status_code, forgotten.text))

    async def forget_on_a_thread() -> None:
        await asyncio.to_thread(forget)

    fake_db.state.created = forget_on_a_thread
    assert _run(client, _worker(client, fake_db)) is True

    ((status, answer),) = named
    assert status == 200, answer
    assert f"otari_{store_id}_v1" in answer
    assert fake_db.state.collections == {f"otari_{store_id}_v1": {}}


def test_an_embedding_call_that_stalls_is_given_up_and_tried_again(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    # Short enough that the job's own limit, which fails the file instead, answers when the call has none.
    worker = _worker(client, fake_db, provider_request_timeout_seconds=0.05, vector_store_ingestion_job_timeout_sec=60)

    async def stall() -> None:
        await asyncio.sleep(3600)

    embeddings.before = stall
    assert _run(client, worker) is True

    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert (job.status, job.attempts, job.uncounted_attempts) == ("queued", 1, 0)
    assert job.last_error == "The embedding model could not be reached."


def test_file_bytes_that_never_arrive_are_given_up_and_tried_again(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_id = _attach(client, api_key_header, ready)

    async def stall(*_args: Any) -> bytes:
        await asyncio.sleep(3600)
        return b""

    monkeypatch.setattr(LocalDirFileStore, "get", stall)
    monkeypatch.setattr(_ingestion, "_READ_SECONDS", 0.05)
    assert _run(client, _worker(client, fake_db, vector_store_ingestion_job_timeout_sec=60)) is True

    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert (job.status, job.last_error) == ("queued", "The file's bytes could not be read.")


def test_a_files_text_is_let_go_before_its_chunks_are_embedded(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Text(str):
        """A text that can be weakly referenced."""

    held: list[weakref.ref[Text]] = []
    real = file_extractors.extract_text_sync

    def extract(*args: Any) -> Any:
        result = real(*args)
        text = Text(result.text)
        held.append(weakref.ref(text))
        return dataclasses.replace(result, text=text)

    alive: list[bool] = []

    def look() -> None:
        # Force no collection: the text must be released by refcounting, and a full
        # collection here can finalize another test's event-loop socket on this thread.
        alive.append(held[0]() is not None)

    monkeypatch.setattr(file_extractors, "extract_text_sync", extract)
    embeddings.before = look
    _attach(client, api_key_header, ready)
    assert _run(client, _worker(client, fake_db)) is True

    assert alive == [False]


def test_a_large_batch_is_written_in_portions(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_ingestion, "_WRITE_VALUES", 2 * _DIMENSION)
    file_id = _attach(client, api_key_header, ready)
    assert _run(client, _worker(client, fake_db)) is True

    assert _file(client, api_key_header, ready, file_id)["status"] == "completed"
    points = _points(fake_db, ready)
    assert len(embeddings.inputs) == 1
    assert len(points) == len(embeddings.embedded) > 2
    assert fake_db.state.upserts == -(-len(points) // 2)


@pytest.mark.parametrize("ending", ["failed", "landed_late"])
def test_a_batch_only_partly_written_in_portions_is_written_whole_by_the_next_attempt(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
) -> None:
    monkeypatch.setattr(_ingestion, "_WRITE_VALUES", _DIMENSION)
    file_id = _attach(client, api_key_header, ready)
    clock = Clock()
    worker = _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=2)
    tries = len(_ingestion._WRITE_RETRY_WAITS) + 1

    # The first batch is upserts 1 and 2, the second 3 and 4: the second's first portion lands, its other does not.
    def fail_the_fourth() -> None:
        if fake_db.state.upserts == 4:
            setattr(fake_db.state, "failing_upserts" if ending == "failed" else "held_upserts", tries)

    first = _published(test_db, file_id)[1].generation
    fake_db.state.before_upsert = fail_the_fourth
    assert _run(client, worker) is True
    fake_db.state.before_upsert = None
    handed_on = _published(test_db, file_id)[1]
    assert (handed_on.status, handed_on.generation) == ("queued", first)
    assert handed_on.checkpoint is not None and handed_on.checkpoint["next_ordinal"] == 2
    assert len(_points(fake_db, ready)) == 3

    clock.now += timedelta(minutes=1)
    assert _run(client, worker) is True
    published = _points(fake_db, ready)
    fake_db.state.land_held()

    assert _points(fake_db, ready) == published
    assert _assert_published_exactly(fake_db, test_db, ready, file_id) == first
    assert len(embeddings.embedded) == len(published) + 2


def test_an_idle_worker_takes_no_lock_to_find_nothing(
    client: TestClient, fake_db: FakeDatabases, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A claim starts with a write on SQLite, which takes its one write lock."""
    claims: list[str] = []

    async def claim_next(self: VectorStoreJobRepository, **kwargs: Any) -> None:
        claims.append(kwargs["worker"])

    monkeypatch.setattr(VectorStoreJobRepository, "claim_next", claim_next)
    assert _run(client, _worker(client, fake_db)) is False
    assert claims == []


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
    # The database was checked before anything was embedded, so nothing was paid for.
    assert embeddings.inputs == []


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


@pytest.mark.parametrize(("country", "completes"), [("FR", True), (None, False)], ids=["recorded", "unknown"])
def test_the_embedding_calls_are_held_to_the_attaching_requests_country(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    monkeypatch: pytest.MonkeyPatch,
    country: str | None,
    completes: bool,
) -> None:
    """A provider's country list is checked against the country the file was attached from, and refuses none."""
    config = cast(Any, client.app).state.config
    monkeypatch.setattr(config, "client_country_header", "cf-ipcountry")
    monkeypatch.setattr(config, "provider_supported_countries", {"openai": ["FR"]})
    headers = api_key_header | ({"CF-IPCountry": country} if country else {})
    file_id = _attach(client, headers, ready)

    assert _run(client, _worker(client, fake_db)) is True

    attached = _file(client, api_key_header, ready, file_id)
    if completes:
        assert attached["status"] == "completed", attached
    else:
        assert attached["status"] == "failed"
        assert "country" in attached["last_error"]["message"]
        assert "was not known" in attached["last_error"]["message"]
        assert embeddings.inputs == []


def test_attaching_needs_the_inference_scope_and_so_does_the_worker(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    scopes = ["vector-stores:read", "vector-stores:write", "files:read", "files:write"]
    created = client.post(
        f"{API_ROOT}/keys", json={"key_name": "no-inference", "scopes": scopes}, headers=master_key_header
    )
    assert created.status_code == 200, created.text
    headers = {"Authorization": f"Bearer {created.json()['key']}"}
    uploaded = client.post(
        f"{API_ROOT}/files",
        headers=headers,
        files={"file": ("a.txt", b"hello", "text/plain")},
        data={"purpose": "assistants"},
    )
    assert uploaded.status_code == 200, uploaded.text
    refused = client.post(f"{_STORES}/{ready}/files", json={"file_id": uploaded.json()["id"]}, headers=headers)
    assert refused.status_code == 403
    assert "inference:run" in refused.json()["detail"]

    # A key that loses the scope after attaching has its file failed rather than embedded.
    file_id = _attach(client, api_key_header, ready)
    key = test_db.get(APIKey, api_key_obj["id"])
    assert key is not None
    key.scopes = KeyScopeSet.read(scopes)
    test_db.commit()
    assert _run(client, _worker(client, fake_db)) is True
    failed = _file(client, master_key_header | api_key_header, ready, file_id)
    assert failed["status"] == "failed"
    assert "inference:run" in failed["last_error"]["message"]
    assert embeddings.inputs == []


def test_a_chunk_the_model_refuses_as_too_long_is_embedded_in_parts(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    embeddings.max_chars = 200

    assert _run(client, _worker(client, fake_db, vector_store_ingestion_embedding_batch=4)) is True

    attached = _file(client, api_key_header, ready, file_id)
    assert attached["status"] == "completed", attached
    assert embeddings.refused
    points = list(_points(fake_db, ready).values())
    parts = [point for point in points if "chunk_part" in point.metadata]
    assert parts and all(len(point.text) <= 200 for point in points)
    for point in points:
        assert _TEXT[point.metadata["start_char"] : point.metadata["end_char"]] == point.text
        # Each part carries its own text's vector, not its neighbor's or the whole chunk's.
        assert point.vector == pytest.approx(_vector_of(point.text))
    chunk_indexes = {point.metadata["chunk_index"] for point in points}
    assert chunk_indexes == set(range(max(chunk_indexes) + 1))


def test_a_store_pins_a_model_whose_id_is_longer_than_a_store_may_be_created_with(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    """An alias may reach a model id of any length, and the pin stores what it reached."""
    target = f"openai:{'m' * 250}"
    test_db.execute(update(VectorStore).where(VectorStore.id == ready).values(embedding_model="docs-embed"))
    test_db.commit()
    file_id = _attach(client, api_key_header, ready)

    assert _run(client, _worker(client, fake_db, aliases={"docs-embed": target})) is True

    assert _file(client, api_key_header, ready, file_id)["status"] == "completed"
    test_db.expire_all()
    store = test_db.get(VectorStore, ready)
    assert store is not None and store.embedding_target == target


def test_a_store_keeps_the_model_its_name_first_reached(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    """A store named by an alias is pinned to what the alias reached at its first ingestion: an alias changed since
    sends no later file, or query, to another model, which would mix two models' vectors in one store."""
    test_db.execute(update(VectorStore).where(VectorStore.id == ready).values(embedding_model="docs-embed"))
    test_db.commit()
    first = _attach(client, api_key_header, ready)
    small = _worker(client, fake_db, aliases={"docs-embed": "openai:text-embedding-3-small"})
    assert _run(client, small) is True
    assert _file(client, api_key_header, ready, first)["status"] == "completed"
    test_db.expire_all()
    store = test_db.execute(select(VectorStore).where(VectorStore.id == ready)).scalar_one()
    assert store.embedding_target == "openai:text-embedding-3-small"
    assert store.embedding_model == "docs-embed"

    second = _attach(client, api_key_header, ready, name="more.txt")
    large = _worker(client, fake_db, aliases={"docs-embed": "openai:text-embedding-3-large"})
    assert _run(client, large) is True

    assert _file(client, api_key_header, ready, second)["status"] == "completed"
    assert set(embeddings.models) == {"openai:text-embedding-3-small"}


def test_a_resolution_changed_between_two_batches_sends_nothing_to_the_other_model(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The selector is resolved again for every embedding call. Once the first batch has pinned the store, the
    resolution moves to another model: the next call is not sent, and the file fails naming the pinned model."""
    file_id = _attach(client, api_key_header, ready)
    resolve = provider_kwargs.resolve_provider_selector
    calls = {"n": 0}

    def moved_after_the_first(*args: Any, **kwargs: Any) -> Any:
        resolved = resolve(*args, **kwargs)
        calls["n"] += 1
        return resolved if calls["n"] == 1 else dataclasses.replace(resolved, model="text-embedding-3-large")

    monkeypatch.setattr(_passthrough, "resolve_provider_selector", moved_after_the_first)
    assert _run(client, _worker(client, fake_db, vector_store_ingestion_embedding_batch=1)) is True

    failed = _file(client, api_key_header, ready, file_id)
    assert failed["status"] == "failed"
    assert "openai:text-embedding-3-small, which its chunks were embedded with" in failed["last_error"]["message"]
    assert embeddings.models == ["openai:text-embedding-3-small"]


def test_a_model_that_cannot_embed_leaves_the_store_unpinned(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    """An alias first pointed at a model that refuses to embed (a chat model, say) fails the file and pins
    nothing, so once the alias is fixed the next file embeds with the model it names then."""
    test_db.execute(update(VectorStore).where(VectorStore.id == ready).values(embedding_model="docs-embed"))
    test_db.commit()
    first = _attach(client, api_key_header, ready)
    embeddings.error = ProviderError("This model does not make embeddings", provider_name="openai", status_code=400)
    assert _run(client, _worker(client, fake_db, aliases={"docs-embed": "openai:gpt-4o-mini"})) is True
    assert _file(client, api_key_header, ready, first)["status"] == "failed"
    test_db.expire_all()
    assert test_db.execute(select(VectorStore.embedding_target).where(VectorStore.id == ready)).scalar_one() is None

    embeddings.error = None
    second = _attach(client, api_key_header, ready, name="more.txt")
    assert _run(client, _worker(client, fake_db, aliases={"docs-embed": "openai:text-embedding-3-small"})) is True

    assert _file(client, api_key_header, ready, second)["status"] == "completed"
    test_db.expire_all()
    pinned = test_db.execute(select(VectorStore.embedding_target).where(VectorStore.id == ready)).scalar_one()
    assert pinned == "openai:text-embedding-3-small"


def test_a_file_that_loses_the_pin_embeds_again_with_the_winner(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    """Another file pinned another model while this one embedded its first batch: that batch is embedded again
    with the winner, and nothing written comes from the loser."""
    file_id = _attach(client, api_key_header, ready)

    def another_file_pins_first() -> None:
        embeddings.before = None
        test_db.execute(
            update(VectorStore).where(VectorStore.id == ready).values(embedding_target="openai:text-embedding-3-large")
        )
        test_db.commit()

    embeddings.before = another_file_pins_first
    assert _run(client, _worker(client, fake_db)) is True

    assert _file(client, api_key_header, ready, file_id)["status"] == "completed"
    assert embeddings.models[0] == "openai:text-embedding-3-small"
    assert set(embeddings.models[1:]) == {"openai:text-embedding-3-large"}
    assert len(embeddings.embedded) == 2 * len(_points(fake_db, ready))
    for point in _points(fake_db, ready).values():
        assert point.vector == pytest.approx(_vector_of(point.text, model="openai:text-embedding-3-large"))


def test_each_point_holds_its_own_texts_vector(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
) -> None:
    _attach(client, api_key_header, ready)

    assert _run(client, _worker(client, fake_db, vector_store_ingestion_embedding_batch=4)) is True

    points = list(_points(fake_db, ready).values())
    assert len(points) > 1
    for point in points:
        assert point.vector == pytest.approx(_vector_of(point.text))


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("empty", "The embedding model answered with an empty vector."),
        ("ragged", "The embedding model answered with vectors of different widths."),
        ("nan", "The embedding model answered with a vector that is not finite."),
        ("null", "The embedding model answered with a vector that is not finite."),
    ],
)
def test_a_malformed_batch_writes_and_pins_nothing(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    fault: str,
    message: str,
) -> None:
    """Checked whole before the model is pinned: one bad vector anywhere in the batch, and nothing is pinned or
    written."""
    file_id = _attach(client, api_key_header, ready)
    embeddings.faults = [fault]

    assert _run(client, _worker(client, fake_db, vector_store_ingestion_embedding_batch=2)) is True

    test_db.expire_all()
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert job.last_error == message
    assert _points(fake_db, ready) == {}
    store = test_db.get(VectorStore, ready)
    assert store is not None and store.embedding_target is None


def test_a_malformed_batch_from_the_winning_model_is_not_written(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    """The batch embedded again with the model another file pinned first is checked too."""
    file_id = _attach(client, api_key_header, ready)

    def another_file_pins_first() -> None:
        embeddings.before = None
        test_db.execute(
            update(VectorStore).where(VectorStore.id == ready).values(embedding_target="openai:text-embedding-3-large")
        )
        test_db.commit()

    embeddings.before = another_file_pins_first
    embeddings.faults = [None, "ragged"]

    assert _run(client, _worker(client, fake_db, vector_store_ingestion_embedding_batch=2)) is True

    test_db.expire_all()
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert job.last_error == "The embedding model answered with vectors of different widths."
    assert _points(fake_db, ready) == {}


def test_a_new_jobs_first_generation_is_its_own_id(
    client: TestClient, api_key_header: dict[str, str], ready: str, test_db: Session
) -> None:
    file_id = _attach(client, api_key_header, ready)

    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert job.generation == job.id


def test_a_pinned_model_that_no_longer_resolves_fails_the_file(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    test_db.execute(
        update(VectorStore).where(VectorStore.id == ready).values(embedding_target="retired-instance:embedder")
    )
    test_db.commit()
    file_id = _attach(client, api_key_header, ready)

    assert _run(client, _worker(client, fake_db)) is True

    failed = _file(client, api_key_header, ready, file_id)
    assert failed["status"] == "failed"
    # Named as the store names it. The deployment's provider instance is not the store's readers' to see.
    assert _MODEL in failed["last_error"]["message"]
    assert "retired-instance" not in failed["last_error"]["message"]
    assert "no longer resolves" in failed["last_error"]["message"]
    assert embeddings.inputs == []


def test_a_store_deleted_before_its_collection_exists_gets_none(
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
        test_db.execute(delete(VectorStore).where(VectorStore.id == store_id))
        test_db.commit()

    embeddings.before = delete_store
    assert _run(client, _worker(client, fake_db)) is True

    test_db.expire_all()
    assert test_db.get(VectorStore, store_id) is None
    assert len(embeddings.inputs) == 1
    assert fake_db.state.creates == 0
    assert fake_db.state.collections == {}


def test_a_store_forgotten_mid_job_gets_no_more_writes(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    """Its rows go without the database being reached, so its collection stays, and nothing more lands there."""
    _attach(client, api_key_header, ready)

    def forget() -> None:
        test_db.execute(delete(VectorStore).where(VectorStore.id == ready))
        test_db.commit()

    embeddings.before = forget
    assert _run(client, _worker(client, fake_db)) is True

    test_db.expire_all()
    assert test_db.get(VectorStore, ready) is None
    assert len(embeddings.inputs) == 1
    assert f"otari_{ready}_v1" in fake_db.state.collections
    assert _points(fake_db, ready) == {}
    assert fake_db.state.upserts == 0


def test_a_throttle_that_mentions_tokens_is_retried_not_split(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    """Bedrock's throttle reads like a too-long refusal, but a 429 is a rate limit whatever it says."""
    file_id = _attach(client, api_key_header, ready)
    embeddings.error = ProviderError(
        "Too many tokens, please wait before trying again", provider_name="bedrock", status_code=429
    )

    assert _run(client, _worker(client, fake_db)) is True

    assert len(embeddings.refused) == 1
    test_db.expire_all()
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert job.status == "queued"
    assert job.last_error == "The embedding calls were rate limited."
    assert _file(client, api_key_header, ready, file_id)["status"] == "in_progress"


@pytest.mark.parametrize(
    ("text", "calls"),
    [
        # Still over a hundred characters after four halvings, so the number of halvings stops it: whole, then four.
        (" ".join(f"word{n}" for n in range(300)), 5),
        # 100 characters: 50, then 25, too short to cut again.
        ("abcd " * 20, 3),
    ],
    ids=["halvings", "size"],
)
def test_a_chunk_no_cut_makes_fit_fails_after_a_bounded_number_of_tries(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    text: str,
    calls: int,
) -> None:
    whole = {"type": "static", "static": {"max_chunk_size_tokens": 4096, "chunk_overlap_tokens": 0}}
    file_id = _attach(client, api_key_header, ready, content=text.encode(), chunking=whole)
    embeddings.max_chars = 1

    assert _run(client, _worker(client, fake_db, vector_store_ingestion_embedding_batch=1)) is True

    failed = _file(client, api_key_header, ready, file_id)
    assert failed["status"] == "failed"
    assert failed["last_error"]["code"] == "invalid_file"
    assert len(embeddings.refused) == calls
    assert embeddings.inputs == []


def test_a_resume_cut_or_embedded_otherwise_starts_over(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    """Attributes edited on the failed file change its fingerprint: the kept chunk is redone, not mixed in."""
    file_id = _attach(client, api_key_header, ready, attributes={"team": "docs"})
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 0.0}, headers=master_key_header)
    budget_id = budget.json()["budget_id"]

    def refuse_from_now_on() -> None:
        test_db.execute(update(_user_table()).where(_user_table().c.user_id == "default").values(budget_id=budget_id))
        test_db.commit()

    embeddings.before = refuse_from_now_on
    worker = _worker(client, fake_db, vector_store_ingestion_embedding_batch=1)
    assert _run(client, worker) is True
    assert _file(client, api_key_header, ready, file_id)["status"] == "failed"
    assert len(_points(fake_db, ready)) == 1

    edited = client.post(
        f"{_STORES}/{ready}/files/{file_id}", json={"attributes": {"team": "search"}}, headers=api_key_header
    )
    assert edited.status_code == 200, edited.text
    embeddings.before = None
    test_db.execute(update(_user_table()).where(_user_table().c.user_id == "default").values(budget_id=None))
    test_db.commit()
    again = client.post(f"{_STORES}/{ready}/files", json={"file_id": file_id}, headers=api_key_header)
    assert again.status_code == 200, again.text
    assert _run(client, worker) is True

    assert _file(client, api_key_header, ready, file_id)["status"] == "completed"
    points = _points(fake_db, ready)
    assert {point.metadata["team"] for point in points.values()} == {"search"}
    # Every chunk embedded again, the kept one included, under a new generation.
    assert len(embeddings.embedded) == 1 + len(points)
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert {point.metadata["ingestion_id"] for point in points.values()} == {str(job.generation)}
    rows = test_db.execute(select(VectorStoreChunk).where(VectorStoreChunk.file_id == file_id)).scalars().all()
    # The earlier generation's chunk is deleted, and its id stays recorded until the file is removed.
    assert {row.chunk_id for row in rows if row.generation == job.generation} == set(points)
    assert len([row for row in rows if row.generation != job.generation]) == 1


def test_removing_a_file_while_its_batch_is_recorded_does_not_deadlock(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The remove route takes the file's row and then, by the cascade, the job's: the worker takes them so too.

    Taken the other way, Postgres aborts one of the two after a second; the route's would answer 500.
    """
    file_id = _attach(client, api_key_header, ready)
    held = VectorStoreJobRepository.held
    write_and_record = VectorStoreIngestion._write_and_record
    in_write: contextvars.ContextVar[bool] = contextvars.ContextVar("in_write", default=False)
    removed: dict[str, int] = {}
    locked = VectorStoreFileRepository.in_store_locked
    remove_pid: list[int] = []

    def remove() -> None:
        removed["status"] = client.delete(f"{_STORES}/{ready}/files/{file_id}", headers=api_key_header).status_code

    async def locked_noting_the_route(self: VectorStoreFileRepository, *args: Any) -> Any:
        # The worker is paused while the route runs, so a call outside the worker's write is the route's.
        if removed.get("status") == 0 and not in_write.get() and not remove_pid:
            remove_pid.append((await self.db.execute(sql("SELECT pg_backend_pid()"))).scalar_one())
        return await locked(self, *args)

    def blocked_by(worker_pid: int) -> bool:
        """Whether the route's own connection waits on a lock the worker's transaction holds."""
        if not remove_pid:
            return False
        with test_db.get_bind().engine.connect() as connection:
            return bool(
                connection.execute(
                    sql("SELECT :worker = ANY(pg_blocking_pids(:route))"),
                    {"worker": worker_pid, "route": remove_pid[0]},
                ).scalar()
            )

    async def write_marked(self: VectorStoreIngestion, *args: Any, **kwargs: Any) -> Any:
        in_write.set(True)
        return await write_and_record(self, *args, **kwargs)

    async def held_after_a_pause(self: VectorStoreJobRepository, *args: Any, **kwargs: Any) -> Any:
        if in_write.get() and not removed:
            # The store and the file's row are locked; the job is next. The route is let run until it waits on the
            # worker for the file's row, then the worker takes the job: taken in the route's order, both go on.
            removed["status"] = 0
            worker_pid = (await self.db.execute(sql("SELECT pg_backend_pid()"))).scalar_one()
            asyncio.get_running_loop().run_in_executor(None, remove)
            for _ in range(1000):
                if await asyncio.to_thread(blocked_by, worker_pid):
                    break
                await asyncio.sleep(0.01)
            else:
                pytest.fail("the remove route never waited on the worker's lock on the file's row")
        return await held(self, *args, **kwargs)

    monkeypatch.setattr(VectorStoreIngestion, "_write_and_record", write_marked)
    monkeypatch.setattr(VectorStoreJobRepository, "held", held_after_a_pause)
    monkeypatch.setattr(VectorStoreFileRepository, "in_store_locked", locked_noting_the_route)
    assert _run(client, _worker(client, fake_db, vector_store_ingestion_embedding_batch=1)) is True

    _wait_until(lambda: bool(removed.get("status")))
    assert removed["status"] == 200
    assert _points(fake_db, ready) == {}
    assert test_db.execute(select(VectorStoreJob)).first() is None


def test_a_database_that_refuses_the_key_fails_the_file_without_retries(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    calls = {"n": 0}

    def refuse_second_write() -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            fake_db.state.upsert_error = AuthenticationError("fake", 401)

    embeddings.before = refuse_second_write
    assert _run(client, _worker(client, fake_db, vector_store_ingestion_embedding_batch=1)) is True

    failed = _file(client, api_key_header, ready, file_id)
    assert failed["status"] == "failed"
    assert "connection needs fixing" in failed["last_error"]["message"]
    assert "kept for 7 days" in failed["last_error"]["message"]
    assert fake_db.state.upserts == 2  # the refused write was not tried again
    assert len(_points(fake_db, ready)) == 1


def test_a_write_the_time_limit_lands_on_is_recorded_before_the_attempt_stops(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    clock = Clock()
    deadline = _Deadline(monkeypatch)
    # Covers the write's records too, which are real database work.
    monkeypatch.setattr(_ingestion, "_SETTLE_SECONDS", 30)

    async def slow_first_write() -> None:
        fake_db.state.before_upsert = None
        deadline.expire()
        # The write takes a moment more, well within what a stopped attempt lets a write finish in.
        await asyncio.sleep(0.2)

    fake_db.state.before_upsert = slow_first_write
    worker = _worker(
        client,
        fake_db,
        clock=clock,
        vector_store_ingestion_embedding_batch=1,
        vector_store_ingestion_job_timeout_sec=_Deadline.SECONDS,
    )
    assert _run(client, worker) is True

    test_db.expire_all()
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert job.status == "queued"
    assert job.checkpoint is not None and job.checkpoint["next_ordinal"] == 1
    clock.now += timedelta(minutes=1)
    assert _run(client, _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=1)) is True

    assert _file(client, api_key_header, ready, file_id)["status"] == "completed"
    # The batch whose write the time limit landed on was not embedded again.
    assert len(embeddings.embedded) == len(_points(fake_db, ready))


def _crash_before_checkpoint(patched: pytest.MonkeyPatch, *, after_ordinal: int) -> None:
    """Make the worker die after the batch ending at ``after_ordinal`` is written, before its checkpoint."""
    settle = VectorStoreJobRepository.settle

    async def crash(self: Any, job_id: uuid.UUID, attempt: int, values: dict[str, Any]) -> bool:
        if (values.get("checkpoint") or {}).get("next_ordinal") == after_ordinal + 1:
            raise RuntimeError("the worker died between the write and its checkpoint")
        return await settle(self, job_id, attempt, values)

    patched.setattr(VectorStoreJobRepository, "settle", crash)


def test_a_cleanup_by_id_reaches_parts_an_earlier_attempt_wrote_past_its_checkpoint(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a database that cannot delete by filter, the parts of a chunk the model refused whole are found too.

    Their ids were recorded before they were written, so a write the checkpoint never followed is still reached.
    """
    fake_db.state.capabilities = frozenset(Capability) - {Capability.DELETE_BY_FILTER}
    _connect(client, master_key_header, workspace_id, _DIMENSION)
    store_id = _store(client, api_key_header)
    file_id = _attach(client, api_key_header, store_id)
    embeddings.max_chars = 200

    with monkeypatch.context() as patched:
        _crash_before_checkpoint(patched, after_ordinal=0)
        clock = Clock()
        assert _run(client, _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=1)) is True
    parts = _points(fake_db, store_id)
    assert len(parts) >= 2 and all("chunk_part" in point.metadata for point in parts.values())

    # The next attempt fails for good, and deletes what the first left.
    test_db.execute(update(VectorStoreJob).values(api_key_id=None))
    test_db.commit()
    clock.now += timedelta(minutes=1)
    assert _run(client, _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=1)) is True

    assert _file(client, master_key_header | api_key_header, store_id, file_id)["status"] == "failed"
    assert _points(fake_db, store_id) == {}


def test_a_chunk_written_in_parts_then_whole_is_published_once(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model refuses a chunk whole, its parts are written, and the attempt dies before its checkpoint. The next
    attempt finds the model taking the chunk whole: the published file holds the whole chunk, not it and its parts."""
    file_id = _attach(client, api_key_header, ready)
    embeddings.max_chars = 200
    clock = Clock()
    with monkeypatch.context() as patched:
        _crash_before_checkpoint(patched, after_ordinal=0)
        assert _run(client, _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=1)) is True
    assert any("chunk_part" in point.metadata for point in _points(fake_db, ready).values())

    embeddings.max_chars = None
    clock.now += timedelta(minutes=1)
    assert _run(client, _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=1)) is True

    _assert_published_exactly(fake_db, test_db, ready, file_id)


def test_a_batch_cut_otherwise_before_its_checkpoint_is_not_published(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A first batch lands and the attempt dies before any checkpoint names its cut. The next attempt cuts the
    file into fewer, larger chunks: none of the first cut's chunks is published beside them."""
    file_id = _attach(client, api_key_header, ready)
    clock = Clock()
    with monkeypatch.context() as patched:
        _crash_before_checkpoint(patched, after_ordinal=3)
        assert _run(client, _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=4)) is True
    assert len(_points(fake_db, ready)) == 4

    larger = {"type": "static", "static": {"max_chunk_size_tokens": 400, "chunk_overlap_tokens": 0}}
    test_db.execute(update(VectorStoreFile).where(VectorStoreFile.file_id == file_id).values(chunking_strategy=larger))
    test_db.commit()
    clock.now += timedelta(minutes=1)
    assert _run(client, _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=4)) is True

    _assert_published_exactly(fake_db, test_db, ready, file_id)
    row, _job = _published(test_db, file_id)
    assert row.chunk_count < 4


@pytest.mark.parametrize("indexes", [[0, 0], [0, 2]])
def test_an_embedding_answer_whose_indexes_do_not_match_its_inputs_writes_nothing(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    indexes: list[int],
) -> None:
    file_id = _attach(client, api_key_header, ready)
    embeddings.indexes = indexes
    clock = Clock()

    assert _run(client, _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=2)) is True

    assert _file(client, api_key_header, ready, file_id)["status"] == "in_progress"
    test_db.expire_all()
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert job.status == "queued"
    assert job.last_error == "The embedding model answered with vectors that do not match its inputs."
    assert _points(fake_db, ready) == {}

    # Not picked again before its backoff ends, then completed by an answer that matches.
    assert _run(client, _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=2)) is False
    assert _file(client, api_key_header, ready, file_id)["status"] == "in_progress"
    clock.now += timedelta(hours=1)
    assert _run(client, _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=2)) is True
    assert _file(client, api_key_header, ready, file_id)["status"] == "completed"
    assert _points(fake_db, ready)
    test_db.expire_all()
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert job.last_error is None


def test_a_collection_gone_before_a_retry_keeps_its_ids_and_embeds_nothing(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A batch landed without a checkpoint, and its collection is deleted before the next attempt, under a store
    that still exists. The attempt stops before embedding, and the ids stay recorded so that removing the file
    later still finds them."""
    file_id = _attach(client, api_key_header, ready)
    clock = Clock()
    with monkeypatch.context() as patched:
        _crash_before_checkpoint(patched, after_ordinal=3)
        assert _run(client, _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=4)) is True
    recorded = _recorded(test_db, file_id)
    assert len(recorded) == 4
    embedded = len(embeddings.embedded)

    fake_db.state.collections.clear()
    clock.now += timedelta(minutes=1)
    assert _run(client, _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=4)) is True

    assert _file(client, api_key_header, ready, file_id)["last_error"]["message"] == (
        "The store's collection is missing from its vector database."
    )
    assert len(embeddings.embedded) == embedded
    assert _recorded(test_db, file_id) == recorded


def test_a_batch_cut_otherwise_after_kept_ones_starts_the_file_over(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The second batch lands whole without a checkpoint, and the next attempt's model takes it only in parts. The
    file is ingested again from its first chunk under a new generation, which holds each chunk once."""
    file_id = _attach(client, api_key_header, ready)
    first = _published(test_db, file_id)[1].generation
    clock = Clock()
    with monkeypatch.context() as patched:
        _crash_before_checkpoint(patched, after_ordinal=1)
        assert _run(client, _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=1)) is True
    assert len(_points(fake_db, ready)) == 2

    embeddings.max_chars = 200
    clock.now += timedelta(minutes=1)
    assert _run(client, _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=1)) is True

    assert _assert_published_exactly(fake_db, test_db, ready, file_id) != first
    row, job = _published(test_db, file_id)
    assert job.checkpoint is not None and job.checkpoint["usage_bytes"] == row.usage_bytes


def test_attributes_edited_before_any_checkpoint_are_never_published_beside_the_old_ones(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A first batch is on its way when the attempt dies, and the file's attributes are edited before the next one.
    That write lands once the file completed: under the first generation, not over the new chunks."""
    file_id = _attach(client, api_key_header, ready, attributes={"team": "docs"})
    fake_db.state.held_upserts = 1
    clock = Clock()
    with monkeypatch.context() as patched:
        _crash_before_checkpoint(patched, after_ordinal=0)
        assert _run(client, _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=1)) is True
    assert fake_db.state.held

    test_db.execute(
        update(VectorStoreFile).where(VectorStoreFile.file_id == file_id).values(attributes={"team": "search"})
    )
    test_db.commit()
    clock.now += timedelta(minutes=1)
    assert _run(client, _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=1)) is True
    fake_db.state.land_held()

    published = _assert_published_exactly(fake_db, test_db, ready, file_id)
    teams = {
        point.metadata["team"]
        for point in _points(fake_db, ready).values()
        if point.metadata["ingestion_id"] == str(published)
    }
    assert teams == {"search"}


def test_a_write_of_an_earlier_attempt_that_lands_after_the_file_failed_goes_with_the_file(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    """The second attempt fails for good and deletes the file's chunks, and only then does the first one's write
    land. Its id is still on record, so removing the file deletes it."""
    fake_db.state.capabilities = frozenset(Capability) - {Capability.DELETE_BY_FILTER}
    file_id = _attach(client, api_key_header, ready)
    fake_db.state.held_upserts = len(_ingestion._WRITE_RETRY_WAITS) + 1
    clock = Clock()
    worker = _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=1)
    assert _run(client, worker) is True

    embeddings.error = ProviderError("No such model", provider_name="openai", status_code=400)
    clock.now += timedelta(minutes=1)
    assert _run(client, worker) is True
    assert _file(client, api_key_header, ready, file_id)["status"] == "failed"
    fake_db.state.land_held()
    assert len(_points(fake_db, ready)) == 1

    assert client.delete(f"{_STORES}/{ready}/files/{file_id}", headers=api_key_header).status_code == 200
    run_removals(client, fake_db)
    assert _points(fake_db, ready) == {}


def test_a_write_unconfirmed_before_a_confirmed_retry_still_moves_the_next_attempt_on(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first try of a batch is answered unconfirmed and held back; the retry is confirmed; the checkpoint
    then fails. The next attempt cuts that batch otherwise, and the held write lands after the file completed:
    it is outside the published generation, not a second copy inside it."""
    file_id = _attach(client, api_key_header, ready)
    fake_db.state.held_upserts = 1
    clock = Clock()
    with monkeypatch.context() as patched:
        _crash_before_checkpoint(patched, after_ordinal=0)
        assert _run(client, _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=1)) is True
    assert fake_db.state.held

    embeddings.max_chars = 200
    clock.now += timedelta(minutes=1)
    assert _run(client, _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=1)) is True
    fake_db.state.land_held()

    published = _assert_published_exactly(fake_db, test_db, ready, file_id)
    assert any(point.metadata["ingestion_id"] != str(published) for point in _points(fake_db, ready).values())


@pytest.mark.parametrize("failure", ["unconfirmed", "timeout"])
def test_a_write_whose_outcome_is_unknown_is_never_published_beside_its_retry(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    failure: str,
) -> None:
    """Every try of a batch's write is answered unconfirmed, and the database applies them only after the file
    completed. The next attempt cut that batch otherwise (the model refused it whole this time): the published
    file still holds each chunk once, the late write's chunks outside it."""
    file_id = _attach(client, api_key_header, ready)
    fake_db.state.held_upserts = len(_ingestion._WRITE_RETRY_WAITS) + 1
    fake_db.state.held_error = (
        WriteNotConfirmedError("fake", "acknowledged") if failure == "unconfirmed" else ProviderTimeoutError("fake")
    )
    clock = Clock()
    worker = _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=1)
    assert _run(client, worker) is True
    assert _file(client, api_key_header, ready, file_id)["status"] == "in_progress"

    embeddings.max_chars = 200
    clock.now += timedelta(minutes=1)
    assert _run(client, worker) is True
    fake_db.state.land_held()

    published = _assert_published_exactly(fake_db, test_db, ready, file_id)
    assert any(point.metadata["ingestion_id"] != str(published) for point in _points(fake_db, ready).values())


@pytest.mark.parametrize("lands_late", [False, True], ids=["never-landed", "lands-once-published"])
def test_a_write_that_failed_every_try_costs_the_next_attempt_only_that_batch(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    lands_late: bool,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    clock = Clock()
    worker = _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=1)
    tries = len(_ingestion._WRITE_RETRY_WAITS) + 1

    def fail_second_write() -> None:
        if len(embeddings.inputs) == 2:
            setattr(fake_db.state, "held_upserts" if lands_late else "failing_upserts", tries)

    first = _published(test_db, file_id)[1].generation
    embeddings.before = fail_second_write
    assert _run(client, worker) is True
    embeddings.before = None
    handed_on = _published(test_db, file_id)[1]
    assert (handed_on.status, handed_on.generation) == ("queued", first)
    assert handed_on.checkpoint is not None and handed_on.checkpoint["next_ordinal"] == 1

    clock.now += timedelta(minutes=1)
    assert _run(client, worker) is True
    published = _points(fake_db, ready)
    fake_db.state.land_held()

    assert _points(fake_db, ready) == published
    assert _assert_published_exactly(fake_db, test_db, ready, file_id) == first
    assert len(embeddings.embedded) == len(published) + 1


def test_kept_chunks_nobody_resumes_are_deleted_after_the_retention(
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
        test_db.execute(update(_user_table()).where(_user_table().c.user_id == "default").values(budget_id=budget_id))
        test_db.commit()

    embeddings.before = refuse_from_now_on
    clock = Clock()
    worker = _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=1)
    assert _run(client, worker) is True
    assert len(_points(fake_db, ready)) == 1

    clock.now += timedelta(days=6)
    assert _sweep(client, worker) is False  # not due yet
    assert len(_points(fake_db, ready)) == 1
    clock.now += timedelta(days=2)
    # A delete that fails leaves the file saying it can no longer resume, as it cannot, and is tried again a day later.
    fake_db.state.unreachable = True
    assert _sweep(client, worker) is True
    assert len(_points(fake_db, ready)) == 1
    refused = _file(client, api_key_header, ready, file_id)
    assert "attach the file again to carry on" not in refused["last_error"]["message"]
    assert "are being deleted: remove the file" in refused["last_error"]["message"]
    assert refused["usage_bytes"] == 0
    resumed = client.post(f"{_STORES}/{ready}/files", json={"file_id": file_id}, headers=api_key_header)
    assert resumed.status_code == 409
    fake_db.state.unreachable = False
    assert _sweep(client, worker) is False
    clock.now += timedelta(hours=23)
    assert _sweep(client, worker) is False
    assert len(_points(fake_db, ready)) == 1
    clock.now += timedelta(hours=1, minutes=1)
    assert _sweep(client, worker) is True
    assert _sweep(client, worker) is False

    assert _points(fake_db, ready) == {}
    failed = _file(client, api_key_header, ready, file_id)
    assert failed["status"] == "failed"
    assert failed["usage_bytes"] == 0
    assert "deleted after 7 days" in failed["last_error"]["message"]
    # Still on record, for a write that lands late.
    assert _chunk_rows(test_db, file_id) == 1
    # Nothing is left to resume from.
    again = client.post(f"{_STORES}/{ready}/files", json={"file_id": file_id}, headers=api_key_header)
    assert again.status_code == 409


def test_a_database_that_fails_the_kept_chunk_cleanup_is_left_alone_for_a_while(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    clock = Clock()
    _, _, lift = _kept_after_a_budget_refusal(
        client, master_key_header, api_key_header, fake_db, embeddings, ready, test_db, clock
    )
    lift()
    other = _store(client, api_key_header)
    _, worker, _ = _kept_after_a_budget_refusal(
        client, master_key_header, api_key_header, fake_db, embeddings, other, test_db, clock
    )

    def remaining() -> int:
        return len(_points(fake_db, ready)) + len(_points(fake_db, other))

    clock.now += timedelta(days=8)
    fake_db.state.unreachable = True
    assert _sweep(client, worker) is True
    # Its other file is due, and is not tried while the database is left alone.
    fake_db.state.unreachable = False
    assert _sweep(client, worker) is False
    assert remaining() == 2
    clock.now += _ingestion._KEPT_SKIP
    assert _sweep(client, worker) is True
    assert remaining() == 1
    assert _sweep(client, worker) is False


@pytest.mark.parametrize("trouble", ["missing_collection", "changed_deployment_database"])
def test_a_store_whose_own_cleanup_fails_does_not_pause_the_others_on_its_database(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    trouble: str,
) -> None:
    clock = Clock()
    _, _, lift = _kept_after_a_budget_refusal(
        client, master_key_header, api_key_header, fake_db, embeddings, ready, test_db, clock
    )
    lift()
    other = _store(client, api_key_header)
    _kept_after_a_budget_refusal(client, master_key_header, api_key_header, fake_db, embeddings, other, test_db, clock)
    deployment: dict[str, Any] = {}
    if trouble == "missing_collection":
        del fake_db.state.collections[f"otari_{ready}_v1"]
    else:
        deployment = {
            "vector_store_database_provider": "qdrant",
            "vector_store_database_url": "https://8.8.8.8:6333",
            "vector_store_database_name": "main",
        }
        for store_id, name in ((ready, "qdrant:name=earlier"), (other, "qdrant:name=main")):
            test_db.execute(
                update(VectorStore).where(VectorStore.id == store_id).values(connection_id=None, operator_database=name)
            )
        test_db.commit()
    worker = _worker(client, fake_db, clock=clock, **deployment)
    clock.now += timedelta(days=8)

    assert _sweep(client, worker) is True
    assert len(_points(fake_db, other)) == 1
    assert _sweep(client, worker) is True
    assert _points(fake_db, other) == {}


def test_the_retention_sweep_deletes_only_what_the_failed_attachment_wrote(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chunks a generation records after the sweep picked the job (as the file's next attachment would) are not
    the sweep's: it deletes only the generations it read with the job."""
    file_id = _attach(client, api_key_header, ready)
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 0.0}, headers=master_key_header)

    def refuse_from_now_on() -> None:
        test_db.execute(
            update(_user_table())
            .where(_user_table().c.user_id == "default")
            .values(budget_id=budget.json()["budget_id"])
        )
        test_db.commit()

    embeddings.before = refuse_from_now_on
    clock = Clock()
    worker = _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=1)
    assert _run(client, worker) is True
    assert len(_points(fake_db, ready)) == 1

    later = uuid.uuid4()
    point_id = str(uuid.uuid5(later, "0"))

    def record_a_later_generation() -> None:
        test_db.add(
            VectorStoreChunk(
                vector_store_id=ready, file_id=file_id, index_version=1, chunk_id=point_id, ordinal=0, generation=later
            )
        )
        test_db.commit()
        fake_db.state.collections[f"otari_{ready}_v1"][point_id] = Point(
            id=point_id,
            vector=_vector_of("later"),
            text="later",
            metadata={"file_id": file_id, "ingestion_id": str(later), "chunk_index": 0},
        )

    tx = VectorStoreIngestion._tx
    transactions = {"n": 0}

    @asynccontextmanager
    async def after_the_pick(self: VectorStoreIngestion) -> AsyncIterator[Any]:
        async with tx(self) as repos:
            yield repos
        transactions["n"] += 1
        # The first only finds the job that is due; the second locks it and reads its generations.
        if transactions["n"] == 2:
            await asyncio.to_thread(record_a_later_generation)

    clock.now += timedelta(days=8)
    monkeypatch.setattr(VectorStoreIngestion, "_tx", after_the_pick)
    assert _sweep(client, worker) is True

    assert list(_points(fake_db, ready)) == [point_id]


def _pdf(*pages: str) -> bytes:
    """A PDF of one page per argument, holding that text."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw

    pdf = pdfium.PdfDocument.new()
    for text in pages:
        page = pdf.new_page(300, 300)
        obj = raw.FPDFPageObj_NewTextObj(pdf.raw, b"Helvetica", 12.0)
        encoded = (text + "\x00").encode("utf-16-le")
        buffer = ctypes.create_string_buffer(encoded, len(encoded))
        raw.FPDFText_SetText(obj, ctypes.cast(buffer, ctypes.POINTER(raw.FPDF_WCHAR)))
        raw.FPDFPageObj_Transform(obj, 1, 0, 0, 1, 20, 150)
        raw.FPDFPage_InsertObject(page.raw, obj)
        raw.FPDFPage_GenerateContent(page.raw)
    out = io.BytesIO()
    pdf.save(out)
    return out.getvalue()


@pytest.mark.parametrize("kind", ["text", "pdf"])
def test_a_file_whose_text_extraction_stopped_short_fails_rather_than_completing(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    if kind == "text":
        monkeypatch.setattr(file_extractors, "_MAX_TEXT_BYTES", 500)
        file_id = _attach(client, api_key_header, ready)
    else:
        monkeypatch.setattr(file_extractors, "_MAX_PDF_PAGES", 1)
        content = _pdf("The first page says one thing.", "The second page says another.")
        file_id = _attach(client, api_key_header, ready, content=content, name="report.pdf")

    assert _run(client, _worker(client, fake_db)) is True

    failed = _file(client, api_key_header, ready, file_id)
    assert failed["status"] == "failed"
    assert failed["last_error"]["code"] == "invalid_file"
    # The ceiling reached, not every one there is.
    reached = "16 MiB of text" if kind == "text" else "more than 1,000 pages"
    assert reached in failed["last_error"]["message"]
    assert "Split" in failed["last_error"]["message"]
    assert embeddings.inputs == []
    assert _points(fake_db, ready) == {}


def _retried_after_one_batch(
    client: TestClient, fake_db: FakeDatabases, embeddings: Embeddings, clock: Clock, **settings: Any
) -> VectorStoreIngestion:
    """Run the first attempt at the attached file, whose second embedding fails until it is retried later.

    Leaves one batch written and recorded, and the job queued for its next attempt in the same generation.
    """
    calls = {"n": 0}

    def fail_second_embedding() -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise ProviderError("The provider is unavailable", provider_name="openai")

    embeddings.before = fail_second_embedding
    worker = _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=1, **settings)
    assert _run(client, worker) is True
    embeddings.before = None
    clock.now += timedelta(minutes=1)
    return worker


def _chunk_rows(test_db: Session, file_id: str) -> int:
    test_db.expire_all()
    return len(test_db.execute(select(VectorStoreChunk).where(VectorStoreChunk.file_id == file_id)).all())


@pytest.mark.parametrize("obstacle", ["stalled", "collection_missing"])
def test_a_cleanup_that_cannot_finish_keeps_the_chunk_records(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    obstacle: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A delete that stalls past its deadline, or finds the collection missing while the store remains, is not
    taken as done.
    """
    monkeypatch.setattr(_ingestion, "OPERATION_SECONDS", 1.0)
    file_id = _attach(client, api_key_header, ready)
    clock = Clock()
    worker = _retried_after_one_batch(client, fake_db, embeddings, clock)
    assert _chunk_rows(test_db, file_id) == 1
    # The next attempt fails for good, which deletes what the job wrote; a resume it was marked for ends too.
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    test_db.execute(
        update(VectorStoreJob).values(api_key_id=None, checkpoint={**(job.checkpoint or {}), "resumable": True})
    )
    test_db.commit()

    async def stall() -> None:
        await asyncio.sleep(3600)

    def lose_collection() -> None:
        fake_db.state.collections.pop(f"otari_{ready}_v1", None)

    fake_db.state.before_delete = stall if obstacle == "stalled" else lose_collection
    started = time.monotonic()
    assert _run(client, worker) is True

    assert time.monotonic() - started < 10
    assert _file(client, api_key_header, ready, file_id)["status"] == "failed"
    # Not deleted as far as Otari can tell, so the ids stay for a later removal of the file to find.
    assert _chunk_rows(test_db, file_id) == 1
    test_db.expire_all()
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert "resumable" not in (job.checkpoint or {})


def _kept_after_a_budget_refusal(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    store_id: str,
    test_db: Session,
    clock: Clock,
) -> tuple[str, VectorStoreIngestion, Callable[[], None]]:
    """Attach a file whose budget runs out after its first batch, leaving that batch kept for a resume.

    Returns the file, the worker, and a call that lifts the budget again.
    """
    file_id = _attach(client, api_key_header, store_id)
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 0.0}, headers=master_key_header)
    budget_id = budget.json()["budget_id"]
    users = _user_table()

    def refuse_from_now_on() -> None:
        test_db.execute(update(users).where(users.c.user_id == "default").values(budget_id=budget_id))
        test_db.commit()

    def lift() -> None:
        test_db.execute(update(users).where(users.c.user_id == "default").values(budget_id=None))
        test_db.commit()

    embeddings.before = refuse_from_now_on
    clock.now = datetime.now(UTC)
    worker = _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=1)
    assert _run(client, worker) is True
    embeddings.before = None
    assert len(_points(fake_db, store_id)) == 1
    assert _file(client, api_key_header, store_id, file_id)["status"] == "failed"
    return file_id, worker, lift


def test_a_file_resumed_before_its_kept_chunks_are_due_is_not_swept(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    clock = Clock()
    file_id, worker, lift = _kept_after_a_budget_refusal(
        client, master_key_header, api_key_header, fake_db, embeddings, ready, test_db, clock
    )
    lift()
    assert client.post(f"{_STORES}/{ready}/files", json={"file_id": file_id}, headers=api_key_header).status_code == 200
    # Long past the retention, so a sweep that still took the job would delete what the resume writes.
    clock.now += timedelta(days=8)

    assert _sweep(client, worker) is False
    assert _run(client, worker) is True

    attached = _file(client, api_key_header, ready, file_id)
    assert attached["status"] == "completed", attached
    assert attached["usage_bytes"] > 0
    points = _points(fake_db, ready)
    assert len(points) >= 3
    assert _chunk_rows(test_db, file_id) == len(points)


def test_a_resume_racing_the_sweep_does_not_deadlock(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A resume locks the file's row and then its job, so the sweep does too: taken the other way round, Postgres
    aborts one of the two."""
    clock = Clock()
    file_id, worker, lift = _kept_after_a_budget_refusal(
        client, master_key_header, api_key_header, fake_db, embeddings, ready, test_db, clock
    )
    lift()
    clock.now += timedelta(days=8)
    latest_for_file = VectorStoreJobRepository.latest_for_file
    sweeps: list[asyncio.Task[bool]] = []

    def blocks_another(pid: int) -> bool:
        with test_db.get_bind().engine.connect() as connection:
            return bool(
                connection.execute(
                    sql("SELECT EXISTS (SELECT 1 FROM pg_stat_activity WHERE :pid = ANY(pg_blocking_pids(pid)))"),
                    {"pid": pid},
                ).scalar()
            )

    async def sweep_meanwhile(self: VectorStoreJobRepository, *args: Any) -> Any:
        """The resume holds the file's row and takes the job next: the sweep runs until it waits on the resume."""
        if not sweeps:
            pid = (await self.db.execute(sql("SELECT pg_backend_pid()"))).scalar_one()
            sweeps.append(asyncio.create_task(worker.sweep_kept()))
            async with asyncio.timeout(10):
                while not await asyncio.to_thread(blocks_another, pid):
                    await asyncio.sleep(0.01)
        return await latest_for_file(self, *args)

    monkeypatch.setattr(VectorStoreJobRepository, "latest_for_file", sweep_meanwhile)
    resumed = client.post(f"{_STORES}/{ready}/files", json={"file_id": file_id}, headers=api_key_header)
    assert resumed.status_code == 200, resumed.text

    async def finish() -> bool:
        return await asyncio.wait_for(sweeps[0], timeout=30)

    portal = client.portal
    assert portal is not None
    portal.call(finish)
    assert _run(client, worker) is True

    # The resume won, so the sweep left the kept chunk alone and the file carried on after it.
    assert _file(client, api_key_header, ready, file_id)["status"] == "completed"
    assert len(embeddings.embedded) == len(_points(fake_db, ready))


@pytest.mark.parametrize("meanwhile", ["resume", "job_moved"])
def test_a_sweep_already_deleting_kept_chunks_wins_over_a_resume(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    meanwhile: str,
) -> None:
    """A resume while the sweep deletes is refused; a job that moved anyway is left as it now stands."""
    clock = Clock()
    file_id, worker, lift = _kept_after_a_budget_refusal(
        client, master_key_header, api_key_header, fake_db, embeddings, ready, test_db, clock
    )
    lift()
    answers: list[int] = []

    def move_the_job() -> None:
        test_db.execute(
            update(VectorStoreJob)
            .where(VectorStoreJob.file_id == file_id)
            .values(status="queued", kept_until=None, run_after=clock.now + timedelta(days=30))
        )
        test_db.commit()

    async def interleave() -> None:
        fake_db.state.before_delete = None
        if meanwhile == "resume":
            response = await asyncio.to_thread(
                client.post, f"{_STORES}/{ready}/files", json={"file_id": file_id}, headers=api_key_header
            )
            answers.append(response.status_code)
        else:
            await asyncio.to_thread(move_the_job)

    fake_db.state.before_delete = interleave
    clock.now += timedelta(days=8)
    assert _sweep(client, worker) is True

    assert _points(fake_db, ready) == {}
    attached = _file(client, api_key_header, ready, file_id)
    assert attached["status"] == "failed"
    if meanwhile == "resume":
        assert answers == [409]
        assert attached["usage_bytes"] == 0
        assert "deleted after 7 days" in attached["last_error"]["message"]
    else:
        # The sweep's ending does not write over a job it no longer holds.
        assert "deleted after" not in attached["last_error"]["message"]
        assert _chunk_rows(test_db, file_id) == 1


def test_a_database_configuration_that_breaks_mid_file_keeps_what_was_written(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    clock = Clock()
    worker = _retried_after_one_batch(client, fake_db, embeddings, clock)
    embedded = len(embeddings.embedded)

    def undecryptable(*_args: Any, **_kwargs: Any) -> Any:
        raise VectorDatabaseUnavailableError("the stored key could not be decrypted")

    with monkeypatch.context() as patched:
        patched.setattr(_ingestion, "tenant_database", undecryptable)
        assert _run(client, worker) is True

    failed = _file(client, api_key_header, ready, file_id)
    assert failed["status"] == "failed"
    assert failed["last_error"]["code"] == "server_error"
    assert "not configured" in failed["last_error"]["message"]
    assert "kept for 7 days" in failed["last_error"]["message"]
    assert failed["usage_bytes"] > 0
    assert len(_points(fake_db, ready)) == 1
    assert _chunk_rows(test_db, file_id) == 1

    # Once the configuration is fixed, attaching again carries on after the batch already written.
    assert client.post(f"{_STORES}/{ready}/files", json={"file_id": file_id}, headers=api_key_header).status_code == 200
    assert _run(client, worker) is True
    assert _file(client, api_key_header, ready, file_id)["status"] == "completed"
    assert len(embeddings.embedded) == embedded - 1 + len(_points(fake_db, ready))


def test_an_attribute_that_is_not_a_finite_number_is_refused(
    client: TestClient, api_key_header: dict[str, str], ready: str
) -> None:
    uploaded = client.post(
        f"{API_ROOT}/files",
        headers=api_key_header,
        files={"file": ("notes.txt", _TEXT.encode(), "text/plain")},
        data={"purpose": "assistants"},
    )
    file_id = uploaded.json()["id"]
    for value in ("NaN", "Infinity", "-Infinity"):
        response = client.post(
            f"{_STORES}/{ready}/files",
            content=f'{{"file_id": "{file_id}", "attributes": {{"score": {value}}}}}',
            headers={**api_key_header, "Content-Type": "application/json"},
        )
        assert response.status_code == 422, (value, response.text)


@pytest.mark.parametrize("crash_after", [0, 1], ids=["before-any-checkpoint", "past-the-checkpoint"])
@pytest.mark.parametrize("sweep_fails_first", [False, True], ids=["first-try", "after-a-failed-try"])
def test_a_sweep_reaches_the_batch_a_kept_job_wrote_past_its_checkpoint(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    sweep_fails_first: bool,
    crash_after: int,
) -> None:
    """On a database that cannot delete by filter, the sweep reaches a batch written but never checkpointed.

    Its ids were recorded before its write. A job that kept chunks before any checkpoint still gets a deadline,
    and a try that fails leaves the records, so the next day's try still reaches them.
    """
    fake_db.state.capabilities = frozenset(Capability) - {Capability.DELETE_BY_FILTER}
    _connect(client, master_key_header, workspace_id, _DIMENSION)
    store_id = _store(client, api_key_header)
    file_id = _attach(client, api_key_header, store_id)
    clock = Clock()
    worker = _worker(
        client,
        fake_db,
        clock=clock,
        vector_store_ingestion_embedding_batch=1,
        vector_store_ingestion_max_attempts=1,
    )
    with monkeypatch.context() as patched:
        _crash_before_checkpoint(patched, after_ordinal=crash_after)
        assert _run(client, worker) is True
    assert _file(client, api_key_header, store_id, file_id)["status"] == "failed"
    assert len(_points(fake_db, store_id)) == crash_after + 1
    assert _chunk_rows(test_db, file_id) == crash_after + 1
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert job.kept_until is not None

    clock.now += timedelta(days=8)
    if sweep_fails_first:
        fake_db.state.unreachable = True
        assert _sweep(client, worker) is True
        fake_db.state.unreachable = False
        test_db.refresh(job)
        assert job.checkpoint is not None and job.checkpoint.get("resumable") is False
        assert (
            client.post(f"{_STORES}/{store_id}/files", json={"file_id": file_id}, headers=api_key_header).status_code
            == 409
        )
        clock.now += timedelta(days=1)
    assert _sweep(client, worker) is True

    assert _points(fake_db, store_id) == {}


@pytest.mark.parametrize("by_filter", [True, False], ids=["by-filter", "by-id"])
def test_a_write_that_lands_after_the_sweep_goes_with_the_file(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    by_filter: bool,
) -> None:
    """A worker suspended before its write sends it once the sweep has deleted that generation's chunks."""
    if not by_filter:
        fake_db.state.capabilities = frozenset(Capability) - {Capability.DELETE_BY_FILTER}
    clock = Clock()
    file_id, worker, _lift = _kept_after_a_budget_refusal(
        client, master_key_header, api_key_header, fake_db, embeddings, ready, test_db, clock
    )
    late = _points(fake_db, ready)
    assert late
    clock.now += timedelta(days=8)
    assert _sweep(client, worker) is True
    assert _points(fake_db, ready) == {}

    fake_db.state.collections[f"otari_{ready}_v1"].update(late)
    assert client.delete(f"{_STORES}/{ready}/files/{file_id}", headers=api_key_header).status_code == 200
    (leftover,) = _leftovers(test_db, ready)
    assert {point.metadata["ingestion_id"] for point in late.values()} <= set(leftover.generations)

    run_removals(client, fake_db)
    assert _points(fake_db, ready) == {}


def test_superseded_chunks_a_completed_file_could_not_delete_go_with_the_file(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    """The file completes all the same, and what stayed is still on record for its removal."""
    file_id = _attach(client, api_key_header, ready)
    clock = Clock()
    worker = _worker(client, fake_db, clock=clock)
    fake_db.state.unconfirmed_upserts = 3
    assert _run(client, worker) is True
    first = set(_points(fake_db, ready))
    assert first

    def fail_the_cleanup() -> None:
        raise ProviderTimeoutError("fake")

    fake_db.state.before_delete = fail_the_cleanup
    # Cut otherwise, so ingested again under a new generation.
    embeddings.max_chars = 200
    clock.now += timedelta(hours=1)
    assert _run(client, worker) is True
    assert _file(client, api_key_header, ready, file_id)["status"] == "completed"
    assert first < set(_points(fake_db, ready))

    fake_db.state.before_delete = None
    assert client.delete(f"{_STORES}/{ready}/files/{file_id}", headers=api_key_header).status_code == 200
    run_removals(client, fake_db)
    assert _points(fake_db, ready) == {}


def test_a_step_cancelled_by_something_else_counts_as_a_failed_try(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    file_id = _attach(client, api_key_header, ready)

    async def awaits_something_cancelled() -> None:
        cancelled: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        cancelled.cancel()
        await cancelled

    embeddings.before = awaits_something_cancelled
    assert _run(client, _worker(client, fake_db)) is True

    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert (job.status, job.attempts, job.uncounted_attempts) == ("queued", 1, 0)
    assert job.last_error == "The file could not be ingested."


@pytest.mark.parametrize("ending", ["_retry_or_fail", "_fail"])
def test_an_ending_cancelled_by_something_else_leaves_the_job_to_its_lease(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
) -> None:
    """Handed back as at shutdown, its try would not count, and the file could come round for ever."""
    file_id = _attach(client, api_key_header, ready)
    embeddings.error = ProviderError(
        "refused", provider_name="openai", status_code=503 if ending == "_retry_or_fail" else 400
    )
    reached: list[str] = []

    async def awaits_something_cancelled(*_args: Any, **_kwargs: Any) -> None:
        reached.append(ending)
        cancelled: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        cancelled.cancel()
        await cancelled

    clock = Clock()
    worker = _worker(client, fake_db, clock=clock)
    with monkeypatch.context() as patched:
        patched.setattr(VectorStoreIngestion, ending, awaits_something_cancelled)
        assert _run(client, worker) is True
    assert reached == [ending]

    def job() -> VectorStoreJob:
        test_db.expire_all()
        return test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()

    assert (job().status, job().attempts, job().uncounted_attempts) == ("running", 1, 0)

    embeddings.error = None
    assert _run(client, worker) is False
    clock.now += timedelta(minutes=6)
    assert _run(client, worker) is True
    assert (job().attempts, job().uncounted_attempts) == (2, 0)
    assert _file(client, api_key_header, ready, file_id)["status"] == "completed"


def test_removing_what_no_worker_touched_records_only_the_stores_collection(
    client: TestClient, api_key_header: dict[str, str], fake_db: FakeDatabases, ready: str, test_db: Session
) -> None:
    file_id = _attach(client, api_key_header, ready)
    assert client.delete(f"{_STORES}/{ready}/files/{file_id}", headers=api_key_header).status_code == 200
    assert _leftovers(test_db, ready) == []
    assert client.delete(f"{_STORES}/{ready}", headers=api_key_header).status_code == 200
    (leftover,) = _leftovers(test_db, ready)
    assert leftover.file_id is None and leftover.collection_names == [f"otari_{ready}_v1"]


def test_removing_what_a_worker_ingested_leaves_a_record_of_each(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    assert _run(client, _worker(client, fake_db)) is True
    assert client.delete(f"{_STORES}/{ready}/files/{file_id}", headers=api_key_header).status_code == 200
    assert client.delete(f"{_STORES}/{ready}", headers=api_key_header).status_code == 200
    assert {leftover.file_id for leftover in _leftovers(test_db, ready)} == {file_id, None}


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
            # Qdrant's own words, the only 404 any-vector reads as a missing collection.
            return httpx.Response(404, json={"status": {"error": f"Not found: Collection `{name}` doesn't exist!"}})
        stored = self.collections[name]
        if len(parts) == 2:
            vectors = {"size": stored["size"], "distance": "Cosine"}
            return httpx.Response(
                200, json={"result": {"config": {"params": {"vectors": vectors}}, "payload_schema": stored["schema"]}}
            )
        if parts[2:] == ["index"] and method == "PUT":
            stored["schema"][json.loads(request.content)["field_name"]] = {"data_type": "keyword"}
            # A write answers whether it completed, which any-vector requires of every write.
            return httpx.Response(200, json={"result": {"status": "completed"}})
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


@pytest.mark.parametrize("reachable", [True, False], ids=["reachable", "unreachable"])
def test_deleting_a_store_drops_a_collection_ingestion_made_but_never_recorded(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    reachable: bool,
) -> None:
    """A create whose answer was lost leaves a collection the store's row does not record."""
    _connect(client, master_key_header, workspace_id, None)
    store_id = _store(client, api_key_header)
    collection = f"otari_{store_id}_v1"
    # A worker pins the model before it creates the collection.
    test_db.execute(update(VectorStore).where(VectorStore.id == store_id).values(embedding_target=_SMALL))
    test_db.commit()
    fake_db.state.collections[collection] = {}
    fake_db.state.dimensions[collection] = _DIMENSION
    fake_db.state.unreachable = not reachable

    assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    assert test_db.get(VectorStore, store_id) is None
    run_removals(client, fake_db)
    assert (collection in fake_db.state.collections) is not reachable


def test_a_worker_holding_a_store_lets_it_be_updated_but_not_deleted(postgres_url: str, ready: str) -> None:
    """The worker's hold on its store is FOR KEY SHARE: an update of the store goes ahead, a delete waits."""
    url = postgres_url.replace("postgresql+psycopg2://", "postgresql+asyncpg://").replace(
        "postgresql://", "postgresql+asyncpg://"
    )

    async def check() -> None:
        engine = create_async_engine(url)
        try:
            async with engine.connect() as holder, engine.connect() as other:
                await holder.begin()
                held = await VectorStoreRepository(cast(Any, AsyncSession(bind=holder))).by_id_held(ready)
                assert held is not None
                await other.begin()
                await other.execute(sql("SET LOCAL lock_timeout = '1s'"))
                await other.execute(sql("UPDATE vector_stores SET name = 'renamed' WHERE id = :id"), {"id": ready})
                await other.rollback()
                await other.begin()
                await other.execute(sql("SET LOCAL lock_timeout = '1s'"))
                with pytest.raises(DBAPIError, match="lock timeout"):
                    await other.execute(sql("DELETE FROM vector_stores WHERE id = :id"), {"id": ready})
                await other.rollback()
                await holder.rollback()
        finally:
            await engine.dispose()

    asyncio.run(check())


@pytest.mark.parametrize("lost", ["files:read", "vector-stores:write", "inference:run"])
def test_a_key_that_loses_any_scope_attaching_needs_has_its_file_failed(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    lost: str,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    key = test_db.get(APIKey, api_key_obj["id"])
    assert key is not None
    kept = ["vector-stores:read", "vector-stores:write", "files:read", "files:write", "inference:run"]
    key.scopes = KeyScopeSet.read([scope for scope in kept if scope != lost])
    test_db.commit()

    assert _run(client, _worker(client, fake_db)) is True

    failed = _failed_row(test_db, ready, file_id)
    assert failed.last_error_message == f"The API key that attached this file no longer holds the {lost} scope."
    assert embeddings.inputs == []
    assert _points(fake_db, ready) == {}


@pytest.mark.parametrize("change", ["revoked", "expired"])
def test_a_key_revoked_or_expired_during_a_job_stops_it_at_the_next_call(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    change: str,
) -> None:
    file_id = _attach(client, api_key_header, ready)

    def after_the_first_call() -> None:
        embeddings.before = None
        values: dict[str, Any] = (
            {"is_active": False} if change == "revoked" else {"expires_at": datetime.now(UTC) - timedelta(minutes=1)}
        )
        test_db.execute(update(APIKey).where(APIKey.id == api_key_obj["id"]).values(**values))
        test_db.commit()

    embeddings.before = after_the_first_call
    assert _run(client, _worker(client, fake_db, vector_store_ingestion_embedding_batch=1)) is True

    failed = _failed_row(test_db, ready, file_id)
    detail = "API key is inactive" if change == "revoked" else "API key has expired"
    assert failed.last_error_message == f"The API key that attached this file is unusable: {detail}."
    assert len(embeddings.inputs) == 1


def test_a_key_revoked_after_the_last_embedding_publishes_nothing(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    write = VectorStoreIngestion._write

    async def revoke_after_the_write(self: VectorStoreIngestion, *args: Any) -> None:
        # The file is one batch, so this is the last write, and no embedding call follows it.
        await write(self, *args)

        def revoke() -> None:
            test_db.execute(update(APIKey).where(APIKey.id == api_key_obj["id"]).values(is_active=False))
            test_db.commit()

        await asyncio.to_thread(revoke)

    monkeypatch.setattr(VectorStoreIngestion, "_write", revoke_after_the_write)
    assert _run(client, _worker(client, fake_db)) is True

    failed = _failed_row(test_db, ready, file_id)
    assert failed.status == "failed" and failed.published_generation is None
    assert failed.last_error_message == "The API key that attached this file is unusable: API key is inactive."
    assert _points(fake_db, ready) == {}


def test_a_key_moved_to_another_workspace_does_not_act_for_a_store_in_this_one(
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
    organization = test_db.query(Organization).first()
    assert organization is not None
    elsewhere = Workspace(name="Elsewhere", organization_id=organization.id)
    test_db.add(elsewhere)
    test_db.flush()
    key = test_db.get(APIKey, api_key_obj["id"])
    assert key is not None
    key.workspace_id = elsewhere.id
    test_db.commit()

    assert _run(client, _worker(client, fake_db)) is True

    failed = _failed_row(test_db, ready, file_id)
    assert failed.last_error_message == "The API key that attached this file cannot act for it."
    assert embeddings.inputs == []


@pytest.mark.parametrize("named", [True, False], ids=["named-in-the-request", "from-the-default"])
def test_a_dimension_the_create_request_named_is_asked_of_the_model(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    named: bool,
) -> None:
    """A model with several sizes answers with its largest unless asked, which the store's collection would refuse."""
    _connect(client, master_key_header, workspace_id, _DIMENSION)
    body = {"name": "sized", **({"embedding_dimension": _DIMENSION} if named else {})}
    store_id = client.post(_STORES, json=body, headers=api_key_header).json()["id"]
    file_id = _attach(client, api_key_header, store_id)

    assert _run(client, _worker(client, fake_db)) is True

    assert _file(client, api_key_header, store_id, file_id)["status"] == "completed"
    assert embeddings.dimensions and set(embeddings.dimensions) == {_DIMENSION if named else None}


def test_a_model_that_does_not_take_the_named_dimension_fails_the_file_once(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id, None)
    store_id = client.post(
        _STORES, json={"name": "sized", "embedding_dimension": _DIMENSION}, headers=api_key_header
    ).json()["id"]
    file_id = _attach(client, api_key_header, store_id)
    embeddings.refuses_dimensions = True

    assert _run(client, _worker(client, fake_db)) is True

    failed = _file(client, api_key_header, store_id, file_id)
    assert failed["status"] == "failed"
    assert failed["last_error"]["message"].startswith(
        "The embedding model does not take the embedding_dimension this store was created with."
    )
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert (job.status, job.attempts) == ("failed", 1)
    assert len(embeddings.refused) == 1


def test_a_retry_waits_for_the_extraction_an_attempt_stopped_in_left_running(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A thread cannot be stopped, so the retry runs its own extraction only once the earlier one has ended."""
    file_id = _attach(client, api_key_header, ready)
    real = file_extractors.extract_text_sync
    real_extract = VectorStoreIngestion._extract
    deadline = _Deadline(monkeypatch)
    release = threading.Event()
    running = {"now": 0, "most": 0, "calls": 0, "started_beside": -1, "released": 0}
    lock = threading.Lock()

    def extract(*args: Any) -> Any:
        with lock:
            running["calls"] += 1
            running["now"] += 1
            running["most"] = max(running["most"], running["now"])
            first = running["calls"] == 1
        try:
            if first:
                # The first attempt runs out of time while its thread is here, and the thread stays until the retry
                # is waiting for it.
                deadline.expire()
                running["released"] = int(release.wait(30))
            return real(*args)
        finally:
            with lock:
                running["now"] -= 1

    async def extract_on_retry(self: VectorStoreIngestion, claim: Any, *args: Any) -> Any:
        if running["calls"]:
            key = (claim.store_id, claim.file_id)
            earlier = _ingestion._EXTRACTING.get(key)

            def at_the_retrys_first_wait() -> None:
                # Still the first extraction on record: the retry is waiting for it rather than starting its own.
                running["started_beside"] = int(_ingestion._EXTRACTING.get(key) is not earlier)
                release.set()

            asyncio.get_running_loop().call_soon(at_the_retrys_first_wait)
        return await real_extract(self, claim, *args)

    monkeypatch.setattr(file_extractors, "extract_text_sync", extract)
    monkeypatch.setattr(VectorStoreIngestion, "_extract", extract_on_retry)
    clock = Clock()
    settings: dict[str, Any] = {"vector_store_ingestion_concurrency": 2}
    try:
        first = _worker(
            client, fake_db, clock=clock, vector_store_ingestion_job_timeout_sec=_Deadline.SECONDS, **settings
        )
        assert _run(client, first) is True
        test_db.expire_all()
        job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
        assert job.status == "queued"

        clock.now += timedelta(minutes=1)
        assert _run(client, _worker(client, fake_db, clock=clock, **settings)) is True
    finally:
        release.set()

    assert _file(client, api_key_header, ready, file_id)["status"] == "completed"
    assert (running["calls"], running["most"], running["started_beside"]) == (2, 1, 0)
    assert running["released"] == 1


def _capped_workspaces(test_db: Session) -> tuple[list[uuid.UUID], uuid.UUID]:
    """Store ``vs_cap_a`` in one new workspace with one job running and two queued, and ``vs_cap_b`` in another
    with one queued, younger than both. Returns the first's queued jobs, oldest first, and the second's."""
    organization = test_db.query(Organization).first()
    assert organization is not None
    now = datetime.now(UTC)
    jobs: dict[str, list[uuid.UUID]] = {"vs_cap_a": [], "vs_cap_b": []}
    for store_id, waits in (("vs_cap_a", [None, 60, 50]), ("vs_cap_b", [10])):
        workspace = Workspace(name=store_id, organization_id=organization.id)
        test_db.add(workspace)
        test_db.flush()
        test_db.add(
            VectorStore(
                id=store_id, workspace_id=workspace.id, name=store_id, collection_name=store_id, embedding_model="m"
            )
        )
        test_db.flush()
        for n, minutes in enumerate(waits):
            file_id = f"file-{store_id}-{n}"
            test_db.add(VectorStoreFile(vector_store_id=store_id, file_id=file_id, chunking_strategy={}))
            test_db.flush()
            job = VectorStoreJob(id=uuid.uuid4(), vector_store_id=store_id, workspace_id=workspace.id, file_id=file_id)
            if minutes is None:
                job.status, job.attempts, job.claimed_by, job.claimed_at, job.heartbeat_at = (
                    "running",
                    1,
                    "busy",
                    now,
                    now,
                )
            else:
                job.run_after = now - timedelta(minutes=minutes)
                jobs[store_id].append(job.id)
            test_db.add(job)
    test_db.commit()
    return jobs["vs_cap_a"], jobs["vs_cap_b"][0]


def _async_url(postgres_url: str) -> str:
    return postgres_url.replace("postgresql+psycopg2://", "postgresql+asyncpg://").replace(
        "postgresql://", "postgresql+asyncpg://"
    )


async def _claim_in(connection: Any, cap: int) -> uuid.UUID | None:
    now = datetime.now(UTC)
    job = await VectorStoreJobRepository(cast(Any, AsyncSession(bind=connection))).claim_next(
        worker="w", now=now, lease_expired_before=now - timedelta(minutes=5), workspace_cap=cap
    )
    return None if job is None else job.id


def test_a_workspace_at_its_cap_is_skipped_on_postgresql(test_db: Session, postgres_url: str) -> None:
    (oldest, _next), other = _capped_workspaces(test_db)

    async def check() -> None:
        engine = create_async_engine(_async_url(postgres_url))
        try:
            async with engine.connect() as connection:
                await connection.begin()
                assert await _claim_in(connection, cap=1) == other
                # Nothing else waits now, so the capped workspace's oldest job is taken rather than none.
                assert await _claim_in(connection, cap=1) == oldest
                await connection.rollback()
                await connection.begin()
                assert await _claim_in(connection, cap=0) == oldest
                await connection.rollback()
        finally:
            await engine.dispose()

    asyncio.run(check())


def test_two_claims_at_the_same_moment_go_over_the_cap_by_at_most_one_on_postgresql(
    test_db: Session, postgres_url: str
) -> None:
    """Each claim counts committed rows, so two in flight at once can both take the workspace's last place."""
    (oldest, following), other = _capped_workspaces(test_db)
    test_db.execute(update(VectorStoreJob).where(VectorStoreJob.status == "running").values(status="succeeded"))
    test_db.commit()

    async def check() -> None:
        engine = create_async_engine(_async_url(postgres_url))
        try:
            async with engine.connect() as first, engine.connect() as second, engine.connect() as third:
                await first.begin()
                await second.begin()
                claims = {await _claim_in(first, cap=1), await _claim_in(second, cap=1)}
                await first.commit()
                await second.commit()
                # Both took the first workspace's jobs, though the second workspace's was waiting.
                assert claims == {oldest, following}
                await third.begin()
                assert await _claim_in(third, cap=1) == other
                await third.rollback()
        finally:
            await engine.dispose()

    asyncio.run(check())


@pytest.mark.parametrize("below_cap", [0, 1])
@pytest.mark.parametrize(
    ("status", "since"), [(VectorStoreJobStatus.QUEUED, "run_after"), (VectorStoreJobStatus.RUNNING, "heartbeat_at")]
)
def test_a_claim_reads_its_index_in_order_rather_than_sorting_the_waiting_jobs_on_postgresql(
    test_db: Session, status: VectorStoreJobStatus, since: str, below_cap: int
) -> None:
    """The claim's own query, over enough waiting jobs that a plan sorting them all would cost more."""
    _capped_workspaces(test_db)
    test_db.execute(
        sql(
            "INSERT INTO vector_store_jobs (id, generation, vector_store_id, file_id, kind, status, run_after, "
            "heartbeat_at) SELECT gen_random_uuid(), gen_random_uuid(), 'vs_cap_b', 'file-vs_cap_b-0', "
            "'ingest_file', :status, now() - n * interval '1 minute', now() - n * interval '1 minute' "
            "FROM generate_series(10, 3000) n"
        ),
        {"status": status.value},
    )
    test_db.execute(sql("ANALYZE vector_store_jobs"))
    now = datetime.now(UTC)
    query = VectorStoreJobRepository.claim_probe(
        status, now=now, lease_expired_before=now - timedelta(minutes=5), below_cap=below_cap
    )
    statement = str(query.compile(dialect=test_db.get_bind().dialect, compile_kwargs={"literal_binds": True}))
    plan = "\n".join(row[0] for row in test_db.execute(sql(f"EXPLAIN {statement}")))
    test_db.rollback()
    assert f"Index Scan using ix_vector_store_jobs_{status.value}" in plan, plan
    # Already in order as read, so only ties are sorted, by id, and the first row ends it.
    assert re.search(rf"Presorted Key: (vector_store_jobs\.)?{since}$", plan, re.MULTILINE), plan


def _after_removal(
    remove: Callable[[], None], answered: threading.Event, *, call: int
) -> Callable[[], Awaitable[None]]:
    """A hook that, at its ``call``-th run, has ``remove`` run to its answer before the worker goes on with the step
    it was in: the worst case, a call sent before the removal that lands after it."""
    calls = {"n": 0}

    async def hook() -> None:
        calls["n"] += 1
        if calls["n"] != call:
            return
        asyncio.get_running_loop().run_in_executor(None, remove)
        if not await asyncio.to_thread(answered.wait, 30):
            pytest.fail("the removal never answered")

    return hook


def _without_collection(test_db: Session, fake_db: FakeDatabases, store_id: str) -> None:
    test_db.execute(
        update(VectorStore).where(VectorStore.id == store_id).values(collection_created=False, embedding_dimension=None)
    )
    test_db.commit()
    fake_db.state.collections.pop(f"otari_{store_id}_v1", None)
    fake_db.state.dimensions.pop(f"otari_{store_id}_v1", None)


def _created_at(test_db: Session, store_id: str, file_id: str) -> datetime:
    row = test_db.get(VectorStoreFile, (store_id, file_id))
    assert row is not None
    created_at = row.created_at
    test_db.rollback()
    return created_at


def _leftovers(test_db: Session, store_id: str) -> list[VectorStoreLeftover]:
    test_db.expire_all()
    return list(
        test_db.execute(select(VectorStoreLeftover).where(VectorStoreLeftover.vector_store_id == store_id)).scalars()
    )


@pytest.mark.parametrize("by_filter", [True, False], ids=["by-filter", "by-id"])
@pytest.mark.parametrize("stage", ["embedding", "writing", "creating"])
def test_a_removed_file_answers_at_once_and_lists_what_may_land_after(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    stage: str,
    by_filter: bool,
) -> None:
    """The removal runs to its answer while the worker embeds a batch, writes one, or creates the store's
    collection. When it answers, the attachment's rows are gone. A write sent before it may land after; whatever
    does is named by the removal's record, and the worker's deletes leave no point of the attachment."""
    if not by_filter:
        fake_db.state.capabilities = frozenset(Capability) - {Capability.DELETE_BY_FILTER}
    if stage == "creating":
        _without_collection(test_db, fake_db, ready)
    file_id = _attach(client, api_key_header, ready)
    removed: dict[str, Any] = {}
    answered = threading.Event()

    def remove() -> None:
        removed["status"] = client.delete(f"{_STORES}/{ready}/files/{file_id}", headers=api_key_header).status_code
        answered.set()

    hook = _after_removal(remove, answered, call=1 if stage == "creating" else 2)

    async def held_after_removal() -> None:
        # The write sent before the removal goes unanswered, and lands only once the worker has given up on it.
        await hook()
        if answered.is_set() and not fake_db.state.held:
            fake_db.state.held_upserts = 1

    if stage == "embedding":
        embeddings.before = hook
    elif stage == "writing":
        fake_db.state.before_upsert = held_after_removal
    else:
        fake_db.state.before_create = hook

    assert _run(client, _worker(client, fake_db, vector_store_ingestion_embedding_batch=1)) is True
    for collection, points in fake_db.state.held:
        fake_db.state.collections[collection].update({point.id: point for point in points})

    assert removed["status"] == 200
    test_db.expire_all()
    assert test_db.get(VectorStoreFile, (ready, file_id)) is None
    assert test_db.execute(select(VectorStoreChunk).where(VectorStoreChunk.file_id == file_id)).first() is None
    (leftover,) = _leftovers(test_db, ready)
    assert leftover.file_id == file_id
    landed = {i: p for i, p in _points(fake_db, ready).items() if p.metadata.get("file_id") == file_id}
    if stage == "writing":
        assert landed  # the write sent before the removal landed after it
    for point_id, point in landed.items():
        assert point.metadata["ingestion_id"] in leftover.generations
        if not by_filter:
            assert leftover.chunk_ids is not None and point_id in leftover.chunk_ids
    if stage == "creating":
        # Created for a store that goes on, so recorded, though the file that created it was removed.
        store = test_db.get(VectorStore, ready)
        assert store is not None and store.collection_created
    run_removals_to_the_end(client, fake_db)
    assert [i for i, p in _points(fake_db, ready).items() if p.metadata.get("file_id") == file_id] == []
    assert _leftovers(test_db, ready) == []


@pytest.mark.parametrize("by_filter", [True, False], ids=["by-filter", "by-id"])
def test_an_unconfirmed_write_that_lands_after_its_file_is_removed_is_unpublished_and_listed(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    by_filter: bool,
) -> None:
    """A write goes unconfirmed, the attempt ends, the file is removed, and only then does the write land. A
    search counts only a chunk of an attachment's published generation, and none publishes this one."""
    if not by_filter:
        fake_db.state.capabilities = frozenset(Capability) - {Capability.DELETE_BY_FILTER}
    file_id = _attach(client, api_key_header, ready)
    fake_db.state.held_upserts = 10
    assert _run(client, _worker(client, fake_db)) is True
    assert fake_db.state.held
    fake_db.state.held_upserts = 0

    removal = client.delete(f"{_STORES}/{ready}/files/{file_id}", headers=api_key_header)
    assert removal.status_code == 200
    assert _points(fake_db, ready) == {}

    for collection, points in fake_db.state.held:
        fake_db.state.collections[collection].update({point.id: point for point in points})
    landed = _points(fake_db, ready)
    assert landed
    (leftover,) = _leftovers(test_db, ready)
    assert leftover.file_id == file_id
    assert leftover.collection_names == [f"otari_{ready}_v1"]
    published = {str(g) for g in test_db.execute(select(VectorStoreFile.published_generation)).scalars()}
    for point_id, point in landed.items():
        assert point.metadata["ingestion_id"] not in published
        assert point.metadata["ingestion_id"] in leftover.generations
        if not by_filter:
            assert point_id in (leftover.chunk_ids or [])


@pytest.mark.parametrize("stage", ["writing", "creating"])
def test_a_deleted_store_answers_at_once_and_lists_its_collections(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    stage: str,
) -> None:
    if stage == "creating":
        _without_collection(test_db, fake_db, ready)
    _attach(client, api_key_header, ready)
    collection = f"otari_{ready}_v1"
    deleted: dict[str, Any] = {}
    answered = threading.Event()

    def delete_store() -> None:
        deleted["status"] = client.delete(f"{_STORES}/{ready}", headers=api_key_header).status_code
        answered.set()

    hook = _after_removal(delete_store, answered, call=1)
    if stage == "writing":
        fake_db.state.before_upsert = hook
    else:
        fake_db.state.before_create = hook

    assert _run(client, _worker(client, fake_db, vector_store_ingestion_embedding_batch=1)) is True

    assert deleted["status"] == 200
    test_db.expire_all()
    assert test_db.get(VectorStore, ready) is None
    (leftover,) = _leftovers(test_db, ready)
    assert leftover.file_id is None and collection in leftover.collection_names
    run_removals_to_the_end(client, fake_db)
    assert collection not in fake_db.state.collections
    assert _leftovers(test_db, ready) == []


@pytest.mark.parametrize("by_filter", [True, False], ids=["by-filter", "by-id"])
def test_a_removal_that_runs_late_leaves_the_files_new_attachment_alone(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    by_filter: bool,
) -> None:
    """The file is removed, attached and ingested again before a worker deletes the old attachment's chunks, at
    the same instant as far as its timestamp says. The deletes then leave the new one's chunks and rows alone."""
    if not by_filter:
        fake_db.state.capabilities = frozenset(Capability) - {Capability.DELETE_BY_FILTER}
    file_id = _attach(client, api_key_header, ready)
    assert _run(client, _worker(client, fake_db)) is True
    attached_at = _created_at(test_db, ready, file_id)
    assert client.delete(f"{_STORES}/{ready}/files/{file_id}", headers=api_key_header).status_code == 200
    again = client.post(
        f"{_STORES}/{ready}/files",
        json={"file_id": file_id, "chunking_strategy": _SMALL_CHUNKS},
        headers=api_key_header,
    )
    assert again.status_code == 200, again.text
    # The replacement bears the very timestamp of the attachment it replaces.
    test_db.execute(update(VectorStoreFile).where(VectorStoreFile.file_id == file_id).values(created_at=attached_at))
    test_db.commit()
    assert _run(client, _worker(client, fake_db)) is True
    generation = str(_published(test_db, file_id)[0].published_generation)
    replacement = {i for i, p in _points(fake_db, ready).items() if p.metadata["ingestion_id"] == generation}
    assert replacement

    run_removals_to_the_end(client, fake_db)
    assert set(_points(fake_db, ready)) == replacement
    assert _file(client, api_key_header, ready, file_id)["status"] == "completed"


def test_chunks_are_indexed_by_generation_on_a_collection_made_without_it(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
) -> None:
    """A collection created before chunks carried a generation gets the index before the first is written, and
    again before a delete that filters on it, which a strict database would otherwise refuse for good."""
    collection = f"otari_{ready}_v1"
    fake_db.state.indexes[collection] = {"file_id"}
    at_write: list[set[str]] = []
    fake_db.state.before_upsert = lambda: at_write.append(set(fake_db.state.indexes[collection]))
    file_id = _attach(client, api_key_header, ready)
    assert _run(client, _worker(client, fake_db)) is True
    assert at_write and all("ingestion_id" in keys for keys in at_write)

    fake_db.state.indexes[collection] = {"file_id"}
    assert client.delete(f"{_STORES}/{ready}/files/{file_id}", headers=api_key_header).status_code == 200
    run_removals(client, fake_db)
    assert _points(fake_db, ready) == {}


def test_a_worker_cleans_up_by_generation_on_a_collection_that_does_not_index_it(
    client: TestClient, api_key_header: dict[str, str], fake_db: FakeDatabases, embeddings: Embeddings, ready: str
) -> None:
    file_id = _attach(client, api_key_header, ready)

    def refused_after_the_first_batch() -> None:
        fake_db.state.indexes[f"otari_{ready}_v1"] = {"file_id"}
        embeddings.error = ProviderError("No such model", provider_name="openai", status_code=400)

    embeddings.before = refused_after_the_first_batch
    assert _run(client, _worker(client, fake_db, vector_store_ingestion_embedding_batch=1)) is True

    assert _file(client, api_key_header, ready, file_id)["status"] == "failed"
    assert fake_db.state.upserts == 1
    assert _points(fake_db, ready) == {}


@pytest.mark.parametrize("by_filter", [True, False], ids=["by-filter", "by-id"])
def test_a_removal_the_database_cannot_take_yet_is_retried_until_it_does(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    by_filter: bool,
) -> None:
    if not by_filter:
        fake_db.state.capabilities = frozenset(Capability) - {Capability.DELETE_BY_FILTER}
    file_id = _attach(client, api_key_header, ready)
    assert _run(client, _worker(client, fake_db)) is True
    points = set(_points(fake_db, ready))
    recorded = set(
        test_db.execute(select(VectorStoreChunk.chunk_id).where(VectorStoreChunk.file_id == file_id)).scalars()
    )
    assert points and recorded == points
    url = f"{_STORES}/{ready}/files/{file_id}"

    fake_db.state.unreachable = True
    assert client.delete(url, headers=api_key_header).status_code == 200
    test_db.expire_all()
    assert test_db.get(VectorStoreFile, (ready, file_id)) is None
    assert client.get(url, headers=api_key_header).status_code == 404
    run_removals(client, fake_db)
    assert set(_points(fake_db, ready)) == points
    (leftover,) = _leftovers(test_db, ready)
    assert set(leftover.chunk_ids or []) == recorded

    # Attached again meanwhile: a new attachment, whose chunks the old one's removal never touches.
    again = client.post(f"{_STORES}/{ready}/files", json={"file_id": file_id}, headers=api_key_header)
    assert again.status_code == 200, again.text
    fake_db.state.unreachable = False
    run_removals(client, fake_db, later=timedelta(minutes=2))
    assert _points(fake_db, ready) == {}
    assert _run(client, _worker(client, fake_db)) is True
    row, _job = _published(test_db, file_id)
    standing = dict(_points(fake_db, ready))
    assert standing and len(standing) == row.chunk_count
    assert {p.metadata["ingestion_id"] for p in standing.values()} == {str(row.published_generation)}
    run_removals(client, fake_db, later=timedelta(hours=2))
    assert _points(fake_db, ready) == standing
    assert _leftovers(test_db, ready) == []


def test_a_store_delete_the_database_cannot_take_yet_is_retried_until_it_does(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    assert _run(client, _worker(client, fake_db)) is True
    collection = f"otari_{ready}_v1"

    fake_db.state.unreachable = True
    assert client.delete(f"{_STORES}/{ready}", headers=api_key_header).status_code == 200
    test_db.expire_all()
    assert test_db.get(VectorStore, ready) is None
    assert test_db.get(VectorStoreFile, (ready, file_id)) is None
    assert client.get(f"{_STORES}/{ready}", headers=api_key_header).status_code == 404
    run_removals(client, fake_db)
    assert collection in fake_db.state.collections

    fake_db.state.unreachable = False
    run_removals(client, fake_db, later=timedelta(minutes=2))
    assert collection not in fake_db.state.collections


@pytest.mark.parametrize("moved", ["between-batches", "before-publishing"])
def test_a_key_given_to_another_user_mid_file_stops_acting_for_it(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    moved: str,
) -> None:
    """A key declared in the configuration can change owner under the same id. The file was read as the first owner's,
    so nothing more of it is embedded for the second, and it is not published."""
    created = client.post(f"{API_ROOT}/users", json={"user_id": "second-owner"}, headers=master_key_header)
    assert created.status_code == 200, created.text
    file_id = _attach(client, api_key_header, ready)

    def give_away() -> None:
        test_db.execute(update(APIKey).where(APIKey.id == api_key_obj["id"]).values(user_id="second-owner"))
        test_db.commit()

    if moved == "between-batches":
        embeddings.before = give_away
        worker = _worker(client, fake_db, vector_store_ingestion_embedding_batch=1)
    else:
        fake_db.state.before_upsert = give_away
        worker = _worker(client, fake_db)
    assert _run(client, worker) is True

    failed = _failed_row(test_db, ready, file_id)
    assert failed.last_error_message == "The API key that attached this file now belongs to another user."
    assert len(embeddings.inputs) == 1
    assert test_db.get(User, "second-owner") is not None
    assert {row.user_id for row in test_db.execute(select(UsageLog)).scalars()} == {api_key_obj["user_id"]}
    assert _points(fake_db, ready) == {}


def test_a_key_given_to_another_user_between_attempts_stops_acting_for_it(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    """The next attempt is held to the user who attached the file, not to whoever the key is by then."""
    created = client.post(f"{API_ROOT}/users", json={"user_id": "second-owner"}, headers=master_key_header)
    assert created.status_code == 200, created.text
    file_id = _attach(client, api_key_header, ready)
    _stop_mid_job(client, _worker(client, fake_db), embeddings, at_call=1)
    embeddings.inputs.clear()
    test_db.execute(update(APIKey).where(APIKey.id == api_key_obj["id"]).values(user_id="second-owner"))
    test_db.commit()

    assert _run(client, _worker(client, fake_db)) is True

    failed = _failed_row(test_db, ready, file_id)
    assert failed.last_error_code == "server_error"
    assert failed.last_error_message == "The API key that attached this file now belongs to another user."
    assert embeddings.embedded == []


def test_a_job_that_does_not_say_whose_it_is_runs_and_a_resume_says(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    test_db.execute(update(VectorStoreJob).values(user_id=None))
    test_db.commit()
    fake_db.state.failing_upserts = len(_ingestion._WRITE_RETRY_WAITS) + 1
    assert _run(client, _worker(client, fake_db, vector_store_ingestion_max_attempts=1)) is True
    assert embeddings.inputs != []
    _failed_row(test_db, ready, file_id)

    resumed = client.post(f"{_STORES}/{ready}/files", json={"file_id": file_id}, headers=api_key_header)
    assert resumed.status_code == 200, resumed.text

    test_db.expire_all()
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert job.user_id == api_key_obj["user_id"]
    assert _run(client, _worker(client, fake_db)) is True
    assert _file(client, api_key_header, ready, file_id)["status"] == "completed"


async def _set_before_the_end_of(task: asyncio.Task[Any], event: asyncio.Event) -> None:
    """Wait for ``event``, and fail if ``task`` ends without setting it."""
    waiting = asyncio.create_task(event.wait())
    await asyncio.wait({waiting, task}, return_when=asyncio.FIRST_COMPLETED)
    waiting.cancel()
    assert event.is_set(), f"the pool ended first: {task}"


@pytest.mark.parametrize("refund", ["late", "stuck"])
def test_a_refund_that_is_held_up_at_shutdown_does_not_hold_up_the_worker(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    refund: str,
) -> None:
    """The refund of the embedding call a shutdown cuts off waits on a lock. One that gets it soon lands before the
    pool stops. One that does not is left to finish on its own session, and counted: the job is handed back and the
    pool returns inside the app's bound either way."""
    file_id = _attach(client, api_key_header, ready)
    assert _ingestion._SETTLE_SECONDS < main._REFRESHER_STOP_TIMEOUT_SECONDS
    # The late refund always lands within it, however slow the machine; the stuck one never does.
    monkeypatch.setattr(_ingestion, "_SETTLE_SECONDS", 3600 if refund == "late" else 0.5)
    reached, refunding, unblocked, refunded = asyncio.Event(), asyncio.Event(), asyncio.Event(), asyncio.Event()
    order: list[str] = []
    refund_reservation = cast(Any, _passthrough).refund_reservation

    async def held_up(*args: Any, **kwargs: Any) -> None:
        refunding.set()
        await unblocked.wait()
        try:
            await refund_reservation(*args, **kwargs)
            order.append("refunded")
        finally:
            refunded.set()

    async def wait_for_the_stop() -> None:
        reached.set()
        await asyncio.sleep(3600)

    monkeypatch.setattr(_passthrough, "refund_reservation", held_up)
    embeddings.before = wait_for_the_stop
    worker = _worker(client, fake_db)

    async def stop() -> None:
        loop = asyncio.get_running_loop()
        pool = asyncio.create_task(VectorStoreIngestion.run_workers(lambda: worker, concurrency=1, poll_interval=0.001))
        try:
            await _set_before_the_end_of(pool, reached)
            pool.cancel()
            await _set_before_the_end_of(pool, refunding)
            if refund == "late":
                loop.call_later(0.1, unblocked.set)
            await asyncio.wait({pool})
            order.append("stopped")
        finally:
            unblocked.set()
            pool.cancel()
            await asyncio.wait({pool})
            if refunding.is_set():
                await refunded.wait()

    portal = client.portal
    assert portal is not None
    gateway_logger.addHandler(caplog.handler)
    try:
        portal.call(stop)
    finally:
        gateway_logger.removeHandler(caplog.handler)

    assert order == (["refunded", "stopped"] if refund == "late" else ["stopped", "refunded"])
    assert ("abandoned 1 vector store ingestion step(s)" in caplog.text) is (refund == "stuck")
    test_db.expire_all()
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert (job.status, job.attempts, job.uncounted_attempts, job.claimed_by) == ("queued", 1, 1, None)


def test_a_file_being_read_is_handed_back_when_the_loops_end_unexpectedly(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The job is queued again by the time the pool ends, with the reading thread still running."""

    class Died(BaseException): ...

    file_id = _attach(client, api_key_header, ready)
    reading, release = threading.Event(), threading.Event()

    def extract(*_args: Any, **_kwargs: Any) -> Any:
        reading.set()
        release.wait(60)
        raise RuntimeError

    async def die(_self: VectorStoreIngestion) -> bool:
        await asyncio.to_thread(reading.wait, 30)
        raise Died

    monkeypatch.setattr(file_extractors, "extract_text_sync", extract)
    monkeypatch.setattr(VectorStoreIngestion, "remove_once", die)
    worker = _worker(client, fake_db)

    async def run() -> None:
        with pytest.raises(BaseExceptionGroup):
            await VectorStoreIngestion.run_workers(lambda: worker, concurrency=1, poll_interval=0.001)

    portal = client.portal
    assert portal is not None
    try:
        portal.call(run)
        assert not release.is_set()
        test_db.expire_all()
        job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
        assert (job.status, job.uncounted_attempts, job.claimed_by) == ("queued", 1, None)
    finally:
        release.set()


@pytest.mark.parametrize("answers", [True, False])
def test_a_stop_that_cannot_hand_a_file_back_says_so(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    answers: bool,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    reached = asyncio.Event()

    async def hang() -> None:
        reached.set()
        await asyncio.Event().wait()

    async def refuse(*_args: Any) -> bool:
        raise OperationalError("", {}, Exception())

    embeddings.before = hang
    if not answers:
        monkeypatch.setattr(VectorStoreJobRepository, "release", refuse)
    worker = _worker(client, fake_db)

    async def run() -> None:
        running = asyncio.create_task(
            VectorStoreIngestion.run_workers(lambda: worker, concurrency=1, poll_interval=0.001)
        )
        async with asyncio.timeout(30):
            await reached.wait()
        running.cancel()
        with pytest.raises(asyncio.CancelledError if answers else _ingestion.FilesNotHandedBackError):
            await running

    portal = client.portal
    assert portal is not None
    try:
        portal.call(run)
    finally:
        embeddings.before = None

    test_db.expire_all()
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert (job.status, job.uncounted_attempts) == (("queued", 1) if answers else ("running", 0))


@pytest.mark.parametrize("meanwhile", ["removed", "taken-over"])
def test_a_claim_lost_part_way_through_a_split_batch_embeds_no_further_part(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    meanwhile: str,
) -> None:
    """A batch the model refuses as too long goes out in parts, each a call of its own that is billed. The call
    already sent when the claim is lost finishes; no other is sent, nor admitted: none counts against the key's
    rate limit or reserves any budget."""
    file_id = _attach(client, api_key_header, ready)
    embeddings.max_chars = 200
    admitted: dict[str, int] = {"check_rate_limit": 0, "reserve_budget": 0}
    admitted_by_then: dict[str, int] = {}

    def counting(step: str) -> Callable[..., Awaitable[Any]]:
        real = getattr(_passthrough, step)

        async def counted(*args: Any, **kwargs: Any) -> Any:
            admitted[step] += 1
            return await real(*args, **kwargs)

        return counted

    for step in admitted:
        monkeypatch.setattr(_passthrough, step, counting(step))
    removals: list[int] = []
    refused_by_then: list[int] = []

    async def lose_the_claim() -> None:
        embeddings.before = None
        if meanwhile == "removed":
            removed = await asyncio.to_thread(
                client.delete, f"{_STORES}/{ready}/files/{file_id}", headers=api_key_header
            )
            removals.append(removed.status_code)
        else:
            _take_over(test_db, file_id)
        refused_by_then.append(len(embeddings.refused))
        admitted_by_then.update(admitted)

    embeddings.before = lose_the_claim
    assert _run(client, _worker(client, fake_db)) is True

    if meanwhile == "removed":
        assert removals == [200]
    else:
        _assert_taken_over(test_db, file_id)
    assert len(embeddings.inputs) == 1
    assert refused_by_then == [len(embeddings.refused)] and embeddings.refused != []
    assert admitted == admitted_by_then
    assert min(admitted.values()) == len(embeddings.refused) + 1
    assert fake_db.state.upserts == 0


@pytest.mark.parametrize("meanwhile", ["removed", "taken-over", "check-fails"])
def test_a_claim_lost_while_an_embedding_call_is_admitted_sends_nothing(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    meanwhile: str,
) -> None:
    """Admission can wait on the budget, so the claim is checked once the call holds its reservation. One that is
    lost gives the reservation back, and no provider failure is recorded for a call that was never sent."""
    file_id = _attach(client, api_key_header, ready)
    passthrough = cast(Any, _passthrough)
    reserve, refund = passthrough.reserve_budget, passthrough.refund_reservation
    still_current = VectorStoreIngestion._still_current
    reserved: list[Any] = []
    refunded: list[Any] = []
    removals: list[int] = []

    async def lost_meanwhile(*args: Any, **kwargs: Any) -> Any:
        handle = await reserve(*args, **kwargs)
        reserved.append(handle)
        if meanwhile == "removed":
            removed = await asyncio.to_thread(
                client.delete, f"{_STORES}/{ready}/files/{file_id}", headers=api_key_header
            )
            removals.append(removed.status_code)
        elif meanwhile == "taken-over":
            await asyncio.to_thread(_take_over, test_db, file_id)
        return handle

    async def in_trouble(self: VectorStoreIngestion, claim: Any, target: Any) -> None:
        if reserved:
            raise TimeoutError
        await still_current(self, claim, target)

    async def noted(db: Any, handle: Any, *args: Any, **kwargs: Any) -> Any:
        refunded.append(handle)
        return await refund(db, handle, *args, **kwargs)

    monkeypatch.setattr(_passthrough, "reserve_budget", lost_meanwhile)
    monkeypatch.setattr(_passthrough, "refund_reservation", noted)
    if meanwhile == "check-fails":
        monkeypatch.setattr(VectorStoreIngestion, "_still_current", in_trouble)
    assert _run(client, _worker(client, fake_db)) is True

    assert embeddings.inputs == []
    assert len(reserved) == 1 and refunded == reserved
    assert test_db.execute(select(UsageLog)).first() is None
    if meanwhile == "removed":
        assert removals == [200]
    elif meanwhile == "taken-over":
        _assert_taken_over(test_db, file_id)
    else:
        test_db.expire_all()
        job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
        assert (job.status, job.last_error) == ("queued", "The file could not be ingested.")


def test_a_claim_lost_during_extraction_leaves_the_stores_collection_alone(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reading and extracting a file can take minutes, so the claim is checked again before its collection is
    given the indexes it lacks."""
    _attach(client, api_key_header, ready)
    assert _run(client, _worker(client, fake_db)) is True
    collection = f"otari_{ready}_v1"
    fake_db.state.indexes[collection].clear()
    embeddings.inputs.clear()
    file_id = _attach(client, api_key_header, ready, name="second.txt")
    extract = VectorStoreIngestion._extract

    async def taken_over_meanwhile(self: VectorStoreIngestion, *args: Any) -> Any:
        extracted = await extract(self, *args)
        _take_over(test_db, file_id)
        return extracted

    monkeypatch.setattr(VectorStoreIngestion, "_extract", taken_over_meanwhile)
    assert _run(client, _worker(client, fake_db)) is True

    _assert_taken_over(test_db, file_id)
    assert fake_db.state.indexes[collection] == set()
    assert embeddings.inputs == []


@pytest.mark.parametrize("limit", ["values", "records"])
def test_a_removal_during_one_portion_of_a_write_stops_the_next(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    monkeypatch: pytest.MonkeyPatch,
    limit: str,
) -> None:
    """A batch goes out in portions, one request each, and the claim is checked before every one: only the portion
    already on its way when the file was removed can land after it."""
    if limit == "values":
        monkeypatch.setattr(_ingestion, "_WRITE_VALUES", 2 * _DIMENSION)
    else:
        metadata = AnyVector.get_provider_metadata("qdrant").model_copy(update={"upsert_batch": 2})
        monkeypatch.setattr(AnyVector.get_provider_class("qdrant"), "METADATA", metadata)
    file_id = _attach(client, api_key_header, ready)
    removals: list[tuple[int, dict[str, Any]]] = []

    async def remove() -> None:
        fake_db.state.before_upsert = None
        removed = await asyncio.to_thread(client.delete, f"{_STORES}/{ready}/files/{file_id}", headers=api_key_header)
        removals.append((removed.status_code, _points(fake_db, ready)))

    fake_db.state.before_upsert = remove
    assert _run(client, _worker(client, fake_db)) is True
    assert removals == [(200, {})]

    assert len(embeddings.embedded) > 2
    assert fake_db.state.upsert_sizes == [2]


@pytest.mark.parametrize("check", ["slow", "fails"])
def test_a_claim_check_in_trouble_is_not_a_write_in_doubt(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    check: str,
) -> None:
    """The check before each write runs on Otari's database. Time it takes is not the vector database's, and when it
    fails nothing was sent, so the next attempt carries on in the same generation."""
    file_id = _attach(client, api_key_header, ready)
    test_db.expire_all()
    generation = test_db.execute(select(VectorStoreJob.generation)).scalar_one()
    if check == "slow":
        monkeypatch.setattr(_ingestion, "OPERATION_SECONDS", 0.5)
    still_current = VectorStoreIngestion._still_current

    async def in_trouble(self: VectorStoreIngestion, claim: Any, target: Any) -> None:
        if fake_db.state.creates:
            if check == "fails":
                raise TimeoutError
            await asyncio.sleep(0.8)
        await still_current(self, claim, target)

    monkeypatch.setattr(VectorStoreIngestion, "_still_current", in_trouble)
    gateway_logger.addHandler(caplog.handler)
    try:
        assert _run(client, _worker(client, fake_db)) is True
    finally:
        gateway_logger.removeHandler(caplog.handler)

    assert "Vector database" not in caplog.text
    if check == "slow":
        assert _file(client, api_key_header, ready, file_id)["status"] == "completed"
        return
    test_db.expire_all()
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    assert (job.status, job.generation) == ("queued", generation)
    assert fake_db.state.upserts == 0


def test_a_write_refused_before_it_is_sent_is_not_in_flight(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    """any-vector raises ``ValueError`` before it sends anything, so the cleanup settles what the file wrote: no
    chunk stays on record as one that may still land."""
    file_id = _attach(client, api_key_header, ready)

    def refuse_the_second() -> None:
        if fake_db.state.upserts == 2:
            raise ValueError("refused settings")

    fake_db.state.before_upsert = refuse_the_second
    assert _run(client, _worker(client, fake_db, vector_store_ingestion_embedding_batch=1)) is True

    failed = _failed_row(test_db, ready, file_id)
    assert failed.last_error_message == "The vector database refused the chunks."
    assert fake_db.state.upserts == 2
    assert _points(fake_db, ready) == {}
    assert test_db.execute(select(VectorStoreChunk)).scalars().all() == []


def test_a_resume_deletes_nothing_and_keeps_what_was_paid_for(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A key refused half way through a batch leaves that batch past the checkpoint. The resume writes it again
    under the same ids: a delete of them could land late, on top of the new write."""
    monkeypatch.setattr(_ingestion, "_WRITE_VALUES", _DIMENSION)
    file_id = _attach(client, api_key_header, ready)
    worker = _worker(client, fake_db, vector_store_ingestion_embedding_batch=2)

    def refuse_half_way_through_the_second_batch() -> None:
        if fake_db.state.upserts == 4:
            raise AuthenticationError("fake", 401)

    fake_db.state.before_upsert = refuse_half_way_through_the_second_batch
    assert _run(client, worker) is True
    fake_db.state.before_upsert = None
    job = _published(test_db, file_id)[1]
    generation = job.generation
    assert (job.checkpoint or {}).get("next_ordinal") == 2
    first_batch = embeddings.inputs[0]

    resumed = client.post(f"{_STORES}/{ready}/files", json={"file_id": file_id}, headers=api_key_header)
    assert resumed.status_code == 200, resumed.text
    assert _run(client, worker) is True

    assert _assert_published_exactly(fake_db, test_db, ready, file_id) == generation
    assert fake_db.state.deleted_by_id == [] and fake_db.state.filtered_deletes == []
    assert embeddings.inputs.count(first_batch) == 1


def test_vectors_wider_than_the_database_holds_pin_nothing(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    test_db: Session,
) -> None:
    """A store with no dimension takes it from its first file. Pinned to a model whose vectors the database cannot
    hold, it could never ingest one."""
    _connect(client, master_key_header, workspace_id, None)
    store_id = _store(client, api_key_header)
    file_id = _attach(client, api_key_header, store_id, content=b"One short chunk.")
    embeddings.dimension = 65_537

    assert _run(client, _worker(client, fake_db)) is True

    failed = _failed_row(test_db, store_id, file_id)
    assert failed.last_error_message is not None
    assert "65537 dimensions" in failed.last_error_message and "65536" in failed.last_error_message
    store = test_db.get(VectorStore, store_id)
    assert store is not None
    assert (store.embedding_target, store.collection_created) == (None, False)
    assert fake_db.state.creates == 0

    # Once its name reaches a model that fits, the store works.
    embeddings.dimension = _DIMENSION
    second = _attach(client, api_key_header, store_id, name="second.txt")
    assert _run(client, _worker(client, fake_db)) is True
    assert _file(client, api_key_header, store_id, second)["status"] == "completed"


# Who reaches a store, as ingestion sees it. The rule itself is tested in ``test_vector_stores_visibility``.


def _key_of(client: TestClient, headers: dict[str, str], user_id: str) -> dict[str, str]:
    body = {"key_name": f"{user_id}'s", "user_id": user_id, "scopes": ALL_KEY_SCOPES}
    created = client.post(f"{API_ROOT}/keys", json=body, headers=headers)
    assert created.status_code == 200, created.text
    return {API_KEY_HEADER: f"Bearer {created.json()['key']}"}


def _share(client: TestClient, headers: dict[str, str], store_id: str, visibility: str = "workspace") -> int:
    return client.post(f"{_STORES}/{store_id}", json={"visibility": visibility}, headers=headers).status_code


def _job(test_db: Session, file_id: str) -> VectorStoreJob:
    test_db.expire_all()
    return test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()


def test_a_private_stores_ingestion_is_out_of_a_colleagues_reach_at_every_stage(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    """Waiting, running, failed with its chunks kept, resumed and completed: each route answers 404 to a colleague,
    in the same words as for a store that does not exist, and leaves the file's job as it was."""
    colleague = _key_of(client, master_key_header, "bob")
    uploaded = client.post(
        f"{API_ROOT}/files", headers=colleague, files={"file": ("b.txt", b"mine", "text/plain")}
    ).json()["id"]
    file_id = _attach(client, api_key_header, ready)
    stages: list[str] = []

    def out_of_reach(stage: str) -> None:
        before = _job(test_db, file_id)
        as_it_was = (before.status, before.attempts, before.api_key_id, before.user_id)
        for method, path, body in (
            ("POST", "", {"file_id": uploaded}),
            ("POST", "", {"file_id": file_id}),
            ("GET", "", None),
            ("GET", f"/{file_id}", None),
            ("POST", f"/{file_id}", {"attributes": {"k": "v"}}),
            ("DELETE", f"/{file_id}", None),
        ):
            answers = [
                client.request(method, f"{_STORES}/{store}/files{path}", json=body, headers=colleague)
                for store in (ready, "vs_nowhere")
            ]
            assert [a.status_code for a in answers] == [404, 404], (stage, method, path, answers[0].text)
            assert answers[0].json() == answers[1].json(), (stage, method, path)
        assert client.delete(f"{_STORES}/{ready}", headers=colleague).status_code == 404
        after = _job(test_db, file_id)
        assert (after.status, after.attempts, after.api_key_id, after.user_id) == as_it_was, stage
        row = test_db.get(VectorStoreFile, (ready, file_id))
        assert row is not None and row.removing_at is None and not row.attributes
        stages.append(f"{stage}:{after.status}")

    async def while_it_runs() -> None:
        embeddings.before = None
        await asyncio.to_thread(out_of_reach, "running")

    out_of_reach("waiting")
    embeddings.before = while_it_runs
    worker = _worker(client, fake_db, vector_store_ingestion_embedding_batch=1, vector_store_ingestion_max_attempts=1)
    real = Embeddings.__call__

    async def fail_after_the_first(self: Embeddings, **kwargs: Any) -> CreateEmbeddingResponse:
        if self.inputs:
            raise RateLimitError("slow down", provider_name="openai")
        return await real(self, **kwargs)

    with patch.object(Embeddings, "__call__", fail_after_the_first):
        assert _run(client, worker) is True
    assert "attach the file again" in _file(client, api_key_header, ready, file_id)["last_error"]["message"]
    out_of_reach("kept")

    again = client.post(f"{_STORES}/{ready}/files", json={"file_id": file_id}, headers=api_key_header)
    assert again.status_code == 200, again.text
    out_of_reach("resumed")
    assert _run(client, worker) is True
    assert _file(client, api_key_header, ready, file_id)["status"] == "completed"
    out_of_reach("completed")
    assert stages == [
        "waiting:queued",
        "running:running",
        "kept:failed",
        "resumed:queued",
        "completed:succeeded",
    ]


def test_a_store_cannot_turn_private_around_a_colleagues_queued_running_or_completed_file(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
) -> None:
    """So no job is ever left ingesting, and billing, for someone the store is closed to."""
    colleague = _key_of(client, master_key_header, "bob")
    assert _share(client, api_key_header, ready) == 200
    file_id = _attach(client, colleague, ready)
    switches = [_share(client, api_key_header, ready, "private")]

    async def switch_while_it_runs() -> None:
        embeddings.before = None
        switches.append(await asyncio.to_thread(_share, client, api_key_header, ready, "private"))

    embeddings.before = switch_while_it_runs
    worker = _worker(client, fake_db)
    assert _run(client, worker) is True
    assert _file(client, colleague, ready, file_id)["status"] == "completed"

    switches.append(_share(client, api_key_header, ready, "private"))
    assert switches == [409, 409, 409]

    # Removed, the file is gone from the store at once, whatever its chunks still wait for.
    fake_db.state.unreachable = True
    assert client.delete(f"{_STORES}/{ready}/files/{file_id}", headers=colleague).status_code == 200
    assert _share(client, api_key_header, ready, "private") == 200
    assert client.get(f"{_STORES}/{ready}", headers=colleague).status_code == 404


@pytest.mark.parametrize("to", ["private", "workspace"])
def test_a_job_of_the_creators_own_file_runs_on_through_a_change_of_visibility(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    to: str,
) -> None:
    if to == "private":
        assert _share(client, api_key_header, ready) == 200
    file_id = _attach(client, api_key_header, ready)
    switched: list[int] = []

    async def switch() -> None:
        embeddings.before = None
        switched.append(await asyncio.to_thread(_share, client, api_key_header, ready, to))

    embeddings.before = switch
    assert _run(client, _worker(client, fake_db, vector_store_ingestion_embedding_batch=1)) is True

    assert switched == [200]
    assert _file(client, api_key_header, ready, file_id)["status"] == "completed"
    assert len(_points(fake_db, ready)) == len(embeddings.embedded)


def test_when_the_creator_is_deleted_their_queued_file_fails_unbilled_and_a_colleagues_goes_on(
    client: TestClient,
    master_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    alice, colleague = (_key_of(client, master_key_header, user) for user in ("alice", "bob"))
    private, shared = _store(client, alice), _store(client, alice)
    assert _share(client, alice, shared) == 200
    hers = _attach(client, alice, private)
    theirs = _attach(client, colleague, shared)
    # What deleting an account does to its billing user, once its files have moved off it.
    test_db.execute(delete(_user_table()).where(_user_table().c.user_id == "alice"))
    test_db.commit()

    worker = _worker(client, fake_db)
    assert [_run(client, worker), _run(client, worker)] == [True, True]

    failed = _failed_row(test_db, private, hers)
    assert "deleted" in (failed.last_error_message or "")
    assert _points(fake_db, private) == {}
    assert _file(client, colleague, shared, theirs)["status"] == "completed"
    assert set(test_db.execute(select(UsageLog.user_id)).scalars()) == {"bob"}
    for store_id, visibility in ((private, "private"), (shared, "workspace")):
        store = test_db.get(VectorStore, store_id)
        assert store is not None and (store.visibility, store.created_by) == (visibility, None)
    assert client.get(f"{_STORES}/{private}/files", headers=colleague).status_code == 404


def test_a_managers_delete_of_a_private_store_stops_its_running_job(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    """Serialized with the worker as a key's delete is, and answered before the database is reached."""
    _attach(client, api_key_header, ready)
    url = f"{API_ROOT}/workspaces/{workspace_id}/vector-stores/{ready}"
    answers: list[int] = []

    def delete_store() -> None:
        fake_db.state.unreachable = True
        answers.append(client.delete(url, headers=master_key_header).status_code)
        fake_db.state.unreachable = False

    async def delete_meanwhile() -> None:
        if len(embeddings.inputs) == 2:
            await asyncio.to_thread(delete_store)

    embeddings.before = delete_meanwhile
    worker = _worker(client, fake_db, vector_store_ingestion_embedding_batch=1)
    assert _run(client, worker) is True

    assert answers == [200]
    assert len(embeddings.inputs) == 2
    assert fake_db.state.upserts == 1
    test_db.expire_all()
    assert test_db.get(VectorStore, ready) is None
    left = test_db.execute(select(VectorStoreLeftover)).scalar_one()
    assert (left.vector_store_id, left.collection_names) == (ready, [f"otari_{ready}_v1"])
    run_removals(client, fake_db)
    assert f"otari_{ready}_v1" not in fake_db.state.collections


# A store with a second index: what is written to one is never cleaned up in the other.


def _name_in(test_db: Session, store_id: str, version: int) -> str:
    """The store's collection in this index, with whatever its present one's name has after the version."""
    present = test_db.execute(select(VectorStore.collection_name).where(VectorStore.id == store_id)).scalar_one()
    return re.sub(r"_v\d+", f"_v{version}", present)


def _record_run(test_db: Session, store_id: str, version: int) -> None:
    """Every index after the first has the run that built it, which names its collection."""
    named = select(VectorStoreReindex.id).where(
        VectorStoreReindex.vector_store_id == store_id, VectorStoreReindex.to_index_version == version
    )
    if version == 1 or test_db.execute(named).first() is not None:
        return
    store = test_db.get(VectorStore, store_id)
    assert store is not None
    test_db.add(
        VectorStoreReindex(
            vector_store_id=store_id,
            workspace_id=store.workspace_id,
            status="completed",
            from_index_version=1,
            from_collection=_name_in(test_db, store_id, 1),
            from_embedding_model=store.embedding_model,
            to_index_version=version,
            to_collection=_name_in(test_db, store_id, version),
            to_embedding_model=store.embedding_model,
            old_index_removed_at=datetime.now(UTC),
        )
    )
    test_db.commit()


def _rename_collection(test_db: Session, databases: FakeDatabases, store_id: str) -> None:
    """As a key change before the store's first collection leaves it."""
    old = f"otari_{store_id}_v1"
    databases.state.collections[f"{old}_1a2b3c4d"] = databases.state.collections.pop(old)
    databases.state.dimensions[f"{old}_1a2b3c4d"] = databases.state.dimensions.pop(old)
    test_db.execute(update(VectorStore).values(collection_name=f"{old}_1a2b3c4d"))
    test_db.commit()


def _other_index(
    test_db: Session, databases: FakeDatabases, store_id: str, file_id: str, *, version: int, points: int = 2
) -> uuid.UUID:
    """Chunks of the file in another of the store's indexes, recorded as ingestion records them."""
    _record_run(test_db, store_id, version)
    generation = uuid.uuid4()
    name = _name_in(test_db, store_id, version)
    collection = databases.state.collections.setdefault(name, {})
    databases.state.dimensions.setdefault(name, _DIMENSION)
    for ordinal in range(points):
        point_id = VectorStoreIngestion.chunk_id(store_id, file_id, generation, version, ordinal)
        collection[point_id] = Point(
            id=point_id,
            vector=_vector_of(point_id),
            text="other index",
            metadata={"file_id": file_id, "ingestion_id": str(generation), "chunk_index": ordinal},
        )
        test_db.add(
            VectorStoreChunk(
                vector_store_id=store_id,
                file_id=file_id,
                index_version=version,
                chunk_id=point_id,
                ordinal=ordinal,
                generation=generation,
            )
        )
    test_db.commit()
    return generation


def _move_store(test_db: Session, databases: FakeDatabases, store_id: str, version: int) -> None:
    """Make another index the store's current one, as a finished re-index would."""
    _record_run(test_db, store_id, version)
    name = _name_in(test_db, store_id, version)
    databases.state.collections.setdefault(name, {})
    databases.state.dimensions.setdefault(name, _DIMENSION)
    test_db.execute(
        update(VectorStore)
        .where(VectorStore.id == store_id)
        .values(index_version=version, collection_name=name, collection_created=True)
    )
    test_db.commit()


def _publications(test_db: Session, file_id: str) -> list[tuple[int, uuid.UUID, int, int]]:
    test_db.expire_all()
    rows = test_db.execute(
        select(VectorStoreFilePublication)
        .where(VectorStoreFilePublication.file_id == file_id)
        .order_by(VectorStoreFilePublication.index_version)
    ).scalars()
    return [(row.index_version, row.generation, row.chunk_count, row.usage_bytes) for row in rows]


def test_a_completed_file_is_recorded_for_the_index_it_was_written_to(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    assert _publications(test_db, file_id) == []
    # Whatever this index was recorded as serving before is replaced.
    test_db.add(
        VectorStoreFilePublication(
            vector_store_id=ready,
            file_id=file_id,
            index_version=1,
            generation=uuid.uuid4(),
            chunk_count=9,
            usage_bytes=9,
        )
    )
    test_db.commit()
    assert _run(client, _worker(client, fake_db)) is True

    row = test_db.get(VectorStoreFile, (ready, file_id))
    assert row is not None and row.published_generation is not None
    assert _publications(test_db, file_id) == [(1, row.published_generation, row.chunk_count, row.usage_bytes)]

    assert client.delete(f"{_STORES}/{ready}/files/{file_id}", headers=api_key_header).status_code == 200
    assert _publications(test_db, file_id) == []


@pytest.mark.parametrize("by_filter", [True, False])
def test_completing_a_file_leaves_its_chunks_in_the_stores_other_index_alone(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    by_filter: bool,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    other = _other_index(test_db, fake_db, ready, file_id, version=2)
    test_db.add(
        VectorStoreFilePublication(
            vector_store_id=ready, file_id=file_id, index_version=2, generation=other, chunk_count=2, usage_bytes=20
        )
    )
    test_db.commit()
    superseded = _other_index(test_db, fake_db, ready, file_id, version=1)
    if not by_filter:
        fake_db.state.capabilities -= {Capability.DELETE_BY_FILTER}
    # Read from the server, not from what the connection recorded when it was tested.
    test_db.execute(sql("UPDATE vector_database_connections SET capabilities = NULL"))
    test_db.commit()

    assert _run(client, _worker(client, fake_db)) is True

    assert len(fake_db.state.collections[f"otari_{ready}_v2"]) == 2
    kept = {point.metadata["ingestion_id"] for point in _points(fake_db, ready).values()}
    assert str(superseded) not in kept and len(kept) == 1
    assert [version for version, *_ in _publications(test_db, file_id)] == [1, 2]


@pytest.mark.parametrize("renamed", [False, True])
@pytest.mark.parametrize("by_filter", [True, False])
def test_a_failed_files_chunks_are_deleted_from_each_index_that_holds_them(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    by_filter: bool,
    renamed: bool,
) -> None:
    """A file part way into one index when the store moved to the next, where it then fails for good."""
    if renamed:
        _rename_collection(test_db, fake_db, ready)
    file_id = _attach(client, api_key_header, ready)
    _other_index(test_db, fake_db, ready, file_id, version=1)
    # Another index serves this one, so it stands.
    served = _other_index(test_db, fake_db, ready, file_id, version=3)
    test_db.add(
        VectorStoreFilePublication(
            vector_store_id=ready, file_id=file_id, index_version=3, generation=served, chunk_count=2, usage_bytes=20
        )
    )
    _move_store(test_db, fake_db, ready, 2)
    if not by_filter:
        fake_db.state.capabilities -= {Capability.DELETE_BY_FILTER}
    test_db.execute(sql("UPDATE vector_database_connections SET capabilities = NULL"))
    test_db.commit()
    embeddings.error = ProviderError("refused", provider_name="openai", status_code=400)

    assert _run(client, _worker(client, fake_db)) is True

    assert _file(client, api_key_header, ready, file_id)["status"] == "failed"
    test_db.expire_all()
    held = {version: len(fake_db.state.collections[_name_in(test_db, ready, version)]) for version in (1, 2, 3)}
    assert held == {1: 0, 2: 0, 3: 2}
    assert len(fake_db.state.collections) == 3


def test_a_worker_that_loses_its_claim_while_failing_leaves_the_files_next_attachment_alone(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    drop_checkpoint = VectorStoreIngestion._drop_checkpoint
    later: list[uuid.UUID] = []

    def attach_again() -> None:
        assert client.delete(f"{_STORES}/{ready}/files/{file_id}", headers=api_key_header).status_code == 200
        again = client.post(f"{_STORES}/{ready}/files", json={"file_id": file_id}, headers=api_key_header)
        assert again.status_code == 200, again.text
        later.append(_other_index(test_db, fake_db, ready, file_id, version=1))

    async def then_attach_again(self: VectorStoreIngestion, claim: Any) -> uuid.UUID:
        dropped = await drop_checkpoint(self, claim)
        await asyncio.to_thread(attach_again)
        return dropped

    monkeypatch.setattr(VectorStoreIngestion, "_drop_checkpoint", then_attach_again)
    embeddings.error = ProviderError("refused", provider_name="openai", status_code=400)
    assert _run(client, _worker(client, fake_db)) is True

    assert {point.metadata["ingestion_id"] for point in _points(fake_db, ready).values()} == {str(later[0])}


@pytest.mark.parametrize("old_index_gone", [False, True])
def test_kept_chunks_are_swept_from_the_index_they_were_written_to(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
    old_index_gone: bool,
) -> None:
    file_id = _attach(client, api_key_header, ready)
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 0.0}, headers=master_key_header)
    budget_id = budget.json()["budget_id"]

    def refuse_from_now_on() -> None:
        test_db.execute(update(_user_table()).where(_user_table().c.user_id == "default").values(budget_id=budget_id))
        test_db.commit()

    embeddings.before = refuse_from_now_on
    clock = Clock()
    worker = _worker(client, fake_db, clock=clock, vector_store_ingestion_embedding_batch=1)
    assert _run(client, worker) is True
    assert len(_points(fake_db, ready)) == 1
    _move_store(test_db, fake_db, ready, 2)
    _other_index(test_db, fake_db, ready, file_id, version=2)
    if old_index_gone:
        del fake_db.state.collections[f"otari_{ready}_v1"]

    clock.now += timedelta(days=8)
    assert _sweep(client, worker) is True

    assert _points(fake_db, ready) == {}
    assert fake_db.state.collections[f"otari_{ready}_v2"] == {}
    test_db.expire_all()
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    # A collection missing under a store that remains is not proof its chunks are gone, so the sweep comes back.
    assert (job.kept_until is None) is not old_index_gone


def test_a_database_that_stops_answering_after_a_missing_index_holds_back_the_other_kept_files(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    ready: str,
    test_db: Session,
) -> None:
    clock = Clock()
    first, _worker_of_first, lift = _kept_after_a_budget_refusal(
        client, master_key_header, api_key_header, fake_db, embeddings, ready, test_db, clock
    )
    lift()
    other = _store(client, api_key_header)
    second, _worker_of_second, _lift = _kept_after_a_budget_refusal(
        client, master_key_header, api_key_header, fake_db, embeddings, other, test_db, clock
    )
    for store_id, file_id in ((ready, first), (other, second)):
        _move_store(test_db, fake_db, store_id, 2)
        _other_index(test_db, fake_db, store_id, file_id, version=2)
        # Its chunks go first, by index version, and a missing collection is that index's own trouble.
        del fake_db.state.collections[f"otari_{store_id}_v1"]

    def unreachable() -> None:
        raise VectorDatabaseError("fake", None, "network")

    fake_db.state.before_delete = unreachable
    worker = _worker(client, fake_db, clock=clock)
    clock.now += timedelta(days=8)
    assert _sweep(client, worker) is True
    assert _sweep(client, worker) is False


@pytest.mark.parametrize(("dropping", "dropped"), [(1, True), (3, False)])
def test_a_forgotten_stores_collection_is_dropped_only_if_a_removal_names_that_one(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    embeddings: Embeddings,
    test_db: Session,
    dropping: int,
    dropped: bool,
) -> None:
    """A store that has dropped one of its indexes and is then forgotten was not deleted: its other collection
    stays, as forgetting promises."""
    _connect(client, master_key_header, workspace_id, None)
    store_id = _store(client, api_key_header)
    _attach(client, api_key_header, store_id)

    def forget_store() -> None:
        test_db.execute(delete(VectorStore).where(VectorStore.id == store_id))
        test_db.add(
            VectorStoreLeftover(
                workspace_id=uuid.UUID(workspace_id),
                vector_store_id=store_id,
                collection_names=[f"otari_{store_id}_v{dropping}"],
                generations=[],
            )
        )
        test_db.commit()

    fake_db.state.after_create = forget_store
    assert _run(client, _worker(client, fake_db)) is True

    assert (f"otari_{store_id}_v1" not in fake_db.state.collections) is dropped
