"""The vector store routes against a real Qdrant, opt-in.

Skipped unless ``ANY_VECTOR_QDRANT_URL`` names a server, the variable
any-vector's own live tests read:

    docker run -d -p 6333:6333 qdrant/qdrant
    ANY_VECTOR_QDRANT_URL=http://localhost:6333 pytest tests/integration/test_vector_stores_qdrant.py

The server is reached as the operator's database, which is what lets a private
address such as localhost through.
"""

import hashlib
import os
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest
from any_llm.types.completion import CreateEmbeddingResponse, Embedding, Usage
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from any_vector import AnyVector, Hit, NotFoundError, Record, and_, eq, in_
from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.api.deps import build_vector_store_ingestion
from gateway.api.routes._vector_store_ingestion import GatewayEmbedder
from gateway.core.config import API_ROOT
from gateway.models.vector_stores import VectorStoreFile, VectorStoreJob
from gateway.services.vector_stores import AnyVectorDatabases, VectorStoreIngestion

from ._vector_database_fake import run_removals_to_the_end

_URL = os.environ.get("ANY_VECTOR_QDRANT_URL")

pytestmark = pytest.mark.skipif(not _URL, reason="set ANY_VECTOR_QDRANT_URL to run against a live Qdrant")


_API_KEY = os.environ.get("ANY_VECTOR_QDRANT_API_KEY") or None


def _use_live_qdrant(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, dimension: int | None
) -> None:
    app = cast(Any, client.app)
    app.state.file_store = LocalDirFileStore(str(tmp_path))
    for name, value in {
        "vector_store_database_provider": "qdrant",
        "vector_store_database_url": _URL,
        "vector_store_database_api_key": _API_KEY,
        "vector_store_default_embedding_model": "openai:text-embedding-3-small",
        "vector_store_default_embedding_dimension": dimension,
    }.items():
        monkeypatch.setattr(app.state.config, name, value)


def _vector(text: str) -> list[float]:
    """A stand-in embedding: eight numbers drawn from the text's hash, so equal texts land on equal vectors."""
    digest = hashlib.sha256(text.encode()).digest()
    return [byte / 255 + 0.01 for byte in digest[:8]]


async def _embed(**kwargs: Any) -> CreateEmbeddingResponse:
    inputs = kwargs["inputs"]
    inputs = [inputs] if isinstance(inputs, str) else list(inputs)
    data = [Embedding(embedding=_vector(text), index=i, object="embedding") for i, text in enumerate(inputs)]
    return CreateEmbeddingResponse(
        data=data, model="text-embedding-3-small", object="list", usage=Usage(prompt_tokens=10, total_tokens=10)
    )


@pytest.mark.asyncio
async def test_a_store_creates_and_drops_its_collection_on_qdrant(
    client: TestClient, api_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = cast(Any, client.app)
    app.state.file_store = LocalDirFileStore(str(tmp_path))
    api_key = os.environ.get("ANY_VECTOR_QDRANT_API_KEY") or None
    for name, value in {
        "vector_store_database_provider": "qdrant",
        "vector_store_database_url": _URL,
        "vector_store_database_api_key": api_key,
        "vector_store_default_embedding_model": "openai:text-embedding-3-small",
        "vector_store_default_embedding_dimension": 8,
    }.items():
        monkeypatch.setattr(app.state.config, name, value)

    created = client.post(f"{API_ROOT}/vector_stores", json={"name": "live"}, headers=api_key_header)
    assert created.status_code == 200, created.text
    store_id = created.json()["id"]
    collection = f"otari_{store_id}_v1"

    async with AnyVector.create("qdrant", api_base=_URL, api_key=api_key) as qdrant:
        try:
            assert (await qdrant.describe_collection(collection)).dimension == 8

            upload = client.post(
                f"{API_ROOT}/files", headers=api_key_header, files={"file": ("a.txt", b"hello", "text/plain")}
            )
            file_id = upload.json()["id"]
            attached = client.post(
                f"{API_ROOT}/vector_stores/{store_id}/files", json={"file_id": file_id}, headers=api_key_header
            )
            assert attached.status_code == 200, attached.text
            removed = client.delete(f"{API_ROOT}/vector_stores/{store_id}/files/{file_id}", headers=api_key_header)
            assert removed.status_code == 200, removed.text

            assert client.delete(f"{API_ROOT}/vector_stores/{store_id}", headers=api_key_header).status_code == 200
            # Deleting answers before the worker drops the collection.
            assert (await qdrant.describe_collection(collection)).dimension == 8
            run_removals_to_the_end(client, AnyVectorDatabases())
            with pytest.raises(NotFoundError):
                await qdrant.describe_collection(collection)
        finally:
            # A run that failed part way leaves nothing on the server for the next one.
            await qdrant.drop_collection(collection)


def test_an_attached_file_is_ingested_into_qdrant_and_found_by_search(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    test_db: Session,
) -> None:
    """The worker embeds a real small file, creates the collection from the first vector, and its chunks are found."""
    _use_live_qdrant(client, monkeypatch, tmp_path, None)
    text = " ".join(f"Line {n} of the harbor log notes the tide and {n} boats." for n in range(40))
    created = client.post(f"{API_ROOT}/vector_stores", json={"name": "live ingestion"}, headers=api_key_header)
    assert created.status_code == 200, created.text
    store_id = created.json()["id"]
    collection = f"otari_{store_id}_v1"
    portal = client.portal
    assert portal is not None
    passed = False
    try:
        _ingest_and_search(client, api_key_header, test_db, store_id, collection, text)
        passed = True
    finally:
        # Cleaned up however far the test got. The gateway forgets a collection it never recorded as created, so
        # the collection is also dropped directly; a cleanup error never hides the test's own failure.
        try:
            try:
                removed = client.delete(f"{API_ROOT}/vector_stores/{store_id}", headers=api_key_header)
            finally:
                portal.call(_drop, collection)
            assert removed.status_code == 200, removed.text
        except Exception:
            if passed:
                raise


async def _drop(collection: str) -> None:
    async with AnyVector.create("qdrant", api_base=_URL, api_key=_API_KEY) as qdrant:
        await qdrant.drop_collection(collection)


def _ingest_and_search(
    client: TestClient, api_key_header: dict[str, str], test_db: Session, store_id: str, collection: str, text: str
) -> None:
    upload = client.post(
        f"{API_ROOT}/files",
        headers=api_key_header,
        data={"purpose": "assistants"},
        files={"file": ("log.txt", text.encode(), "text/plain")},
    )
    assert upload.status_code == 200, upload.text
    file_id = upload.json()["id"]
    attached = client.post(
        f"{API_ROOT}/vector_stores/{store_id}/files",
        json={
            "file_id": file_id,
            "attributes": {"source": "harbor"},
            "chunking_strategy": {
                "type": "static",
                "static": {"max_chunk_size_tokens": 100, "chunk_overlap_tokens": 20},
            },
        },
        headers=api_key_header,
    )
    assert attached.status_code == 200, attached.text

    app = cast(Any, client.app)
    worker = build_vector_store_ingestion(app, app.state.config, GatewayEmbedder(app, app.state.config))
    portal = client.portal
    assert portal is not None
    with patch("gateway.api.routes.embeddings.aembedding", new=_embed):
        assert portal.call(worker.run_once) is True

    ingested = client.get(f"{API_ROOT}/vector_stores/{store_id}/files/{file_id}", headers=api_key_header).json()
    assert ingested["status"] == "completed", ingested
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    published = test_db.execute(
        select(VectorStoreFile.published_generation).where(VectorStoreFile.file_id == file_id)
    ).scalar_one()
    assert published == job.generation

    async def _search() -> tuple[int, Record, list[Hit]]:
        async with AnyVector.create("qdrant", api_base=_URL, api_key=_API_KEY) as qdrant:
            # Searched as the contract says: only points of a completed file's published generation are live.
            live = and_(eq("file_id", file_id), in_("ingestion_id", [str(published)]))
            count = await qdrant.count(collection, live)
            (first,) = await qdrant.fetch(
                collection, [VectorStoreIngestion.chunk_id(store_id, file_id, job.generation, 1, 0)]
            )
            hits = await qdrant.search(collection, _vector(first.text), limit=3, filter=live)
            return count, first, hits

    count, first, hits = portal.call(_search)
    assert count >= 3
    assert first.metadata["source"] == "harbor"
    assert first.metadata["ingestion_id"] == str(job.generation)
    assert hits[0].id == first.id
    assert hits[0].text == first.text

    async def _count_of_file() -> int:
        async with AnyVector.create("qdrant", api_base=_URL, api_key=_API_KEY) as qdrant:
            return await qdrant.count(collection, eq("file_id", file_id))

    removed = client.delete(f"{API_ROOT}/vector_stores/{store_id}/files/{file_id}", headers=api_key_header)
    assert removed.status_code == 200, removed.text
    assert portal.call(_count_of_file) == count
    run_removals_to_the_end(client, AnyVectorDatabases())
    assert portal.call(_count_of_file) == 0
