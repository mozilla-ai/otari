"""Searching a store on a workspace's own Qdrant, through the real opener and the real pinned transport.

Only the network is replaced: the client is the one the gateway builds, its
transport checks and pins the address as in production, and a Qdrant stand-in
answers the search calls behind it. A fake opener would hide a request the
pinned transport refuses, or a body any-vector's Qdrant provider sends wrong.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import httpx
import pytest
from any_llm.types.completion import CreateEmbeddingResponse, Embedding, Usage
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from any_vector.providers.qdrant import point_id
from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.core.config import API_ROOT
from gateway.models.api_keys import APIKey
from gateway.models.files import FileObject
from gateway.models.vector_stores import VectorStore, VectorStoreFile, VectorStoreJob
from gateway.services.secret_box import generate_secret_key
from gateway.services.vector_stores import _database
from gateway.services.vector_stores._database import OwnedDatabaseTransport

_STORES = f"{API_ROOT}/vector_stores"
_MODEL = "openai:text-embedding-3-small"
_CHUNKING = {"type": "static", "static": {"max_chunk_size_tokens": 400, "chunk_overlap_tokens": 60}}


class _Qdrant:
    """Answers the calls any-vector's Qdrant provider makes to learn the server's version and to query points."""

    def __init__(self) -> None:
        self.calls: list[httpx.Request] = []
        self.points: list[dict[str, Any]] = []
        self.missing = False
        self.schema: dict[str, Any] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        path = request.url.path
        if path == "/":
            return httpx.Response(200, json={"version": "1.20.3"})
        if path == "/collections":
            return httpx.Response(200, json={"result": {"collections": []}})
        if path.endswith("/index") and request.method == "PUT":
            self.schema[json.loads(request.content)["field_name"]] = {"data_type": "keyword"}
            return httpx.Response(200, json={"result": {"operation_id": 1, "status": "completed"}, "status": "ok"})
        if path.startswith("/collections/") and request.method == "GET":
            config = {"params": {"vectors": {"size": 4, "distance": "Cosine"}}}
            info = {"config": config, "payload_schema": self.schema, "points_count": len(self.points)}
            return httpx.Response(200, json={"result": info, "status": "ok"})
        if path.endswith("/points/query") and request.method == "POST":
            if self.missing:
                # Qdrant's own answer for a collection it does not have.
                collection = path.split("/")[2]
                return httpx.Response(
                    404, json={"status": {"error": f"Not found: Collection `{collection}` doesn't exist!"}, "time": 0.0}
                )
            return httpx.Response(200, json={"result": {"points": self.points}})
        return httpx.Response(400, json={"status": {"error": f"unexpected {request.method} {path}"}})

    def queries(self) -> list[dict[str, Any]]:
        return [json.loads(call.content) for call in self.calls if call.url.path.endswith("/points/query")]


@pytest.fixture
def qdrant(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Qdrant:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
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
    return server


@pytest.fixture
def embeddings() -> Iterator[list[str]]:
    seen: list[str] = []

    async def embed(**kwargs: Any) -> CreateEmbeddingResponse:
        seen.extend(kwargs["inputs"])
        return CreateEmbeddingResponse(
            data=[Embedding(embedding=[0.5, 0.5, 0.5, 0.5], index=0, object="embedding")],
            model="text-embedding-3-small",
            object="list",
            usage=Usage(prompt_tokens=3, total_tokens=3),
        )

    with patch("gateway.api.routes.embeddings.aembedding", new=embed):
        yield seen


def _point(text: str, score: float, file_id: str, generation: uuid.UUID, team: str) -> dict[str, Any]:
    written_id = f"{file_id}/{generation}/0"
    return {
        "id": point_id(written_id),
        "score": score,
        "payload": {
            "_id": written_id,
            "text": text,
            "metadata": {"file_id": file_id, "ingestion_id": str(generation), "filename": "guide.md", "team": team},
        },
    }


def _store_with_files(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    test_db: Session,
) -> tuple[str, str, uuid.UUID, uuid.UUID]:
    key = test_db.get(APIKey, api_key_obj["id"])
    assert key is not None and key.workspace_id is not None
    connected = client.put(
        f"{API_ROOT}/workspaces/{key.workspace_id}/vector-database",
        json={
            "provider": "qdrant",
            "api_base": "https://1.1.1.1:6333",
            "api_key": "qdrant-fake-secret-1234",
            "default_embedding_model": _MODEL,
        },
        headers=master_key_header,
    )
    assert connected.status_code == 200, connected.text
    # No dimension, so creating the store sends nothing; its collection is then marked as ingestion leaves it.
    store_id: str = client.post(_STORES, json={}, headers=api_key_header).json()["id"]
    store = test_db.get(VectorStore, store_id)
    assert store is not None
    store.collection_created = True
    store.embedding_dimension = 4
    store.embedding_target = _MODEL
    good, failed = uuid.uuid4(), uuid.uuid4()
    for file_id, status in (("file-good", "completed"), ("file-failed", "failed")):
        assert key.user_id is not None
        test_db.add(
            FileObject(
                id=file_id,
                user_id=key.user_id,
                workspace_id=key.workspace_id,
                filename="guide.md",
                mime_type="text/markdown",
                bytes=10,
                storage_ref=f"ref-{file_id}",
            )
        )
        test_db.flush()
        test_db.add(
            VectorStoreFile(
                vector_store_id=store_id,
                file_id=file_id,
                status=status,
                published_generation=good if status == "completed" else None,
                attributes={"team": "docs"},
                chunking_strategy={
                    "type": "static",
                    "static": {"max_chunk_size_tokens": 400, "chunk_overlap_tokens": 60},
                },
            )
        )
    test_db.flush()
    test_db.add(VectorStoreJob(generation=good, vector_store_id=store_id, file_id="file-good", status="succeeded"))
    test_db.add(VectorStoreJob(generation=failed, vector_store_id=store_id, file_id="file-failed", status="failed"))
    test_db.commit()
    return store_id, store.collection_name, good, failed


def test_search_reaches_a_tenant_qdrant_through_the_pinned_client(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    qdrant: _Qdrant,
    embeddings: list[str],
    test_db: Session,
) -> None:
    store_id, collection, good, failed = _store_with_files(
        client, master_key_header, api_key_header, api_key_obj, test_db
    )
    qdrant.points = [
        _point("kept from a failed ingestion", 0.9, "file-failed", failed, "docs"),
        _point("the answer", 0.5, "file-good", good, "docs"),
    ]

    response = client.post(
        f"{_STORES}/{store_id}/search",
        json={"query": "where is the answer", "filters": {"type": "eq", "key": "team", "value": "docs"}},
        headers=api_key_header,
    )

    assert response.status_code == 200, response.text
    page = response.json()
    assert page["search_mode"] == "hybrid"
    assert [(r["file_id"], r["filename"], r["content"][0]["text"]) for r in page["data"]] == [
        ("file-good", "guide.md", "the answer")
    ]
    assert embeddings == ["where is the answer"]

    # Every call went to the tenant's address with its key, through the pinned transport.
    assert {call.url.host for call in qdrant.calls} == {"1.1.1.1"}
    assert all(call.headers["api-key"] == "qdrant-fake-secret-1234" for call in qdrant.calls)
    (query, *_more) = qdrant.queries()
    assert qdrant.calls[-1].url.path == f"/collections/{collection}/points/query"
    assert query["query"] == {"fusion": "rrf"}
    assert query["limit"] == 20
    asked = {
        "must": [
            {"key": "metadata.ingestion_id", "match": {"any": [str(good)]}},
            {"key": "metadata.team", "match": {"value": "docs"}},
        ]
    }
    assert query["filter"] == asked
    assert [entry["filter"] for entry in query["prefetch"]] == [asked, asked]
    # Both keys it filters on are indexed first, since a collection in strict mode refuses the filter otherwise.
    assert set(qdrant.schema) == {"metadata.ingestion_id", "metadata.team"}
    assert query["prefetch"][1]["query"] == {"text": "where is the answer"}


def test_a_collection_qdrant_does_not_have_is_a_billed_502(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    qdrant: _Qdrant,
    embeddings: list[str],
    test_db: Session,
) -> None:
    store_id, _collection, _good, _failed = _store_with_files(
        client, master_key_header, api_key_header, api_key_obj, test_db
    )
    qdrant.missing = True

    response = client.post(f"{_STORES}/{store_id}/search", json={"query": "anything"}, headers=api_key_header)

    assert response.status_code == 502, response.text
    assert "collection was not found" in response.json()["detail"]
    # Qdrant said so only once asked to search, after the query was embedded.
    assert embeddings == ["anything"]
