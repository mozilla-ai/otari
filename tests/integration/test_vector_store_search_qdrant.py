"""Vector store search against a real Qdrant, opt-in.

Skipped unless ``ANY_VECTOR_QDRANT_URL`` names a server (1.20 or later, for
hybrid search), the variable any-vector's own live tests read:

    docker run -d -p 127.0.0.1:6333:6333 qdrant/qdrant:v1.20.3
    ANY_VECTOR_QDRANT_URL=http://127.0.0.1:6333 pytest tests/integration/test_vector_store_search_qdrant.py

A small real file is attached, the ingestion worker writes its chunks, and the
search route finds a known sentence in them. The server is the operator's
database, which is what lets a private address such as localhost through.
"""

import hashlib
import math
import os
import re
import uuid
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch
from urllib.parse import urlsplit

import httpx
import pytest
from any_llm.types.completion import CreateEmbeddingResponse, Embedding, Usage
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from any_vector import AnyVector, Point
from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.api.deps import build_vector_store_ingestion
from gateway.api.routes._vector_store_ingestion import GatewayEmbedder
from gateway.core.config import API_ROOT
from gateway.models.vector_stores import VectorStoreFile, VectorStoreJob
from gateway.services.vector_stores import VectorStoreSearch, _search
from gateway.services.vector_stores._search import MAX_FETCH

_URL = os.environ.get("ANY_VECTOR_QDRANT_URL")
_API_KEY = os.environ.get("ANY_VECTOR_QDRANT_API_KEY") or None
if _URL and _API_KEY and urlsplit(_URL).scheme != "https" and urlsplit(_URL).hostname not in ("localhost", "127.0.0.1"):
    raise pytest.UsageError("ANY_VECTOR_QDRANT_API_KEY is only sent over https or to this machine")
_ATTRIBUTES = {"team": "facilities", "year": 2026, "floor": "second", "open": True, "rating": 4.5}

pytestmark = pytest.mark.skipif(not _URL, reason="set ANY_VECTOR_QDRANT_URL to run against a live Qdrant")

_DIMENSION = 64
_KNOWN = "The lighthouse keeper feeds the gulls at dawn."
_PARAGRAPHS = [
    "Quarterly invoices are sent on the first working day of each month.",
    "Expense reports need a receipt for anything above fifty euros.",
    _KNOWN,
    "Badges are renewed at the front desk every second year.",
    "The cafeteria closes early on Fridays during the summer.",
]


def _vector(text: str) -> list[float]:
    """A stand-in embedding: counts of words hashed into buckets, so texts sharing words point the same way."""
    counts = [0.0] * _DIMENSION
    for word in re.findall(r"[a-z]+", text.lower()):
        counts[hashlib.sha256(word.encode()).digest()[0] % _DIMENSION] += 1.0
    norm = math.sqrt(sum(c * c for c in counts)) or 1.0
    return [c / norm + 1e-6 for c in counts]


async def _embed(**kwargs: Any) -> CreateEmbeddingResponse:
    inputs = kwargs["inputs"]
    inputs = [inputs] if isinstance(inputs, str) else list(inputs)
    data = [Embedding(embedding=_vector(text), index=i, object="embedding") for i, text in enumerate(inputs)]
    return CreateEmbeddingResponse(
        data=data, model="text-embedding-3-small", object="list", usage=Usage(prompt_tokens=5, total_tokens=5)
    )


def _keep_failed_chunks(test_db: Session, portal: Any, store_id: str, count: int) -> None:
    """A failed file whose ingestion left ``count`` chunks in the collection, each matching the query closely."""
    file_id, generation = "file-failed-live", uuid.uuid4()
    test_db.add(
        VectorStoreFile(
            vector_store_id=store_id,
            file_id=file_id,
            status="failed",
            chunking_strategy={"type": "static", "static": {"max_chunk_size_tokens": 100, "chunk_overlap_tokens": 0}},
        )
    )
    test_db.flush()
    test_db.add(VectorStoreJob(generation=generation, vector_store_id=store_id, file_id=file_id, status="failed"))
    test_db.commit()
    texts = [f"Who feeds the gulls at the lighthouse, draft {n}?" for n in range(count)]
    points = [
        Point(
            id=f"{file_id}/{generation}/{n}",
            vector=_vector(text),
            text=text,
            metadata={"file_id": file_id, "ingestion_id": str(generation), "chunk_index": n},
        )
        for n, text in enumerate(texts)
    ]

    async def write() -> None:
        async with AnyVector.create("qdrant", api_base=_URL, api_key=_API_KEY) as qdrant:
            await qdrant.upsert(f"otari_{store_id}_v1", points)

    portal.call(write)


def test_an_ingested_file_is_found_by_the_search_route(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    test_db: Session,
) -> None:
    app = cast(Any, client.app)
    app.state.file_store = LocalDirFileStore(str(tmp_path))
    for name, value in {
        "vector_store_database_provider": "qdrant",
        "vector_store_database_url": _URL,
        "vector_store_database_api_key": _API_KEY,
        "vector_store_default_embedding_model": "openai:text-embedding-3-small",
        "vector_store_default_embedding_dimension": None,
    }.items():
        monkeypatch.setattr(app.state.config, name, value)

    created = client.post(f"{API_ROOT}/vector_stores", json={"name": "live search"}, headers=api_key_header)
    assert created.status_code == 200, created.text
    store_id = created.json()["id"]
    try:
        upload = client.post(
            f"{API_ROOT}/files",
            headers=api_key_header,
            data={"purpose": "assistants"},
            files={"file": ("handbook.txt", "\n\n".join(_PARAGRAPHS).encode(), "text/plain")},
        )
        assert upload.status_code == 200, upload.text
        file_id = upload.json()["id"]
        attached = client.post(
            f"{API_ROOT}/vector_stores/{store_id}/files",
            json={
                "file_id": file_id,
                "attributes": _ATTRIBUTES,
                "chunking_strategy": {
                    "type": "static",
                    "static": {"max_chunk_size_tokens": 100, "chunk_overlap_tokens": 0},
                },
            },
            headers=api_key_header,
        )
        assert attached.status_code == 200, attached.text

        worker = build_vector_store_ingestion(app, app.state.config, GatewayEmbedder(app, app.state.config))
        portal = client.portal
        assert portal is not None
        with patch("gateway.api.routes.embeddings.aembedding", new=_embed):
            assert portal.call(worker.run_once) is True
            ingested = client.get(f"{API_ROOT}/vector_stores/{store_id}/files/{file_id}", headers=api_key_header)
            assert ingested.json()["status"] == "completed", ingested.text

            def search(**body: Any) -> dict[str, Any]:
                response = client.post(
                    f"{API_ROOT}/vector_stores/{store_id}/search",
                    json={"query": "who feeds the gulls at the lighthouse", **body},
                    headers=api_key_header,
                )
                assert response.status_code == 200, response.text
                page: dict[str, Any] = response.json()
                return page

            for mode in ("hybrid", "vector"):
                page = search(search_mode=mode, max_num_results=3)
                assert page["search_mode"] == mode
                top = page["data"][0]
                assert _KNOWN in top["content"][0]["text"], page
                assert top["file_id"] == file_id
                assert top["filename"] == "handbook.txt"
                assert top["attributes"] == _ATTRIBUTES
                assert 0 < top["score"] <= 1

            # Filters on the attributes ingestion stored match the real payload, with the value's type kept.
            matching = search(
                filters={
                    "type": "and",
                    "filters": [
                        {"type": "eq", "key": "team", "value": "facilities"},
                        {"type": "in", "key": "year", "value": [2025, 2026]},
                    ],
                }
            )
            assert matching["data"]
            assert search(filters={"type": "eq", "key": "year", "value": "2026"})["data"] == []
            assert search(filters={"type": "eq", "key": "team", "value": "sales"})["data"] == []

            # In strict mode Qdrant refuses a filter on a key the collection does not index, and it indexes no
            # attribute, so these would fail were an attribute ever sent to it.
            strict = httpx.patch(
                f"{_URL}/collections/otari_{store_id}_v1",
                json={"strict_mode_config": {"enabled": True, "unindexed_filtering_retrieve": False}},
                headers={"api-key": _API_KEY} if _API_KEY else {},
            )
            assert strict.status_code == 200, strict.text
            for mode in ("hybrid", "vector"):
                for key in ("floor", "year", "open", "rating"):
                    found = search(search_mode=mode, filters={"type": "eq", "key": key, "value": _ATTRIBUTES[key]})
                    assert found["data"], (key, found)
                assert search(search_mode=mode, filters={"type": "eq", "key": "unknown", "value": 1})["data"] == []
            schema = httpx.get(
                f"{_URL}/collections/otari_{store_id}_v1", headers={"api-key": _API_KEY} if _API_KEY else {}
            ).json()["result"]["payload_schema"]
            assert not {"metadata.floor", "metadata.year", "metadata.open", "metadata.rating"} & set(schema), schema

            # A failed file's kept chunks outrank the good one on both sides of the fusion. Filtered on the live
            # generations the first round (2) finds the good one. Unfiltered, as for a store with too many to name,
            # the first rounds (2, then 8) find only the failed file's, and the last round (200) reaches it.
            _keep_failed_chunks(test_db, portal, store_id, 30)
            limits: list[int] = []
            ask = VectorStoreSearch._ask

            async def counted(*args: Any) -> Any:
                limits.append(args[6])
                return await ask(*args)

            monkeypatch.setattr(VectorStoreSearch, "_ask", staticmethod(counted))
            assert [r["file_id"] for r in search(search_mode="hybrid", max_num_results=1)["data"]] == [file_id]
            assert limits == [2]
            limits.clear()
            monkeypatch.setattr(_search, "MAX_GENERATIONS", 0)
            page = search(search_mode="hybrid", max_num_results=1)
            assert limits == [2, 8, MAX_FETCH]
            assert page["search_mode"] == "hybrid"
            assert [r["file_id"] for r in page["data"]] == [file_id], page
            assert _KNOWN in page["data"][0]["content"][0]["text"]
            assert 0 < page["data"][0]["score"] < 0.1
    finally:
        assert client.delete(f"{API_ROOT}/vector_stores/{store_id}", headers=api_key_header).status_code == 200
