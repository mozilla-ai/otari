"""The ``otari_file_search`` tool against a real Qdrant, opt-in.

Skipped unless ``ANY_VECTOR_QDRANT_URL`` names a server, the variable
any-vector's own live tests read:

    docker run -d -p 127.0.0.1:6333:6333 qdrant/qdrant:v1.20.3
    ANY_VECTOR_QDRANT_URL=http://127.0.0.1:6333 pytest tests/integration/test_file_search_tool_qdrant.py

A small real file is attached and ingested, then a scripted model calls the
tool on a Responses request and must read the known sentence back.
"""

import json
import os
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.api.deps import build_vector_store_ingestion
from gateway.api.routes._vector_store_ingestion import GatewayEmbedder
from gateway.core.config import API_ROOT

from .conftest import MODEL_NAME
from .test_file_search_tool import _call, _outputs, _response, _scripted
from .test_vector_store_search_qdrant import _KNOWN, _PARAGRAPHS, _embed

_URL = os.environ.get("ANY_VECTOR_QDRANT_URL")
_API_KEY = os.environ.get("ANY_VECTOR_QDRANT_API_KEY") or None

pytestmark = pytest.mark.skipif(not _URL, reason="set ANY_VECTOR_QDRANT_URL to run against a live Qdrant")


def test_a_model_reads_the_known_sentence_from_an_ingested_file(
    client: TestClient, api_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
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

    created = client.post(f"{API_ROOT}/vector_stores", json={"name": "live file search"}, headers=api_key_header)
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
        query = "who feeds the gulls at the lighthouse"
        body = {
            "model": MODEL_NAME,
            "input": "Who feeds the gulls?",
            "tools": [{"type": "file_search", "vector_store_ids": [store_id], "max_num_results": 2}],
            "include": ["file_search_call.results"],
        }
        with patch("gateway.api.routes.embeddings.aembedding", new=_embed):
            assert portal.call(worker.run_once) is True
            with _scripted([_response([_call({"query": query})]), _response([])]) as sent:
                response = client.post(f"{API_ROOT}/responses", json=body, headers=api_key_header)

        assert response.status_code == 200, response.text
        (text,) = _outputs(sent)
        assert _KNOWN in text, text
        assert f"handbook.txt (file_id: {file_id}" in text
        item = next(item for item in response.json()["output"] if item["type"] == "file_search_call")
        assert item["status"] == "completed", json.dumps(item)
        assert _KNOWN in item["results"][0]["text"]
    finally:
        assert client.delete(f"{API_ROOT}/vector_stores/{store_id}", headers=api_key_header).status_code == 200
