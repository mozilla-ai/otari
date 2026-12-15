"""The vector store routes against a real Qdrant, opt-in.

Skipped unless ``ANY_VECTOR_QDRANT_URL`` names a server, the variable
any-vector's own live tests read:

    docker run -d -p 6333:6333 qdrant/qdrant
    ANY_VECTOR_QDRANT_URL=http://localhost:6333 pytest tests/integration/test_vector_stores_qdrant.py

The server is reached as the operator's database, which is what lets a private
address such as localhost through.
"""

import os
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient

from any_vector import AnyVector, NotFoundError
from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.core.config import API_ROOT

_URL = os.environ.get("ANY_VECTOR_QDRANT_URL")

pytestmark = pytest.mark.skipif(not _URL, reason="set ANY_VECTOR_QDRANT_URL to run against a live Qdrant")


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
            with pytest.raises(NotFoundError):
                await qdrant.describe_collection(collection)
        finally:
            # A run that failed part way leaves nothing on the server for the next one.
            await qdrant.drop_collection(collection)
