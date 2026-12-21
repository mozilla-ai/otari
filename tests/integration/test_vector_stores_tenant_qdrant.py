"""A store on a workspace's own Qdrant, through the real opener and the real pinned transport.

Only the network is replaced: the client is the one the gateway builds, its
transport checks and pins the address as in production, and a small Qdrant
stand-in answers behind it. That is what makes a method the pinned transport
refuses fail here, where the fake opener in ``test_vector_stores.py`` cannot see it.
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.core.config import API_ROOT
from gateway.models.api_keys import APIKey
from gateway.models.vector_stores import VectorStore, VectorStoreFile, VectorStoreJob, VectorStoreLeftover
from gateway.services.providers import OwnedEndpointTransport
from gateway.services.secret_box import generate_secret_key
from gateway.services.vector_stores import _database
from gateway.services.vector_stores._database import AnyVectorDatabases, OwnedDatabaseTransport, ResolvedDatabase

from ._vector_database_fake import run_removals, run_removals_to_the_end


def _leftovers(test_db: Session) -> list[VectorStoreLeftover]:
    test_db.expire_all()
    return list(test_db.execute(select(VectorStoreLeftover)).scalars())


class _Qdrant:
    """Answers the calls any-vector's Qdrant provider makes to create, describe and drop a collection."""

    def __init__(self) -> None:
        self.collections: dict[str, dict[str, Any]] = {}
        self.calls: list[tuple[str, str]] = []
        # What a drop answers with as its result, when a test wants other than Qdrant's own boolean.
        self.drop_result: Any = ...
        # A reverse proxy in front that cannot route a collection's requests: a bare 404, as it sends.
        self.proxy_lost: bool = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        method, path = request.method, request.url.path
        self.calls.append((method, path))
        parts = path.strip("/").split("/")
        if path == "/":
            return httpx.Response(200, json={"version": "1.19.0"})
        if path == "/collections":
            return httpx.Response(200, json={"result": {"collections": []}})
        if self.proxy_lost:
            return httpx.Response(404, text="404 page not found")
        name = parts[1]
        if len(parts) == 2 and method == "PUT":
            size = json.loads(request.content)["vectors"]["size"]
            self.collections[name] = {"size": size, "schema": {}}
            return httpx.Response(200, json={"result": True})
        if len(parts) == 2 and method == "DELETE":
            if self.drop_result is not ...:
                return httpx.Response(200, json={"result": self.drop_result})
            return httpx.Response(200, json={"result": self.collections.pop(name, None) is not None})
        if name not in self.collections:
            return httpx.Response(404, json={"status": {"error": f"Not found: Collection `{name}` doesn't exist!"}})
        if len(parts) == 2:
            stored = self.collections[name]
            vectors = {"size": stored["size"], "distance": "Cosine"}
            return httpx.Response(
                200, json={"result": {"config": {"params": {"vectors": vectors}}, "payload_schema": stored["schema"]}}
            )
        if parts[2:] == ["index"] and method == "PUT":
            field = json.loads(request.content)["field_name"]
            self.collections[name]["schema"][field] = {"data_type": "keyword"}
            return httpx.Response(200, json={"result": {"operation_id": 1, "status": "completed"}})
        if parts[2:] == ["points", "count"]:
            return httpx.Response(200, json={"result": {"count": 0}})
        if parts[2:] == ["points", "delete"]:
            return httpx.Response(200, json={"result": {"operation_id": 2, "status": "completed"}})
        return httpx.Response(400, json={"status": {"error": f"unexpected {method} {path}"}})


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


def test_a_store_on_a_tenant_qdrant_creates_and_drops_its_collection(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    test_db: Session,
    qdrant: _Qdrant,
) -> None:
    key = test_db.get(APIKey, api_key_obj["id"])
    assert key is not None
    connected = client.put(
        f"{API_ROOT}/workspaces/{key.workspace_id}/vector-database",
        json={
            "provider": "qdrant",
            "api_base": "https://1.1.1.1:6333",
            "api_key": "qdrant-fake-secret-1234",
            "default_embedding_model": "openai:text-embedding-3-small",
            "default_embedding_dimension": 8,
        },
        headers=master_key_header,
    )
    assert connected.status_code == 200, connected.text

    created = client.post(f"{API_ROOT}/vector_stores", json={}, headers=api_key_header)
    assert created.status_code == 200, created.text
    store_id = created.json()["id"]
    (collection,) = qdrant.collections
    assert qdrant.collections[collection]["size"] == 8
    assert ("PUT", f"/collections/{collection}") in qdrant.calls
    assert ("PUT", f"/collections/{collection}/index") in qdrant.calls

    deleted = client.delete(f"{API_ROOT}/vector_stores/{store_id}", headers=api_key_header)
    assert deleted.status_code == 200, deleted.text
    assert collection in qdrant.collections
    run_removals_to_the_end(client, AnyVectorDatabases())
    assert qdrant.collections == {}
    assert _leftovers(test_db) == []


def test_a_drop_answered_without_a_boolean_is_retried(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    test_db: Session,
    qdrant: _Qdrant,
) -> None:
    key = test_db.get(APIKey, api_key_obj["id"])
    assert key is not None
    client.put(
        f"{API_ROOT}/workspaces/{key.workspace_id}/vector-database",
        json={
            "provider": "qdrant",
            "api_base": "https://1.1.1.1:6333",
            "default_embedding_model": "openai:text-embedding-3-small",
            "default_embedding_dimension": 8,
        },
        headers=master_key_header,
    )
    store_id = client.post(f"{API_ROOT}/vector_stores", json={}, headers=api_key_header).json()["id"]

    qdrant.drop_result = None
    deleted = client.delete(f"{API_ROOT}/vector_stores/{store_id}", headers=api_key_header)
    assert deleted.status_code == 200, deleted.text
    run_removals(client, AnyVectorDatabases())
    (leftover,) = _leftovers(test_db)
    assert leftover.last_error == "invalid_response"
    assert qdrant.collections

    qdrant.drop_result = ...
    run_removals(client, AnyVectorDatabases(), later=timedelta(hours=2))
    assert _leftovers(test_db) == []
    assert qdrant.collections == {}


def test_one_limit_bounds_a_database_call() -> None:
    database = ResolvedDatabase(provider="qdrant", api_base="https://1.1.1.1", api_key=None, tenant_chosen=True)
    opened = AnyVectorDatabases().open(database)
    assert cast(Any, opened)._http._timeout == _database.TIMEOUT_SECONDS
    assert _database._new_client().timeout == httpx.Timeout(_database.TIMEOUT_SECONDS)


def test_other_tenant_endpoints_still_refuse_put() -> None:
    assert "PUT" not in OwnedEndpointTransport.allowed_methods
    assert OwnedDatabaseTransport.allowed_methods == frozenset({"GET", "POST", "PUT", "DELETE"})


def _connect_and_attach(
    client: TestClient, master_key_header: dict[str, str], api_key_header: dict[str, str], workspace_id: Any
) -> tuple[str, str]:
    client.put(
        f"{API_ROOT}/workspaces/{workspace_id}/vector-database",
        json={
            "provider": "qdrant",
            "api_base": "https://1.1.1.1:6333",
            "default_embedding_model": "openai:text-embedding-3-small",
            "default_embedding_dimension": 8,
        },
        headers=master_key_header,
    )
    store_id = client.post(f"{API_ROOT}/vector_stores", json={}, headers=api_key_header).json()["id"]
    file_id = client.post(
        f"{API_ROOT}/files", headers=api_key_header, files={"file": ("a.txt", b"hello", "text/plain")}
    ).json()["id"]
    attached = client.post(
        f"{API_ROOT}/vector_stores/{store_id}/files", json={"file_id": file_id}, headers=api_key_header
    )
    assert attached.status_code == 200, attached.text
    return store_id, file_id


def test_a_proxys_404_on_a_file_removal_is_retried(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    test_db: Session,
    qdrant: _Qdrant,
) -> None:
    key = test_db.get(APIKey, api_key_obj["id"])
    assert key is not None
    store_id, file_id = _connect_and_attach(client, master_key_header, api_key_header, key.workspace_id)
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    job.attempts = 1
    test_db.commit()

    qdrant.proxy_lost = True
    removed = client.delete(f"{API_ROOT}/vector_stores/{store_id}/files/{file_id}", headers=api_key_header)
    assert removed.status_code == 200, removed.text
    assert test_db.get(VectorStoreFile, (store_id, file_id)) is None
    run_removals(client, AnyVectorDatabases())
    (leftover,) = _leftovers(test_db)
    assert leftover.last_error is not None
    assert not leftover.deleted_once

    # Qdrant's own answer for the collection being gone is a removal with nothing left to do.
    qdrant.proxy_lost = False
    qdrant.collections.clear()
    run_removals(client, AnyVectorDatabases(), later=timedelta(minutes=5))
    run_removals(client, AnyVectorDatabases(), later=timedelta(hours=2))
    assert _leftovers(test_db) == []


def test_a_proxys_404_on_a_store_delete_is_retried(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    test_db: Session,
    qdrant: _Qdrant,
) -> None:
    key = test_db.get(APIKey, api_key_obj["id"])
    assert key is not None
    store_id, file_id = _connect_and_attach(client, master_key_header, api_key_header, key.workspace_id)

    qdrant.proxy_lost = True
    deleted = client.delete(f"{API_ROOT}/vector_stores/{store_id}", headers=api_key_header)
    assert deleted.status_code == 200, deleted.text
    assert test_db.get(VectorStore, store_id) is None
    assert test_db.get(VectorStoreFile, (store_id, file_id)) is None
    run_removals(client, AnyVectorDatabases())
    (leftover,) = _leftovers(test_db)
    assert leftover.last_error is not None
    assert qdrant.collections

    qdrant.proxy_lost = False
    run_removals(client, AnyVectorDatabases(), later=timedelta(hours=2))
    assert _leftovers(test_db) == []
    assert qdrant.collections == {}
