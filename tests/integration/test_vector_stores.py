"""The vector store routes and the workspace's vector database connection, end to end against a fake database.

Everything but the tenant's database is real: the routes, the scopes, the
Files API, the rows. The database is ``FakeDatabases``, swapped in through the
opener dependency, so a test reads what the routes did there and can make it
unreachable.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from any_vector import Capability, Distance, Point, ProviderError
from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.api.deps.vector_stores import get_vector_database_opener
from gateway.core.config import API_ROOT
from gateway.core.unit_of_work import UnitOfWork
from gateway.log_config import logger as gateway_logger
from gateway.models.api_keys import APIKey
from gateway.models.tenancy import Organization, Workspace
from gateway.models.vector_stores import (
    VectorDatabaseConnection,
    VectorStore,
    VectorStoreChunk,
    VectorStoreFile,
    VectorStoreJob,
)
from gateway.repositories.vector_stores import (
    vector_database_connection_repository as connection_repository_module,
)
from gateway.repositories.vector_stores import vector_store_file_repository as file_repository_module
from gateway.repositories.vector_stores.vector_store_repository import VectorStoreRepository
from gateway.services.secret_box import generate_secret_key
from gateway.services.tenancy import workspace_service as workspace_service_module
from gateway.services.vector_stores import _service as _service_module

from ._lock_waits import until_a_session_waits_on_a_lock
from ._vector_database_fake import FakeDatabases, FakeVectorDatabase
from .conftest import ALL_KEY_SCOPES

_STORES = f"{API_ROOT}/vector_stores"
_MODEL = "openai:text-embedding-3-small"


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


def _connection_url(workspace_id: str) -> str:
    return f"{API_ROOT}/workspaces/{workspace_id}/vector-database"


def _connect(client: TestClient, headers: dict[str, str], workspace_id: str, **fields: Any) -> dict[str, Any]:
    body = {
        "provider": "qdrant",
        "api_base": "https://1.1.1.1:6333",
        "api_key": "qdrant-fake-secret-1234",
        "default_embedding_model": _MODEL,
        "default_embedding_dimension": 8,
        **fields,
    }
    response = client.put(_connection_url(workspace_id), json=body, headers=headers)
    assert response.status_code == 200, response.text
    result: dict[str, Any] = response.json()
    return result


def _upload(client: TestClient, headers: dict[str, str], name: str = "a.txt") -> str:
    response = client.post(f"{API_ROOT}/files", headers=headers, files={"file": (name, b"hello", "text/plain")})
    assert response.status_code == 200, response.text
    file_id: str = response.json()["id"]
    return file_id


@pytest.fixture
def workspace_id(api_key_obj: dict[str, Any], test_db: Session) -> str:
    key = test_db.get(APIKey, api_key_obj["id"])
    assert key is not None and key.workspace_id is not None
    return str(key.workspace_id)


def test_connection_is_stored_without_returning_the_key(
    client: TestClient, master_key_header: dict[str, str], workspace_id: str, fake_db: FakeDatabases, test_db: Session
) -> None:
    created = _connect(client, master_key_header, workspace_id)
    assert created["has_api_key"] is True
    assert created["last4"] == "1234"
    assert "api_key" not in created
    assert "qdrant-fake-secret" not in client.get(_connection_url(workspace_id), headers=master_key_header).text
    stored = test_db.execute(select(VectorDatabaseConnection)).scalar_one()
    assert stored.encrypted_api_key is not None
    assert "qdrant-fake-secret" not in stored.encrypted_api_key


@pytest.mark.parametrize(
    "api_base", ["http://127.0.0.1:6333", "http://10.0.0.5:6333", "http://169.254.169.254", "http://[::1]:6333"]
)
def test_a_tenant_connection_cannot_reach_an_internal_address(
    client: TestClient, master_key_header: dict[str, str], workspace_id: str, api_base: str
) -> None:
    response = client.put(
        _connection_url(workspace_id), json={"provider": "qdrant", "api_base": api_base}, headers=master_key_header
    )
    assert response.status_code == 400
    assert "public address" in response.json()["detail"]


def test_an_unknown_provider_is_refused(
    client: TestClient, master_key_header: dict[str, str], workspace_id: str
) -> None:
    response = client.put(
        _connection_url(workspace_id),
        json={"provider": "pinecone", "api_base": "https://1.1.1.1"},
        headers=master_key_header,
    )
    assert response.status_code == 400


def test_an_api_key_cannot_manage_the_connection(
    client: TestClient, api_key_header: dict[str, str], workspace_id: str
) -> None:
    response = client.get(_connection_url(workspace_id), headers=api_key_header)
    assert response.status_code == 401


def test_connection_test_records_what_the_database_can_do(
    client: TestClient, master_key_header: dict[str, str], workspace_id: str, fake_db: FakeDatabases
) -> None:
    _connect(client, master_key_header, workspace_id)
    tested = client.post(f"{_connection_url(workspace_id)}/test", headers=master_key_header)
    assert tested.status_code == 200, tested.text
    probe = tested.json()["last_probe"]
    assert probe["ok"] is True
    assert set(probe["capabilities"]) == {c.value for c in Capability}
    assert fake_db.state.opened[-1].tenant_chosen is True
    assert fake_db.state.opened[-1].api_key == "qdrant-fake-secret-1234"

    fake_db.state.unreachable = True
    failed = client.post(f"{_connection_url(workspace_id)}/test", headers=master_key_header)
    assert failed.status_code == 200
    probe = failed.json()["last_probe"]
    assert (probe["ok"], probe["error"], probe["capabilities"]) == (False, "network", None)


def test_a_new_api_base_needs_the_key_again(
    client: TestClient, master_key_header: dict[str, str], workspace_id: str, public_dns: None
) -> None:
    _connect(client, master_key_header, workspace_id)
    moved = client.patch(
        _connection_url(workspace_id), json={"api_base": "https://other.example.com"}, headers=master_key_header
    )
    assert moved.status_code == 400
    assert "api_key" in moved.json()["detail"]
    with_key = client.patch(
        _connection_url(workspace_id),
        json={"api_base": "https://other.example.com", "api_key": "new-fake-key-long-enough-9876"},
        headers=master_key_header,
    )
    assert with_key.status_code == 200, with_key.text
    assert with_key.json()["last4"] == "9876"


def test_store_lifecycle(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id)
    created = client.post(_STORES, json={"name": "handbook", "metadata": {"team": "docs"}}, headers=api_key_header)
    assert created.status_code == 200, created.text
    store = created.json()
    assert store["object"] == "vector_store"
    assert store["embedding_model"] == _MODEL
    assert store["embedding_dimension"] == 8
    assert store["status"] == "completed"
    assert store["file_counts"]["total"] == 0
    collection = f"otari_{store['id']}_v1"
    assert fake_db.state.dimensions[collection] == 8

    assert client.get(f"{_STORES}/{store['id']}", headers=api_key_header).json()["name"] == "handbook"
    listed = client.get(_STORES, headers=api_key_header).json()
    assert [s["id"] for s in listed["data"]] == [store["id"]]
    assert listed["has_more"] is False

    renamed = client.post(f"{_STORES}/{store['id']}", json={"name": "manual"}, headers=api_key_header)
    assert renamed.status_code == 200
    assert renamed.json()["name"] == "manual"
    assert renamed.json()["metadata"] == {"team": "docs"}

    refused = client.post(f"{_STORES}/{store['id']}", json={"embedding_model": "other:model"}, headers=api_key_header)
    assert refused.status_code == 400
    assert "cannot be changed" in refused.json()["detail"]

    file_id = _upload(client, api_key_header)
    attached = client.post(f"{_STORES}/{store['id']}/files", json={"file_id": file_id}, headers=api_key_header)
    assert attached.status_code == 200, attached.text
    body = attached.json()
    assert body["status"] == "in_progress"
    assert body["chunking_strategy"] == {
        "type": "static",
        "static": {"max_chunk_size_tokens": 400, "chunk_overlap_tokens": 60},
    }
    jobs = test_db.execute(select(VectorStoreJob)).scalars().all()
    assert [(j.file_id, j.status, j.kind) for j in jobs] == [(file_id, "queued", "ingest_file")]
    again = client.post(f"{_STORES}/{store['id']}/files", json={"file_id": file_id}, headers=api_key_header)
    assert again.status_code == 409

    refreshed = client.get(f"{_STORES}/{store['id']}", headers=api_key_header).json()
    assert refreshed["status"] == "in_progress"
    assert refreshed["file_counts"] == {"in_progress": 1, "completed": 0, "failed": 0, "cancelled": 0, "total": 1}
    files = client.get(f"{_STORES}/{store['id']}/files", headers=api_key_header).json()
    assert [f["id"] for f in files["data"]] == [file_id]
    assert client.get(f"{_STORES}/{store['id']}/files?filter=completed", headers=api_key_header).json()["data"] == []
    assert client.get(f"{_STORES}/{store['id']}/files/{file_id}", headers=api_key_header).status_code == 200

    # Chunks a later ingestion would have written, under the job's generation, and one of another file.
    generation = str(jobs[0].generation)
    fake_db.state.collections[collection].update(
        {
            "c1": Point(id="c1", vector=[0.1] * 8, metadata={"file_id": file_id, "ingestion_id": generation}),
            "c2": Point(id="c2", vector=[0.1] * 8, metadata={"file_id": "file-other"}),
        }
    )
    removed = client.delete(f"{_STORES}/{store['id']}/files/{file_id}", headers=api_key_header)
    assert removed.status_code == 200, removed.text
    assert removed.json() == {"id": file_id, "object": "vector_store.file.deleted", "deleted": True}
    assert set(fake_db.state.collections[collection]) == {"c2"}
    assert test_db.execute(select(func.count()).select_from(VectorStoreJob)).scalar_one() == 0
    assert client.get(f"{API_ROOT}/files/{file_id}", headers=api_key_header).status_code == 200

    deleted = client.delete(f"{_STORES}/{store['id']}", headers=api_key_header)
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert collection not in fake_db.state.collections
    assert client.get(f"{_STORES}/{store['id']}", headers=api_key_header).status_code == 404


def test_deletes_keep_the_rows_when_the_database_cannot_be_reached(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id)
    store = client.post(_STORES, json={}, headers=api_key_header).json()
    file_id = _upload(client, api_key_header)
    client.post(f"{_STORES}/{store['id']}/files", json={"file_id": file_id}, headers=api_key_header)

    fake_db.state.unreachable = True
    removed = client.delete(f"{_STORES}/{store['id']}/files/{file_id}", headers=api_key_header)
    assert removed.status_code == 502
    assert "could not confirm what the database did, so it kept its records" in removed.json()["detail"]
    deleted = client.delete(f"{_STORES}/{store['id']}", headers=api_key_header)
    assert deleted.status_code == 502
    assert test_db.execute(select(func.count()).select_from(VectorStoreFile)).scalar_one() == 1

    fake_db.state.unreachable = False
    assert client.delete(f"{_STORES}/{store['id']}/files/{file_id}", headers=api_key_header).status_code == 200
    assert client.delete(f"{_STORES}/{store['id']}", headers=api_key_header).status_code == 200


def test_a_database_that_cannot_filter_deletes_by_recorded_chunk_ids(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    fake_db.state.capabilities = frozenset()
    _connect(client, master_key_header, workspace_id)
    store = client.post(_STORES, json={}, headers=api_key_header).json()
    file_id = _upload(client, api_key_header)
    client.post(f"{_STORES}/{store['id']}/files", json={"file_id": file_id}, headers=api_key_header)
    test_db.add_all(
        [
            VectorStoreChunk(vector_store_id=store["id"], file_id=file_id, index_version=1, chunk_id=f"k{i}", ordinal=i)
            for i in range(3)
        ]
    )
    test_db.commit()

    collection = f"otari_{store['id']}_v1"
    row_at_delete: list[bool] = []

    def attached() -> bool:
        test_db.expire_all()
        return test_db.get(VectorStoreFile, (store["id"], file_id)) is not None

    async def note_the_row() -> None:
        row_at_delete.append(await asyncio.to_thread(attached))

    def written_again() -> None:
        # An ingestion write that lands after the first delete, under an id it reached.
        if not row_at_delete[1:]:
            fake_db.state.collections[collection]["k1"] = Point(
                id="k1", vector=[0.1] * 8, metadata={"file_id": file_id}
            )

    fake_db.state.before_delete = note_the_row
    fake_db.state.after_delete = written_again
    assert client.delete(f"{_STORES}/{store['id']}/files/{file_id}", headers=api_key_header).status_code == 200
    # Once before the row goes and once after, each with every recorded id: a point written again under an id the
    # first delete reached is back, and gone once the second has run.
    assert fake_db.state.deleted_by_id == [["k0", "k1", "k2"], ["k0", "k1", "k2"]]
    assert row_at_delete == [True, False]
    assert "k1" not in fake_db.state.collections[collection]
    assert test_db.execute(select(func.count()).select_from(VectorStoreChunk)).scalar_one() == 0


def test_unknown_dimension_defers_the_collection(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
) -> None:
    _connect(client, master_key_header, workspace_id)
    store = client.post(_STORES, json={"embedding_model": "mistral:mistral-embed"}, headers=api_key_header).json()
    assert store["embedding_model"] == "mistral:mistral-embed"
    assert store["embedding_dimension"] is None
    assert fake_db.state.collections == {}
    # Nothing was created there, so deleting asks the database nothing.
    assert client.delete(f"{_STORES}/{store['id']}", headers=api_key_header).status_code == 200
    assert fake_db.state.collections == {}


def test_creation_fails_cleanly_when_the_database_is_unreachable(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
) -> None:
    _connect(client, master_key_header, workspace_id)
    fake_db.state.unreachable = True
    response = client.post(_STORES, json={}, headers=api_key_header)
    assert response.status_code == 502
    assert client.get(_STORES, headers=api_key_header).json()["data"] == []


def test_no_database_and_no_model_are_refused(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
) -> None:
    assert client.post(_STORES, json={}, headers=api_key_header).status_code == 409
    _connect(client, master_key_header, workspace_id, default_embedding_model=None, default_embedding_dimension=None)
    response = client.post(_STORES, json={}, headers=api_key_header)
    assert response.status_code == 400
    assert "embedding model" in response.json()["detail"]


def test_a_connection_in_use_cannot_move_or_be_deleted(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
) -> None:
    _connect(client, master_key_header, workspace_id)
    client.post(_STORES, json={}, headers=api_key_header)
    assert client.delete(_connection_url(workspace_id), headers=master_key_header).status_code == 409
    moved = client.put(
        _connection_url(workspace_id),
        json={"provider": "qdrant", "api_base": "https://8.8.8.8:6333"},
        headers=master_key_header,
    )
    assert moved.status_code == 409
    key_only = client.patch(
        _connection_url(workspace_id), json={"api_key": "rotated-key-0000"}, headers=master_key_header
    )
    assert key_only.status_code == 200


def test_a_store_is_invisible_to_another_workspace(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id)
    store = client.post(_STORES, json={}, headers=api_key_header).json()
    organization = test_db.query(Organization).first()
    assert organization is not None
    workspace = Workspace(name="Other", organization_id=organization.id)
    test_db.add(workspace)
    test_db.commit()
    other_key = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "other", "scopes": ["vector-stores:read", "vector-stores:write"]},
        headers=master_key_header,
    )
    assert other_key.status_code == 200, other_key.text
    row = test_db.get(APIKey, other_key.json()["id"])
    assert row is not None
    row.workspace_id = workspace.id
    test_db.commit()
    other = {next(iter(api_key_header)): f"Bearer {other_key.json()['key']}"}
    assert client.get(f"{_STORES}/{store['id']}", headers=other).status_code == 404
    assert client.delete(f"{_STORES}/{store['id']}", headers=other).status_code == 404
    assert client.get(_STORES, headers=other).json()["data"] == []


def test_a_file_the_key_is_not_served_cannot_be_attached(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
) -> None:
    _connect(client, master_key_header, workspace_id)
    store = client.post(_STORES, json={}, headers=api_key_header).json()
    response = client.post(f"{_STORES}/{store['id']}/files", json={"file_id": "file-nope"}, headers=api_key_header)
    assert response.status_code == 404


def test_scopes_are_enforced(
    client: TestClient, master_key_header: dict[str, str], fake_db: FakeDatabases, api_key_header: dict[str, str]
) -> None:
    reader = client.post(
        f"{API_ROOT}/keys", json={"key_name": "reader", "scopes": ["vector-stores:read"]}, headers=master_key_header
    )
    headers = {next(iter(api_key_header)): f"Bearer {reader.json()['key']}"}
    assert client.get(_STORES, headers=headers).status_code == 200
    assert client.post(_STORES, json={}, headers=headers).status_code == 403
    default = client.post(f"{API_ROOT}/keys", json={"key_name": "default"}, headers=master_key_header)
    headers = {next(iter(api_key_header)): f"Bearer {default.json()['key']}"}
    assert client.get(_STORES, headers=headers).status_code == 403
    assert client.get(_STORES, headers=master_key_header).status_code == 401


def test_listing_pages_with_after_and_before(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
) -> None:
    _connect(client, master_key_header, workspace_id)
    ids = [client.post(_STORES, json={"name": str(i)}, headers=api_key_header).json()["id"] for i in range(3)]
    first = client.get(f"{_STORES}?limit=2&order=asc", headers=api_key_header).json()
    assert [s["id"] for s in first["data"]] == ids[:2]
    assert first["has_more"] is True
    second = client.get(f"{_STORES}?limit=2&order=asc&after={first['last_id']}", headers=api_key_header).json()
    assert [s["id"] for s in second["data"]] == ids[2:]
    assert second["has_more"] is False
    back = client.get(f"{_STORES}?limit=2&order=asc&before={ids[2]}", headers=api_key_header).json()
    assert [s["id"] for s in back["data"]] == ids[:2]


def test_the_operator_database_serves_a_workspace_with_none(
    client: TestClient, api_key_header: dict[str, str], fake_db: FakeDatabases, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = cast(Any, client.app).state.config
    monkeypatch.setattr(config, "vector_store_database_provider", "qdrant")
    monkeypatch.setattr(config, "vector_store_database_url", "http://qdrant.internal:6333")
    monkeypatch.setattr(config, "vector_store_default_embedding_model", _MODEL)
    monkeypatch.setattr(config, "vector_store_default_embedding_dimension", 4)
    store = client.post(_STORES, json={}, headers=api_key_header)
    assert store.status_code == 200, store.text
    assert fake_db.state.opened[-1].tenant_chosen is False
    assert fake_db.state.opened[-1].api_base == "http://qdrant.internal:6333"


@pytest.mark.parametrize("change", ["move", "delete"])
def test_a_connection_changed_mid_create_leaves_no_store_and_no_collection(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    change: str,
) -> None:
    _connect(client, master_key_header, workspace_id)

    def change_connection() -> None:
        row = test_db.execute(select(VectorDatabaseConnection)).scalar_one()
        if change == "move":
            row.api_base = "https://8.8.8.8:6333"
        else:
            test_db.delete(row)
        test_db.commit()

    fake_db.state.after_create = change_connection
    response = client.post(_STORES, json={}, headers=api_key_header)
    assert response.status_code == 409, response.text
    assert "changed while the store was being created" in response.json()["detail"]
    assert "Otari did not save the store" in response.json()["detail"]
    assert fake_db.state.collections == {}
    fake_db.state.after_create = None
    assert client.get(_STORES, headers=api_key_header).json()["data"] == []


def test_a_stored_key_only_travels_over_https(
    client: TestClient, master_key_header: dict[str, str], workspace_id: str
) -> None:
    url = _connection_url(workspace_id)
    refused = client.put(
        url,
        json={"provider": "qdrant", "api_base": "http://1.1.1.1:6333", "api_key": "k-1234"},
        headers=master_key_header,
    )
    assert refused.status_code == 400
    assert "https" in refused.json()["detail"]

    keyless = client.put(url, json={"provider": "qdrant", "api_base": "http://1.1.1.1:6333"}, headers=master_key_header)
    assert keyless.status_code == 200, keyless.text
    assert client.patch(url, json={"api_key": "k-1234"}, headers=master_key_header).status_code == 400

    _connect(client, master_key_header, workspace_id)
    moved = client.patch(url, json={"api_base": "http://8.8.8.8:6333", "api_key": "k-5678"}, headers=master_key_header)
    assert moved.status_code == 400
    cleared = client.patch(url, json={"api_base": "http://8.8.8.8:6333", "api_key": None}, headers=master_key_header)
    assert cleared.status_code == 200, cleared.text
    assert cleared.json()["has_api_key"] is False


def test_attaching_needs_a_key_that_may_read_files(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
) -> None:
    _connect(client, master_key_header, workspace_id)
    file_id = _upload(client, api_key_header)
    store = client.post(_STORES, json={}, headers=api_key_header).json()
    created = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "no-files", "scopes": ["vector-stores:read", "vector-stores:write"]},
        headers=master_key_header,
    )
    headers = {next(iter(api_key_header)): f"Bearer {created.json()['key']}"}

    attached = client.post(f"{_STORES}/{store['id']}/files", json={"file_id": file_id}, headers=headers)
    assert attached.status_code == 403
    assert "files:read" in attached.json()["detail"]
    assert client.post(_STORES, json={"file_ids": [file_id]}, headers=headers).status_code == 403
    assert client.post(_STORES, json={}, headers=headers).status_code == 200


def test_a_store_holds_a_reindex_job_and_a_second_index_beside_the_first(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id)
    store_id = client.post(_STORES, json={}, headers=api_key_header).json()["id"]
    test_db.add(VectorStoreJob(vector_store_id=store_id, file_id=None, kind="reindex_store"))
    row = test_db.get(VectorStore, store_id)
    assert row is not None
    row.next_index_version = 2
    row.next_embedding_model = "openai:text-embedding-3-large"
    row.next_embedding_dimension = 16
    test_db.commit()
    # What a re-index worker would build beside the served index.
    fake_db.state.collections[f"otari_{store_id}_v2"] = {}

    test_db.add(VectorStoreJob(vector_store_id=store_id, file_id=None, kind="ingest_file"))
    with pytest.raises(IntegrityError):
        test_db.commit()
    test_db.rollback()

    assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    assert fake_db.state.collections == {}
    assert test_db.execute(select(func.count()).select_from(VectorStoreJob)).scalar_one() == 0


def test_a_collection_already_there_with_another_dimension_is_refused_and_kept(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect(client, master_key_header, workspace_id)
    monkeypatch.setattr(_service_module, "new_vector_store_id", lambda: "vs_fixed")
    fake_db.state.collections["otari_vs_fixed_v1"] = {}
    fake_db.state.dimensions["otari_vs_fixed_v1"] = 4

    response = client.post(_STORES, json={}, headers=api_key_header)
    assert response.status_code == 502
    assert "another dimension" in response.json()["detail"]
    # Not ours to drop: the create never got as far as making it.
    assert fake_db.state.dimensions["otari_vs_fixed_v1"] == 4
    assert client.get(_STORES, headers=api_key_header).json()["data"] == []


def test_another_tenants_real_file_cannot_be_attached_or_read_through_a_store(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id)
    store_id = client.post(_STORES, json={}, headers=api_key_header).json()["id"]
    own_file = _upload(client, api_key_header)
    client.post(f"{_STORES}/{store_id}/files", json={"file_id": own_file}, headers=api_key_header)

    # Same workspace, another user: their file is not this key's to attach.
    other_user = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "other-user", "user_id": "other-user", "scopes": ALL_KEY_SCOPES},
        headers=master_key_header,
    ).json()
    header_name = next(iter(api_key_header))
    other_user_headers = {header_name: f"Bearer {other_user['key']}"}
    their_file = _upload(client, other_user_headers)
    refused = client.post(f"{_STORES}/{store_id}/files", json={"file_id": their_file}, headers=api_key_header)
    assert refused.status_code == 404
    assert client.post(_STORES, json={"file_ids": [their_file]}, headers=api_key_header).status_code == 404

    # Another workspace: its own file is real, and neither the store nor its files are visible to it.
    organization = test_db.query(Organization).first()
    assert organization is not None
    workspace = Workspace(name="Elsewhere", organization_id=organization.id)
    test_db.add(workspace)
    test_db.commit()
    foreign = client.post(
        f"{API_ROOT}/keys", json={"key_name": "elsewhere", "scopes": ALL_KEY_SCOPES}, headers=master_key_header
    ).json()
    row = test_db.get(APIKey, foreign["id"])
    assert row is not None
    row.workspace_id = workspace.id
    test_db.commit()
    foreign_headers = {header_name: f"Bearer {foreign['key']}"}
    foreign_file = _upload(client, foreign_headers)
    assert (
        client.post(f"{_STORES}/{store_id}/files", json={"file_id": foreign_file}, headers=api_key_header).status_code
        == 404
    )
    assert client.get(f"{_STORES}/{store_id}/files", headers=foreign_headers).status_code == 404
    assert client.get(f"{_STORES}/{store_id}/files/{own_file}", headers=foreign_headers).status_code == 404
    assert client.delete(f"{_STORES}/{store_id}/files/{own_file}", headers=foreign_headers).status_code == 404
    assert client.post(f"{_STORES}/{store_id}", json={"name": "x"}, headers=foreign_headers).status_code == 404


def test_a_files_attributes_are_replaced_and_cleared(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
) -> None:
    _connect(client, master_key_header, workspace_id)
    store_id = client.post(_STORES, json={}, headers=api_key_header).json()["id"]
    file_id = _upload(client, api_key_header)
    client.post(
        f"{_STORES}/{store_id}/files", json={"file_id": file_id, "attributes": {"team": "docs"}}, headers=api_key_header
    )
    url = f"{_STORES}/{store_id}/files/{file_id}"

    updated = client.post(url, json={"attributes": {"year": 2026, "draft": False}}, headers=api_key_header)
    assert updated.status_code == 200, updated.text
    assert updated.json()["attributes"] == {"year": 2026, "draft": False}
    assert client.get(url, headers=api_key_header).json()["attributes"] == {"year": 2026, "draft": False}
    assert client.post(url, json={"attributes": None}, headers=api_key_header).json()["attributes"] is None
    assert client.post(url, json={"attributes": {"k": ["a"]}}, headers=api_key_header).status_code == 422
    assert (
        client.post(
            f"{_STORES}/{store_id}/files/file-nope", json={"attributes": None}, headers=api_key_header
        ).status_code
        == 404
    )


def test_a_collection_already_there_with_another_distance_is_refused_and_kept(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect(client, master_key_header, workspace_id)
    monkeypatch.setattr(_service_module, "new_vector_store_id", lambda: "vs_fixed")
    fake_db.state.collections["otari_vs_fixed_v1"] = {}
    fake_db.state.dimensions["otari_vs_fixed_v1"] = 8
    fake_db.state.distances["otari_vs_fixed_v1"] = Distance.DOT

    response = client.post(_STORES, json={}, headers=api_key_header)
    assert response.status_code == 502
    assert "another distance" in response.json()["detail"]
    assert fake_db.state.distances["otari_vs_fixed_v1"] == Distance.DOT
    assert client.get(_STORES, headers=api_key_header).json()["data"] == []


def test_a_write_the_database_did_not_confirm_counts_as_not_done(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect(client, master_key_header, workspace_id)
    store = client.post(_STORES, json={}, headers=api_key_header).json()
    file_id = _upload(client, api_key_header)
    client.post(f"{_STORES}/{store['id']}/files", json={"file_id": file_id}, headers=api_key_header)

    fake_db.state.unconfirmed_writes = True
    removed = client.delete(f"{_STORES}/{store['id']}/files/{file_id}", headers=api_key_header)
    assert removed.status_code == 502
    assert "did not confirm" in removed.json()["detail"]
    deleted = client.delete(f"{_STORES}/{store['id']}", headers=api_key_header)
    assert deleted.status_code == 502
    assert test_db.execute(select(func.count()).select_from(VectorStore)).scalar_one() == 1
    assert test_db.execute(select(func.count()).select_from(VectorStoreFile)).scalar_one() == 1

    # A create the database did not confirm leaves no store, and asks for the collection to go again.
    monkeypatch.setattr(_service_module, "new_vector_store_id", lambda: "vs_unconfirmed")
    created = client.post(_STORES, json={}, headers=api_key_header)
    assert created.status_code == 502
    assert "otari_vs_unconfirmed_v1" not in fake_db.state.collections
    assert test_db.execute(select(func.count()).select_from(VectorStore)).scalar_one() == 1

    # Retried once the database confirms, the deletes go through.
    fake_db.state.unconfirmed_writes = False
    assert client.delete(f"{_STORES}/{store['id']}/files/{file_id}", headers=api_key_header).status_code == 200
    assert client.delete(f"{_STORES}/{store['id']}", headers=api_key_header).status_code == 200


def _on_operator_database(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, url: str, key: str | None, name: str | None = None
) -> None:
    config = cast(Any, client.app).state.config
    monkeypatch.setattr(config, "vector_store_database_provider", "qdrant")
    monkeypatch.setattr(config, "vector_store_database_url", url)
    monkeypatch.setattr(config, "vector_store_database_api_key", key)
    monkeypatch.setattr(config, "vector_store_database_name", name)
    monkeypatch.setattr(config, "vector_store_default_embedding_model", _MODEL)
    monkeypatch.setattr(config, "vector_store_default_embedding_dimension", 4)


def test_a_store_on_the_operator_database_is_only_looked_for_on_that_database(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on_operator_database(client, monkeypatch, "http://qdrant.internal:6333", "first-key")
    kept = client.post(_STORES, json={}, headers=api_key_header).json()
    rotated = client.post(_STORES, json={}, headers=api_key_header).json()

    # A new key for the same server is the same database: the delete goes through.
    _on_operator_database(client, monkeypatch, "HTTP://Qdrant.Internal:6333/", "second-key")
    assert client.delete(f"{_STORES}/{rotated['id']}", headers=api_key_header).status_code == 200

    # Another server is not: the store's collection is not there to drop, so nothing is removed.
    _on_operator_database(client, monkeypatch, "http://qdrant-new.internal:6333", "second-key")
    refused = client.delete(f"{_STORES}/{kept['id']}", headers=api_key_header)
    assert refused.status_code == 502
    assert "has changed since this store was created" in refused.json()["detail"]
    assert test_db.get(VectorStore, kept["id"]) is not None
    assert f"otari_{kept['id']}_v1" in fake_db.state.collections

    # Nor can it be deleted anywhere now, so a workspace manager may forget it. The record keeps the address out.
    forget = f"{API_ROOT}/workspaces/{workspace_id}/vector-stores/{kept['id']}/forget"
    forgotten = client.post(forget, headers=master_key_header)
    assert forgotten.status_code == 200, forgotten.text
    record = forgotten.json()
    assert (record["provider"], record["connection_id"], record["api_base"]) == ("qdrant", None, None)
    assert record["collection_names"] == [f"otari_{kept['id']}_v1"]
    assert "qdrant.internal" not in forgotten.text


def test_a_later_step_of_creating_the_collection_failing_drops_it(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect(client, master_key_header, workspace_id)
    monkeypatch.setattr(_service_module, "new_vector_store_id", lambda: "vs_half_made")

    def index_fails() -> None:
        raise ProviderError("fake", 500, "index_failed")

    fake_db.state.after_create = index_fails
    response = client.post(_STORES, json={}, headers=api_key_header)
    assert response.status_code == 502
    assert "index_failed" in response.json()["detail"]
    assert "otari_vs_half_made_v1" not in fake_db.state.collections
    assert client.get(_STORES, headers=api_key_header).json()["data"] == []


def test_a_create_cancelled_before_its_row_commits_drops_the_collection(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect(client, master_key_header, workspace_id)
    monkeypatch.setattr(_service_module, "new_vector_store_id", lambda: "vs_cancelled")

    async def cancelled(*_args: Any, **_kwargs: Any) -> Any:
        raise asyncio.CancelledError

    monkeypatch.setattr(_service_module.VectorStoreService, "_record_store", cancelled)
    with pytest.raises(BaseException):  # noqa: B017 - the client surfaces the cancellation in its own wrapping
        client.post(_STORES, json={}, headers=api_key_header)
    assert "otari_vs_cancelled_v1" not in fake_db.state.collections
    assert test_db.get(VectorStore, "vs_cancelled") is None


def test_a_collection_whose_store_committed_is_kept_when_the_request_fails_after(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect(client, master_key_header, workspace_id)
    monkeypatch.setattr(_service_module, "new_vector_store_id", lambda: "vs_committed")
    record = _service_module.VectorStoreService._record_store

    async def committed_then_failed(*args: Any, **kwargs: Any) -> Any:
        await record(*args, **kwargs)
        raise RuntimeError("after the commit")

    monkeypatch.setattr(_service_module.VectorStoreService, "_record_store", committed_then_failed)
    with pytest.raises(RuntimeError):
        client.post(_STORES, json={}, headers=api_key_header)
    assert "otari_vs_committed_v1" in fake_db.state.collections


def test_attaching_to_a_store_deleted_meanwhile_is_not_found(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect(client, master_key_header, workspace_id)
    store = client.post(_STORES, json={}, headers=api_key_header).json()
    file_id = _upload(client, api_key_header)
    found = _service_module.VectorStoreService._store

    async def read_then_gone(self: Any, caller: Any, store_id: str, *, lock: bool = False) -> VectorStore:
        row = await found(self, caller, store_id, lock=lock)
        return VectorStore(**{**{c: getattr(row, c) for c in ("workspace_id", "collection_name")}, "id": "vs_gone"})

    monkeypatch.setattr(_service_module.VectorStoreService, "_store", read_then_gone)
    attached = client.post(f"{_STORES}/{store['id']}/files", json={"file_id": file_id}, headers=api_key_header)
    assert attached.status_code == 404, attached.text
    assert attached.json()["detail"] == "Vector store not found"


def test_connecting_a_workspace_deleted_meanwhile_is_not_found(
    client: TestClient,
    master_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def gone(self: Any, user: Any, workspace_id: Any) -> Workspace:
        return Workspace(id=uuid.uuid4(), name="gone", organization_id=uuid.uuid4())

    monkeypatch.setattr(_service_module.VectorStoreService, "_managed_workspace", gone)
    response = client.put(
        _connection_url(workspace_id),
        json={"provider": "qdrant", "api_base": "https://1.1.1.1"},
        headers=master_key_header,
    )
    assert response.status_code == 404, response.text


def test_a_malformed_address_is_a_400(
    client: TestClient, master_key_header: dict[str, str], workspace_id: str, fake_db: FakeDatabases
) -> None:
    for body in (
        {"provider": "qdrant", "api_base": "https://[", "api_key": "secret"},
        {"provider": "qdrant", "api_base": "https://host:99999"},
    ):
        response = client.put(_connection_url(workspace_id), json=body, headers=master_key_header)
        assert response.status_code == 400, response.text
        assert "valid URL" in response.json()["detail"]
    _connect(client, master_key_header, workspace_id)
    patched = client.patch(_connection_url(workspace_id), json={"api_base": "https://["}, headers=master_key_header)
    assert patched.status_code == 400, patched.text


def test_a_new_or_cleared_key_forgets_the_last_test_and_new_defaults_do_not(
    client: TestClient, master_key_header: dict[str, str], workspace_id: str, fake_db: FakeDatabases
) -> None:
    _connect(client, master_key_header, workspace_id)
    url = _connection_url(workspace_id)
    assert client.post(f"{url}/test", headers=master_key_header).json()["last_probe"]["ok"] is True

    kept = client.patch(url, json={"default_embedding_dimension": 16}, headers=master_key_header).json()
    assert kept["last_probe"]["ok"] is True
    for key in ("another-secret", None):
        client.post(f"{url}/test", headers=master_key_header)
        changed = client.patch(url, json={"api_key": key}, headers=master_key_header)
        assert changed.status_code == 200, changed.text
        assert changed.json()["last_probe"]["tested_at"] is None


def test_a_key_that_cannot_be_read_back_is_a_failed_test(
    client: TestClient, master_key_header: dict[str, str], workspace_id: str, fake_db: FakeDatabases, test_db: Session
) -> None:
    _connect(client, master_key_header, workspace_id)
    row = test_db.execute(select(VectorDatabaseConnection)).scalar_one()
    row.encrypted_api_key = "not-a-sealed-secret"
    test_db.commit()
    opened = len(fake_db.state.opened)
    tested = client.post(f"{_connection_url(workspace_id)}/test", headers=master_key_header)
    assert tested.status_code == 200, tested.text
    assert tested.json()["last_probe"]["ok"] is False
    assert tested.json()["last_probe"]["error"] == "key_unreadable"
    assert len(fake_db.state.opened) == opened


def test_a_test_of_a_connection_changed_meanwhile_is_not_recorded(
    client: TestClient, master_key_header: dict[str, str], workspace_id: str, fake_db: FakeDatabases, test_db: Session
) -> None:
    _connect(client, master_key_header, workspace_id)

    def moved() -> None:
        row = test_db.execute(select(VectorDatabaseConnection)).scalar_one()
        row.api_base = "https://8.8.8.8:6333"
        test_db.commit()

    fake_db.state.while_probing = moved
    tested = client.post(f"{_connection_url(workspace_id)}/test", headers=master_key_header)
    assert tested.status_code == 200, tested.text
    assert tested.json()["api_base"] == "https://8.8.8.8:6333"
    assert tested.json()["last_probe"]["tested_at"] is None


def test_attaching_a_file_pushes_the_expiry_out(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id)
    store = client.post(
        _STORES, json={"expires_after": {"anchor": "last_active_at", "days": 7}}, headers=api_key_header
    ).json()
    row = test_db.get(VectorStore, store["id"])
    assert row is not None
    stale = row.last_active_at - timedelta(days=3)
    row.last_active_at, row.expires_at = stale, stale + timedelta(days=7)
    test_db.commit()

    file_id = _upload(client, api_key_header)
    client.post(f"{_STORES}/{store['id']}/files", json={"file_id": file_id}, headers=api_key_header)
    test_db.expire_all()
    row = test_db.get(VectorStore, store["id"])
    assert row is not None and row.expires_at is not None
    assert row.last_active_at > stale
    assert row.expires_at == row.last_active_at + timedelta(days=7)


def test_a_late_delete_leaves_a_file_attached_again_meanwhile(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id)
    store = client.post(_STORES, json={}, headers=api_key_header).json()
    file_id = _upload(client, api_key_header)
    client.post(f"{_STORES}/{store['id']}/files", json={"file_id": file_id}, headers=api_key_header)

    def attached_again() -> None:
        old = test_db.get(VectorStoreFile, (store["id"], file_id))
        assert old is not None
        test_db.delete(old)
        test_db.flush()
        test_db.add(
            VectorStoreFile(
                vector_store_id=store["id"],
                file_id=file_id,
                chunking_strategy=old.chunking_strategy,
                created_at=old.created_at + timedelta(seconds=1),
            )
        )
        test_db.commit()

    fake_db.state.after_delete = attached_again
    assert client.delete(f"{_STORES}/{store['id']}/files/{file_id}", headers=api_key_header).status_code == 200
    test_db.expire_all()
    assert test_db.get(VectorStoreFile, (store["id"], file_id)) is not None


@pytest.mark.parametrize("reachable", [True, False], ids=["deleted", "unreachable"])
def test_a_collection_created_after_the_first_look_is_cleaned_before_the_rows_go(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    reachable: bool,
) -> None:
    """A removal that first finds no collection, then finds ingestion created one, deletes the attachment's chunks
    there before its rows go. When it cannot, the removal fails and the rows stay, so the chunks stay findable."""
    _connect(client, master_key_header, workspace_id)
    store = client.post(_STORES, json={"embedding_model": "mistral:mistral-embed"}, headers=api_key_header).json()
    file_id = _upload(client, api_key_header)
    client.post(f"{_STORES}/{store['id']}/files", json={"file_id": file_id}, headers=api_key_header)
    job = test_db.execute(select(VectorStoreJob)).scalar_one()
    collection = f"otari_{store['id']}_v1"
    recorded = _service_module.VectorStoreService._recorded
    calls = {"n": 0}

    async def created_meanwhile(self: Any, *args: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 2:

            def create() -> None:
                row = test_db.get(VectorStore, store["id"])
                assert row is not None
                row.collection_created, row.embedding_dimension = True, 8
                test_db.commit()

            await asyncio.to_thread(create)
            fake_db.state.collections[collection] = {
                "c1": Point(
                    id="c1", vector=[0.1] * 8, metadata={"file_id": file_id, "ingestion_id": str(job.generation)}
                )
            }
            fake_db.state.unreachable = not reachable
        return await recorded(self, *args)

    monkeypatch.setattr(_service_module.VectorStoreService, "_recorded", created_meanwhile)
    removed = client.delete(f"{_STORES}/{store['id']}/files/{file_id}", headers=api_key_header)

    test_db.expire_all()
    if reachable:
        assert removed.status_code == 200, removed.text
        assert fake_db.state.collections[collection] == {}
        assert test_db.get(VectorStoreFile, (store["id"], file_id)) is None
    else:
        assert removed.status_code == 502
        assert test_db.get(VectorStoreFile, (store["id"], file_id)) is not None


def test_deleting_a_store_drops_a_collection_recorded_after_the_first_look_before_its_row(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect(client, master_key_header, workspace_id)
    store = client.post(_STORES, json={"embedding_model": "mistral:mistral-embed"}, headers=api_key_header).json()
    collection = f"otari_{store['id']}_v1"
    locked = VectorStoreRepository.in_workspace_locked

    async def recorded_meanwhile(self: Any, *args: Any) -> Any:
        def record() -> None:
            row = test_db.get(VectorStore, store["id"])
            assert row is not None and not row.collection_created
            row.collection_created, row.embedding_dimension = True, 8
            test_db.commit()

        await asyncio.to_thread(record)
        fake_db.state.collections[collection] = {"c1": Point(id="c1", vector=[0.1] * 8, metadata={})}
        fake_db.state.unreachable = True
        monkeypatch.setattr(VectorStoreRepository, "in_workspace_locked", locked)
        return await locked(self, *args)

    monkeypatch.setattr(VectorStoreRepository, "in_workspace_locked", recorded_meanwhile)
    assert client.delete(f"{_STORES}/{store['id']}", headers=api_key_header).status_code == 502
    test_db.expire_all()
    assert test_db.get(VectorStore, store["id"]) is not None

    fake_db.state.unreachable = False
    assert client.delete(f"{_STORES}/{store['id']}", headers=api_key_header).status_code == 200
    assert collection not in fake_db.state.collections


def test_a_collection_recorded_after_a_key_repair_mid_delete_is_dropped_before_the_row(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The key cannot be read at the first look, so no database resolves. It is repaired, and ingestion records
    the collection, before the row is locked again: the collection is dropped, not left behind."""
    _connect(client, master_key_header, workspace_id)
    store = client.post(_STORES, json={"embedding_model": "mistral:mistral-embed"}, headers=api_key_header).json()
    collection = f"otari_{store['id']}_v1"
    connection = test_db.execute(select(VectorDatabaseConnection)).scalar_one()
    sealed = connection.encrypted_api_key
    connection.encrypted_api_key = "not-a-sealed-secret"
    test_db.commit()
    locked = VectorStoreRepository.in_workspace_locked

    async def repaired_and_recorded_meanwhile(self: Any, *args: Any) -> Any:
        def repair_and_record() -> None:
            row = test_db.execute(select(VectorDatabaseConnection)).scalar_one()
            row.encrypted_api_key = sealed
            stored = test_db.get(VectorStore, store["id"])
            assert stored is not None
            stored.collection_created, stored.embedding_dimension = True, 8
            test_db.commit()

        monkeypatch.setattr(VectorStoreRepository, "in_workspace_locked", locked)
        await asyncio.to_thread(repair_and_record)
        fake_db.state.collections[collection] = {"c1": Point(id="c1", vector=[0.1] * 8, metadata={})}
        return await locked(self, *args)

    monkeypatch.setattr(VectorStoreRepository, "in_workspace_locked", repaired_and_recorded_meanwhile)
    assert client.delete(f"{_STORES}/{store['id']}", headers=api_key_header).status_code == 200

    assert collection not in fake_db.state.collections
    test_db.expire_all()
    assert test_db.get(VectorStore, store["id"]) is None


def test_a_collection_made_again_while_its_store_is_deleted_is_dropped_after_the_row(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    """A worker that found no collection recorded may create it again between the drop and the row's removal."""
    _connect(client, master_key_header, workspace_id)
    store = client.post(_STORES, json={}, headers=api_key_header).json()
    collection = f"otari_{store['id']}_v1"
    drops = {"n": 0}
    drop = FakeVectorDatabase._drop_collection

    async def made_again_after_the_first(self: Any, name: str) -> bool:
        dropped = await drop(self, name)
        drops["n"] += 1
        if drops["n"] == 1:
            fake_db.state.collections[name] = {}
        return dropped

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(FakeVectorDatabase, "_drop_collection", made_again_after_the_first)
        assert client.delete(f"{_STORES}/{store['id']}", headers=api_key_header).status_code == 200
    assert collection not in fake_db.state.collections


def test_attributes_refuse_values_that_are_not_finite_numbers(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
) -> None:
    _connect(client, master_key_header, workspace_id)
    store = client.post(_STORES, json={}, headers=api_key_header).json()
    file_id = _upload(client, api_key_header)
    for value in ("NaN", "Infinity", "-Infinity"):
        response = client.post(
            f"{_STORES}/{store['id']}/files",
            content=f'{{"file_id": "{file_id}", "attributes": {{"score": {value}}}}}',
            headers={**api_key_header, "Content-Type": "application/json"},
        )
        assert response.status_code in (400, 422), response.text


def test_a_named_operator_database_keeps_its_stores_across_a_new_address(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on_operator_database(client, monkeypatch, "http://qdrant.internal:6333", None, name="shared-qdrant")
    first = client.post(_STORES, json={}, headers=api_key_header).json()
    second = client.post(_STORES, json={}, headers=api_key_header).json()

    _on_operator_database(client, monkeypatch, "https://vectors.example.net:443", None, name="shared-qdrant")
    forget = f"{API_ROOT}/workspaces/{workspace_id}/vector-stores/{first['id']}/forget"
    assert client.post(forget, headers=master_key_header).status_code == 409
    assert client.delete(f"{_STORES}/{first['id']}", headers=api_key_header).status_code == 200
    assert fake_db.state.opened[-1].api_base == "https://vectors.example.net:443"

    # Another name is another database, whatever the address.
    _on_operator_database(client, monkeypatch, "https://vectors.example.net:443", None, name="other-qdrant")
    assert client.delete(f"{_STORES}/{second['id']}", headers=api_key_header).status_code == 502


def test_naming_the_operator_database_adopts_the_stores_recorded_by_its_address(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on_operator_database(client, monkeypatch, "http://qdrant.internal:6333", None)
    store = client.post(_STORES, json={}, headers=api_key_header).json()
    untouched = client.post(_STORES, json={}, headers=api_key_header).json()
    file_id = _upload(client, api_key_header)
    client.post(f"{_STORES}/{store['id']}/files", json={"file_id": file_id}, headers=api_key_header)

    # Named at the same address: still this database, so forget is refused and a delete is served.
    _on_operator_database(client, monkeypatch, "http://qdrant.internal:6333", None, name="shared-qdrant")
    forget = f"{API_ROOT}/workspaces/{workspace_id}/vector-stores/{store['id']}/forget"
    assert client.post(forget, headers=master_key_header).status_code == 409
    assert client.delete(f"{_STORES}/{store['id']}/files/{file_id}", headers=api_key_header).status_code == 200
    test_db.expire_all()
    row = test_db.get(VectorStore, store["id"])
    assert row is not None
    assert row.operator_database == "qdrant:name=shared-qdrant"
    # Every store recorded by that address moved with it, not only the one used.
    other = test_db.get(VectorStore, untouched["id"])
    assert other is not None and other.operator_database == "qdrant:name=shared-qdrant"

    # Recorded by name now, so the address can move.
    _on_operator_database(client, monkeypatch, "https://vectors.example.net", None, name="shared-qdrant")
    assert client.delete(f"{_STORES}/{store['id']}", headers=api_key_header).status_code == 200
    assert fake_db.state.opened[-1].api_base == "https://vectors.example.net"
    assert client.delete(f"{_STORES}/{untouched['id']}", headers=api_key_header).status_code == 200
    assert fake_db.state.opened[-1].api_base == "https://vectors.example.net"


def test_a_collection_that_could_not_be_dropped_is_logged_with_where_it_lives(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = _connect(client, master_key_header, workspace_id)
    monkeypatch.setattr(_service_module, "new_vector_store_id", lambda: "vs_stranded")

    def index_fails_and_database_goes() -> None:
        fake_db.state.unreachable = True
        raise ProviderError("fake", 500, "index_failed")

    fake_db.state.after_create = index_fails_and_database_goes
    gateway_logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger="gateway")
    try:
        response = client.post(_STORES, json={}, headers=api_key_header)
    finally:
        gateway_logger.removeHandler(caplog.handler)

    assert response.status_code == 502
    assert "index_failed" in response.json()["detail"]
    (line,) = [r.getMessage() for r in caplog.records if "left behind" in r.getMessage()]
    assert "otari_vs_stranded_v1" in line
    assert f"workspace {workspace_id}" in line
    assert f"connection {connection['id']}" in line
    assert "provider qdrant" in line
    assert "1.1.1.1" not in line
    assert "qdrant-fake-secret" not in line


def test_a_not_found_while_asking_what_the_database_can_do_deletes_nothing(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id)
    store = client.post(_STORES, json={}, headers=api_key_header).json()
    file_id = _upload(client, api_key_header)
    client.post(f"{_STORES}/{store['id']}/files", json={"file_id": file_id}, headers=api_key_header)

    fake_db.state.discovery_not_found = True
    removed = client.delete(f"{_STORES}/{store['id']}/files/{file_id}", headers=api_key_header)
    assert removed.status_code == 502, removed.text
    assert test_db.execute(select(func.count()).select_from(VectorStoreFile)).scalar_one() == 1

    fake_db.state.discovery_not_found = False
    # The collection itself being gone is still a delete that has nothing left to do.
    fake_db.state.collections.clear()
    assert client.delete(f"{_STORES}/{store['id']}/files/{file_id}", headers=api_key_header).status_code == 200
    assert test_db.execute(select(func.count()).select_from(VectorStoreFile)).scalar_one() == 0


def test_a_database_that_never_answers_is_ended_by_the_gateways_deadline(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_service_module, "OPERATION_SECONDS", 0.2)
    _connect(client, master_key_header, workspace_id)
    store = client.post(_STORES, json={}, headers=api_key_header).json()
    file_id = _upload(client, api_key_header)
    client.post(f"{_STORES}/{store['id']}/files", json={"file_id": file_id}, headers=api_key_header)

    fake_db.state.discovery_hangs = True
    tested = client.post(f"{_connection_url(workspace_id)}/test", headers=master_key_header)
    assert tested.status_code == 200, tested.text
    assert tested.json()["last_probe"]["ok"] is False
    assert tested.json()["last_probe"]["error"] == "timeout"
    removed = client.delete(f"{_STORES}/{store['id']}/files/{file_id}", headers=api_key_header)
    assert removed.status_code == 502, removed.text
    assert test_db.execute(select(func.count()).select_from(VectorStoreFile)).scalar_one() == 1


def test_a_store_that_never_got_a_collection_is_deleted_without_its_database(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id)
    store = client.post(_STORES, json={"embedding_model": "mistral:mistral-embed"}, headers=api_key_header).json()
    file_id = _upload(client, api_key_header)
    client.post(f"{_STORES}/{store['id']}/files", json={"file_id": file_id}, headers=api_key_header)
    # Gone for good, and its key no longer readable: nothing here can reach it.
    fake_db.state.unreachable = True
    row = test_db.execute(select(VectorDatabaseConnection)).scalar_one()
    row.encrypted_api_key = "not-a-sealed-secret"
    test_db.commit()
    opened = len(fake_db.state.opened)

    assert client.delete(f"{_STORES}/{store['id']}/files/{file_id}", headers=api_key_header).status_code == 200
    assert client.delete(f"{_STORES}/{store['id']}", headers=api_key_header).status_code == 200
    assert len(fake_db.state.opened) == opened
    assert test_db.execute(select(func.count()).select_from(VectorStore)).scalar_one() == 0


def test_a_test_does_not_report_to_a_connection_made_again_at_the_same_address(
    client: TestClient, master_key_header: dict[str, str], workspace_id: str, fake_db: FakeDatabases, test_db: Session
) -> None:
    _connect(client, master_key_header, workspace_id)

    def made_again() -> None:
        row = test_db.execute(select(VectorDatabaseConnection)).scalar_one()
        values = {
            column: getattr(row, column)
            for column in ("workspace_id", "provider", "api_base", "encrypted_api_key", "last4")
        }
        test_db.delete(row)
        test_db.commit()
        test_db.add(VectorDatabaseConnection(**values))
        test_db.commit()

    fake_db.state.while_probing = made_again
    tested = client.post(f"{_connection_url(workspace_id)}/test", headers=master_key_header)
    assert tested.status_code == 200, tested.text
    assert tested.json()["last_probe"]["tested_at"] is None


def test_a_missing_deployment_secret_is_a_failed_test(
    client: TestClient,
    master_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect(client, master_key_header, workspace_id)
    monkeypatch.delenv("OTARI_SECRET_KEY")
    opened = len(fake_db.state.opened)
    tested = client.post(f"{_connection_url(workspace_id)}/test", headers=master_key_header)
    assert tested.status_code == 200, tested.text
    assert tested.json()["last_probe"]["ok"] is False
    assert tested.json()["last_probe"]["error"] == "secret_key_unavailable"
    assert len(fake_db.state.opened) == opened


def test_a_short_key_shows_no_suffix(
    client: TestClient, master_key_header: dict[str, str], workspace_id: str, fake_db: FakeDatabases
) -> None:
    short = _connect(client, master_key_header, workspace_id, api_key="abcd")
    assert short["has_api_key"] is True
    assert short["last4"] is None
    long = _connect(client, master_key_header, workspace_id, api_key="a-key-long-enough-to-show-wxyz")
    assert long["last4"] == "wxyz"


def test_an_address_with_a_query_or_fragment_is_refused(
    client: TestClient, master_key_header: dict[str, str], workspace_id: str, fake_db: FakeDatabases
) -> None:
    for api_base in ("https://1.1.1.1:6333/?api-key=x", "https://1.1.1.1:6333/#x", "https://1.1.1.1:6333/?"):
        body = {"provider": "qdrant", "api_base": api_base}
        response = client.put(_connection_url(workspace_id), json=body, headers=master_key_header)
        assert response.status_code == 400, (api_base, response.text)
        assert "query string or fragment" in response.json()["detail"]
    _connect(client, master_key_header, workspace_id, api_base="https://1.1.1.1:6333/qdrant")
    patched = client.patch(
        _connection_url(workspace_id), json={"api_base": "https://1.1.1.1:6333/?x=1"}, headers=master_key_header
    )
    assert patched.status_code == 400, patched.text


def test_renaming_a_store_leaves_its_expiry_policy_alone(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
) -> None:
    _connect(client, master_key_header, workspace_id)
    policy = {"anchor": "last_active_at", "days": 3}
    store = client.post(_STORES, json={"expires_after": policy}, headers=api_key_header).json()

    renamed = client.post(f"{_STORES}/{store['id']}", json={"name": "renamed"}, headers=api_key_header)
    assert renamed.status_code == 200, renamed.text
    assert renamed.json()["expires_after"] == policy
    assert renamed.json()["expires_at"] is not None
    cleared = client.post(f"{_STORES}/{store['id']}", json={"expires_after": None}, headers=api_key_header).json()
    assert cleared["expires_after"] is None
    assert cleared["expires_at"] is None


def test_a_workspace_held_only_by_vector_stores_names_them_when_its_delete_is_refused(
    client: TestClient, master_key_header: dict[str, str], test_db: Session
) -> None:
    workspace = client.post(f"{API_ROOT}/workspaces", json={"name": "Holds a store"}, headers=master_key_header).json()
    test_db.add(
        VectorStore(
            workspace_id=uuid.UUID(workspace["id"]),
            name="handbook",
            collection_name="otari_vs_held_v1",
            embedding_model=_MODEL,
        )
    )
    test_db.commit()

    response = client.delete(f"{API_ROOT}/workspaces/{workspace['id']}", headers=master_key_header)
    assert response.status_code == 409, response.text
    assert "vector stores" in response.json()["detail"]
    assert "API keys" not in response.json()["detail"]


def test_deleting_a_store_with_no_collection_adopts_the_name_for_every_store(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on_operator_database(client, monkeypatch, "http://qdrant.internal:6333", None)
    empty = client.post(_STORES, json={"embedding_model": "mistral:mistral-embed"}, headers=api_key_header).json()
    other = client.post(_STORES, json={}, headers=api_key_header).json()

    _on_operator_database(client, monkeypatch, "http://qdrant.internal:6333", None, name="shared-qdrant")
    assert client.delete(f"{_STORES}/{empty['id']}", headers=api_key_header).status_code == 200
    test_db.expire_all()
    row = test_db.get(VectorStore, other["id"])
    assert row is not None and row.operator_database == "qdrant:name=shared-qdrant"


def test_a_store_on_an_operator_database_no_longer_configured_answers_502_and_is_kept(
    client: TestClient,
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on_operator_database(client, monkeypatch, "http://qdrant.internal:6333", None)
    store = client.post(_STORES, json={}, headers=api_key_header).json()
    monkeypatch.setattr(cast(Any, client.app).state.config, "vector_store_database_url", None)

    deleted = client.delete(f"{_STORES}/{store['id']}", headers=api_key_header)
    assert deleted.status_code == 502, deleted.text
    assert test_db.get(VectorStore, store["id"]) is not None


def test_a_store_whose_key_the_deployment_cannot_open_answers_502_and_is_kept(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect(client, master_key_header, workspace_id)
    store = client.post(_STORES, json={}, headers=api_key_header).json()
    monkeypatch.delenv("OTARI_SECRET_KEY")

    deleted = client.delete(f"{_STORES}/{store['id']}", headers=api_key_header)
    assert deleted.status_code == 502, deleted.text
    assert test_db.get(VectorStore, store["id"]) is not None


def test_a_test_does_not_report_to_a_connection_moved_away_and_back(
    client: TestClient, master_key_header: dict[str, str], workspace_id: str, fake_db: FakeDatabases
) -> None:
    # No key, so the moves change nothing the test compares but the revision: address and key end as they began.
    _connect(client, master_key_header, workspace_id, api_key=None)
    url = _connection_url(workspace_id)
    release = threading.Event()
    fake_db.state.probe_gate = release
    answers: list[Any] = []
    tester = threading.Thread(target=lambda: answers.append(client.post(f"{url}/test", headers=master_key_header)))
    tester.start()
    assert fake_db.state.probe_started.wait(10)
    fake_db.state.probe_gate = None
    for api_base in ("https://8.8.8.8:6333", "https://1.1.1.1:6333"):
        moved = client.patch(url, json={"api_base": api_base}, headers=master_key_header)
        assert moved.status_code == 200, moved.text
    release.set()
    tester.join(10)

    (tested,) = answers
    assert tested.status_code == 200, tested.text
    assert tested.json()["api_base"] == "https://1.1.1.1:6333"
    assert tested.json()["last_probe"]["tested_at"] is None


def test_nul_characters_are_refused(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
) -> None:
    _connect(client, master_key_header, workspace_id)
    for body in ({"name": "a\x00b"}, {"embedding_model": "openai:a\x00b"}):
        assert client.post(_STORES, json=body, headers=api_key_header).status_code == 422, body
    store = client.post(_STORES, json={}, headers=api_key_header).json()
    assert client.post(f"{_STORES}/{store['id']}", json={"name": "a\x00"}, headers=api_key_header).status_code == 422
    patched = client.patch(
        _connection_url(workspace_id), json={"default_embedding_model": "a\x00"}, headers=master_key_header
    )
    assert patched.status_code == 422


def test_an_empty_key_is_no_key(
    client: TestClient, master_key_header: dict[str, str], workspace_id: str, fake_db: FakeDatabases
) -> None:
    # Over http, which a key would be refused on: an empty one is none, so it is accepted and nothing is stored.
    connected = _connect(client, master_key_header, workspace_id, api_base="http://1.1.1.1:6333", api_key="")
    assert connected["has_api_key"] is False
    patched = client.patch(_connection_url(workspace_id), json={"api_key": ""}, headers=master_key_header)
    assert patched.status_code == 200, patched.text
    assert patched.json()["has_api_key"] is False


def test_a_slow_address_lookup_is_refused_in_time(
    client: TestClient,
    master_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def never(_: str) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(_service_module, "validate_retrieval_target", never)
    monkeypatch.setattr(_service_module, "ADDRESS_CHECK_SECONDS", 0.2)
    body = {"provider": "qdrant", "api_base": "https://slow.example.com"}
    response = client.put(_connection_url(workspace_id), json=body, headers=master_key_header)
    assert response.status_code == 400, response.text
    assert "in time" in response.json()["detail"]


def test_a_cleanup_that_cannot_tell_who_owns_the_collection_in_time_keeps_it(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _connect(client, master_key_header, workspace_id)

    async def never(*_: Any) -> bool:
        await asyncio.Event().wait()
        return False

    monkeypatch.setattr(_service_module.VectorStoreService, "_store_recorded", never)
    monkeypatch.setattr(_service_module, "CLEANUP_SECONDS", 0.2)

    def moved() -> None:
        row = test_db.execute(select(VectorDatabaseConnection)).scalar_one()
        row.api_base = "https://8.8.8.8:6333"
        test_db.commit()

    fake_db.state.after_create = moved
    gateway_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=gateway_logger.name):
            assert client.post(_STORES, json={}, headers=api_key_header).status_code == 409
    finally:
        gateway_logger.removeHandler(caplog.handler)
    assert len(fake_db.state.collections) == 1
    assert "whether a store owns it is unknown" in caplog.text


def test_a_refused_workspace_delete_looks_for_stores_when_no_constraint_is_named(
    client: TestClient, master_key_header: dict[str, str], test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As SQLite reports it: a refusal naming no constraint.
    monkeypatch.setattr(
        workspace_service_module, "database_refusal", lambda _exc: ("SQLITE_CONSTRAINT_FOREIGNKEY", None)
    )
    workspace = client.post(f"{API_ROOT}/workspaces", json={"name": "Holds a store"}, headers=master_key_header).json()
    test_db.add(
        VectorStore(
            workspace_id=uuid.UUID(workspace["id"]), name="h", collection_name="otari_vs_h_v1", embedding_model=_MODEL
        )
    )
    test_db.commit()
    response = client.delete(f"{API_ROOT}/workspaces/{workspace['id']}", headers=master_key_header)
    assert response.status_code == 409, response.text
    assert "vector stores" in response.json()["detail"]


def test_a_close_that_stalls_after_the_deadline_is_abandoned_in_time(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _connect(client, master_key_header, workspace_id)
    store = client.post(_STORES, json={}, headers=api_key_header).json()
    file_id = _upload(client, api_key_header)
    client.post(f"{_STORES}/{store['id']}/files", json={"file_id": file_id}, headers=api_key_header)
    monkeypatch.setattr(_service_module, "OPERATION_SECONDS", 0.2)
    monkeypatch.setattr(_service_module, "CLOSE_SECONDS", 0.2)
    fake_db.state.discovery_hangs = True
    fake_db.state.close_hangs = True

    gateway_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=gateway_logger.name):
            started = time.monotonic()
            removed = client.delete(f"{_STORES}/{store['id']}/files/{file_id}", headers=api_key_header)
            elapsed = time.monotonic() - started
    finally:
        gateway_logger.removeHandler(caplog.handler)
    assert removed.status_code == 502, removed.text
    assert elapsed < 3
    assert "did not close in time" in caplog.text
    assert test_db.execute(select(func.count()).select_from(VectorStoreFile)).scalar_one() == 1


def test_a_short_key_never_stores_a_suffix_and_a_suffix_without_a_key_is_never_shown(
    client: TestClient, master_key_header: dict[str, str], workspace_id: str, fake_db: FakeDatabases, test_db: Session
) -> None:
    _connect(client, master_key_header, workspace_id, api_key="abcd")
    row = test_db.execute(select(VectorDatabaseConnection)).scalar_one()
    assert row.encrypted_api_key is not None
    assert row.last4 is None
    # Written by hand: a suffix beside no key, which no route writes.
    row.encrypted_api_key = None
    row.last4 = "abcd"
    test_db.commit()
    shown = client.get(_connection_url(workspace_id), headers=master_key_header).json()
    assert shown["has_api_key"] is False
    assert shown["last4"] is None


def test_a_release_that_rolled_back_saves_nothing_and_answers_503(
    client: TestClient,
    master_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def rolled_back(self: Any) -> bool:
        return False

    monkeypatch.setattr(UnitOfWork, "release", rolled_back)
    body = {"provider": "qdrant", "api_base": "https://1.1.1.1:6333"}
    response = client.put(_connection_url(workspace_id), json=body, headers=master_key_header)
    assert response.status_code == 503, response.text
    assert test_db.execute(select(func.count()).select_from(VectorDatabaseConnection)).scalar_one() == 0


def test_a_store_created_while_the_key_is_rotated_waits_its_turn_rather_than_deadlocking(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect(client, master_key_header, workspace_id)
    repository = connection_repository_module.VectorDatabaseConnectionRepository
    locked = repository.for_workspace_locked
    rotations: list[threading.Thread] = []
    rotated: list[int] = []

    def rotate() -> None:
        body = {"api_key": "qdrant-fake-secret-5678"}
        rotated.append(client.patch(_connection_url(workspace_id), json=body, headers=master_key_header).status_code)

    async def rotate_once_create_holds_the_connection(self: Any, workspace: uuid.UUID) -> Any:
        row = await locked(self, workspace)
        if not rotations:
            # Create holds its locks now. The rotation starts and must block on one of them, then create goes on
            # to insert its store, whose foreign key needs the workspace the rotation takes first.
            thread = threading.Thread(target=rotate)
            rotations.append(thread)
            thread.start()
            await until_a_session_waits_on_a_lock(db_session_factory)
        return row

    monkeypatch.setattr(repository, "for_workspace_locked", rotate_once_create_holds_the_connection)
    created = client.post(_STORES, json={}, headers=api_key_header)
    rotations[0].join(30)

    assert created.status_code == 200, created.text
    assert rotated == [200]


def test_an_id_or_cursor_with_a_nul_is_the_404_a_missing_one_gets(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
) -> None:
    _connect(client, master_key_header, workspace_id)
    store = client.post(_STORES, json={}, headers=api_key_header).json()
    nul = "vs_%00x"
    files = f"{_STORES}/{store['id']}/files"
    for method, url, headers in (
        ("GET", f"{_STORES}/{nul}", api_key_header),
        ("POST", f"{_STORES}/{nul}", api_key_header),
        ("DELETE", f"{_STORES}/{nul}", api_key_header),
        ("GET", f"{_STORES}/{nul}/files", api_key_header),
        ("GET", f"{_STORES}?after={nul}", api_key_header),
        ("GET", f"{_STORES}?before={nul}", api_key_header),
        ("GET", f"{files}/file-%00x", api_key_header),
        ("POST", f"{files}/file-%00x", api_key_header),
        ("DELETE", f"{files}/file-%00x", api_key_header),
        ("GET", f"{files}?after=file-%00x", api_key_header),
        ("POST", f"{API_ROOT}/workspaces/{workspace_id}/vector-stores/{nul}/forget", master_key_header),
    ):
        body = {"attributes": None} if method == "POST" and "/files/" in url else {}
        response = client.request(method, url, json=body if method == "POST" else None, headers=headers)
        assert response.status_code == 404, (method, url, response.text)


@pytest.mark.parametrize(
    ("change", "dimension"),
    [
        # A new model alone: its dimension is unknown, so the old model's is not kept.
        ({"default_embedding_model": "openai:text-embedding-3-large"}, None),
        # A new model with its dimension: that one is used.
        ({"default_embedding_model": "openai:text-embedding-3-large", "default_embedding_dimension": 16}, 16),
        # Nothing about the model: the dimension stays, the same model sent again included.
        ({"api_key": "qdrant-fake-secret-5678"}, 8),
        ({"default_embedding_model": _MODEL}, 8),
    ],
)
def test_a_new_default_model_does_not_keep_the_old_models_dimension(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    change: dict[str, Any],
    dimension: int | None,
) -> None:
    _connect(client, master_key_header, workspace_id)
    patched = client.patch(_connection_url(workspace_id), json=change, headers=master_key_header)
    assert patched.status_code == 200, patched.text
    assert patched.json()["default_embedding_dimension"] == dimension

    store = client.post(_STORES, json={}, headers=api_key_header).json()
    assert store["embedding_dimension"] == dimension
    # With no dimension the collection waits for the first file rather than being made at the old width.
    assert (f"otari_{store['id']}_v1" in fake_db.state.collections) is (dimension is not None)


def test_an_attribute_update_holds_the_attachment_so_a_removal_waits_for_it(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect(client, master_key_header, workspace_id)
    store = client.post(_STORES, json={}, headers=api_key_header).json()
    file_id = _upload(client, api_key_header)
    attachment = f"{_STORES}/{store['id']}/files/{file_id}"
    assert client.post(f"{_STORES}/{store['id']}/files", json={"file_id": file_id}, headers=api_key_header).is_success
    repository = file_repository_module.VectorStoreFileRepository
    locked = repository.in_store_locked
    removals: list[threading.Thread] = []
    removed: list[int] = []

    def remove() -> None:
        removed.append(client.delete(attachment, headers=api_key_header).status_code)

    async def remove_while_the_update_holds_it(self: Any, store_id: str, file: str) -> Any:
        row = await locked(self, store_id, file)
        if not removals:
            # The removal's delete of this attachment has to wait for the update to commit, rather than slip
            # in between its read and its write and let a new attachment of the same file take the change.
            thread = threading.Thread(target=remove)
            removals.append(thread)
            thread.start()
            await until_a_session_waits_on_a_lock(db_session_factory)
        return row

    monkeypatch.setattr(repository, "in_store_locked", remove_while_the_update_holds_it)
    updated = client.post(attachment, json={"attributes": {"team": "a"}}, headers=api_key_header)
    removals[0].join(30)

    assert updated.status_code == 200, updated.text
    assert updated.json()["attributes"] == {"team": "a"}
    assert removed == [200]
    assert client.get(attachment, headers=api_key_header).status_code == 404
