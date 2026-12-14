"""Forgetting a vector store whose database is gone: who may, what goes, and the record it leaves."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.api.deps.vector_stores import get_vector_database_opener
from gateway.core.config import API_ROOT
from gateway.models.api_keys import APIKey
from gateway.models.tenancy import Organization, Workspace, WorkspaceMember
from gateway.models.tenancy import User as TenancyUser
from gateway.models.vector_stores import ForgottenVectorStore, VectorStore, VectorStoreFile, VectorStoreJob
from gateway.services.secret_box import generate_secret_key

from ._vector_database_fake import FakeDatabases

_STORES = f"{API_ROOT}/vector_stores"


@pytest.fixture(autouse=True)
def _secret_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())


@pytest.fixture
def fake_db(client: TestClient, tmp_path: Path) -> Any:
    app = cast(Any, client.app)
    app.state.file_store = LocalDirFileStore(str(tmp_path))
    databases = FakeDatabases()
    app.dependency_overrides[get_vector_database_opener] = lambda: databases
    yield databases
    app.dependency_overrides.pop(get_vector_database_opener, None)


def _workspace_of(test_db: Session, key: dict[str, Any]) -> uuid.UUID:
    row = test_db.get(APIKey, key["id"])
    assert row is not None and row.workspace_id is not None
    return row.workspace_id


def _connect(client: TestClient, headers: dict[str, str], workspace_id: uuid.UUID) -> dict[str, Any]:
    response = client.put(
        f"{API_ROOT}/workspaces/{workspace_id}/vector-database",
        json={
            "provider": "qdrant",
            "api_base": "https://1.1.1.1:6333",
            "api_key": "qdrant-fake-secret-1234",
            "default_embedding_model": "openai:text-embedding-3-small",
            "default_embedding_dimension": 8,
        },
        headers=headers,
    )
    assert response.status_code == 200, response.text
    result: dict[str, Any] = response.json()
    return result


def _forget(workspace_id: uuid.UUID, store_id: str) -> str:
    return f"{API_ROOT}/workspaces/{workspace_id}/vector-stores/{store_id}/forget"


def _second_workspace(test_db: Session) -> Workspace:
    organization = test_db.query(Organization).first()
    assert organization is not None
    workspace = Workspace(name="Second", organization_id=organization.id)
    test_db.add(workspace)
    test_db.commit()
    return workspace


def test_a_store_whose_database_is_gone_is_forgotten_and_leaves_a_record(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    workspace_id = _workspace_of(test_db, api_key_obj)
    connection = _connect(client, master_key_header, workspace_id)
    store = client.post(_STORES, json={"name": "handbook"}, headers=api_key_header).json()
    uploaded = client.post(
        f"{API_ROOT}/files", headers=api_key_header, files={"file": ("a.txt", b"hello", "text/plain")}
    ).json()
    client.post(f"{_STORES}/{store['id']}/files", json={"file_id": uploaded["id"]}, headers=api_key_header)
    row = test_db.get(VectorStore, store["id"])
    assert row is not None
    row.next_index_version = 2
    test_db.commit()

    fake_db.state.unreachable = True
    assert client.delete(f"{_STORES}/{store['id']}", headers=api_key_header).status_code == 502
    opened = len(fake_db.state.opened)

    forgotten = client.post(_forget(workspace_id, store["id"]), headers=master_key_header)
    assert forgotten.status_code == 200, forgotten.text
    record = forgotten.json()
    assert record["vector_store_id"] == store["id"]
    assert record["vector_store_name"] == "handbook"
    assert record["connection_id"] == connection["id"]
    assert record["provider"] == "qdrant"
    assert record["api_base"] == "https://1.1.1.1:6333"
    assert record["collection_names"] == [f"otari_{store['id']}_v1", f"otari_{store['id']}_v2"]
    assert record["forgotten_by"]
    assert "qdrant-fake-secret" not in forgotten.text
    # Never dialed: forgetting is for a database that cannot answer.
    assert len(fake_db.state.opened) == opened

    assert client.get(f"{_STORES}/{store['id']}", headers=api_key_header).status_code == 404
    for model in (VectorStore, VectorStoreFile, VectorStoreJob):
        assert test_db.execute(select(func.count()).select_from(model)).scalar_one() == 0
    listed = client.get(f"{API_ROOT}/workspaces/{workspace_id}/vector-stores/forgotten", headers=master_key_header)
    assert [r["id"] for r in listed.json()["data"]] == [record["id"]]

    assert (
        client.delete(f"{API_ROOT}/workspaces/{workspace_id}/vector-database", headers=master_key_header).status_code
        == 204
    )
    assert client.post(_forget(workspace_id, store["id"]), headers=master_key_header).status_code == 404


def test_an_api_key_cannot_forget(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    workspace_id = _workspace_of(test_db, api_key_obj)
    _connect(client, master_key_header, workspace_id)
    store = client.post(_STORES, json={}, headers=api_key_header).json()
    assert client.post(_forget(workspace_id, store["id"]), headers=api_key_header).status_code == 401
    assert client.get(f"{_STORES}/{store['id']}", headers=api_key_header).status_code == 200


def test_only_the_stores_own_workspace_admin_may_forget_and_then_the_workspace_can_go(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: FakeDatabases,
    test_db: Session,
    signed_in_member: Callable[..., TenancyUser],
) -> None:
    home = _workspace_of(test_db, api_key_obj)
    second = _second_workspace(test_db)
    # A store in the key's workspace, and one in the second, made by moving the key there and back.
    _connect(client, master_key_header, home)
    home_store = client.post(_STORES, json={}, headers=api_key_header).json()
    _connect(client, master_key_header, second.id)
    key = test_db.get(APIKey, api_key_obj["id"])
    assert key is not None
    key.workspace_id = second.id
    test_db.commit()
    second_store = client.post(_STORES, json={}, headers=api_key_header).json()
    key.workspace_id = home
    test_db.commit()

    fake_db.state.unreachable = True
    workspace_delete = f"{API_ROOT}/workspaces/{second.id}"
    assert client.delete(workspace_delete, headers=master_key_header).status_code == 409

    # An admin of the second workspace alone: the home workspace's store is not theirs to forget.
    admin = signed_in_member(email="second-admin@example.com")
    test_db.add(WorkspaceMember(workspace_id=second.id, user_id=admin.id, role="admin", status="active"))
    test_db.commit()
    refused = client.post(_forget(home, home_store["id"]))
    assert refused.status_code == 404, refused.text
    # Nor through the second workspace's path, which does not hold it.
    assert client.post(_forget(second.id, home_store["id"])).status_code == 404
    assert test_db.get(VectorStore, home_store["id"]) is not None

    forgotten = client.post(_forget(second.id, second_store["id"]))
    assert forgotten.status_code == 200, forgotten.text
    assert forgotten.json()["forgotten_by"] == str(admin.id)
    client.cookies.clear()

    assert (
        client.delete(f"{API_ROOT}/workspaces/{second.id}/vector-database", headers=master_key_header).status_code
        == 204
    )
    deleted = client.delete(workspace_delete, headers=master_key_header)
    assert deleted.status_code == 200, deleted.text
    # The record outlives the workspace it names.
    records = test_db.execute(select(ForgottenVectorStore)).scalars().all()
    assert [(r.workspace_id, r.vector_store_id) for r in records] == [(second.id, second_store["id"])]
