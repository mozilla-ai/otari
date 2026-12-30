"""Forgetting a vector store whose database is gone: who may, what goes, and the record it leaves."""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from sqlmodel import col

from _roster_support import write_member_rows
from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.api.deps.vector_stores import get_vector_database_opener
from gateway.core.config import API_ROOT
from gateway.models.api_keys import APIKey
from gateway.models.tenancy import DashboardSession, Organization, OrganizationMember, Workspace, WorkspaceMember
from gateway.models.tenancy import User as TenancyUser
from gateway.models.vector_stores import (
    ForgottenVectorStore,
    VectorDatabaseConnection,
    VectorStore,
    VectorStoreChunk,
    VectorStoreFile,
    VectorStoreJob,
    VectorStoreReindex,
)
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME, hash_session_token
from gateway.services.secret_box import generate_secret_key
from gateway.services.tenancy.authorization import WorkspaceAccess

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


def _connect(
    client: TestClient, headers: dict[str, str], workspace_id: uuid.UUID, api_base: str = "https://1.1.1.1:6333"
) -> dict[str, Any]:
    response = client.put(
        f"{API_ROOT}/workspaces/{workspace_id}/vector-database",
        json={
            "provider": "qdrant",
            "api_base": api_base,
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


def _count(test_db: Session, model: type) -> int:
    return int(test_db.execute(select(func.count()).select_from(model)).scalar_one())


def test_a_store_whose_database_is_gone_is_forgotten_and_leaves_a_record(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    workspace_id = _workspace_of(test_db, api_key_obj)
    connection = _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333/qdrant")
    # The record never carries an address's query or fragment, whatever the stored address holds.
    stored = test_db.get(VectorDatabaseConnection, uuid.UUID(connection["id"]))
    assert stored is not None
    stored.api_base = "https://1.1.1.1:6333/qdrant?api_key=leak#frag"
    test_db.commit()
    # Shared, so its record keeps its name; a private store's record leaves it out.
    store = client.post(_STORES, json={"name": "handbook", "visibility": "workspace"}, headers=api_key_header).json()
    uploaded = client.post(
        f"{API_ROOT}/files", headers=api_key_header, files={"file": ("a.txt", b"hello", "text/plain")}
    ).json()
    attached = client.post(f"{_STORES}/{store['id']}/files", json={"file_id": uploaded["id"]}, headers=api_key_header)
    assert attached.status_code == 200, attached.text
    test_db.add(
        VectorStoreChunk(vector_store_id=store["id"], file_id=uploaded["id"], index_version=1, chunk_id="c0", ordinal=0)
    )
    row = test_db.get(VectorStore, store["id"])
    assert row is not None
    row.collection_name += "_1a2b3c4d"
    row.next_index_version = 2
    test_db.add(
        VectorStoreReindex(
            vector_store_id=row.id,
            workspace_id=row.workspace_id,
            from_index_version=1,
            from_collection=row.collection_name,
            from_embedding_model=row.embedding_model,
            to_index_version=2,
            to_collection=f"otari_{row.id}_v2_1a2b3c4d",
            to_embedding_model="openai:text-embedding-3-large",
        )
    )
    test_db.commit()
    for model in (VectorStore, VectorStoreFile, VectorStoreJob, VectorStoreChunk):
        assert _count(test_db, model) == 1, model

    fake_db.state.unreachable = True
    opened = len(fake_db.state.opened)

    forgotten = client.post(_forget(workspace_id, store["id"]), headers=master_key_header)
    assert forgotten.status_code == 200, forgotten.text
    record = forgotten.json()
    assert record["vector_store_id"] == store["id"]
    assert record["vector_store_name"] == "handbook"
    assert record["connection_id"] == connection["id"]
    assert record["provider"] == "qdrant"
    assert record["api_base"] == "https://1.1.1.1:6333/qdrant"
    assert "leak" not in forgotten.text
    assert record["collection_names"] == [f"otari_{store['id']}_v{version}_1a2b3c4d" for version in (1, 2)]
    assert record["forgotten_by"]
    assert "qdrant-fake-secret" not in forgotten.text
    # Never dialed: forgetting is for a database that cannot answer.
    assert len(fake_db.state.opened) == opened

    assert client.get(f"{_STORES}/{store['id']}", headers=api_key_header).status_code == 404
    for model in (VectorStore, VectorStoreFile, VectorStoreJob, VectorStoreChunk):
        assert _count(test_db, model) == 0, model
    # The file itself stays in the Files API.
    assert client.get(f"{API_ROOT}/files/{uploaded['id']}", headers=api_key_header).status_code == 200
    listed = client.get(f"{API_ROOT}/workspaces/{workspace_id}/vector-stores/forgotten", headers=master_key_header)
    assert [r["id"] for r in listed.json()["data"]] == [record["id"]]

    assert (
        client.delete(f"{API_ROOT}/workspaces/{workspace_id}/vector-database", headers=master_key_header).status_code
        == 204
    )
    assert client.post(_forget(workspace_id, store["id"]), headers=master_key_header).status_code == 404


def test_a_store_on_the_deployments_database_is_never_forgotten(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = cast(Any, client.app).state.config
    monkeypatch.setattr(config, "vector_store_database_provider", "qdrant")
    monkeypatch.setattr(config, "vector_store_database_url", "http://qdrant.internal:6333")
    monkeypatch.setattr(config, "vector_store_default_embedding_model", "openai:text-embedding-3-small")
    store = client.post(_STORES, json={}, headers=api_key_header).json()

    refused = client.post(_forget(_workspace_of(test_db, api_key_obj), store["id"]), headers=master_key_header)
    assert refused.status_code == 409
    assert "delete it instead" in refused.json()["detail"]
    assert test_db.get(VectorStore, store["id"]) is not None
    assert _count(test_db, ForgottenVectorStore) == 0


def test_a_second_forget_waiting_on_the_first_finds_the_store_gone(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    workspace_id = _workspace_of(test_db, api_key_obj)
    _connect(client, master_key_header, workspace_id)
    store_id = client.post(_STORES, json={}, headers=api_key_header).json()["id"]

    # Stand in for the first forget: hold the store's row, then delete it.
    held = test_db.execute(select(VectorStore).where(VectorStore.id == store_id).with_for_update()).scalar_one()
    answers: list[int] = []
    second = threading.Thread(
        target=lambda: answers.append(
            client.post(_forget(workspace_id, store_id), headers=master_key_header).status_code
        )
    )
    second.start()
    time.sleep(1.0)
    assert second.is_alive(), "the second forget should wait on the row lock"
    test_db.delete(held)
    test_db.commit()
    second.join(timeout=15)
    assert answers == [404]
    assert _count(test_db, ForgottenVectorStore) == 0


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


def _sign_in(client: TestClient, test_db: Session, *, email: str, organization_id: uuid.UUID) -> TenancyUser:
    seeded = write_member_rows(test_db, email=email, organization_id=organization_id)
    identity = test_db.get(TenancyUser, seeded.user_id)
    assert identity is not None
    now = datetime.now(UTC)
    identity.email_verified_at = now
    token = f"session-{uuid.uuid4().hex}"
    test_db.add(
        DashboardSession(
            token_hash=hash_session_token(token),
            user_id=identity.id,
            created_at=now,
            expires_at=now + timedelta(hours=1),
        )
    )
    test_db.commit()
    client.cookies.set(SESSION_COOKIE_NAME, token)
    return identity


def test_a_member_reads_the_records_but_may_not_forget_and_outsiders_read_nothing(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    home = _workspace_of(test_db, api_key_obj)
    _connect(client, master_key_header, home)
    kept = client.post(_STORES, json={}, headers=api_key_header).json()
    # Shared, so its record is every member's to read.
    gone = client.post(_STORES, json={"visibility": "workspace"}, headers=api_key_header).json()
    assert client.post(_forget(home, gone["id"]), headers=master_key_header).status_code == 200
    listing = f"{API_ROOT}/workspaces/{home}/vector-stores/forgotten"
    home_organization = test_db.get(Workspace, home)
    assert home_organization is not None

    member = _sign_in(
        client, test_db, email="plain-member@example.com", organization_id=home_organization.organization_id
    )
    test_db.add(WorkspaceMember(workspace_id=home, user_id=member.id, role="member", status="active"))
    test_db.commit()
    assert client.post(_forget(home, kept["id"])).status_code == 403
    read = client.get(listing)
    assert read.status_code == 200, read.text
    assert [r["vector_store_id"] for r in read.json()["data"]] == [gone["id"]]
    client.cookies.clear()

    # In the organization, but not in the workspace.
    _sign_in(client, test_db, email="not-in-workspace@example.com", organization_id=home_organization.organization_id)
    assert client.get(listing).status_code == 404
    client.cookies.clear()

    # Another organization altogether.
    other = Organization(name="Other", slug=f"other-{uuid.uuid4().hex[:8]}")
    test_db.add(other)
    test_db.commit()
    test_db.add(Workspace(name="Theirs", organization_id=other.id))
    test_db.commit()
    _sign_in(client, test_db, email="other-org@example.com", organization_id=other.id)
    assert client.get(listing).status_code == 404
    assert client.get(f"{API_ROOT}/forgotten-vector-stores").status_code == 403
    client.cookies.clear()
    assert test_db.get(VectorStore, kept["id"]) is not None


def test_the_operator_lists_every_record_in_pages_even_a_deleted_workspaces(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    home = _workspace_of(test_db, api_key_obj)
    _connect(client, master_key_header, home)
    ids = []
    for _ in range(3):
        store_id = client.post(_STORES, json={}, headers=api_key_header).json()["id"]
        ids.append(client.post(_forget(home, store_id), headers=master_key_header).json()["id"])
    # A record whose workspace is gone: its id names no workspace any more.
    test_db.add(
        ForgottenVectorStore(
            workspace_id=uuid.uuid4(),
            vector_store_id="vs_gone",
            provider="qdrant",
            collection_names=["otari_vs_gone_v1"],
            forgotten_by="someone",
        )
    )
    test_db.commit()

    everything = f"{API_ROOT}/forgotten-vector-stores"
    first = client.get(everything, params={"limit": 2, "order": "asc"}, headers=master_key_header).json()
    assert [r["id"] for r in first["data"]] == ids[:2]
    assert first["has_more"] is True
    rest = client.get(
        everything, params={"limit": 2, "order": "asc", "after": first["last_id"]}, headers=master_key_header
    ).json()
    assert [r["vector_store_id"] for r in rest["data"]][-1] == "vs_gone"
    assert len(rest["data"]) == 2
    assert rest["has_more"] is False

    only_home = client.get(everything, params={"workspace_id": str(home)}, headers=master_key_header).json()
    assert sorted(r["id"] for r in only_home["data"]) == sorted(ids)
    assert client.get(everything, headers=api_key_header).status_code == 401

    workspace_page = client.get(
        f"{API_ROOT}/workspaces/{home}/vector-stores/forgotten", params={"limit": 2}, headers=master_key_header
    ).json()
    assert len(workspace_page["data"]) == 2
    assert workspace_page["has_more"] is True
    assert client.get(everything, params={"after": "not-a-uuid"}, headers=master_key_header).status_code == 404


_DEMOTED = {"role": "member"}


def _demoted_at_the_locked_recheck(
    monkeypatch: pytest.MonkeyPatch,
    session_factory: Callable[[], Session],
    user_id: uuid.UUID,
    revocation: dict[str, str] | None = _DEMOTED,
) -> None:
    """Revoke ``user_id``'s management (None removes the membership) after the first check passed, just before the
    write's own recheck."""
    original = WorkspaceAccess.lock_and_recheck_management

    async def demote_first(self: WorkspaceAccess, **ids: Any) -> None:
        session = session_factory()
        try:
            membership = session.query(OrganizationMember).filter(col(OrganizationMember.user_id) == user_id)
            if revocation is None:
                membership.delete()
            else:
                membership.update(cast(Any, revocation))
            session.commit()
        finally:
            session.close()
        await original(self, **ids)

    monkeypatch.setattr(WorkspaceAccess, "lock_and_recheck_management", demote_first)


def test_an_admin_demoted_mid_request_does_not_remove_the_connection(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: FakeDatabases,
    test_db: Session,
    db_session_factory: Callable[[], Session],
    signed_in_member: Callable[..., TenancyUser],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = _workspace_of(test_db, api_key_obj)
    _connect(client, master_key_header, home)
    admin = signed_in_member(email="soon-member@example.com", role="admin")
    _demoted_at_the_locked_recheck(monkeypatch, db_session_factory, admin.id)

    refused = client.delete(f"{API_ROOT}/workspaces/{home}/vector-database")

    assert refused.status_code == 403, refused.text
    test_db.expire_all()
    assert test_db.query(VectorDatabaseConnection).filter(VectorDatabaseConnection.workspace_id == home).count() == 1


def test_an_admin_demoted_mid_request_does_not_forget_the_store(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: FakeDatabases,
    test_db: Session,
    db_session_factory: Callable[[], Session],
    signed_in_member: Callable[..., TenancyUser],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = _workspace_of(test_db, api_key_obj)
    _connect(client, master_key_header, home)
    store = client.post(_STORES, json={}, headers=api_key_header).json()
    fake_db.state.unreachable = True
    admin = signed_in_member(email="soon-member@example.com", role="admin")
    _demoted_at_the_locked_recheck(monkeypatch, db_session_factory, admin.id)

    refused = client.post(_forget(home, store["id"]))

    assert refused.status_code == 403, refused.text
    test_db.expire_all()
    assert test_db.get(VectorStore, store["id"]) is not None
    assert test_db.execute(select(func.count()).select_from(ForgottenVectorStore)).scalar_one() == 0


@pytest.mark.parametrize(
    "revocation", [_DEMOTED, {"status": "suspended"}, None], ids=["demoted", "suspended", "removed"]
)
def test_an_admin_who_stops_managing_mid_request_does_not_delete_the_store(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    fake_db: FakeDatabases,
    test_db: Session,
    db_session_factory: Callable[[], Session],
    signed_in_member: Callable[..., TenancyUser],
    monkeypatch: pytest.MonkeyPatch,
    revocation: dict[str, str] | None,
) -> None:
    """Refused before the mark: a store marked by someone who no longer manages it has lost its ingestion already."""
    home = _workspace_of(test_db, api_key_obj)
    _connect(client, master_key_header, home)
    store = client.post(_STORES, json={}, headers=api_key_header).json()
    uploaded = client.post(
        f"{API_ROOT}/files", headers=api_key_header, files={"file": ("a.txt", b"hello", "text/plain")}
    ).json()
    attached = client.post(f"{_STORES}/{store['id']}/files", json={"file_id": uploaded["id"]}, headers=api_key_header)
    assert attached.status_code == 200, attached.text
    admin = signed_in_member(email="soon-gone@example.com", role="admin")
    _demoted_at_the_locked_recheck(monkeypatch, db_session_factory, admin.id, revocation)
    opened = len(fake_db.state.opened)

    refused = client.delete(f"{API_ROOT}/workspaces/{home}/vector-stores/{store['id']}")

    assert refused.status_code == 403, refused.text
    test_db.expire_all()
    kept = test_db.get(VectorStore, store["id"])
    assert kept is not None and kept.removing_at is None
    assert test_db.execute(select(VectorStoreJob.status)).scalars().all() == ["queued"]
    assert len(fake_db.state.opened) == opened
