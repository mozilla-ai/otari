"""Who in a workspace reaches a vector store: its creator's keys, everyone once shared, and its managers.

A private store does not exist for anyone else: every route answers 404 and
lists leave it out. Managers see that it exists and may delete or forget it,
and get no route to its files.
"""

from __future__ import annotations

import asyncio
import threading
import uuid
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from sqlmodel import col

from _roster_support import write_member_rows
from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.api.deps.vector_stores import get_vector_database_opener
from gateway.core.config import API_ROOT
from gateway.models.api_keys import APIKey
from gateway.models.tenancy import DashboardSession, OrganizationMember, Workspace, WorkspaceMember
from gateway.models.users import User as BillingUser
from gateway.models.vector_stores import (
    ForgottenVectorStore,
    VectorStore,
    VectorStoreFile,
    VectorStoreJob,
    VectorStoreLeftover,
)
from gateway.repositories.vector_stores import VectorStoreFileRepository, VectorStoreJobRepository
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME, hash_session_token
from gateway.services.secret_box import generate_secret_key
from gateway.services.vector_stores._removals import GIVE_UP_AFTER

from ._lock_waits import until_a_session_waits_on_a_lock
from ._vector_database_fake import FakeDatabases, run_removals
from .conftest import ALL_KEY_SCOPES

_STORES = f"{API_ROOT}/vector_stores"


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


@pytest.fixture
def workspace_id(
    api_key_obj: dict[str, Any],
    test_db: Session,
    client: TestClient,
    master_key_header: dict[str, str],
    fake_db: FakeDatabases,
) -> str:
    """The workspace every key below is made in, connected to the fake database."""
    key = test_db.get(APIKey, api_key_obj["id"])
    assert key is not None
    workspace = str(key.workspace_id)
    connected = client.put(
        f"{API_ROOT}/workspaces/{workspace}/vector-database",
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
    return workspace


def _key(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    user_id: str,
    workspace_id: uuid.UUID | None = None,
) -> dict[str, str]:
    """A key of ``user_id`` with every scope, in the default workspace unless told another."""
    body = {"key_name": f"{user_id}-{uuid.uuid4().hex[:6]}", "user_id": user_id, "scopes": ALL_KEY_SCOPES}
    if workspace_id is not None:
        body["workspace_id"] = str(workspace_id)
    created = client.post(f"{API_ROOT}/keys", json=body, headers=master_key_header)
    assert created.status_code == 200, created.text
    return {next(iter(api_key_header)): f"Bearer {created.json()['key']}"}


def _upload(client: TestClient, headers: dict[str, str]) -> str:
    response = client.post(f"{API_ROOT}/files", headers=headers, files={"file": ("a.txt", b"hello", "text/plain")})
    assert response.status_code == 200, response.text
    file_id: str = response.json()["id"]
    return file_id


def _ids(client: TestClient, headers: dict[str, str]) -> list[str]:
    listed = client.get(_STORES, headers=headers)
    assert listed.status_code == 200, listed.text
    return [store["id"] for store in listed.json()["data"]]


def _assert_answers_as_for_a_missing_store(
    client: TestClient, headers: dict[str, str], store_id: str, method: str, url: str, body: dict[str, Any] | None
) -> None:
    missing = f"vs_{uuid.uuid4().hex}"
    hidden = client.request(method, url, json=body, headers=headers)
    absent = client.request(method, url.replace(store_id, missing), json=body, headers=headers)
    assert (hidden.status_code, absent.status_code) == (404, 404), (method, url, hidden.text, absent.text)
    assert hidden.json() == absent.json(), (method, url)


def _managed(workspace_id: str) -> str:
    return f"{API_ROOT}/workspaces/{workspace_id}/vector-stores"


@pytest.fixture
def people(
    client: TestClient, master_key_header: dict[str, str], api_key_header: dict[str, str]
) -> dict[str, dict[str, str]]:
    """Two keys of Alice's and one of Bob's, all in one workspace."""
    return {
        "alice": _key(client, master_key_header, api_key_header, "alice"),
        "alice_laptop": _key(client, master_key_header, api_key_header, "alice"),
        "bob": _key(client, master_key_header, api_key_header, "bob"),
    }


def test_a_private_store_does_not_exist_for_a_colleague_and_serves_its_creators_other_key(
    client: TestClient, workspace_id: str, people: dict[str, dict[str, str]]
) -> None:
    alice, laptop, bob = people["alice"], people["alice_laptop"], people["bob"]
    created = client.post(_STORES, json={"name": "alice's notes"}, headers=alice)
    assert created.status_code == 200, created.text
    store = created.json()
    assert store["visibility"] == "private"
    file_id = _upload(client, alice)
    assert client.post(f"{_STORES}/{store['id']}/files", json={"file_id": file_id}, headers=alice).status_code == 200
    bobs_file = _upload(client, bob)
    shared = client.post(_STORES, json={"visibility": "workspace"}, headers=bob).json()

    one = f"{_STORES}/{store['id']}"
    for method, url, body in [
        ("GET", one, None),
        ("POST", one, {"name": "taken"}),
        ("DELETE", one, None),
        ("POST", f"{one}/files", {"file_id": bobs_file}),
        ("GET", f"{one}/files", None),
        ("GET", f"{one}/files/{file_id}", None),
        ("POST", f"{one}/files/{file_id}", {"attributes": {"k": "v"}}),
        ("DELETE", f"{one}/files/{file_id}", None),
        ("GET", f"{_STORES}?after={store['id']}", None),
        ("GET", f"{_STORES}?before={store['id']}", None),
    ]:
        _assert_answers_as_for_a_missing_store(client, bob, store["id"], method, url, body)
    assert _ids(client, bob) == [shared["id"]]
    # Newest first, Bob's store leads and only Alice's hidden one follows it: the page must not hint that one does.
    page = client.get(f"{_STORES}?limit=1", headers=bob).json()
    assert ([row["id"] for row in page["data"]], page["has_more"]) == ([shared["id"]], False)

    assert client.get(one, headers=laptop).json()["name"] == "alice's notes"
    assert set(_ids(client, laptop)) == {store["id"], shared["id"]}
    assert [f["id"] for f in client.get(f"{one}/files", headers=laptop).json()["data"]] == [file_id]
    assert client.post(f"{one}/files/{file_id}", json={"attributes": {"k": "v"}}, headers=laptop).status_code == 200


def test_sharing_a_store_and_making_it_private_again(
    client: TestClient, workspace_id: str, people: dict[str, dict[str, str]]
) -> None:
    alice, bob = people["alice"], people["bob"]
    store = client.post(_STORES, json={"name": "handbook"}, headers=alice).json()
    one = f"{_STORES}/{store['id']}"
    assert client.get(one, headers=bob).status_code == 404

    shared = client.post(one, json={"visibility": "workspace"}, headers=alice)
    assert shared.status_code == 200, shared.text
    assert shared.json()["visibility"] == "workspace"
    assert client.get(one, headers=bob).json()["visibility"] == "workspace"
    assert _ids(client, bob) == [store["id"]]
    assert client.post(one, json={"name": "team handbook"}, headers=bob).status_code == 200
    bobs_file = _upload(client, bob)
    assert client.post(f"{one}/files", json={"file_id": bobs_file}, headers=bob).status_code == 200

    # A colleague who reaches the store may not change who reaches it, and nothing in that request is written.
    refused = client.post(one, json={"visibility": "private", "name": "bob's now"}, headers=bob)
    assert refused.status_code == 403, refused.text
    assert client.get(one, headers=alice).json()["name"] == "team handbook"
    # Sending the visibility it already has changes nothing, so anyone who reaches it may.
    assert client.post(one, json={"visibility": "workspace"}, headers=bob).status_code == 200

    alices_file = _upload(client, alice)
    assert client.post(f"{one}/files", json={"file_id": alices_file}, headers=alice).status_code == 200
    # Bob's file would be stranded where he can no longer see or remove it, so the store stays shared.
    blocked = client.post(one, json={"visibility": "private", "name": "mine"}, headers=alice)
    assert blocked.status_code == 409, blocked.text
    assert "Remove those files" in blocked.json()["detail"]
    # Alice can list the store's files anyway, so she is told which to remove, and that hers is not one.
    assert bobs_file in blocked.json()["detail"]
    assert alices_file not in blocked.json()["detail"]
    assert client.get(one, headers=bob).json()["name"] == "team handbook"
    assert client.delete(f"{one}/files/{bobs_file}", headers=bob).status_code == 200

    private = client.post(one, json={"visibility": "private"}, headers=alice)
    assert private.status_code == 200, private.text
    assert private.json()["visibility"] == "private"
    assert client.get(one, headers=bob).status_code == 404
    assert _ids(client, bob) == []
    assert [f["id"] for f in client.get(f"{one}/files", headers=alice).json()["data"]] == [alices_file]


def test_a_store_created_shared_is_reached_by_the_workspace(
    client: TestClient, workspace_id: str, people: dict[str, dict[str, str]]
) -> None:
    store = client.post(_STORES, json={"visibility": "workspace"}, headers=people["alice"]).json()
    assert store["visibility"] == "workspace"
    assert client.get(f"{_STORES}/{store['id']}", headers=people["bob"]).status_code == 200
    assert client.post(_STORES, json={"visibility": "public"}, headers=people["alice"]).status_code == 422


def test_stores_made_before_creators_were_recorded_are_shared_and_nobody_can_make_them_private(
    client: TestClient, workspace_id: str, people: dict[str, dict[str, str]], test_db: Session
) -> None:
    legacy = VectorStore(
        workspace_id=uuid.UUID(workspace_id),
        collection_name="otari_vs_legacy_v1",
        embedding_model="openai:text-embedding-3-small",
        visibility="workspace",
    )
    test_db.add(legacy)
    test_db.commit()
    one = f"{_STORES}/{legacy.id}"
    assert client.get(one, headers=people["bob"]).json()["visibility"] == "workspace"
    assert client.post(one, json={"visibility": "private"}, headers=people["alice"]).status_code == 403


def test_a_key_with_no_user_reaches_shared_stores_only(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    people: dict[str, dict[str, str]],
    test_db: Session,
) -> None:
    created = client.post(
        f"{API_ROOT}/keys", json={"key_name": "nobody's", "scopes": ALL_KEY_SCOPES}, headers=master_key_header
    ).json()
    row = test_db.get(APIKey, created["id"])
    assert row is not None
    row.user_id = None
    test_db.commit()
    nobody = {next(iter(api_key_header)): f"Bearer {created['key']}"}
    private = client.post(_STORES, json={}, headers=people["alice"]).json()
    shared = client.post(_STORES, json={"visibility": "workspace"}, headers=people["alice"]).json()

    refused = client.post(_STORES, json={}, headers=nobody)
    assert refused.status_code == 400, refused.text
    assert "visibility" in refused.json()["detail"]
    own = client.post(_STORES, json={"visibility": "workspace"}, headers=nobody)
    assert own.status_code == 200, own.text
    assert set(_ids(client, nobody)) == {shared["id"], own.json()["id"]}
    assert client.get(f"{_STORES}/{private['id']}", headers=nobody).status_code == 404
    # It created the store but owns nothing, so it is nobody's to make private.
    assert (
        client.post(f"{_STORES}/{own.json()['id']}", json={"visibility": "private"}, headers=nobody).status_code == 403
    )


def test_a_deleted_file_leaves_its_stores_and_no_longer_stands_in_the_way_of_a_switch(
    client: TestClient, workspace_id: str, people: dict[str, dict[str, str]], test_db: Session
) -> None:
    store_id = client.post(_STORES, json={"visibility": "workspace"}, headers=people["alice"]).json()["id"]
    file_id = _upload(client, people["bob"])
    attached = client.post(f"{_STORES}/{store_id}/files", json={"file_id": file_id}, headers=people["bob"])
    assert attached.status_code == 200, attached.text
    refused = client.post(f"{_STORES}/{store_id}", json={"visibility": "private"}, headers=people["alice"])
    assert refused.status_code == 409, refused.text

    assert client.delete(f"{API_ROOT}/files/{file_id}", headers=people["bob"]).status_code == 200

    test_db.expire_all()
    assert test_db.get(VectorStoreFile, (store_id, file_id)) is None
    switched = client.post(f"{_STORES}/{store_id}", json={"visibility": "private"}, headers=people["alice"])
    assert switched.status_code == 200, switched.text


def test_a_refused_switch_names_the_files_in_the_way_and_counts_the_rest(
    client: TestClient, workspace_id: str, people: dict[str, dict[str, str]]
) -> None:
    store_id = client.post(_STORES, json={"visibility": "workspace"}, headers=people["alice"]).json()["id"]
    files = {name: [_upload(client, people[name]) for _ in range(count)] for name, count in (("alice", 1), ("bob", 7))}
    for name, file_ids in files.items():
        for file_id in file_ids:
            body = {"file_id": file_id}
            assert client.post(f"{_STORES}/{store_id}/files", json=body, headers=people[name]).status_code == 200

    detail = client.post(f"{_STORES}/{store_id}", json={"visibility": "private"}, headers=people["alice"]).json()[
        "detail"
    ]

    assert sum(file_id in detail for file_id in files["bob"]) == 5
    assert "2 more" in detail
    assert files["alice"][0] not in detail


def _member(test_db: Session, workspace_id: str, *, role: str) -> uuid.UUID:
    """A new identity in the workspace with ``role``; its billing user id is ``str`` of the returned id."""
    workspace = test_db.get(Workspace, uuid.UUID(workspace_id))
    assert workspace is not None
    seeded = write_member_rows(
        test_db, email=f"{role}-{uuid.uuid4().hex[:6]}@example.com", organization_id=workspace.organization_id
    )
    test_db.add(WorkspaceMember(workspace_id=workspace.id, user_id=seeded.user_id, role=role, status="active"))
    test_db.commit()
    return seeded.user_id


def _sign_in(client: TestClient, test_db: Session, user_id: uuid.UUID) -> None:
    """Make ``client`` carry a dashboard session of ``user_id``."""
    now = datetime.now(UTC)
    token = f"session-{uuid.uuid4().hex}"
    test_db.add(
        DashboardSession(
            token_hash=hash_session_token(token),
            user_id=user_id,
            created_at=now,
            expires_at=now + timedelta(hours=1),
        )
    )
    test_db.commit()
    client.cookies.set(SESSION_COOKIE_NAME, token)


def _member_session(client: TestClient, test_db: Session, workspace_id: str, *, role: str) -> uuid.UUID:
    user_id = _member(test_db, workspace_id, role=role)
    _sign_in(client, test_db, user_id)
    return user_id


def test_managers_see_delete_and_forget_private_stores_but_read_none_of_their_files(
    client: TestClient,
    master_key_header: dict[str, str],
    workspace_id: str,
    people: dict[str, dict[str, str]],
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    alice = people["alice"]
    doomed = client.post(_STORES, json={"name": "alice's notes"}, headers=alice).json()
    client.post(f"{_STORES}/{doomed['id']}/files", json={"file_id": _upload(client, alice)}, headers=alice)
    forgotten = client.post(_STORES, json={"name": "alice's diary"}, headers=alice).json()
    shared = client.post(_STORES, json={"name": "team", "visibility": "workspace"}, headers=people["bob"]).json()

    listed = client.get(_managed(workspace_id), headers=master_key_header)
    assert listed.status_code == 200, listed.text
    by_id = {store["id"]: store for store in listed.json()["data"]}
    assert set(by_id) == {doomed["id"], forgotten["id"], shared["id"]}
    # A private store's name is its creator's to know; a manager decides on its id, size and creator.
    assert {k: by_id[doomed["id"]][k] for k in ("name", "visibility", "created_by", "file_count")} == {
        "name": None,
        "visibility": "private",
        "created_by": "alice",
        "file_count": 1,
    }
    assert by_id[shared["id"]]["name"] == "team"
    page = client.get(f"{_managed(workspace_id)}?limit=1&after={doomed['id']}", headers=master_key_header)
    assert page.status_code == 200, page.text
    # The connection still counts every store, private ones included.
    in_use = client.delete(f"{API_ROOT}/workspaces/{workspace_id}/vector-database", headers=master_key_header)
    assert in_use.status_code == 409
    assert "3 vector store" in in_use.json()["detail"]
    # The store routes take a key, so a manager's credential reaches no store's files.
    assert client.get(f"{_STORES}/{doomed['id']}/files", headers=master_key_header).status_code == 401

    deleted = client.delete(f"{_managed(workspace_id)}/{doomed['id']}", headers=master_key_header)
    assert deleted.status_code == 200, deleted.text
    assert deleted.json() == {"id": doomed["id"], "object": "vector_store.deleted", "deleted": True}
    run_removals(client, fake_db)
    assert f"otari_{doomed['id']}_v1" not in fake_db.state.collections
    assert client.get(f"{_STORES}/{doomed['id']}", headers=alice).status_code == 404
    assert client.delete(f"{_managed(workspace_id)}/{doomed['id']}", headers=master_key_header).status_code == 404

    record = client.post(f"{_managed(workspace_id)}/{forgotten['id']}/forget", headers=master_key_header)
    assert record.status_code == 200, record.text
    # A private store's name stays out of its record too.
    assert record.json()["vector_store_name"] is None
    assert (record.json()["visibility"], record.json()["created_by"]) == ("private", "alice")
    stored = test_db.query(ForgottenVectorStore).one()
    assert (stored.vector_store_name, stored.visibility, stored.created_by) == (None, "private", "alice")


def test_an_ordinary_member_may_not_list_or_delete_the_workspaces_stores(
    client: TestClient, workspace_id: str, people: dict[str, dict[str, str]], test_db: Session
) -> None:
    store = client.post(_STORES, json={}, headers=people["alice"]).json()
    _member_session(client, test_db, workspace_id, role="member")
    assert client.get(_managed(workspace_id)).status_code == 403
    assert client.delete(f"{_managed(workspace_id)}/{store['id']}").status_code == 403
    client.cookies.clear()

    _member_session(client, test_db, workspace_id, role="admin")
    listed = client.get(_managed(workspace_id))
    assert listed.status_code == 200, listed.text
    assert [s["id"] for s in listed.json()["data"]] == [store["id"]]
    assert client.delete(f"{_managed(workspace_id)}/{store['id']}").status_code == 200
    client.cookies.clear()


def test_a_creator_removed_from_the_workspace_leaves_a_private_store_nobody_else_reaches_but_managers_delete(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    people: dict[str, dict[str, str]],
    test_db: Session,
) -> None:
    workspace = test_db.get(Workspace, uuid.UUID(workspace_id))
    assert workspace is not None
    carol = write_member_rows(test_db, email="carol@example.com", organization_id=workspace.organization_id)
    test_db.add(WorkspaceMember(workspace_id=workspace.id, user_id=carol.user_id, role="member", status="active"))
    test_db.commit()
    carols_key = _key(client, master_key_header, api_key_header, str(carol.user_id))
    store = client.post(_STORES, json={"name": "carol's"}, headers=carols_key).json()
    assert store["visibility"] == "private"

    removed = client.delete(f"{API_ROOT}/workspaces/{workspace_id}/members/{carol.user_id}", headers=master_key_header)
    assert removed.status_code == 200, removed.text

    assert client.get(f"{_STORES}/{store['id']}", headers=carols_key).status_code == 401
    assert client.get(f"{_STORES}/{store['id']}", headers=people["bob"]).status_code == 404
    row = test_db.get(VectorStore, store["id"])
    assert row is not None
    test_db.refresh(row)
    assert (row.visibility, row.created_by) == ("private", str(carol.user_id))
    listed = client.get(_managed(workspace_id), headers=master_key_header).json()["data"]
    assert [(s["id"], s["created_by"]) for s in listed] == [(store["id"], str(carol.user_id))]
    assert client.delete(f"{_managed(workspace_id)}/{store['id']}", headers=master_key_header).status_code == 200


def test_a_deleted_creator_leaves_a_private_store_with_no_creator_that_no_key_reaches(
    client: TestClient, workspace_id: str, people: dict[str, dict[str, str]], test_db: Session
) -> None:
    store = client.post(_STORES, json={}, headers=people["alice"]).json()
    # What deleting an account does to its billing user, once its files have moved off it.
    test_db.query(APIKey).filter(APIKey.user_id == "alice").delete()
    test_db.query(BillingUser).filter(BillingUser.user_id == "alice").delete()
    test_db.commit()

    row = test_db.get(VectorStore, store["id"])
    assert row is not None
    test_db.refresh(row)
    assert (row.visibility, row.created_by) == ("private", None)
    assert client.get(f"{_STORES}/{store['id']}", headers=people["bob"]).status_code == 404
    assert _ids(client, people["bob"]) == []


@pytest.mark.parametrize("manager", ["owner", "admin", "master key"])
def test_a_store_left_with_no_creator_is_listed_deleted_and_forgotten_by_each_manager(
    client: TestClient,
    master_key_header: dict[str, str],
    workspace_id: str,
    people: dict[str, dict[str, str]],
    test_db: Session,
    manager: str,
) -> None:
    deleted, forgotten = (client.post(_STORES, json={}, headers=people["alice"]).json()["id"] for _ in range(2))
    test_db.query(APIKey).filter(APIKey.user_id == "alice").delete()
    test_db.query(BillingUser).filter(BillingUser.user_id == "alice").delete()
    test_db.commit()
    headers = master_key_header if manager == "master key" else {}
    if manager != "master key":
        _sign_in(client, test_db, _member(test_db, workspace_id, role=manager))

    listed = client.get(_managed(workspace_id), headers=headers)
    assert listed.status_code == 200, listed.text
    left = {row["id"]: (row["visibility"], row["created_by"]) for row in listed.json()["data"]}
    assert left == {deleted: ("private", None), forgotten: ("private", None)}
    removed = client.delete(f"{_managed(workspace_id)}/{deleted}", headers=headers)
    assert removed.status_code == 200, removed.text
    forgot = client.post(f"{_managed(workspace_id)}/{forgotten}/forget", headers=headers)
    assert forgot.status_code == 200, forgot.text
    assert test_db.query(VectorStore).count() == 0


def test_a_private_stores_forgotten_record_is_shown_to_its_creator_and_managers_only(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    people: dict[str, dict[str, str]],
    test_db: Session,
) -> None:
    carol = _member(test_db, workspace_id, role="member")
    dave = _member(test_db, workspace_id, role="member")
    admin = _member(test_db, workspace_id, role="admin")
    carols_key = _key(client, master_key_header, api_key_header, str(carol))
    private = client.post(_STORES, json={"name": "carol's"}, headers=carols_key).json()
    shared = client.post(_STORES, json={"name": "team", "visibility": "workspace"}, headers=people["bob"]).json()
    records = {}
    for store in (private, shared):
        forgot = client.post(f"{_managed(workspace_id)}/{store['id']}/forget", headers=master_key_header)
        assert forgot.status_code == 200, forgot.text
        records[store["id"]] = forgot.json()["id"]
    forgotten = f"{_managed(workspace_id)}/forgotten"

    def seen_by(user_id: uuid.UUID) -> dict[str, str | None]:
        _sign_in(client, test_db, user_id)
        listed = client.get(forgotten)
        client.cookies.clear()
        assert listed.status_code == 200, listed.text
        return {record["vector_store_id"]: record["created_by"] for record in listed.json()["data"]}

    # Only a manager is told whose a store was.
    assert seen_by(dave) == {shared["id"]: None}
    assert seen_by(carol) == {private["id"]: None, shared["id"]: None}
    assert seen_by(admin) == {private["id"]: str(carol), shared["id"]: "bob"}
    # A cursor naming a record the member may not see is as unknown as one naming nothing.
    _sign_in(client, test_db, dave)
    assert client.get(f"{forgotten}?after={records[private['id']]}").status_code == 404
    client.cookies.clear()
    operator = client.get(f"{API_ROOT}/forgotten-vector-stores", headers=master_key_header)
    assert operator.status_code == 200, operator.text
    assert {record["vector_store_id"] for record in operator.json()["data"]} == {private["id"], shared["id"]}


@pytest.mark.parametrize("removed", ["store", "file"])
def test_a_private_stores_given_up_removal_is_shown_to_its_creator_and_managers_only(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    removed: str,
) -> None:
    carol = _member(test_db, workspace_id, role="member")
    dave = _member(test_db, workspace_id, role="member")
    admin = _member(test_db, workspace_id, role="admin")
    carols_key = _key(client, master_key_header, api_key_header, str(carol))
    private = client.post(_STORES, json={"name": "carol's"}, headers=carols_key).json()
    path = f"{_STORES}/{private['id']}"
    if removed == "file":
        file_id = _upload(client, carols_key)
        assert client.post(f"{path}/files", json={"file_id": file_id}, headers=carols_key).status_code == 200
        test_db.execute(update(VectorStoreJob).where(VectorStoreJob.file_id == file_id).values(attempts=1))
        test_db.commit()
        path = f"{path}/files/{file_id}"
    fake_db.state.unreachable = True
    assert client.delete(path, headers=carols_key).status_code == 200
    run_removals(client, fake_db, later=GIVE_UP_AFTER + timedelta(minutes=1))
    forgotten = f"{_managed(workspace_id)}/forgotten"

    def seen_by(user_id: uuid.UUID) -> list[dict[str, Any]]:
        _sign_in(client, test_db, user_id)
        listed = client.get(forgotten)
        client.cookies.clear()
        assert listed.status_code == 200, listed.text
        records: list[dict[str, Any]] = listed.json()["data"]
        return records

    assert seen_by(dave) == []
    (own,) = seen_by(carol)
    assert (own["vector_store_id"], own["vector_store_name"], own["reason"]) == (private["id"], None, "unreachable")
    (managed,) = seen_by(admin)
    assert (managed["created_by"], managed["visibility"]) == (str(carol), "private")


def test_a_manager_reaches_no_store_of_another_workspace(
    client: TestClient, workspace_id: str, people: dict[str, dict[str, str]], test_db: Session
) -> None:
    home = test_db.get(Workspace, uuid.UUID(workspace_id))
    assert home is not None
    elsewhere = Workspace(name="Elsewhere", organization_id=home.organization_id)
    test_db.add(elsewhere)
    test_db.commit()
    theirs = VectorStore(
        workspace_id=elsewhere.id, collection_name="otari_vs_theirs_v1", embedding_model="openai:text-embedding-3-small"
    )
    test_db.add(theirs)
    test_db.commit()
    ours = client.post(_STORES, json={}, headers=people["alice"]).json()

    # An admin of this workspace only, not of the organization.
    _member_session(client, test_db, workspace_id, role="admin")
    managed = _managed(workspace_id)
    assert client.get(f"{managed}?after={theirs.id}").status_code == 404
    assert client.get(f"{managed}?before={theirs.id}").status_code == 404
    assert client.delete(f"{managed}/{theirs.id}").status_code == 404
    assert client.post(f"{managed}/{theirs.id}/forget").status_code == 404
    assert [s["id"] for s in client.get(managed).json()["data"]] == [ours["id"]]
    client.cookies.clear()
    test_db.expire_all()
    assert test_db.get(VectorStore, theirs.id) is not None


def test_a_managers_delete_answers_at_once_and_its_removal_keeps_the_stores_privacy(
    client: TestClient,
    master_key_header: dict[str, str],
    workspace_id: str,
    people: dict[str, dict[str, str]],
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    alice = people["alice"]
    store = client.post(_STORES, json={"name": "alice's notes"}, headers=alice).json()
    file_id = _upload(client, alice)
    assert client.post(f"{_STORES}/{store['id']}/files", json={"file_id": file_id}, headers=alice).status_code == 200
    fake_db.state.unreachable = True
    deleted = client.delete(f"{_managed(workspace_id)}/{store['id']}", headers=master_key_header)
    assert deleted.status_code == 200, deleted.text

    test_db.expire_all()
    assert test_db.get(VectorStore, store["id"]) is None
    (leftover,) = test_db.execute(select(VectorStoreLeftover)).scalars()
    # A private store's name stays out of what its removal records, for the record a give-up would leave.
    assert (leftover.visibility, leftover.created_by, leftover.vector_store_name) == ("private", "alice", None)


def test_keys_minted_with_no_user_share_the_default_user_and_reach_each_others_private_stores(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    people: dict[str, dict[str, str]],
) -> None:
    def unnamed() -> dict[str, str]:
        created = client.post(
            f"{API_ROOT}/keys",
            json={"key_name": f"unnamed-{uuid.uuid4().hex[:6]}", "scopes": ALL_KEY_SCOPES},
            headers=master_key_header,
        )
        assert created.status_code == 200, created.text
        return {next(iter(api_key_header)): f"Bearer {created.json()['key']}"}

    first, second = unnamed(), unnamed()
    store = client.post(_STORES, json={"name": "scratch"}, headers=first).json()
    assert store["visibility"] == "private"
    assert client.get(f"{_STORES}/{store['id']}", headers=second).json()["name"] == "scratch"
    assert client.get(f"{_STORES}/{store['id']}", headers=people["bob"]).status_code == 404


def test_a_soft_deleted_api_user_keeps_its_private_stores_and_a_recreated_one_reaches_them(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    people: dict[str, dict[str, str]],
    test_db: Session,
) -> None:
    assert client.post(f"{API_ROOT}/users", json={"user_id": "dana"}, headers=master_key_header).status_code == 200
    danas_key = _key(client, master_key_header, api_key_header, "dana")
    store = client.post(_STORES, json={"name": "dana's"}, headers=danas_key).json()

    assert client.delete(f"{API_ROOT}/users/dana", headers=master_key_header).status_code == 204
    assert client.get(f"{_STORES}/{store['id']}", headers=danas_key).status_code == 401
    assert client.get(f"{_STORES}/{store['id']}", headers=people["bob"]).status_code == 404
    row = test_db.get(VectorStore, store["id"])
    assert row is not None
    test_db.refresh(row)
    assert (row.visibility, row.created_by) == ("private", "dana")

    # The same id is the same user again: a key of it reaches what that user created, as it reaches their files.
    assert client.post(f"{API_ROOT}/users", json={"user_id": "dana"}, headers=master_key_header).status_code == 200
    fresh = _key(client, master_key_header, api_key_header, "dana")
    assert client.get(f"{_STORES}/{store['id']}", headers=fresh).json()["name"] == "dana's"


def _race_a_switch_to_private(
    client: TestClient,
    db_session_factory: Callable[[], Session],
    store_id: str,
    request: Callable[[], int],
) -> int:
    """Hold the store as its creator's switch to private does, run ``request`` meanwhile, then switch and commit.

    A check of the lock order: the switch is written straight to the row, so it also goes through on a store that
    holds someone else's file, which the API refuses.

    Returns the status the request answered once it got its turn.
    """
    holder = db_session_factory()
    answered: list[int] = []
    try:
        holder.execute(select(VectorStore).where(VectorStore.id == store_id).with_for_update())
        thread = threading.Thread(target=lambda: answered.append(request()))
        thread.start()
        asyncio.run(until_a_session_waits_on_a_lock(db_session_factory))
        holder.execute(update(VectorStore).where(VectorStore.id == store_id).values(visibility="private"))
        holder.commit()
        thread.join(timeout=30)
    finally:
        holder.close()
    assert answered, "the request never answered"
    return answered[0]


@pytest.fixture
def shared_and_empty(client: TestClient, workspace_id: str, people: dict[str, dict[str, str]]) -> str:
    store_id: str = client.post(_STORES, json={"visibility": "workspace"}, headers=people["alice"]).json()["id"]
    return store_id


@pytest.fixture
def shared_with_bobs_file(client: TestClient, workspace_id: str, people: dict[str, dict[str, str]]) -> tuple[str, str]:
    """A store Alice shared and the id of a file Bob attached to it."""
    store = client.post(_STORES, json={"visibility": "workspace"}, headers=people["alice"]).json()
    attached = _upload(client, people["bob"])
    response = client.post(f"{_STORES}/{store['id']}/files", json={"file_id": attached}, headers=people["bob"])
    assert response.status_code == 200, response.text
    return store["id"], attached


def test_an_attach_that_waits_on_a_switch_to_private_finds_the_store_gone(
    client: TestClient,
    people: dict[str, dict[str, str]],
    shared_and_empty: str,
    db_session_factory: Callable[[], Session],
    test_db: Session,
) -> None:
    store_id = shared_and_empty
    late = _upload(client, people["bob"])
    status = _race_a_switch_to_private(
        client,
        db_session_factory,
        store_id,
        lambda: client.post(f"{_STORES}/{store_id}/files", json={"file_id": late}, headers=people["bob"]).status_code,
    )
    assert status == 404
    assert test_db.get(VectorStoreFile, (store_id, late)) is None


def test_an_attribute_update_locks_the_store_first_so_it_waits_on_a_switch_and_finds_the_store_gone(
    client: TestClient,
    people: dict[str, dict[str, str]],
    shared_with_bobs_file: tuple[str, str],
    db_session_factory: Callable[[], Session],
    test_db: Session,
) -> None:
    store_id, attached = shared_with_bobs_file
    url = f"{_STORES}/{store_id}/files/{attached}"
    status = _race_a_switch_to_private(
        client,
        db_session_factory,
        store_id,
        lambda: client.post(url, json={"attributes": {"k": "v"}}, headers=people["bob"]).status_code,
    )
    assert status == 404
    row = test_db.get(VectorStoreFile, (store_id, attached))
    assert row is not None
    test_db.refresh(row)
    assert not row.attributes


def test_a_removal_locks_the_store_first_so_it_waits_on_a_switch_and_finds_the_store_gone(
    client: TestClient,
    people: dict[str, dict[str, str]],
    shared_with_bobs_file: tuple[str, str],
    db_session_factory: Callable[[], Session],
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    store_id, attached = shared_with_bobs_file
    url = f"{_STORES}/{store_id}/files/{attached}"
    status = _race_a_switch_to_private(
        client, db_session_factory, store_id, lambda: client.delete(url, headers=people["bob"]).status_code
    )
    assert status == 404
    # Nothing was marked or cancelled either: a mark would stop the file's ingestion for good.
    row = test_db.get(VectorStoreFile, (store_id, attached))
    assert row is not None and row.removing_at is None
    assert [job.status for job in test_db.query(VectorStoreJob)] == ["queued"]


def test_a_store_delete_that_waits_on_a_switch_to_private_finds_the_store_gone(
    client: TestClient,
    people: dict[str, dict[str, str]],
    shared_and_empty: str,
    db_session_factory: Callable[[], Session],
    test_db: Session,
) -> None:
    store_id = shared_and_empty
    status = _race_a_switch_to_private(
        client,
        db_session_factory,
        store_id,
        lambda: client.delete(f"{_STORES}/{store_id}", headers=people["bob"]).status_code,
    )
    assert status == 404
    store = test_db.get(VectorStore, store_id)
    assert store is not None and store.removing_at is None


def test_an_admins_own_api_key_does_not_reach_a_members_private_store(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    people: dict[str, dict[str, str]],
    test_db: Session,
) -> None:
    """An admin manages stores from the dashboard session. A key of theirs is a key like any other."""
    store_id = client.post(_STORES, json={}, headers=people["alice"]).json()["id"]
    admins = _key(client, master_key_header, api_key_header, str(_member(test_db, workspace_id, role="admin")))

    assert client.get(f"{_STORES}/{store_id}", headers=admins).status_code == 404
    assert client.get(f"{_STORES}/{store_id}/files", headers=admins).status_code == 404
    assert client.delete(f"{_STORES}/{store_id}", headers=admins).status_code == 404
    assert _ids(client, admins) == []


def test_a_service_key_has_private_stores_of_its_own(
    client: TestClient,
    api_key_header: dict[str, str],
    workspace_id: str,
    people: dict[str, dict[str, str]],
    test_db: Session,
) -> None:
    """It belongs to a user made for it, not to the person who minted it, whose other keys do not reach its stores."""
    admin = _member_session(client, test_db, workspace_id, role="admin")
    # Only an organization's admins may mint one.
    test_db.query(OrganizationMember).filter(col(OrganizationMember.user_id) == admin).update({"role": "admin"})
    test_db.commit()
    minted = []
    for is_service_key in (True, False):
        body = {
            "key_name": "k",
            "workspace_id": workspace_id,
            "scopes": ["vector-stores:read", "vector-stores:write"],
            "is_service_key": is_service_key,
        }
        created = client.post(f"{API_ROOT}/organizations/me/keys", json=body)
        assert created.status_code == 200, created.text
        minted.append({next(iter(api_key_header)): f"Bearer {created.json()['key']}"})
    client.cookies.clear()
    service, admins_own = minted

    created = client.post(_STORES, json={}, headers=service)
    assert created.status_code == 200, created.text
    assert created.json()["visibility"] == "private"
    assert _ids(client, service) == [created.json()["id"]]
    for other in (admins_own, people["bob"]):
        assert client.get(f"{_STORES}/{created.json()['id']}", headers=other).status_code == 404


def test_managers_list_and_delete_stores_with_the_files_api_switched_off(
    client: TestClient,
    master_key_header: dict[str, str],
    workspace_id: str,
    people: dict[str, dict[str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nobody's key reaches a store then, so the managers' routes are the only way left to clean one up."""
    kept = client.post(_STORES, json={}, headers=people["alice"]).json()["id"]
    gone = client.post(_STORES, json={}, headers=people["alice"]).json()["id"]
    monkeypatch.setattr(cast(Any, client.app).state.config, "files_api_enabled", False)

    assert client.get(f"{_STORES}/{kept}", headers=people["alice"]).status_code == 404
    assert client.delete(f"{_managed(workspace_id)}/{gone}", headers=master_key_header).status_code == 200
    listed = client.get(_managed(workspace_id), headers=master_key_header)
    assert listed.status_code == 200, listed.text
    assert listed.json()["object"] == "list"
    assert [row["id"] for row in listed.json()["data"]] == [kept]
    assert client.post(f"{_managed(workspace_id)}/{kept}/forget", headers=master_key_header).status_code == 200


def test_a_shared_store_is_shared_with_its_own_workspace_only(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    people: dict[str, dict[str, str]],
    test_db: Session,
) -> None:
    """To a key in another workspace, its creator's own included, a shared store is as missing as a private one."""
    alice = people["alice"]
    store_id = client.post(_STORES, json={"visibility": "workspace"}, headers=alice).json()["id"]
    one = f"{_STORES}/{store_id}"
    file_id = _upload(client, alice)
    assert client.post(f"{one}/files", json={"file_id": file_id}, headers=alice).status_code == 200
    home = test_db.get(Workspace, uuid.UUID(workspace_id))
    assert home is not None
    elsewhere = Workspace(name="Elsewhere", organization_id=home.organization_id)
    test_db.add(elsewhere)
    test_db.commit()
    for user_id in ("alice", "bob"):
        outside = _key(client, master_key_header, api_key_header, user_id, elsewhere.id)
        theirs = _upload(client, outside)
        for method, url, body in [
            ("GET", one, None),
            ("POST", one, {"name": "taken"}),
            ("DELETE", one, None),
            ("POST", f"{one}/files", {"file_id": theirs}),
            ("GET", f"{one}/files", None),
            ("GET", f"{one}/files/{file_id}", None),
            ("POST", f"{one}/files/{file_id}", {"attributes": {"k": "v"}}),
            ("DELETE", f"{one}/files/{file_id}", None),
            ("GET", f"{_STORES}?after={store_id}", None),
            ("GET", f"{_STORES}?before={store_id}", None),
        ]:
            _assert_answers_as_for_a_missing_store(client, outside, store_id, method, url, body)
        assert _ids(client, outside) == []
    assert client.get(one, headers=people["bob"]).status_code == 200


def test_a_store_marked_by_an_earlier_version_keeps_its_visibility_until_deleted(
    client: TestClient,
    workspace_id: str,
    people: dict[str, dict[str, str]],
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    """A delete that answered 502 before this version left the store marked; deleting it again finishes it."""
    alice, bob = people["alice"], people["bob"]
    store_id = client.post(_STORES, json={"visibility": "workspace"}, headers=alice).json()["id"]
    one = f"{_STORES}/{store_id}"
    test_db.execute(update(VectorStore).where(VectorStore.id == store_id).values(removing_at=datetime.now(UTC)))
    test_db.commit()

    switched = client.post(one, json={"visibility": "private", "name": "mine"}, headers=alice)

    assert switched.status_code == 409, switched.text
    assert "being deleted" in switched.json()["detail"]
    assert client.get(one, headers=bob).json()["name"] is None
    assert client.delete(one, headers=bob).status_code == 200
    assert client.get(one, headers=bob).status_code == 404


def test_a_creator_finishes_the_removal_of_their_file_that_an_earlier_version_left_marked(
    client: TestClient,
    workspace_id: str,
    people: dict[str, dict[str, str]],
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    """The creator's own file never keeps the store from turning private, even while its removal is unfinished."""
    alice, bob = people["alice"], people["bob"]
    store_id = client.post(_STORES, json={"visibility": "workspace"}, headers=alice).json()["id"]
    one = f"{_STORES}/{store_id}"
    file_id = _upload(client, alice)
    assert client.post(f"{one}/files", json={"file_id": file_id}, headers=alice).status_code == 200
    test_db.execute(
        update(VectorStoreFile)
        .where(VectorStoreFile.vector_store_id == store_id, VectorStoreFile.file_id == file_id)
        .values(removing_at=datetime.now(UTC))
    )
    test_db.commit()

    assert client.post(one, json={"visibility": "private"}, headers=alice).status_code == 200

    assert client.delete(f"{one}/files/{file_id}", headers=bob).status_code == 404
    assert client.get(f"{one}/files/{file_id}", headers=alice).status_code == 200
    assert client.delete(f"{one}/files/{file_id}", headers=alice).status_code == 200
    assert client.get(f"{one}/files", headers=alice).json()["data"] == []


@pytest.mark.parametrize(
    ("step", "gone"), [("attach", "user"), ("queue", "key"), ("resume", "user"), ("resume", "key")]
)
def test_a_caller_deleted_while_attaching_to_a_colleagues_store_is_answered_as_any_dead_key(
    client: TestClient,
    people: dict[str, dict[str, str]],
    workspace_id: str,
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
    step: str,
    gone: str,
) -> None:
    alice, bob = people["alice"], people["bob"]
    store_id = client.post(_STORES, json={"visibility": "workspace"}, headers=alice).json()["id"]
    files = f"{_STORES}/{store_id}/files"
    body = {"file_id": _upload(client, bob)}
    if step == "resume":
        assert client.post(files, json=body, headers=bob).status_code == 200
        with db_session_factory() as session:
            # No attaching user, as on an attachment older than that column: nothing else keeps the user here.
            session.execute(update(VectorStoreFile).values(status="failed", attached_by=None))
            session.execute(
                update(VectorStoreJob).values(
                    status="failed", checkpoint={"resumable": True}, api_key_id=None, user_id=None
                )
            )
            session.commit()

    def delete_the_caller() -> None:
        with db_session_factory() as session:
            if gone == "user":
                session.execute(delete(BillingUser).where(BillingUser.user_id == "bob"))
            else:
                session.execute(delete(APIKey).where(APIKey.user_id == "bob"))
            session.commit()

    repository, method = {
        "attach": (VectorStoreFileRepository, "add"),
        "queue": (VectorStoreJobRepository, "enqueue"),
        "resume": (VectorStoreJobRepository, "requeue_kept"),
    }[step]
    write = getattr(repository, method)

    async def write_once_the_caller_is_gone(self: Any, *args: Any, **values: Any) -> Any:
        await asyncio.to_thread(delete_the_caller)
        return await write(self, *args, **values)

    monkeypatch.setattr(repository, method, write_once_the_caller_is_gone)
    refused = client.post(files, json=body, headers=bob)

    after = client.get(files, headers=bob)
    assert (after.status_code, after.json()) == (401, {"detail": "Invalid API key"})
    assert (refused.status_code, refused.json()) == (after.status_code, after.json())
    kept = [row["status"] for row in client.get(files, headers=alice).json()["data"]]
    assert kept == (["failed"] if step == "resume" else [])


def test_a_job_naming_a_store_that_is_not_there_is_not_blamed_on_the_callers_key(
    client: TestClient,
    people: dict[str, dict[str, str]],
    workspace_id: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    alice = people["alice"]
    store_id = client.post(_STORES, json={}, headers=alice).json()["id"]
    body = {"file_id": _upload(client, alice)}
    enqueue = VectorStoreJobRepository.enqueue

    async def for_no_store(self: Any, **values: Any) -> VectorStoreJob:
        return await enqueue(self, **{**values, "vector_store_id": "vs_none"})

    monkeypatch.setattr(VectorStoreJobRepository, "enqueue", for_no_store)
    with pytest.raises(IntegrityError):
        client.post(f"{_STORES}/{store_id}/files", json=body, headers=alice)
