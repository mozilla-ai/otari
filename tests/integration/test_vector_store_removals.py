"""What the worker does with a removal it cannot finish, and every way a file stops being served reaching its stores."""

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
from sqlalchemy import create_engine, delete, func, select, text, update
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session

from any_vector import Point, ProviderError
from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.adapters.provider_file_adapter import AnyLlmProviderFiles
from gateway.api.deps import build_file_service
from gateway.api.deps.vector_stores import get_vector_database_opener
from gateway.core.config import API_ROOT
from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work
from gateway.models.api_keys import APIKey
from gateway.models.files import FileObject
from gateway.models.vector_stores import (
    ForgottenVectorStore,
    VectorDatabaseConnection,
    VectorStore,
    VectorStoreFile,
    VectorStoreJob,
    VectorStoreLeftover,
    VectorStoreRemovalDatabase,
)
from gateway.repositories.vector_stores import VectorStoreRepositories
from gateway.repositories.vector_stores.vector_database_connection_repository import (
    VectorDatabaseConnectionRepository,
)
from gateway.repositories.vector_stores.vector_store_leftover_repository import VectorStoreLeftoverRepository
from gateway.services.files import FileBackends
from gateway.services.secret_box import generate_secret_key
from gateway.services.vector_stores import VectorStoreCreators, VectorStoreRemovals
from gateway.services.vector_stores import _removals as _removals_module
from gateway.services.vector_stores._idle import work_queued
from gateway.services.vector_stores._removals import GIVE_UP_AFTER

from ._lock_waits import until_a_session_waits_on_a_lock
from ._vector_database_fake import FakeDatabases, run_removals, run_removals_to_the_end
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
    api_key_obj: dict[str, Any], test_db: Session, client: TestClient, master_key_header: dict[str, str]
) -> str:
    key = test_db.get(APIKey, api_key_obj["id"])
    assert key is not None and key.workspace_id is not None
    return str(key.workspace_id)


def _connect(client: TestClient, headers: dict[str, str], workspace_id: str, api_base: str) -> None:
    body = {
        "provider": "qdrant",
        "api_base": api_base,
        "api_key": "qdrant-fake-secret-1234",
        "default_embedding_model": "openai:text-embedding-3-small",
        "default_embedding_dimension": 8,
    }
    response = client.put(f"{API_ROOT}/workspaces/{workspace_id}/vector-database", json=body, headers=headers)
    assert response.status_code == 200, response.text


def _attached_file(
    client: TestClient, headers: dict[str, str], test_db: Session, fake_db: FakeDatabases
) -> tuple[str, str, str]:
    """A store holding one file a worker has started on, with one chunk of it in the database."""
    store_id = client.post(_STORES, json={}, headers=headers).json()["id"]
    uploaded = client.post(f"{API_ROOT}/files", headers=headers, files={"file": ("a.txt", b"hello", "text/plain")})
    file_id = uploaded.json()["id"]
    attached = client.post(f"{_STORES}/{store_id}/files", json={"file_id": file_id}, headers=headers)
    assert attached.status_code == 200, attached.text
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    job.attempts = 1
    test_db.commit()
    generation = str(job.generation)
    fake_db.state.collections[f"otari_{store_id}_v1"]["c1"] = Point(
        id="c1", vector=[0.1] * 8, metadata={"file_id": file_id, "ingestion_id": generation}
    )
    return store_id, file_id, generation


def _leftovers(test_db: Session) -> list[VectorStoreLeftover]:
    test_db.expire_all()
    return list(test_db.execute(select(VectorStoreLeftover)).scalars())


def _given_up(test_db: Session) -> list[ForgottenVectorStore]:
    test_db.expire_all()
    return list(test_db.execute(select(ForgottenVectorStore)).scalars())


def test_a_removal_failing_for_a_day_is_given_up_and_listed_with_the_forgotten_stores(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id, file_id, generation = _attached_file(client, api_key_header, test_db, fake_db)
    fake_db.state.unreachable = True
    assert client.delete(f"{_STORES}/{store_id}/files/{file_id}", headers=api_key_header).status_code == 200

    assert run_removals(client, fake_db, later=GIVE_UP_AFTER - timedelta(minutes=1)) == 1
    assert _given_up(test_db) == []
    assert run_removals(client, fake_db, later=GIVE_UP_AFTER + timedelta(minutes=1)) == 1

    assert _leftovers(test_db) == []
    listed = client.get(f"{API_ROOT}/workspaces/{workspace_id}/vector-stores/forgotten", headers=master_key_header)
    assert listed.status_code == 200, listed.text
    (record,) = listed.json()["data"]
    assert record["vector_store_id"] == store_id
    assert (record["file_id"], record["generations"], record["reason"]) == (file_id, [generation], "unreachable")
    assert record["forgotten_by"] == "otari"
    assert record["collection_names"] == [f"otari_{store_id}_v1"]
    assert "qdrant-fake-secret" not in listed.text


def _kept(test_db: Session) -> list[VectorStoreRemovalDatabase]:
    test_db.expire_all()
    return list(test_db.execute(select(VectorStoreRemovalDatabase)).scalars())


def _connection_url(workspace_id: str) -> str:
    return f"{API_ROOT}/workspaces/{workspace_id}/vector-database"


def test_a_deleted_connection_is_gone_at_once_and_kept_only_for_its_removals(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id, file_id, _ = _attached_file(client, api_key_header, test_db, fake_db)
    collection = f"otari_{store_id}_v1"
    assert client.delete(f"{_STORES}/{store_id}/files/{file_id}", headers=api_key_header).status_code == 200
    assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    removed = client.delete(_connection_url(workspace_id), headers=master_key_header)
    assert removed.status_code in (200, 204), removed.text

    # Gone from the API at once, and a new connection can be made straight away.
    assert client.get(_connection_url(workspace_id), headers=master_key_header).status_code == 404
    assert client.post(f"{_connection_url(workspace_id)}/test", headers=master_key_header).status_code == 404
    _connect(client, master_key_header, workspace_id, "https://8.8.8.8:6333")
    (kept,) = _kept(test_db)
    assert kept.api_base == "https://1.1.1.1:6333"
    assert kept.encrypted_api_key is not None
    assert "qdrant-fake-secret" not in kept.encrypted_api_key
    assert {row.kept_database_id for row in _leftovers(test_db)} == {kept.id}

    opened = len(fake_db.state.opened)
    run_removals_to_the_end(client, fake_db)
    used = fake_db.state.opened[opened:]
    assert used
    assert {(database.api_base, database.api_key) for database in used} == {
        ("https://1.1.1.1:6333", "qdrant-fake-secret-1234")
    }
    assert collection not in fake_db.state.collections
    assert _leftovers(test_db) == []
    assert _given_up(test_db) == []
    assert _kept(test_db) == []


def test_a_re_pointed_connection_s_removals_go_to_the_database_it_left(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id, _, _ = _attached_file(client, api_key_header, test_db, fake_db)
    assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    _connect(client, master_key_header, workspace_id, "https://8.8.8.8:6333")

    opened = len(fake_db.state.opened)
    run_removals_to_the_end(client, fake_db)
    assert {database.api_base for database in fake_db.state.opened[opened:]} == {"https://1.1.1.1:6333"}
    assert f"otari_{store_id}_v1" not in fake_db.state.collections
    assert _kept(test_db) == []
    connection = client.get(_connection_url(workspace_id), headers=master_key_header).json()
    assert connection["api_base"] == "https://8.8.8.8:6333"


def test_kept_credentials_survive_restarts_and_go_when_the_last_removal_is_given_up(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id, file_id, _ = _attached_file(client, api_key_header, test_db, fake_db)
    fake_db.state.unreachable = True
    assert client.delete(f"{_STORES}/{store_id}/files/{file_id}", headers=api_key_header).status_code == 200
    assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    assert client.delete(_connection_url(workspace_id), headers=master_key_header).status_code in (200, 204)

    # Each pass is a new worker, as after a restart: the kept record is still there for the next.
    for later in (timedelta(0), timedelta(minutes=2), timedelta(hours=3)):
        run_removals(client, fake_db, later=later)
        assert len(_kept(test_db)) == 1
    run_removals(client, fake_db, later=GIVE_UP_AFTER + timedelta(minutes=1))

    assert _leftovers(test_db) == []
    assert {(record.file_id, record.reason) for record in _given_up(test_db)} == {
        (file_id, "unreachable"),
        (None, "unreachable"),
    }
    assert _kept(test_db) == []


def test_a_connection_deleted_with_no_removal_waiting_keeps_nothing(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id, _, _ = _attached_file(client, api_key_header, test_db, fake_db)
    assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    run_removals_to_the_end(client, fake_db)
    assert client.delete(_connection_url(workspace_id), headers=master_key_header).status_code in (200, 204)
    assert _kept(test_db) == []


def test_deleting_a_file_through_the_files_api_removes_it_from_its_stores_and_its_chunks(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id, file_id, _ = _attached_file(client, api_key_header, test_db, fake_db)

    assert client.delete(f"{API_ROOT}/files/{file_id}", headers=api_key_header).status_code == 200

    test_db.expire_all()
    assert test_db.get(VectorStoreFile, (store_id, file_id)) is None
    listed = client.get(f"{_STORES}/{store_id}/files", headers=api_key_header)
    assert listed.json()["data"] == []
    (leftover,) = _leftovers(test_db)
    assert leftover.file_id == file_id
    run_removals_to_the_end(client, fake_db)
    assert fake_db.state.collections[f"otari_{store_id}_v1"] == {}
    assert _leftovers(test_db) == []


def test_attaching_a_file_and_removing_it_or_its_store_each_wake_the_idle_workers_once_committed(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    engine = test_db.get_bind()
    seen: list[tuple[int, int]] = []

    def look() -> None:
        with Session(engine) as session:
            jobs, leftovers = (
                session.execute(select(func.count()).select_from(table)).scalar_one()
                for table in (VectorStoreJob, VectorStoreLeftover)
            )
        seen.append((jobs, leftovers))

    monkeypatch.setattr(work_queued, "raise_", look)
    store_id, file_id, _ = _attached_file(client, api_key_header, test_db, fake_db)
    assert client.delete(f"{_STORES}/{store_id}/files/{file_id}", headers=api_key_header).status_code == 200
    assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200

    assert seen[0][0] == 1
    assert [leftovers for _jobs, leftovers in seen] == [0, 1, 2]


def test_an_expired_file_leaves_its_stores_when_the_file_sweep_takes_it(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    test_config: Any,
    tmp_path: Path,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id, file_id, _ = _attached_file(client, api_key_header, test_db, fake_db)
    test_db.query(FileObject).filter(FileObject.id == file_id).update(
        {"expires_at": datetime.now(UTC) - timedelta(hours=1)}
    )
    test_db.commit()

    async def sweep() -> int:
        engine = create_async_engine(make_url(test_config.database_url).set(drivername="postgresql+asyncpg"))
        try:
            async with async_sessionmaker(engine)() as db:
                backends = FileBackends(storage=LocalDirFileStore(str(tmp_path)), provider_files=AnyLlmProviderFiles())
                batch = await build_file_service(UnitOfWork(db), backends, test_config).sweep(batch_size=10)
                return batch.reclaimed
        finally:
            await engine.dispose()

    assert asyncio.run(sweep()) == 1

    test_db.expire_all()
    assert test_db.get(VectorStoreFile, (store_id, file_id)) is None
    (leftover,) = _leftovers(test_db)
    assert leftover.file_id == file_id
    run_removals_to_the_end(client, fake_db)
    assert fake_db.state.collections[f"otari_{store_id}_v1"] == {}


def test_of_two_workers_taking_one_removal_one_wins_and_a_stalled_one_records_nothing(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id, file_id, _ = _attached_file(client, api_key_header, test_db, fake_db)
    assert client.delete(f"{_STORES}/{store_id}/files/{file_id}", headers=api_key_header).status_code == 200
    now = datetime.now(UTC)
    held = timedelta(minutes=5)

    async def claim(at: datetime) -> tuple[uuid.UUID, int] | None:
        async with create_unit_of_work() as uow, uow:
            rows = await VectorStoreRepositories.on(uow).leftovers.claim_due(at, held_until=lambda _: at + held)
            return (rows[0].id, rows[0].attempts) if rows else None

    async def finish(leftover_id: uuid.UUID, attempt: int) -> bool:
        async with create_unit_of_work() as uow, uow:
            return await VectorStoreRepositories.on(uow).leftovers.finish(leftover_id, attempt) is not None

    async def settle(leftover_id: uuid.UUID, attempt: int) -> bool:
        async with create_unit_of_work() as uow, uow:
            return await VectorStoreRepositories.on(uow).leftovers.settle(
                leftover_id, attempt, {"deleted_once": True, "run_after": now + timedelta(hours=1)}
            )

    portal = client.portal
    assert portal is not None
    first = portal.call(claim, now)
    assert first is not None
    # A second worker meanwhile finds nothing due.
    assert portal.call(claim, now) is None
    # The first stalls past its hold; another takes the record over and records the first delete.
    second = portal.call(claim, now + held + timedelta(seconds=1))
    assert second is not None and second[1] == first[1] + 1
    assert portal.call(settle, *second) is True
    third = portal.call(claim, now + timedelta(hours=2))
    assert third is not None

    # Whatever the stalled worker and the one it lost to record now changes nothing.
    assert portal.call(finish, *first) is False
    assert portal.call(settle, *first) is False
    assert portal.call(finish, *second) is False
    (leftover,) = _leftovers(test_db)
    assert leftover.attempts == third[1]
    assert portal.call(finish, *third) is True
    assert _leftovers(test_db) == []


def test_the_attachments_of_more_files_than_one_statement_can_name_are_all_found(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id, file_id, _ = _attached_file(client, api_key_header, test_db, fake_db)
    file_ids = [f"file-{n}" for n in range(40_000)] + [file_id]

    async def found() -> list[tuple[str, str]]:
        async with create_unit_of_work() as uow, uow:
            return await VectorStoreRepositories.on(uow).files.attachments_of(file_ids)

    portal = client.portal
    assert portal is not None
    assert portal.call(found) == [(store_id, file_id)]


def _leaving_workspace(
    client: TestClient, master_key_header: dict[str, str], api_key_header: dict[str, str]
) -> tuple[str, dict[str, str], str]:
    workspace = client.post(f"{API_ROOT}/workspaces", json={"name": "Leaving"}, headers=master_key_header).json()
    _connect(client, master_key_header, workspace["id"], "https://1.1.1.1:6333/base")
    body = {"key_name": "leaving", "workspace_id": workspace["id"], "scopes": ALL_KEY_SCOPES}
    minted = client.post(f"{API_ROOT}/keys", json=body, headers=master_key_header)
    assert minted.status_code == 200, minted.text
    return workspace["id"], {next(iter(api_key_header)): f"Bearer {minted.json()['key']}"}, minted.json()["id"]


def _delete_workspace(
    client: TestClient, master_key_header: dict[str, str], test_db: Session, workspace_id: str, key_id: str
) -> None:
    # What else the workspace held goes first: only the vector stores are this test's.
    test_db.execute(delete(FileObject).where(FileObject.workspace_id == uuid.UUID(workspace_id)))
    test_db.execute(delete(APIKey).where(APIKey.id == key_id))
    test_db.commit()
    deleted = client.delete(f"{API_ROOT}/workspaces/{workspace_id}", headers=master_key_header)
    assert deleted.status_code == 200, deleted.text


def test_a_deleted_workspace_s_removals_are_carried_out_on_its_kept_database(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    workspace_id, headers, key_id = _leaving_workspace(client, master_key_header, api_key_header)
    store_id, file_id, _ = _attached_file(client, headers, test_db, fake_db)
    assert client.delete(f"{_STORES}/{store_id}/files/{file_id}", headers=headers).status_code == 200
    assert client.delete(f"{_STORES}/{store_id}", headers=headers).status_code == 200
    _delete_workspace(client, master_key_header, test_db, workspace_id, key_id)
    assert len(_kept(test_db)) == 1

    run_removals_to_the_end(client, fake_db)
    assert f"otari_{store_id}_v1" not in fake_db.state.collections
    assert _leftovers(test_db) == []
    assert _given_up(test_db) == []
    assert _kept(test_db) == []


def test_a_deleted_workspace_s_removals_given_up_are_listed_for_the_operator_with_the_server(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    workspace_id, headers, key_id = _leaving_workspace(client, master_key_header, api_key_header)
    store_id, file_id, _ = _attached_file(client, headers, test_db, fake_db)
    fake_db.state.unreachable = True
    assert client.delete(f"{_STORES}/{store_id}/files/{file_id}", headers=headers).status_code == 200
    assert client.delete(f"{_STORES}/{store_id}", headers=headers).status_code == 200
    assert {(row.provider, row.api_base) for row in _leftovers(test_db)} == {("qdrant", "https://1.1.1.1:6333/base")}
    _delete_workspace(client, master_key_header, test_db, workspace_id, key_id)

    run_removals(client, fake_db)
    run_removals(client, fake_db, later=GIVE_UP_AFTER + timedelta(minutes=1))
    assert _leftovers(test_db) == []
    assert _kept(test_db) == []
    listed = client.get(
        f"{API_ROOT}/forgotten-vector-stores", params={"workspace_id": workspace_id}, headers=master_key_header
    )
    assert listed.status_code == 200, listed.text
    records = listed.json()["data"]
    assert {(record["file_id"], record["reason"]) for record in records} == {
        (file_id, "unreachable"),
        (None, "unreachable"),
    }
    assert {(record["provider"], record["api_base"]) for record in records} == {("qdrant", "https://1.1.1.1:6333/base")}


def test_the_files_of_one_store_are_deleted_in_one_call(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id, first, _ = _attached_file(client, api_key_header, test_db, fake_db)
    others = []
    for _ in range(2):
        uploaded = client.post(
            f"{API_ROOT}/files", headers=api_key_header, files={"file": ("b.txt", b"hi", "text/plain")}
        )
        file_id = uploaded.json()["id"]
        client.post(f"{_STORES}/{store_id}/files", json={"file_id": file_id}, headers=api_key_header)
        job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
        job.attempts = 1
        test_db.commit()
        fake_db.state.collections[f"otari_{store_id}_v1"][file_id] = Point(
            id=file_id, vector=[0.1] * 8, metadata={"file_id": file_id, "ingestion_id": str(job.generation)}
        )
        others.append(file_id)
    for file_id in (first, *others):
        assert client.delete(f"{_STORES}/{store_id}/files/{file_id}", headers=api_key_header).status_code == 200

    assert run_removals(client, fake_db) == 1
    assert len(fake_db.state.filtered_deletes) == 1
    assert fake_db.state.collections[f"otari_{store_id}_v1"] == {}
    assert all(row.deleted_once for row in _leftovers(test_db))


def test_an_unexpected_failure_is_retried_with_growing_waits_and_given_up_after_a_day(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id, file_id, _ = _attached_file(client, api_key_header, test_db, fake_db)
    assert client.delete(f"{_STORES}/{store_id}/files/{file_id}", headers=api_key_header).status_code == 200

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("a kind of failure nobody expected")

    monkeypatch.setattr(_removals_module, "and_", broken)
    start = datetime.now(UTC)
    assert run_removals(client, fake_db, since=start) == 1
    (leftover,) = _leftovers(test_db)
    assert (leftover.last_error, leftover.failures) == ("unexpected", 1)
    assert run_removals(client, fake_db, since=start, later=timedelta(seconds=59)) == 0
    assert run_removals(client, fake_db, since=start, later=timedelta(minutes=1)) == 1
    (leftover,) = _leftovers(test_db)
    assert leftover.failures == 2
    assert run_removals(client, fake_db, since=start, later=timedelta(minutes=4)) == 0

    run_removals(client, fake_db, since=start, later=GIVE_UP_AFTER + timedelta(minutes=1))
    assert _leftovers(test_db) == []
    (record,) = _given_up(test_db)
    assert record.reason == "unreachable"


def test_a_failure_after_the_first_delete_waits_from_the_shortest_wait_again(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id, file_id, _ = _attached_file(client, api_key_header, test_db, fake_db)
    assert client.delete(f"{_STORES}/{store_id}/files/{file_id}", headers=api_key_header).status_code == 200
    fake_db.state.unreachable = True
    start = datetime.now(UTC)
    for minutes in (0, 1, 5):
        run_removals(client, fake_db, since=start, later=timedelta(minutes=minutes))
    fake_db.state.unreachable = False
    run_removals(client, fake_db, since=start, later=timedelta(minutes=30))
    (leftover,) = _leftovers(test_db)
    assert leftover.deleted_once and leftover.failures == 0

    fake_db.state.unreachable = True
    late = timedelta(hours=1)
    run_removals(client, fake_db, since=start, later=late)
    (leftover,) = _leftovers(test_db)
    assert leftover.failures == 1
    assert run_removals(client, fake_db, since=start, later=late + timedelta(seconds=59)) == 0
    assert run_removals(client, fake_db, since=start, later=late + timedelta(minutes=1)) == 1


def test_a_late_write_of_a_cancelled_ingestion_landing_between_the_two_deletes_is_deleted(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id, file_id, generation = _attached_file(client, api_key_header, test_db, fake_db)
    collection = fake_db.state.collections[f"otari_{store_id}_v1"]
    assert client.delete(f"{_STORES}/{store_id}/files/{file_id}", headers=api_key_header).status_code == 200
    assert run_removals(client, fake_db) == 1
    assert collection == {}

    # A write the cancelled attempt had sent lands now, after the first delete.
    collection["late"] = Point(id="late", vector=[0.2] * 8, metadata={"file_id": file_id, "ingestion_id": generation})
    # Attached again meanwhile: its new generation is not the removal's.
    uploaded_again = client.post(f"{_STORES}/{store_id}/files", json={"file_id": file_id}, headers=api_key_header)
    assert uploaded_again.status_code == 200, uploaded_again.text
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    collection["new"] = Point(
        id="new", vector=[0.3] * 8, metadata={"file_id": file_id, "ingestion_id": str(job.generation)}
    )

    assert run_removals(client, fake_db, later=timedelta(minutes=10)) == 0
    assert run_removals(client, fake_db, later=timedelta(hours=1)) == 1
    assert set(collection) == {"new"}
    assert _leftovers(test_db) == []


def test_an_outcome_that_cannot_be_recorded_still_waits_longer_each_time(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id, file_id, _ = _attached_file(client, api_key_header, test_db, fake_db)
    assert client.delete(f"{_STORES}/{store_id}/files/{file_id}", headers=api_key_header).status_code == 200

    async def unrecordable(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("the gateway's own database refused the write")

    monkeypatch.setattr(_removals_module.VectorStoreRemovals, "_record", unrecordable)
    start = datetime.now(UTC)
    assert run_removals(client, fake_db, since=start) == 1
    assert run_removals(client, fake_db, since=start, later=timedelta(seconds=30)) == 0
    assert run_removals(client, fake_db, since=start, later=timedelta(minutes=2)) == 1
    (leftover,) = _leftovers(test_db)
    assert leftover.failures == 2
    assert run_removals(client, fake_db, since=start, later=timedelta(minutes=5)) == 0
    assert run_removals(client, fake_db, since=start, later=timedelta(minutes=7)) == 1


def _keep_and_drop_the_connection(test_db: Session, workspace_id: str) -> uuid.UUID:
    """What a connection delete commits, done from another session while a worker is mid-removal."""
    connection = test_db.execute(
        select(VectorDatabaseConnection).where(VectorDatabaseConnection.workspace_id == uuid.UUID(workspace_id))
    ).scalar_one()
    kept = VectorStoreRemovalDatabase(
        organization_id=uuid.uuid4(),
        workspace_id=connection.workspace_id,
        connection_id=connection.id,
        provider=connection.provider,
        api_base=connection.api_base,
        encrypted_api_key=connection.encrypted_api_key,
    )
    test_db.add(kept)
    test_db.flush()
    test_db.execute(
        update(VectorStoreLeftover)
        .where(VectorStoreLeftover.connection_id == connection.id)
        .values(kept_database_id=kept.id)
    )
    kept_id = kept.id
    test_db.delete(connection)
    test_db.commit()
    return kept_id


def _one_pass_store_removal(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    test_db: Session,
    fake_db: FakeDatabases,
) -> str:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id, _, _ = _attached_file(client, api_key_header, test_db, fake_db)
    assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    # Finished by its first delete, so the pass that saw the connection is the one that finishes it.
    test_db.execute(update(VectorStoreLeftover).values(late_writes_until=datetime.now(UTC) - timedelta(minutes=1)))
    test_db.commit()
    return store_id


def test_a_copy_kept_while_a_worker_deletes_is_erased_when_it_finishes(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_id = _one_pass_store_removal(client, master_key_header, api_key_header, workspace_id, test_db, fake_db)
    original = _removals_module.VectorStoreRemovals._delete

    async def connection_deleted_meanwhile(self: Any, database: Any, claims: Any) -> str | None:
        _keep_and_drop_the_connection(test_db, workspace_id)
        return await original(self, database, claims)

    monkeypatch.setattr(_removals_module.VectorStoreRemovals, "_delete", connection_deleted_meanwhile)
    assert run_removals(client, fake_db) == 1
    assert f"otari_{store_id}_v1" not in fake_db.state.collections
    assert _leftovers(test_db) == []
    assert _kept(test_db) == []


def test_a_removal_whose_connection_went_after_its_claim_uses_the_kept_copy(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_id = _one_pass_store_removal(client, master_key_header, api_key_header, workspace_id, test_db, fake_db)
    original = _removals_module.VectorStoreRemovals._database

    async def connection_deleted_first(self: Any, repos: Any, claimed: Any) -> Any:
        _keep_and_drop_the_connection(test_db, workspace_id)
        return await original(self, repos, claimed)

    monkeypatch.setattr(_removals_module.VectorStoreRemovals, "_database", connection_deleted_first)
    opened = len(fake_db.state.opened)
    assert run_removals(client, fake_db) == 1
    assert [database.api_base for database in fake_db.state.opened[opened:]] == ["https://1.1.1.1:6333"]
    assert f"otari_{store_id}_v1" not in fake_db.state.collections
    assert _given_up(test_db) == []
    assert _kept(test_db) == []


def test_a_kept_copy_no_removal_names_is_erased_by_the_next_sweep(
    client: TestClient, fake_db: FakeDatabases, test_db: Session, workspace_id: str
) -> None:
    test_db.add(
        VectorStoreRemovalDatabase(
            organization_id=uuid.uuid4(),
            workspace_id=uuid.UUID(workspace_id),
            connection_id=uuid.uuid4(),
            provider="qdrant",
            api_base="https://1.1.1.1:6333",
            encrypted_api_key="encrypted",
        )
    )
    test_db.commit()
    assert run_removals(client, fake_db) == 0
    assert _kept(test_db) == []


@pytest.mark.parametrize(
    ("tag", "held_back"), [("dimension_mismatch", False), ("rate_limited", True), ("server_error", True)]
)
def test_only_a_failure_of_the_whole_database_holds_back_the_others_on_it(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    tag: str,
    held_back: bool,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    failing, _, _ = _attached_file(client, api_key_header, test_db, fake_db)
    healthy, _, _ = _attached_file(client, api_key_header, test_db, fake_db)
    for store_id in (failing, healthy):
        assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    test_db.execute(
        update(VectorStoreLeftover)
        .where(VectorStoreLeftover.vector_store_id == failing)
        .values(run_after=datetime.now(UTC) - timedelta(minutes=5))
    )
    test_db.commit()
    original = _removals_module.VectorStoreRemovals._delete

    async def one_store_refused(self: Any, database: Any, claims: Any) -> str | None:
        if claims[0].store_id == failing:
            return tag
        return await original(self, database, claims)

    monkeypatch.setattr(_removals_module.VectorStoreRemovals, "_delete", one_store_refused)
    assert run_removals(client, fake_db) == (1 if held_back else 2)
    assert (f"otari_{healthy}_v1" in fake_db.state.collections) is held_back
    (held,) = [row for row in _leftovers(test_db) if row.vector_store_id == healthy]
    assert held.deleted_once is not held_back
    assert held.failures == (1 if held_back else 0)


def test_a_database_that_never_answers_holds_up_one_removal_and_no_other_database(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While one loop waits on a database, the other passes over that database's records, however long they are
    due, and works on the next database's. Once the first answers, its records are worked again."""
    stuck_at, other_at = "https://1.1.1.1:6333", "https://8.8.8.8:6333"
    _connect(client, master_key_header, workspace_id, stuck_at)
    stuck = [_attached_file(client, api_key_header, test_db, fake_db)[0] for _ in range(2)]
    for store_id in stuck:
        assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    _connect(client, master_key_header, workspace_id, other_at)
    other, _, _ = _attached_file(client, api_key_header, test_db, fake_db)
    assert client.delete(f"{_STORES}/{other}", headers=api_key_header).status_code == 200

    original = _removals_module.VectorStoreRemovals._delete
    reached: list[tuple[str, str]] = []

    async def work() -> list[bool]:
        waiting, answer = asyncio.Event(), asyncio.Event()

        async def hang_on_the_first(self: Any, database: Any, claims: Any) -> str | None:
            reached.append((database.api_base, claims[0].store_id))
            if database.api_base == stuck_at:
                waiting.set()
                await answer.wait()
            return await original(self, database, claims)

        monkeypatch.setattr(_removals_module.VectorStoreRemovals, "_delete", hang_on_the_first)
        now = datetime.now(UTC)
        removals = VectorStoreRemovals(
            units=create_unit_of_work,
            databases=fake_db,
            config=cast(Any, client.app).state.config,
            clock=lambda: now,
        )
        first = asyncio.create_task(removals.run_one())
        try:
            await asyncio.wait_for(waiting.wait(), timeout=10)
            meanwhile = [await asyncio.wait_for(removals.run_one(), timeout=10) for _ in range(2)]
        finally:
            answer.set()
        return [*meanwhile, await asyncio.wait_for(first, timeout=10), await removals.run_one()]

    portal = client.portal
    assert portal is not None
    assert portal.call(work) == [True, False, True, True]
    assert reached == [(stuck_at, stuck[0]), (other_at, other), (stuck_at, stuck[1])]


def test_a_busy_gateway_puts_removals_off_and_gives_none_up_however_old(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    stores = [_attached_file(client, api_key_header, test_db, fake_db)[0] for _ in range(2)]
    for store_id in stores:
        assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    # Both have failed before, so a failure of the database would give up the one not tried as well.
    test_db.execute(update(VectorStoreLeftover).values(failures=2))
    test_db.commit()

    def busy() -> None:
        raise ProviderError("pgvector", None, "busy")

    fake_db.state.before_drop = busy
    later = GIVE_UP_AFTER + timedelta(hours=1)
    assert run_removals(client, fake_db, later=later) == 1
    assert _given_up(test_db) == []
    assert [row.failures for row in _leftovers(test_db)] == [2, 2]
    assert run_removals(client, fake_db, later=later + timedelta(seconds=30)) == 0

    fake_db.state.before_drop = None
    run_removals(client, fake_db, later=later + timedelta(minutes=2))
    assert (_given_up(test_db), _leftovers(test_db)) == ([], [])
    assert not fake_db.state.collections


def _due(test_db: Session, workspace_id: str, now: datetime, removals: dict[str, dict[str, Any]]) -> None:
    """Records due in the order given, the first due longest."""
    for minutes, (store_id, where) in enumerate(removals.items()):
        test_db.add(
            VectorStoreLeftover(
                workspace_id=uuid.UUID(workspace_id),
                vector_store_id=store_id,
                provider="qdrant",
                collection_names=[],
                run_after=now - timedelta(hours=1) + timedelta(minutes=minutes),
                **where,
            )
        )
    test_db.commit()


def _worked_while_the_first_hangs(
    client: TestClient, fake_db: FakeDatabases, monkeypatch: pytest.MonkeyPatch, now: datetime, **settings: Any
) -> tuple[list[str], list[str]]:
    """The stores a second loop works on while the first waits on its database, then those worked once it answers."""
    worked: list[str] = []
    config = cast(Any, client.app).state.config.model_copy(update=settings)

    async def work() -> int:
        working, finish = asyncio.Event(), asyncio.Event()

        async def hang_on_the_first(self: Any, claims: Any, started: datetime) -> None:
            worked.append(claims[0].store_id)
            if len(worked) == 1:
                working.set()
                await finish.wait()

        monkeypatch.setattr(_removals_module.VectorStoreRemovals, "_work", hang_on_the_first)
        removals = VectorStoreRemovals(units=create_unit_of_work, databases=fake_db, config=config, clock=lambda: now)
        first = asyncio.create_task(removals.run_one())
        try:
            await asyncio.wait_for(working.wait(), timeout=10)
            while await asyncio.wait_for(removals.run_one(), timeout=10):
                pass
            meanwhile = len(worked)
        finally:
            finish.set()
        await asyncio.wait_for(first, timeout=10)
        while await removals.run_one():
            pass
        return meanwhile

    portal = client.portal
    assert portal is not None
    meanwhile = portal.call(work)
    return worked[1:meanwhile], worked[meanwhile:]


def test_one_address_written_two_ways_is_one_database_to_the_removal_loops(
    client: TestClient, workspace_id: str, fake_db: FakeDatabases, test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime.now(UTC)
    _due(
        test_db,
        workspace_id,
        now,
        {
            "vs_first": {"connection_id": uuid.uuid4(), "api_base": "https://Qdrant.Example.com:443/"},
            "vs_same": {"connection_id": uuid.uuid4(), "api_base": "https://qdrant.example.com"},
            "vs_other_port": {"connection_id": uuid.uuid4(), "api_base": "https://qdrant.example.com:6333"},
        },
    )
    assert _worked_while_the_first_hangs(client, fake_db, monkeypatch, now) == (["vs_other_port"], ["vs_same"])


@pytest.mark.parametrize("first", ["deployment", "connection"])
def test_the_deployments_database_and_a_connection_to_its_address_are_one_to_the_removal_loops(
    client: TestClient,
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    first: str,
) -> None:
    now = datetime.now(UTC)
    records: dict[str, dict[str, Any]] = {
        "deployment": {"operator_database": "qdrant:name=main"},
        "connection": {"connection_id": uuid.uuid4(), "api_base": "https://Qdrant.Example.com:443/"},
    }
    second = next(name for name in records if name != first)
    elsewhere = {"connection_id": uuid.uuid4(), "api_base": "https://other.example.com"}
    _due(test_db, workspace_id, now, {first: records[first], second: records[second], "elsewhere": elsewhere})
    worked = _worked_while_the_first_hangs(
        client,
        fake_db,
        monkeypatch,
        now,
        vector_store_database_provider="qdrant",
        vector_store_database_url="https://qdrant.example.com",
        vector_store_database_name="main",
    )
    assert worked == (["elsewhere"], [second])


def test_a_removal_recorded_for_a_busy_server_as_a_loop_claims_is_left_unclaimed(
    client: TestClient, workspace_id: str, fake_db: FakeDatabases, test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime.now(UTC)
    elsewhere = {"connection_id": uuid.uuid4(), "api_base": "https://other.example.com"}
    _due(
        test_db,
        workspace_id,
        now,
        {
            "vs_first": {"connection_id": uuid.uuid4(), "api_base": "https://Qdrant.Example.com:443/"},
            "vs_elsewhere": elsewhere,
        },
    )
    original = VectorStoreLeftoverRepository.any_due
    looks: list[bool] = []

    async def another_is_recorded_after(self: Any, *args: Any, **kwargs: Any) -> bool:
        due = await original(self, *args, **kwargs)
        looks.append(due)
        if len(looks) == 2:
            late = {"connection_id": uuid.uuid4(), "api_base": "https://qdrant.example.com"}
            _due(test_db, workspace_id, now - timedelta(hours=1), {"vs_late": late})
        return due

    monkeypatch.setattr(VectorStoreLeftoverRepository, "any_due", another_is_recorded_after)
    assert _worked_while_the_first_hangs(client, fake_db, monkeypatch, now) == (["vs_elsewhere"], ["vs_late"])
    test_db.expire_all()
    # The claim that was undone counts as no try.
    assert {record.vector_store_id: record.attempts for record in _leftovers(test_db)}["vs_late"] == 1


@pytest.mark.parametrize("ending", ["error", "cancelled"])
def test_a_removal_that_ends_badly_frees_its_database_for_the_next(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    first, second = (_attached_file(client, api_key_header, test_db, fake_db)[0] for _ in range(2))
    for store_id in (first, second):
        assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    original = _removals_module.VectorStoreRemovals._work

    async def work() -> None:
        working = asyncio.Event()

        async def end_badly(self: Any, claims: Any, now: datetime) -> None:
            assert claims[0].store_id == first
            working.set()
            if ending == "error":
                raise RuntimeError("the outcome could not be read")
            await asyncio.Event().wait()

        now = datetime.now(UTC)
        removals = VectorStoreRemovals(
            units=create_unit_of_work, databases=fake_db, config=cast(Any, client.app).state.config, clock=lambda: now
        )
        monkeypatch.setattr(_removals_module.VectorStoreRemovals, "_work", end_badly)
        trying = asyncio.create_task(removals.run_one())
        await asyncio.wait_for(working.wait(), timeout=10)
        if ending == "cancelled":
            assert not await removals.run_one()
            trying.cancel()
        with pytest.raises(RuntimeError if ending == "error" else asyncio.CancelledError):
            await asyncio.wait_for(trying, timeout=10)
        monkeypatch.setattr(_removals_module.VectorStoreRemovals, "_work", original)
        assert await removals.run_one()

    portal = client.portal
    assert portal is not None
    portal.call(work)
    assert f"otari_{second}_v1" not in fake_db.state.collections
    assert f"otari_{first}_v1" in fake_db.state.collections


def test_an_orphan_sweep_that_was_rolled_back_runs_again_at_the_next_look(
    client: TestClient, fake_db: FakeDatabases, monkeypatch: pytest.MonkeyPatch
) -> None:
    sweeps: list[bool] = []
    any_due = VectorStoreLeftoverRepository.any_due

    async def sweep(self: Any) -> None:
        sweeps.append(True)

    async def fail_the_first(self: Any, *args: Any, **kwargs: Any) -> bool:
        if len(sweeps) == 1:
            raise RuntimeError("the connection was lost")
        return await any_due(self, *args, **kwargs)

    monkeypatch.setattr(VectorStoreLeftoverRepository, "erase_orphaned", sweep)
    monkeypatch.setattr(VectorStoreLeftoverRepository, "any_due", fail_the_first)
    now = datetime.now(UTC)
    removals = VectorStoreRemovals(
        units=create_unit_of_work, databases=fake_db, config=cast(Any, client.app).state.config, clock=lambda: now
    )
    portal = client.portal
    assert portal is not None
    with pytest.raises(RuntimeError):
        portal.call(removals.run_one)
    assert [portal.call(removals.run_one) for _ in range(2)] == [False, False]
    assert len(sweeps) == 2


def test_a_removal_reads_the_time_once_its_turn_to_claim_comes(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id, _, _ = _attached_file(client, api_key_header, test_db, fake_db)
    assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    reads: list[bool] = []

    async def work() -> bool:
        def clock() -> datetime:
            reads.append(removals._claiming.locked())
            return datetime.now(UTC)

        removals = VectorStoreRemovals(
            units=create_unit_of_work, databases=fake_db, config=cast(Any, client.app).state.config, clock=clock
        )
        return await removals.run_one()

    portal = client.portal
    assert portal is not None
    assert portal.call(work)
    assert reads[0]


def test_a_worker_never_waits_on_a_removal_another_transaction_holds(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    postgres_url: str,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    first, _, _ = _attached_file(client, api_key_header, test_db, fake_db)
    second, _, _ = _attached_file(client, api_key_header, test_db, fake_db)
    for store_id in (first, second):
        assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    fake_db.state.unreachable = True

    engine = create_engine(postgres_url)
    holder = engine.connect()
    holding = holder.begin()
    try:
        holder.execute(
            select(VectorStoreLeftover.id).where(VectorStoreLeftover.vector_store_id == second).with_for_update()
        )
        done = threading.Event()
        worked: list[int] = []

        def work() -> None:
            worked.append(run_removals(client, fake_db))
            done.set()

        threading.Thread(target=work, daemon=True).start()
        finished_in_time = done.wait(timeout=20)
    finally:
        holding.rollback()
        holder.close()
        engine.dispose()
    assert finished_in_time
    assert worked == [1]


def _repoint_the_connection(test_db: Session, workspace_id: str) -> None:
    """What re-pointing a connection commits, done from another session."""
    connection = test_db.execute(
        select(VectorDatabaseConnection).where(VectorDatabaseConnection.workspace_id == uuid.UUID(workspace_id))
    ).scalar_one()
    kept = VectorStoreRemovalDatabase(
        organization_id=uuid.uuid4(),
        workspace_id=connection.workspace_id,
        connection_id=connection.id,
        provider=connection.provider,
        api_base=connection.api_base,
        encrypted_api_key=connection.encrypted_api_key,
    )
    test_db.add(kept)
    test_db.flush()
    test_db.execute(
        update(VectorStoreLeftover)
        .where(VectorStoreLeftover.connection_id == connection.id)
        .values(kept_database_id=kept.id)
    )
    connection.api_base = "https://8.8.8.8:6333"
    test_db.commit()


@pytest.mark.parametrize("change", ["deleted", "re-pointed"])
def test_a_connection_change_between_reading_the_copy_and_the_connection_is_seen(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    db_session_factory: Callable[[], Session],
    change: str,
) -> None:
    store_id = _one_pass_store_removal(client, master_key_header, api_key_header, workspace_id, test_db, fake_db)
    changing = _keep_and_drop_the_connection if change == "deleted" else _repoint_the_connection
    original = VectorDatabaseConnectionRepository.in_workspace
    changed = threading.Event()

    async def changed_meanwhile(self: Any, connection_id: uuid.UUID, owner: uuid.UUID) -> Any:
        if not changed.is_set():
            # From another thread, as another request would: it commits now unless the worker's read holds it.
            def change_it() -> None:
                changing(test_db, workspace_id)
                changed.set()

            threading.Thread(target=change_it, daemon=True).start()
            await until_a_session_waits_on_a_lock(db_session_factory)
        return await original(self, connection_id, owner)

    monkeypatch.setattr(VectorDatabaseConnectionRepository, "in_workspace", changed_meanwhile)
    opened = len(fake_db.state.opened)
    run_removals(client, fake_db)
    assert changed.wait(timeout=20)
    monkeypatch.undo()
    run_removals(client, fake_db)

    assert {database.api_base for database in fake_db.state.opened[opened:]} == {"https://1.1.1.1:6333"}
    assert f"otari_{store_id}_v1" not in fake_db.state.collections
    assert _given_up(test_db) == []
    assert _leftovers(test_db) == []
    assert _kept(test_db) == []


def test_orphaned_copies_are_swept_every_few_minutes_while_removals_keep_coming(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id, _, _ = _attached_file(client, api_key_header, test_db, fake_db)
    fake_db.state.unreachable = True
    assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    at = [datetime.now(UTC)]
    worker = VectorStoreRemovals(
        units=create_unit_of_work, databases=fake_db, config=cast(Any, client.app).state.config, clock=lambda: at[0]
    )
    portal = client.portal
    assert portal is not None

    def orphan() -> None:
        test_db.add(
            VectorStoreRemovalDatabase(
                organization_id=uuid.uuid4(),
                workspace_id=uuid.UUID(workspace_id),
                connection_id=uuid.uuid4(),
                provider="qdrant",
                api_base="https://9.9.9.9:6333",
            )
        )
        test_db.commit()

    for minutes, swept in ((0, True), (1, False), (6, True)):
        orphan()
        at[0] = datetime.now(UTC) + timedelta(minutes=minutes)
        # Something is always due: the sweep must not wait for an idle pass.
        test_db.execute(update(VectorStoreLeftover).values(run_after=at[0] - timedelta(seconds=1)))
        test_db.commit()
        assert portal.call(worker.run_one)
        assert (_kept(test_db) == []) is swept


def test_deleting_a_workspace_does_not_wait_on_another_workspace_s_stores(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    postgres_url: str,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id = client.post(_STORES, json={}, headers=api_key_header).json()["id"]
    leaving = client.post(f"{API_ROOT}/workspaces", json={"name": "Leaving"}, headers=master_key_header).json()

    engine = create_engine(postgres_url)
    holder = engine.connect()
    holding = holder.begin()
    try:
        holder.execute(select(VectorStore.id).where(VectorStore.id == store_id).with_for_update())
        answered: list[int] = []
        done = threading.Event()

        def delete_it() -> None:
            answered.append(
                client.delete(f"{API_ROOT}/workspaces/{leaving['id']}", headers=master_key_header).status_code
            )
            done.set()

        threading.Thread(target=delete_it, daemon=True).start()
        finished_in_time = done.wait(timeout=10)
    finally:
        holding.rollback()
        holder.close()
        engine.dispose()
    assert finished_in_time
    assert answered == [200]


def test_a_claim_another_worker_retired_never_reaches_any_database(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _one_pass_store_removal(client, master_key_header, api_key_header, workspace_id, test_db, fake_db)
    original = _removals_module.VectorStoreRemovals._database

    async def retired_then_repointed(self: Any, repos: Any, claimed: Any) -> Any:
        # Another worker finished the record, and the connection then moved with nothing waiting on it.
        test_db.execute(delete(VectorStoreLeftover).where(VectorStoreLeftover.id == claimed.id))
        test_db.execute(
            update(VectorDatabaseConnection)
            .where(VectorDatabaseConnection.workspace_id == uuid.UUID(workspace_id))
            .values(api_base="https://8.8.8.8:6333")
        )
        test_db.commit()
        return await original(self, repos, claimed)

    monkeypatch.setattr(_removals_module.VectorStoreRemovals, "_database", retired_then_repointed)
    opened = len(fake_db.state.opened)
    run_removals(client, fake_db)
    assert fake_db.state.opened[opened:] == []
    assert _given_up(test_db) == []


def test_a_record_another_worker_holds_is_not_given_up_by_a_failure_beside_it(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    held, _, _ = _attached_file(client, api_key_header, test_db, fake_db)
    failing, _, _ = _attached_file(client, api_key_header, test_db, fake_db)
    for store_id in (held, failing):
        assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    now = datetime.now(UTC)
    # Old and failing, and claimed by another worker that is still deleting it.
    test_db.execute(
        update(VectorStoreLeftover)
        .where(VectorStoreLeftover.vector_store_id == held)
        .values(removed_at=now - GIVE_UP_AFTER - timedelta(hours=1), failures=1, run_after=now + timedelta(minutes=2))
    )
    test_db.commit()
    fake_db.state.unreachable = True

    assert run_removals(client, fake_db) == 1
    assert [row.vector_store_id for row in _leftovers(test_db) if row.vector_store_id == held] == [held]
    assert _given_up(test_db) == []


def test_a_creator_erased_while_a_removal_runs_is_not_written_back_when_it_is_given_up(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id, _, _ = _attached_file(client, api_key_header, test_db, fake_db)
    assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    test_db.execute(update(VectorStoreLeftover).values(created_by="ada", removed_at=datetime.now(UTC) - GIVE_UP_AFTER))
    test_db.commit()

    async def erased_meanwhile(self: Any, database: Any, claims: Any) -> str:
        test_db.execute(update(VectorStoreLeftover).values(created_by=None))
        test_db.commit()
        return "network"

    monkeypatch.setattr(_removals_module.VectorStoreRemovals, "_delete", erased_meanwhile)
    run_removals(client, fake_db, later=timedelta(minutes=1))
    (record,) = _given_up(test_db)
    assert record.created_by is None


def test_a_failure_on_a_connection_s_old_address_does_not_hold_back_removals_at_its_new_one(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    failing, _, _ = _attached_file(client, api_key_header, test_db, fake_db)
    healthy, _, _ = _attached_file(client, api_key_header, test_db, fake_db)
    for store_id in (failing, healthy):
        assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    # Made after the connection moved, while a worker was still deleting at the old address.
    test_db.execute(
        update(VectorStoreLeftover)
        .where(VectorStoreLeftover.vector_store_id == healthy)
        .values(api_base="https://8.8.8.8:6333", run_after=datetime.now(UTC) + timedelta(seconds=30))
    )
    test_db.execute(
        update(VectorStoreLeftover)
        .where(VectorStoreLeftover.vector_store_id == failing)
        .values(run_after=datetime.now(UTC) - timedelta(minutes=5))
    )
    test_db.commit()

    async def old_address_down(self: Any, database: Any, claims: Any) -> str:
        return "network"

    monkeypatch.setattr(_removals_module.VectorStoreRemovals, "_delete", old_address_down)
    run_removals(client, fake_db)
    (other,) = [row for row in _leftovers(test_db) if row.vector_store_id == healthy]
    assert other.failures == 0
    assert other.run_after.replace(tzinfo=other.run_after.tzinfo or UTC) < datetime.now(UTC) + timedelta(minutes=1)


def test_an_account_erased_while_a_removal_is_being_given_up_leaves_no_creator_on_its_record(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    db_session_factory: Callable[[], Session],
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id, _, _ = _attached_file(client, api_key_header, test_db, fake_db)
    assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    test_db.execute(update(VectorStoreLeftover).values(created_by="ada", removed_at=datetime.now(UTC) - GIVE_UP_AFTER))
    test_db.commit()
    portal = client.portal
    assert portal is not None

    async def erase() -> None:
        async with create_unit_of_work() as uow, uow:
            await VectorStoreCreators(VectorStoreRepositories.on(uow)).forget_creators(["ada"], [])

    async def down(self: Any, database: Any, claims: Any) -> str:
        return "network"

    original = _removals_module._record_given_up
    erasing: list[threading.Thread] = []

    async def erased_before_the_commit(*args: Any) -> None:
        await original(*args)
        # The removal is deleted and its record written, neither committed, when the erasure starts.
        erasing.append(threading.Thread(target=lambda: portal.call(erase), daemon=True))
        erasing[0].start()
        await until_a_session_waits_on_a_lock(db_session_factory)

    monkeypatch.setattr(_removals_module.VectorStoreRemovals, "_delete", down)
    monkeypatch.setattr(_removals_module, "_record_given_up", erased_before_the_commit)
    run_removals(client, fake_db, later=timedelta(minutes=1))
    erasing[0].join(timeout=10)
    assert not erasing[0].is_alive()
    (record,) = _given_up(test_db)
    test_db.refresh(record)
    assert record.created_by is None


def test_a_removal_an_older_instance_writes_is_carried_out_at_its_connection(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id, _, _ = _attached_file(client, api_key_header, test_db, fake_db)
    connection_id = test_db.execute(
        select(VectorDatabaseConnection.id).where(VectorDatabaseConnection.workspace_id == uuid.UUID(workspace_id))
    ).scalar_one()
    # The columns the earlier version writes, and nothing else.
    test_db.execute(
        text(
            "INSERT INTO vector_store_leftovers (id, workspace_id, vector_store_id, connection_id, "
            "collection_names, generations) VALUES (:id, :workspace, :store, :connection, :names, '[]')"
        ),
        {
            "id": uuid.uuid4(),
            "workspace": uuid.UUID(workspace_id),
            "store": store_id,
            "connection": connection_id,
            "names": f'["otari_{store_id}_v1"]',
        },
    )
    test_db.commit()
    assert f"otari_{store_id}_v1" in fake_db.state.collections

    # The insert's ``run_after`` is the database's clock, which may be ahead of this one.
    assert run_removals(client, fake_db, later=timedelta(seconds=1)) == 1
    assert f"otari_{store_id}_v1" not in fake_db.state.collections
    # It records no window for late writes, so it is kept for the window counted from its removal.
    (waiting,) = _leftovers(test_db)
    assert waiting.deleted_once

    run_removals_to_the_end(client, fake_db)
    assert _leftovers(test_db) == []
    assert _given_up(test_db) == []


def test_a_connection_an_older_instance_moved_gives_up_the_removals_made_for_its_old_address(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id, _, _ = _attached_file(client, api_key_header, test_db, fake_db)
    assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    # The earlier version moves a connection without keeping its old address for the removals waiting on it.
    test_db.execute(
        update(VectorDatabaseConnection)
        .where(VectorDatabaseConnection.workspace_id == uuid.UUID(workspace_id))
        .values(api_base="https://8.8.8.8:6333")
    )
    test_db.commit()
    opened = len(fake_db.state.opened)

    run_removals(client, fake_db)
    assert fake_db.state.opened[opened:] == []
    assert [(record.vector_store_id, record.reason, record.api_base) for record in _given_up(test_db)] == [
        (store_id, "database_changed", "https://1.1.1.1:6333")
    ]


def test_a_removal_an_older_instance_wrote_is_given_up_once_an_older_instance_moves_its_connection(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id, _, _ = _attached_file(client, api_key_header, test_db, fake_db)
    connection_id = test_db.execute(
        select(VectorDatabaseConnection.id).where(VectorDatabaseConnection.workspace_id == uuid.UUID(workspace_id))
    ).scalar_one()
    test_db.execute(
        text(
            "INSERT INTO vector_store_leftovers (id, workspace_id, vector_store_id, connection_id, "
            "collection_names, generations, removed_at) VALUES (:id, :workspace, :store, :connection, :names, '[]', "
            ":removed_at)"
        ),
        {
            "id": uuid.uuid4(),
            "workspace": uuid.UUID(workspace_id),
            "store": store_id,
            "connection": connection_id,
            "names": f'["otari_{store_id}_v1"]',
            "removed_at": datetime.now(UTC) - timedelta(minutes=5),
        },
    )
    # What the earlier version's move commits: a new address, a new revision, no test result.
    test_db.execute(
        update(VectorDatabaseConnection)
        .where(VectorDatabaseConnection.id == connection_id)
        .values(
            api_base="https://8.8.8.8:6333",
            revision=VectorDatabaseConnection.revision + 1,
            last_probe_at=None,
            updated_at=datetime.now(UTC),
        )
    )
    test_db.commit()
    opened = len(fake_db.state.opened)

    # The insert's ``run_after`` is the database's clock, which may be ahead of this one.
    run_removals(client, fake_db, later=timedelta(seconds=1))
    assert fake_db.state.opened[opened:] == []
    assert [(record.vector_store_id, record.reason) for record in _given_up(test_db)] == [
        (store_id, "database_changed")
    ]


def test_a_removal_for_an_address_its_connection_had_already_left_is_not_given_its_next_address(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id, _, _ = _attached_file(client, api_key_header, test_db, fake_db)
    assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    # An older instance moved it, keeping nothing; this version then deletes it.
    test_db.execute(
        update(VectorDatabaseConnection)
        .where(VectorDatabaseConnection.workspace_id == uuid.UUID(workspace_id))
        .values(api_base="https://8.8.8.8:6333")
    )
    test_db.commit()
    assert client.delete(_connection_url(workspace_id), headers=master_key_header).status_code in (200, 204)
    opened = len(fake_db.state.opened)

    run_removals(client, fake_db)
    assert fake_db.state.opened[opened:] == []
    assert [record.vector_store_id for record in _given_up(test_db)] == [store_id]
