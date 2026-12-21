"""What the worker does with a removal it cannot finish, and every way a file stops being served reaching its stores."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session

from any_vector import Point
from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.adapters.provider_file_adapter import AnyLlmProviderFiles
from gateway.api.deps import build_file_service
from gateway.api.deps.vector_stores import get_vector_database_opener
from gateway.core.config import API_ROOT
from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work
from gateway.models.api_keys import APIKey
from gateway.models.files import FileObject
from gateway.models.vector_stores import ForgottenVectorStore, VectorStoreFile, VectorStoreJob, VectorStoreLeftover
from gateway.repositories.vector_stores import VectorStoreRepositories
from gateway.services.files import FileBackends
from gateway.services.secret_box import generate_secret_key
from gateway.services.vector_stores._removals import GIVE_UP_AFTER

from ._vector_database_fake import FakeDatabases, run_removals, run_removals_to_the_end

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


@pytest.mark.parametrize("change", ["deleted", "moved"])
def test_a_removal_waiting_on_a_connection_that_is_deleted_or_moved_is_given_up_at_once(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    fake_db: FakeDatabases,
    test_db: Session,
    change: str,
) -> None:
    _connect(client, master_key_header, workspace_id, "https://1.1.1.1:6333")
    store_id, _, _ = _attached_file(client, api_key_header, test_db, fake_db)
    fake_db.state.unreachable = True
    assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    assert run_removals(client, fake_db) == 1

    if change == "deleted":
        removed = client.delete(f"{API_ROOT}/workspaces/{workspace_id}/vector-database", headers=master_key_header)
        assert removed.status_code in (200, 204), removed.text
    else:
        fake_db.state.unreachable = False
        _connect(client, master_key_header, workspace_id, "https://8.8.8.8:6333")

    assert _leftovers(test_db) == []
    (record,) = _given_up(test_db)
    assert (record.vector_store_id, record.file_id) == (store_id, None)
    assert record.reason == f"connection_{'removed' if change == 'deleted' else 'moved'}"
    assert record.api_base == "https://1.1.1.1:6333"
    # Nothing is retried against whatever the connection now points at.
    assert run_removals(client, fake_db, later=timedelta(hours=2)) == 0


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
            row = await VectorStoreRepositories.on(uow).leftovers.claim_due(at, held_until=at + held)
            return None if row is None else (row.id, row.attempts)

    async def finish(leftover_id: uuid.UUID, attempt: int) -> bool:
        async with create_unit_of_work() as uow, uow:
            return await VectorStoreRepositories.on(uow).leftovers.finish(leftover_id, attempt)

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
