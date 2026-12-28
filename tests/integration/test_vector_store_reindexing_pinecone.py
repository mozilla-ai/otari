"""Re-indexing a store on Pinecone: what the new index is called, where it is made, and what is left to delete."""

# ruff: noqa: F811
from __future__ import annotations

from datetime import timedelta
from typing import Any, cast

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from gateway.core.config import GatewayConfig
from gateway.models.vector_stores import VectorStore, VectorStoreLeftover, VectorStoreReindex
from gateway.services.vector_stores import VectorStoreReindexing
from gateway.services.vector_stores._database import AnyVectorDatabases

from ._vector_database_fake import run_removals, run_removals_to_the_end
from .test_vector_store_ingestion import _STORES, Clock, _attach, _store, _worker
from .test_vector_store_reindexing import (
    TwoModels,
    _cancel,
    _drive,
    _resume,
    _run,
    _search,
    _start,
    _steer,
    _store_row,
    _work,
    clock,  # noqa: F401
    embeddings,  # noqa: F401
)
from .test_vector_stores_pinecone import (
    _KEY,
    _OTHER_KEY,
    Service,
    _namespaces,
    _url,
    connected,  # noqa: F401
    deployed,  # noqa: F401
    service,  # noqa: F401
    workspace_id,  # noqa: F401
)

_ADDED = "_1a2b3c4d"


@pytest.fixture
def worker(client: TestClient, service: Service, clock: Clock) -> VectorStoreReindexing:
    return cast(VectorStoreReindexing, _worker(client, AnyVectorDatabases(), clock=clock))


def _renamed_store(client: TestClient, headers: dict[str, str], test_db: Session) -> str:
    """A store whose name a key change made another, before its first collection."""
    store_id = _store(client, headers)
    named = update(VectorStore).where(VectorStore.id == store_id)
    test_db.execute(named.values(collection_name=f"otari_{store_id}_v1{_ADDED}"))
    test_db.commit()
    return store_id


def _regions(service: Service) -> dict[str, str]:
    """The region of each namespace, as the name of the Pinecone index that holds it says."""
    return {
        namespace: name.split("cosine-")[-1]
        for name, index in service.mine.indexes.items()
        for namespace in index.namespaces
    }


def _left(test_db: Session) -> list[tuple[list[str], bool | None]]:
    test_db.expire_all()
    rows = test_db.execute(select(VectorStoreLeftover).order_by(VectorStoreLeftover.removed_at)).scalars()
    return [(row.collection_names, row.collection_created) for row in rows]


@pytest.mark.parametrize("dimension", [None, 8])
def test_a_reindex_keeps_the_ending_of_the_stores_name_and_its_region(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    workspace_id: str,
    connected: dict[str, Any],
    service: Service,
    embeddings: TwoModels,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    dimension: int | None,
) -> None:
    if dimension is None:
        store_id, added = _renamed_store(client, api_key_header, test_db), _ADDED
    else:
        # Its collection is made with the store, not by the first file.
        created = client.post(_STORES, json={"embedding_dimension": dimension}, headers=api_key_header)
        store_id, added = created.json()["id"], ""
    file_id = _attach(client, api_key_header, store_id, content=b"A note about the harbor.")
    _work(client, worker)
    first, second = (f"otari_{store_id}_v{version}{added}" for version in (1, 2))
    region = _regions(service)[first]
    moved = client.patch(_url(workspace_id), json={"region": "aws/eu-west-1"}, headers=master_key_header)
    assert moved.status_code == 200, moved.text

    run_id = _start(client, store_id, api_key_obj)
    _drive(client, worker, clock)

    run = _run(test_db, run_id)
    assert (run.status, run.error, run.to_collection) == ("completed", None, second)
    assert _regions(service) == {first: region, second: region}
    assert _store_row(test_db, store_id).collection_name == second
    assert _search(client, api_key_header, store_id) == (200, {file_id})

    clock.now += timedelta(days=8)
    _drive(client, worker, clock, rounds=2)
    assert _left(test_db) == [([first], True)]
    run_removals(client, AnyVectorDatabases(), since=clock.now)
    assert _namespaces(service.mine) == [second]


@pytest.mark.parametrize("prepared", [True, False])
@pytest.mark.parametrize("where", ["connected", "deployed"])
def test_a_cancelled_reindex_deletes_its_own_namespace_and_never_takes_the_name_again(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    service: Service,
    embeddings: TwoModels,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
    request: pytest.FixtureRequest,
    where: str,
    prepared: bool,
) -> None:
    request.getfixturevalue(where)
    store_id = _renamed_store(client, api_key_header, test_db)
    file_id = _attach(client, api_key_header, store_id, content=b"A note about the harbor.")
    _work(client, worker)
    first, second, third = (f"otari_{store_id}_v{version}{_ADDED}" for version in (1, 2, 3))
    run_id = _start(client, store_id, api_key_obj)
    if prepared:
        _steer(client, worker)
    assert sorted(_namespaces(service.mine)) == ([first, second] if prepared else [first])

    _cancel(client, store_id, run_id, clock)
    assert _left(test_db) == [([second], prepared)]

    # As a downgrade leaves it: the run is forgotten, the removal is not.
    test_db.execute(delete(VectorStoreReindex))
    test_db.commit()
    again = _start(client, store_id, api_key_obj)
    assert _run(test_db, again).to_collection == third
    _drive(client, worker, clock)
    assert _run(test_db, again).status == "completed"

    run_removals_to_the_end(client, AnyVectorDatabases())
    assert _left(test_db) == []
    assert sorted(_namespaces(service.mine)) == [first, third]
    assert _search(client, api_key_header, store_id) == (200, {file_id})


def test_a_key_for_another_project_is_refused_once_a_reindex_may_have_made_an_index(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    workspace_id: str,
    connected: dict[str, Any],
    service: Service,
    embeddings: TwoModels,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    def change(key: str) -> tuple[int, str]:
        answer = client.patch(_url(workspace_id), json={"api_key": key}, headers=master_key_header)
        return answer.status_code, answer.text

    store_id = _store(client, api_key_header)
    run_id = _start(client, store_id, api_key_obj)
    during: list[tuple[bool, list[str]]] = []

    def lost_answer(request: httpx.Request) -> None:
        if request.method == "POST" and request.url.path == "/namespaces":
            during.append((_run(test_db, run_id).to_collection_attempted, _namespaces(service.mine)))
            service.mine.handle(request)
            raise httpx.ReadTimeout("lost", request=request)

    service.before = lost_answer
    _steer(client, worker)
    service.before = None
    assert during[0] == (True, [])
    assert _run(test_db, run_id).status == "queued"
    assert _namespaces(service.mine) == [f"otari_{store_id}_v2"]
    status, detail = change(_OTHER_KEY)
    assert (status, "cancel the re-indexes" in detail) == (400, True)
    service.projects["rotated-key-for-the-same"] = service.mine
    assert change("rotated-key-for-the-same")[0] == 200

    _cancel(client, store_id, run_id, clock)
    assert change(_OTHER_KEY)[0] == 200
    run_removals(client, AnyVectorDatabases(), since=clock.now)
    assert _namespaces(service.mine) == []


def test_a_run_paused_by_a_revoked_key_carries_on_with_the_key_that_replaces_it(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    workspace_id: str,
    connected: dict[str, Any],
    service: Service,
    embeddings: TwoModels,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    store_id = _store(client, api_key_header)
    run_id = _start(client, store_id, api_key_obj)
    revoked = service.projects.pop(_KEY)
    _steer(client, worker)
    run = _run(test_db, run_id)
    assert (run.status, run.reason) == ("paused", "vector_database")

    changed = client.patch(_url(workspace_id), json={"api_key": _OTHER_KEY}, headers=master_key_header)
    assert changed.status_code == 200, changed.text
    _resume(client, store_id, run_id, api_key_obj, clock)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"
    assert _namespaces(service.other) == [f"otari_{store_id}_v2"]
    assert _namespaces(revoked) == []


def test_the_index_an_empty_store_left_was_never_made(
    client: TestClient,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    deployed: GatewayConfig,
    service: Service,
    embeddings: TwoModels,
    worker: VectorStoreReindexing,
    clock: Clock,
    test_db: Session,
) -> None:
    store_id = _store(client, api_key_header)
    run_id = _start(client, store_id, api_key_obj)
    _drive(client, worker, clock)
    assert _run(test_db, run_id).status == "completed"
    clock.now += timedelta(days=8)
    _drive(client, worker, clock, rounds=2)
    assert _left(test_db) == [([f"otari_{store_id}_v1"], False)]
