"""With ``vector_store_workspace_postgres_enabled`` off, its default, no workspace's own PostgreSQL is dialed."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest
from any_llm.types.completion import CreateEmbeddingResponse, Embedding, Usage
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.api.deps import build_vector_store_ingestion
from gateway.api.deps.vector_stores import get_vector_database_opener
from gateway.api.routes._vector_store_ingestion import GatewayEmbedder
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.models.api_keys import APIKey
from gateway.models.vector_stores import ForgottenVectorStore, VectorStoreJob, VectorStoreLeftover
from gateway.services.secret_box import generate_secret_key
from gateway.services.vector_stores import VectorStoreIngestion
from gateway.services.vector_stores._removals import GIVE_UP_AFTER

from ._vector_database_fake import FakeDatabases, run_removals, run_removals_to_the_end

_SETTING = "vector_store_workspace_postgres_enabled"
_STORES = f"{API_ROOT}/vector_stores"
_POSTGRES = {
    "provider": "pgvector",
    "api_base": "postgresql://otari@1.1.1.1:5432/app",
    "api_key": "a-long-password-for-postgres",
    "default_embedding_model": "openai:text-embedding-3-small",
    "default_embedding_dimension": 8,
}
_QDRANT = {**_POSTGRES, "provider": "qdrant", "api_base": "https://1.1.1.1:6333"}


async def _embed(**kwargs: Any) -> CreateEmbeddingResponse:
    inputs = [kwargs["inputs"]] if isinstance(kwargs["inputs"], str) else list(kwargs["inputs"])
    return CreateEmbeddingResponse(
        data=[Embedding(embedding=[0.1] * 8, index=i, object="embedding") for i in range(len(inputs))],
        model="text-embedding-3-small",
        object="list",
        usage=Usage(prompt_tokens=5, total_tokens=5),
    )


@pytest.fixture(autouse=True)
def fake_db(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeDatabases]:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    app = cast(Any, client.app)
    app.state.file_store = LocalDirFileStore(str(tmp_path))
    databases = FakeDatabases()
    app.dependency_overrides[get_vector_database_opener] = lambda: databases
    with patch("gateway.api.routes.embeddings.aembedding", new=_embed):
        yield databases
    app.dependency_overrides.pop(get_vector_database_opener, None)


@pytest.fixture
def switch(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> Callable[[bool], None]:
    config = cast(Any, client.app).state.config
    assert getattr(config, _SETTING) is False
    return lambda on: monkeypatch.setattr(config, _SETTING, on)


@pytest.fixture
def url(api_key_obj: dict[str, Any], test_db: Session) -> str:
    key = test_db.get(APIKey, api_key_obj["id"])
    assert key is not None
    return f"{API_ROOT}/workspaces/{key.workspace_id}/vector-database"


@pytest.fixture
def stored(client: TestClient, master_key_header: dict[str, str], url: str, switch: Callable[[bool], None]) -> str:
    """A PostgreSQL connection made while the setting was on."""
    switch(True)
    answer = client.put(url, json=_POSTGRES, headers=master_key_header)
    assert answer.status_code == 200, answer.text
    return url


def _attached(client: TestClient, headers: dict[str, str]) -> tuple[str, str]:
    created = client.post(_STORES, json={}, headers=headers)
    assert created.status_code == 200, created.text
    uploaded = client.post(f"{API_ROOT}/files", headers=headers, files={"file": ("a.txt", b"hello", "text/plain")})
    store_id, file_id = created.json()["id"], uploaded.json()["id"]
    attached = client.post(f"{_STORES}/{store_id}/files", json={"file_id": file_id}, headers=headers)
    assert attached.status_code == 200, attached.text
    return store_id, file_id


def _worker(client: TestClient, databases: FakeDatabases, clock: Callable[[], datetime] | None) -> VectorStoreIngestion:
    app = cast(Any, client.app)
    config = app.state.config
    return build_vector_store_ingestion(
        app, config, GatewayEmbedder(app, config), databases=databases, worker="worker", clock=clock
    )


def _ingest(client: TestClient, databases: FakeDatabases) -> None:
    portal = client.portal
    assert portal is not None
    assert portal.call(_worker(client, databases, None).run_once) is True


def _file(client: TestClient, headers: dict[str, str], store_id: str, file_id: str) -> dict[str, Any]:
    found: dict[str, Any] = client.get(f"{_STORES}/{store_id}/files/{file_id}", headers=headers).json()
    return found


def test_it_is_off_unless_set() -> None:
    assert GatewayConfig().vector_store_workspace_postgres_enabled is False


def test_connecting_or_changing_one_is_refused_and_names_the_setting(
    client: TestClient,
    master_key_header: dict[str, str],
    stored: str,
    switch: Callable[[bool], None],
    fake_db: FakeDatabases,
) -> None:
    switch(False)
    before = client.get(stored, headers=master_key_header).json()
    refusals = [
        client.put(stored, json=_POSTGRES, headers=master_key_header),
        # Named even where the address would be refused too.
        client.put(stored, json={**_POSTGRES, "api_base": "postgresql://u@10.0.0.5/app"}, headers=master_key_header),
        client.patch(stored, json={"api_key": "another-long-password"}, headers=master_key_header),
        client.patch(stored, json={"api_base": "postgresql://otari@10.0.0.5/app"}, headers=master_key_header),
        client.patch(stored, json={"default_embedding_dimension": 16}, headers=master_key_header),
        client.post(f"{stored}/test", headers=master_key_header),
    ]
    for refused in refusals:
        assert refused.status_code == 403, refused.text
        assert _SETTING in refused.json()["detail"]
    assert client.get(stored, headers=master_key_header).json() == before
    assert fake_db.state.opened == []


def test_a_first_connection_is_refused_and_a_qdrant_one_is_not(
    client: TestClient, master_key_header: dict[str, str], url: str
) -> None:
    assert client.put(url, json=_POSTGRES, headers=master_key_header).status_code == 403
    assert client.get(url, headers=master_key_header).status_code == 404
    assert client.put(url, json=_QDRANT, headers=master_key_header).status_code == 200
    assert client.patch(url, json={"provider": "pgvector"}, headers=master_key_header).status_code == 403
    assert client.post(f"{url}/test", headers=master_key_header).json()["last_probe"]["ok"] is True


@pytest.mark.parametrize("way_out", ["delete", "put_qdrant", "patch_qdrant"])
def test_a_stored_one_can_still_be_left(
    client: TestClient, master_key_header: dict[str, str], stored: str, switch: Callable[[bool], None], way_out: str
) -> None:
    switch(False)
    if way_out == "delete":
        assert client.delete(stored, headers=master_key_header).status_code in (200, 204)
        assert client.get(stored, headers=master_key_header).status_code == 404
    else:
        changed = client.request(way_out.partition("_")[0], stored, json=_QDRANT, headers=master_key_header)
        assert (changed.status_code, changed.json().get("provider")) == (200, "qdrant"), changed.text


def test_no_store_is_made_or_searched_on_a_stored_one(
    client: TestClient,
    api_key_header: dict[str, str],
    stored: str,
    switch: Callable[[bool], None],
    fake_db: FakeDatabases,
) -> None:
    store_id, file_id = _attached(client, api_key_header)
    _ingest(client, fake_db)
    assert _file(client, api_key_header, store_id, file_id)["status"] == "completed"
    search = {"json": {"query": "hello"}, "headers": api_key_header}
    assert client.post(f"{_STORES}/{store_id}/search", **cast(Any, search)).status_code == 200

    switch(False)
    opened = len(fake_db.state.opened)
    for refused in (
        client.post(f"{_STORES}/{store_id}/search", **cast(Any, search)),
        client.post(_STORES, json={}, headers=api_key_header),
    ):
        assert refused.status_code == 403, refused.text
        assert _SETTING in refused.text
    assert len(fake_db.state.opened) == opened


def test_a_file_attached_to_one_fails_with_the_setting_named_and_resumes_once_it_is_on(
    client: TestClient,
    api_key_header: dict[str, str],
    stored: str,
    switch: Callable[[bool], None],
    fake_db: FakeDatabases,
) -> None:
    store_id, file_id = _attached(client, api_key_header)
    switch(False)
    opened = len(fake_db.state.opened)
    _ingest(client, fake_db)
    failed = _file(client, api_key_header, store_id, file_id)
    assert failed["status"] == "failed"
    assert _SETTING in failed["last_error"]["message"]
    assert len(fake_db.state.opened) == opened

    switch(True)
    again = client.post(f"{_STORES}/{store_id}/files", json={"file_id": file_id}, headers=api_key_header)
    assert again.status_code == 200, again.text
    _ingest(client, fake_db)
    assert _file(client, api_key_header, store_id, file_id)["status"] == "completed"


def test_the_sweep_of_kept_chunks_dials_none(
    client: TestClient,
    api_key_header: dict[str, str],
    stored: str,
    switch: Callable[[bool], None],
    fake_db: FakeDatabases,
    test_db: Session,
) -> None:
    store_id, file_id = _attached(client, api_key_header)
    switch(False)
    _ingest(client, fake_db)
    job = test_db.execute(select(VectorStoreJob).where(VectorStoreJob.file_id == file_id)).scalar_one()
    job.kept_until = datetime.now(UTC)
    test_db.commit()

    opened = len(fake_db.state.opened)
    portal = client.portal
    assert portal is not None
    worker = _worker(client, fake_db, lambda: datetime.now(UTC) + timedelta(hours=1))
    assert portal.call(worker.sweep_kept) is True
    assert len(fake_db.state.opened) == opened


@pytest.mark.parametrize("connection_deleted", [False, True])
def test_the_removal_worker_dials_none_and_says_why(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    stored: str,
    switch: Callable[[bool], None],
    fake_db: FakeDatabases,
    test_db: Session,
    caplog: pytest.LogCaptureFixture,
    connection_deleted: bool,
) -> None:
    store_id, _ = _attached(client, api_key_header)
    assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    if connection_deleted:
        assert client.delete(stored, headers=master_key_header).status_code in (200, 204)
    collection = f"otari_{store_id}_v1"
    switch(False)
    opened = len(fake_db.state.opened)
    with caplog.at_level(logging.WARNING):
        assert run_removals(client, fake_db) >= 1
    assert _SETTING in caplog.text
    assert len(fake_db.state.opened) == opened and collection in fake_db.state.collections
    test_db.expire_all()
    waiting = test_db.execute(select(VectorStoreLeftover)).scalars().all()
    assert waiting and all(_SETTING in (row.last_error or "") for row in waiting)

    switch(True)
    run_removals_to_the_end(client, fake_db)
    assert collection not in fake_db.state.collections


@pytest.mark.parametrize("failed_before", [False, True])
def test_a_removal_the_setting_holds_for_a_day_is_given_up_and_listed(
    client: TestClient,
    api_key_header: dict[str, str],
    stored: str,
    switch: Callable[[bool], None],
    fake_db: FakeDatabases,
    test_db: Session,
    failed_before: bool,
) -> None:
    # Two: one is tried, and the other only ever held back with it.
    stores = {_attached(client, api_key_header)[0] for _ in range(2)}
    for store_id in stores:
        assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    if failed_before:
        for row in test_db.execute(select(VectorStoreLeftover)).scalars():
            row.last_error, row.failures = "network", 1
        test_db.commit()
    switch(False)
    opened = len(fake_db.state.opened)
    run_removals(client, fake_db)
    run_removals(client, fake_db, later=GIVE_UP_AFTER + timedelta(minutes=1))
    assert len(fake_db.state.opened) == opened
    assert test_db.execute(select(VectorStoreLeftover)).first() is None
    given_up = test_db.execute(select(ForgottenVectorStore)).scalars().all()
    assert {row.vector_store_id for row in given_up} == stores
    assert {row.reason for row in given_up} == {"database_not_allowed"}


def test_the_deployments_own_postgres_is_not_affected(
    client: TestClient, api_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch, fake_db: FakeDatabases
) -> None:
    config = cast(Any, client.app).state.config
    monkeypatch.setattr(config, "vector_store_database_provider", "pgvector")
    monkeypatch.setattr(config, "vector_store_database_url", f"postgresql://u:p@10.0.0.5/{uuid.uuid4().hex}")
    monkeypatch.setattr(config, "vector_store_default_embedding_model", "openai:text-embedding-3-small")
    monkeypatch.setattr(config, "vector_store_default_embedding_dimension", 8)
    assert getattr(config, _SETTING) is False
    store_id, file_id = _attached(client, api_key_header)
    _ingest(client, fake_db)
    assert _file(client, api_key_header, store_id, file_id)["status"] == "completed"
    assert client.post(f"{_STORES}/{store_id}/search", json={"query": "x"}, headers=api_key_header).status_code == 200
    assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    run_removals_to_the_end(client, fake_db)
    assert fake_db.state.collections == {}
    assert {(database.provider, database.tenant_chosen) for database in fake_db.state.opened} == {("pgvector", False)}
