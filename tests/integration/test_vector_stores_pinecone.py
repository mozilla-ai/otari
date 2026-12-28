"""A workspace's own Pinecone, from connecting a key to deleting what was written, through the real opener and the
real pinned transport.

Only the network is replaced: any-vector's own stand-in for the service answers, one project per key, and every
Pinecone host name resolves to one public address.
"""

from __future__ import annotations

import importlib.util
import ipaddress
import logging
from collections.abc import Callable, Iterator, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from any_vector.providers import pinecone as provider
from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.models.api_keys import APIKey
from gateway.models.vector_stores import (
    VectorDatabaseConnection,
    VectorStore,
    VectorStoreLeftover,
    VectorStoreRemovalDatabase,
)
from gateway.services.secret_box import decrypt_secret, generate_secret_key
from gateway.services.vector_stores import VectorStoreIngestion, VectorStoreService, _database
from gateway.services.vector_stores import _ingestion as _ingestion_module
from gateway.services.vector_stores._database import AnyVectorDatabases, OwnedDatabaseTransport, operator_database
from gateway.services.web_retrieval_network import SystemAddressResolver

from ._vector_database_fake import run_removals, run_removals_to_the_end
from .test_vector_database_postgres_connection import pem_and_key  # noqa: F401 - a fixture
from .test_vector_store_ingestion import (  # noqa: F401 - embeddings is a fixture
    Clock,
    Embeddings,
    _attach,
    _file,
    _run,
    _store,
    _worker,
    embeddings,
)

_FAKE = Path(__file__).parents[2] / "any-vector" / "tests" / "pinecone_fake.py"
_STORES = f"{API_ROOT}/vector_stores"
_MODEL = "openai:text-embedding-3-small"
_KEY = "pinecone-fake-secret-1234"
_OTHER_KEY = "pinecone-fake-secret-5678"


def _fake_pinecone(**settings: Any) -> Any:
    spec = importlib.util.spec_from_file_location("any_vector_pinecone_fake", _FAKE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FakePinecone(**settings)


class Service:
    """Pinecone as every customer reaches it: one address, and the key says whose project it is."""

    def __init__(self) -> None:
        self.projects: dict[str, Any] = {_KEY: _fake_pinecone(lag=0), _OTHER_KEY: _fake_pinecone(lag=0)}
        self.hosts: set[str] = set()
        self.down = False
        self.before: Callable[[httpx.Request], None] | None = None

    @property
    def mine(self) -> Any:
        return self.projects[_KEY]

    @property
    def other(self) -> Any:
        return self.projects[_OTHER_KEY]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        # The pinned transport dials the address it checked and names the server in the Host header.
        assert request.url.host == "1.1.1.1" and request.url.port is None
        request.url = request.url.copy_with(host=request.headers["Host"])
        self.hosts.add(request.url.host)
        if self.down:
            raise httpx.ConnectError("down", request=request)
        if self.before is not None:
            self.before(request)
        project = self.projects.get(request.headers["Api-Key"])
        if project is None:
            return httpx.Response(401, json={"error": {"code": "UNAUTHENTICATED", "message": "Invalid API key"}})
        answer: httpx.Response = project.handle(request)
        return answer


@pytest.fixture
def service(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Service]:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    cast(Any, client.app).state.file_store = LocalDirFileStore(str(tmp_path))
    server = Service()

    async def resolve(self: SystemAddressResolver, host: str, port: int) -> Sequence[Any]:
        assert host.endswith("pinecone.io"), host
        return [ipaddress.ip_address("1.1.1.1")]

    async def pause(seconds: float) -> None:
        return None

    monkeypatch.setattr(SystemAddressResolver, "resolve", resolve)
    monkeypatch.setattr(
        _database,
        "_new_client",
        lambda: httpx.AsyncClient(
            transport=OwnedDatabaseTransport(transport_factory=lambda: httpx.MockTransport(server)),
            follow_redirects=False,
        ),
    )
    monkeypatch.setattr(_database, "_clients", type(_database._clients)())
    monkeypatch.setattr(provider, "_sleep", pause)
    monkeypatch.setattr(provider, "_locations", provider._Locations())
    monkeypatch.setattr(_ingestion_module, "_pause", pause)
    yield server


@pytest.fixture
def workspace_id(api_key_obj: dict[str, Any], test_db: Session) -> str:
    key = test_db.get(APIKey, api_key_obj["id"])
    assert key is not None and key.workspace_id is not None
    return str(key.workspace_id)


def _url(workspace_id: str) -> str:
    return f"{API_ROOT}/workspaces/{workspace_id}/vector-database"


def _connect(client: TestClient, headers: dict[str, str], workspace_id: str, **fields: Any) -> httpx.Response:
    body = {"provider": "pinecone", "api_key": _KEY, "default_embedding_model": _MODEL, **fields}
    return cast(httpx.Response, client.put(_url(workspace_id), json=body, headers=headers))


def _documents(project: Any) -> int:
    return sum(len(held.applied) for index in project.indexes.values() for held in index.namespaces.values())


def _namespaces(project: Any) -> list[str]:
    return [name for index in project.indexes.values() for name in index.namespaces]


@pytest.fixture
def connected(
    client: TestClient, master_key_header: dict[str, str], workspace_id: str, service: Service
) -> dict[str, Any]:
    response = _connect(client, master_key_header, workspace_id)
    assert response.status_code == 200, response.text
    result: dict[str, Any] = response.json()
    return result


def test_a_key_is_all_a_connection_needs(
    client: TestClient, master_key_header: dict[str, str], workspace_id: str, connected: dict[str, Any]
) -> None:
    assert (connected["api_base"], connected["region"]) == ("https://api.pinecone.io", None)
    tested = client.post(f"{_url(workspace_id)}/test", headers=master_key_header).json()["last_probe"]
    assert tested["ok"] is True
    assert tested["capabilities"] == ["delete_by_filter", "hybrid_search", "keyword_search"]


@pytest.mark.parametrize(
    ("fields", "named"),
    [
        ({"api_base": "https://pinecone.evil.example"}, "api_base"),
        ({"api_base": "https://user@api.pinecone.io"}, "api_base"),
        ({"api_base": "http://api.pinecone.io"}, "api_base"),
        ({"region": "us-east-1"}, "region"),
        ({"api_key": None}, "api_key"),
        ({"provider": "qdrant"}, "api_base"),
        ({"provider": "qdrant", "api_base": "https://1.1.1.1", "region": "aws/us-east-1"}, "region"),
    ],
)
def test_what_a_connection_cannot_be_is_refused_by_name(
    client: TestClient,
    master_key_header: dict[str, str],
    workspace_id: str,
    service: Service,
    fields: dict[str, Any],
    named: str,
) -> None:
    refused = _connect(client, master_key_header, workspace_id, **fields)
    assert refused.status_code == 400, refused.text
    assert refused.json()["detail"].startswith(named)
    assert service.hosts == set()


def test_a_connection_moves_to_and_from_pinecone(
    client: TestClient, master_key_header: dict[str, str], workspace_id: str, connected: dict[str, Any]
) -> None:
    def patch(**fields: Any) -> httpx.Response:
        return cast(httpx.Response, client.patch(_url(workspace_id), json=fields, headers=master_key_header))

    assert patch(region="gcp/europe-west4").json()["region"] == "gcp/europe-west4"
    assert patch(api_key=None).status_code == 400
    assert patch(api_base="https://1.1.1.1").status_code == 400
    assert patch(provider="qdrant", api_key="k").json()["detail"].startswith("api_base")
    moved = patch(provider="qdrant", api_base="https://1.1.1.1", api_key="k").json()
    assert (moved["provider"], moved["region"]) == ("qdrant", None)
    back = patch(provider="pinecone", api_key=_KEY).json()
    assert (back["provider"], back["api_base"]) == ("pinecone", "https://api.pinecone.io")


def test_a_file_is_ingested_searched_and_deleted(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    connected: dict[str, Any],
    service: Service,
    embeddings: Embeddings,  # noqa: F811
) -> None:
    store_id, other_store = _store(client, api_key_header), _store(client, api_key_header)
    file_id = _attach(client, api_key_header, store_id, attributes={"team": "docs", "page": 3})
    _attach(client, api_key_header, other_store)
    worker = _worker(client, AnyVectorDatabases())
    while _run(client, worker):
        pass
    assert _file(client, api_key_header, store_id, file_id)["status"] == "completed"
    [index] = service.mine.indexes
    assert index.startswith("otari-") and index.endswith("-cosine-aws-us-east-1")

    found = client.post(
        f"{_STORES}/{store_id}/search",
        json={"query": "the", "filters": {"type": "eq", "key": "page", "value": 3}},
        headers=api_key_header,
    )
    assert found.status_code == 200, found.text
    assert {hit["file_id"] for hit in found.json()["data"]} == {file_id}
    assert found.json()["data"][0]["attributes"] == {"team": "docs", "page": 3}

    before = _documents(service.mine)
    removed = client.delete(f"{_STORES}/{store_id}/files/{file_id}", headers=api_key_header)
    assert removed.status_code == 200, removed.text
    run_removals_to_the_end(client, AnyVectorDatabases())
    assert _documents(service.mine) == before // 2

    for each in (store_id, other_store):
        assert client.delete(f"{_STORES}/{each}", headers=api_key_header).status_code == 200
    run_removals_to_the_end(client, AnyVectorDatabases())
    assert _namespaces(service.mine) == []
    assert list(service.mine.indexes) == [index]
    assert all(host.endswith("pinecone.io") for host in service.hosts)


def test_a_store_of_another_width_gets_an_index_of_its_own(
    client: TestClient, api_key_header: dict[str, str], connected: dict[str, Any], service: Service
) -> None:
    for dimension in (4, 8, 8):
        body = {"embedding_model": _MODEL, "embedding_dimension": dimension}
        created = client.post(_STORES, json=body, headers=api_key_header)
        assert created.status_code == 200, created.text
    assert [len(index.namespaces) for _, index in sorted(service.mine.indexes.items())] == [1, 2]


def test_a_file_is_completed_once_searches_find_it(
    client: TestClient,
    api_key_header: dict[str, str],
    connected: dict[str, Any],
    service: Service,
    embeddings: Embeddings,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service.mine.lag = 3
    statuses: list[str] = []
    store_id = _store(client, api_key_header)
    file_id = _attach(client, api_key_header, store_id)

    async def pause(seconds: float) -> None:
        statuses.append("waited")

    monkeypatch.setattr(_ingestion_module, "_pause", pause)
    _run(client, _worker(client, AnyVectorDatabases()))
    assert statuses == ["waited"] * 3
    assert _file(client, api_key_header, store_id, file_id)["status"] == "completed"


def test_a_file_whose_wait_runs_out_or_fails_is_completed_anyway(
    client: TestClient,
    api_key_header: dict[str, str],
    connected: dict[str, Any],
    service: Service,
    embeddings: Embeddings,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    service.mine.lag = 1_000_000

    async def out_of_time(seconds: float) -> None:
        raise TimeoutError

    async def goes_down(seconds: float) -> None:
        if service.down:
            raise TimeoutError
        service.down = True

    for pause in (out_of_time, goes_down):
        service.down = False
        monkeypatch.setattr(_ingestion_module, "_pause", pause)
        store_id = _store(client, api_key_header)
        file_id = _attach(client, api_key_header, store_id)
        with caplog.at_level(logging.WARNING):
            _run(client, _worker(client, AnyVectorDatabases()))
        assert _file(client, api_key_header, store_id, file_id)["status"] == "completed"
        assert "before searches were seen to find it" in caplog.text
        caplog.clear()


def test_the_plans_index_limit_fails_the_file_with_what_to_do_and_a_retry_carries_on(
    client: TestClient,
    api_key_header: dict[str, str],
    connected: dict[str, Any],
    service: Service,
    embeddings: Embeddings,  # noqa: F811
) -> None:
    service.mine.max_indexes = 0
    store_id = _store(client, api_key_header)
    file_id = _attach(client, api_key_header, store_id)
    _run(client, _worker(client, AnyVectorDatabases()))
    failed = _file(client, api_key_header, store_id, file_id)
    assert failed["status"] == "failed"
    assert "the account has reached its plan's limit on indexes" in failed["last_error"]["message"]
    service.mine.max_indexes = 5
    again = client.post(f"{_STORES}/{store_id}/files", json={"file_id": file_id}, headers=api_key_header)
    assert again.status_code == 200, again.text
    _run(client, _worker(client, AnyVectorDatabases()))
    assert _file(client, api_key_header, store_id, file_id)["status"] == "completed"


def _ingested(client: TestClient, headers: dict[str, str]) -> tuple[str, str]:
    store_id = _store(client, headers)
    file_id = _attach(client, headers, store_id)
    _run(client, _worker(client, AnyVectorDatabases()))
    assert _file(client, headers, store_id, file_id)["status"] == "completed"
    return store_id, file_id


@pytest.mark.parametrize("method", ["put", "patch"])
def test_a_key_for_another_project_is_refused_while_stores_are_in_the_first(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    connected: dict[str, Any],
    service: Service,
    embeddings: Embeddings,  # noqa: F811
    method: str,
) -> None:
    _ingested(client, api_key_header)

    def change(key: str) -> httpx.Response:
        if method == "put":
            return _connect(client, master_key_header, workspace_id, api_key=key)
        return cast(httpx.Response, client.patch(_url(workspace_id), json={"api_key": key}, headers=master_key_header))

    for key in (_OTHER_KEY, "revoked-key-0000000000000"):
        refused = change(key)
        assert refused.status_code == 400, refused.text
        assert refused.json()["detail"].startswith("api_key must be for the pinecone account")
        assert key not in refused.text
    service.projects["rotated-key-for-the-same"] = service.mine
    service.down = True
    assert change("rotated-key-for-the-same").status_code == 400
    assert change(_KEY).status_code == 200
    service.down = False
    assert change("rotated-key-for-the-same").status_code == 200


_SECRET = "a-secret-of-another-database"
_POSTGRES = "postgresql://otari@1.1.1.1/app"


@pytest.fixture
def dialed(service: Service, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every host a request or a lookup names from here on."""
    seen: list[str] = []
    service.before = lambda request: seen.append(request.url.host)
    lookup = SystemAddressResolver.resolve

    async def resolve(self: SystemAddressResolver, host: str, port: int) -> Sequence[Any]:
        seen.append(host)
        return await lookup(self, host, port)

    def no_pools() -> Any:
        raise AssertionError("PostgreSQL was dialed")

    monkeypatch.setattr(SystemAddressResolver, "resolve", resolve)
    monkeypatch.setattr(_database, "_new_pools", no_pools)
    return seen


@pytest.mark.parametrize("method", ["put", "patch", "patch naming the provider"])
@pytest.mark.parametrize(
    ("fields", "named"),
    [
        ({"api_base": "https://mine.qdrant.example:6333", "api_key": _SECRET}, "api_base"),
        ({"api_base": _POSTGRES, "api_key": _SECRET}, "api_base"),
        ({"api_base": _POSTGRES.replace("@", f":{_SECRET}@")}, "api_base"),
        ({"api_key": _SECRET, "ca_certificate": "not a certificate"}, "ca_certificate"),
        ({"api_key": _SECRET, "region": "nowhere"}, "region"),
    ],
)
def test_a_change_pinecone_cannot_take_is_refused_before_anything_is_dialed(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    connected: dict[str, Any],
    dialed: list[str],
    embeddings: Embeddings,  # noqa: F811
    method: str,
    fields: dict[str, Any],
    named: str,
) -> None:
    _ingested(client, api_key_header)
    dialed.clear()
    if method == "put":
        refused = _connect(client, master_key_header, workspace_id, **fields)
    else:
        body = fields if method == "patch" else {"provider": "pinecone", **fields}
        refused = cast(httpx.Response, client.patch(_url(workspace_id), json=body, headers=master_key_header))
    assert refused.status_code == 400, refused.text
    assert refused.json()["detail"].startswith(named)
    assert _SECRET not in refused.text
    assert dialed == []


def test_a_certificate_is_refused_for_pinecone_before_the_key_is_tried(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    connected: dict[str, Any],
    dialed: list[str],
    embeddings: Embeddings,  # noqa: F811
    pem_and_key: tuple[str, str],  # noqa: F811
) -> None:
    _ingested(client, api_key_header)
    dialed.clear()
    body = {"api_key": _SECRET, "ca_certificate": pem_and_key[0]}
    refused = client.patch(_url(workspace_id), json=body, headers=master_key_header)
    assert refused.status_code == 400, refused.text
    assert refused.json()["detail"].startswith("ca_certificate is not supported for pinecone")
    assert dialed == []


@pytest.mark.parametrize(
    "stored",
    [
        {"provider": "qdrant", "api_base": "https://1.1.1.1:6333", "api_key": "k"},
        {"provider": "pgvector", "api_base": _POSTGRES, "api_key": "k"},
    ],
    ids=["qdrant", "pgvector"],
)
@pytest.mark.parametrize(
    ("fields", "named"),
    [
        ({"api_key": _KEY, "region": "aws/us-east-1"}, "region"),
        ({"provider": "pinecone", "api_base": "https://1.1.1.1:6333", "api_key": _KEY}, "api_base"),
        ({"provider": "pinecone"}, "api_key"),
        ({"provider": "pinecone", "api_key": _KEY}, None),
    ],
)
def test_a_pinecone_shaped_change_to_another_database_dials_nothing(
    client: TestClient,
    master_key_header: dict[str, str],
    workspace_id: str,
    dialed: list[str],
    monkeypatch: pytest.MonkeyPatch,
    stored: dict[str, Any],
    fields: dict[str, Any],
    named: str | None,
) -> None:
    monkeypatch.setattr(cast(Any, client.app).state.config, "vector_store_workspace_postgres_enabled", True)
    assert _connect(client, master_key_header, workspace_id, **stored).status_code == 200
    dialed.clear()
    answer = client.patch(_url(workspace_id), json=fields, headers=master_key_header)
    if named is None:
        assert (answer.status_code, answer.json()["provider"]) == (200, "pinecone")
    else:
        assert answer.status_code == 400, answer.text
        assert answer.json()["detail"].startswith(named)
    assert dialed == []


@pytest.mark.parametrize("method", ["put", "patch", "patch naming the provider"])
@pytest.mark.parametrize(
    "address",
    [
        "https://api.pinecone.io",
        "https://API.pinecone.io.:6333/v1",
        "http://api.pinecone.io",
        "https://api\u3002pinecone\u3002io",
        "https://api\uff0epinecone\uff0eio",
    ],
)
def test_pinecones_address_is_refused_for_another_provider(
    client: TestClient,
    master_key_header: dict[str, str],
    workspace_id: str,
    dialed: list[str],
    method: str,
    address: str,
) -> None:
    stored = {"provider": "qdrant", "api_base": "https://1.1.1.1:6333", "api_key": "k"}
    assert _connect(client, master_key_header, workspace_id, **stored).status_code == 200
    dialed.clear()
    fields = {"api_base": address, "api_key": _SECRET}
    if method == "put":
        refused = _connect(client, master_key_header, workspace_id, provider="qdrant", **fields)
    else:
        body = fields if method == "patch" else {"provider": "qdrant", **fields}
        refused = cast(httpx.Response, client.patch(_url(workspace_id), json=body, headers=master_key_header))
    assert refused.status_code == 400, refused.text
    assert refused.json()["detail"] == "api_base is pinecone's own address: set provider to pinecone"
    assert dialed == []
    assert client.get(_url(workspace_id), headers=master_key_header).json()["api_base"] == stored["api_base"]


_QDRANT = {"provider": "qdrant", "api_base": "https://1.1.1.1:6333"}
_OTHER_QDRANT = {"provider": "qdrant", "api_base": "https://8.8.8.8:6333"}
_PINECONE = {"provider": "pinecone", "api_base": "https://api.pinecone.io"}


@pytest.mark.parametrize(("first", "then"), [(_PINECONE, _QDRANT), (_QDRANT, _PINECONE), (_QDRANT, _OTHER_QDRANT)])
def test_a_key_is_not_saved_on_a_connection_that_moved_while_it_was_checked(
    client: TestClient,
    master_key_header: dict[str, str],
    workspace_id: str,
    service: Service,
    test_db: Session,
    monkeypatch: pytest.MonkeyPatch,
    first: dict[str, str],
    then: dict[str, str],
) -> None:
    assert _connect(client, master_key_header, workspace_id, **first).status_code == 200
    check = VectorStoreService._check_new_key

    async def moved_meanwhile(self: VectorStoreService, *args: Any) -> Any:
        result = await check(self, *args)
        test_db.execute(update(VectorDatabaseConnection).values(**then))
        test_db.commit()
        return result

    monkeypatch.setattr(VectorStoreService, "_check_new_key", moved_meanwhile)

    def patch(**fields: Any) -> httpx.Response:
        return cast(httpx.Response, client.patch(_url(workspace_id), json=fields, headers=master_key_header))

    refused = patch(api_key=_SECRET)
    assert refused.status_code == 409, refused.text
    test_db.expire_all()
    row = test_db.execute(select(VectorDatabaseConnection)).scalar_one()
    assert (row.provider, row.api_base) == (then["provider"], then["api_base"])
    assert row.encrypted_api_key is not None and decrypt_secret(row.encrypted_api_key) == _KEY


def test_a_connection_already_at_pinecones_address_can_change_all_but_its_key(
    client: TestClient, master_key_header: dict[str, str], workspace_id: str, service: Service, test_db: Session
) -> None:
    assert _connect(client, master_key_header, workspace_id, **_QDRANT).status_code == 200
    test_db.execute(update(VectorDatabaseConnection).values(api_base=_PINECONE["api_base"]))
    test_db.commit()

    def patch(**fields: Any) -> httpx.Response:
        return cast(httpx.Response, client.patch(_url(workspace_id), json=fields, headers=master_key_header))

    assert patch(default_embedding_model="openai:text-embedding-3-large").status_code == 200
    refused = patch(api_key=_SECRET)
    assert refused.status_code == 400, refused.text
    assert "set provider to pinecone" in refused.text
    cleared = patch(api_key=None)
    assert (cleared.status_code, cleared.json()["has_api_key"]) == (200, False)
    assert patch(**_PINECONE, api_key=_KEY).json()["provider"] == "pinecone"


def test_a_removal_keeps_the_key_of_the_project_its_chunks_are_in(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    connected: dict[str, Any],
    service: Service,
    test_db: Session,
    embeddings: Embeddings,  # noqa: F811
) -> None:
    store_id, _ = _ingested(client, api_key_header)
    assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    assert _connect(client, master_key_header, workspace_id, api_key=_OTHER_KEY).status_code == 200
    run_removals(client, AnyVectorDatabases())
    assert _namespaces(service.mine) == []
    run_removals(client, AnyVectorDatabases(), later=timedelta(hours=2))
    test_db.expire_all()
    assert test_db.execute(select(VectorStoreLeftover)).first() is None
    assert test_db.execute(select(VectorStoreRemovalDatabase)).first() is None


def test_a_removal_uses_a_new_key_of_the_same_project(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    connected: dict[str, Any],
    service: Service,
    embeddings: Embeddings,  # noqa: F811
) -> None:
    store_id, _ = _ingested(client, api_key_header)
    assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    project = service.projects["rotated-key-for-the-same"] = service.mine
    assert _connect(client, master_key_header, workspace_id, api_key="rotated-key-for-the-same").status_code == 200
    del service.projects[_KEY]
    run_removals(client, AnyVectorDatabases())
    assert _namespaces(project) == []


def test_a_collection_made_while_the_key_changed_is_not_recorded_as_the_new_projects(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    connected: dict[str, Any],
    service: Service,
    test_db: Session,
    embeddings: Embeddings,  # noqa: F811
) -> None:
    from gateway.services.secret_box import encrypt_secret  # noqa: PLC0415

    store_id = _store(client, api_key_header)
    file_id = _attach(client, api_key_header, store_id)

    def change_the_key(request: httpx.Request) -> None:
        if request.method == "POST" and request.url.path == "/namespaces":
            service.before = None
            row = test_db.execute(select(VectorDatabaseConnection)).scalar_one()
            row.encrypted_api_key = encrypt_secret(_OTHER_KEY)
            row.revision += 1
            test_db.commit()

    service.before = change_the_key
    clock = Clock()
    worker = _worker(client, AnyVectorDatabases(), clock=clock)
    _run(client, worker)
    test_db.expire_all()
    store = test_db.get(VectorStore, store_id)
    assert store is not None and store.collection_created is False
    run_removals_to_the_end(client, AnyVectorDatabases())
    assert _namespaces(service.mine) == []
    assert test_db.execute(select(VectorStoreRemovalDatabase)).first() is None

    clock.now += timedelta(minutes=5)
    _run(client, worker)
    assert _file(client, api_key_header, store_id, file_id)["status"] == "completed"
    assert _namespaces(service.other) == [store.collection_name]


def test_a_store_made_while_the_key_changed_is_not_saved(
    client: TestClient,
    api_key_header: dict[str, str],
    connected: dict[str, Any],
    service: Service,
    test_db: Session,
) -> None:
    from gateway.services.secret_box import encrypt_secret  # noqa: PLC0415

    def change_the_key(request: httpx.Request) -> None:
        if request.method == "POST" and request.url.path == "/namespaces":
            service.before = None
            row = test_db.execute(select(VectorDatabaseConnection)).scalar_one()
            row.encrypted_api_key = encrypt_secret(_OTHER_KEY)
            test_db.commit()

    service.before = change_the_key
    created = client.post(_STORES, json={"embedding_model": _MODEL, "embedding_dimension": 4}, headers=api_key_header)
    assert created.status_code == 409, created.text
    assert _namespaces(service.mine) == []


def test_the_region_says_where_new_indexes_go(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    service: Service,
) -> None:
    assert _connect(client, master_key_header, workspace_id, region="aws/eu-west-1").status_code == 200
    body = {"embedding_model": _MODEL, "embedding_dimension": 4}
    refused = client.post(_STORES, json=body, headers=api_key_header)
    assert refused.status_code == 502
    assert "cannot create an index in the connection's region" in refused.json()["detail"]
    asked = [r for r in service.mine.requests if r.method == "POST" and r.url.path == "/indexes"]
    assert b'"region":"eu-west-1"' in asked[0].content.replace(b" ", b"")


def test_the_deployments_pinecone_needs_no_url() -> None:
    config = GatewayConfig(
        vector_store_database_provider="pinecone",
        vector_store_database_api_key=_KEY,
        vector_store_database_name="ours",
        vector_store_database_region="gcp/europe-west4",
    )
    database = operator_database(config)
    assert (database.api_base, database.region) == ("https://api.pinecone.io", "gcp/europe-west4")


def test_a_key_rotated_while_the_collection_was_made_keeps_what_another_worker_recorded(
    client: TestClient,
    api_key_header: dict[str, str],
    connected: dict[str, Any],
    service: Service,
    test_db: Session,
    embeddings: Embeddings,  # noqa: F811
) -> None:
    from gateway.services.secret_box import encrypt_secret  # noqa: PLC0415

    rotated = "rotated-key-for-the-same"
    service.projects[rotated] = service.mine
    store_id = _store(client, api_key_header)
    file_id = _attach(client, api_key_header, store_id)

    def rotate(request: httpx.Request) -> None:
        if request.method == "POST" and request.url.path == "/namespaces":
            service.before = None
            row = test_db.execute(select(VectorDatabaseConnection)).scalar_one()
            row.encrypted_api_key = encrypt_secret(rotated)
            store = test_db.get(VectorStore, store_id)
            assert store is not None
            store.collection_created, store.embedding_dimension = True, embeddings.dimension
            test_db.commit()

    service.before = rotate
    _run(client, _worker(client, AnyVectorDatabases()))
    assert _file(client, api_key_header, store_id, file_id)["status"] == "completed"
    assert _documents(service.mine) > 0


def test_a_chunk_of_padding_is_cut_to_what_a_record_holds(
    client: TestClient,
    api_key_header: dict[str, str],
    connected: dict[str, Any],
    service: Service,
    embeddings: Embeddings,  # noqa: F811
) -> None:
    store_id = _store(client, api_key_header)
    whole = {"type": "static", "static": {"max_chunk_size_tokens": 4096, "chunk_overlap_tokens": 0}}
    padded = "\n".join("cell" + " " * 400 + "cell" + " " * 400 + "end" for _ in range(300)).encode()
    file_id = _attach(client, api_key_header, store_id, content=padded, chunking=whole)
    _run(client, _worker(client, AnyVectorDatabases()))
    attached = _file(client, api_key_header, store_id, file_id)
    assert attached["status"] == "completed", attached
    [index] = service.mine.indexes.values()
    [held] = index.namespaces.values()
    assert any("chunk_part" in document for document in held.applied.values())


def _set_key(test_db: Session, key: str) -> None:
    from gateway.services.secret_box import encrypt_secret  # noqa: PLC0415

    row = test_db.execute(select(VectorDatabaseConnection)).scalar_one()
    row.encrypted_api_key = encrypt_secret(key)
    row.revision += 1
    test_db.commit()


def _listed(client: TestClient, headers: dict[str, str], workspace_id: str) -> list[dict[str, Any]]:
    response = client.get(f"{API_ROOT}/workspaces/{workspace_id}/vector-stores/forgotten", headers=headers)
    assert response.status_code == 200, response.text
    return cast(list[dict[str, Any]], response.json()["data"])


def test_a_key_changed_and_changed_back_loses_nothing_another_worker_wrote(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    connected: dict[str, Any],
    service: Service,
    test_db: Session,
    embeddings: Embeddings,  # noqa: F811
) -> None:
    store_id = _store(client, api_key_header)
    first, second = (_attach(client, api_key_header, store_id) for _ in range(2))
    seen: list[str] = []

    def change_and_change_back(request: httpx.Request) -> None:
        if request.method == "POST" and request.url.path == "/namespaces" and not seen:
            seen.append("made")
            _set_key(test_db, _OTHER_KEY)
        elif seen == ["made"] and request.headers["Api-Key"] == _OTHER_KEY:
            seen.append("back")
            _set_key(test_db, _KEY)

    service.before = change_and_change_back
    clock = Clock()
    worker = _worker(client, AnyVectorDatabases(), clock=clock)
    _run(client, worker)
    assert seen == ["made", "back"]
    _run(client, worker)
    done = [f for f in (first, second) if _file(client, api_key_header, store_id, f)["status"] == "completed"]
    assert len(done) == 1
    written = _documents(service.mine)
    assert written > 0
    run_removals_to_the_end(client, AnyVectorDatabases())
    assert _documents(service.mine) == written
    test_db.expire_all()
    assert test_db.execute(select(VectorStoreLeftover)).first() is None
    assert test_db.execute(select(VectorStoreRemovalDatabase)).first() is None


def test_a_store_moves_off_a_collection_left_in_doubt_before_it_is_dropped(
    client: TestClient,
    api_key_header: dict[str, str],
    connected: dict[str, Any],
    service: Service,
    test_db: Session,
    embeddings: Embeddings,  # noqa: F811
) -> None:
    rotated = "rotated-key-for-the-same"
    service.projects[rotated] = service.mine
    store_id = _store(client, api_key_header)
    file_id = _attach(client, api_key_header, store_id)
    steps: list[str] = []

    def rotate_and_go_down(request: httpx.Request) -> None:
        if request.method == "POST" and request.url.path == "/namespaces" and not steps:
            steps.append("rotated")
            _set_key(test_db, rotated)
        elif request.headers["Api-Key"] == rotated:
            raise httpx.ConnectError("down", request=request)

    service.before = rotate_and_go_down
    clock = Clock()
    worker = _worker(client, AnyVectorDatabases(), clock=clock)
    _run(client, worker)
    [left] = _namespaces(service.mine)
    run_removals(client, AnyVectorDatabases())
    assert _namespaces(service.mine) == []
    service.before = None
    clock.now += timedelta(minutes=5)
    _run(client, worker)
    assert _file(client, api_key_header, store_id, file_id)["status"] == "completed"
    assert left not in _namespaces(service.mine)
    run_removals(client, AnyVectorDatabases(), later=timedelta(hours=2))
    assert _documents(service.mine) > 0
    test_db.expire_all()
    assert test_db.execute(select(VectorStoreLeftover)).first() is None


def test_an_abandoned_collection_that_could_not_be_dropped_is_listed_under_its_own_name(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    connected: dict[str, Any],
    service: Service,
    test_db: Session,
    embeddings: Embeddings,  # noqa: F811
) -> None:
    project = service.mine
    store_id = _store(client, api_key_header)
    _attach(client, api_key_header, store_id)

    def revoke(request: httpx.Request) -> None:
        if request.method == "POST" and request.url.path == "/namespaces":
            _set_key(test_db, "revoked-key-0000000000000")

    service.before = revoke
    _run(client, _worker(client, AnyVectorDatabases()))
    del service.projects[_KEY]
    run_removals(client, AnyVectorDatabases(), later=timedelta(hours=25))
    test_db.expire_all()
    assert test_db.execute(select(VectorStoreLeftover)).first() is None
    [listed] = _listed(client, master_key_header, workspace_id)
    assert listed["collection_names"] == _namespaces(project)
    store = test_db.get(VectorStore, store_id)
    assert store is not None and store.collection_name not in listed["collection_names"]


@pytest.mark.parametrize("same_project", [True, False])
def test_a_removal_whose_key_was_revoked_uses_the_new_one_only_where_it_finds_the_store(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    connected: dict[str, Any],
    service: Service,
    test_db: Session,
    embeddings: Embeddings,  # noqa: F811
    same_project: bool,
) -> None:
    project = service.mine
    new_key = "rotated-key-for-the-same" if same_project else _OTHER_KEY
    service.projects.setdefault(new_key, project)
    store_id, _ = _ingested(client, api_key_header)
    assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    service.down = True
    saved = _connect(client, master_key_header, workspace_id, api_key=new_key)
    assert saved.status_code == 200, saved.text
    assert "Keep that key valid for a day" in saved.json()["notice"]
    assert client.get(_url(workspace_id), headers=master_key_header).json()["notice"] is None
    service.down = False
    del service.projects[_KEY]
    run_removals(client, AnyVectorDatabases())
    test_db.expire_all()
    left = test_db.execute(select(VectorStoreLeftover)).scalar_one()
    if same_project:
        assert _namespaces(project) == []
        assert left.deleted_once is True
    else:
        assert len(_namespaces(project)) == 1
        assert (left.deleted_once, left.last_error) == (False, "authentication")


def test_a_wait_goes_on_past_a_failure_that_passes_and_across_a_restart(
    client: TestClient,
    api_key_header: dict[str, str],
    connected: dict[str, Any],
    service: Service,
    embeddings: Embeddings,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service.mine.lag = 3
    waits: list[str] = []
    store_id = _store(client, api_key_header)
    file_id = _attach(client, api_key_header, store_id)

    async def pause(seconds: float) -> None:
        waits.append("waited")
        service.down = len(waits) == 1
        if len(waits) == 3:
            raise RuntimeError("the worker stops here")

    monkeypatch.setattr(_ingestion_module, "_pause", pause)
    clock = Clock()
    worker = _worker(client, AnyVectorDatabases(), clock=clock)
    _run(client, worker)
    assert _file(client, api_key_header, store_id, file_id)["status"] == "in_progress"
    service.mine.lag = 0
    [index] = service.mine.indexes.values()
    [held] = index.namespaces.values()
    held.behind = 1
    calls = len(embeddings.inputs)
    clock.now += timedelta(minutes=5)
    _run(client, worker)
    assert len(waits) == 4
    assert len(embeddings.inputs) == calls
    assert _file(client, api_key_header, store_id, file_id)["status"] == "completed"


@pytest.fixture
def deployed(client: TestClient, service: Service, monkeypatch: pytest.MonkeyPatch) -> Iterator[GatewayConfig]:
    """The deployment's own database is Pinecone, reached through the operator's client."""
    config: GatewayConfig = cast(Any, client.app).state.config
    for name, value in {
        "vector_store_database_provider": "pinecone",
        "vector_store_database_api_key": _KEY,
        "vector_store_database_name": "ours",
        "vector_store_default_embedding_model": _MODEL,
    }.items():
        monkeypatch.setattr(config, name, value)

    def answer(request: httpx.Request) -> httpx.Response:
        request.url = request.url.copy_with(host="1.1.1.1")
        return service(request)

    monkeypatch.setattr(
        _database, "_new_operator_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(answer))
    )
    monkeypatch.setattr(_database, "_operator_clients", type(_database._operator_clients)())
    yield config


@pytest.mark.parametrize("what", ["store", "file"])
def test_a_deployment_key_of_another_project_never_ends_a_removal_as_done(
    client: TestClient,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    workspace_id: str,
    deployed: GatewayConfig,
    service: Service,
    test_db: Session,
    embeddings: Embeddings,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    what: str,
) -> None:
    store_id, file_id = _ingested(client, api_key_header)
    monkeypatch.setattr(deployed, "vector_store_database_api_key", _OTHER_KEY)
    # One made since, which the new key does find.
    _ingested(client, api_key_header)
    path = f"{_STORES}/{store_id}" + (f"/files/{file_id}" if what == "file" else "")
    assert client.delete(path, headers=api_key_header).status_code == 200
    run_removals(client, AnyVectorDatabases())
    test_db.expire_all()
    left = test_db.execute(select(VectorStoreLeftover)).scalar_one()
    assert (left.deleted_once, left.last_error) == (False, "collection_missing")

    monkeypatch.setattr(deployed, "vector_store_database_api_key", _KEY)
    run_removals_to_the_end(client, AnyVectorDatabases())
    assert _documents(service.mine) == 0
    test_db.expire_all()
    assert test_db.execute(select(VectorStoreLeftover)).first() is None
    assert _listed(client, master_key_header, workspace_id) == []


def test_a_file_removed_after_its_store_was_dropped_raises_no_doubt(
    client: TestClient,
    api_key_header: dict[str, str],
    deployed: GatewayConfig,
    service: Service,
    test_db: Session,
    embeddings: Embeddings,  # noqa: F811
) -> None:
    store_id, file_id = _ingested(client, api_key_header)
    assert client.delete(f"{_STORES}/{store_id}/files/{file_id}", headers=api_key_header).status_code == 200
    test_db.execute(update(VectorStoreLeftover).values(run_after=datetime.now(UTC) + timedelta(minutes=30)))
    test_db.commit()
    assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    run_removals(client, AnyVectorDatabases())
    assert _namespaces(service.mine) == []
    run_removals(client, AnyVectorDatabases(), later=timedelta(minutes=31))
    test_db.expire_all()
    errors = test_db.execute(select(VectorStoreLeftover.last_error)).scalars().all()
    assert [error for error in errors if error is not None] == []


def test_a_store_whose_collection_was_never_made_is_removed_without_doubt(
    client: TestClient,
    api_key_header: dict[str, str],
    deployed: GatewayConfig,
    service: Service,
    test_db: Session,
    embeddings: Embeddings,  # noqa: F811
) -> None:
    service.mine.max_indexes = 0
    store_id = _store(client, api_key_header)
    _attach(client, api_key_header, store_id)
    _run(client, _worker(client, AnyVectorDatabases()))
    assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    run_removals_to_the_end(client, AnyVectorDatabases())
    test_db.expire_all()
    assert test_db.execute(select(VectorStoreLeftover)).first() is None


@pytest.mark.parametrize(("key", "warned"), [(_KEY, False), (_OTHER_KEY, True)])
def test_a_start_warns_when_the_deployments_key_finds_none_of_its_stores(
    client: TestClient,
    api_key_header: dict[str, str],
    deployed: GatewayConfig,
    embeddings: Embeddings,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    key: str,
    warned: bool,
) -> None:
    from gateway.core.unit_of_work import create_unit_of_work  # noqa: PLC0415
    from gateway.services.vector_stores import warn_of_another_account  # noqa: PLC0415

    _ingested(client, api_key_header)
    monkeypatch.setattr(deployed, "vector_store_database_api_key", key)

    async def start() -> None:
        async with create_unit_of_work() as uow:
            await warn_of_another_account(uow, deployed, AnyVectorDatabases())

    assert client.portal is not None
    with caplog.at_level(logging.WARNING):
        client.portal.call(start)
    assert ("finds none of the vector stores" in caplog.text) is warned
    assert key not in caplog.text


def test_a_hosted_deployment_database_must_be_named() -> None:
    with pytest.raises(ValueError, match="vector_store_database_name is required for pinecone"):
        GatewayConfig(vector_store_database_provider="pinecone", vector_store_database_api_key=_KEY)


@pytest.mark.parametrize("forgotten_first", [True, False])
def test_forgetting_a_store_leaves_its_data_and_only_abandoned_collections_are_dropped(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    connected: dict[str, Any],
    service: Service,
    test_db: Session,
    embeddings: Embeddings,  # noqa: F811
    forgotten_first: bool,
) -> None:
    store_id = _store(client, api_key_header)
    _attach(client, api_key_header, store_id)
    changed: list[str] = []

    def forget() -> None:
        url = f"{API_ROOT}/workspaces/{workspace_id}/vector-stores/{store_id}/forget"
        assert client.post(url, headers=master_key_header).status_code == 200

    def change_the_key(request: httpx.Request) -> None:
        if request.method == "POST" and request.url.path == "/namespaces" and not changed:
            changed.append(_OTHER_KEY)
            _set_key(test_db, _OTHER_KEY)
            if forgotten_first:
                _remove_store_row(test_db, store_id)

    service.before = change_the_key
    _run(client, _worker(client, AnyVectorDatabases()))
    service.before = None
    test_db.expire_all()
    if not forgotten_first:
        assert test_db.execute(select(VectorStoreLeftover)).first() is not None
        forget()
    run_removals_to_the_end(client, AnyVectorDatabases())
    test_db.expire_all()
    assert changed
    assert test_db.execute(select(VectorStoreLeftover)).first() is None
    assert test_db.execute(select(VectorStoreRemovalDatabase)).first() is None
    assert len(_namespaces(service.mine)) == (1 if forgotten_first else 0)


def _remove_store_row(test_db: Session, store_id: str) -> None:
    """As forgetting does, from inside the worker's own call, where a request to the app would wait for itself."""
    test_db.execute(delete(VectorStore).where(VectorStore.id == store_id))
    test_db.commit()


def test_a_new_key_is_taken_when_only_the_oldest_of_many_stores_is_still_there(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    connected: dict[str, Any],
    service: Service,
) -> None:
    for _ in range(11):
        made = client.post(_STORES, json={"embedding_dimension": 4}, headers=api_key_header)
        assert made.status_code == 200, made.text
    [index] = service.mine.indexes.values()
    oldest, *newer = list(index.namespaces)
    assert len(newer) == 10
    for name in newer:
        del index.namespaces[name]
    service.projects["rotated-key-for-the-same"] = service.mine
    assert _connect(client, master_key_header, workspace_id, api_key=_OTHER_KEY).status_code == 400
    taken = _connect(client, master_key_header, workspace_id, api_key="rotated-key-for-the-same")
    assert taken.status_code == 200, taken.text


@pytest.mark.parametrize(
    ("replaced", "holding"),
    [(False, "otari-8-cosine-aws-us-east-1"), (True, "otari-8-cosine-aws-eu-west-1")],
)
def test_a_stores_files_share_one_index_when_the_region_changes_while_it_is_made(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    connected: dict[str, Any],
    service: Service,
    embeddings: Embeddings,  # noqa: F811
    replaced: bool,
    holding: str,
) -> None:
    store_id = _store(client, api_key_header)
    files = [_attach(client, api_key_header, store_id) for _ in range(2)]

    def stop_before_the_namespace(request: httpx.Request) -> None:
        if request.method == "POST" and request.url.path == "/namespaces":
            raise httpx.ConnectError("down", request=request)

    service.mine.regions.add("eu-west-1")
    service.before = stop_before_the_namespace
    clock = Clock()
    worker = _worker(client, AnyVectorDatabases(), clock=clock)
    _run(client, worker)
    service.before = None
    if replaced:
        changed = _connect(client, master_key_header, workspace_id, region="aws/eu-west-1").status_code
    else:
        url = _url(workspace_id)
        changed = client.patch(url, json={"region": "aws/eu-west-1"}, headers=master_key_header).status_code
    assert changed == 200
    clock.now += timedelta(minutes=5)
    for _ in files:
        _run(client, worker)
    assert [_file(client, api_key_header, store_id, file)["status"] for file in files] == ["completed"] * 2
    assert [index for index, held in service.mine.indexes.items() if held.namespaces] == [holding]


def test_a_store_whose_region_was_refused_takes_the_corrected_one(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    connected: dict[str, Any],
    service: Service,
    embeddings: Embeddings,  # noqa: F811
) -> None:
    assert _connect(client, master_key_header, workspace_id, region="aws/nowhere-1").status_code == 200
    store_id = _store(client, api_key_header)
    file_id = _attach(client, api_key_header, store_id)
    _run(client, _worker(client, AnyVectorDatabases()))
    assert _file(client, api_key_header, store_id, file_id)["status"] == "failed"
    assert _connect(client, master_key_header, workspace_id, region="aws/us-east-1").status_code == 200
    again = client.post(f"{_STORES}/{store_id}/files", json={"file_id": file_id}, headers=api_key_header)
    assert again.status_code == 200, again.text
    _run(client, _worker(client, AnyVectorDatabases()))
    assert _file(client, api_key_header, store_id, file_id)["status"] == "completed"


def test_a_wait_that_only_met_passing_errors_completes_the_file_and_says_so(
    client: TestClient,
    api_key_header: dict[str, str],
    connected: dict[str, Any],
    service: Service,
    embeddings: Embeddings,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    waits: list[float] = []

    def down_for_searches(request: httpx.Request) -> None:
        if request.url.path.endswith("/documents/search"):
            raise httpx.ConnectError("down", request=request)

    async def pause(seconds: float) -> None:
        waits.append(seconds)
        if len(waits) == 5:
            raise TimeoutError

    service.before = down_for_searches
    monkeypatch.setattr(_ingestion_module, "_pause", pause)
    store_id = _store(client, api_key_header)
    file_id = _attach(client, api_key_header, store_id)
    with caplog.at_level(logging.WARNING):
        _run(client, _worker(client, AnyVectorDatabases()))
    assert len(waits) == 5
    assert _file(client, api_key_header, store_id, file_id)["status"] == "completed"
    assert "before searches were seen to find it: timeout" in caplog.text


def _makes_namespace(request: httpx.Request) -> bool:
    return request.method == "POST" and request.url.path == "/namespaces"


def test_a_drop_that_lands_after_the_key_was_changed_back_finds_nothing_in_use(
    client: TestClient,
    api_key_header: dict[str, str],
    connected: dict[str, Any],
    service: Service,
    test_db: Session,
    embeddings: Embeddings,  # noqa: F811
) -> None:
    store_id = _store(client, api_key_header)
    file_id = _attach(client, api_key_header, store_id)

    def change_the_key(request: httpx.Request) -> None:
        if _makes_namespace(request):
            service.before = None
            _set_key(test_db, _OTHER_KEY)

    service.before = change_the_key
    clock = Clock()
    worker = _worker(client, AnyVectorDatabases(), clock=clock)
    _run(client, worker)
    late: list[httpx.Request] = []

    def hold_the_drop(request: httpx.Request) -> None:
        if request.method == "DELETE":
            late.append(request)
            raise httpx.ReadTimeout("no answer yet", request=request)

    service.before = hold_the_drop
    run_removals(client, AnyVectorDatabases())
    service.before = None
    [drop] = late

    _set_key(test_db, _KEY)
    clock.now += timedelta(minutes=5)
    _run(client, worker)
    assert _file(client, api_key_header, store_id, file_id)["status"] == "completed"
    written = _documents(service.mine)
    assert written > 0
    assert service.mine.handle(drop).status_code == 200
    run_removals_to_the_end(client, AnyVectorDatabases())
    assert _documents(service.mine) == written
    test_db.expire_all()
    store = test_db.get(VectorStore, store_id)
    assert store is not None and _namespaces(service.mine) == [store.collection_name]


def test_a_collection_a_stopped_worker_made_before_a_new_key_of_the_same_project_is_dropped(
    client: TestClient,
    api_key_header: dict[str, str],
    connected: dict[str, Any],
    service: Service,
    test_db: Session,
    embeddings: Embeddings,  # noqa: F811
) -> None:
    rotated = "rotated-key-for-the-same"
    service.projects[rotated] = service.mine
    store_id = _store(client, api_key_header)
    file_id = _attach(client, api_key_header, store_id)

    def make_it_and_stop(request: httpx.Request) -> None:
        if _makes_namespace(request):
            assert service.mine.handle(request).status_code == 200
            raise httpx.ReadTimeout("stopped", request=request)

    service.before = make_it_and_stop
    clock = Clock()
    worker = _worker(client, AnyVectorDatabases(), clock=clock)
    _run(client, worker)
    service.before = None
    assert len(_namespaces(service.mine)) == 1
    _set_key(test_db, rotated)
    clock.now += timedelta(minutes=5)
    _run(client, worker)
    assert _file(client, api_key_header, store_id, file_id)["status"] == "completed"
    run_removals_to_the_end(client, AnyVectorDatabases())
    test_db.expire_all()
    store = test_db.get(VectorStore, store_id)
    assert store is not None and _namespaces(service.mine) == [store.collection_name]
    assert test_db.execute(select(VectorStoreLeftover)).first() is None


def test_a_store_forgotten_after_a_key_change_is_not_taken_for_a_deleted_one(
    client: TestClient,
    api_key_header: dict[str, str],
    connected: dict[str, Any],
    service: Service,
    test_db: Session,
    embeddings: Embeddings,  # noqa: F811
) -> None:
    store_id = _store(client, api_key_header)
    _attach(client, api_key_header, store_id)

    def change_the_key(request: httpx.Request) -> None:
        if _makes_namespace(request):
            _set_key(test_db, _OTHER_KEY)

    def forget(request: httpx.Request) -> None:
        if _makes_namespace(request):
            _remove_store_row(test_db, store_id)

    clock = Clock()
    worker = _worker(client, AnyVectorDatabases(), clock=clock)
    service.before = change_the_key
    _run(client, worker)
    test_db.expire_all()
    left = _namespaces(service.mine)
    service.before = forget
    clock.now += timedelta(minutes=5)
    _run(client, worker)
    service.before = None
    assert test_db.execute(select(VectorStoreLeftover.collection_names)).scalars().all() == [left]
    assert len(_namespaces(service.other)) == 1
    run_removals_to_the_end(client, AnyVectorDatabases())
    assert _namespaces(service.mine) == []
    assert len(_namespaces(service.other)) == 1


def test_a_region_refused_by_a_former_project_stays_settled_for_the_new_one(
    client: TestClient,
    api_key_header: dict[str, str],
    connected: dict[str, Any],
    service: Service,
    test_db: Session,
    embeddings: Embeddings,  # noqa: F811
) -> None:
    row = test_db.execute(select(VectorDatabaseConnection)).scalar_one()
    row.region = "aws/nowhere-1"
    test_db.commit()
    store_id = _store(client, api_key_header)
    _attach(client, api_key_header, store_id)

    def another_worker_settles_on_the_new_project(request: httpx.Request) -> None:
        if request.method == "POST" and request.url.path == "/indexes":
            _set_key(test_db, _OTHER_KEY)
            test_db.execute(update(VectorStore).values(collection_name="settled-since"))
            test_db.commit()

    service.before = another_worker_settles_on_the_new_project
    _run(client, _worker(client, AnyVectorDatabases()))
    test_db.expire_all()
    store = test_db.get(VectorStore, store_id)
    assert store is not None
    assert (store.collection_name, store.collection_region) == ("settled-since", "aws/nowhere-1")


def test_text_that_is_mostly_padding_is_cut_as_often_as_the_database_needs(
    client: TestClient,
    api_key_header: dict[str, str],
    connected: dict[str, Any],
    service: Service,
    test_db: Session,
    embeddings: Embeddings,  # noqa: F811
) -> None:
    padded = "\n".join("cell" + " " * 4000 + "cell" + " " * 4000 + "end" for _ in range(300))
    store_id = _store(client, api_key_header)
    static = {"type": "static", "static": {"max_chunk_size_tokens": 4096, "chunk_overlap_tokens": 0}}
    file_id = _attach(client, api_key_header, store_id, content=padded.encode(), chunking=static)
    embeddings.max_chars = 40_000
    _run(client, _worker(client, AnyVectorDatabases()))
    assert _file(client, api_key_header, store_id, file_id)["status"] == "completed"
    assert embeddings.refused
    assert _documents(service.mine) > 32


@pytest.mark.parametrize("then", ["retried", "deleted"])
@pytest.mark.parametrize("revoked", [False, True])
def test_a_collection_a_stopped_worker_made_is_dropped_with_its_own_projects_key(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    connected: dict[str, Any],
    service: Service,
    test_db: Session,
    embeddings: Embeddings,  # noqa: F811
    then: str,
    revoked: bool,
) -> None:
    project = service.mine
    store_id = _store(client, api_key_header)
    file_id = _attach(client, api_key_header, store_id)

    def make_it_and_stop(request: httpx.Request) -> None:
        if _makes_namespace(request):
            assert project.handle(request).status_code == 200
            raise httpx.ReadTimeout("stopped", request=request)

    service.before = make_it_and_stop
    clock = Clock()
    worker = _worker(client, AnyVectorDatabases(), clock=clock)
    _run(client, worker)
    service.before = None
    left = _namespaces(project)
    assert len(left) == 1

    saved = _connect(client, master_key_header, workspace_id, api_key=_OTHER_KEY)
    assert saved.status_code == 200, saved.text
    assert "Keep that key valid for a day" in saved.json()["notice"]
    if then == "deleted":
        assert client.delete(f"{_STORES}/{store_id}", headers=api_key_header).status_code == 200
    else:
        clock.now += timedelta(minutes=5)
        _run(client, worker)
        assert _file(client, api_key_header, store_id, file_id)["status"] == "completed"
    if revoked:
        del service.projects[_KEY]
        run_removals(client, AnyVectorDatabases(), later=timedelta(hours=25))
    run_removals_to_the_end(client, AnyVectorDatabases())
    run_removals(client, AnyVectorDatabases(), later=timedelta(hours=30))
    test_db.expire_all()
    assert test_db.execute(select(VectorStoreLeftover)).first() is None
    assert test_db.execute(select(VectorStoreRemovalDatabase)).first() is None
    listed = _listed(client, master_key_header, workspace_id)
    assert [(each["collection_names"], each["provider"], each["reason"]) for each in listed] == (
        [(left, "pinecone", "unreachable")] if revoked else []
    )
    assert _namespaces(project) == (left if revoked else [])
    assert (_documents(service.other) > 0) is (then == "retried")


def test_a_worker_back_from_making_a_collection_never_records_the_one_that_replaced_it(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    connected: dict[str, Any],
    service: Service,
    test_db: Session,
    embeddings: Embeddings,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The key goes to another project's and back while the first worker makes the collection."""
    store_id = _store(client, api_key_header)
    files = [_attach(client, api_key_header, store_id) for _ in range(2)]
    clock = Clock()
    first, second = (_worker(client, AnyVectorDatabases(), clock=clock) for _ in range(2))
    same_account = VectorStoreIngestion._same_account
    names: list[str] = []

    def stop_the_second(request: httpx.Request) -> None:
        if _makes_namespace(request):
            raise httpx.ConnectError("stopped", request=request)

    async def after_the_second(self: VectorStoreIngestion, target: Any) -> bool:
        if not names:
            names.append(target.collection)
            _set_key(test_db, _OTHER_KEY)
            _set_key(test_db, _KEY)
            service.before = stop_the_second
            assert await second.run_once() is True
            service.before = None
        return await same_account(self, target)

    monkeypatch.setattr(VectorStoreIngestion, "_same_account", after_the_second)
    _run(client, first)
    test_db.expire_all()
    store = test_db.get(VectorStore, store_id)
    assert store is not None
    assert store.collection_name != names[0]
    assert store.collection_created is False
    clock.now += timedelta(minutes=5)
    for _ in files:
        _run(client, first)
    assert {_file(client, api_key_header, store_id, each)["status"] for each in files} == {"completed"}
    run_removals_to_the_end(client, AnyVectorDatabases())
    test_db.expire_all()
    store = test_db.get(VectorStore, store_id)
    assert store is not None and _namespaces(service.mine) == [store.collection_name]


def test_a_collection_that_appears_after_the_first_drop_goes_with_the_second(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    workspace_id: str,
    connected: dict[str, Any],
    service: Service,
    test_db: Session,
    embeddings: Embeddings,  # noqa: F811
) -> None:
    store_id = _store(client, api_key_header)
    _attach(client, api_key_header, store_id)
    late: list[httpx.Request] = []

    def never_answer(request: httpx.Request) -> None:
        if _makes_namespace(request):
            late.append(request)
            raise httpx.ReadTimeout("no answer", request=request)

    service.before = never_answer
    _run(client, _worker(client, AnyVectorDatabases()))
    service.before = None
    assert _connect(client, master_key_header, workspace_id, api_key=_OTHER_KEY).status_code == 200
    run_removals(client, AnyVectorDatabases())
    assert service.mine.handle(late[0]).status_code == 200
    assert len(_namespaces(service.mine)) == 1
    run_removals(client, AnyVectorDatabases(), later=timedelta(hours=2))
    assert _namespaces(service.mine) == []
    assert _listed(client, master_key_header, workspace_id) == []


@pytest.mark.parametrize("what", ["store", "file"])
@pytest.mark.parametrize("put_back", [True, False])
def test_the_second_delete_is_not_done_on_another_project_than_the_first(
    client: TestClient,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    workspace_id: str,
    deployed: GatewayConfig,
    service: Service,
    test_db: Session,
    embeddings: Embeddings,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    what: str,
    put_back: bool,
) -> None:
    sent: list[httpx.Request] = []

    def keep(request: httpx.Request) -> None:
        if _makes_namespace(request) or request.url.path.endswith("/documents/upsert"):
            sent.append(request)

    service.before = keep
    store_id, file_id = _ingested(client, api_key_header)
    service.before = None
    path = f"{_STORES}/{store_id}" + (f"/files/{file_id}" if what == "file" else "")
    assert client.delete(path, headers=api_key_header).status_code == 200
    run_removals(client, AnyVectorDatabases())
    assert _documents(service.mine) == 0
    for late in sent:
        service.mine.handle(late)
    written = _documents(service.mine)
    assert written > 0

    monkeypatch.setattr(deployed, "vector_store_database_api_key", _OTHER_KEY)
    run_removals(client, AnyVectorDatabases(), later=timedelta(hours=2))
    test_db.expire_all()
    left = test_db.execute(select(VectorStoreLeftover)).scalar_one()
    assert (left.deleted_once, left.last_error) == (True, "collection_missing")
    assert _OTHER_KEY not in str(left.deleted_account) and _KEY not in str(left.deleted_account)

    if put_back:
        monkeypatch.setattr(deployed, "vector_store_database_api_key", _KEY)
    run_removals(client, AnyVectorDatabases(), later=timedelta(hours=26))
    test_db.expire_all()
    assert test_db.execute(select(VectorStoreLeftover)).first() is None
    assert _documents(service.mine) == (0 if put_back else written)
    assert [each["reason"] for each in _listed(client, master_key_header, workspace_id)] == (
        [] if put_back else ["database_changed"]
    )
