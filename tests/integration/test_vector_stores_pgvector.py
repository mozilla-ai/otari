"""Vector stores on a real PostgreSQL with pgvector, opt-in.

Skipped unless ``ANY_VECTOR_PGVECTOR_URL`` names a server with the extension in it, the variable any-vector's own
live tests read:

    docker run -d -p 127.0.0.1:5432:5432 -e POSTGRES_PASSWORD=test pgvector/pgvector:pg17
    docker exec <container> psql -U postgres -c 'CREATE EXTENSION vector'
    ANY_VECTOR_PGVECTOR_URL='postgresql://postgres@127.0.0.1:5432/postgres?sslmode=disable' \\
        ANY_VECTOR_PGVECTOR_PASSWORD=test pytest tests/integration/test_vector_stores_pgvector.py

The workspace's connection goes through the gateway's own pools, address check and TLS. In front of the server
stands a relay that speaks TLS with a certificate of its own, and only the name's resolution is replaced.
"""

from __future__ import annotations

import asyncio
import dataclasses
import datetime
import hashlib
import math
import os
import re
import socket
import ssl
import threading
import uuid
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch
from urllib.parse import quote

import asyncpg  # type: ignore[import-untyped]
import pytest
from any_llm.types.completion import CreateEmbeddingResponse, Embedding, Usage
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from any_vector.postgres import PostgresAddress, PostgresPools
from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.api.deps import build_vector_store_ingestion
from gateway.api.routes._vector_store_ingestion import GatewayEmbedder
from gateway.core.config import API_ROOT
from gateway.core.unit_of_work import create_unit_of_work
from gateway.models.api_keys import APIKey
from gateway.models.vector_stores import VectorStoreLeftover, VectorStoreReindex, VectorStoreRemovalDatabase
from gateway.repositories.vector_stores import VectorStoreRepositories
from gateway.services.secret_box import generate_secret_key
from gateway.services.vector_stores import ReindexPayer, _database, start_reindex
from gateway.services.vector_stores._database import AnyVectorDatabases
from gateway.services.vector_stores._removals import GIVE_UP_AFTER

from ._vector_database_fake import run_removals, run_removals_to_the_end

_URL = os.environ.get("ANY_VECTOR_PGVECTOR_URL")
_PASSWORD = os.environ.get("ANY_VECTOR_PGVECTOR_PASSWORD", "")

pytestmark = pytest.mark.skipif(not _URL, reason="set ANY_VECTOR_PGVECTOR_URL to run against a live PostgreSQL")

_HOST = "db.example.com"
_KNOWN = "The lighthouse keeper feeds the gulls at dawn."
_TEXT = "\n\n".join(
    [
        "Quarterly invoices are sent on the first working day of each month.",
        "Expense reports need a receipt for anything above fifty euros.",
        _KNOWN,
        "Badges are renewed at the front desk every second year.",
    ]
)
_CHUNKING = {"type": "static", "static": {"max_chunk_size_tokens": 100, "chunk_overlap_tokens": 0}}


def _vector(text: str) -> list[float]:
    """A stand-in embedding: counts of words hashed into buckets, so texts sharing words point the same way."""
    counts = [1e-6] * 64
    for word in re.findall(r"[a-z]+", text.lower()):
        counts[hashlib.sha256(word.encode()).digest()[0] % 64] += 1.0
    norm = math.sqrt(sum(count * count for count in counts))
    return [count / norm for count in counts]


async def _embed(**kwargs: Any) -> CreateEmbeddingResponse:
    inputs = [kwargs["inputs"]] if isinstance(kwargs["inputs"], str) else list(kwargs["inputs"])
    data = [Embedding(embedding=_vector(text), index=i, object="embedding") for i, text in enumerate(inputs)]
    return CreateEmbeddingResponse(
        data=data, model="text-embedding-3-small", object="list", usage=Usage(prompt_tokens=5, total_tokens=5)
    )


def _self_signed(folder: Path) -> tuple[str, ssl.SSLContext]:
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, _HOST)])
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime(2020, 1, 1))
        .not_valid_after(datetime.datetime(2120, 1, 1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(_HOST)]), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    pem = certificate.public_bytes(serialization.Encoding.PEM)
    (folder / "server.pem").write_bytes(
        pem
        + key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(folder / "server.pem")
    return pem.decode(), context


class _TlsRelay:
    """Answers PostgreSQL's request for TLS, then passes everything on to the server in the clear."""

    def __init__(self, context: ssl.SSLContext, address: PostgresAddress) -> None:
        self._context, self._address = context, address
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.port: int = self._listener.getsockname()[1]
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        server = self._loop.run_until_complete(asyncio.start_server(self._relay, sock=self._listener))
        self._loop.run_forever()
        server.close()
        relays = asyncio.all_tasks(self._loop)
        for relay in relays:
            relay.cancel()
        self._loop.run_until_complete(asyncio.gather(*relays, return_exceptions=True))
        self._loop.close()

    async def _relay(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readexactly(8)
        writer.write(b"S")
        try:
            await writer.start_tls(self._context)
            onward, back = await asyncio.open_connection(self._address.host, self._address.port)
            await asyncio.gather(self._copy(reader, back), self._copy(onward, writer))
        except OSError:
            writer.transport.abort()

    @staticmethod
    async def _copy(source: asyncio.StreamReader, sink: asyncio.StreamWriter) -> None:
        try:
            while data := await source.read(65_536):
                sink.write(data)
                await sink.drain()
        finally:
            sink.close()

    def close(self) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=10)


@dataclass
class _Tenant:
    port: int
    pem: str
    address: PostgresAddress
    allowed: Callable[[str, int], Awaitable[list[str]]]

    @property
    def string(self) -> str:
        return self.string_for(self.address.database)

    def string_for(self, database: str) -> str:
        """As a provider shows it: the password inside, and ``sslmode=require``."""
        named = dataclasses.replace(
            self.address, host=_HOST, port=self.port, sslmode="require", sslrootcert=None, database=database
        )
        return str(named).replace("@", f":{quote(_PASSWORD, safe='')}@", 1)


def _sql(statement: str, *values: Any) -> Any:
    assert _URL is not None
    address = PostgresAddress.parse(_URL)

    async def run() -> Any:
        connection = await asyncpg.connect(
            host=address.host,
            port=address.port,
            user=address.user,
            password=_PASSWORD,
            database=address.database,
            ssl="disable" if address.sslmode == "disable" else "require",
        )
        try:
            return await connection.fetchval(statement, *values)
        finally:
            await connection.close()

    return asyncio.run(run())


@pytest.fixture
def schema() -> Iterator[str]:
    name = f"otari_test_{uuid.uuid4().hex[:12]}"
    yield name
    _sql(f'DROP SCHEMA IF EXISTS "{name}" CASCADE')


@pytest.fixture(autouse=True)
def _files(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    cast(Any, client.app).state.file_store = LocalDirFileStore(str(tmp_path / "files"))


@pytest.fixture
def tenant(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, schema: str) -> Iterator[_Tenant]:
    assert _URL is not None
    monkeypatch.setattr(cast(Any, client.app).state.config, "vector_store_workspace_postgres_enabled", True)
    address = dataclasses.replace(PostgresAddress.parse(_URL), schema=schema)
    pem, context = _self_signed(tmp_path)
    relay = _TlsRelay(context, address)

    async def allowed(host: str, port: int) -> list[str]:
        assert (host, port) == (_HOST, relay.port)
        return ["127.0.0.1"]

    monkeypatch.setattr(_database, "_new_pools", lambda: PostgresPools(resolve=allowed, verified_only=True))
    monkeypatch.setattr(_database, "_pools", type(_database._pools)())
    monkeypatch.setattr("gateway.services.vector_stores._service.public_addresses", allowed)
    yield _Tenant(port=relay.port, pem=pem, address=address, allowed=allowed)
    relay.close()


def _ingested(client: TestClient, headers: dict[str, str], store_id: str) -> str:
    uploaded = client.post(
        f"{API_ROOT}/files",
        headers=headers,
        data={"purpose": "assistants"},
        files={"file": ("handbook.txt", _TEXT.encode(), "text/plain")},
    )
    assert uploaded.status_code == 200, uploaded.text
    file_id: str = uploaded.json()["id"]
    attached = client.post(
        f"{API_ROOT}/vector_stores/{store_id}/files",
        json={"file_id": file_id, "attributes": {"team": "it's; DROP TABLE x --"}, "chunking_strategy": _CHUNKING},
        headers=headers,
    )
    assert attached.status_code == 200, attached.text
    app = cast(Any, client.app)
    worker = build_vector_store_ingestion(app, app.state.config, GatewayEmbedder(app, app.state.config))
    portal = client.portal
    assert portal is not None
    assert portal.call(worker.run_once) is True
    answer = client.get(f"{API_ROOT}/vector_stores/{store_id}/files/{file_id}", headers=headers)
    assert answer.json()["status"] == "completed", answer.text
    return file_id


def _found(client: TestClient, headers: dict[str, str], store_id: str, **body: Any) -> dict[str, Any]:
    response = client.post(
        f"{API_ROOT}/vector_stores/{store_id}/search",
        json={"query": "who feeds the gulls at the lighthouse", **body},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    page: dict[str, Any] = response.json()
    return page


def _connect(client: TestClient, headers: dict[str, str], workspace_id: Any, **body: Any) -> dict[str, Any]:
    response = client.put(
        f"{API_ROOT}/workspaces/{workspace_id}/vector-database",
        json={
            "provider": "pgvector",
            "default_embedding_model": "openai:text-embedding-3-small",
            "default_embedding_dimension": 64,
            **body,
        },
        headers=headers,
    )
    assert response.status_code == 200, response.text
    connection: dict[str, Any] = response.json()
    return connection


def _workspace(test_db: Session, api_key_obj: dict[str, Any]) -> Any:
    key = test_db.get(APIKey, api_key_obj["id"])
    assert key is not None
    return key.workspace_id


def test_a_workspace_connects_ingests_searches_and_removes(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    test_db: Session,
    tenant: _Tenant,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace_id = _workspace(test_db, api_key_obj)
    connection = _connect(client, master_key_header, workspace_id, api_base=tenant.string, ca_certificate=tenant.pem)
    assert connection["api_base"] == str(
        dataclasses.replace(tenant.address, host=_HOST, port=tenant.port, sslmode="verify-full", sslrootcert=None)
    )
    assert (connection["has_api_key"], connection["has_ca_certificate"]) == (True, True)

    url = f"{API_ROOT}/workspaces/{workspace_id}/vector-database"
    probe = client.post(f"{url}/test", headers=master_key_header).json()["last_probe"]
    assert (probe["ok"], probe["error"]) == (True, None)
    assert "hybrid_search" in probe["capabilities"]

    created = client.post(f"{API_ROOT}/vector_stores", json={}, headers=api_key_header)
    assert created.status_code == 200, created.text
    store_id = created.json()["id"]
    table = f'"{tenant.address.schema}"."otari_{store_id}_v1"'
    with patch("gateway.api.routes.embeddings.aembedding", new=_embed):
        file_id = _ingested(client, api_key_header, store_id)
        assert _sql(f"SELECT count(*) FROM {table}") > 0
        assert _found(client, api_key_header, store_id)["search_mode"] == "hybrid"
        for mode in ("hybrid", "vector"):
            page = _found(client, api_key_header, store_id, search_mode=mode, max_num_results=3)
            assert _KNOWN in page["data"][0]["content"][0]["text"], page
            assert page["data"][0]["file_id"] == file_id
        named = {"type": "eq", "key": "team", "value": "it's; DROP TABLE x --"}
        assert _found(client, api_key_header, store_id, filters=named)["data"]
        assert _found(client, api_key_header, store_id, filters={**named, "value": "x"})["data"] == []

        removed = client.delete(f"{API_ROOT}/vector_stores/{store_id}/files/{file_id}", headers=api_key_header)
        assert removed.status_code == 200, removed.text
        run_removals_to_the_end(client, AnyVectorDatabases())
        assert _sql(f"SELECT count(*) FROM {table}") == 0

        _ingested(client, api_key_header, store_id)

    # The connection goes before the worker reaches the store's table, so the worker needs all it takes to get there.
    assert client.delete(f"{API_ROOT}/vector_stores/{store_id}", headers=api_key_header).status_code == 200
    assert client.delete(url, headers=master_key_header).status_code in (200, 204)
    kept = test_db.execute(select(VectorStoreRemovalDatabase)).scalar_one()
    assert kept.ca_certificate == tenant.pem
    assert _sql("SELECT to_regclass($1) IS NOT NULL", table)

    # A day on, with this process already reading all it may: the removal waits, and is not given up.
    later = GIVE_UP_AFTER + datetime.timedelta(hours=1)
    with monkeypatch.context() as patched:
        patched.setattr(_database, "_pools", type(_database._pools)())
        patched.setattr(
            _database,
            "_new_pools",
            lambda: PostgresPools(resolve=tenant.allowed, verified_only=True, max_row_bytes=1),
        )
        assert run_removals(client, AnyVectorDatabases(), later=later) == 1
    test_db.expire_all()
    waiting = test_db.execute(select(VectorStoreLeftover)).scalar_one()
    assert (waiting.last_error, waiting.failures) == ("busy", 0)
    assert _sql("SELECT to_regclass($1) IS NOT NULL", table)
    assert run_removals(client, AnyVectorDatabases(), later=later + datetime.timedelta(minutes=2)) == 1
    assert not _sql("SELECT to_regclass($1) IS NOT NULL", table)
    test_db.expire_all()
    assert test_db.execute(select(VectorStoreRemovalDatabase)).first() is None
    assert test_db.execute(select(VectorStoreLeftover)).first() is None


async def _embed_wider(**kwargs: Any) -> CreateEmbeddingResponse:
    """The new model's vectors are of another size, past what pgvector indexes as ``vector``."""
    response = await _embed(**kwargs)
    if kwargs["model"] == "text-embedding-3-large":
        for item in response.data:
            item.embedding = item.embedding * 48
    return response


def test_a_store_moves_to_another_model_and_back_and_its_old_table_goes(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    test_db: Session,
    tenant: _Tenant,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace_id = _workspace(test_db, api_key_obj)
    _connect(client, master_key_header, workspace_id, api_base=tenant.string, ca_certificate=tenant.pem)
    store_id = client.post(f"{API_ROOT}/vector_stores", json={}, headers=api_key_header).json()["id"]
    portal = client.portal
    assert portal is not None
    now = datetime.datetime.now(datetime.UTC) + datetime.timedelta(minutes=1)
    app = cast(Any, client.app)
    worker = build_vector_store_ingestion(
        app, app.state.config, GatewayEmbedder(app, app.state.config), clock=lambda: now
    )

    async def start() -> str:
        async with create_unit_of_work() as uow, uow:
            repos = VectorStoreRepositories.on(uow)
            store = await repos.stores.by_id_locked(store_id)
            assert store is not None
            payer = ReindexPayer(api_key_obj["id"], api_key_obj["user_id"])
            model = "openai:text-embedding-3-large"
            return (await start_reindex(repos, store, model=model, dimension=None, payer=payer)).id

    def run() -> VectorStoreReindex:
        test_db.expire_all()
        found = test_db.get(VectorStoreReindex, run_id)
        assert found is not None
        return found

    def type_of(version: int) -> str | None:
        """The type of the table's vectors, None without a table."""
        column: str | None = _sql(
            "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
            "WHERE attrelid = to_regclass($1) AND attname = 'embedding'",
            f'"{tenant.address.schema}"."otari_{store_id}_v{version}"',
        )
        return None if column is None else column.rpartition(".")[2]

    def drive() -> None:
        nonlocal now
        for _ in range(12):
            while portal.call(worker.steer_once) or portal.call(worker.run_once):
                pass
            now += datetime.timedelta(seconds=6)

    with patch("gateway.api.routes.embeddings.aembedding", new=_embed_wider):
        file_id = _ingested(client, api_key_header, store_id)
        run_id = portal.call(start)
        drive()
        assert (run().status, run().error) == ("completed", None)
        assert (type_of(1), type_of(2)) == ("vector(64)", "halfvec(3072)")
        for mode in ("hybrid", "vector"):
            page = _found(client, api_key_header, store_id, search_mode=mode, max_num_results=3)
            assert _KNOWN in page["data"][0]["content"][0]["text"], page
            assert page["data"][0]["file_id"] == file_id

        added = _ingested(client, api_key_header, store_id)
        # Back to the first model, then to the second again.
        for _ in range(2):
            back = client.post(
                f"{API_ROOT}/vector_stores/{store_id}/reindexes/{run_id}/roll_back", headers=api_key_header
            )
            assert back.status_code == 200, back.text
            run_id = back.json()["id"]
            drive()
            assert (run().status, run().error) == ("completed", None)
            assert (type_of(1), type_of(2)) == ("vector(64)", "halfvec(3072)")
            page = _found(client, api_key_header, store_id, search_mode="hybrid", max_num_results=20)
            assert {hit["file_id"] for hit in page["data"]} == {file_id, added}

        now += datetime.timedelta(days=8)
        while portal.call(worker.steer_once):
            pass
    assert run().old_index_removed_at is not None
    # The worker that drops the old table has no room to read at first: it waits, and nothing is given up.
    later = now + GIVE_UP_AFTER + datetime.timedelta(hours=1)
    with monkeypatch.context() as patched:
        patched.setattr(_database, "_pools", type(_database._pools)())
        patched.setattr(
            _database,
            "_new_pools",
            lambda: PostgresPools(resolve=tenant.allowed, verified_only=True, max_row_bytes=1),
        )
        assert run_removals(client, AnyVectorDatabases(), since=later) == 1
    waiting = test_db.execute(select(VectorStoreLeftover)).scalar_one()
    assert (waiting.last_error, waiting.failures) == ("busy", 0)
    assert type_of(1) == "vector(64)"
    assert run_removals(client, AnyVectorDatabases(), since=later, later=datetime.timedelta(minutes=2)) == 1
    test_db.expire_all()
    assert test_db.execute(select(VectorStoreLeftover)).first() is None
    assert (type_of(1), type_of(2)) == (None, "halfvec(3072)")


def test_the_connection_test_names_what_is_wrong(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    test_db: Session,
    tenant: _Tenant,
) -> None:
    workspace_id = _workspace(test_db, api_key_obj)
    url = f"{API_ROOT}/workspaces/{workspace_id}/vector-database"

    def error() -> str:
        answer = client.post(f"{url}/test", headers=master_key_header)
        assert answer.status_code == 200
        probe = answer.json()["last_probe"]
        assert probe["ok"] is False
        return str(probe["error"])

    _connect(client, master_key_header, workspace_id, api_base=tenant.string)
    assert error() == "certificate_refused"
    changed = client.patch(url, json={"ca_certificate": tenant.pem}, headers=master_key_header)
    assert changed.json()["last_probe"]["ok"] is None
    assert client.post(f"{url}/test", headers=master_key_header).json()["last_probe"]["ok"] is True
    client.patch(url, json={"api_key": "wrong"}, headers=master_key_header)
    assert error() == "authentication"
    _connect(
        client,
        master_key_header,
        workspace_id,
        api_base=tenant.string_for("no_such_database"),
        ca_certificate=tenant.pem,
    )
    assert error() == "database_not_found"


def test_the_deployments_database_serves_a_workspace_without_one(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    schema: str,
) -> None:
    assert _URL is not None
    for name, value in {
        "vector_store_database_provider": "pgvector",
        "vector_store_database_url": str(dataclasses.replace(PostgresAddress.parse(_URL), schema=schema)),
        "vector_store_database_api_key": _PASSWORD,
        "vector_store_default_embedding_model": "openai:text-embedding-3-small",
        "vector_store_default_embedding_dimension": None,
    }.items():
        monkeypatch.setattr(cast(Any, client.app).state.config, name, value)
    store_id = client.post(f"{API_ROOT}/vector_stores", json={}, headers=api_key_header).json()["id"]
    with patch("gateway.api.routes.embeddings.aembedding", new=_embed):
        _ingested(client, api_key_header, store_id)
        page = _found(client, api_key_header, store_id)
    assert page["search_mode"] == "hybrid"
    assert _KNOWN in page["data"][0]["content"][0]["text"]
    assert client.delete(f"{API_ROOT}/vector_stores/{store_id}", headers=api_key_header).status_code == 200
    run_removals_to_the_end(client, AnyVectorDatabases())
    assert not _sql("SELECT count(*) FROM pg_tables WHERE schemaname = $1", schema)
