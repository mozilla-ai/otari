"""What a workspace may connect as its PostgreSQL, and what is stored and shown of it. No database is dialed."""

from __future__ import annotations

import datetime
import logging
from collections.abc import Iterator
from typing import Any, cast

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from gateway.api.deps.vector_stores import get_vector_database_opener
from gateway.core.config import API_ROOT
from gateway.models.api_keys import APIKey
from gateway.models.vector_stores import VectorDatabaseConnection
from gateway.services.secret_box import decrypt_secret, generate_secret_key

from ._vector_database_fake import FakeDatabases

_PASSWORD = "hunter2-SECRET-a-long-password"
_ADDRESS = "postgresql://otari@1.1.1.1:6543/app"


@pytest.fixture(scope="module")
def pem_and_key() -> tuple[str, str]:
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "authority")])
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime(2020, 1, 1))
        .not_valid_after(datetime.datetime(2120, 1, 1))
        .sign(key, hashes.SHA256())
    )
    private = key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )
    return certificate.public_bytes(serialization.Encoding.PEM).decode(), private.decode()


@pytest.fixture(autouse=True)
def fake_db(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeDatabases]:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    app = cast(Any, client.app)
    monkeypatch.setattr(app.state.config, "vector_store_workspace_postgres_enabled", True)
    databases = FakeDatabases()
    app.dependency_overrides[get_vector_database_opener] = lambda: databases
    yield databases
    app.dependency_overrides.pop(get_vector_database_opener, None)


@pytest.fixture
def url(api_key_obj: dict[str, Any], test_db: Session) -> str:
    key = test_db.get(APIKey, api_key_obj["id"])
    assert key is not None
    return f"{API_ROOT}/workspaces/{key.workspace_id}/vector-database"


def _stored(test_db: Session) -> VectorDatabaseConnection:
    test_db.expire_all()
    return test_db.execute(select(VectorDatabaseConnection)).scalar_one()


@pytest.mark.parametrize(
    ("sent", "stored"),
    [
        (f"postgresql://otari:{_PASSWORD}@1.1.1.1:6543/app", _ADDRESS),
        (f"postgres://otari:{_PASSWORD}@1.1.1.1:6543/app?sslmode=require", _ADDRESS),
        (f"postgresql://otari:{_PASSWORD}@1.1.1.1/app?schema=mine", "postgresql://otari@1.1.1.1:5432/app?schema=mine"),
    ],
)
def test_a_pasted_string_is_taken_apart(
    client: TestClient, master_key_header: dict[str, str], url: str, test_db: Session, sent: str, stored: str
) -> None:
    answer = client.put(url, json={"provider": "pgvector", "api_base": sent}, headers=master_key_header)
    assert answer.status_code == 200, answer.text
    assert answer.json()["api_base"] == stored
    assert "hunter2" not in answer.text and "hunter2" not in client.get(url, headers=master_key_header).text
    row = _stored(test_db)
    assert row.encrypted_api_key is not None and decrypt_secret(row.encrypted_api_key) == _PASSWORD


def test_no_part_of_a_password_is_ever_shown(
    client: TestClient, master_key_header: dict[str, str], url: str, test_db: Session
) -> None:
    pasted = {"api_base": _ADDRESS.replace("otari@", f"otari:{_PASSWORD}@")}
    apart = {"api_base": _ADDRESS, "api_key": _PASSWORD}
    for body in (pasted, apart):
        put = client.put(url, json={"provider": "pgvector", **body}, headers=master_key_header)
        patched = client.patch(url, json=body, headers=master_key_header)
        for answer in (put, patched, client.get(url, headers=master_key_header)):
            assert answer.status_code == 200, answer.text
            assert (answer.json()["has_api_key"], answer.json()["last4"]) == (True, None)
            assert _PASSWORD[-4:] not in answer.text
        assert _stored(test_db).last4 is None


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"api_base": _ADDRESS}, "api_key must hold"),
        ({"api_base": f"postgresql://otari:{_PASSWORD}@1.1.1.1/app", "api_key": "x"}, "beside a password"),
        ({"api_base": f"postgresql://otari:{_PASSWORD}@1.1.1.1/app?sslmode=disable"}, "TLS"),
        ({"api_base": f"postgresql://otari:{_PASSWORD}@1.1.1.1/app?sslmode=prefer"}, "sslmode"),
        ({"api_base": f"postgresql://otari:{_PASSWORD}@1.1.1.1/app?sslrootcert=/etc/passwd"}, "ca_certificate"),
        ({"api_base": f"postgresql://otari:{_PASSWORD}@1.1.1.1/app?channel_binding=require"}, "channel_binding"),
        ({"api_base": f"postgresql://otari:{_PASSWORD}@1.1.1.1/app?host=/tmp"}, "parameters"),
        ({"api_base": f"postgresql://otari:{_PASSWORD}/x@1.1.1.1/app"}, "percent-encoded"),
        ({"api_base": f"postgresql://otari:{_PASSWORD}%00@1.1.1.1/app"}, "NUL"),
        ({"api_base": f"postgresql://otari:{_PASSWORD}@10.0.0.5/app"}, "public address"),
        ({"api_base": f"postgresql://otari:{_PASSWORD}@169.254.169.254:80/app"}, "public address"),
        ({"api_base": f"postgresql://otari:{_PASSWORD}@[::1]/app"}, "public address"),
        ({"api_base": f"postgresql://otari:{_PASSWORD}@[::ffff:127.0.0.1]/app"}, "public address"),
        ({"api_base": f"postgresql://otari:{_PASSWORD}@localhost/app"}, "public address"),
        ({"api_base": f"postgresql://otari:{_PASSWORD}@./app"}, "one host"),
        ({"api_base": f"postgresql://otari:{_PASSWORD}@1.1.1.1,10.0.0.5/app"}, "one host"),
        ({"api_base": "https://1.1.1.1:6333", "api_key": _PASSWORD}, "must be a PostgreSQL address"),
        ({"provider": "qdrant", "api_base": f"postgresql://otari:{_PASSWORD}@1.1.1.1/app"}, "must be a web address"),
        ({"api_base": _ADDRESS, "api_key": _PASSWORD, "ca_certificate": "hunter2"}, "ca_certificate is not accepted"),
    ],
)
def test_a_connection_that_cannot_be_safe_is_refused_without_quoting_it(
    client: TestClient,
    master_key_header: dict[str, str],
    url: str,
    caplog: pytest.LogCaptureFixture,
    body: dict[str, str],
    message: str,
) -> None:
    caplog.set_level(logging.DEBUG)
    answer = client.put(url, json={"provider": "pgvector", **body}, headers=master_key_header)
    assert answer.status_code == 400, answer.text
    assert message in answer.text
    assert "hunter2" not in answer.text and "hunter2" not in caplog.text
    assert client.get(url, headers=master_key_header).status_code == 404


def test_a_ca_certificate_is_certificates_only(
    client: TestClient,
    master_key_header: dict[str, str],
    url: str,
    test_db: Session,
    pem_and_key: tuple[str, str],
) -> None:
    pem, private = pem_and_key
    body = {"provider": "pgvector", "api_base": _ADDRESS, "api_key": _PASSWORD}
    refused = client.put(url, json={**body, "ca_certificate": pem + private}, headers=master_key_header)
    assert refused.status_code == 400
    assert private.splitlines()[1] not in refused.text
    too_long = client.put(url, json={**body, "ca_certificate": pem + "#" * 262_144}, headers=master_key_header)
    assert too_long.status_code == 422 and "####" not in too_long.text

    answer = client.put(url, json={**body, "ca_certificate": f"# ours\n{pem}"}, headers=master_key_header)
    assert answer.json()["has_ca_certificate"] is True
    assert "BEGIN CERTIFICATE" not in answer.text
    assert _stored(test_db).ca_certificate == pem

    http = {"provider": "qdrant", "api_base": "https://1.1.1.1:6333", "ca_certificate": pem}
    assert "not supported" in client.put(url, json=http, headers=master_key_header).text


def test_a_certificate_can_change_under_a_store_and_the_address_cannot(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    url: str,
    test_db: Session,
    pem_and_key: tuple[str, str],
    fake_db: FakeDatabases,
) -> None:
    pem, _ = pem_and_key
    body = {
        "provider": "pgvector",
        "api_base": _ADDRESS,
        "api_key": _PASSWORD,
        "default_embedding_model": "openai:text-embedding-3-small",
        "default_embedding_dimension": 8,
    }
    assert client.put(url, json=body, headers=master_key_header).status_code == 200
    assert client.post(f"{API_ROOT}/vector_stores", json={}, headers=api_key_header).status_code == 200
    assert client.post(f"{url}/test", headers=master_key_header).json()["last_probe"]["ok"] is True
    revision = _stored(test_db).revision

    changed = client.patch(url, json={"ca_certificate": pem}, headers=master_key_header)
    assert changed.status_code == 200, changed.text
    assert (changed.json()["has_ca_certificate"], changed.json()["last_probe"]["ok"]) == (True, None)
    assert _stored(test_db).revision == revision + 1
    client.post(f"{url}/test", headers=master_key_header)
    assert fake_db.state.opened[-1].ca_certificate == pem

    # The same place under another spelling, with a new password in it.
    same = client.patch(
        url,
        json={"api_base": "postgres://otari:new-password@1.1.1.1:6543/app?sslmode=require"},
        headers=master_key_header,
    )
    assert same.status_code == 200, same.text
    row = _stored(test_db)
    assert row.encrypted_api_key is not None and decrypt_secret(row.encrypted_api_key) == "new-password"
    assert (row.api_base, row.ca_certificate) == (_ADDRESS, pem)
    for moved in (f"{_ADDRESS}?schema=other", _ADDRESS.replace("/app", "/other"), _ADDRESS.replace("otari@", "eve@")):
        answer = client.patch(url, json={"api_base": moved, "api_key": _PASSWORD}, headers=master_key_header)
        assert answer.status_code == 409, answer.text
    cleared = client.patch(url, json={"ca_certificate": None}, headers=master_key_header)
    assert cleared.json()["has_ca_certificate"] is False


def test_a_change_leaves_a_connection_that_still_fits(
    client: TestClient, master_key_header: dict[str, str], url: str, test_db: Session, pem_and_key: tuple[str, str]
) -> None:
    pem, _ = pem_and_key
    body = {"provider": "pgvector", "api_base": _ADDRESS, "api_key": _PASSWORD, "ca_certificate": pem}
    assert client.put(url, json=body, headers=master_key_header).status_code == 200

    def refused(**change: Any) -> str:
        answer = client.patch(url, json=change, headers=master_key_header)
        assert answer.status_code == 400, answer.text
        return answer.text

    assert "api_key must hold" in refused(api_key=None)
    assert "must be a web address" in refused(provider="qdrant")
    assert "must be a PostgreSQL address" in refused(api_base="https://1.1.1.1:6333", api_key="k")
    assert "sent again" in refused(api_base="postgresql://otari@8.8.8.8/app")
    assert "public address" in refused(api_base=f"postgresql://otari:{_PASSWORD}@127.0.0.1/app")

    to_qdrant = {"provider": "qdrant", "api_base": "https://1.1.1.1:6333", "api_key": "k"}
    assert client.patch(url, json=to_qdrant, headers=master_key_header).status_code == 200
    assert _stored(test_db).ca_certificate is None
    assert "must be a PostgreSQL address" in refused(provider="pgvector")
