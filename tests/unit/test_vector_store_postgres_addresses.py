"""How the gateway reads, compares and dials a PostgreSQL vector database's address."""

from typing import Any

import pytest
from pydantic import ValidationError

from any_vector import AnyVector, MissingSettingError, ProviderError
from any_vector.postgres import PostgresAddress, PostgresPools, PostgresServer
from gateway.core.config import GatewayConfig
from gateway.core.settings.vector_stores import VectorStoreSettings
from gateway.services.vector_stores import _database
from gateway.services.vector_stores._database import (
    AnyVectorDatabases,
    ResolvedDatabase,
    close_database_clients,
    comparable_address,
    failure_reason,
    failure_tag,
    operator_database,
    operator_database_pools,
    operator_identity,
    owned_database_pools,
    without_secrets,
)
from gateway.services.vector_stores._removals import DATABASE_WIDE


def test_the_place_recorded_names_no_user_and_keeps_the_schema() -> None:
    assert without_secrets("postgresql://u@H:5432/app") == "postgresql://h:5432/app"
    assert without_secrets("postgresql://u@h/app?schema=mine") == "postgresql://h:5432/app?schema=mine"


def test_every_database_of_a_server_compares_as_that_server() -> None:
    spellings = ["postgresql://a@H/x", "postgresql://b@h:5432/y?schema=s", "postgresql://h:5432/z", "postgres://h/z"]
    assert {comparable_address(spelling) for spelling in spellings} == {"postgresql://h:5432"}
    assert comparable_address("postgresql://u@h:6543/x") != comparable_address("postgresql://u@h/x")


def test_the_deployments_database_is_known_by_its_place_and_not_its_user() -> None:
    one = operator_identity("pgvector", "postgresql://a:secret@h/app?sslmode=disable")
    assert one == operator_identity("pgvector", "postgres://b@H:5432/app")
    assert one != operator_identity("pgvector", "postgresql://a@h/app?schema=other")
    assert "secret" not in one


@pytest.mark.parametrize("url", ["postgresql://u:p%40ss@h/app?sslmode=disable", "postgresql://u@h/app?sslmode=disable"])
def test_the_deployments_password_may_be_in_either_place(url: str) -> None:
    config = GatewayConfig(
        vector_store_database_provider="pgvector",
        vector_store_database_url=url,
        vector_store_database_api_key=None if ":p%40ss" in url else "p@ss",
    )
    database = operator_database(config)
    assert (database.api_base, database.api_key) == ("postgresql://u@h:5432/app?sslmode=disable", "p@ss")


@pytest.mark.parametrize(
    "settings",
    [
        {"vector_store_database_url": "postgresql://u@h/app"},
        {"vector_store_database_url": "postgresql://u:p@h/app", "vector_store_database_api_key": "p"},
        {"vector_store_database_url": "postgresql://u:p@h"},
        {"vector_store_database_url": "https://h", "vector_store_database_api_key": "p"},
        {"vector_store_database_url": "postgresql://u:p@h/app?channel_binding=require"},
        {"vector_store_database_url": "postgresql://u:p@h/app?sslmode=require&sslrootcert=/ca.pem"},
        {"vector_store_database_url": "postgresql://u:p@h/app", "vector_store_database_provider": "qdrant"},
    ],
)
def test_a_deployment_database_that_cannot_work_stops_the_start(settings: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="vector_store_database_url"):
        VectorStoreSettings(**({"vector_store_database_provider": "pgvector"} | settings))


@pytest.mark.asyncio
async def test_a_workspaces_database_is_dialed_only_through_the_guarded_pools(monkeypatch: pytest.MonkeyPatch) -> None:
    given: list[Any] = []
    monkeypatch.setattr(AnyVector, "create", lambda _provider, **kwargs: given.append(kwargs["client"]))
    deployment = ResolvedDatabase(
        provider="pgvector", api_base="postgresql://u@10.0.0.5/app", api_key="p", tenant_chosen=False
    )
    tenant = ResolvedDatabase(
        provider="pgvector", api_base="postgresql://u@db.example.com/app", api_key="p", tenant_chosen=True
    )
    for database in (deployment, tenant, tenant):
        AnyVectorDatabases().open(database)
    try:
        assert given == [operator_database_pools(), owned_database_pools(), owned_database_pools()]
        assert given[0] is not given[1]
    finally:
        await close_database_clients()
    assert all(pools.is_closed for pools in given)


@pytest.mark.parametrize(
    "host",
    [
        "127.0.0.1",
        "10.0.0.5",
        "169.254.169.254",
        "2130706433",
        "localhost",
        "::",
        "::1",
        "::127.0.0.1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.5",
        "::ffff:a9fe:a9fe",
        "64:ff9b::7f00:1",
        "2002:7f00:1::",
        "2001:0:7f00:1::",
        "fe80::1",
        "fec0::1",
        "fd00:ec2::254",
        "ff02::1",
    ],
)
@pytest.mark.asyncio
async def test_the_guarded_pools_dial_no_private_address(host: str) -> None:
    named = f"[{host}]" if ":" in host else host
    pools: PostgresPools = _database._new_pools()

    async def work(_session: Any) -> None:
        raise AssertionError("connected")

    with pytest.raises(ProviderError) as refused:
        await pools.run(
            "pgvector", PostgresServer(PostgresAddress.parse(f"postgresql://u@{named}/app"), "p"), work, timeout=5
        )
    assert refused.value.tag == "network"
    with pytest.raises(ValueError, match="must verify the server"):
        await pools.run(
            "pgvector",
            PostgresServer(PostgresAddress.parse("postgresql://u@h/app?sslmode=require"), "p"),
            work,
            timeout=5,
        )


@pytest.mark.parametrize(
    "tag",
    ["certificate_refused", "database_not_found", "extension_missing", "extension_too_old", "read_only"],
)
def test_a_database_that_needs_fixing_is_named_in_words_and_holds_back_its_removals(tag: str) -> None:
    failure = ProviderError("pgvector", None, tag)
    assert not failure_reason(failure).startswith("database error")
    assert failure_tag(failure) in DATABASE_WIDE


def test_a_connection_whose_key_was_erased_reads_as_bad_settings() -> None:
    assert failure_tag(MissingSettingError("pgvector", "api_key")) == "invalid_settings"
