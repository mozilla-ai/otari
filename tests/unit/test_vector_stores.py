"""The vector-stores domain's pure pieces: request shapes, failure wording, address and setting checks."""

import dataclasses
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from any_vector import (
    AnyVector,
    AuthenticationError,
    DimensionMismatchError,
    DistanceMismatchError,
    NotFoundError,
    ProviderError,
    ProviderTimeoutError,
    WriteNotConfirmedError,
)
from gateway.core.settings.vector_stores import VectorStoreSettings, hosted_provider_at
from gateway.exceptions.vector_stores_exceptions import VectorDatabaseSettingRefusedError
from gateway.schemas.vector_stores import (
    AutoChunkingStrategy,
    StaticChunking,
    StaticChunkingStrategy,
    VectorDatabaseConnectionUpdate,
    VectorDatabaseConnectionWrite,
    VectorStoreCreateRequest,
    VectorStoreFileCreateRequest,
    VectorStoreFileUpdateRequest,
    VectorStoreUpdateRequest,
    resolved_chunking,
)
from gateway.services.vector_stores import ResolvedDatabase
from gateway.services.vector_stores._database import (
    AnyVectorDatabases,
    OwnedDatabaseTransport,
    close_database_clients,
    comparable_address,
    failure_reason,
    failure_tag,
    operator_identity,
    owned_database_client,
)
from gateway.services.vector_stores._service import _last4, check_public_address
from gateway.services.web_retrieval_network import NoCookieJar

_DEFAULT = {"type": "static", "static": {"max_chunk_size_tokens": 400, "chunk_overlap_tokens": 60}}


@pytest.mark.parametrize("strategy", [None, AutoChunkingStrategy()])
def test_auto_and_absent_chunking_record_the_default(strategy: AutoChunkingStrategy | None) -> None:
    assert resolved_chunking(strategy) == _DEFAULT


def test_static_chunking_is_recorded_as_asked() -> None:
    strategy = StaticChunkingStrategy(static=StaticChunking(max_chunk_size_tokens=800, chunk_overlap_tokens=400))
    assert resolved_chunking(strategy)["static"] == {"max_chunk_size_tokens": 800, "chunk_overlap_tokens": 400}


def test_overlap_beyond_half_the_chunk_is_refused() -> None:
    with pytest.raises(ValidationError, match="half"):
        StaticChunking(max_chunk_size_tokens=800, chunk_overlap_tokens=401)


def test_metadata_is_held_to_openai_bounds() -> None:
    with pytest.raises(ValidationError, match="at most 16"):
        VectorStoreCreateRequest(metadata={str(i): "v" for i in range(17)})
    with pytest.raises(ValidationError, match="64 characters"):
        VectorStoreCreateRequest(metadata={"k" * 65: "v"})
    assert VectorStoreCreateRequest(metadata={"team": "docs"}).metadata == {"team": "docs"}


def test_chunking_strategy_is_read_by_its_type() -> None:
    request = VectorStoreCreateRequest.model_validate(
        {"chunking_strategy": {"type": "static", "static": {"max_chunk_size_tokens": 200, "chunk_overlap_tokens": 0}}}
    )
    assert isinstance(request.chunking_strategy, StaticChunkingStrategy)


@pytest.mark.parametrize(
    ("exc", "reason", "tag"),
    [
        (AuthenticationError("qdrant", 401), "the database refused the key", "authentication"),
        (ProviderTimeoutError("qdrant"), "the database did not answer in time", "timeout"),
        (ProviderError("qdrant", 503, "unavailable"), "database error: unavailable", "unavailable"),
        (DimensionMismatchError("qdrant", None), "the collection has another dimension", "dimension_mismatch"),
        (
            DistanceMismatchError("qdrant", expected="Dot", actual="Cosine"),
            "the collection has another distance",
            "distance_mismatch",
        ),
        (
            WriteNotConfirmedError("qdrant", "acknowledged"),
            "the database did not confirm the write",
            "write_not_confirmed",
        ),
        (ValueError("api_base must be https"), "the connection settings were refused", "invalid_settings"),
    ],
)
def test_failures_are_described_without_the_database_text(exc: Exception, reason: str, tag: str) -> None:
    assert failure_reason(exc) == reason  # type: ignore[arg-type]
    assert failure_tag(exc) == tag  # type: ignore[arg-type]


def test_a_missing_collection_is_named_plainly() -> None:
    assert failure_reason(NotFoundError("qdrant", 404)) == "the collection was not found"


@pytest.mark.parametrize(
    "api_base",
    ["http://127.0.0.1:6333", "http://10.1.2.3", "http://192.168.0.4:6333", "http://169.254.169.254", "http://[::1]"],
)
@pytest.mark.asyncio
async def test_a_tenant_address_must_be_public(api_base: str) -> None:
    with pytest.raises(VectorDatabaseSettingRefusedError, match="public address"):
        await check_public_address(api_base)


@pytest.mark.asyncio
async def test_a_public_literal_address_passes() -> None:
    await check_public_address("https://1.1.1.1:6333")


def test_the_resolved_database_never_prints_its_key_or_url() -> None:
    database = ResolvedDatabase(
        provider="qdrant",
        api_base="https://qdrant.example.com",
        api_key="qdrant-fake-secret",
        tenant_chosen=True,
        connection_id=None,
        capabilities=None,
    )
    assert "qdrant-fake-secret" not in repr(database)
    assert "qdrant.example.com" not in repr(database)


def test_the_operator_provider_must_be_one_any_vector_knows() -> None:
    assert VectorStoreSettings(vector_store_database_provider="qdrant").vector_store_database_provider == "qdrant"
    with pytest.raises(ValidationError, match="must be one of"):
        VectorStoreSettings(vector_store_database_provider="another")


def test_the_operator_region_must_be_one_the_provider_has() -> None:
    settings = VectorStoreSettings(
        vector_store_database_provider="pinecone",
        vector_store_database_name="ours",
        vector_store_database_region="gcp/europe-west4",
    )
    assert settings.vector_store_database_region == "gcp/europe-west4"
    for provider, region in (("qdrant", "aws/us-east-1"), ("pinecone", "europe-west4")):
        with pytest.raises(ValidationError, match="vector_store_database_region was refused"):
            VectorStoreSettings(vector_store_database_provider=provider, vector_store_database_region=region)


def test_ipv6_addresses_keep_their_brackets_in_the_identity() -> None:
    # Without the brackets these two rebuild to the same "::1:6333".
    with_port = operator_identity("qdrant", "http://[::1]:6333")
    without_port = operator_identity("qdrant", "http://[::1:6333]")
    assert with_port != without_port
    assert operator_identity("qdrant", "http://[::1]:6333/") == with_port


def test_the_operator_url_may_not_carry_a_query_or_fragment() -> None:
    assert VectorStoreSettings(vector_store_database_url="http://qdrant:6333/prefix").vector_store_database_url
    for url in ("http://qdrant:6333/?api-key=x", "http://qdrant:6333/#x"):
        with pytest.raises(ValidationError, match="query string or fragment"):
            VectorStoreSettings(vector_store_database_url=url)


@pytest.mark.parametrize(
    ("key", "shown"), [("abcd", None), ("x" * 19, None), ("x" * 16 + "wxyz", "wxyz"), (None, None)]
)
def test_a_short_key_shows_no_suffix(key: str | None, shown: str | None) -> None:
    assert _last4("qdrant", key) == shown


def test_a_password_shows_no_suffix_however_long() -> None:
    assert _last4("pgvector", "x" * 40) is None


def test_the_operator_defaults_have_the_create_requests_bounds() -> None:
    assert VectorStoreSettings(vector_store_default_embedding_model=None).vector_store_default_embedding_model is None
    for fields in (
        {"vector_store_default_embedding_model": ""},
        {"vector_store_default_embedding_model": "x" * 256},
        {"vector_store_default_embedding_model": "openai:a\x00b"},
        {"vector_store_default_embedding_dimension": 0},
        {"vector_store_default_embedding_dimension": 65537},
    ):
        with pytest.raises(ValidationError):
            VectorStoreSettings(**fields)


@pytest.mark.parametrize("url", ["http://qdrant:99999", "http://qdrant:port", "qdrant:6333", "ftp://qdrant", "http://"])
def test_a_bad_operator_url_stops_the_start(url: str) -> None:
    with pytest.raises(ValidationError, match="vector_store_database_url"):
        VectorStoreSettings(vector_store_database_url=url)


def test_a_private_operator_url_with_a_path_is_fine() -> None:
    url = "http://10.0.0.5:6333/qdrant"
    assert VectorStoreSettings(vector_store_database_url=url).vector_store_database_url == url


@pytest.mark.asyncio
async def test_shutdown_closes_the_pinned_client_and_the_next_start_builds_another() -> None:
    first = owned_database_client()
    await close_database_clients()
    assert first.is_closed
    second = owned_database_client()
    assert second is not first and not second.is_closed
    await close_database_clients()


@pytest.mark.asyncio
async def test_calls_to_the_deployments_database_share_one_client_and_never_the_tenants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A new client per call is a new connection per call. The two never mix: a tenant's address is dialed only
    through the pinned one, which refuses the private address a deployment's database may have."""
    given: list[Any] = []

    def create(_provider: str, **kwargs: Any) -> None:
        given.append(kwargs["client"])

    monkeypatch.setattr(AnyVector, "create", create)
    deployment = ResolvedDatabase(provider="qdrant", api_base="http://10.0.0.5:6333", api_key=None, tenant_chosen=False)
    for database in (deployment, deployment, dataclasses.replace(deployment, tenant_chosen=True)):
        AnyVectorDatabases().open(database)
    first, second, tenant = given
    try:
        assert first is second and first is not tenant
        assert not isinstance(first._transport, OwnedDatabaseTransport)
        assert isinstance(tenant._transport, OwnedDatabaseTransport)
        assert not first.follow_redirects and isinstance(first.cookies.jar, NoCookieJar)
    finally:
        await close_database_clients()
    assert first.is_closed and tenant.is_closed


_NUL_FIELDS = [
    (VectorStoreCreateRequest, {"name": "a\x00b"}),
    (VectorStoreCreateRequest, {"embedding_model": "openai:a\x00b"}),
    (VectorStoreCreateRequest, {"file_ids": ["file-\x00"]}),
    (VectorStoreCreateRequest, {"metadata": {"k\x00": "v"}}),
    (VectorStoreCreateRequest, {"metadata": {"k": "v\x00"}}),
    (VectorStoreUpdateRequest, {"name": "a\x00b"}),
    (VectorStoreUpdateRequest, {"metadata": {"k": "v\x00"}}),
    (VectorStoreFileCreateRequest, {"file_id": "file-\x00"}),
    (VectorStoreFileCreateRequest, {"file_id": "file-1", "attributes": {"k\x00": 1}}),
    (VectorStoreFileUpdateRequest, {"attributes": {"k": "v\x00"}}),
    (VectorDatabaseConnectionWrite, {"provider": "qdrant\x00", "api_base": "https://h"}),
    (VectorDatabaseConnectionWrite, {"provider": "qdrant", "api_base": "https://h\x00"}),
    (VectorDatabaseConnectionWrite, {"provider": "qdrant", "api_base": "https://h", "api_key": "secret\x00key"}),
    (
        VectorDatabaseConnectionWrite,
        {"provider": "qdrant", "api_base": "https://h", "default_embedding_model": "m\x00"},
    ),
    (VectorDatabaseConnectionUpdate, {"api_key": "secret\x00key"}),
    (VectorDatabaseConnectionUpdate, {"api_base": "https://h\x00"}),
    (VectorDatabaseConnectionUpdate, {"provider": "q\x00"}),
    (VectorDatabaseConnectionUpdate, {"default_embedding_model": "m\x00"}),
]


@pytest.mark.parametrize(("model", "body"), _NUL_FIELDS)
def test_a_nul_in_any_stored_string_is_refused_without_quoting_it(model: type[BaseModel], body: dict[str, Any]) -> None:
    with pytest.raises(ValidationError) as refused:
        model.model_validate(body)
    messages = [error["msg"] for error in refused.value.errors()]
    # An attribute value is a union, so its other kinds report their own refusal beside this one.
    assert any("must not contain a NUL character" in message for message in messages)
    assert not any("secret" in message for message in messages)


def test_an_empty_database_key_is_still_no_key() -> None:
    assert VectorDatabaseConnectionUpdate.model_validate({"api_key": ""}).api_key is None


@pytest.mark.parametrize(
    ("written", "compared"),
    [
        ("https://Qdrant.Example.com:443/", "https://qdrant.example.com"),
        ("HTTP://qdrant.example.com:80", "http://qdrant.example.com"),
        ("https://qdrant.example.com:80", "https://qdrant.example.com:80"),
        ("https://qdrant.example.com:6333/Team/", "https://qdrant.example.com:6333/Team"),
        ("https://[2606:4700::ABCD]:443", "https://[2606:4700::abcd]"),
        ("https://qdrant.example.com:port", "https://qdrant.example.com:port"),
    ],
)
def test_an_address_is_compared_in_one_spelling(written: str, compared: str) -> None:
    assert comparable_address(written) == compared


@pytest.mark.parametrize("scheme", ["http", "HTTP"])
def test_the_deployments_pinecone_address_must_use_https(scheme: str) -> None:
    with pytest.raises(ValidationError, match="must use https for pinecone"):
        VectorStoreSettings(
            vector_store_database_provider="pinecone",
            vector_store_database_url=f"{scheme}://api.pinecone.io",
            vector_store_database_name="ours",
        )
    kept = VectorStoreSettings(
        vector_store_database_provider="qdrant", vector_store_database_url=f"{scheme}://qdrant.internal:6333"
    )
    assert kept.vector_store_database_url == f"{scheme}://qdrant.internal:6333"


@pytest.mark.parametrize(
    ("provider", "url"),
    [
        ("qdrant", "https://api.pinecone.io"),
        ("qdrant", "http://API.Pinecone.io.:6333/path"),
        ("qdrant", "https://api\u3002pinecone\u3002io"),
        ("qdrant", "https://api\uff0epinecone\uff0eio"),
        ("pgvector", "postgresql://otari@api.pinecone.io/app"),
    ],
)
def test_the_deployments_address_of_a_hosted_provider_needs_that_provider(provider: str, url: str) -> None:
    with pytest.raises(ValidationError, match="set vector_store_database_provider to pinecone"):
        VectorStoreSettings(
            vector_store_database_provider=provider, vector_store_database_url=url, vector_store_database_api_key="k"
        )


def test_every_provider_with_an_address_of_its_own_is_known_by_it() -> None:
    for provider in AnyVector.get_supported_providers():
        fixed = AnyVector.get_provider_metadata(provider).default_api_base
        if fixed is not None:
            assert hosted_provider_at(fixed) == provider
    assert hosted_provider_at("https://api.pinecone.io.example.com") is None


def test_a_deployment_address_whose_host_is_no_name_is_refused() -> None:
    with pytest.raises(ValidationError, match="the host is not a valid name"):
        VectorStoreSettings(
            vector_store_database_provider="qdrant", vector_store_database_url="https://api\u3002\u3002example"
        )
    assert hosted_provider_at("https://b\u00fccher.example") is None
