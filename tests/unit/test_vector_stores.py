"""The vector-stores domain's pure pieces: request shapes, failure wording, address and setting checks."""

import pytest
from pydantic import ValidationError

from any_vector import (
    AuthenticationError,
    DimensionMismatchError,
    DistanceMismatchError,
    NotFoundError,
    ProviderError,
    ProviderTimeoutError,
    WriteNotConfirmedError,
)
from gateway.core.settings.vector_stores import VectorStoreSettings
from gateway.exceptions.vector_stores_exceptions import VectorDatabaseSettingRefusedError
from gateway.schemas.vector_stores import (
    AutoChunkingStrategy,
    StaticChunking,
    StaticChunkingStrategy,
    VectorStoreCreateRequest,
    resolved_chunking,
)
from gateway.services.vector_stores import ResolvedDatabase
from gateway.services.vector_stores._database import failure_reason, failure_tag, operator_identity
from gateway.services.vector_stores._service import _last4, check_public_address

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
        VectorStoreSettings(vector_store_database_provider="pinecone")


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
    assert _last4(key) == shown
