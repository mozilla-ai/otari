"""End-to-end behavior for model aliases (mozilla-ai/otari#228).

An alias is a display name (e.g. ``myopusmodel``) that maps to a real selector
(``provider:model`` or a named ``instance:model``). A request naming the alias
routes to the target with the target's credentials, billing keys on the target,
and the alias is what appears in GET /api/v1/models and in the response ``model``.
"""

from collections.abc import AsyncIterator, Generator
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx2
import openai
import pytest
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    Choice,
    ChoiceDelta,
    ChunkChoice,
    CompletionUsage,
    CreateEmbeddingResponse,
    Embedding,
    Usage,
)
from any_llm.types.rerank import RerankResponse, RerankResult
from any_llm.utils.exception_handler import convert_exception
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.types.moderation import ModerationResponse, ModerationResult

from .conftest import build_test_client


class _MockCompletionError(Exception):
    """Raised to short-circuit the mocked acompletion after capturing kwargs."""


@pytest.fixture
def alias_config(postgres_url: str) -> GatewayConfig:
    return GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        host="127.0.0.1",
        port=8000,
        auto_migrate=False,
        require_pricing=False,
        # Discovery off so the listing exposes only the curated alias names plus
        # any explicitly-priced models, not the full provider catalog.
        model_discovery=False,
        providers={
            "anthropic": {"api_key": "sk-ant"},
            "home_lab": {
                "provider_type": "openai",
                "api_base": "https://box.ts.net/v1",
                "api_key": "home-lab-token",
            },
        },
        aliases={
            "myopusmodel": "anthropic:claude-opus-4",
            "housemodel": "home_lab:qwen3",
        },
    )


@pytest.fixture
def client(alias_config: GatewayConfig) -> Generator[TestClient]:
    yield from build_test_client(alias_config)


@pytest.fixture
def endpoint_config(alias_config: GatewayConfig) -> GatewayConfig:
    """Anthropic has no embeddings, rerank or image generation, so these endpoints alias a provider that has."""
    return alias_config.model_copy(
        update={
            "providers": {
                **alias_config.providers,
                "openai": {"api_key": "sk-oai"},
                "cohere": {"api_key": "co-test"},
            },
            "aliases": {
                **alias_config.aliases,
                "myembedder": "openai:text-embedding-3-small",
                "myreranker": "cohere:rerank-v3.5",
                "myimager": "openai:gpt-image-1",
            },
        }
    )


@pytest.fixture
def endpoint_client(endpoint_config: GatewayConfig) -> Generator[TestClient]:
    yield from build_test_client(endpoint_config)


@pytest.fixture
def default_priced_client(alias_config: GatewayConfig) -> Generator[TestClient]:
    """A gateway that meters unpriced models off the models.dev fallback."""
    yield from build_test_client(alias_config.model_copy(update={"default_pricing": True}))


HEADERS = {API_KEY_HEADER: "Bearer test-master-key"}


def _create_user(client: TestClient) -> None:
    resp = client.post(f"{API_ROOT}/users", json={"user_id": "test-user", "alias": "Test User"}, headers=HEADERS)
    assert resp.status_code == 200


# ---------------------------------------------------------------------------
# require_pricing rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "alias", "target", "provider", "payload"),
    [
        (f"{API_ROOT}/embeddings", "myembedder", "text-embedding-3-small", "openai", {"input": "hello"}),
        (f"{API_ROOT}/rerank", "myreranker", "rerank-v3.5", "cohere", {"query": "q", "documents": ["a", "b"]}),
        (f"{API_ROOT}/images/generations", "myimager", "gpt-image-1", "openai", {"prompt": "a cat"}),
    ],
)
def test_unpriced_alias_402_echoes_alias_not_target(
    endpoint_client: TestClient,
    endpoint_config: GatewayConfig,
    path: str,
    alias: str,
    target: str,
    provider: str,
    payload: dict[str, Any],
) -> None:
    # The app holds this config object, so the gate reads the flipped flag. With
    # no pricing on the target, the 402 must name the alias: echoing
    # "{instance}:{model}" would hand back the string aliases exist to hide.
    endpoint_config.require_pricing = True
    _create_user(endpoint_client)

    resp = endpoint_client.post(path, json={"model": alias, "user": "test-user", **payload}, headers=HEADERS)

    assert resp.status_code == 402
    detail = resp.json()["detail"]
    assert alias in detail
    assert target not in detail
    assert provider not in detail


# ---------------------------------------------------------------------------
# Listing
# ---------------------------------------------------------------------------


def test_list_models_shows_aliases_only_with_discovery_off(client: TestClient) -> None:
    resp = client.get(f"{API_ROOT}/models", headers=HEADERS)
    assert resp.status_code == 200
    ids = {m["id"] for m in resp.json()["data"]}
    # Only the curated alias names are exposed; the real provider/model is hidden.
    assert ids == {"myopusmodel", "housemodel"}


def test_alias_listing_owned_by_is_gateway(client: TestClient) -> None:
    resp = client.get(f"{API_ROOT}/models", headers=HEADERS)
    entry = next(m for m in resp.json()["data"] if m["id"] == "myopusmodel")
    assert entry["owned_by"] == "otari"
    assert entry["object"] == "model"


def test_alias_listing_surfaces_target_pricing(client: TestClient) -> None:
    # Pricing is configured on the real target; the alias inherits it in listing.
    client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "anthropic:claude-opus-4",
            "input_price_per_million": 15.0,
            "output_price_per_million": 75.0,
        },
        headers=HEADERS,
    )
    resp = client.get(f"{API_ROOT}/models", headers=HEADERS)
    entry = next(m for m in resp.json()["data"] if m["id"] == "myopusmodel")
    assert entry["pricing"]["input_price_per_million"] == 15.0
    assert entry["pricing"]["output_price_per_million"] == 75.0


def test_legacy_form_pricing_row_still_prices_alias(client: TestClient, alias_config: GatewayConfig) -> None:
    # Keys are canonicalized on write, but a row predating that may still use the
    # legacy "provider/model" separator. It must price the alias and must not put
    # the target back in the listing: withholding it while failing to match the
    # alias would show the price nowhere.
    engine = create_engine(alias_config.database_url)
    try:
        with engine.connect() as conn:
            conn.execute(
                text(
                    "INSERT INTO model_pricing "
                    "(model_key, effective_at, input_price_per_million, output_price_per_million, rates, "
                    " created_at, updated_at) "
                    "VALUES ('anthropic/claude-opus-4', NOW(), 15.0, 75.0, :rates, NOW(), NOW())"
                ),
                {"rates": '{"text":{"input":{"price":15,"unit":"token"},"output":{"price":75,"unit":"token"}}}'},
            )
            conn.commit()
    finally:
        engine.dispose()

    resp = client.get(f"{API_ROOT}/models", headers=HEADERS)
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert {m["id"] for m in data} == {"myopusmodel", "housemodel"}
    entry = next(m for m in data if m["id"] == "myopusmodel")
    assert entry["pricing"]["input_price_per_million"] == 15.0

    # The single-model endpoint reads the same row through its filtered query.
    single = client.get(f"{API_ROOT}/models/myopusmodel", headers=HEADERS)
    assert single.json()["pricing"]["input_price_per_million"] == 15.0


def test_get_model_alias_surfaces_target_pricing(client: TestClient) -> None:
    client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "home_lab:qwen3",
            "input_price_per_million": 1.0,
            "output_price_per_million": 2.0,
        },
        headers=HEADERS,
    )
    resp = client.get(f"{API_ROOT}/models/housemodel", headers=HEADERS)
    assert resp.status_code == 200
    assert resp.json()["pricing"] == {
        "input_price_per_million": 1.0,
        "output_price_per_million": 2.0,
        "pricing_tiers": [],
        "unit": "token",
        "rates": {"text": {"input": {"price": 1.0, "unit": "token"}, "output": {"price": 2.0, "unit": "token"}}},
    }


def test_alias_listing_reports_where_its_price_came_from(client: TestClient) -> None:
    client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "anthropic:claude-opus-4",
            "input_price_per_million": 15.0,
            "output_price_per_million": 75.0,
        },
        headers=HEADERS,
    )
    resp = client.get(f"{API_ROOT}/models", headers=HEADERS)
    data = resp.json()["data"]
    # The target is priced in the database, so the alias says so. The unpriced
    # alias reports "none" rather than inheriting the other one's source.
    assert next(m for m in data if m["id"] == "myopusmodel")["pricing_source"] == "configured"
    assert next(m for m in data if m["id"] == "housemodel")["pricing_source"] == "none"


def test_alias_inherits_target_default_price(default_priced_client: TestClient) -> None:
    # Nothing is priced in the database, but the gateway would still bill this
    # alias at the fallback rate, so the listing has to say so rather than
    # report it as unpriced.
    resp = default_priced_client.get(f"{API_ROOT}/models", headers=HEADERS)
    entry = next(m for m in resp.json()["data"] if m["id"] == "myopusmodel")

    assert entry["pricing_source"] == "default"
    assert entry["pricing"]["input_price_per_million"] > 0


def test_alias_target_is_priced_by_name_though_the_listing_hides_it(
    default_priced_client: TestClient,
) -> None:
    # An alias target is withheld from the listing, so a caller that learns the
    # name elsewhere (usage logs bill the target, not the alias) has no way to
    # see its rate. Asking for it by name must report what it is billed at
    # rather than 404, which would read as "this model costs nothing".
    resp = default_priced_client.get(f"{API_ROOT}/models/anthropic:claude-opus-4", headers=HEADERS)

    assert resp.status_code == 200
    body = resp.json()
    assert body["id"] == "anthropic:claude-opus-4"
    assert body["owned_by"] == "anthropic"
    assert body["pricing_source"] == "default"
    assert body["pricing"]["input_price_per_million"] > 0

    # Still withheld from the listing: answering about it by name is not the
    # same as advertising it.
    listing = default_priced_client.get(f"{API_ROOT}/models", headers=HEADERS)
    assert "anthropic:claude-opus-4" not in {m["id"] for m in listing.json()["data"]}


def test_unknown_model_is_still_404_when_nothing_can_price_it(
    default_priced_client: TestClient,
) -> None:
    resp = default_priced_client.get(f"{API_ROOT}/models/openai:not-a-real-model-xyz", headers=HEADERS)
    assert resp.status_code == 404


def test_pricing_an_alias_is_rejected(client: TestClient) -> None:
    # Pricing keys on the resolved target, so a row stored under the alias name
    # is never read. Accepting the write would report success and silently
    # change nothing about what the caller is billed.
    resp = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "myopusmodel",
            "input_price_per_million": 99.0,
            "output_price_per_million": 99.0,
        },
        headers=HEADERS,
    )
    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert "alias" in detail
    # The error names the target, so the caller knows what to price instead.
    assert "anthropic:claude-opus-4" in detail

    # Nothing was written: the alias is still unpriced, not priced at 99.
    listing = client.get(f"{API_ROOT}/models", headers=HEADERS)
    assert "pricing" not in next(m for m in listing.json()["data"] if m["id"] == "myopusmodel")
    assert client.get(f"{API_ROOT}/pricing/myopusmodel", headers=HEADERS).status_code == 404


def test_pricing_the_alias_target_is_still_accepted(client: TestClient) -> None:
    # The rejection is scoped to alias names only; the target it points at is the
    # supported way to price an aliased model.
    resp = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "anthropic:claude-opus-4",
            "input_price_per_million": 15.0,
            "output_price_per_million": 75.0,
        },
        headers=HEADERS,
    )
    assert resp.status_code == 200


def test_pricing_on_alias_target_does_not_expose_it(client: TestClient) -> None:
    # Aliasing a model forces a pricing entry on the real target (billing keys
    # there), and that entry must not put the hidden name back in the listing.
    client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "home_lab:qwen3",
            "input_price_per_million": 1.0,
            "output_price_per_million": 2.0,
        },
        headers=HEADERS,
    )
    resp = client.get(f"{API_ROOT}/models", headers=HEADERS)
    assert resp.status_code == 200
    ids = {m["id"] for m in resp.json()["data"]}
    assert ids == {"myopusmodel", "housemodel"}


def test_discovered_alias_target_is_hidden_from_the_listing(alias_config: GatewayConfig) -> None:
    # With discovery on, a provider genuinely returns the alias target
    # (anthropic:claude-opus-4). It must still be withheld from the listing:
    # publishing a discovered target would expose the exact provider:model name
    # the alias exists to hide, the same leak the pricing-only phase guards.
    from any_llm.types.model import Model

    discovered = [("anthropic", Model(id="claude-opus-4", created=1_700_000_000, object="model", owned_by="anthropic"))]
    with patch("gateway.services.merged_catalog_service.discover_all_models", new=AsyncMock(return_value=discovered)):
        client_gen = build_test_client(alias_config.model_copy(update={"model_discovery": True}))
        discovery_client = next(client_gen)
        try:
            resp = discovery_client.get(f"{API_ROOT}/models", headers=HEADERS)
        finally:
            client_gen.close()

    assert resp.status_code == 200
    ids = {m["id"] for m in resp.json()["data"]}
    # The alias display name is listed; the discovered target it points at is not.
    assert "myopusmodel" in ids
    assert "anthropic:claude-opus-4" not in ids


def test_pricing_on_unaliased_model_still_lists_it(client: TestClient) -> None:
    # Only alias targets are withheld; a priced model nothing points at is still
    # listed, preserving the pricing-only listing behavior.
    client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "anthropic:claude-haiku-4",
            "input_price_per_million": 1.0,
            "output_price_per_million": 5.0,
        },
        headers=HEADERS,
    )
    resp = client.get(f"{API_ROOT}/models", headers=HEADERS)
    assert resp.status_code == 200
    ids = {m["id"] for m in resp.json()["data"]}
    assert ids == {"myopusmodel", "housemodel", "anthropic/claude-haiku-4"}


def test_provider_filter_excludes_aliases(client: TestClient) -> None:
    # A ?provider= filter asks for one provider's real models and must not leak
    # the alias mapping.
    resp = client.get(f"{API_ROOT}/models", params={"provider": "anthropic"}, headers=HEADERS)
    assert resp.status_code == 200
    ids = {m["id"] for m in resp.json()["data"]}
    assert "myopusmodel" not in ids


def test_get_model_by_alias(client: TestClient) -> None:
    resp = client.get(f"{API_ROOT}/models/housemodel", headers=HEADERS)
    assert resp.status_code == 200
    data = resp.json()
    assert data["id"] == "housemodel"
    assert data["owned_by"] == "otari"


# ---------------------------------------------------------------------------
# Request routing
# ---------------------------------------------------------------------------


def _post_chat_capture(client: TestClient, model: str) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    async def mock_acompletion(**kwargs: Any) -> None:
        captured.update(kwargs)
        raise _MockCompletionError

    with patch("gateway.api.routes.chat.acompletion", new=mock_acompletion):
        client.post(
            f"{API_ROOT}/chat/completions",
            json={"model": model, "messages": [{"role": "user", "content": "Hi"}], "user": "test-user"},
            headers=HEADERS,
        )
    assert captured, f"acompletion was never called for {model!r}"
    return captured


@pytest.mark.asyncio
async def test_alias_routes_to_provider_target(client: TestClient) -> None:
    _create_user(client)
    captured = _post_chat_capture(client, "myopusmodel")
    # any-llm sees the real model, with the target provider's credentials.
    assert captured["model"] == "anthropic:claude-opus-4"
    assert captured["api_key"] == "sk-ant"


@pytest.mark.asyncio
async def test_alias_routes_to_named_instance_target(client: TestClient) -> None:
    _create_user(client)
    captured = _post_chat_capture(client, "housemodel")
    # Alias -> named instance -> implementation, with the instance's credentials.
    assert captured["model"] == "openai:qwen3"
    assert captured["api_base"] == "https://box.ts.net/v1"
    assert captured["api_key"] == "home-lab-token"


@pytest.mark.asyncio
async def test_response_model_echoes_alias(client: TestClient) -> None:
    _create_user(client)

    mock_response = ChatCompletion(
        id="chatcmpl-alias",
        object="chat.completion",
        created=0,
        model="claude-opus-4",  # what the provider returns
        choices=[
            Choice(
                index=0,
                message=ChatCompletionMessage(role="assistant", content="hi"),
                finish_reason="stop",
            )
        ],
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )

    async def mock_acompletion(**kwargs: Any) -> ChatCompletion:
        return mock_response

    with patch("gateway.api.routes.chat.acompletion", new=mock_acompletion):
        resp = client.post(
            f"{API_ROOT}/chat/completions",
            json={"model": "myopusmodel", "messages": [{"role": "user", "content": "Hi"}], "user": "test-user"},
            headers=HEADERS,
        )
    assert resp.status_code == 200
    # The caller sees the alias they sent, not the underlying model name.
    assert resp.json()["model"] == "myopusmodel"


@pytest.mark.asyncio
async def test_streaming_response_model_echoes_alias(client: TestClient) -> None:
    _create_user(client)

    async def chunk_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield ChatCompletionChunk(
            id="chatcmpl-alias",
            object="chat.completion.chunk",
            created=0,
            model="claude-opus-4",  # what the provider streams back
            choices=[ChunkChoice(index=0, delta=ChoiceDelta(role="assistant", content="hi"), finish_reason="stop")],
            usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )

    async def mock_acompletion(**kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        return chunk_stream()

    with patch("gateway.api.routes.chat.acompletion", new=mock_acompletion):
        resp = client.post(
            f"{API_ROOT}/chat/completions",
            json={
                "model": "myopusmodel",
                "messages": [{"role": "user", "content": "Hi"}],
                "user": "test-user",
                "stream": True,
            },
            headers=HEADERS,
        )
    assert resp.status_code == 200
    body = resp.text
    # The streamed chunks carry the alias, never the underlying model name.
    assert "myopusmodel" in body
    assert "claude-opus-4" not in body


# ---------------------------------------------------------------------------
# Non-chat surfaces whose responses carry a ``model`` field
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_embeddings_response_model_echoes_alias(client: TestClient) -> None:
    _create_user(client)

    mock_response = CreateEmbeddingResponse(
        data=[Embedding(embedding=[0.1, 0.2], index=0, object="embedding")],
        model="qwen3",  # what the provider returns
        object="list",
        usage=Usage(prompt_tokens=5, total_tokens=5),
    )

    with patch("gateway.api.routes.embeddings.aembedding", new_callable=AsyncMock, return_value=mock_response):
        resp = client.post(
            f"{API_ROOT}/embeddings",
            json={"model": "housemodel", "input": "hello", "user": "test-user"},
            headers=HEADERS,
        )
    assert resp.status_code == 200
    # The caller sees the alias they sent, not the underlying model name.
    assert resp.json()["model"] == "housemodel"


@pytest.mark.asyncio
async def test_rerank_response_model_echoes_alias(endpoint_client: TestClient) -> None:
    _create_user(endpoint_client)

    mock_response = RerankResponse(
        id="rerank-alias",
        model="rerank-v3.5",  # what the provider returns
        results=[RerankResult(index=0, relevance_score=0.9)],
    )

    with patch("gateway.api.routes.rerank.arerank", new_callable=AsyncMock, return_value=mock_response):
        resp = endpoint_client.post(
            f"{API_ROOT}/rerank",
            json={"model": "myreranker", "query": "q", "documents": ["a"], "user": "test-user"},
            headers=HEADERS,
        )
    assert resp.status_code == 200
    # The caller sees the alias they sent, not the underlying model name.
    assert resp.json()["model"] == "myreranker"


@pytest.mark.asyncio
async def test_moderations_response_model_echoes_alias(client: TestClient) -> None:
    _create_user(client)

    mock_response = ModerationResponse(
        id="modr-alias",
        model="claude-opus-4",  # what the provider returns
        results=[
            ModerationResult(
                flagged=False,
                categories={"violence": False},
                category_scores={"violence": 0.01},
            )
        ],
    )

    with patch("gateway.api.routes.moderations.amoderation", new_callable=AsyncMock, return_value=mock_response):
        resp = client.post(
            f"{API_ROOT}/moderations",
            json={"model": "myopusmodel", "input": "hello", "user": "test-user"},
            headers=HEADERS,
        )
    assert resp.status_code == 200
    # The caller sees the alias they sent, not the underlying model name.
    assert resp.json()["model"] == "myopusmodel"


def test_embeddings_error_detail_names_the_alias_not_its_target(client: TestClient) -> None:
    """A provider's refusal is passed through, but not the target it names."""
    _create_user(client)
    request = httpx2.Request("POST", "https://box.ts.net/v1/embeddings")
    upstream = openai.NotFoundError(
        "Error code: 404 - The model `qwen3` does not exist or you do not have access to it.",
        response=httpx2.Response(404, request=request),
        body={"message": "The model `qwen3` does not exist or you do not have access to it."},
    )

    with patch(
        "gateway.api.routes.embeddings.aembedding",
        new_callable=AsyncMock,
        side_effect=convert_exception(upstream, "openai"),
    ):
        resp = client.post(
            f"{API_ROOT}/embeddings",
            json={"model": "housemodel", "input": "hello", "user": "test-user"},
            headers=HEADERS,
        )
    assert resp.status_code == 404
    detail = resp.json()["detail"]
    assert "qwen3" not in detail
    assert "home_lab" not in detail
    assert "`housemodel` does not exist" in detail
