"""A vector store resolves its embedding model as /embeddings does: to a provider that has embeddings."""

import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.api.routes import _vector_store_ingestion as ingestion
from gateway.api.routes import _vector_store_search as search
from gateway.core.config import GatewayConfig
from gateway.services import catalog as selectors
from gateway.services.catalog import EMBEDDING
from gateway.services.vector_stores import ActingKey, EmbeddingTargetMovedError

_ANTHROPIC = "anthropic:embed-x"
_OPENAI = "openai:embed-x"
_ID = "acme/embed-x"


@pytest.fixture
def config() -> GatewayConfig:
    return GatewayConfig(master_key="k", providers={"anthropic": {"api_key": "x"}, "openai": {"api_key": "x"}})


@pytest.fixture(autouse=True)
def anthropic_first() -> Iterator[None]:
    rows = [
        selectors.OfferingRow(_ANTHROPIC, "anthropic", "anthropic", 0.1),
        selectors.OfferingRow(_OPENAI, "openai", "openai", 0.2),
    ]
    selectors.set_selector_index(selectors.build_selector_index(rows, {_ID: ("embed-x", (_ANTHROPIC, _OPENAI))}))
    yield
    selectors.reset_selector_index()


@asynccontextmanager
async def _session() -> AsyncIterator[MagicMock]:
    yield MagicMock()


@pytest.mark.asyncio
async def test_ingestion_pins_a_catalog_id_to_a_provider_with_embeddings(
    config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ingestion, "create_session", _session)
    monkeypatch.setattr(ingestion, "resolve_request_allowlist", AsyncMock(return_value=None))
    embedder = ingestion.GatewayEmbedder(MagicMock(), config)
    key = MagicMock(user_id="u", workspace_id=uuid.uuid4())
    monkeypatch.setattr(embedder, "_key", AsyncMock(return_value=key))

    pinned = await embedder.resolve(ActingKey("k", "u", key.workspace_id), _ID)

    assert pinned == _OPENAI


@pytest.mark.asyncio
async def test_ingestion_pins_only_a_provider_the_key_may_use(monkeypatch: pytest.MonkeyPatch) -> None:
    mistral = "mistral:embed-x"
    rows = [
        selectors.OfferingRow(_ANTHROPIC, "anthropic", "anthropic", 0.1),
        selectors.OfferingRow(_OPENAI, "openai", "openai", 0.2),
        selectors.OfferingRow(mistral, "mistral", "mistral", 0.3),
    ]
    selectors.set_selector_index(
        selectors.build_selector_index(rows, {_ID: ("embed-x", (_ANTHROPIC, _OPENAI, mistral))})
    )
    config = GatewayConfig(
        master_key="k",
        providers={"anthropic": {"api_key": "x"}, "openai": {"api_key": "x"}, "mistral": {"api_key": "x"}},
    )
    monkeypatch.setattr(ingestion, "create_session", _session)
    monkeypatch.setattr(ingestion, "resolve_request_allowlist", AsyncMock(return_value=["anthropic:*", "mistral:*"]))
    embedder = ingestion.GatewayEmbedder(MagicMock(), config)
    key = MagicMock(user_id="u", workspace_id=uuid.uuid4())
    monkeypatch.setattr(embedder, "_key", AsyncMock(return_value=key))

    assert await embedder.resolve(ActingKey("k", "u", key.workspace_id), _ID) == mistral


@pytest.mark.asyncio
async def test_ingestion_asks_for_embeddings_of_every_provider_it_calls(
    config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ingestion, "create_session", _session)
    for name in ("_request_for", "release_scope", "get_registry", "build_budget_service"):
        monkeypatch.setattr(ingestion, name, MagicMock())
    spy = AsyncMock(side_effect=ingestion._TargetMoved())
    monkeypatch.setattr(ingestion, "run_passthrough", spy)
    embedder = ingestion.GatewayEmbedder(MagicMock(), config)
    monkeypatch.setattr(embedder, "_key", AsyncMock(return_value=MagicMock()))

    with pytest.raises(EmbeddingTargetMovedError):
        await embedder.embed(
            ActingKey("k", "u", uuid.uuid4()), _OPENAI, ["a"], None, before_sending=AsyncMock(), billed=AsyncMock()
        )

    assert spy.await_args is not None
    assert spy.await_args.kwargs["capability"] is EMBEDDING


def _query_embedder(config: GatewayConfig) -> search.PassthroughQueryEmbedder:
    key: Any = MagicMock(user_id="u", workspace_id=uuid.uuid4())
    return search.PassthroughQueryEmbedder(
        raw_request=MagicMock(),
        response=None,
        api_key=key,
        db=MagicMock(),
        config=config,
        log_writer=MagicMock(),
        budgets=MagicMock(),
    )


@pytest.mark.asyncio
async def test_search_asks_for_embeddings_when_it_embeds_the_query(
    config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = AsyncMock(side_effect=search._TargetMoved())
    monkeypatch.setattr(search, "run_passthrough", spy)

    with pytest.raises(EmbeddingTargetMovedError):
        await _query_embedder(config).embed_query(_OPENAI, "q", dimensions=None, before_sending=AsyncMock())

    assert spy.await_args is not None
    assert spy.await_args.kwargs["capability"] is EMBEDDING
