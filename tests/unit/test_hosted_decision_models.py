"""Tests for hosted decision-only providers, SelectorDecision lookup, and hosted-backed recommenders."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401
from gateway.api.routes._passthrough import SelectorDecision
from gateway.core.config import GatewayConfig, hosted_provider_name_problem
from gateway.core.settings.providers import parse_hosted_providers
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.routing_exceptions import InvalidAgentRecommenderError
from gateway.models.pricing import API_ORIGIN, MODEL_KIND, ModelPricing
from gateway.models.providers import HostedProvider, HostedProviderModel
from gateway.ports.model_provider_port import HostedAccessDeniedError, HostedCredential, HostedModels
from gateway.repositories.routing import AgentRecommenderRepository
from gateway.schemas.inference import DecisionRequest
from gateway.schemas.routing import AgentRecommenderCreate, AgentRecommenderUpdate
from gateway.services.health_checks._offerings import list_hosted_offerings
from gateway.services.model_access import _known_prefix
from gateway.services.model_discovery_service import _supports_list_models
from gateway.services.provider_metadata_service import known_provider_detail, list_known_provider_summaries
from gateway.services.providers import (
    reset_hosted_name_index,
    reset_workspace_hosted_access_cache,
)
from gateway.services.providers._hosted_credentials import encrypt_key, normalize_provider
from gateway.services.providers._hosted_name_index import refresh_hosted_name_index
from gateway.services.routing import (
    AgentRecommenderService,
    active_agent_recommender,
    refresh_agent_recommenders,
    reset_agent_recommenders,
    stored_decision_model,
)
from gateway.services.secret_box import generate_secret_key
from gateway.types.models_dev import ModelsDevApi, ModelsDevCatalog, ModelsDevModel, ModelsDevProvider


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    reset_agent_recommenders()
    reset_hosted_name_index()
    reset_workspace_hosted_access_cache()
    yield
    reset_agent_recommenders()
    reset_hosted_name_index()
    reset_workspace_hosted_access_cache()


def _decision_request(model: str) -> DecisionRequest:
    return DecisionRequest.model_validate(
        {
            "model": model,
            "state": "route this task",
            "questions": {"pick": {"type": "noul", "instructions": "yes or no?"}},
        }
    )


@dataclass
class _StubModelProviderPort:
    credential: HostedCredential | None = None
    calls: int = 0

    async def resolve_hosted_credential(
        self,
        *,
        organization_id: uuid.UUID,
        workspace_id: uuid.UUID | None,
        provider: str,
        model: str | None,
    ) -> HostedCredential | None:
        self.calls += 1
        return self.credential

    async def get_hosted_models(self, *, organization_id: uuid.UUID | None) -> HostedModels:
        return {}


def test_typesafe_accepted_in_hosted_provider_config_and_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    parsed = parse_hosted_providers(
        {
            "typesafe": {"api_key": "ts-key-1"},
            "ts-eu": {"provider": "typesafe", "api_key": "ts-key-2", "zero_data_retention": True},
        }
    )
    assert parsed["typesafe"].provider == "typesafe"
    assert parsed["ts-eu"].provider == "typesafe"
    assert parsed["ts-eu"].zero_data_retention is True

    assert normalize_provider("typesafe") == "typesafe"
    assert hosted_provider_name_problem("typesafe", "typesafe") is None
    assert hosted_provider_name_problem("typesafe", "openrouter") == "names another provider"

    summaries = list_known_provider_summaries()
    assert any(item.id == "typesafe" for item in summaries)

    monkeypatch.setenv("TYPESAFE_API_KEY", "env-key")
    detail = known_provider_detail("typesafe")
    assert detail is not None
    assert detail.id == "typesafe"
    assert detail.env_key == "TYPESAFE_API_KEY"
    assert detail.default_api_base == "https://api.typesafe.ai"
    assert detail.requires_api_key is True
    assert detail.env_key_present is True


def test_typesafe_supports_list_models_and_known_prefix() -> None:
    assert _supports_list_models("typesafe") is True

    config = GatewayConfig(providers={}, decision_providers={})
    assert _known_prefix(config, "typesafe", ()) is True


@pytest.mark.asyncio
async def test_health_checks_skip_decision_only_providers() -> None:
    class _FakeHosted:
        async def serveable_models(self, *, organization_id: uuid.UUID | None) -> dict[str, set[str]]:
            return {"ts-prod": {"jev-latest"}}

        async def resolve(self, name: str, *, organization_id: uuid.UUID | None):
            return type(
                "Cred",
                (),
                {"implementation": "typesafe", "api_key": "k", "api_base": None, "client_args": None},
            )()

    assert await list_hosted_offerings(_FakeHosted()) == []  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_selector_decision_prefers_hosted_then_falls_back_to_config() -> None:
    config = GatewayConfig(
        providers={},
        decision_providers={"typesafe": {"provider": "typesafe", "api_key": "cfg-key"}},
    )
    hosted_cred = HostedCredential(
        api_key="hosted-key",
        api_base="https://hosted.typesafe.internal",
        response_provider="ts-prod",
        implementation="typesafe",
    )
    port = _StubModelProviderPort(credential=hosted_cred)
    call = SelectorDecision(config, _decision_request("ts-prod:jev-latest"), port)
    quote = await call.resolve(organization_id=None, workspace_id=None)
    assert quote.provider == "ts-prod"
    assert quote.model == "jev-latest"
    assert quote.provider_type == "typesafe"
    assert call._provider is not None
    assert call._provider.api_key == "hosted-key"
    assert call._provider.url == "https://hosted.typesafe.internal/v1/systemone"

    empty_port = _StubModelProviderPort(credential=None)
    fallback_call = SelectorDecision(config, _decision_request("typesafe:jev-latest"), empty_port)
    fallback_quote = await fallback_call.resolve(organization_id=None, workspace_id=None)
    assert fallback_quote.provider == "typesafe"
    assert fallback_call._provider is not None
    assert fallback_call._provider.api_key == "cfg-key"


@pytest.mark.asyncio
async def test_selector_decision_surfaces_workspace_denial_without_fallback() -> None:
    config = GatewayConfig(
        providers={},
        decision_providers={"typesafe": {"provider": "typesafe", "api_key": "cfg-key"}},
    )
    hosted_cred = HostedCredential(
        api_key="hosted-key",
        api_base=None,
        response_provider="typesafe",
        implementation="typesafe",
    )
    port = _StubModelProviderPort(credential=hosted_cred)
    call = SelectorDecision(config, _decision_request("typesafe:jev-latest"), port)
    with (
        patch(
            "gateway.api.routes._passthrough.hosted_credential_for",
            new=AsyncMock(side_effect=HostedAccessDeniedError("denied")),
        ),
        pytest.raises(HostedAccessDeniedError),
    ):
        await call.resolve(organization_id=None, workspace_id=uuid.uuid4())


@pytest_asyncio.fixture
async def db_env() -> AsyncIterator[tuple[UnitOfWork, GatewayConfig]]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        config = GatewayConfig(providers={}, decision_providers={})
        async with async_sessionmaker(engine, expire_on_commit=False)() as session:
            uow = UnitOfWork(session)
            yield uow, config
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_hosted_decision_models_and_recommender_lifecycle(
    db_env: tuple[UnitOfWork, GatewayConfig],
) -> None:
    uow, config = db_env
    session = uow._session  # noqa: SLF001
    async with uow:
        session.add(
            HostedProvider(
                name="ts-prod",
                provider="typesafe",
                encrypted_api_key=encrypt_key("ts-secret-key"),
                api_base="https://api.typesafe.ai",
                enabled=True,
                zero_data_retention=True,
            )
        )
        session.add(
            HostedProvider(
                name="openrouter",
                provider="openrouter",
                encrypted_api_key=encrypt_key("or-secret-key"),
                enabled=True,
                zero_data_retention=False,
            )
        )
        session.add_all(
            [
                HostedProviderModel(provider="ts-prod", model="jev-latest", enabled=True),
                HostedProviderModel(provider="openrouter", model="decider/v1", enabled=True),
                HostedProviderModel(provider="openrouter", model="openai/gpt-4o", enabled=True),
                HostedProviderModel(provider="openrouter", model="custom/unlisted", enabled=True),
                ModelPricing(
                    kind=MODEL_KIND,
                    model_key="ts-prod:jev-latest",
                    effective_at=datetime.now(UTC),
                    input_price_per_million=Decimal("0.25"),
                    output_price_per_million=Decimal("0.50"),
                    pricing_tiers=[],
                    unit="token",
                    rates={},
                    origin=API_ORIGIN,
                ),
            ]
        )

    catalog = ModelsDevCatalog(
        providers={
            "openrouter": ModelsDevProvider(
                id="openrouter",
                name="OpenRouter",
                doc=None,
                models={
                    "decider/v1": ModelsDevModel(
                        id="decider/v1",
                        name="Decider",
                        api=[ModelsDevApi(protocol="systemone")],
                    ),
                    "openai/gpt-4o": ModelsDevModel(
                        id="openai/gpt-4o",
                        name="GPT-4o",
                        api=[ModelsDevApi(protocol="chat-completions")],
                    ),
                },
            )
        }
    )

    service = AgentRecommenderService(uow, AgentRecommenderRepository(uow), config=config)
    with patch(
        "gateway.services.routing._agent_recommender_service.cached_models_dev_catalog",
        return_value=catalog,
    ):
        listed = await service.decision_models()
    selectors = [item.selector for item in listed.data]
    assert "ts-prod:jev-latest" in selectors
    assert "openrouter:decider/v1" in selectors
    assert "openrouter:custom/unlisted" in selectors
    assert "openrouter:openai/gpt-4o" not in selectors
    await refresh_hosted_name_index(uow, config)
    assert _known_prefix(config, "ts-prod", ()) is True

    created = await service.create(AgentRecommenderCreate(hosted_provider_name="ts-prod", model=" jev-latest "))
    assert created.hosted_provider_name == "ts-prod"
    assert created.provider == "typesafe"
    assert created.model == "jev-latest"
    assert created.has_api_key is False
    assert created.input_price_per_million == 0.25
    assert created.output_price_per_million == 0.5
    assert created.enabled is True

    active = active_agent_recommender()
    assert active is not None
    assert active.hosted_provider_name == "ts-prod"
    assert active.provider == "typesafe"
    assert active.api_key == "ts-secret-key"
    assert active.zero_data_retention is True
    assert active.price.input_price_per_million == Decimal("0.25")
    assert stored_decision_model("ts-prod:jev-latest") == active
    assert stored_decision_model("typesafe:jev-latest") == active

    # Disable the backing hosted provider: disabling the recommender must still succeed.
    from sqlalchemy import update

    async with uow:
        await session.execute(update(HostedProvider).where(HostedProvider.name == "ts-prod").values(enabled=False))
    await refresh_agent_recommenders(uow, config)
    assert active_agent_recommender() is None

    disabled = await service.update(created.id, AgentRecommenderUpdate(enabled=False))
    assert disabled.enabled is False

    # Re-enabling a row whose hosted provider is disabled is refused.
    with pytest.raises(InvalidAgentRecommenderError, match="disabled"):
        await service.update(created.id, AgentRecommenderUpdate(enabled=True))
