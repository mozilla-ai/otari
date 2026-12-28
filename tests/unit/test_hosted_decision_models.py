"""Tests for hosted decision-only providers, SelectorDecision lookup, and hosted-backed recommenders."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from sqlalchemy import update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401
from gateway.adapters.agent_model_recommender_adapter import DecisionProviderRecommender
from gateway.api.routes._passthrough import DecisionUnavailableError, SelectorDecision
from gateway.api.routes.agent_routing import _RecommenderCall
from gateway.core.config import GatewayConfig, hosted_provider_name_problem
from gateway.core.settings.providers import parse_hosted_providers
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.routing_exceptions import InvalidAgentRecommenderError, RecommenderNotConfiguredError
from gateway.models.pricing import API_ORIGIN, MODEL_KIND, ModelPricing
from gateway.models.providers import HostedProvider, HostedProviderDisabledVendor, HostedProviderModel
from gateway.ports.agent_model_recommender_port import SubagentSpawn
from gateway.ports.model_provider_port import HostedAccessDeniedError, HostedCredential, HostedModels
from gateway.repositories.routing import AgentRecommenderRepository
from gateway.schemas.inference import DecisionRequest
from gateway.schemas.routing import AgentRecommenderCreate, AgentRecommenderUpdate
from gateway.services.health_checks._offerings import list_hosted_offerings
from gateway.services.inference import (
    UnknownDecisionProviderError,
    decision_provider_from_hosted,
    resolve_decision_provider,
)
from gateway.services.model_access import _known_prefix
from gateway.services.model_discovery_service import _supports_list_models
from gateway.services.pricing import latest_model_rates
from gateway.services.provider_metadata_service import known_provider_detail, list_known_provider_summaries
from gateway.services.providers import (
    CountryNotServedError,
    ResolvedHostedProvider,
    list_hosted_decision_providers,
    reset_hosted_name_index,
    reset_workspace_hosted_access_cache,
)
from gateway.services.providers._hosted_credentials import encrypt_key, normalize_provider
from gateway.services.providers._hosted_name_index import refresh_hosted_name_index
from gateway.services.routing import (
    AgentRecommenderService,
    active_agent_recommender,
    refresh_agent_recommenders,
    replace_agent_recommenders,
    reset_agent_recommenders,
    stored_decision_model,
    using_recommender_hosted_credential,
)
from gateway.services.secret_box import generate_secret_key
from gateway.types.country_gate import CountryGate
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


def _spawn() -> SubagentSpawn:
    return SubagentSpawn(
        harness="claude-code",
        session_id="sess_1",
        tool_use_id="tool_1",
        agent_type="Explore",
        description="find files",
        prompt="locate routing tests",
        parent_model="sonnet",
        requested_model=None,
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


def test_hosted_api_base_strips_version_suffix_without_changing_config_contract() -> None:
    hosted = decision_provider_from_hosted(
        "llama-local",
        "llamacpp",
        api_key=None,
        api_base="http://host.docker.internal:8080/v1",
    )
    assert hosted.url == "http://host.docker.internal:8080/v1/systemone"

    hosted_ts = decision_provider_from_hosted(
        "ts-proxy",
        "typesafe",
        api_key="k",
        api_base="https://proxy.example/v1/",
    )
    assert hosted_ts.url == "https://proxy.example/v1/systemone"

    hosted_gemini = decision_provider_from_hosted(
        "gem-proxy",
        "gemini",
        api_key="k",
        api_base="https://gemini.example/v1beta",
    )
    assert hosted_gemini.url == "https://gemini.example/v1beta/decisions"

    config = GatewayConfig(
        providers={},
        decision_providers={"llamacpp": {"provider": "llamacpp", "api_base": "http://127.0.0.1:8080"}},
    )
    cfg_provider, _ = resolve_decision_provider(config, "llamacpp:jev")
    assert cfg_provider.url == "http://127.0.0.1:8080/v1/systemone"


@pytest.mark.asyncio
async def test_health_checks_skip_decision_only_providers() -> None:
    class _FakeHosted:
        async def serveable_models(self, *, organization_id: uuid.UUID | None) -> dict[str, set[str]]:
            return {"ts-prod": {"jev-latest"}}

        async def resolve(self, name: str, *, organization_id: uuid.UUID | None) -> ResolvedHostedProvider | None:
            return ResolvedHostedProvider(
                api_key="k",
                api_base=None,
                client_args=None,
                name=name,
                implementation="typesafe",
            )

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
    ts_row = HostedProvider(
        name="ts-prod",
        provider="typesafe",
        encrypted_api_key=encrypt_key("ts-secret-key"),
        api_base="https://api.typesafe.ai",
        enabled=True,
        zero_data_retention=True,
    )
    or_row = HostedProvider(
        name="openrouter",
        provider="openrouter",
        encrypted_api_key=encrypt_key("or-secret-key"),
        enabled=True,
        zero_data_retention=False,
    )
    async with uow:
        session.add_all([ts_row, or_row])
        await session.flush()
        ts_id = ts_row.id
        session.add_all(
            [
                HostedProviderModel(provider="ts-prod", model="jev-latest", enabled=True),
                HostedProviderModel(provider="openrouter", model="decider/v1", enabled=True),
                HostedProviderModel(provider="openrouter", model="openai/gpt-4o", enabled=True),
                HostedProviderModel(provider="openrouter", model="custom/unlisted", enabled=True),
                HostedProviderModel(provider="openrouter", model="blocked/model", enabled=True),
                HostedProviderDisabledVendor(provider="openrouter", vendor="blocked"),
                ModelPricing(
                    kind=MODEL_KIND,
                    model_key="ts-prod:jev-latest",
                    effective_at=datetime.now(UTC) - timedelta(hours=1),
                    input_price_per_million=Decimal("0.25"),
                    output_price_per_million=Decimal("0.50"),
                    pricing_tiers=[],
                    unit="token",
                    rates={},
                    origin=API_ORIGIN,
                ),
                ModelPricing(
                    kind=MODEL_KIND,
                    model_key="ts-prod:jev-latest",
                    effective_at=datetime.now(UTC) + timedelta(days=2),
                    input_price_per_million=Decimal("9.99"),
                    output_price_per_million=Decimal("9.99"),
                    pricing_tiers=[],
                    unit="token",
                    rates={},
                    origin=API_ORIGIN,
                ),
            ]
        )

    rates = await latest_model_rates(uow, ["ts-prod:jev-latest"])
    assert rates["ts-prod:jev-latest"] == (Decimal("0.25"), Decimal("0.50"))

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
                        api=(ModelsDevApi(protocol="systemone"),),
                    ),
                    "openai/gpt-4o": ModelsDevModel(
                        id="openai/gpt-4o",
                        name="GPT-4o",
                        api=(ModelsDevApi(protocol="chat-completions"),),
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
    assert "openrouter:blocked/model" not in selectors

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
    assert active.hosted_provider_id == ts_id
    assert active.provider == "typesafe"
    assert active.api_key is None
    assert active.api_base is None
    assert active.zero_data_retention is True
    assert active.price.input_price_per_million == Decimal("0.25")
    assert stored_decision_model("ts-prod:jev-latest") == active
    assert stored_decision_model("typesafe:jev-latest") is None

    # Disabling only the model in the hosted roster deactivates the recommender on refresh.
    async with uow:
        await session.execute(
            update(HostedProviderModel)
            .where(HostedProviderModel.provider == "ts-prod", HostedProviderModel.model == "jev-latest")
            .values(enabled=False)
        )
    await refresh_agent_recommenders(uow, config)
    assert active_agent_recommender() is None

    # Re-enable the model, then disable the provider itself.
    async with uow:
        await session.execute(
            update(HostedProviderModel)
            .where(HostedProviderModel.provider == "ts-prod", HostedProviderModel.model == "jev-latest")
            .values(enabled=True)
        )
    await refresh_agent_recommenders(uow, config)
    assert active_agent_recommender() is not None

    async with uow:
        await session.execute(update(HostedProvider).where(HostedProvider.name == "ts-prod").values(enabled=False))
    await refresh_agent_recommenders(uow, config)
    assert active_agent_recommender() is None

    disabled = await service.update(created.id, AgentRecommenderUpdate(enabled=False))
    assert disabled.enabled is False

    with pytest.raises(InvalidAgentRecommenderError, match="disabled"):
        await service.update(created.id, AgentRecommenderUpdate(enabled=True))


@pytest.mark.asyncio
async def test_disabled_roster_overrides_declared_models_and_dedup_keeps_active(
    db_env: tuple[UnitOfWork, GatewayConfig],
) -> None:
    uow, _ = db_env
    session = uow._session  # noqa: SLF001
    config = GatewayConfig(
        providers={},
        decision_providers={},
        hosted_providers={"typesafe": {"api_key": "cfg-key", "models": ["jev-a", "jev-b"]}},
    )
    async with uow:
        session.add(HostedProviderModel(provider="typesafe", model="jev-a", enabled=False))
        session.add(HostedProviderModel(provider="typesafe", model="jev-b", enabled=True))
    providers = await list_hosted_decision_providers(uow, config)
    ts = next(provider for provider in providers if provider.name == "typesafe")
    assert ts.models == ("jev-b",)
    assert ts.allows_model("jev-a") is False
    assert ts.allows_model("jev-b") is True

    # Declared model with no roster row is excluded too (runtime requires an enabled row).
    async with uow:
        session.add(HostedProviderModel(provider="typesafe", model="jev-c", enabled=True))
    config_missing = GatewayConfig(
        providers={},
        decision_providers={},
        hosted_providers={"typesafe": {"api_key": "cfg-key", "models": ["jev-unlisted", "jev-c"]}},
    )
    ts_missing = next(p for p in await list_hosted_decision_providers(uow, config_missing) if p.name == "typesafe")
    assert "jev-unlisted" not in ts_missing.models
    assert ts_missing.allows_model("jev-unlisted") is False
    assert ts_missing.allows_model("jev-c") is True

    # Two standalone rows sharing selector: older disabled, newer enabled.
    service = AgentRecommenderService(uow, AgentRecommenderRepository(uow), config=config)
    first = await service.create(
        AgentRecommenderCreate(provider="openrouter", model="dup-model", api_key="k1", input_price_per_million=1.0)
    )
    second = await service.create(
        AgentRecommenderCreate(provider="openrouter", model="dup-model", api_key="k2", input_price_per_million=1.0)
    )
    await service.update(first.id, AgentRecommenderUpdate(enabled=False))
    await service.update(second.id, AgentRecommenderUpdate(enabled=True))

    with patch("gateway.services.routing._agent_recommender_service.cached_models_dev_catalog", return_value=None):
        listed = await service.decision_models()
    by_selector = {item.selector: item for item in listed.data}
    assert by_selector["openrouter:dup-model"].enabled is True
    assert by_selector["typesafe:jev-b"].enabled is False


@pytest.mark.asyncio
async def test_recommender_call_enforces_hosted_org_country_and_lifetime(
    db_env: tuple[UnitOfWork, GatewayConfig],
) -> None:
    uow, config = db_env
    session = uow._session  # noqa: SLF001
    ts_row = HostedProvider(
        name="ts-prod",
        provider="typesafe",
        encrypted_api_key=encrypt_key("ts-key"),
        enabled=True,
        supported_countries=["US"],
    )
    async with uow:
        session.add(ts_row)
        await session.flush()
        ts_id = ts_row.id
        session.add(HostedProviderModel(provider="ts-prod", model="jev-latest", enabled=True))
        session.add(
            ModelPricing(
                kind=MODEL_KIND,
                model_key="ts-prod:jev-latest",
                effective_at=datetime.now(UTC) - timedelta(hours=1),
                input_price_per_million=Decimal("0.20"),
                output_price_per_million=Decimal("0.40"),
                pricing_tiers=[],
                unit="token",
                rates={},
                origin=API_ORIGIN,
            )
        )

    service = AgentRecommenderService(uow, AgentRecommenderRepository(uow), config=config)
    await service.create(AgentRecommenderCreate(hosted_provider_name="ts-prod", model="jev-latest"))

    adapter = DecisionProviderRecommender()
    with pytest.raises(RecommenderNotConfiguredError):
        await adapter.recommend(_spawn(), candidates={"haiku": None, "sonnet": None})

    # Org denied / model withdrawn (port returns None).
    call_denied = _RecommenderCall(
        adapter, _spawn(), {"haiku": None, "sonnet": None}, model_provider=_StubModelProviderPort(credential=None)
    )
    with pytest.raises(DecisionUnavailableError):
        await call_denied.resolve(organization_id=uuid.uuid4(), workspace_id=None)

    # Recreated provider with a different id must be refused.
    replaced_cred = HostedCredential(
        api_key="other-key",
        api_base=None,
        response_provider="ts-prod",
        implementation="typesafe",
        provider_id=uuid.uuid4(),
    )
    call_replaced = _RecommenderCall(
        adapter,
        _spawn(),
        {"haiku": None, "sonnet": None},
        model_provider=_StubModelProviderPort(credential=replaced_cred),
    )
    with pytest.raises(DecisionUnavailableError):
        await call_replaced.resolve(organization_id=uuid.uuid4(), workspace_id=None)

    # Country restriction is enforced via ensure_hosted_country.
    valid_cred = HostedCredential(
        api_key="ts-key",
        api_base=None,
        response_provider="ts-prod",
        implementation="typesafe",
        supported_countries=("US",),
        provider_id=ts_id,
    )
    call_country = _RecommenderCall(
        adapter, _spawn(), {"haiku": None, "sonnet": None}, model_provider=_StubModelProviderPort(credential=valid_cred)
    )
    gate = CountryGate(country="DE")
    with pytest.raises(CountryNotServedError):
        await call_country.resolve(organization_id=uuid.uuid4(), workspace_id=None, country_gate=gate)

    # Authorized call receives the credential only inside the context manager.
    allowed_gate = CountryGate(country="US")
    quote = await call_country.resolve(organization_id=uuid.uuid4(), workspace_id=None, country_gate=allowed_gate)
    assert quote.provider == "otari"
    assert quote.served_by == "ts-prod"
    with (
        using_recommender_hosted_credential(valid_cred),
        patch(
            "gateway.adapters.agent_model_recommender_adapter.request_decision",
            new=AsyncMock(
                return_value={
                    "model": "jev-latest",
                    "answers": {"model": {"type": "choice", "choice": "haiku"}},
                    "usage": {"input_tokens": 10, "output_tokens": 2},
                }
            ),
        ),
    ):
        recommendation = await adapter.recommend(_spawn(), candidates={"haiku": None, "sonnet": None})
    assert recommendation.model == "haiku"


@pytest.mark.asyncio
async def test_replace_agent_recommenders_wins_over_stale_periodic_refresh(
    db_env: tuple[UnitOfWork, GatewayConfig],
) -> None:
    uow, config = db_env
    service = AgentRecommenderService(uow, AgentRecommenderRepository(uow), config=config)
    first = await service.create(
        AgentRecommenderCreate(provider="typesafe", model="first-model", api_key="k1", input_price_per_million=1.0)
    )

    from gateway.services.routing._agent_recommenders import _store

    started = asyncio.Event()
    proceed = asyncio.Event()
    stale_snapshot = _store.snapshot

    async def _stale_loader() -> object:
        started.set()
        await proceed.wait()
        return stale_snapshot

    stale_task = asyncio.create_task(_store.refresh_with(_stale_loader))  # type: ignore[arg-type]
    await started.wait()

    async with uow:
        await AgentRecommenderRepository(uow).switch_off_all_but(uuid.uuid4())
        await AgentRecommenderRepository(uow).insert(
            hosted_provider_name=None,
            hosted_provider_id=None,
            provider="typesafe",
            model="second-model",
            api_base=None,
            encrypted_api_key=encrypt_key("k2"),
            api_key_last4=None,
            input_price_per_million=Decimal("1.0"),
            output_price_per_million=Decimal("0.0"),
            enabled=True,
        )

    await replace_agent_recommenders(uow, config)
    assert active_agent_recommender() is not None
    assert active_agent_recommender().model == "second-model"  # type: ignore[union-attr]

    proceed.set()
    await stale_task

    active = active_agent_recommender()
    assert active is not None
    assert active.model == "second-model"
    assert active.id != first.id


@pytest.mark.asyncio
async def test_hosted_validation_pricing_and_enable_only_identity(
    db_env: tuple[UnitOfWork, GatewayConfig],
) -> None:
    uow, _ = db_env
    session = uow._session  # noqa: SLF001
    config = GatewayConfig(providers={}, decision_providers={}, require_pricing=True)
    ts_row = HostedProvider(
        name="ts-prod",
        provider="typesafe",
        encrypted_api_key=encrypt_key("ts-key"),
        enabled=True,
    )
    async with uow:
        session.add(ts_row)
        await session.flush()
        session.add_all(
            [
                HostedProviderModel(provider="ts-prod", model="jev-priced", enabled=True),
                HostedProviderModel(provider="ts-prod", model="jev-unpriced", enabled=True),
                HostedProviderModel(provider="ts-prod", model="jev-free", enabled=True),
                ModelPricing(
                    kind=MODEL_KIND,
                    model_key="ts-prod:jev-priced",
                    effective_at=datetime.now(UTC) - timedelta(hours=1),
                    input_price_per_million=Decimal("0.30"),
                    output_price_per_million=Decimal("0.60"),
                    pricing_tiers=[],
                    unit="token",
                    rates={},
                    origin=API_ORIGIN,
                ),
                ModelPricing(
                    kind=MODEL_KIND,
                    model_key="ts-prod:jev-free",
                    effective_at=datetime.now(UTC) - timedelta(hours=1),
                    input_price_per_million=Decimal("0.00"),
                    output_price_per_million=Decimal("0.00"),
                    pricing_tiers=[],
                    unit="token",
                    rates={},
                    origin=API_ORIGIN,
                ),
            ]
        )

    service = AgentRecommenderService(uow, AgentRecommenderRepository(uow), config=config)
    incumbent = await service.create(AgentRecommenderCreate(hosted_provider_name="ts-prod", model="jev-priced"))
    assert incumbent.enabled is True

    # Unserved model is refused on create and update without disturbing the incumbent.
    with pytest.raises(InvalidAgentRecommenderError, match="not served"):
        await service.create(AgentRecommenderCreate(hosted_provider_name="ts-prod", model="typo"))
    candidate = await service.create(AgentRecommenderCreate(hosted_provider_name="ts-prod", model="jev-free"))
    with pytest.raises(InvalidAgentRecommenderError, match="not served"):
        await service.update(candidate.id, AgentRecommenderUpdate(model="typo", enabled=True))
    async with uow:
        incumbent_row = await AgentRecommenderRepository(uow).get(incumbent.id)
    assert incumbent_row is not None and incumbent_row.enabled is True

    # Unpriced hosted model is refused when require_pricing=True; explicit $0 row works.
    with pytest.raises(InvalidAgentRecommenderError, match="No pricing"):
        await service.create(AgentRecommenderCreate(hosted_provider_name="ts-prod", model="jev-unpriced"))
    assert candidate.input_price_per_million == 0.0

    # Recreating provider under same name blocks enable-only PATCH until provider is re-selected.
    await service.update(incumbent.id, AgentRecommenderUpdate(enabled=False))
    async with uow:
        await session.execute(update(HostedProvider).where(HostedProvider.name == "ts-prod").values(name="ts-old"))
        new_row = HostedProvider(
            name="ts-prod",
            provider="typesafe",
            encrypted_api_key=encrypt_key("ts-key-2"),
            enabled=True,
        )
        session.add(new_row)
        await session.flush()
        new_id = new_row.id

    with pytest.raises(InvalidAgentRecommenderError, match="replaced"):
        await service.update(incumbent.id, AgentRecommenderUpdate(enabled=True))

    rebound = await service.update(incumbent.id, AgentRecommenderUpdate(hosted_provider_name="ts-prod", enabled=True))
    assert rebound.enabled is True
    async with uow:
        rebound_row = await AgentRecommenderRepository(uow).get(incumbent.id)
    assert rebound_row is not None and rebound_row.hosted_provider_id == new_id


@pytest.mark.asyncio
async def test_concurrent_replace_keeps_newest_and_standalone_survives_hosted_error(
    db_env: tuple[UnitOfWork, GatewayConfig],
) -> None:
    uow, config = db_env
    service = AgentRecommenderService(uow, AgentRecommenderRepository(uow), config=config)
    await service.create(
        AgentRecommenderCreate(provider="typesafe", model="model-a", api_key="k1", input_price_per_million=1.0)
    )

    from gateway.services.routing import _agent_recommenders as ar

    started_a = asyncio.Event()
    release_a = asyncio.Event()
    original_build = ar._build_snapshot
    first_call = True

    async def _gated_build(u: UnitOfWork, rows: list[object], cfg: GatewayConfig | None) -> object:
        nonlocal first_call
        if first_call:
            first_call = False
            started_a.set()
            await release_a.wait()
        return await original_build(u, rows, cfg)  # type: ignore[arg-type]

    with patch.object(ar, "_build_snapshot", side_effect=_gated_build):
        task_a = asyncio.create_task(replace_agent_recommenders(uow, config))
        await started_a.wait()
        # Write B and finish its reload before A resumes.
        await service.create(
            AgentRecommenderCreate(provider="typesafe", model="model-b", api_key="k2", input_price_per_million=2.0)
        )
        # Switch B on via raw repo + replace (seq 2 > seq 1).
        async with uow:
            rows = await AgentRecommenderRepository(uow).list_all()
            b_row = next(r for r in rows if r.model == "model-b")
            await AgentRecommenderRepository(uow).switch_off_all_but(b_row.id)
            b_row.enabled = True
            await AgentRecommenderRepository(uow).save(b_row)
        await replace_agent_recommenders(uow, config)
        release_a.set()
        await task_a

    active = active_agent_recommender()
    assert active is not None
    assert active.model == "model-b"

    # Even when a hosted row exists and hosted lookup throws, standalone switch succeeds.
    async with uow:
        await AgentRecommenderRepository(uow).insert(
            hosted_provider_name="broken-hosted",
            hosted_provider_id=uuid.uuid4(),
            provider="typesafe",
            model="jev-x",
            api_base=None,
            encrypted_api_key=None,
            api_key_last4=None,
            input_price_per_million=Decimal("1.0"),
            output_price_per_million=Decimal("0.0"),
            enabled=False,
        )
    with patch.object(ar, "list_hosted_decision_providers", new=AsyncMock(side_effect=RuntimeError("db blip"))):
        standalone = await service.create(
            AgentRecommenderCreate(provider="typesafe", model="model-c", api_key="k3", input_price_per_million=1.0)
        )
        await service.update(standalone.id, AgentRecommenderUpdate(enabled=True))
    assert active_agent_recommender() is not None
    assert active_agent_recommender().model == "model-c"  # type: ignore[union-attr]


def test_hosted_decision_endpoints_require_https_for_credentials() -> None:
    for impl in ("typesafe", "openrouter", "llamacpp"):
        with pytest.raises(UnknownDecisionProviderError, match="https"):
            decision_provider_from_hosted("p", impl, api_key="secret", api_base="http://internal.example/v1")

    with pytest.raises(UnknownDecisionProviderError, match="https"):
        decision_provider_from_hosted("ts", "typesafe", api_key=None, api_base="http://internal.example/v1")

    ok_https = decision_provider_from_hosted("ts", "typesafe", api_key="secret", api_base="https://internal.example/v1")
    assert ok_https.url == "https://internal.example/v1/systemone"

    ok_llama = decision_provider_from_hosted(
        "llama", "llamacpp", api_key=None, api_base="http://host.docker.internal:8080/v1"
    )
    assert ok_llama.url == "http://host.docker.internal:8080/v1/systemone"


@pytest.mark.asyncio
async def test_selector_decision_and_recommender_refuse_http_credentialed_hosted_provider(
    db_env: tuple[UnitOfWork, GatewayConfig],
) -> None:
    uow, config = db_env
    session = uow._session  # noqa: SLF001
    cfg_with_fallback = GatewayConfig(
        providers={},
        decision_providers={"typesafe": {"provider": "typesafe", "api_key": "cfg-key"}},
    )
    http_cred = HostedCredential(
        api_key="hosted-key",
        api_base="http://plain.example/v1",
        response_provider="typesafe",
        implementation="typesafe",
    )
    call = SelectorDecision(
        cfg_with_fallback, _decision_request("typesafe:jev-latest"), _StubModelProviderPort(credential=http_cred)
    )
    with pytest.raises(DecisionUnavailableError, match="https"):
        await call.resolve(organization_id=None, workspace_id=None)

    ts_http = HostedProvider(
        name="ts-http",
        provider="typesafe",
        encrypted_api_key=encrypt_key("ts-key"),
        api_base="http://plain.example/v1",
        enabled=True,
    )
    async with uow:
        session.add(ts_http)
        await session.flush()
        ts_http_id = ts_http.id
        session.add(HostedProviderModel(provider="ts-http", model="jev-latest", enabled=True))

    service = AgentRecommenderService(uow, AgentRecommenderRepository(uow), config=config)
    with pytest.raises(InvalidAgentRecommenderError, match="no usable credential"):
        await service.create(AgentRecommenderCreate(hosted_provider_name="ts-http", model="jev-latest"))

    # Even if a stored row somehow targets an http credentialed provider, _RecommenderCall refuses it.
    async with uow:
        await AgentRecommenderRepository(uow).insert(
            hosted_provider_name="ts-http",
            hosted_provider_id=ts_http_id,
            provider="typesafe",
            model="jev-latest",
            api_base=None,
            encrypted_api_key=None,
            api_key_last4=None,
            input_price_per_million=Decimal("0.1"),
            output_price_per_million=Decimal("0.1"),
            enabled=True,
        )
    adapter = DecisionProviderRecommender()
    # Force quote through _RecommenderCall with a matching http credential.
    from gateway.ports.agent_model_recommender_port import Quote

    rec_port = _StubModelProviderPort(
        credential=HostedCredential(
            api_key="ts-key",
            api_base="http://plain.example/v1",
            response_provider="ts-http",
            implementation="typesafe",
            provider_id=ts_http_id,
        )
    )
    with patch.object(
        adapter,
        "quote",
        return_value=Quote(
            provider="otari",
            model="subagent-router",
            charge=Decimal("0.1"),
            served_by="ts-http",
            served_model="jev-latest",
            hosted_provider_name="ts-http",
            hosted_provider_id=ts_http_id,
            hosted_implementation="typesafe",
        ),
    ):
        rec_call = _RecommenderCall(adapter, _spawn(), {"haiku": None, "sonnet": None}, model_provider=rec_port)
        with pytest.raises(DecisionUnavailableError, match="https"):
            await rec_call.resolve(organization_id=uuid.uuid4(), workspace_id=None)
