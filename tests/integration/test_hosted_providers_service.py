"""The deployment's hosted providers, against a real database.

Exercised at the service layer: the store, the offer rule, the seeding, the
sweep and the runtime resolve. Model discovery and the community price dataset
are stubbed; a case that dialed for real would be testing the network.
"""

import asyncio
import uuid
from collections.abc import Awaitable, Callable, Iterator
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest
from any_llm import LLMProvider
from any_llm.types.model import Model
from sqlalchemy import Engine, delete, event, select, update
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import col

from gateway.adapters.model_provider_adapter import HostedProviderModelProviderAdapter
from gateway.api.deps import build_hosted_provider_service
from gateway.core.config import GatewayConfig, region_instance
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.providers_exceptions import (
    HostedCatalogEmptyError,
    HostedModelAlreadyOfferedError,
    HostedModelNameRequiredError,
    HostedModelNotFoundError,
    HostedProviderAlreadyExistsError,
    HostedProviderClientArgsRequiredError,
    HostedProviderClientArgsUnreadableError,
    HostedProviderFollowingRegionClientArgsError,
    HostedProviderKeyRequiredError,
    HostedProviderNotFoundError,
    HostedProviderRegionClientArgsRequiredError,
    HostedProviderUnknownOrganizationError,
    HostedProviderUnknownProviderError,
    HostedProviderUnsafeApiBaseError,
)
from gateway.exceptions.shared_exceptions import SecretBoxUnavailableTenancyError
from gateway.models.pricing import API_ORIGIN, SEED_ORIGIN, ModelPricing, OrganizationModelPricing
from gateway.models.providers import HostedProvider, HostedProviderModel, HostedProviderRegion, ProviderEndpoint
from gateway.models.secret_fields import REDACTED_VALUE
from gateway.models.tenancy import Organization
from gateway.ports.model_provider_port import HostedCredential
from gateway.repositories.providers import (
    HostedProviderModelRepository,
    HostedProviderVendorRepository,
)
from gateway.repositories.tenancy import OrganizationRepository, OrgProviderKeyRepository, WorkspaceRepository
from gateway.schemas.providers import (
    HostedModelCreateRequest,
    HostedModelUpdateRequest,
    HostedProviderCreateRequest,
    HostedProviderRegionCreateRequest,
    HostedProviderRegionUpdateRequest,
    HostedProviderTestRequest,
    HostedProviderUpdateRequest,
)
from gateway.services.model_discovery_service import ProviderDiscovery, get_model_cache
from gateway.services.pricing_service import configure_default_pricing
from gateway.services.providers import HostedProviderService
from gateway.services.providers._hosted_catalog import KEEP_FETCH_TOOL, KEEP_OWNED_ENDPOINT
from gateway.services.providers._hosted_name_index import reset_hosted_name_index
from gateway.services.providers._hosted_vendors import vendor_of
from gateway.services.secret_box import encrypt_secret, generate_secret_key
from gateway.types.models_dev import parse_catalog_v2

from .conftest import _to_async_url

pytestmark = pytest.mark.asyncio

KEY = "sk-live-hosted-1234"
DIAL = "gateway.services.providers._hosted_provider_service.test_provider_credentials"
DATASET = "gateway.services.pricing_service.default_model_pricing"


@pytest.fixture(autouse=True)
def _secret_key_and_default_pricing(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A secret box to store under, and the community dataset switched on, as a priced deployment runs."""
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    configure_default_pricing(True)
    yield
    configure_default_pricing(False)


def _service(db: AsyncSession, config: GatewayConfig | None = None) -> HostedProviderService:
    return build_hosted_provider_service(UnitOfWork(db), config=config or GatewayConfig())


def _discovery(
    monkeypatch: pytest.MonkeyPatch, *models: str, error: str | None = None, unsupported: bool = False
) -> list[dict[str, object]]:
    """Make every dial answer with ``models``, or with ``error`` and nothing. Returns the calls made."""
    calls: list[dict[str, object]] = []

    async def _stub(impl_name: str, **kwargs: object) -> ProviderDiscovery:
        calls.append({"provider": impl_name, **kwargs})
        return ProviderDiscovery(
            provider=impl_name,
            models=[]
            if error or unsupported
            else [Model(id=m, object="model", created=0, owned_by=impl_name) for m in models],
            error=error,
            discovery_unsupported=unsupported,
        )

    monkeypatch.setattr(DIAL, _stub)
    return calls


def _defaults(monkeypatch: pytest.MonkeyPatch, rates: dict[str, tuple[str, str]]) -> None:
    """Make the community dataset price exactly ``rates``, and nothing else."""

    def _stub(
        provider: str | None, model: str, as_of: object, *, implementation: str | None = None
    ) -> ModelPricing | None:
        if model not in rates:
            return None
        input_rate, output_rate = rates[model]
        return ModelPricing(
            model_key=f"{provider}:{model}",
            input_price_per_million=Decimal(input_rate),
            output_price_per_million=Decimal(output_rate),
            pricing_tiers=[],
            unit="token",
        )

    monkeypatch.setattr(DATASET, _stub)


def _defaults_carrying_a_search_price(monkeypatch: pytest.MonkeyPatch, search_price: float) -> None:
    """Make the community dataset price gpt-4o at a search rate no column holds."""

    def _stub(
        provider: str | None, model: str, as_of: object, *, implementation: str | None = None
    ) -> ModelPricing | None:
        if model != "gpt-4o":
            return None
        return ModelPricing(
            model_key=f"{provider}:{model}",
            input_price_per_million=Decimal("2.5"),
            output_price_per_million=Decimal("10"),
            pricing_tiers=[],
            unit="token",
            rates={
                "text": {"input": {"price": Decimal("2.5")}, "output": {"price": Decimal("10")}},
                "web_search": {"price": Decimal(search_price)},
            },
        )

    monkeypatch.setattr(DATASET, _stub)


async def _offered(db: AsyncSession, provider: str) -> dict[str, bool]:
    rows = (await db.execute(select(HostedProviderModel).where(HostedProviderModel.provider == provider))).scalars()
    return {row.model: row.enabled for row in rows}


async def _reasons(db: AsyncSession, provider: str) -> dict[str, str | None]:
    """Why each offered row is off, or None for one that is on."""
    rows = (await db.execute(select(HostedProviderModel).where(HostedProviderModel.provider == provider))).scalars()
    return {row.model: row.disabled_reason for row in rows}


async def _versions(db: AsyncSession, model_key: str) -> list[ModelPricing]:
    result = await db.execute(
        select(ModelPricing).where(ModelPricing.model_key == model_key).order_by(ModelPricing.effective_at)
    )
    return list(result.scalars().all())


async def _price(
    db: AsyncSession, model_key: str, input_rate: str, output_rate: str, *, origin: str = "config"
) -> None:
    db.add(
        ModelPricing(
            model_key=model_key,
            effective_at=datetime(2026, 1, 1, tzinfo=UTC),
            input_price_per_million=Decimal(input_rate),
            output_price_per_million=Decimal(output_rate),
            pricing_tiers=[],
            unit="token",
            origin=origin,
        )
    )
    await db.commit()


async def _organization(db: AsyncSession, slug: str = "acme") -> Organization:
    organization = await OrganizationRepository(db).create_organization(
        name=slug.title(), slug=slug, created_by_user_id=None
    )
    await db.commit()
    return organization


async def _override(db: AsyncSession, organization: Organization, model_key: str) -> None:
    db.add(
        OrganizationModelPricing(
            organization_id=organization.id,
            model_key=model_key,
            input_price_per_million=Decimal("1"),
            output_price_per_million=Decimal("2"),
            pricing_tiers=[],
            unit="token",
            origin=API_ORIGIN,
            effective_from=datetime(2026, 1, 1, tzinfo=UTC),
        )
    )
    await db.commit()


async def _own_key(db: AsyncSession, organization: Organization, provider: str) -> None:
    await OrgProviderKeyRepository(db).create_key(
        organization_id=organization.id,
        provider=provider,
        name="own",
        encrypted_api_key=None,
        last4=None,
        api_base=None,
        encrypted_client_args=None,
    )
    await db.commit()


async def _provider(service: HostedProviderService, monkeypatch: pytest.MonkeyPatch, *models: str) -> None:
    _discovery(monkeypatch, *models)
    await service.create_provider(HostedProviderCreateRequest(provider="openai", api_key=KEY))


async def _elsewhere(url: str, change: Callable[[HostedProviderService], Awaitable[None]]) -> None:
    """Apply ``change`` as another request would: a session of its own, committed before this one reads."""
    engine = create_async_engine(_to_async_url(url), pool_pre_ping=True)
    try:
        async with async_sessionmaker(engine, expire_on_commit=False)() as session:
            await change(_service(session))
    finally:
        await engine.dispose()


async def _repoint(service: HostedProviderService) -> None:
    await service.update_provider(
        "openai", HostedProviderUpdateRequest(api_base="https://b/v1", api_key="sk-live-moved-4321")
    )


async def _move_data_location(service: HostedProviderService) -> None:
    await service.update_provider("openai", HostedProviderUpdateRequest(data_location="EU"))


async def _add_one_model(service: HostedProviderService) -> None:
    await service.add_model("openai", HostedModelCreateRequest(model="gpt-4o-mini"))


# --------------------------------------------------------------------------- #
# Providers
# --------------------------------------------------------------------------- #


async def test_creating_a_provider_offers_what_it_lists_and_returns_no_key(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _discovery(monkeypatch, "gpt-4o", "gpt-4o-mini")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})

    public = await _service(async_db).create_provider(
        HostedProviderCreateRequest(provider="openai", api_key=KEY, client_args={"aws_secret_access_key": "shh"})
    )

    assert public.provider == "openai"
    assert public.api_key_last4 == "1234"
    assert public.client_args == {"aws_secret_access_key": REDACTED_VALUE}
    assert not any("sk-live" in str(value) for value in public.model_dump().values())
    # Priced by the dataset, so served; nothing prices the mini, so recorded off.
    assert await _offered(async_db, "openai") == {"gpt-4o": True, "gpt-4o-mini": False}
    [seeded] = await _versions(async_db, "openai:gpt-4o")
    assert seeded.input_price_per_million == Decimal("2.5")
    assert seeded.origin == SEED_ORIGIN
    assert await _versions(async_db, "openai:gpt-4o-mini") == []


async def test_client_args_are_encrypted_at_rest_and_read_back_whole(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An IAM secret in the extras is a credential; masking the response does not protect a database copy."""
    _discovery(monkeypatch)
    service = _service(async_db)
    await service.create_provider(
        HostedProviderCreateRequest(
            provider="bedrock", api_key=KEY, client_args={"region": "eu-west-1", "aws_secret_access_key": "shh"}
        )
    )

    [row] = (await async_db.execute(select(HostedProvider))).scalars().all()
    assert row.encrypted_client_args is not None
    assert "shh" not in row.encrypted_client_args
    assert "eu-west-1" not in row.encrypted_client_args
    resolved = await service.resolve("bedrock", organization_id=None)
    assert resolved is not None
    assert resolved.client_args == {"region": "eu-west-1", "aws_secret_access_key": "shh"}


async def test_with_default_pricing_off_nothing_is_seeded_and_models_arrive_switched_off(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rate copied from a dataset the operator switched off would be a rate they did not choose."""
    configure_default_pricing(False)
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    await _price(async_db, "openai:o3", "20", "80")
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o", "o3")

    assert await _offered(async_db, "openai") == {"gpt-4o": False, "o3": True}
    assert await _versions(async_db, "openai:gpt-4o") == []


async def test_a_provider_that_will_not_list_still_lands(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _discovery(monkeypatch, error="upstream said no")

    public = await _service(async_db).create_provider(HostedProviderCreateRequest(provider="openai", api_key=KEY))

    assert public.enabled is True
    assert await _offered(async_db, "openai") == {}


async def test_an_alias_lands_as_the_implementation_it_resolves_to(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _discovery(monkeypatch)

    public = await _service(async_db).create_provider(
        HostedProviderCreateRequest(provider="openai-compatible", api_key=KEY, api_base="http://vllm.local/v1")
    )

    assert public.provider == "openai"
    assert public.api_base == "http://vllm.local/v1"


async def test_a_provider_the_runtime_cannot_dispatch_to_is_refused(async_db: AsyncSession) -> None:
    with pytest.raises(HostedProviderUnknownProviderError):
        await _service(async_db).create_provider(HostedProviderCreateRequest(provider="not-a-provider", api_key=KEY))


async def test_a_second_provider_for_the_same_implementation_is_refused(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _discovery(monkeypatch)
    service = _service(async_db)
    await service.create_provider(HostedProviderCreateRequest(provider="openai", api_key=KEY))

    with pytest.raises(HostedProviderAlreadyExistsError):
        await service.create_provider(HostedProviderCreateRequest(provider="openai-compatible", api_key=KEY))


async def test_without_a_secret_key_nothing_is_stored(async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OTARI_SECRET_KEY")

    with pytest.raises(SecretBoxUnavailableTenancyError) as refused:
        await _service(async_db).create_provider(HostedProviderCreateRequest(provider="openai", api_key=KEY))

    assert "Fernet" not in refused.value.message
    assert (await async_db.execute(select(HostedProvider))).scalars().all() == []


async def test_a_toggle_sends_no_key_and_keeps_the_stored_one(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _discovery(monkeypatch)
    service = _service(async_db)
    await service.create_provider(HostedProviderCreateRequest(provider="openai", api_key=KEY))

    public = await service.update_provider("openai", HostedProviderUpdateRequest(enabled=False))

    assert public.enabled is False
    assert public.api_key_last4 == "1234"
    assert await service.resolve("openai", organization_id=None) is None


async def test_rotating_the_key_replaces_it(async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch) -> None:
    _discovery(monkeypatch)
    service = _service(async_db)
    await service.create_provider(HostedProviderCreateRequest(provider="openai", api_key=KEY))

    public = await service.update_provider("openai", HostedProviderUpdateRequest(api_key="sk-live-rotated-9876"))

    assert public.api_key_last4 == "9876"
    resolved = await service.resolve("openai", organization_id=None)
    assert resolved is not None
    assert resolved.api_key == "sk-live-rotated-9876"


async def test_repointing_the_base_at_another_origin_needs_the_key_again(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without this, an operator who cannot read the key could have it sent to an endpoint of their choosing.

    The origin is the scheme, host and port: plain HTTP on the same host, or another port, is another endpoint.
    """
    _discovery(monkeypatch)
    service = _service(async_db)
    await service.create_provider(HostedProviderCreateRequest(provider="openai", api_key=KEY, api_base="https://a/v1"))

    for elsewhere in ("https://other.example/v1", "http://a/v1", "https://a:9999/v1"):
        with pytest.raises(HostedProviderKeyRequiredError):
            await service.update_provider("openai", HostedProviderUpdateRequest(api_base=elsewhere))
    # The same origin on another path, a cleared base, and a move that brings the key are all fine.
    assert (await service.update_provider("openai", HostedProviderUpdateRequest(api_base="https://a/v2"))).api_base
    assert (await service.update_provider("openai", HostedProviderUpdateRequest(api_base="  "))).api_base is None
    moved = await service.update_provider(
        "openai", HostedProviderUpdateRequest(api_base="https://b/v1", api_key="sk-live-moved-4321")
    )
    assert (moved.api_base, moved.api_key_last4) == ("https://b/v1", "4321")


def _stored_extras() -> dict[str, object]:
    # An extra that holds a credential, beside one that names no destination.
    return {
        "default_headers": {"Authorization": "Bearer " + "Ab12" * 8, "X-Tenant": "tenant-a"},
        "region": "eu-west-1",
    }


async def _hosted_with_extras(async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch) -> HostedProviderService:
    _discovery(monkeypatch)
    service = _service(async_db)
    await service.create_provider(
        HostedProviderCreateRequest(
            provider="openai", api_key=KEY, api_base="https://a/v1", client_args=_stored_extras()
        )
    )
    return service


# The stored extras with the one entry that holds no secret changed, beside the credential untouched.
def _stored_extras_with_region(region: str) -> dict[str, object]:
    return {**_stored_extras(), "region": region}


async def _stored_row(async_db: AsyncSession) -> HostedProvider:
    [row] = (await async_db.execute(select(HostedProvider).where(col(HostedProvider.name) == "openai"))).scalars().all()
    return row


async def test_moving_the_base_with_a_new_key_is_refused_while_secret_extras_would_follow(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The extras hold a credential for the stored endpoint, as the stored key does."""
    service = await _hosted_with_extras(async_db, monkeypatch)
    before = (await _stored_row(async_db)).encrypted_client_args

    # Typing a new key changes nothing about where the stored extras may go: left out, and sent
    # back with the masked entry still masked, both keep them where they are.
    for move in (
        HostedProviderUpdateRequest(api_base="https://other.example/v1", api_key="sk-live-moved-4321"),
        HostedProviderUpdateRequest(
            api_base="https://other.example/v1",
            api_key="sk-live-moved-4321",
            client_args={**_stored_extras(), "default_headers": {"Authorization": REDACTED_VALUE}},
        ),
    ):
        with pytest.raises(HostedProviderClientArgsRequiredError):
            await service.update_provider("openai", move)
        row = await _stored_row(async_db)
        assert (row.api_base, row.encrypted_client_args) == ("https://a/v1", before)

    # Only what the request typed itself may follow.
    typed = {"default_headers": {"Authorization": "Bearer " + "Zx98" * 8}}
    moved = await service.update_provider(
        "openai",
        HostedProviderUpdateRequest(
            api_base="https://other.example/v1", api_key="sk-live-moved-4321", client_args=typed
        ),
    )
    assert moved.api_base == "https://other.example/v1"
    resolved = await service.resolve("openai", organization_id=None)
    assert resolved is not None and resolved.client_args == typed

    cleared = await service.update_provider("openai", HostedProviderUpdateRequest(client_args={}))
    assert cleared.client_args == {}


async def test_clearing_the_base_url_keeps_secret_extras(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The provider's own endpoint is not one the caller chose, as the key rule already allows."""
    service = await _hosted_with_extras(async_db, monkeypatch)

    assert (await service.update_provider("openai", HostedProviderUpdateRequest(api_base=""))).api_base is None
    resolved = await service.resolve("openai", organization_id=None)
    assert resolved is not None and resolved.client_args == _stored_extras()


async def test_a_move_is_refused_while_stored_extras_cannot_be_read(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What they hold is unknown, so they are treated as holding a secret."""
    _discovery(monkeypatch)
    service = _service(async_db)
    await service.create_provider(HostedProviderCreateRequest(provider="openai", api_key=KEY, api_base="https://a/v1"))
    await service.add_region("openai", HostedProviderRegionCreateRequest(slug="eu", label="EU", primary_slug="de"))
    move = HostedProviderUpdateRequest(api_base="https://other.example/v1", api_key="sk-live-moved-4321")
    region_move = HostedProviderRegionUpdateRequest(api_base="https://other.example/v1", api_key="sk-live-moved-4321")

    await async_db.execute(update(HostedProviderRegion).values(encrypted_client_args="not-a-sealed-box"))
    await async_db.commit()
    with pytest.raises(HostedProviderFollowingRegionClientArgsError):
        await service.update_provider("openai", move)
    with pytest.raises(HostedProviderClientArgsUnreadableError):
        await service.update_region("openai", "eu", region_move)

    await async_db.execute(update(HostedProviderRegion).values(encrypted_client_args=None))
    await async_db.execute(update(HostedProvider).values(encrypted_client_args="not-a-sealed-box"))
    await async_db.commit()
    with pytest.raises(HostedProviderClientArgsUnreadableError):
        await service.update_provider("openai", move)

    typed = move.model_copy(update={"client_args": {}})
    assert (await service.update_provider("openai", typed)).api_base == "https://other.example/v1"


async def test_extras_that_hold_no_secret_follow_the_origin(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _discovery(monkeypatch)
    service = _service(async_db)
    await service.create_provider(
        HostedProviderCreateRequest(
            provider="openai", api_key=KEY, api_base="https://a/v1", client_args={"region": "eu"}
        )
    )
    not_sent = await service.update_provider(
        "openai", HostedProviderUpdateRequest(api_base="https://b/v1", api_key="sk-live-follows-1111")
    )
    assert not_sent.api_base == "https://b/v1"
    followed = await service.update_provider(
        "openai",
        HostedProviderUpdateRequest(
            api_base="https://c/v1",
            api_key="sk-live-follows-1111",
            client_args=_stored_extras_with_region("us"),
        ),
    )
    assert followed.api_base == "https://c/v1"
    resolved = await service.resolve("openai", organization_id=None)
    assert resolved is not None and resolved.client_args == _stored_extras_with_region("us")


async def test_a_region_move_with_a_new_key_is_refused_while_secret_extras_would_follow(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A region's extras hold a credential for its endpoint, as its key does."""
    service = await _hosted_with_extras(async_db, monkeypatch)
    await service.add_region("openai", HostedProviderRegionCreateRequest(slug="eu", label="EU", primary_slug="de"))
    await service.update_region(
        "openai", "eu", HostedProviderRegionUpdateRequest(api_base="https://a/v1", client_args=_stored_extras())
    )

    for move in (
        HostedProviderRegionUpdateRequest(api_base="https://other.example/v1", api_key="sk-live-moved-4321"),
        HostedProviderRegionUpdateRequest(
            api_base="https://other.example/v1",
            api_key="sk-live-moved-4321",
            client_args={**_stored_extras(), "default_headers": {"Authorization": REDACTED_VALUE}},
        ),
    ):
        with pytest.raises(HostedProviderRegionClientArgsRequiredError):
            await service.update_region("openai", "eu", move)

    typed = {"default_headers": {"Authorization": "Bearer " + "Zx98" * 8}}
    moved = await service.update_region(
        "openai",
        "eu",
        HostedProviderRegionUpdateRequest(
            api_base="https://other.example/v1", api_key="sk-live-moved-4321", client_args=typed
        ),
    )
    [eu] = [region for region in moved.regions if region.slug == "eu"]
    assert eu.api_base == "https://other.example/v1"
    assert eu.client_args == {"default_headers": {"Authorization": REDACTED_VALUE}}


async def test_a_region_that_follows_the_provider_keeps_its_secret_extras_from_a_new_origin(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _discovery(monkeypatch)
    service = _service(async_db)
    await service.create_provider(HostedProviderCreateRequest(provider="openai", api_key=KEY, api_base="https://a/v1"))
    await service.add_region(
        "openai",
        HostedProviderRegionCreateRequest(slug="eu", label="EU", primary_slug="de", client_args=_stored_extras()),
    )
    move = HostedProviderUpdateRequest(api_base="https://other.example/v1", api_key="sk-live-moved-4321")
    with pytest.raises(HostedProviderFollowingRegionClientArgsError):
        await service.update_provider("openai", move)

    await service.update_region("openai", "eu", HostedProviderRegionUpdateRequest(client_args={"region": "eu"}))
    assert (await service.update_provider("openai", move)).api_base == "https://other.example/v1"


async def test_region_extras_that_hold_no_secret_follow_its_origin(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = await _hosted_with_extras(async_db, monkeypatch)
    await service.add_region(
        "openai",
        HostedProviderRegionCreateRequest(slug="eu", label="EU", primary_slug="de", client_args={"region": "eu"}),
    )
    moved = await service.update_region(
        "openai",
        "eu",
        HostedProviderRegionUpdateRequest(api_base="https://other.example/v1", api_key="sk-live-moved-4321"),
    )
    [eu] = [region for region in moved.regions if region.slug == "eu"]
    assert (eu.api_base, eu.client_args) == ("https://other.example/v1", {"region": "eu"})


async def test_a_connection_test_to_another_origin_sends_none_of_the_stored_extras(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _discovery(monkeypatch)
    service = _service(async_db)
    # The only extra holds a credential, so there is nothing of it that may follow the origin.
    stored = {"default_headers": {"Authorization": "Bearer " + "Ab12" * 8}}
    await service.create_provider(
        HostedProviderCreateRequest(provider="openai", api_key=KEY, api_base="https://a/v1", client_args=stored)
    )

    await service.test_credentials(
        HostedProviderTestRequest(
            provider="openai", name="openai", api_base="https://other.example/v1", api_key="sk-live-typed-5678"
        )
    )
    assert calls[-1]["api_base"] == "https://other.example/v1"
    assert calls[-1]["client_args"] is None

    with pytest.raises(HostedProviderClientArgsRequiredError):
        await service.test_credentials(
            HostedProviderTestRequest(
                provider="openai",
                name="openai",
                api_base="https://other.example/v1",
                api_key="sk-live-typed-5678",
                client_args={"default_headers": {"Authorization": REDACTED_VALUE}},
            )
        )

    typed = {"default_headers": {"Authorization": "Bearer " + "Zx98" * 8}}
    await service.test_credentials(
        HostedProviderTestRequest(
            provider="openai",
            name="openai",
            api_base="https://other.example/v1",
            api_key="sk-live-typed-5678",
            client_args=typed,
        )
    )
    assert calls[-1]["client_args"] == typed

    # Extras that hold no secret follow, as they do when the provider is moved.
    await service.create_provider(
        HostedProviderCreateRequest(
            provider="openai", name="plain", api_key=KEY, api_base="https://a/v1", client_args={"region": "eu"}
        )
    )
    await service.test_credentials(
        HostedProviderTestRequest(
            provider="openai", name="plain", api_base="https://other.example/v1", api_key="sk-live-typed-5678"
        )
    )
    assert calls[-1]["client_args"] == {"region": "eu"}

    # The stored endpoint still gets the stored extras.
    await service.test_credentials(HostedProviderTestRequest(provider="openai", name="openai"))
    assert calls[-1]["client_args"] == stored


async def test_a_connection_test_to_another_origin_sends_only_the_stored_extras_without_a_secret(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _discovery(monkeypatch)
    service = _service(async_db)
    await service.create_provider(
        HostedProviderCreateRequest(
            provider="openai", api_key=KEY, api_base="https://a/v1", client_args=_stored_extras()
        )
    )
    calls.clear()

    await service.test_credentials(
        HostedProviderTestRequest(
            provider="openai", name="openai", api_base="https://other.example/v1", api_key="sk-live-typed-5678"
        )
    )
    assert calls[-1]["api_base"] == "https://other.example/v1"
    assert calls[-1]["client_args"] == {"region": "eu-west-1"}


@pytest.mark.parametrize(
    "api_base",
    ["https://a:99999/v1", "https://a:not-a-port/v1", "https://a:/v1", "https://[2001:db8::1]:/v1"],
)
async def test_a_base_whose_port_will_not_parse_is_refused(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch, api_base: str
) -> None:
    """The port is parsed lazily, so reading it is what a typo trips, and every write taking one refuses it."""
    _discovery(monkeypatch)
    service = _service(async_db)
    with pytest.raises(HostedProviderUnsafeApiBaseError):
        await service.create_provider(HostedProviderCreateRequest(provider="openai", api_key=KEY, api_base=api_base))

    await service.create_provider(HostedProviderCreateRequest(provider="openai", api_key=KEY, api_base="https://a/v1"))
    assert (await service.update_provider("openai", HostedProviderUpdateRequest(api_base="https://a/v2"))).api_base
    with pytest.raises(HostedProviderUnsafeApiBaseError):
        await service.update_provider("openai", HostedProviderUpdateRequest(api_base=api_base))

    # A region is held to the same gate, so the typo is refused before it is stored there too.
    await service.add_region("openai", HostedProviderRegionCreateRequest(slug="eu", label="EU", primary_slug="de"))
    with pytest.raises(HostedProviderUnsafeApiBaseError):
        await service.add_region("openai", HostedProviderRegionCreateRequest(slug="us", label="US", api_base=api_base))
    with pytest.raises(HostedProviderUnsafeApiBaseError):
        await service.update_region("openai", "eu", HostedProviderRegionUpdateRequest(api_base=api_base))
    assert await service.update_region(
        "openai", "eu", HostedProviderRegionUpdateRequest(api_base="https://b/v1", api_key=KEY)
    )


async def test_a_stored_base_the_api_cannot_read_is_kept_when_a_write_does_not_touch_it(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An address urlsplit cannot read is stored and shown as None, so a toggle or a move off it must still land."""
    _discovery(monkeypatch)
    service = _service(async_db)
    unreadable = "https://proxy-user:proxy-pass@[proxy.example.com/v1?token=t0ken"
    created = await service.create_provider(
        HostedProviderCreateRequest(provider="openai", api_key=KEY, api_base=unreadable)
    )
    assert created.api_base is None

    toggled = await service.update_provider("openai", HostedProviderUpdateRequest(enabled=False))
    assert (toggled.api_base, toggled.enabled) == (None, False)
    moved = await service.update_provider(
        "openai",
        HostedProviderUpdateRequest(
            api_base="https://a/v1", api_key="sk-live-moved-4321", client_args={"region": "eu"}
        ),
    )
    assert moved.api_base == "https://a/v1"


async def test_echoing_the_mask_back_keeps_the_stored_secret_and_null_clears_it(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _discovery(monkeypatch)
    service = _service(async_db)
    await service.create_provider(
        HostedProviderCreateRequest(
            provider="bedrock", api_key=KEY, client_args={"region": "eu-west-1", "aws_secret_access_key": "shh"}
        )
    )

    echoed = await service.update_provider(
        "bedrock",
        HostedProviderUpdateRequest(client_args={"region": "eu-west-2", "aws_secret_access_key": REDACTED_VALUE}),
    )
    resolved = await service.resolve("bedrock", organization_id=None)
    assert resolved is not None
    assert resolved.client_args == {"region": "eu-west-2", "aws_secret_access_key": "shh"}
    assert echoed.client_args == {"region": "eu-west-2", "aws_secret_access_key": REDACTED_VALUE}

    cleared = await service.update_provider("bedrock", HostedProviderUpdateRequest(client_args=None))
    assert cleared.client_args is None


async def test_a_mask_with_nothing_readable_behind_it_is_refused_rather_than_stored(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a key rotation the stored extras will not decrypt, and the form still echoes the mask."""
    _discovery(monkeypatch)
    service = _service(async_db)
    await service.create_provider(
        HostedProviderCreateRequest(provider="bedrock", api_key=KEY, client_args={"aws_secret_access_key": "shh"})
    )
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())

    with pytest.raises(HostedProviderClientArgsUnreadableError):
        await service.update_provider(
            "bedrock",
            HostedProviderUpdateRequest(
                api_key="sk-live-new-0001", client_args={"aws_secret_access_key": REDACTED_VALUE}
            ),
        )
    # Entered in full, the same request lands.
    full = await service.update_provider(
        "bedrock", HostedProviderUpdateRequest(api_key="sk-live-new-0001", client_args={"aws_secret_access_key": "new"})
    )
    assert full.client_args == {"aws_secret_access_key": REDACTED_VALUE}
    resolved = await service.resolve("bedrock", organization_id=None)
    assert resolved is not None
    assert resolved.client_args == {"aws_secret_access_key": "new"}


async def test_an_unknown_provider_is_not_found_on_every_path(async_db: AsyncSession) -> None:
    service = _service(async_db)

    with pytest.raises(HostedProviderNotFoundError):
        await service.update_provider("openai", HostedProviderUpdateRequest(enabled=False))
    with pytest.raises(HostedProviderNotFoundError):
        await service.delete_provider("openai")
    with pytest.raises(HostedProviderNotFoundError):
        await service.list_models("openai")


async def test_removing_a_provider_takes_its_roster_and_leaves_its_rates(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _discovery(monkeypatch, "gpt-4o")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    service = _service(async_db)
    await service.create_provider(HostedProviderCreateRequest(provider="openai", api_key=KEY))

    await service.delete_provider("openai")

    assert (await service.list_providers()).count == 0
    assert await _offered(async_db, "openai") == {}
    assert len(await _versions(async_db, "openai:gpt-4o")) == 1
    assert await service.resolve("openai", organization_id=None) is None


async def test_a_provider_added_again_keeps_following_the_dataset(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Provenance lives on the price version, so removing and re-adding loses nothing."""
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")
    await service.delete_provider("openai")
    await _provider(service, monkeypatch, "gpt-4o")

    _defaults(monkeypatch, {"gpt-4o": ("2", "8")})
    outcome = await service.refresh_models("openai")

    assert outcome.repriced == ["gpt-4o"]
    assert (await _versions(async_db, "openai:gpt-4o"))[-1].input_price_per_million == Decimal("2")


# --------------------------------------------------------------------------- #
# Offered models and their prices
# --------------------------------------------------------------------------- #


async def test_the_model_list_carries_each_models_current_price(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    await _price(async_db, "openai:o3", "20", "80")
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o", "o3", "unpriced")

    listed = await service.list_models("openai")

    by_model = {model.model: model for model in listed.data}
    assert listed.count == 3
    assert (by_model["gpt-4o"].price_source, by_model["gpt-4o"].input_price_per_million) == ("defaults", 2.5)
    assert (by_model["o3"].price_source, by_model["o3"].input_price_per_million) == ("deployment", 20.0)
    assert by_model["unpriced"].price_source is None
    assert by_model["unpriced"].enabled is False


async def test_each_offered_model_names_its_kind_and_the_list_shows_one_kind(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dev = parse_catalog_v2({"openai": {"models": {"gpt-4o": {"type": "chat"}, "dall-e-3": {"type": "image"}}}})
    monkeypatch.setattr(
        "gateway.services.providers._hosted_provider_service.cached_models_dev_catalog", lambda: models_dev
    )
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o", "dall-e-3", "mystery")

    listed = await service.list_models("openai")
    assert {model.model: model.type for model in listed.data} == {
        "dall-e-3": "image",
        "gpt-4o": "chat",
        "mystery": None,
    }
    assert listed.type_counts == {"image": 1, "chat": 1, "unknown": 1}

    chat = await service.list_models("openai", model_type="chat")
    assert ([model.model for model in chat.data], chat.count) == (["gpt-4o"], 1)
    assert chat.type_counts == listed.type_counts

    searched = await service.list_models("openai", search="DALL")
    assert ([model.model for model in searched.data], searched.count) == (["dall-e-3"], 1)
    assert searched.type_counts == {"image": 1}

    served = await service.list_models("openai", enabled=True)
    withheld = await service.list_models("openai", enabled=False)
    assert [model.model for model in served.data] == [model.model for model in listed.data if model.enabled]
    assert [model.model for model in withheld.data] == [model.model for model in listed.data if not model.enabled]
    assert withheld.count == len(withheld.data) > 0


async def test_adding_a_model_prices_it_at_what_was_asked(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(async_db)
    await _provider(service, monkeypatch)

    public = await service.add_model(
        "openai",
        HostedModelCreateRequest(
            model=" gpt-5 ", input_price_per_million=3, output_price_per_million=12, cache_read_price_per_million=0.3
        ),
    )

    assert public.model == "gpt-5"
    assert (public.price_source, public.input_price_per_million, public.cache_read_price_per_million) == (
        "deployment",
        3.0,
        0.3,
    )
    assert public.enabled is True
    [version] = await _versions(async_db, "openai:gpt-5")
    assert version.origin == API_ORIGIN


async def test_a_model_can_be_priced_per_request(async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stored per million requests, and a reprice that names no unit keeps the stored one rather than tokens."""
    service = _service(async_db)
    await _provider(service, monkeypatch)

    added = await service.add_model(
        "openai",
        HostedModelCreateRequest(
            model="rerank", input_price_per_million=2000, output_price_per_million=0, unit="request"
        ),
    )
    repriced = await service.update_model(
        "openai", added.id, HostedModelUpdateRequest(input_price_per_million=3000, output_price_per_million=0)
    )

    assert (added.unit, added.input_price_per_million) == ("request", 2000.0)
    assert (repriced.unit, repriced.input_price_per_million) == ("request", 3000.0)
    assert {version.unit for version in await _versions(async_db, "openai:rerank")} == {"request"}


async def test_an_offer_without_a_price_seeds_the_default(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {"gpt-5": ("3", "12")})
    service = _service(async_db)
    await _provider(service, monkeypatch)

    public = await service.add_model("openai", HostedModelCreateRequest(model="gpt-5"))

    assert (public.price_source, public.input_price_per_million, public.enabled) == ("defaults", 3.0, True)
    assert len(await _versions(async_db, "openai:gpt-5")) == 1


async def test_a_model_nothing_prices_arrives_disabled(async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch) -> None:
    _defaults(monkeypatch, {})
    service = _service(async_db)
    await _provider(service, monkeypatch)

    public = await service.add_model("openai", HostedModelCreateRequest(model="brand-new"))

    assert public.enabled is False
    assert public.price_source is None
    assert await _versions(async_db, "openai:brand-new") == []


async def test_a_model_offered_twice_is_refused_and_a_blank_name_too(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")

    with pytest.raises(HostedModelAlreadyOfferedError):
        await service.add_model("openai", HostedModelCreateRequest(model="gpt-4o"))
    with pytest.raises(HostedModelNameRequiredError):
        await service.add_model("openai", HostedModelCreateRequest(model="   "))


async def test_a_toggle_travels_alone_and_repricing_makes_the_rate_the_operators(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")
    [model] = (await service.list_models("openai")).data

    toggled = await service.update_model("openai", model.id, HostedModelUpdateRequest(enabled=False))
    assert toggled.enabled is False
    assert toggled.price_source == "defaults"

    repriced = await service.update_model(
        "openai", model.id, HostedModelUpdateRequest(input_price_per_million=5, output_price_per_million=20)
    )
    assert (repriced.price_source, repriced.input_price_per_million) == ("deployment", 5.0)
    assert repriced.enabled is False
    assert [version.origin for version in await _versions(async_db, "openai:gpt-4o")] == [SEED_ORIGIN, API_ORIGIN]


async def test_repricing_keeps_the_cache_rates_it_does_not_name(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reprice that sends input and output only carries the stored cache rates onto the new version."""
    service = _service(async_db)
    await _provider(service, monkeypatch)
    added = await service.add_model(
        "openai",
        HostedModelCreateRequest(
            model="gpt-5",
            input_price_per_million=3,
            output_price_per_million=12,
            cache_read_price_per_million=0.3,
            cache_write_price_per_million=3.75,
        ),
    )

    repriced = await service.update_model(
        "openai", added.id, HostedModelUpdateRequest(input_price_per_million=4, output_price_per_million=16)
    )

    assert (repriced.cache_read_price_per_million, repriced.cache_write_price_per_million) == (0.3, 3.75)
    first, second = await _versions(async_db, "openai:gpt-5")
    assert (first.input_price_per_million, second.input_price_per_million) == (Decimal("3"), Decimal("4"))
    assert (second.cache_read_price_per_million, second.cache_write_price_per_million) == (
        Decimal("0.3"),
        Decimal("3.75"),
    )


async def test_new_base_rates_drop_a_seeds_tiers_and_carry_an_operators(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tier's rates are absolute, so they stay with the base rates they were written beside."""
    tier = {"min_input_tokens": 200_000, "input_price_per_million": 5.0, "output_price_per_million": 15.0}

    def _tiered(
        provider: str | None, model: str, as_of: object, *, implementation: str | None = None
    ) -> ModelPricing | None:
        return ModelPricing(
            model_key=f"{provider}:{model}",
            input_price_per_million=Decimal("2.5"),
            output_price_per_million=Decimal("10"),
            pricing_tiers=[tier],
            unit="token",
        )

    monkeypatch.setattr(DATASET, _tiered)
    service = _service(async_db)
    await _provider(service, monkeypatch, "gemini-pro")
    [model] = (await service.list_models("openai")).data
    [seed] = await _versions(async_db, "openai:gemini-pro")
    assert (seed.origin, seed.pricing_tiers) == (SEED_ORIGIN, [tier])

    await service.update_model(
        "openai", model.id, HostedModelUpdateRequest(input_price_per_million=3, output_price_per_million=12)
    )
    _, repriced = await _versions(async_db, "openai:gemini-pro")
    assert (repriced.origin, repriced.pricing_tiers) == (API_ORIGIN, [])

    repriced.pricing_tiers = [tier]
    await async_db.commit()
    await service.update_model(
        "openai", model.id, HostedModelUpdateRequest(input_price_per_million=4, output_price_per_million=16)
    )
    *_, latest = await _versions(async_db, "openai:gemini-pro")
    assert (latest.input_price_per_million, latest.pricing_tiers) == (Decimal("4"), [tier])


async def test_a_model_under_another_provider_is_not_found(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")
    _discovery(monkeypatch, "claude")
    await service.create_provider(HostedProviderCreateRequest(provider="anthropic", api_key=KEY))
    [model] = (await service.list_models("openai")).data

    with pytest.raises(HostedModelNotFoundError):
        await service.update_model("anthropic", model.id, HostedModelUpdateRequest(enabled=False))
    with pytest.raises(HostedModelNotFoundError):
        await service.remove_model("openai", uuid.uuid4())


async def test_removing_a_model_keeps_its_pricing_history(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")
    [model] = (await service.list_models("openai")).data

    await service.remove_model("openai", model.id)

    assert await _offered(async_db, "openai") == {}
    assert len(await _versions(async_db, "openai:gpt-4o")) == 1


async def test_a_refresh_dialed_on_the_old_connection_repoints_nothing(
    async_db: AsyncSession, postgres_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {"gpt-5": ("3", "12")})
    service = _service(async_db)
    _discovery(monkeypatch)
    await service.create_provider(HostedProviderCreateRequest(provider="openai", api_key=KEY, api_base="https://a/v1"))

    async def _repoint_then_answer(impl_name: str, **kwargs: object) -> ProviderDiscovery:
        await _elsewhere(postgres_url, _repoint)
        return ProviderDiscovery(
            provider=impl_name, models=[Model(id="gpt-5", object="model", created=0, owned_by=impl_name)]
        )

    monkeypatch.setattr(DIAL, _repoint_then_answer)

    outcome = await service.refresh_models("openai")

    assert outcome.added == []
    assert outcome.error is not None and "connection changed" in outcome.error
    assert await _offered(async_db, "openai") == {}
    assert await _versions(async_db, "openai:gpt-5") == []


async def _beside[T](change: Callable[[], Awaitable[T]], running: list[asyncio.Task[T]]) -> None:
    """Start ``change`` and leave it time to finish, or to reach the lock that holds it."""
    running.append(asyncio.ensure_future(change()))
    await asyncio.wait(running, timeout=1)


async def test_a_delete_waits_for_the_refresh_it_meets(
    async_db: AsyncSession, postgres_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")
    record_listing = service.offers.record_listing
    deleting: list[asyncio.Task[None]] = []

    async def _delete(other: HostedProviderService) -> None:
        await other.delete_provider("openai")

    async def _delete_beside_then_record(*args: Any, **kwargs: Any) -> Any:
        await _beside(lambda: _elsewhere(postgres_url, _delete), deleting)
        return await record_listing(*args, **kwargs)

    monkeypatch.setattr(service.offers, "record_listing", _delete_beside_then_record)

    outcome = await service.refresh_models("openai")
    await asyncio.gather(*deleting)

    assert outcome.error is None
    assert await _offered(async_db, "openai") == {}
    assert not (await service.list_providers()).data


async def test_a_refresh_waits_for_a_model_being_added(
    async_db: AsyncSession, postgres_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10"), "gpt-5": ("3", "12")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")
    _discovery(monkeypatch, "gpt-4o", "gpt-5")
    offer = service.offers.offer
    refreshing: list[asyncio.Task[None]] = []
    added: list[list[str]] = []

    async def _refresh(other: HostedProviderService) -> None:
        added.append((await other.refresh_models("openai")).added)

    async def _offer_then_refresh_beside(*args: Any, **kwargs: Any) -> Any:
        offered = await offer(*args, **kwargs)
        await _beside(lambda: _elsewhere(postgres_url, _refresh), refreshing)
        return offered

    monkeypatch.setattr(service.offers, "offer", _offer_then_refresh_beside)

    await service.add_model("openai", HostedModelCreateRequest(model="gpt-5"))
    await asyncio.gather(*refreshing)

    assert added == [[]]
    assert await _offered(async_db, "openai") == {"gpt-4o": True, "gpt-5": True}


async def test_a_refresh_waits_for_the_sweep_offering_the_same_model(
    async_db: AsyncSession, postgres_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10"), "gpt-5": ("3", "12")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")
    _discovery(monkeypatch, "gpt-4o", "gpt-5")
    record_listing = service.offers.record_listing
    refreshing: list[asyncio.Task[None]] = []
    added: list[list[str]] = []

    async def _refresh(other: HostedProviderService) -> None:
        added.append((await other.refresh_models("openai")).added)

    async def _refresh_beside_then_record(*args: Any, **kwargs: Any) -> Any:
        await _beside(lambda: _elsewhere(postgres_url, _refresh), refreshing)
        return await record_listing(*args, **kwargs)

    monkeypatch.setattr(service.offers, "record_listing", _refresh_beside_then_record)

    applied = await service.refresh_catalog(apply=True)
    await asyncio.gather(*refreshing)

    assert applied.providers[0].added == ["gpt-5"]
    assert added == [[]]
    assert await _offered(async_db, "openai") == {"gpt-4o": True, "gpt-5": True}


async def test_a_rotation_writes_providers_in_the_order_the_sweep_locks_them(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = [uuid.UUID(int=number) for number in (3, 1, 2)]
    sealed = encrypt_secret(KEY)
    for row_id in ids:
        async_db.add(HostedProvider(id=row_id, name=f"p{row_id.int}", provider="openai", encrypted_api_key=sealed))
        await async_db.flush()
    await async_db.commit()
    service = _service(async_db)
    swap = service.providers.swap_ciphertexts
    written: list[uuid.UUID] = []

    async def _record(row_id: uuid.UUID, **kwargs: Any) -> bool:
        written.append(row_id)
        return await swap(row_id, **kwargs)

    monkeypatch.setattr(service.providers, "swap_ciphertexts", _record)

    await service.reencrypt()

    assert written == sorted(ids)


async def test_a_stored_provider_deleted_before_its_lock_leaves_the_configured_one(
    async_db: AsyncSession, postgres_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")
    service.sources.config = GatewayConfig(hosted_providers={"openai": {"api_key": KEY}})
    lock = service.sources.providers.lock

    async def _delete(other: HostedProviderService) -> None:
        await other.delete_provider("openai")

    async def _delete_then_lock(row_id: uuid.UUID) -> bool:
        await _elsewhere(postgres_url, _delete)
        return await lock(row_id)

    monkeypatch.setattr(service.sources.providers, "lock", _delete_then_lock)

    async with service.uow:
        source = await service.sources.reread("openai")

    assert source is not None
    assert source.row is None


async def test_a_refresh_applies_when_another_request_only_moved_its_data_location(
    async_db: AsyncSession, postgres_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Where the upstream keeps data is no part of which upstream answered."""
    _defaults(monkeypatch, {"gpt-5": ("3", "12")})
    service = _service(async_db)
    _discovery(monkeypatch)
    await service.create_provider(HostedProviderCreateRequest(provider="openai", api_key=KEY))

    async def _move_then_answer(impl_name: str, **kwargs: object) -> ProviderDiscovery:
        await _elsewhere(postgres_url, _move_data_location)
        return ProviderDiscovery(
            provider=impl_name, models=[Model(id="gpt-5", object="model", created=0, owned_by=impl_name)]
        )

    monkeypatch.setattr(DIAL, _move_then_answer)

    outcome = await service.refresh_models("openai")

    assert outcome.error is None
    assert outcome.added == ["gpt-5"]
    assert await _offered(async_db, "openai") == {"gpt-5": True}


async def test_a_refresh_leaves_out_a_model_another_request_offered_during_its_dial(
    async_db: AsyncSession, postgres_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {"gpt-4o-mini": ("1", "2"), "gpt-5": ("3", "12")})
    service = _service(async_db)
    _discovery(monkeypatch)
    await service.create_provider(HostedProviderCreateRequest(provider="openai", api_key=KEY))

    async def _add_then_answer(impl_name: str, **kwargs: object) -> ProviderDiscovery:
        await _elsewhere(postgres_url, _add_one_model)
        return ProviderDiscovery(
            provider=impl_name,
            models=[
                Model(id="gpt-4o-mini", object="model", created=0, owned_by=impl_name),
                Model(id="gpt-5", object="model", created=0, owned_by=impl_name),
            ],
        )

    monkeypatch.setattr(DIAL, _add_then_answer)

    outcome = await service.refresh_models("openai")

    assert outcome.error is None
    assert outcome.added == ["gpt-5"]
    assert outcome.count == 2
    assert await _offered(async_db, "openai") == {"gpt-4o-mini": True, "gpt-5": True}


async def test_refresh_offers_only_what_is_new_and_moves_a_seeded_price(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10"), "gpt-5": ("3", "12")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")

    _defaults(monkeypatch, {"gpt-4o": ("2", "8"), "gpt-5": ("3", "12")})
    _discovery(monkeypatch, "gpt-4o", "gpt-5")
    outcome = await service.refresh_models("openai")

    assert outcome.added == ["gpt-5"]
    assert outcome.repriced == ["gpt-4o"]
    assert outcome.count == 2
    assert [version.input_price_per_million for version in await _versions(async_db, "openai:gpt-4o")] == [
        Decimal("2.5"),
        Decimal("2"),
    ]


async def test_refresh_leaves_a_price_an_operator_chose(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")
    [model] = (await service.list_models("openai")).data
    await service.update_model(
        "openai", model.id, HostedModelUpdateRequest(input_price_per_million=5, output_price_per_million=20)
    )

    _defaults(monkeypatch, {"gpt-4o": ("2", "8")})
    outcome = await service.refresh_models("openai")

    assert outcome.repriced == []
    assert (await _versions(async_db, "openai:gpt-4o"))[-1].input_price_per_million == Decimal("5")


async def test_refresh_leaves_an_operator_s_rate_alone_though_it_now_agrees_with_the_default(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The origin decides on a write path, as before: equal rates do not take a chosen price away."""
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")
    [model] = (await service.list_models("openai")).data
    await service.update_model(
        "openai", model.id, HostedModelUpdateRequest(input_price_per_million=2.5, output_price_per_million=10)
    )

    outcome = await service.refresh_models("openai")

    assert outcome.repriced == []
    assert [version.origin for version in await _versions(async_db, "openai:gpt-4o")] == [SEED_ORIGIN, API_ORIGIN]


async def test_refresh_moves_a_seeded_rate_whose_only_changed_price_is_in_the_block(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A search rate sits in the block alone, so the columns alone would call two prices one."""
    _defaults_carrying_a_search_price(monkeypatch, 10)
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")
    _defaults_carrying_a_search_price(monkeypatch, 20)

    outcome = await service.refresh_models("openai")

    assert outcome.repriced == ["gpt-4o"]
    latest = (await _versions(async_db, "openai:gpt-4o"))[-1]
    assert latest.rates["web_search"]["price"] == Decimal(20)


async def test_refresh_prices_a_model_whose_rates_were_deleted_or_switches_it_off(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The offer rule holds after the fact: an unpriced model is not served."""
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10"), "o3": ("20", "80")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o", "o3")
    await async_db.execute(delete(ModelPricing).where(ModelPricing.model_key.in_(["openai:gpt-4o", "openai:o3"])))
    await async_db.commit()

    _defaults(monkeypatch, {"gpt-4o": ("2", "8")})
    outcome = await service.refresh_models("openai")

    assert outcome.repriced == ["gpt-4o"]
    assert await _offered(async_db, "openai") == {"gpt-4o": True, "o3": False}
    [reseeded] = await _versions(async_db, "openai:gpt-4o")
    assert (reseeded.origin, reseeded.input_price_per_million) == (SEED_ORIGIN, Decimal("2"))


async def test_a_model_the_operator_switched_off_stays_off_when_a_refresh_prices_it_again(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")
    [model] = (await service.list_models("openai")).data
    await service.update_model("openai", model.id, HostedModelUpdateRequest(enabled=False))
    await async_db.execute(delete(ModelPricing).where(ModelPricing.model_key == "openai:gpt-4o"))
    await async_db.commit()

    _defaults(monkeypatch, {})
    await service.refresh_models("openai")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    outcome = await service.refresh_models("openai")

    assert outcome.repriced == ["gpt-4o"]
    assert await _reasons(async_db, "openai") == {"gpt-4o": "operator"}
    assert await service.resolve("openai", "gpt-4o", organization_id=None) is None


async def test_a_model_offered_before_the_dataset_priced_it_is_served_once_a_refresh_prices_it(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o", "gpt-5-1017")
    assert await _reasons(async_db, "openai") == {"gpt-4o": None, "gpt-5-1017": "unpriced"}
    assert await service.resolve("openai", "gpt-5-1017", organization_id=None) is None

    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10"), "gpt-5-1017": ("3", "12")})
    outcome = await service.refresh_models("openai")

    assert outcome.repriced == ["gpt-5-1017"]
    assert await _offered(async_db, "openai") == {"gpt-4o": True, "gpt-5-1017": True}
    assert await _reasons(async_db, "openai") == {"gpt-4o": None, "gpt-5-1017": None}
    assert await service.resolve("openai", "gpt-5-1017", organization_id=None) is not None


async def test_a_model_that_loses_its_rates_comes_back_once_a_refresh_prices_it(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")
    await async_db.execute(delete(ModelPricing).where(ModelPricing.model_key == "openai:gpt-4o"))
    await async_db.commit()

    _defaults(monkeypatch, {})
    await service.refresh_models("openai")
    assert await _reasons(async_db, "openai") == {"gpt-4o": "unpriced"}

    _defaults(monkeypatch, {"gpt-4o": ("2", "8")})
    await service.refresh_models("openai")

    assert await _offered(async_db, "openai") == {"gpt-4o": True}


async def test_pricing_a_held_model_by_hand_serves_it_unless_the_same_request_switches_it_off(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {})
    service = _service(async_db)
    await _provider(service, monkeypatch, "brand-new", "also-new")
    models = {model.model: model.id for model in (await service.list_models("openai")).data}

    served = await service.update_model(
        "openai", models["brand-new"], HostedModelUpdateRequest(input_price_per_million=1, output_price_per_million=2)
    )
    refused = await service.update_model(
        "openai",
        models["also-new"],
        HostedModelUpdateRequest(input_price_per_million=1, output_price_per_million=2, enabled=False),
    )

    assert (served.enabled, refused.enabled) == (True, False)
    assert await _reasons(async_db, "openai") == {"brand-new": None, "also-new": "operator"}


async def test_switching_a_model_on_by_hand_clears_its_reason(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {})
    service = _service(async_db)
    await _provider(service, monkeypatch, "brand-new")
    [model] = (await service.list_models("openai")).data

    await service.update_model("openai", model.id, HostedModelUpdateRequest(enabled=True))

    assert await _reasons(async_db, "openai") == {"brand-new": None}


async def test_turning_default_pricing_on_serves_the_models_it_prices_that_were_held_for_a_rate(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A provider added before default pricing was on: its models were held, and the switch serves them."""
    configure_default_pricing(False)
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10"), "gpt-4o-mini": ("0.15", "0.6")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o", "gpt-4o-mini", "brand-new")
    assert await _reasons(async_db, "openai") == {
        "gpt-4o": "unpriced",
        "gpt-4o-mini": "unpriced",
        "brand-new": "unpriced",
    }

    configure_default_pricing(True)
    served = await service.serve_models_defaults_price()

    assert served == {"openai": ["gpt-4o", "gpt-4o-mini"]}
    assert await _reasons(async_db, "openai") == {"gpt-4o": None, "gpt-4o-mini": None, "brand-new": "unpriced"}
    [seeded] = await _versions(async_db, "openai:gpt-4o")
    assert (seeded.input_price_per_million, seeded.origin) == (Decimal("2.5"), SEED_ORIGIN)
    assert await service.resolve("openai", "gpt-4o", organization_id=None) is not None


async def test_turning_default_pricing_on_leaves_a_model_switched_off_for_another_reason_off(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_default_pricing(False)
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10"), "o3": ("20", "80")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o", "o3")
    models = {model.model: model.id for model in (await service.list_models("openai")).data}
    await service.update_model("openai", models["o3"], HostedModelUpdateRequest(enabled=False))

    configure_default_pricing(True)
    served = await service.serve_models_defaults_price()

    assert served == {"openai": ["gpt-4o"]}
    assert await _reasons(async_db, "openai") == {"gpt-4o": None, "o3": "operator"}
    assert await _versions(async_db, "openai:o3") == []


async def test_with_default_pricing_still_off_no_held_model_is_served(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_default_pricing(False)
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")

    assert await service.serve_models_defaults_price() == {}
    assert await _reasons(async_db, "openai") == {"gpt-4o": "unpriced"}
    assert await _versions(async_db, "openai:gpt-4o") == []


async def test_two_refreshes_racing_leave_the_loser_with_a_conflict_not_a_crash(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {})
    service = _service(async_db)
    await _provider(service, monkeypatch)
    _discovery(monkeypatch, "gpt-5")
    # The other refresh offered the model between this one's read and its write.
    monkeypatch.setattr(HostedProviderModelRepository, "names_for_provider", _nothing_offered)
    await service.add_model("openai", HostedModelCreateRequest(model="gpt-5"))

    with pytest.raises(HostedModelAlreadyOfferedError):
        await service.refresh_models("openai")


async def _nothing_offered(_self: object, _provider: str) -> set[str]:
    return set()


async def test_refresh_reports_a_provider_that_will_not_answer(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")

    _discovery(monkeypatch, unsupported=True)
    outcome = await service.refresh_models("openai")

    assert outcome.discovery_unsupported is True
    assert outcome.count == 1


async def test_available_models_lists_what_the_credential_can_serve_without_storing(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(async_db)
    await _provider(service, monkeypatch)
    calls = _discovery(monkeypatch, "b", "a")

    available = await service.available_models("openai")

    assert available.models == ["a", "b"]
    assert calls[-1]["api_key"] == KEY
    assert await _offered(async_db, "openai") == {}


async def test_an_undecryptable_key_reports_instead_of_dialing(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(async_db)
    await _provider(service, monkeypatch)
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    calls = _discovery(monkeypatch, "a")

    available = await service.available_models("openai")
    refresh = await service.refresh_models("openai")

    assert available.error is not None and "OTARI_SECRET_KEY" in available.error
    assert refresh.error is not None
    assert calls == []


# --------------------------------------------------------------------------- #
# The catalog sweep
# --------------------------------------------------------------------------- #


async def test_a_sweep_takes_unoffered_prices_off_the_list_and_the_preview_names_them(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    await _price(async_db, "nebius:llama", "1", "2")
    await _price(async_db, "otari:web_search", "0", "0")
    await _price(async_db, "my-vllm:llama", "1", "2")
    service = _service(async_db, GatewayConfig(providers={"my-vllm": {"provider_type": "openai", "api_key": "x"}}))
    await _provider(service, monkeypatch, "gpt-4o")

    preview = await service.refresh_catalog(apply=False)
    assert preview.removed == ["nebius:llama"]
    assert preview.removed_price_rows == 1
    assert {group.reason for group in preview.kept} == {
        "prices a gateway-run tool, not a model",
        "served by a provider instance configured on this deployment",
    }
    assert len(await _versions(async_db, "nebius:llama")) == 1

    applied = await service.refresh_catalog(apply=True)
    assert (applied.removed, applied.removed_price_rows, applied.removed_override_rows) == (
        preview.removed,
        preview.removed_price_rows,
        preview.removed_override_rows,
    )
    assert await _versions(async_db, "nebius:llama") == []
    assert len(await _versions(async_db, "otari:web_search")) == 1
    assert len(await _versions(async_db, "openai:gpt-4o")) == 1


async def test_a_sweep_takes_a_rate_an_organizations_own_key_reaches_and_spares_only_that_organizations_override(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rate the deployment no longer offers goes even under a provider some organization holds a key for.

    Kept, it would let every organization be served on the deployment's own
    key for a model the operator never offered. The organization with a key of
    its own keeps its override, which is where its requests settle; an
    organization without one loses its override with the rate.
    """
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    await _price(async_db, "openai:gpt-3.5-turbo-0613", "1", "2")
    with_key = await _organization(async_db, "with-key")
    without_key = await _organization(async_db, "without-key")
    await _own_key(async_db, with_key, "openai")
    await _override(async_db, with_key, "openai:gpt-3.5-turbo-0613")
    await _override(async_db, without_key, "openai:gpt-3.5-turbo-0613")
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")

    preview = await service.refresh_catalog(apply=False)
    applied = await service.refresh_catalog(apply=True)

    assert preview.removed == applied.removed == ["openai:gpt-3.5-turbo-0613"]
    assert preview.removed_override_rows == applied.removed_override_rows == 1
    assert preview.kept == applied.kept == []
    assert await _versions(async_db, "openai:gpt-3.5-turbo-0613") == []
    remaining = (await async_db.execute(select(OrganizationModelPricing))).scalars().all()
    assert [row.organization_id for row in remaining] == [with_key.id]


async def test_a_sweep_takes_the_overrides_above_what_it_removes_whatever_the_rates_spelling(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An override is keyed ``provider:model`` even when the rate it sits above was written ``provider/model``."""
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    await _price(async_db, "nebius:llama", "1", "2")
    await _price(async_db, "mistral/mistral-tiny", "1", "2")
    organization = await _organization(async_db)
    await _override(async_db, organization, "nebius:llama")
    await _override(async_db, organization, "mistral:mistral-tiny")
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")

    preview = await service.refresh_catalog(apply=False)
    assert preview.removed == ["mistral/mistral-tiny", "nebius:llama"]
    assert (preview.removed_price_rows, preview.removed_override_rows) == (2, 2)
    assert len((await async_db.execute(select(OrganizationModelPricing))).scalars().all()) == 2

    applied = await service.refresh_catalog(apply=True)
    assert (applied.removed_price_rows, applied.removed_override_rows) == (2, 2)
    assert await _versions(async_db, "mistral/mistral-tiny") == []
    assert (await async_db.execute(select(OrganizationModelPricing))).scalars().all() == []

    again = await service.refresh_catalog(apply=True)
    assert (again.removed, again.removed_price_rows, again.removed_override_rows) == ([], 0, 0)


async def test_a_sweep_keeps_the_rates_fetch_tools_are_priced_at(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The built-in fetcher's rate and a fetch instance's survive a sweep, as a search tool's do."""
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    await _price(async_db, "builtin:builtin_fetch", "1000", "0")
    await _price(async_db, "tabstack:tabstack", "2000", "0")
    service = _service(async_db, GatewayConfig(fetch_tools={"tabstack": {"provider": "tabstack", "api_key": "k"}}))
    await _provider(service, monkeypatch, "gpt-4o")

    applied = await service.refresh_catalog(apply=True)

    assert applied.removed == []
    assert [(group.reason, group.models) for group in applied.kept] == [
        (KEEP_FETCH_TOOL, ["builtin:builtin_fetch", "tabstack:tabstack"])
    ]
    assert len(await _versions(async_db, "builtin:builtin_fetch")) == 1
    assert len(await _versions(async_db, "tabstack:tabstack")) == 1


async def test_a_sweep_keeps_the_rates_an_owned_endpoint_settles_at(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    await _price(async_db, "my-vllm:llama", "1", "2")
    organization = await _organization(async_db, "owner")
    workspace = await WorkspaceRepository(async_db).create_workspace(
        name="Default", organization_id=organization.id, created_by_user_id=None
    )
    async_db.add(
        ProviderEndpoint(
            workspace_id=workspace.id,
            name="my-vllm",
            provider="openai",
            api_base="https://vllm.example.com/v1",
        )
    )
    await async_db.commit()
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")

    applied = await service.refresh_catalog(apply=True)

    assert applied.removed == []
    assert [(group.reason, group.models) for group in applied.kept] == [(KEEP_OWNED_ENDPOINT, ["my-vllm:llama"])]


async def test_a_sweep_offers_what_a_provider_newly_lists_before_judging(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10"), "gpt-5": ("3", "12")})
    await _price(async_db, "openai:gpt-5", "9", "9")
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")

    _discovery(monkeypatch, "gpt-4o", "gpt-5")
    preview = await service.refresh_catalog(apply=False)
    assert preview.removed == []
    assert preview.providers[0].added == ["gpt-5"]
    assert await _offered(async_db, "openai") == {"gpt-4o": True}

    applied = await service.refresh_catalog(apply=True)
    assert applied.providers[0].added == ["gpt-5"]
    assert await _offered(async_db, "openai") == {"gpt-4o": True, "gpt-5": True}


async def test_a_sweep_offers_nothing_on_a_provider_removed_while_it_dialed(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the foreign key the roster would keep rows with nothing to own them."""
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10"), "gpt-5": ("3", "12")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")
    _discovery(monkeypatch, "claude")
    await service.create_provider(HostedProviderCreateRequest(provider="anthropic", api_key=KEY))

    async def _dial_and_remove(impl_name: str, **_: object) -> ProviderDiscovery:
        if impl_name == "openai":
            await service.delete_provider("openai")
        return ProviderDiscovery(
            provider=impl_name, models=[Model(id="gpt-5", object="model", created=0, owned_by=impl_name)]
        )

    monkeypatch.setattr(DIAL, _dial_and_remove)
    applied = await service.refresh_catalog(apply=True)

    [anthropic, openai] = sorted(applied.providers, key=lambda answer: answer.provider)
    assert openai.added == []
    assert openai.error is not None
    assert anthropic.added == ["gpt-5"]
    assert await _offered(async_db, "openai") == {}


async def test_a_preview_drops_what_a_provider_switched_off_mid_dial_listed_as_the_apply_does(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Otherwise the preview keeps a price on the strength of a listing the apply discards."""
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10"), "claude": ("3", "15")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")
    _discovery(monkeypatch, "claude")
    await service.create_provider(HostedProviderCreateRequest(provider="anthropic", api_key=KEY))
    await _price(async_db, "openai:gpt-5", "3", "12")

    async def _dial_and_switch_off(impl_name: str, **_: object) -> ProviderDiscovery:
        if impl_name == "openai":
            await service.update_provider("openai", HostedProviderUpdateRequest(enabled=False))
        return ProviderDiscovery(
            provider=impl_name, models=[Model(id="gpt-5", object="model", created=0, owned_by=impl_name)]
        )

    monkeypatch.setattr(DIAL, _dial_and_switch_off)
    preview = await service.refresh_catalog(apply=False)
    applied = await service.refresh_catalog(apply=True)

    openai = next(answer for answer in preview.providers if answer.provider == "openai")
    assert (openai.added, openai.error is not None) == ([], True)
    assert "openai:gpt-5" in preview.removed
    assert preview.removed == applied.removed


async def test_a_sweep_offers_nothing_on_a_provider_repointed_by_another_request_while_it_dialed(
    async_db: AsyncSession, postgres_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10"), "gpt-5": ("3", "12")})
    service = _service(async_db)
    _discovery(monkeypatch, "gpt-4o")
    await service.create_provider(HostedProviderCreateRequest(provider="openai", api_key=KEY, api_base="https://a/v1"))
    _discovery(monkeypatch, "claude")
    await service.create_provider(HostedProviderCreateRequest(provider="anthropic", api_key=KEY))

    async def _dial_and_repoint(impl_name: str, **_: object) -> ProviderDiscovery:
        if impl_name == "openai":
            await _elsewhere(postgres_url, _repoint)
        return ProviderDiscovery(
            provider=impl_name, models=[Model(id="gpt-5", object="model", created=0, owned_by=impl_name)]
        )

    monkeypatch.setattr(DIAL, _dial_and_repoint)
    applied = await service.refresh_catalog(apply=True)

    [anthropic, openai] = sorted(applied.providers, key=lambda answer: answer.provider)
    assert openai.added == []
    assert openai.error is not None and "connection changed" in openai.error
    assert anthropic.added == ["gpt-5"]
    assert await _offered(async_db, "openai") == {"gpt-4o": True}
    assert await _versions(async_db, "openai:gpt-5") == []
    assert await _offered(async_db, "anthropic") == {"claude": False, "gpt-5": True}


@pytest.mark.parametrize("apply", [False, True])
async def test_a_sweep_leaves_out_a_model_another_request_offered_while_it_dialed(
    async_db: AsyncSession, postgres_url: str, monkeypatch: pytest.MonkeyPatch, apply: bool
) -> None:
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10"), "gpt-4o-mini": ("1", "2"), "gpt-5": ("3", "12")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")

    async def _add_then_answer(impl_name: str, **_: object) -> ProviderDiscovery:
        await _elsewhere(postgres_url, _add_one_model)
        return ProviderDiscovery(
            provider=impl_name,
            models=[
                Model(id=model, object="model", created=0, owned_by=impl_name)
                for model in ("gpt-4o", "gpt-4o-mini", "gpt-5")
            ],
        )

    monkeypatch.setattr(DIAL, _add_then_answer)
    answer = await service.refresh_catalog(apply=apply)

    assert answer.providers[0].added == ["gpt-5"]
    newly = {"gpt-5": True} if apply else {}
    assert await _offered(async_db, "openai") == {"gpt-4o": True, "gpt-4o-mini": True, **newly}


async def test_a_sweep_keeps_the_error_of_a_provider_whose_stored_key_cannot_be_read(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())

    applied = await service.refresh_catalog(apply=True)

    [openai] = applied.providers
    assert openai.credential_unreadable is True
    assert openai.error is not None and "OTARI_SECRET_KEY" in openai.error


async def test_a_sweep_refuses_while_nothing_is_offered(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _price(async_db, "nebius:llama", "1", "2")
    service = _service(async_db)
    await _provider(service, monkeypatch)

    with pytest.raises(HostedCatalogEmptyError):
        await service.refresh_catalog(apply=True)

    assert len(await _versions(async_db, "nebius:llama")) == 1


async def test_a_sweep_reports_a_provider_whose_key_will_not_decrypt_without_dialing_it(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    calls = _discovery(monkeypatch, "gpt-5")

    preview = await service.refresh_catalog(apply=False)

    [answer] = preview.providers
    assert answer.credential_unreadable is True
    assert calls == []


# --------------------------------------------------------------------------- #
# The runtime path
# --------------------------------------------------------------------------- #


async def test_the_runtime_resolves_the_row_the_surface_wrote(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    service = _service(async_db)
    _discovery(monkeypatch, "gpt-4o")
    await service.create_provider(
        HostedProviderCreateRequest(provider="openai", api_key=KEY, api_base="http://a/v1", client_args={"x": 1})
    )

    resolved = await service.resolve("openai", "gpt-4o", organization_id=None)

    assert resolved is not None
    assert (resolved.api_key, resolved.api_base, resolved.client_args) == (KEY, "http://a/v1", {"x": 1})
    assert await service.resolve("openai-compatible", "gpt-4o", organization_id=None) is not None
    assert await service.resolve("anthropic", organization_id=None) is None


async def test_the_adapter_answers_an_alias_under_the_provider_it_folds_to(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An alias served on the openai key settles as openai, the key its rates and model switches are under."""
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    service = _service(async_db)
    _discovery(monkeypatch, "gpt-4o")
    await service.create_provider(HostedProviderCreateRequest(provider="openai", api_key=KEY))
    adapter = HostedProviderModelProviderAdapter(service)

    for asked in ("openai", "openai-compatible"):
        credential = await adapter.resolve_hosted_credential(
            organization_id=uuid.uuid4(), workspace_id=None, provider=asked, model="gpt-4o"
        )
        assert credential is not None, asked
        assert credential.response_provider == "openai", asked


REGION_KEY = "sk-live-region-5678"


async def _policy_candidates(service: HostedProviderService, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The candidates a policy falls back across, one for each rule a resolve applies.

    A provider switched off, one whose vendor is switched off, a region pinned
    by name, the same provider's regions in order, an alias folding to its
    provider, and that provider.
    """
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    _discovery(monkeypatch, "gpt-4o")
    await service.create_provider(
        HostedProviderCreateRequest(provider="openai", name="openai-off", api_key=KEY, enabled=False)
    )
    await service.create_provider(HostedProviderCreateRequest(provider="openai", name="openai-vendorless", api_key=KEY))
    async with service.uow:
        await HostedProviderVendorRepository(service.uow).switch_off("openai-vendorless", vendor_of("openai", "gpt-4o"))
    await service.create_provider(HostedProviderCreateRequest(provider="openai", name="openai-eu", api_key=KEY))
    await service.add_region(
        "openai-eu",
        HostedProviderRegionCreateRequest(
            slug="sg", label="Singapore", api_key=REGION_KEY, primary_slug="de", primary_label="Germany"
        ),
    )
    await service.create_provider(HostedProviderCreateRequest(provider="openai", api_key=KEY))
    return ["openai-off", "openai-vendorless", "openai-eu@sg", "openai-eu", "openai-compatible", "openai"]


# What each candidate is served on, as (the name it settles under, its key), every region in order.
SERVED = [
    [],
    [],
    [("openai-eu@sg", REGION_KEY)],
    [("openai-eu@de", KEY), ("openai-eu@sg", REGION_KEY)],
    [("openai", KEY)],
    [("openai", KEY)],
]


def _served(credential: HostedCredential | None) -> list[tuple[str, str | None]]:
    return [] if credential is None else [(each.response_provider, each.api_key) for each in credential.candidates()]


async def _read_afresh(
    service: HostedProviderService, name: str, organization_id: uuid.UUID
) -> list[tuple[str, str | None]]:
    """What the per-name read, which bypasses the snapshot, serves ``name`` on."""
    regions = await service.runtime.resolve(name, "gpt-4o", organization_id=organization_id)
    return [(region_instance(each.name or name, each.region), each.api_key) for each in regions]


async def _resolve_all(
    adapter: HostedProviderModelProviderAdapter, candidates: list[str], organization_id: uuid.UUID
) -> tuple[list[list[tuple[str, str | None]]], list[str]]:
    """Each candidate's answer from one adapter, and the statements the database was sent for them."""
    statements: list[str] = []

    def record(_conn: object, _cursor: object, statement: str, *_args: object) -> None:
        statements.append(statement)

    event.listen(Engine, "before_cursor_execute", record)
    try:
        served = [
            _served(
                await adapter.resolve_hosted_credential(
                    organization_id=organization_id, workspace_id=None, provider=name, model="gpt-4o"
                )
            )
            for name in candidates
        ]
    finally:
        event.remove(Engine, "before_cursor_execute", record)
    return served, [statement for statement in statements if "FROM hosted_provider" in statement]


async def test_the_adapter_reads_a_policys_hosted_providers_once(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A request's candidates share one read of the providers, their regions and the vendors switched off.

    Each candidate read its provider and its regions on its own before, and one
    that reached the model check its model row and its vendors too. Now each
    model row is the only read left per candidate, and one is read once
    however many candidates name it.
    """
    service = _service(async_db)
    candidates = await _policy_candidates(service, monkeypatch)
    organization_id = uuid.uuid4()

    served, reads = await _resolve_all(HostedProviderModelProviderAdapter(service), candidates, organization_id)

    assert served == SERVED
    # One read each of the providers, the regions and the vendors, and one model
    # row per provider that reached the model check (vendorless, openai-eu, openai).
    assert len(reads) == 6, reads
    assert sum("FROM hosted_providers " in read for read in reads) == 1, reads
    assert sum("FROM hosted_provider_regions " in read for read in reads) == 1, reads
    assert sum("FROM hosted_provider_disabled_vendors " in read for read in reads) == 1, reads
    assert [await _read_afresh(service, name, organization_id) for name in candidates] == served


async def test_past_the_listing_bound_each_name_is_read_on_its_own(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With more providers than one listing holds, the adapter reads each name and its vendors as before."""
    service = _service(async_db)
    candidates = await _policy_candidates(service, monkeypatch)
    monkeypatch.setattr("gateway.repositories.providers.hosted_provider_repository._ALL_PROVIDERS", 2)
    organization_id = uuid.uuid4()

    served, reads = await _resolve_all(HostedProviderModelProviderAdapter(service), candidates, organization_id)

    assert served == SERVED
    assert sum("WHERE hosted_providers.name = " in read for read in reads) >= len(candidates), reads
    assert not any("hosted_provider_regions.hosted_provider_id IN " in read for read in reads), reads
    assert not any("hosted_provider_disabled_vendors.provider IN " in read for read in reads), reads
    assert sum("FROM hosted_provider_disabled_vendors " in read for read in reads) == 3, reads
    assert [await _read_afresh(service, name, organization_id) for name in candidates] == served


async def test_the_adapter_serves_a_restricted_provider_to_its_organization_alone(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One adapter asked for two organizations answers each by the restriction, whichever it reads first."""
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    owner = await _organization(async_db, "owner")
    other = await _organization(async_db, "other")
    service = _service(async_db)
    _discovery(monkeypatch, "gpt-4o")
    await service.create_provider(
        HostedProviderCreateRequest(provider="openai", api_key=KEY, restricted_to_organization_id=owner.id)
    )

    for first, second in ((owner, other), (other, owner)):
        adapter = HostedProviderModelProviderAdapter(service)
        answers = {
            organization.slug: await adapter.resolve_hosted_credential(
                organization_id=organization.id, workspace_id=None, provider="openai", model="gpt-4o"
            )
            for organization in (first, second)
        }
        assert answers["other"] is None, first.slug
        assert answers["owner"] is not None and answers["owner"].api_key == KEY, first.slug


async def test_the_adapter_still_serves_after_the_request_rolls_back(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rows it keeps are detached, so a rollback that expires the session's objects cannot reach them."""
    service = _service(async_db)
    await _policy_candidates(service, monkeypatch)
    adapter = HostedProviderModelProviderAdapter(service)
    first = await adapter.resolve_hosted_credential(
        organization_id=uuid.uuid4(), workspace_id=None, provider="openai", model="gpt-4o"
    )
    # A row the session holds, read in a transaction the rollback then ends.
    control = (await async_db.execute(select(HostedProvider).where(HostedProvider.name == "openai"))).scalar_one()

    await async_db.rollback()

    assert sa_inspect(control).expired
    # openai-eu is answered from the snapshot's region rows, which the rollback did not expire.
    second = await adapter.resolve_hosted_credential(
        organization_id=uuid.uuid4(), workspace_id=None, provider="openai-eu", model="gpt-4o"
    )
    assert _served(first) == [("openai", KEY)]
    assert _served(second) == [("openai-eu@de", KEY), ("openai-eu@sg", REGION_KEY)]


async def test_the_adapter_finds_a_shadowed_region_in_its_snapshot(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A region a provider of its whole name shadows is withheld by the names the request read, not the live index.

    The live index is emptied, as a worker that has not refreshed since the
    provider appeared would hold it, so only the snapshot knows the name.
    """
    service = _service(async_db)
    await _policy_candidates(service, monkeypatch)
    await service.create_provider(HostedProviderCreateRequest(provider="openai", name="shadow", api_key=KEY))
    # A name holding the separator, as one stored before regions could be.
    await async_db.execute(update(HostedProvider).where(HostedProvider.name == "shadow").values(name="openai-eu@sg"))
    await async_db.commit()
    reset_hosted_name_index()
    adapter = HostedProviderModelProviderAdapter(service)

    eu = await adapter.resolve_hosted_credential(
        organization_id=uuid.uuid4(), workspace_id=None, provider="openai-eu", model=None
    )

    assert _served(eu) == [("openai-eu@de", KEY)]


async def test_only_a_model_switched_on_under_the_provider_serves(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gate is two-sided: a model switched off and a model with no row are both refused."""
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10"), "gpt-4o-mini": ("0.15", "0.6")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o", "gpt-4o-mini")
    models = {model.model: model for model in (await service.list_models("openai")).data}
    assert await service.resolve("openai", "gpt-4o", organization_id=None) is not None

    await service.update_model("openai", models["gpt-4o"].id, HostedModelUpdateRequest(enabled=False))
    await service.remove_model("openai", models["gpt-4o-mini"].id)

    assert await service.resolve("openai", "gpt-4o", organization_id=None) is None
    assert await service.resolve("openai", "gpt-4o-mini", organization_id=None) is None
    assert await service.resolve("openai", "o3", organization_id=None) is None
    assert await service.resolve("openai", organization_id=None) is not None


async def test_the_listing_answers_for_exactly_what_resolves(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10"), "claude": ("3", "15")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o", "unpriced")
    _discovery(monkeypatch, "claude")
    await service.create_provider(HostedProviderCreateRequest(provider="anthropic", api_key=KEY, enabled=False))

    advertised = await service.serveable_models(organization_id=None)

    assert advertised == {"openai": frozenset({"gpt-4o"})}
    assert await service.resolve("anthropic", "claude", organization_id=None) is None


async def test_a_restricted_provider_serves_its_organization_alone(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every other organization is answered as if the provider were not configured, in the listing as in the resolve."""
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    owner = await _organization(async_db, "owner")
    other = await _organization(async_db, "other")
    service = _service(async_db)
    _discovery(monkeypatch, "gpt-4o")
    created = await service.create_provider(
        HostedProviderCreateRequest(provider="openai", api_key=KEY, restricted_to_organization_id=owner.id)
    )

    assert created.restricted_to_organization_id == owner.id
    assert await service.resolve("openai", "gpt-4o", organization_id=owner.id) is not None
    assert await service.resolve("openai", "gpt-4o", organization_id=other.id) is None
    assert await service.serveable_models(organization_id=owner.id) == {"openai": frozenset({"gpt-4o"})}
    assert await service.serveable_models(organization_id=other.id) == {}
    # The deployment's own view sees every provider.
    assert await service.serveable_models(organization_id=None) == {"openai": frozenset({"gpt-4o"})}


async def test_an_omitted_restriction_is_kept_and_a_null_one_lifts_it(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner = await _organization(async_db, "owner")
    other = await _organization(async_db, "other")
    service = _service(async_db)
    _discovery(monkeypatch)
    await service.create_provider(
        HostedProviderCreateRequest(provider="openai", api_key=KEY, restricted_to_organization_id=owner.id)
    )

    kept = await service.update_provider("openai", HostedProviderUpdateRequest(enabled=True))
    assert kept.restricted_to_organization_id == owner.id
    assert await service.resolve("openai", organization_id=other.id) is None

    lifted = await service.update_provider(
        "openai", HostedProviderUpdateRequest.model_validate({"restricted_to_organization_id": None})
    )
    assert lifted.restricted_to_organization_id is None
    assert await service.resolve("openai", organization_id=other.id) is not None


async def test_a_restriction_naming_no_organization_is_refused(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(async_db)
    _discovery(monkeypatch)
    unknown = uuid.uuid4()

    with pytest.raises(HostedProviderUnknownOrganizationError):
        await service.create_provider(
            HostedProviderCreateRequest(provider="openai", api_key=KEY, restricted_to_organization_id=unknown)
        )
    assert (await async_db.execute(select(HostedProvider))).scalars().all() == []

    await service.create_provider(HostedProviderCreateRequest(provider="openai", api_key=KEY))
    with pytest.raises(HostedProviderUnknownOrganizationError):
        await service.update_provider("openai", HostedProviderUpdateRequest(restricted_to_organization_id=unknown))
    assert await service.resolve("openai", organization_id=uuid.uuid4()) is not None


async def test_an_organization_a_provider_is_restricted_to_cannot_be_deleted_under_it(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neither widened to every organization nor deleted with the organization: the delete is refused."""
    owner_id = (await _organization(async_db, "owner")).id
    service = _service(async_db)
    _discovery(monkeypatch)
    await service.create_provider(
        HostedProviderCreateRequest(provider="openai", api_key=KEY, restricted_to_organization_id=owner_id)
    )

    with pytest.raises(IntegrityError):
        await async_db.execute(delete(Organization).where(col(Organization.id) == owner_id))
    await async_db.rollback()

    row = (await async_db.execute(select(HostedProvider))).scalar_one()
    assert row.restricted_to_organization_id == owner_id


async def test_a_credential_no_configured_key_can_read_is_unserved_rather_than_fatal(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(async_db)
    await _provider(service, monkeypatch)
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())

    assert await service.resolve("openai", organization_id=None) is None
    assert await service.serveable_models(organization_id=None) == {}
    assert (await service.list_providers()).data[0].api_key_last4 == "1234"


# --------------------------------------------------------------------------- #
# Discovery and health
# --------------------------------------------------------------------------- #


async def test_the_discovery_dials_are_the_deployments_view(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every provider switched on, a restricted one included; one switched off is not there."""
    owner = await _organization(async_db, "owner")
    service = _service(async_db)
    _discovery(monkeypatch, "gpt-4o")
    await service.create_provider(
        HostedProviderCreateRequest(provider="openai", api_key=KEY, restricted_to_organization_id=owner.id)
    )
    await service.create_provider(HostedProviderCreateRequest(provider="mistral", api_key=KEY))
    await service.create_provider(HostedProviderCreateRequest(provider="anthropic", api_key=KEY, enabled=False))

    dials = await service.discovery_dials()

    assert set(dials) == {"openai", "mistral"}


async def test_a_discovery_dial_lists_on_the_stored_credential(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(async_db)
    calls = _discovery(monkeypatch, "gpt-4o")
    await service.create_provider(
        HostedProviderCreateRequest(
            provider="openai", api_key=KEY, api_base="https://hosted.test/v1", client_args={"timeout": 9}
        )
    )
    calls.clear()

    discovery = await (await service.discovery_dials())["openai"]()

    assert [model.id for model in discovery.models] == ["gpt-4o"]
    [call] = calls
    assert call["provider"] == "openai"
    assert call["api_key"] == KEY
    assert call["api_base"] == "https://hosted.test/v1"
    assert call["client_args"] == {"timeout": 9}


async def test_a_discovery_dial_hands_any_llm_the_stored_endpoint(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The endpoint and client extras reach ``alist_models``, as a configured instance's do.

    Whether the provider's own client then honors them is any-llm's: its groq
    provider drops ``api_base`` when it builds the client.
    """
    service = _service(async_db)
    listed: list[dict[str, object]] = []

    async def _alist_models(**kwargs: object) -> list[Model]:
        listed.append(kwargs)
        return [Model(id="llama-3.3-70b", object="model", created=0, owned_by="groq")]

    monkeypatch.setattr("gateway.services.model_discovery_service.alist_models", _alist_models)
    await service.create_provider(
        HostedProviderCreateRequest(
            provider="groq", api_key=KEY, api_base="http://groq.test/openai/v1", client_args={"timeout": 9}
        )
    )
    listed.clear()

    discovery = await (await service.discovery_dials())["groq"]()

    assert discovery.error is None
    [call] = listed
    assert call["provider"] == LLMProvider.GROQ
    assert call["api_key"] == KEY
    assert call["api_base"] == "http://groq.test/openai/v1"
    assert call["client_args"] == {"timeout": 9}


async def test_an_undecryptable_provider_is_reported_to_discovery_without_a_dial(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(async_db)
    calls = _discovery(monkeypatch, "gpt-4o")
    await service.create_provider(HostedProviderCreateRequest(provider="openai", api_key=KEY))
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    calls.clear()

    discovery = await (await service.discovery_dials())["openai"]()

    assert discovery.models == []
    assert discovery.error is not None and "OTARI_SECRET_KEY" in discovery.error
    assert KEY not in discovery.error
    assert calls == []


async def test_a_change_to_a_provider_drops_its_cached_listing(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next read dials the credential as it now stands, not the listing made on the old one."""
    service = _service(async_db)
    _discovery(monkeypatch, "gpt-4o")
    await service.create_provider(HostedProviderCreateRequest(provider="openai", api_key=KEY))
    cache = get_model_cache()
    cache.set("openai", [Model(id="stale", object="model", created=0, owned_by="openai")])

    await service.update_provider("openai", HostedProviderUpdateRequest(api_key="sk-live-rotated-5678"))
    assert cache.stale("openai") is None

    cache.set("openai", [Model(id="stale", object="model", created=0, owned_by="openai")])
    await service.delete_provider("openai")
    assert cache.stale("openai") is None


async def test_a_data_location_change_whose_name_refresh_fails_is_still_saved_and_uncached(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The change is committed by then, so the save succeeds and the cached listing is still dropped."""
    service = _service(async_db)
    _discovery(monkeypatch, "gpt-4o")
    await service.create_provider(HostedProviderCreateRequest(provider="openai", api_key=KEY))
    cache = get_model_cache()
    cache.set("openai", [Model(id="stale", object="model", created=0, owned_by="openai")])

    async def _fail(*_args: object, **_kwargs: object) -> None:
        raise OperationalError("SELECT 1", {}, Exception("the connection went away"))

    monkeypatch.setattr("gateway.services.providers._hosted_provider_service.refresh_hosted_name_index", _fail)

    updated = await service.update_provider("openai", HostedProviderUpdateRequest(data_location="EU"))

    assert updated.data_location == "EU"
    assert cache.stale("openai") is None


async def test_a_model_switched_off_in_bulk_stays_off_through_a_refresh(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the health checks' switch-off calls: an operator's choice, so a priced refresh leaves it off."""
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")

    assert await service.switch_off_models({"openai": ["gpt-4o"]}) == 1
    await service.refresh_models("openai")

    assert await _offered(async_db, "openai") == {"gpt-4o": False}
    assert await _reasons(async_db, "openai") == {"gpt-4o": "operator"}


async def _served_unpriced(db: AsyncSession, provider: str) -> dict[str, bool]:
    rows = (await db.execute(select(HostedProviderModel).where(HostedProviderModel.provider == provider))).scalars()
    return {row.model: row.serves_unpriced for row in rows}


async def test_a_moved_provider_keeps_serving_its_unpriced_models_through_a_refresh(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A self-hosted provider moved onto a hosted one serves what it lists, which nothing prices."""
    _defaults(monkeypatch, {})
    service = _service(async_db)
    _discovery(monkeypatch, "llama-local")
    await service.create_provider(HostedProviderCreateRequest(provider="openai", api_key=KEY), switch_on_listed=True)

    _discovery(monkeypatch, "llama-local", "qwen-local")
    await service.refresh_models("openai")

    assert await _offered(async_db, "openai") == {"llama-local": True, "qwen-local": False}
    assert await _served_unpriced(async_db, "openai") == {"llama-local": True, "qwen-local": False}
    assert await service.resolve("openai", "llama-local", organization_id=None) is not None


async def test_serving_unlisted_models_releases_price_holds_but_not_an_operator_s_switch(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {})
    service = _service(async_db)
    await _provider(service, monkeypatch, "held", "refused")
    models = {model.model: model.id for model in (await service.list_models("openai")).data}
    await service.update_model("openai", models["refused"], HostedModelUpdateRequest(enabled=False))

    await service.update_provider("openai", HostedProviderUpdateRequest(serves_unlisted_models=True))
    await service.refresh_models("openai")

    assert await _offered(async_db, "openai") == {"held": True, "refused": False}
    assert await _reasons(async_db, "openai") == {"held": None, "refused": "operator"}


async def test_an_operator_switching_on_an_unpriced_model_keeps_it_on_through_a_refresh(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _defaults(monkeypatch, {})
    service = _service(async_db)
    await _provider(service, monkeypatch, "brand-new")
    [model] = (await service.list_models("openai")).data

    await service.update_model("openai", model.id, HostedModelUpdateRequest(enabled=True))
    await service.refresh_models("openai")

    assert await _offered(async_db, "openai") == {"brand-new": True}
    assert await _served_unpriced(async_db, "openai") == {"brand-new": True}


async def test_a_model_switched_on_while_priced_is_held_again_once_its_rates_are_deleted(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switching a priced model on does not license serving it free later."""
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    service = _service(async_db)
    await _provider(service, monkeypatch, "gpt-4o")
    [model] = (await service.list_models("openai")).data
    await service.update_model("openai", model.id, HostedModelUpdateRequest(enabled=False))
    await service.update_model("openai", model.id, HostedModelUpdateRequest(enabled=True))
    await async_db.execute(delete(ModelPricing).where(ModelPricing.model_key == "openai:gpt-4o"))
    await async_db.commit()

    _defaults(monkeypatch, {})
    await service.refresh_models("openai")

    assert await _reasons(async_db, "openai") == {"gpt-4o": "unpriced"}
