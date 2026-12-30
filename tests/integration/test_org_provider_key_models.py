"""The models an organization offers on its provider keys, against a real DB.

Exercised at the service layer for the reason `test_org_provider_keys.py` gives:
the routes can only ever act as the one bootstrap operator, who is always an
owner, so the rules that matter are only reachable by building identities at
whatever role a case needs.

Model discovery is stubbed throughout. What is being tested is the offer rule,
the seeding, the provenance and the switch, none of which is about whether
any-llm can reach a provider; a case that dialed for real would be testing the
network.
"""

import asyncio
import uuid
from collections.abc import Awaitable, Callable, Iterator, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
from any_llm import LLMProvider
from any_llm.types.model import Model
from fastapi import BackgroundTasks
from sqlalchemy import select, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from gateway.adapters.growth_signal_adapter import NullGrowthSignalAdapter
from gateway.api.deps import build_model_metadata_override_service
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.organizations_exceptions import NotAuthorizedError
from gateway.exceptions.providers_exceptions import (
    OrgProviderKeyClientArgsUnshapedError,
    OrgProviderKeyNotFoundError,
    OrgProviderLastModelError,
    OrgProviderModelAlreadyOfferedError,
    OrgProviderModelNameRequiredError,
    OrgProviderModelNotFoundError,
    OrgProviderModelUnpricedError,
)
from gateway.models.pricing import SEED_ORIGIN, ModelPricing, OrganizationModelPricing
from gateway.models.provider_keys import (
    OrgProviderKey,
    OrgProviderKeyModel,
)
from gateway.models.tenancy import Organization, User, Workspace
from gateway.repositories.providers import OrgProviderKeyModelRepository
from gateway.repositories.tenancy import (
    OrganizationMemberRepository,
    OrganizationRepository,
    OrgProviderKeyRepository,
    UserRepository,
    WorkspaceMemberRepository,
    WorkspaceRepository,
)
from gateway.schemas.providers import (
    EndpointAuthRequest,
    OrgProviderKeyCreateRequest,
    OrgProviderKeyPublic,
    OrgProviderKeyUpdateRequest,
    OrgProviderModelsRefreshPublic,
)
from gateway.services.model_discovery_service import ProviderDiscovery
from gateway.services.organization_pricing_service import (
    OrganizationPricingService,
    PricingOverrideInput,
)
from gateway.services.pricing_service import is_estimated_rate, resolve_model_pricing
from gateway.services.provider_kwargs import get_provider_kwargs, missing_declared_credential
from gateway.services.providers import OrgProviderModelService
from gateway.services.secret_box import encrypt_mapping, generate_secret_key
from gateway.services.tenancy import OrgProviderKeyService
from gateway.services.tenancy.org_provider_key_service import (
    cached_org_key_offer,
    cached_org_model_restriction,
    cached_org_provider_kwargs,
    refresh_org_provider_cache,
    reset_org_provider_cache,
)
from gateway.services.tenancy.organization_service import OrganizationService
from gateway.types.endpoint_auth import EndpointAuthMethod
from gateway.types.models_dev import parse_catalog_v2

pytestmark = pytest.mark.asyncio


async def _organization(db: AsyncSession, *, slug: str = "acme") -> Organization:
    return await OrganizationRepository(db).create_organization(name=slug.title(), slug=slug, created_by_user_id=None)


async def _member(db: AsyncSession, organization: Organization, *, role: str, full_name: str) -> User:
    user = await UserRepository(db).create_local_identity(
        full_name=full_name,
        active_organization_id=organization.id,
    )
    await OrganizationMemberRepository(db).create_membership(
        organization_id=organization.id, user_id=user.id, role=role
    )
    return user


async def _workspace(
    db: AsyncSession, organization: Organization, *, name: str = "Default", owner: User | None = None
) -> Workspace:
    workspace = await WorkspaceRepository(db).create_workspace(
        name=name, organization_id=organization.id, created_by_user_id=owner.id if owner else None
    )
    if owner is not None:
        await WorkspaceMemberRepository(db).create(workspace_id=workspace.id, user_id=owner.id, role="owner")
    return workspace


@pytest.fixture(autouse=True)
def _secret_key_and_clean_cache(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    reset_org_provider_cache()
    yield
    reset_org_provider_cache()


async def _none(*_args: object, **_kwargs: object) -> None:
    """A repository read that answers "absent", standing in for a lost race."""
    return None


def _service(db: AsyncSession, *, require_pricing: bool = True) -> OrgProviderModelService:
    uow = UnitOfWork(db)
    config = GatewayConfig(require_pricing=require_pricing)
    return OrgProviderModelService(
        uow,
        config=config,
        organizations=OrganizationService(db, membership_listener=None),
        provider_keys=OrgProviderKeyService(db),
        org_pricing=OrganizationPricingService(db, config, model_provider=None),
        models=OrgProviderKeyModelRepository(uow),
        keys=OrgProviderKeyRepository(db),
        metadata_overrides=build_model_metadata_override_service(uow),
        refresh_overlay=lambda: refresh_org_provider_cache(db),
    )


def _discovery(monkeypatch: pytest.MonkeyPatch, *models: str, error: str | None = None) -> None:
    """Make every dial answer with ``models``, or with ``error`` and nothing."""

    async def _stub(impl_name: str, **_: object) -> ProviderDiscovery:
        return ProviderDiscovery(
            provider=impl_name,
            models=[]
            if error
            else [Model(id=model, object="model", created=0, owned_by=impl_name) for model in models],
            error=error,
        )

    monkeypatch.setattr("gateway.services.providers._org_provider_model_service.test_provider_credentials", _stub)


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

    monkeypatch.setattr("gateway.services.organization_pricing_service.default_model_pricing", _stub)


async def _key(db: AsyncSession, owner: User, *, provider: str = "openai", name: str = "primary") -> uuid.UUID:
    created = await OrgProviderKeyService(db).create_key_for_user(
        user=owner, request=OrgProviderKeyCreateRequest(provider=provider, name=name, api_key="sk-live-1234")
    )
    return created.id


async def _offered(db: AsyncSession, key_id: uuid.UUID) -> dict[str, bool]:
    rows = (
        (await db.execute(select(OrgProviderKeyModel).where(col(OrgProviderKeyModel.org_provider_key_id) == key_id)))
        .scalars()
        .all()
    )
    return {row.model: row.enabled for row in rows}


async def _organization_rates(db: AsyncSession) -> list[OrganizationModelPricing]:
    return list((await db.execute(select(OrganizationModelPricing))).scalars().all())


async def _deployment_rate_count(db: AsyncSession) -> int:
    return len(list((await db.execute(select(ModelPricing))).scalars().all()))


# --------------------------------------------------------------------------- #
# Offering
# --------------------------------------------------------------------------- #


async def test_adding_a_provider_offers_its_models_in_one_call(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _discovery(monkeypatch, "gpt-4o")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")

    key = await _service(async_db).add_provider_key(
        user=owner, request=OrgProviderKeyCreateRequest(provider="openai", name="primary", api_key="sk-live-1234")
    )

    assert await _offered(async_db, key.id) == {"gpt-4o": True}


async def test_a_new_key_survives_a_model_another_request_offered_mid_dial(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    organization = await _organization(async_db)
    organization_id = organization.id
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    _defaults(monkeypatch, {"gpt-4o-2024-08-06": ("2.5", "10"), "gpt-4o-mini": ("0.15", "0.6")})
    dialed = False

    async def _stub(impl_name: str, **_: object) -> ProviderDiscovery:
        nonlocal dialed
        if not dialed:
            dialed = True
            made = (await async_db.execute(select(col(OrgProviderKey.id)))).scalar_one()
            await OrgProviderKeyModelRepository(async_db).create_many(
                [
                    OrgProviderKeyModel(
                        organization_id=organization_id,
                        org_provider_key_id=made,
                        model="gpt-4o-2024-08-06",
                    )
                ]
            )
            await async_db.commit()
        return ProviderDiscovery(
            provider=impl_name,
            models=[
                Model(id=model, object="model", created=0, owned_by=impl_name)
                for model in ("gpt-4o-2024-08-06", "gpt-4o-mini")
            ],
        )

    monkeypatch.setattr("gateway.services.providers._org_provider_model_service.test_provider_credentials", _stub)

    key = await _service(async_db).add_provider_key(
        user=owner, request=OrgProviderKeyCreateRequest(provider="openai", name="primary", api_key="sk-live-1234")
    )

    assert await _offered(async_db, key.id) == {"gpt-4o-2024-08-06": True, "gpt-4o-mini": True}


async def test_a_key_survives_the_offer_that_follows_it_failing(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The create commits first, so an error after it would report a failure for
    something already durable, and send the admin into a retry that collides with
    the key they just made. The key comes back with nothing offered instead, which
    is the state the Refresh models button is for."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")

    async def _explode(_self: OrgProviderModelService, **_: object) -> None:
        raise OperationalError("SELECT 1", {}, Exception("the connection went away"))

    monkeypatch.setattr(OrgProviderModelService, "refresh_models", _explode)

    key = await _service(async_db).add_provider_key(
        user=owner, request=OrgProviderKeyCreateRequest(provider="openai", name="primary", api_key="sk-live-1234")
    )

    assert key.name == "primary"
    assert await _offered(async_db, key.id) == {}


async def test_an_unexpected_failure_after_the_create_is_not_swallowed(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the database may fail the offer quietly. Anything else on a key this
    call just made is a bug, and a caught one is a bug nobody sees."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")

    async def _explode(_self: OrgProviderModelService, **_: object) -> None:
        raise RuntimeError("something nothing anticipated")

    monkeypatch.setattr(OrgProviderModelService, "refresh_models", _explode)

    with pytest.raises(RuntimeError):
        await _service(async_db).add_provider_key(
            user=owner,
            request=OrgProviderKeyCreateRequest(provider="openai", name="primary", api_key="sk-live-1234"),
        )


async def test_a_refresh_offers_what_the_provider_lists_and_seeds_its_rates(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _discovery(monkeypatch, "gpt-4o", "gpt-4o-mini")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10"), "gpt-4o-mini": ("0.15", "0.6")})

    result = await _service(async_db).refresh_models(user=owner, key_id=key_id)

    assert result.added == ["gpt-4o", "gpt-4o-mini"]
    assert result.count == 2
    assert await _offered(async_db, key_id) == {"gpt-4o": True, "gpt-4o-mini": True}

    rates = {row.model_key: row for row in await _organization_rates(async_db)}
    assert set(rates) == {"openai:gpt-4o", "openai:gpt-4o-mini"}
    assert all(row.origin == SEED_ORIGIN for row in rates.values())
    assert rates["openai:gpt-4o"].input_price_per_million == Decimal("2.5")
    assert rates["openai:gpt-4o"].effective_to is None


async def test_seeding_never_writes_to_the_deployment_price_list(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rule the whole design rests on.

    ``model_pricing`` carries no tenancy column, so a row there prices the model
    for every organization on the deployment. One organization adopting a model
    on its own credential must not move what another is billed.
    """
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _discovery(monkeypatch, "gpt-4o")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    before = await _deployment_rate_count(async_db)

    await _service(async_db).refresh_models(user=owner, key_id=key_id)

    assert await _deployment_rate_count(async_db) == before


async def test_a_model_nothing_prices_is_offered_but_not_served(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disabled until priced, so a model the pricing data has not caught up with
    cannot be billed at nothing."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _discovery(monkeypatch, "gpt-4o", "gpt-6-unreleased")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})

    await _service(async_db).refresh_models(user=owner, key_id=key_id)

    assert await _offered(async_db, key_id) == {"gpt-4o": True, "gpt-6-unreleased": False}


async def test_a_keys_row_counts_what_it_offers_and_what_serves(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The counts the Providers page shows, and the overlay a refusal is explained from."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    key_id = await _key(async_db, owner)
    fresh_id = await _key(async_db, owner, provider="anthropic", name="fresh")
    _discovery(monkeypatch, "gpt-4o", "gpt-6-unreleased")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})

    await _service(async_db).refresh_models(user=owner, key_id=key_id)

    listed = await OrgProviderKeyService(async_db).list_keys_for_user(user=owner)
    counts = {row.id: (row.offered_count, row.serving_count) for row in listed.data}
    assert counts == {key_id: (2, 1), fresh_id: (0, 0)}
    offer = cached_org_key_offer(workspace.id, "openai")
    assert offer is not None
    assert offer.key_name == "primary"
    assert offer.offered == {"gpt-4o": True, "gpt-6-unreleased": False}
    assert offer.restricted is None
    assert cached_org_key_offer(workspace.id, "anthropic") is None

    await OrgProviderKeyService(async_db).add_model_restriction_for_user(
        user=owner, workspace_id=workspace.id, key_id=key_id, model="gpt-6-unreleased"
    )
    narrowed = cached_org_key_offer(workspace.id, "openai")
    assert narrowed is not None
    assert narrowed.restricted == frozenset({"gpt-6-unreleased"})


async def test_a_provider_that_will_not_say_offers_nothing_and_says_why(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reported in the body, never as a status: the credential may still be right
    for dispatch, and models can be added by name."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _discovery(monkeypatch, error="the upstream refused the credential")

    result = await _service(async_db).refresh_models(user=owner, key_id=key_id)

    assert result.error == "the upstream refused the credential"
    assert result.added == []
    assert await _offered(async_db, key_id) == {}


async def test_a_refresh_never_unlists_a_model_the_provider_dropped(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Additive only: delisting is the serving switch's job, and an upstream
    hiccup must not empty a catalog."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10"), "gpt-4o-mini": ("0.15", "0.6")})
    _discovery(monkeypatch, "gpt-4o", "gpt-4o-mini")
    await _service(async_db).refresh_models(user=owner, key_id=key_id)

    _discovery(monkeypatch, "gpt-4o")
    result = await _service(async_db).refresh_models(user=owner, key_id=key_id)

    assert result.added == []
    assert set(await _offered(async_db, key_id)) == {"gpt-4o", "gpt-4o-mini"}


async def test_a_refresh_that_loses_the_race_to_an_offer_reports_what_it_landed(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10"), "gpt-4o-mini": ("0.15", "0.6")})
    dialed = False

    async def _stub(impl_name: str, **_: object) -> ProviderDiscovery:
        nonlocal dialed
        if not dialed:
            dialed = True
            # The name this pass still counts as new, offered by another request mid-dial.
            await OrgProviderKeyModelRepository(async_db).create_many(
                [OrgProviderKeyModel(organization_id=organization.id, org_provider_key_id=key_id, model="gpt-4o")]
            )
            await async_db.commit()
        return ProviderDiscovery(
            provider=impl_name,
            models=[
                Model(id=model, object="model", created=0, owned_by=impl_name) for model in ("gpt-4o", "gpt-4o-mini")
            ],
        )

    monkeypatch.setattr("gateway.services.providers._org_provider_model_service.test_provider_credentials", _stub)

    result = await _service(async_db).refresh_models(user=owner, key_id=key_id)

    assert result.added == ["gpt-4o-mini"]
    assert set(await _offered(async_db, key_id)) == {"gpt-4o", "gpt-4o-mini"}


async def test_adding_a_model_by_name_offers_it(async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})

    offered = await _service(async_db).add_model(user=owner, key_id=key_id, model="  gpt-4o  ")

    assert offered.model == "gpt-4o"
    assert offered.enabled is True
    assert offered.price_source == "defaults"

    with pytest.raises(OrgProviderModelAlreadyOfferedError):
        await _service(async_db).add_model(user=owner, key_id=key_id, model="gpt-4o")


async def test_the_unique_index_decides_a_racing_offer(async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch) -> None:
    """The pre-check races the insert, so the constraint is the real arbiter.

    Driven by making the pre-check answer "absent" for a model that is in fact
    already offered, which is the state a concurrent request leaves behind
    between the two. Without the translation the loser leaves with a 500 rather
    than the 409 it is.
    """
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    await _service(async_db).add_model(user=owner, key_id=key_id, model="gpt-4o")

    monkeypatch.setattr(
        "gateway.repositories.providers.OrgProviderKeyModelRepository.get_by_model",
        _none,
    )

    with pytest.raises(OrgProviderModelAlreadyOfferedError):
        await _service(async_db).add_model(user=owner, key_id=key_id, model="gpt-4o")


async def test_a_blank_model_name_is_refused(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)

    with pytest.raises(OrgProviderModelNameRequiredError):
        await _service(async_db).add_model(user=owner, key_id=key_id, model="   ")


# --------------------------------------------------------------------------- #
# Pricing provenance
# --------------------------------------------------------------------------- #


async def test_a_rate_the_admin_set_stops_following_the_community_default(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``origin`` is the whole provenance mechanism: a seeded rate moves with the
    dataset, and a chosen one never does again."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _discovery(monkeypatch, "gpt-4o")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    await _service(async_db).refresh_models(user=owner, key_id=key_id)

    # The dataset moves, and the seeded rate follows it.
    _defaults(monkeypatch, {"gpt-4o": ("3.0", "12")})
    result = await _service(async_db).refresh_pricing(user=owner, key_id=key_id)
    assert result.repriced == ["gpt-4o"]
    [stored] = await _organization_rates(async_db)
    assert stored.input_price_per_million == Decimal("3.0")
    assert stored.origin == SEED_ORIGIN
    # So settlement takes a charge the provider states over it (mozilla-ai/otari#3029).
    resolved = await resolve_model_pricing(
        async_db, "openai", "gpt-4o", as_of=stored.effective_from, organization_id=organization.id
    )
    assert resolved is not None and is_estimated_rate(resolved)

    # An admin chooses a rate, and the dataset stops reaching it.
    stored.input_price_per_million = Decimal("1.0")
    stored.origin = "api"
    await async_db.commit()
    _defaults(monkeypatch, {"gpt-4o": ("9.0", "30")})
    result = await _service(async_db).refresh_pricing(user=owner, key_id=key_id)

    assert result.repriced == []
    [stored] = await _organization_rates(async_db)
    assert stored.input_price_per_million == Decimal("1.0")
    resolved = await resolve_model_pricing(
        async_db, "openai", "gpt-4o", as_of=stored.effective_from, organization_id=organization.id
    )
    assert resolved is not None and not is_estimated_rate(resolved)


async def test_an_offered_model_says_what_its_rate_is_per(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every rate is stored per million, so a per-request rate of 2000 is $2 per
    1,000 calls and only its unit stops a reader taking it for a token price."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _discovery(monkeypatch, "rerank-v3.5")
    _defaults(monkeypatch, {"rerank-v3.5": ("2.0", "0")})
    await _service(async_db).refresh_models(user=owner, key_id=key_id)

    listed = await _service(async_db).list_models(user=owner, key_id=key_id)
    assert listed.data[0].unit == "token"

    [stored] = await _organization_rates(async_db)
    stored.input_price_per_million = Decimal("2000")
    stored.unit = "request"
    stored.origin = "api"
    await async_db.commit()

    listed = await _service(async_db).list_models(user=owner, key_id=key_id)
    assert listed.data[0].unit == "request"
    assert listed.data[0].input_price_per_million == 2000.0


async def test_each_offered_model_names_its_kind_and_the_list_shows_one_kind(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """models.dev names the kind; a model it does not know is ``unknown``, a kind of its own."""
    models_dev = parse_catalog_v2({"openai": {"models": {"gpt-4o": {"type": "chat"}, "dall-e-3": {"type": "image"}}}})
    monkeypatch.setattr(
        "gateway.services.providers._org_provider_model_service.cached_models_dev_catalog", lambda: models_dev
    )
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _discovery(monkeypatch, "gpt-4o", "dall-e-3", "mystery")
    await _service(async_db).refresh_models(user=owner, key_id=key_id)

    listed = await _service(async_db).list_models(user=owner, key_id=key_id)
    assert {model.model: model.type for model in listed.data} == {
        "dall-e-3": "image",
        "gpt-4o": "chat",
        "mystery": None,
    }
    assert listed.type_counts == {"image": 1, "chat": 1, "unknown": 1}

    images = await _service(async_db).list_models(user=owner, key_id=key_id, model_type="image")
    assert ([model.model for model in images.data], images.count) == (["dall-e-3"], 1)
    assert images.type_counts == listed.type_counts

    unknown = await _service(async_db).list_models(user=owner, key_id=key_id, model_type="unknown")
    assert [model.model for model in unknown.data] == ["mystery"]

    searched = await _service(async_db).list_models(user=owner, key_id=key_id, search="GPT")
    assert ([model.model for model in searched.data], searched.count) == (["gpt-4o"], 1)
    assert searched.type_counts == {"chat": 1}

    served = await _service(async_db).list_models(user=owner, key_id=key_id, enabled=True)
    withheld = await _service(async_db).list_models(user=owner, key_id=key_id, enabled=False)
    assert [model.model for model in served.data] == [model.model for model in listed.data if model.enabled]
    assert [model.model for model in withheld.data] == [model.model for model in listed.data if not model.enabled]
    assert withheld.count == len(withheld.data) > 0


async def test_replacing_a_rate_through_the_pricing_api_stops_a_refresh_moving_it(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bug this caught, driven through the surface an admin actually uses.

    The test above sets ``origin`` by hand, which proves the reseed rule but not
    that anything sets it. ``PUT /organizations/me/pricing/{id}`` is what an
    admin's rate edit goes through, and until it marked the row as chosen a
    refresh moved the rate straight back to the community default: the admin set
    a price, pressed Refresh pricing, and watched it revert.
    """
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _discovery(monkeypatch, "gpt-4o")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    await _service(async_db).refresh_models(user=owner, key_id=key_id)
    [seeded] = await _organization_rates(async_db)

    await OrganizationPricingService(async_db, GatewayConfig(), model_provider=None).replace_for_caller(
        owner,
        seeded.id,
        PricingOverrideInput(
            input_price_per_million=1.0,
            output_price_per_million=4.0,
            cache_read_price_per_million=None,
            cache_write_price_per_million=None,
            pricing_tiers=[],
            effective_from=seeded.effective_from,
            effective_to=None,
        ),
    )
    await async_db.commit()

    listed = await _service(async_db).list_models(user=owner, key_id=key_id)
    assert listed.data[0].price_source == "organization"

    result = await _service(async_db).refresh_pricing(user=owner, key_id=key_id)

    assert result.repriced == []
    [stored] = await _organization_rates(async_db)
    assert stored.input_price_per_million == Decimal("1.0")


async def test_a_default_that_left_the_dataset_leaves_the_stored_rate_alone(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _discovery(monkeypatch, "gpt-4o")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    await _service(async_db).refresh_models(user=owner, key_id=key_id)

    _defaults(monkeypatch, {})
    result = await _service(async_db).refresh_pricing(user=owner, key_id=key_id)

    assert result.repriced == []
    [stored] = await _organization_rates(async_db)
    assert stored.input_price_per_million == Decimal("2.5")


async def test_refreshing_pricing_serves_a_model_the_dataset_has_caught_up_with(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reason Refresh pricing exists as its own action: a model that arrived
    disabled because nothing priced it is exactly what an admin presses it for."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _discovery(monkeypatch, "gpt-6-unreleased")
    _defaults(monkeypatch, {})
    await _service(async_db).refresh_models(user=owner, key_id=key_id)
    assert await _offered(async_db, key_id) == {"gpt-6-unreleased": False}

    _defaults(monkeypatch, {"gpt-6-unreleased": ("4.0", "16")})
    result = await _service(async_db).refresh_pricing(user=owner, key_id=key_id)

    assert result.repriced == ["gpt-6-unreleased"]
    assert await _offered(async_db, key_id) == {"gpt-6-unreleased": True}


async def test_an_unchanged_default_is_not_repriced(async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compared at the rate column's own scale, so a stored value that has been
    through it and a freshly resolved one that has not still compare equal."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _discovery(monkeypatch, "gpt-4o")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    await _service(async_db).refresh_models(user=owner, key_id=key_id)

    result = await _service(async_db).refresh_pricing(user=owner, key_id=key_id)

    assert result.repriced == []


async def test_a_deployment_priced_model_is_offered_without_a_seeded_rate(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The deployment's list already answers, so seeding would add a tenant rate
    nobody asked for and hide the rung it came from."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    async_db.add(
        ModelPricing(
            model_key="openai:gpt-4o",
            input_price_per_million=Decimal("1.0"),
            output_price_per_million=Decimal("4.0"),
            pricing_tiers=[],
            unit="token",
            origin="api",
        )
    )
    await async_db.commit()
    _discovery(monkeypatch, "gpt-4o")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})

    await _service(async_db).refresh_models(user=owner, key_id=key_id)

    assert await _organization_rates(async_db) == []
    assert await _offered(async_db, key_id) == {"gpt-4o": True}
    listed = await _service(async_db).list_models(user=owner, key_id=key_id)
    assert [(row.model, row.price_source) for row in listed.data] == [("gpt-4o", "deployment")]


# --------------------------------------------------------------------------- #
# The serving switch
# --------------------------------------------------------------------------- #


async def test_the_switch_reaches_dispatch_through_the_overlay_cache(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The catalog and the inference gate must not disagree about one model, so
    the switch feeds the same allow-list a workspace restriction does."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    key_id = await _key(async_db, owner)
    await OrgProviderKeyService(async_db).set_org_default_for_user(user=owner, key_id=key_id)
    _discovery(monkeypatch, "gpt-4o", "gpt-4o-mini")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10"), "gpt-4o-mini": ("0.15", "0.6")})
    await _service(async_db).refresh_models(user=owner, key_id=key_id)

    await refresh_org_provider_cache(async_db)
    assert cached_org_model_restriction(workspace.id, "openai") == ["gpt-4o", "gpt-4o-mini"]

    listed = await _service(async_db).list_models(user=owner, key_id=key_id)
    mini = next(row for row in listed.data if row.model == "gpt-4o-mini")
    await _service(async_db).set_model_enabled(user=owner, key_id=key_id, model_id=mini.id, enabled=False)

    assert cached_org_model_restriction(workspace.id, "openai") == ["gpt-4o"]


async def test_switching_every_model_off_serves_none_rather_than_all(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The asymmetry worth a test of its own: absent means unnarrowed and empty
    means deny-all, so an organization that withdrew everything must not read as
    one that never narrowed anything."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    key_id = await _key(async_db, owner)
    await OrgProviderKeyService(async_db).set_org_default_for_user(user=owner, key_id=key_id)
    _discovery(monkeypatch, "gpt-4o")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    await _service(async_db).refresh_models(user=owner, key_id=key_id)
    listed = await _service(async_db).list_models(user=owner, key_id=key_id)

    await _service(async_db).set_model_enabled(user=owner, key_id=key_id, model_id=listed.data[0].id, enabled=False)

    assert cached_org_model_restriction(workspace.id, "openai") == []


async def test_a_key_that_offers_nothing_stays_unnarrowed(async_db: AsyncSession) -> None:
    """The backward-compatible arm: a key nobody has refreshed keeps reaching
    every model its provider serves."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    key_id = await _key(async_db, owner)
    await OrgProviderKeyService(async_db).set_org_default_for_user(user=owner, key_id=key_id)

    await refresh_org_provider_cache(async_db)

    assert cached_org_model_restriction(workspace.id, "openai") is None


async def test_removing_a_model_keeps_its_rate(async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch) -> None:
    """Usage settled against that rate, and a model offered again should find it
    where it was left rather than reverting to a default unannounced."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _discovery(monkeypatch, "gpt-4o", "gpt-4o-mini")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10"), "gpt-4o-mini": ("0.15", "0.6")})
    await _service(async_db).refresh_models(user=owner, key_id=key_id)
    listed = await _service(async_db).list_models(user=owner, key_id=key_id)
    removed = next(row for row in listed.data if row.model == "gpt-4o")

    await _service(async_db).remove_model(user=owner, key_id=key_id, model_id=removed.id)

    assert await _offered(async_db, key_id) == {"gpt-4o-mini": True}
    assert sorted(row.model_key for row in await _organization_rates(async_db)) == [
        "openai:gpt-4o",
        "openai:gpt-4o-mini",
    ]


async def test_two_removals_at_once_leave_the_key_one_model(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    owner_id = owner.id
    key_id = await _key(async_db, owner)
    _discovery(monkeypatch, "gpt-4o", "gpt-4o-mini")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10"), "gpt-4o-mini": ("0.15", "0.6")})
    await _service(async_db).refresh_models(user=owner, key_id=key_id)
    model_ids = [row.id for row in (await _service(async_db).list_models(user=owner, key_id=key_id)).data]
    await async_db.commit()
    counted = OrgProviderKeyModelRepository.names_for_key

    async def _slow_count(self: OrgProviderKeyModelRepository, org_provider_key_id: uuid.UUID) -> set[str]:
        names = await counted(self, org_provider_key_id)
        # Long enough for the other removal to count too, if nothing holds it back.
        await asyncio.sleep(0.3)
        return names

    monkeypatch.setattr(OrgProviderKeyModelRepository, "names_for_key", _slow_count)

    async def _remove(model_id: uuid.UUID) -> None:
        async with AsyncSession(async_db.bind, expire_on_commit=False) as session:
            user = await session.get_one(User, owner_id)
            await _service(session).remove_model(user=user, key_id=key_id, model_id=model_id)

    outcomes = await asyncio.gather(*(_remove(model_id) for model_id in model_ids), return_exceptions=True)

    assert sorted(type(outcome).__name__ for outcome in outcomes) == ["NoneType", "OrgProviderLastModelError"]
    assert len(await _offered(async_db, key_id)) == 1


async def test_removing_the_last_model_is_refused_because_it_would_widen_the_key(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Absent rows mean unnarrowed, so emptying the list is not "serve nothing":
    it returns the key to reaching everything its provider does, which is the
    opposite of what pressing "stop offering" reads as."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    # Read before the refusal below. The unit of work rolls back when the error
    # leaves its block, which expires every instance in the session, and reading
    # an expired attribute back is a lazy load the async session cannot run.
    workspace_id = workspace.id
    key_id = await _key(async_db, owner)
    await OrgProviderKeyService(async_db).set_org_default_for_user(user=owner, key_id=key_id)
    _discovery(monkeypatch, "gpt-4o")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    await _service(async_db).refresh_models(user=owner, key_id=key_id)
    listed = await _service(async_db).list_models(user=owner, key_id=key_id)

    with pytest.raises(OrgProviderLastModelError):
        await _service(async_db).remove_model(user=owner, key_id=key_id, model_id=listed.data[0].id)

    assert await _offered(async_db, key_id) == {"gpt-4o": True}
    assert cached_org_model_restriction(workspace_id, "openai") == ["gpt-4o"]


async def test_serving_a_model_nothing_prices_is_refused(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other half of disabled-until-priced. The offer path records such a
    model unserved so it cannot be billed at nothing; the switch must not be a
    way straight past that."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _discovery(monkeypatch, "gpt-6-unreleased")
    _defaults(monkeypatch, {})
    await _service(async_db).refresh_models(user=owner, key_id=key_id)
    listed = await _service(async_db).list_models(user=owner, key_id=key_id)
    assert listed.data[0].enabled is False

    with pytest.raises(OrgProviderModelUnpricedError):
        await _service(async_db).set_model_enabled(user=owner, key_id=key_id, model_id=listed.data[0].id, enabled=True)

    assert await _offered(async_db, key_id) == {"gpt-6-unreleased": False}


async def test_adding_an_unpriced_model_by_name_offers_it_switched_off(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The by-name path offers through the same rule as discovery: no rate, no serving."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _defaults(monkeypatch, {})

    offered = await _service(async_db).add_model(user=owner, key_id=key_id, model="rerank-v3.5")

    assert offered.enabled is False
    assert await _offered(async_db, key_id) == {"rerank-v3.5": False}


# --------------------------------------------------------------------------- #
# A stored place name is never dialed
# --------------------------------------------------------------------------- #


async def test_a_stored_breakout_place_is_never_dialed_on_refresh(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A key saved before the shape check keeps its row. Vertex builds the host
    from the location and authenticates with the deployment's own credential, so
    a stored ``evil.example/`` must not reach a client on either surface, and the
    error must not say what was stored."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner, provider="vertexai")

    dialed: list[object] = []

    async def _dial(*_args: object, **kwargs: object) -> ProviderDiscovery:
        dialed.append(kwargs.get("client_args"))
        return ProviderDiscovery(provider="vertexai", models=[])

    monkeypatch.setattr("gateway.services.providers._org_provider_model_service.test_provider_credentials", _dial)
    await async_db.execute(
        update(OrgProviderKey)
        .where(col(OrgProviderKey.id) == key_id)
        .values(encrypted_client_args=encrypt_mapping({"location": "evil.example/"}))
    )
    await async_db.commit()

    refreshed = await _service(async_db).refresh_models(user=owner, key_id=key_id)
    available = await _service(async_db).available_models(user=owner, key_id=key_id)

    assert dialed == []
    assert refreshed.error is not None
    assert "evil.example" not in refreshed.error
    assert available.models == []
    assert available.error is not None
    assert "evil.example" not in available.error


async def test_a_vertex_key_is_never_dialed_on_the_deployments_google_identity(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Vertex authenticates with the deployment's Application Default Credentials
    and ignores the key's own, so listing its models would call the project the
    key names as the deployment."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner, provider="vertexai")

    dialed: list[object] = []

    async def _dial(*_args: object, **kwargs: object) -> ProviderDiscovery:
        dialed.append(kwargs.get("client_args"))
        return ProviderDiscovery(provider="vertexai", models=[])

    monkeypatch.setattr("gateway.services.providers._org_provider_model_service.test_provider_credentials", _dial)
    await async_db.execute(
        update(OrgProviderKey)
        .where(col(OrgProviderKey.id) == key_id)
        .values(encrypted_client_args=encrypt_mapping({"project": "tenant-project", "location": "us-central1"}))
    )
    await async_db.commit()

    refreshed = await _service(async_db).refresh_models(user=owner, key_id=key_id)
    available = await _service(async_db).available_models(user=owner, key_id=key_id)

    assert dialed == []
    assert refreshed.error is not None
    assert available.error is not None


async def test_an_undecryptable_vertex_key_says_no_key_can_serve_it(async_db: AsyncSession) -> None:
    """Re-entering the credential cannot make a Vertex key usable, so the answer must not ask for it."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner, provider="vertexai")
    await async_db.execute(
        update(OrgProviderKey).where(col(OrgProviderKey.id) == key_id).values(encrypted_client_args="not-a-sealed-box")
    )
    await async_db.commit()

    refreshed = await _service(async_db).refresh_models(user=owner, key_id=key_id)
    available = await _service(async_db).available_models(user=owner, key_id=key_id)

    for error in (refreshed.error, available.error):
        assert error is not None
        assert "hosted provider" in error
        assert "Re-enter" not in error


async def test_a_vertex_anthropic_key_is_never_dispatched_on_the_deployments_google_identity(
    async_db: AsyncSession,
) -> None:
    """A stored API key counted as a credential, so the call went out, and the
    SDK ignored the key and signed it with the deployment's Application Default
    Credentials for the project the tenant named."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    created = await OrgProviderKeyService(async_db).create_key_for_user(
        user=owner,
        request=OrgProviderKeyCreateRequest(
            provider="vertexaianthropic",
            name="vertex",
            api_key="not-a-google-credential",
            client_args={"project_id": "tenant-project", "region": "us-east5"},
        ),
    )
    await OrgProviderKeyService(async_db).set_org_default_for_user(user=owner, key_id=created.id)

    await refresh_org_provider_cache(async_db)

    config = GatewayConfig()
    kwargs = get_provider_kwargs(config, LLMProvider.VERTEXAIANTHROPIC, workspace_id=workspace.id)
    assert cached_org_provider_kwargs(workspace.id, "vertexaianthropic") is None
    assert missing_declared_credential(config, "vertexaianthropic", LLMProvider.VERTEXAIANTHROPIC, kwargs) is not None


async def test_a_stored_breakout_region_is_refused_at_save(async_db: AsyncSession) -> None:
    """The refresh surface keeps a stored row out of a client. The save surface
    stops the value being stored in the first place."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")

    with pytest.raises(OrgProviderKeyClientArgsUnshapedError, match="region_name is letters and digits"):
        await OrgProviderKeyService(async_db).create_key_for_user(
            user=owner,
            request=OrgProviderKeyCreateRequest(
                provider="bedrock",
                name="aws",
                client_args={"region_name": "evil.example/", "aws_access_key_id": "AKIAIOSFODNN7EXAMPLE"},
            ),
        )


async def test_a_stored_bedrock_region_is_still_served(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")

    created = await OrgProviderKeyService(async_db).create_key_for_user(
        user=owner,
        request=OrgProviderKeyCreateRequest(
            provider="bedrock", name="aws", client_args={"region_name": "us-gov-west-1"}
        ),
    )

    assert (created.client_args or {})["region_name"] == "us-gov-west-1"


# --------------------------------------------------------------------------- #
# require_pricing off
# --------------------------------------------------------------------------- #


async def test_with_require_pricing_off_an_unpriced_model_is_offered_switched_on(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disabled-until-priced is how require_pricing reaches an organization's
    key. With the setting off the deployment serves unpriced traffic by choice,
    so a model nothing prices is offered serving, and a priced one is seeded as
    before."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    key_id = await _key(async_db, owner)
    await OrgProviderKeyService(async_db).set_org_default_for_user(user=owner, key_id=key_id)
    _discovery(monkeypatch, "gpt-4o", "gpt-6-unreleased")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})

    await _service(async_db, require_pricing=False).refresh_models(user=owner, key_id=key_id)

    assert await _offered(async_db, key_id) == {"gpt-4o": True, "gpt-6-unreleased": True}
    assert {rate.model_key for rate in await _organization_rates(async_db)} == {"openai:gpt-4o"}
    assert cached_org_model_restriction(workspace.id, "openai") == ["gpt-4o", "gpt-6-unreleased"]


async def test_with_require_pricing_off_adding_an_unpriced_model_by_name_serves_it(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner, provider="cohere")
    _defaults(monkeypatch, {})

    offered = await _service(async_db, require_pricing=False).add_model(user=owner, key_id=key_id, model="rerank-v3.5")

    assert offered.enabled is True
    assert offered.price_source is None
    assert await _offered(async_db, key_id) == {"rerank-v3.5": True}


async def test_with_require_pricing_off_a_refresh_leaves_an_administrator_s_switch_off(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offered on while unpriced, so off can only be an administrator's choice,
    and a rate arriving later must not overrule it."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _discovery(monkeypatch, "gpt-6-unreleased")
    _defaults(monkeypatch, {})
    service = _service(async_db, require_pricing=False)
    await service.refresh_models(user=owner, key_id=key_id)
    listed = await service.list_models(user=owner, key_id=key_id)
    assert listed.data[0].enabled is True
    await service.set_model_enabled(user=owner, key_id=key_id, model_id=listed.data[0].id, enabled=False)

    _defaults(monkeypatch, {"gpt-6-unreleased": ("4.0", "16")})
    result = await service.refresh_pricing(user=owner, key_id=key_id)

    assert result.repriced == ["gpt-6-unreleased"]
    assert await _offered(async_db, key_id) == {"gpt-6-unreleased": False}


async def test_with_require_pricing_off_the_switch_accepts_an_unpriced_model(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row that arrived disabled while the setting was on can be turned on
    once it is off, because the dispatch gate reads the same setting and would
    serve it. Turning the setting back on leaves the row as it is: the switch
    refuses only the transition, the way it always has."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    key_id = await _key(async_db, owner)
    await OrgProviderKeyService(async_db).set_org_default_for_user(user=owner, key_id=key_id)
    _discovery(monkeypatch, "gpt-6-unreleased")
    _defaults(monkeypatch, {})
    await _service(async_db).refresh_models(user=owner, key_id=key_id)
    listed = await _service(async_db).list_models(user=owner, key_id=key_id)
    assert listed.data[0].enabled is False
    assert cached_org_model_restriction(workspace.id, "openai") == []

    updated = await _service(async_db, require_pricing=False).set_model_enabled(
        user=owner, key_id=key_id, model_id=listed.data[0].id, enabled=True
    )

    assert updated.enabled is True
    assert await _offered(async_db, key_id) == {"gpt-6-unreleased": True}
    assert cached_org_model_restriction(workspace.id, "openai") == ["gpt-6-unreleased"]

    # Off and on again under the default: the row stays served, and only a
    # fresh "on" is refused.
    off = await _service(async_db).set_model_enabled(
        user=owner, key_id=key_id, model_id=listed.data[0].id, enabled=False
    )
    assert off.enabled is False
    with pytest.raises(OrgProviderModelUnpricedError):
        await _service(async_db).set_model_enabled(user=owner, key_id=key_id, model_id=listed.data[0].id, enabled=True)


async def test_switching_a_model_off_is_never_refused(async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch) -> None:
    """The guard above is one-directional on purpose: a row that reached the
    served state some other way still has to be withdrawable."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _discovery(monkeypatch, "gpt-4o", "gpt-4o-mini")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10"), "gpt-4o-mini": ("0.15", "0.6")})
    await _service(async_db).refresh_models(user=owner, key_id=key_id)
    listed = await _service(async_db).list_models(user=owner, key_id=key_id)
    # The rate goes away underneath it, which is the state the guard refuses to
    # enter and must not refuse to leave.
    _defaults(monkeypatch, {})
    for row in await _organization_rates(async_db):
        await async_db.delete(row)
    await async_db.commit()

    updated = await _service(async_db).set_model_enabled(
        user=owner, key_id=key_id, model_id=listed.data[0].id, enabled=False
    )

    assert updated.enabled is False


# --------------------------------------------------------------------------- #
# Authorization
# --------------------------------------------------------------------------- #


async def test_a_plain_member_may_not_read_the_offered_models(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    member = await _member(async_db, organization, role="member", full_name="Member")
    key_id = await _key(async_db, owner)

    with pytest.raises(NotAuthorizedError):
        await _service(async_db).list_models(user=member, key_id=key_id)


async def test_another_organizations_key_is_not_found_rather_than_forbidden(async_db: AsyncSession) -> None:
    """Scoped rather than checked afterward, so an id from elsewhere is
    indistinguishable from one that does not exist."""
    acme = await _organization(async_db, slug="acme")
    other = await _organization(async_db, slug="other")
    acme_owner = await _member(async_db, acme, role="owner", full_name="Acme Owner")
    other_owner = await _member(async_db, other, role="owner", full_name="Other Owner")
    key_id = await _key(async_db, acme_owner)

    with pytest.raises(OrgProviderKeyNotFoundError):
        await _service(async_db).list_models(user=other_owner, key_id=key_id)


async def test_a_model_from_another_key_is_not_found(async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    first = await _key(async_db, owner, name="first")
    second = await _key(async_db, owner, provider="anthropic", name="second")
    _discovery(monkeypatch, "gpt-4o")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    await _service(async_db).refresh_models(user=owner, key_id=first)
    listed = await _service(async_db).list_models(user=owner, key_id=first)

    with pytest.raises(OrgProviderModelNotFoundError):
        await _service(async_db).set_model_enabled(user=owner, key_id=second, model_id=listed.data[0].id, enabled=False)


async def test_no_response_carries_key_material(async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch) -> None:
    """The invariant this whole surface inherits: a stored credential is named by
    its last four characters and never by its value."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _discovery(monkeypatch, "gpt-4o")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})

    refreshed = await _service(async_db).refresh_models(user=owner, key_id=key_id)
    listed = await _service(async_db).list_models(user=owner, key_id=key_id)
    available = await _service(async_db).available_models(user=owner, key_id=key_id)

    for payload in (refreshed, listed, available):
        assert "sk-live-1234" not in payload.model_dump_json()


async def _key_with_unreadable_endpoint_auth(db: AsyncSession, owner: User) -> uuid.UUID:
    """A key whose stored endpoint credential names a method this build cannot read."""
    created = await OrgProviderKeyService(db).create_key_for_user(
        user=owner,
        request=OrgProviderKeyCreateRequest(
            provider="openai",
            name="proxied",
            api_key="sk-live-1234",
            api_base="https://example.com/v1",
            slug="proxied",
            endpoint_auth=EndpointAuthRequest(
                method=EndpointAuthMethod.STATIC_HEADER,
                header_name="Fastly-Key",
                secret="edge-s3cret",
                expires_at=datetime.now(UTC) + timedelta(days=30),
            ),
        ),
    )
    await db.execute(
        update(OrgProviderKey).where(col(OrgProviderKey.id) == created.id).values(endpoint_auth_method="mtls")
    )
    return created.id


async def test_discovery_refuses_a_key_whose_endpoint_credential_it_cannot_send(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dialing without the header asks the address a different question from the one dispatch asks.

    An address that answers the API key alone would then list models for a key
    that serves nothing.
    """
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key_with_unreadable_endpoint_auth(async_db, owner)
    dialed = False

    async def _stub(impl_name: str, **_: object) -> ProviderDiscovery:
        nonlocal dialed
        dialed = True
        return ProviderDiscovery(
            provider=impl_name, models=[Model(id="gpt-4o", object="model", created=0, owned_by=impl_name)]
        )

    monkeypatch.setattr("gateway.services.providers._org_provider_model_service.test_provider_credentials", _stub)

    available = await _service(async_db).available_models(user=owner, key_id=key_id)

    assert dialed is False
    assert available.models == []
    assert available.error is not None


# --------------------------------------------------------------------------- #
# Writes that overlap
# --------------------------------------------------------------------------- #


def _listing(*models: str) -> ProviderDiscovery:
    return ProviderDiscovery(
        provider="openai", models=[Model(id=model, object="model", created=0, owned_by="openai") for model in models]
    )


async def _in_another_session[T](
    db: AsyncSession, owner: User, change: Callable[[OrgProviderModelService, User], Awaitable[T]]
) -> T:
    """Apply ``change`` as another request would, on a session of its own."""
    async with AsyncSession(db.bind, expire_on_commit=False) as session:
        user = await session.get_one(User, owner.id)
        return await change(_service(session), user)


@pytest.mark.parametrize(("other", "expected"), [("add", OrgProviderModelAlreadyOfferedError), ("refresh", type(None))])
async def test_a_second_write_of_a_model_waits_for_the_refresh_offering_it(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch, other: str, expected: type
) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _discovery(monkeypatch, "gpt-4o")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    second: list[asyncio.Task[object]] = []

    async def _other(service: OrgProviderModelService, user: User) -> None:
        if other == "add":
            await service.add_model(user=user, key_id=key_id, model="gpt-4o")
        else:
            await service.refresh_models(user=user, key_id=key_id)

    async def _refresh(service: OrgProviderModelService, user: User) -> None:
        offer = service._offer

        async def _start_the_other_then_offer(**kwargs: Any) -> Sequence[OrgProviderKeyModel]:
            second.append(asyncio.create_task(_in_another_session(async_db, owner, _other)))
            # Long enough for it to reach the key's lock, or its insert when nothing locks.
            await asyncio.wait(second, timeout=1)
            return await offer(**kwargs)

        monkeypatch.setattr(service, "_offer", _start_the_other_then_offer)
        await service.refresh_models(user=user, key_id=key_id)

    await _in_another_session(async_db, owner, _refresh)
    [outcome] = await asyncio.gather(*second, return_exceptions=True)

    assert type(outcome) is expected
    assert await _offered(async_db, key_id) == {"gpt-4o": True}


@pytest.mark.parametrize(
    ("write", "deleted_at"), [("refresh", "dial"), ("refresh", "lock"), ("add", "lock"), ("remove", "lock")]
)
async def test_a_write_on_a_key_deleted_under_it_is_not_found(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch, write: str, deleted_at: str
) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _discovery(monkeypatch, "gpt-4o")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    offered = await _service(async_db).add_model(user=owner, key_id=key_id, model="gpt-4o-mini")

    async def _delete(service: OrgProviderModelService, user: User) -> None:
        await service.provider_keys.archive_key_for_user(user=user, key_id=key_id)
        await service.delete_key(user=user, key_id=key_id)

    async def _write(service: OrgProviderModelService, user: User) -> None:
        lock, dial = service.keys.lock, service._dial

        async def _delete_then_lock(locked: uuid.UUID) -> bool:
            await _in_another_session(async_db, owner, _delete)
            return await lock(locked)

        async def _delete_then_dial(*args: Any, **kwargs: Any) -> ProviderDiscovery:
            await _in_another_session(async_db, owner, _delete)
            return await dial(*args, **kwargs)

        if deleted_at == "lock":
            monkeypatch.setattr(service.keys, "lock", _delete_then_lock)
        else:
            monkeypatch.setattr(service, "_dial", _delete_then_dial)
        if write == "refresh":
            await service.refresh_models(user=user, key_id=key_id)
        elif write == "add":
            await service.add_model(user=user, key_id=key_id, model="gpt-4o")
        else:
            await service.remove_model(user=user, key_id=key_id, model_id=offered.id)

    with pytest.raises(OrgProviderKeyNotFoundError):
        await _in_another_session(async_db, owner, _write)


async def test_a_refresh_keeps_a_rate_an_admin_set_while_it_looked_up_defaults(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _discovery(monkeypatch, "gpt-4o")
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})
    await _service(async_db).refresh_models(user=owner, key_id=key_id)
    [seeded] = await _organization_rates(async_db)
    await async_db.commit()
    _defaults(monkeypatch, {"gpt-4o": ("3", "12")})

    async def _set_by_an_admin(service: OrgProviderModelService, user: User) -> None:
        await service.org_pricing.replace_for_caller(
            user,
            seeded.id,
            PricingOverrideInput(
                input_price_per_million=7,
                output_price_per_million=9,
                cache_read_price_per_million=None,
                cache_write_price_per_million=None,
                pricing_tiers=[],
                effective_from=seeded.effective_from,
                effective_to=None,
            ),
        )
        await service.org_pricing.db.commit()

    async def _refresh(service: OrgProviderModelService, user: User) -> list[str]:
        defaults_for = service._defaults_for

        async def _change_then_look_up(prefix: str, models: Sequence[str]) -> dict[str, ModelPricing]:
            await _in_another_session(async_db, owner, _set_by_an_admin)
            return await defaults_for(prefix, models)

        monkeypatch.setattr(service, "_defaults_for", _change_then_look_up)
        return (await service.refresh_pricing(user=user, key_id=key_id)).repriced

    assert await _in_another_session(async_db, owner, _refresh) == []
    async_db.expire_all()
    [rate] = await _organization_rates(async_db)
    assert (rate.input_price_per_million, rate.output_price_per_million, rate.origin) == (Decimal(7), Decimal(9), "api")


async def test_two_refreshes_at_once_both_count_what_the_key_offers(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    key_id = await _key(async_db, owner)
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10"), "gpt-4o-mini": ("0.15", "0.6")})
    faster: list[int] = []

    async def _faster(service: OrgProviderModelService, user: User) -> int:
        async def _dial(*_args: object, **_kwargs: object) -> ProviderDiscovery:
            return _listing("gpt-4o")

        monkeypatch.setattr(service, "_dial", _dial)
        return (await service.refresh_models(user=user, key_id=key_id)).count

    async def _slower(service: OrgProviderModelService, user: User) -> int:
        async def _dial(*_args: object, **_kwargs: object) -> ProviderDiscovery:
            faster.append(await _in_another_session(async_db, owner, _faster))
            return _listing("gpt-4o", "gpt-4o-mini")

        monkeypatch.setattr(service, "_dial", _dial)
        return (await service.refresh_models(user=user, key_id=key_id)).count

    slower = await _in_another_session(async_db, owner, _slower)

    assert faster == [1]
    assert slower == len(await _offered(async_db, key_id)) == 2


@pytest.mark.parametrize("api_base", ["https://1.1.1.1/v1", "https://8.8.8.8/v1"], ids=["address", "credential"])
async def test_a_refresh_dialed_before_the_key_moved_offers_nothing(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch, api_base: str
) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    created = await OrgProviderKeyService(async_db).create_key_for_user(
        user=owner,
        request=OrgProviderKeyCreateRequest(
            provider="openai", name="primary", api_key="sk-live-1234", api_base="https://8.8.8.8/v1"
        ),
    )
    key_id = created.id
    _defaults(monkeypatch, {"gpt-4o": ("2.5", "10")})

    async def _move(service: OrgProviderModelService, user: User) -> None:
        await service.provider_keys.update_key_for_user(
            user=user,
            key_id=key_id,
            request=OrgProviderKeyUpdateRequest(api_base=api_base, api_key="sk-live-moved-4321"),
        )

    async def _refresh(service: OrgProviderModelService, user: User) -> OrgProviderModelsRefreshPublic:
        async def _dial(*_args: object, **_kwargs: object) -> ProviderDiscovery:
            await _in_another_session(async_db, owner, _move)
            return _listing("gpt-4o")

        monkeypatch.setattr(service, "_dial", _dial)
        return await service.refresh_models(user=user, key_id=key_id)

    outcome = await _in_another_session(async_db, owner, _refresh)

    assert outcome.added == []
    assert outcome.error is not None and "changed while" in outcome.error
    assert await _offered(async_db, key_id) == {}


async def test_a_key_that_moves_while_it_is_being_added_is_still_answered(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    owner_id = owner.id
    await async_db.commit()
    recorded: list[dict[str, Any]] = []

    class _Growth(NullGrowthSignalAdapter):
        async def record_action(self, **kwargs: Any) -> None:
            recorded.append(kwargs)

    async def _move(service: OrgProviderModelService, user: User) -> None:
        [key_id] = (await async_db.execute(select(col(OrgProviderKey.id)))).scalars().all()
        await service.provider_keys.update_key_for_user(
            user=user, key_id=key_id, request=OrgProviderKeyUpdateRequest(api_key="sk-live-moved-4321")
        )

    async def _add(service: OrgProviderModelService, user: User) -> OrgProviderKeyPublic:
        async def _dial(*_args: object, **_kwargs: object) -> ProviderDiscovery:
            await _in_another_session(async_db, owner, _move)
            return _listing("gpt-4o")

        monkeypatch.setattr(service, "_dial", _dial)
        return await service.add_provider_key(
            user=user,
            request=OrgProviderKeyCreateRequest(provider="openai", name="primary", api_key="sk-live-1234"),
            growth=_Growth(None),
            background_tasks=BackgroundTasks(),
        )

    created = await _in_another_session(async_db, owner, _add)

    assert await _offered(async_db, created.id) == {}
    assert [(call["user_id"], call["organization_id"]) for call in recorded] == [(owner_id, created.organization_id)]
