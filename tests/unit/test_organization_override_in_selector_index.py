"""An organization's price override stays on a selector the deployment already prices."""

import asyncio
import uuid
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from sqlalchemy import delete, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel, col

import gateway.models  # noqa: F401  (registers every table on the shared metadata)
from gateway.core.config import GatewayConfig
from gateway.models.pricing import ModelPricing, OrganizationModelPricing
from gateway.models.provider_keys import OrgProviderKey, OrgProviderKeyModel
from gateway.models.tenancy import Organization, Workspace
from gateway.services import pricing_service, selector_index_service
from gateway.services.catalog import (
    OrganizationSelectors,
    build_organization_selectors,
    current_selector_index,
    offering_input_rate,
    reset_selector_index,
)
from gateway.services.model_identity import ModelIdentity, OfferingSeed, group_offerings
from gateway.services.providers import _hosted_name_index as hosted_name_index
from gateway.services.selector_index_service import (
    _DeploymentCatalog,
    _identities,
    _names,
    _row,
    forget_selector_index,
    rebuild_selector_index,
)


def test_organization_override_rate_reaches_the_selector_index(tmp_path: Path) -> None:
    async def main() -> None:
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'overrides.db'}")
        try:
            async with engine.begin() as conn:
                await conn.run_sync(SQLModel.metadata.create_all)
            sessions = async_sessionmaker(engine, expire_on_commit=False)
            org_id = uuid.uuid4()
            workspace_id = uuid.uuid4()
            key_id = uuid.uuid4()
            now = datetime.now(UTC)
            async with sessions() as session:
                session.add(Organization(id=org_id, name="Acme", slug="acme"))
                session.add(Workspace(id=workspace_id, organization_id=org_id, name="default"))
                session.add(
                    OrgProviderKey(
                        id=key_id,
                        organization_id=org_id,
                        provider="openai",
                        name="acme-openai",
                        api_base="https://api.example.com/v1",
                    )
                )
                session.add(
                    OrgProviderKeyModel(
                        organization_id=org_id,
                        org_provider_key_id=key_id,
                        model="gpt-4o",
                        enabled=True,
                    )
                )
                session.add(
                    ModelPricing(
                        model_key="openai:gpt-4o",
                        effective_at=now,
                        input_price_per_million=Decimal("2.50"),
                        output_price_per_million=Decimal("10.00"),
                    )
                )
                session.add(
                    OrganizationModelPricing(
                        organization_id=org_id,
                        model_key="openai:gpt-4o",
                        effective_from=now,
                        input_price_per_million=Decimal("1.00"),
                        output_price_per_million=Decimal("4.00"),
                        origin="api",
                    )
                )
                await session.commit()

            config = GatewayConfig(
                master_key="k",
                providers={},
                model_discovery=False,
                models_dev_metadata=False,
            )
            reset_selector_index()
            try:
                async with sessions() as session:
                    await rebuild_selector_index(session, config, model_provider=None)
                assert offering_input_rate("openai:gpt-4o", organization_id=org_id) == 1.0
            finally:
                reset_selector_index()
        finally:
            await engine.dispose()

    asyncio.run(main())


def test_a_rebuild_carries_an_unchanged_view_over_and_replaces_one_whose_inputs_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = GatewayConfig(master_key="k", providers={}, model_discovery=False, models_dev_metadata=False)

    async def main() -> None:
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'reuse.db'}")
        try:
            async with engine.begin() as conn:
                await conn.run_sync(SQLModel.metadata.create_all)
            now = datetime.now(UTC)
            acme, globex = uuid.uuid4(), uuid.uuid4()
            async with async_sessionmaker(engine, expire_on_commit=False)() as session:
                for organization_id, name in ((acme, "acme"), (globex, "globex")):
                    key_id = uuid.uuid4()
                    session.add_all(
                        [
                            Organization(id=organization_id, name=name, slug=name),
                            Workspace(id=uuid.uuid4(), organization_id=organization_id, name="default"),
                            OrgProviderKey(
                                id=key_id,
                                organization_id=organization_id,
                                provider="openai",
                                name=name,
                                api_base="https://api.example.com/v1",
                            ),
                            *(
                                OrgProviderKeyModel(
                                    organization_id=organization_id,
                                    org_provider_key_id=key_id,
                                    model=model,
                                    enabled=True,
                                )
                                for model in ("gpt-4o", "gpt-4o-mini")
                            ),
                            OrganizationModelPricing(
                                organization_id=organization_id,
                                model_key="openai:gpt-4o",
                                effective_from=now,
                                input_price_per_million=Decimal("1.00"),
                                output_price_per_million=Decimal("4.00"),
                                origin="api",
                            ),
                        ]
                    )
                session.add_all(
                    ModelPricing(
                        model_key=model_key,
                        effective_at=now,
                        input_price_per_million=Decimal("2.50"),
                        output_price_per_million=Decimal("10.00"),
                    )
                    for model_key in ("openai:gpt-4o", "fleet@sg:gpt-4o")
                )
                session.add(
                    OrganizationModelPricing(
                        organization_id=acme,
                        model_key="fleet:gpt-4o",
                        effective_from=now,
                        input_price_per_million=Decimal("0.50"),
                        output_price_per_million=Decimal("2.00"),
                        origin="api",
                    )
                )

                async def views() -> tuple[object, object]:
                    await session.commit()
                    await rebuild_selector_index(session, config, model_provider=None)
                    organizations = current_selector_index().organizations
                    return organizations[acme], organizations[globex]

                acme_first, globex_first = await views()
                acme_again, globex_again = await views()
                assert acme_again is acme_first
                assert globex_again is globex_first

                with monkeypatch.context() as named:
                    # A hosted provider under the key's own name, which lists no models yet.
                    named.setattr(hosted_name_index, "_names", {"openai": "tinfoil"})
                    acme_private, _globex = await views()
                    assert acme_private is not acme_first
                    assert acme_private != acme_first
                acme_first, globex_first = await views()

                with monkeypatch.context() as defaults:
                    # Default prices on for one rebuild, too briefly for the deployment's own rates to show it.
                    defaults.setattr(selector_index_service, "default_pricing_enabled", lambda: True)
                    acme_defaulted, _globex = await views()
                    assert acme_defaulted is not acme_first
                acme_first, globex_first = await views()
                assert acme_first is not acme_defaulted

                with monkeypatch.context() as regions:
                    regions.setattr(pricing_service, "_region_parent", hosted_name_index.hosted_region_parent)
                    assert offering_input_rate("fleet@sg:gpt-4o", organization_id=acme) == 2.5
                    # This process learns that the provider is hosted, so its region takes the provider's price.
                    regions.setattr(hosted_name_index, "_providers", frozenset({"fleet"}))
                    await views()
                    assert offering_input_rate("fleet@sg:gpt-4o", organization_id=acme) == 0.5
                acme_first, globex_first = await views()

                forget_selector_index()
                acme_after_reset, _globex = await views()
                assert acme_after_reset is not acme_first
                assert acme_after_reset == acme_first
                acme_first, globex_first = await views()

                await _set_price(session, acme, Decimal("3.00"))
                acme_repriced, globex_untouched = await views()
                assert acme_repriced is not acme_first
                assert globex_untouched is globex_first
                assert offering_input_rate("openai:gpt-4o", organization_id=acme) == 3.0
                assert offering_input_rate("openai:gpt-4o", organization_id=globex) == 1.0

                await session.execute(
                    delete(OrganizationModelPricing).where(col(OrganizationModelPricing.organization_id) == acme)
                )
                await views()
                assert offering_input_rate("openai:gpt-4o", organization_id=acme) == 2.5

                await session.execute(update(ModelPricing).values(input_price_per_million=Decimal("5.00")))
                _acme, globex_on_new_deployment = await views()
                assert globex_on_new_deployment is not globex_first
                assert offering_input_rate("openai:gpt-4o", organization_id=acme) == 5.0

                await session.execute(
                    update(OrgProviderKeyModel)
                    .where(
                        col(OrgProviderKeyModel.organization_id) == acme,
                        col(OrgProviderKeyModel.model) == "gpt-4o-mini",
                    )
                    .values(enabled=False)
                )
                await views()
                assert offering_input_rate("openai:gpt-4o", organization_id=acme) == 5.0
                assert "openai:gpt-4o-mini" not in str(current_selector_index().organizations[acme])
                assert "openai:gpt-4o-mini" in str(current_selector_index().organizations[globex])
        finally:
            await engine.dispose()

    forget_selector_index()
    try:
        asyncio.run(main())
    finally:
        forget_selector_index()


def _offering(instance: str, model_id: str) -> OfferingSeed:
    return OfferingSeed(
        selector=f"{instance}:{model_id}", provider_type=instance, model_id=model_id, name=None, canonical_id=None
    )


@pytest.mark.parametrize("own_model", ["foo", "foo+", "foo.1", "foo-1", "FOO", "bar"])
@pytest.mark.parametrize("own_instance", ["acme", "alpha", "openai"])
def test_a_view_of_only_the_models_near_a_key_equals_one_of_the_whole_catalog(
    own_instance: str, own_model: str
) -> None:
    """The spellings an organization's view resolves collide on names across makers, so none may be left out."""
    names = ("foo", "foo+", "foo.1", "foo-1", "bar", "baz")
    seeds = [_offering(instance, name) for instance in ("alpha", "beta", "openai") for name in names]
    seeds.append(_offering("gamma", "unrelated"))
    seeds = [seed for seed in seeds if seed.selector != f"{own_instance}:{own_model}"]
    rows = [_row(seed, seed.provider_type, 1.0) for seed in seeds]
    own = [_offering(own_instance, own_model)]
    own_rows = [_row(own[0], own_instance, 2.0)]
    deployment = _DeploymentCatalog(rows, seeds, group_offerings(seeds))

    whole = group_offerings([*seeds, *own])
    near = deployment.around(deployment.regrouped([], own), {own_instance})

    def view(models: dict[str, ModelIdentity]) -> OrganizationSelectors:
        offered = [row for model in models.values() for row in rows if row.selector in model.selectors]
        return build_organization_selectors(offered, own_rows, _identities(models.values()), _names(models.values()))

    assert view(near) == view(whole)
    assert len(near) < len(whole)


async def _set_price(session: AsyncSession, organization_id: uuid.UUID, price: Decimal) -> None:
    await session.execute(
        update(OrganizationModelPricing)
        .where(col(OrganizationModelPricing.organization_id) == organization_id)
        .values(input_price_per_million=price)
    )
