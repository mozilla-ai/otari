"""Each committed write is handed to this worker's in-memory copy at once; other workers pick it up
on their next refresh.
"""

import uuid
from collections.abc import Mapping, Sequence
from decimal import Decimal
from urllib.parse import parse_qsl, urlsplit

from gateway.core.config import DECISION_PROVIDERS, GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.routing_exceptions import (
    AgentRecommenderNotFoundError,
    AgentRecommenderUnsafeApiBaseError,
    InvalidAgentRecommenderError,
)
from gateway.exceptions.shared_exceptions import SecretBoxUnavailableTenancyError
from gateway.models.money import to_usd
from gateway.models.routing import AgentRecommender
from gateway.models.secret_fields import REDACTED_VALUE
from gateway.repositories.routing import AgentRecommenderRepository
from gateway.schemas.routing import (
    AgentRecommenderCreate,
    AgentRecommenderPublic,
    AgentRecommendersPublic,
    AgentRecommenderUpdate,
    DecisionModelPublic,
    DecisionModelsPublic,
)
from gateway.services.model_catalog_service import cached_models_dev_catalog
from gateway.services.pricing import latest_model_rates
from gateway.services.providers import (
    HostedDecisionProvider,
    get_hosted_decision_provider,
    last4,
    list_hosted_decision_providers,
    normalize_api_base,
    public_api_base,
)
from gateway.services.routing._agent_recommender_price import RecommenderPrice
from gateway.services.routing._agent_recommender_rules import check_recommender
from gateway.services.routing._agent_recommenders import apply_agent_recommenders, replace_agent_recommenders
from gateway.services.secret_box import SecretBoxUnavailableError, encrypt_secret
from gateway.services.url_safety import UnsafeURLError, validate_provider_api_base
from gateway.types.model_endpoint import models_dev_endpoints
from gateway.types.models_dev import ModelsDevCatalog

_STORED = "the subagent router's key"
_DECISION_ENDPOINTS = frozenset({"/decisions", "/systemone"})


def _public(
    row: AgentRecommender,
    *,
    live_rates: Mapping[str, tuple[Decimal, Decimal]] | None = None,
) -> AgentRecommenderPublic:
    rates = (
        live_rates.get(f"{row.hosted_provider_name}:{row.model}")
        if live_rates is not None and row.hosted_provider_name is not None
        else None
    )
    input_rate, output_rate = (
        rates if rates is not None else (row.input_price_per_million, row.output_price_per_million)
    )
    return AgentRecommenderPublic(
        id=row.id,
        hosted_provider_name=row.hosted_provider_name,
        provider=row.provider,
        model=row.model,
        api_base=public_api_base(row.api_base),
        api_key_last4=row.api_key_last4,
        has_api_key=row.encrypted_api_key is not None,
        input_price_per_million=float(input_rate),
        output_price_per_million=float(output_rate),
        enabled=row.enabled,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _is_decision_capable(implementation: str, model_id: str, catalog: ModelsDevCatalog | None) -> bool:
    if implementation != "openrouter" or catalog is None:
        return True
    entry = catalog.model_for(implementation, model_id)
    if entry is None:
        return True
    endpoints = models_dev_endpoints(api.protocol for api in entry.api)
    return any(endpoint in _DECISION_ENDPOINTS for endpoint in endpoints)


def _require_trimmed(value: str | None, field_name: str) -> str:
    trimmed = value.strip() if value is not None else ""
    if not trimmed:
        msg = f"{field_name} must not be blank"
        raise InvalidAgentRecommenderError(msg)
    return trimmed


class AgentRecommenderService:
    def __init__(
        self,
        uow: UnitOfWork,
        recommenders: AgentRecommenderRepository,
        *,
        config: GatewayConfig | None = None,
    ) -> None:
        self._uow = uow
        self._rows = recommenders
        self._config = config

    async def list(self) -> AgentRecommendersPublic:
        async with self._uow:
            rows = await self._rows.list_all()
        live_rates = await self._live_rates_for(rows)
        return AgentRecommendersPublic(data=[_public(row, live_rates=live_rates) for row in rows])

    async def decision_models(self) -> DecisionModelsPublic:
        async with self._uow:
            rows = await self._rows.list_all()
        active_selectors: set[str] = set()
        for row in rows:
            if not row.enabled:
                continue
            if row.hosted_provider_name is not None:
                active_selectors.add(f"{row.hosted_provider_name}:{row.model}".lower())
            else:
                active_selectors.add(f"{row.provider}:{row.model}".lower())

        items: list[DecisionModelPublic] = []
        seen: set[str] = set()
        if self._config is not None:
            catalog = cached_models_dev_catalog()
            hosted = await list_hosted_decision_providers(self._uow, self._config)
            for provider in hosted:
                if not provider.enabled or provider.implementation not in DECISION_PROVIDERS:
                    continue
                for model_id in provider.models:
                    if not _is_decision_capable(provider.implementation, model_id, catalog):
                        continue
                    selector = f"{provider.name}:{model_id}"
                    key = selector.lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    items.append(
                        DecisionModelPublic(
                            provider=provider.name,
                            implementation=provider.implementation,
                            model=model_id,
                            selector=selector,
                            source="hosted",
                            zero_data_retention=provider.zero_data_retention,
                            enabled=key in active_selectors,
                        )
                    )

        for row in rows:
            if row.hosted_provider_name is not None:
                continue
            selector = f"{row.provider}:{row.model}"
            key = selector.lower()
            if key in seen:
                continue
            seen.add(key)
            items.append(
                DecisionModelPublic(
                    provider=row.provider,
                    implementation=row.provider,
                    model=row.model,
                    selector=selector,
                    source="recommender",
                    zero_data_retention=False,
                    enabled=key in active_selectors,
                )
            )
        return DecisionModelsPublic(data=items)

    async def create(self, body: AgentRecommenderCreate) -> AgentRecommenderPublic:
        model = _require_trimmed(body.model, "model")
        if body.hosted_provider_name is not None:
            hosted_name = _require_trimmed(body.hosted_provider_name, "hosted_provider_name")
            hosted = await self._require_hosted(hosted_name, model=model)
            live_rates = await latest_model_rates(self._uow, [f"{hosted.name}:{model}"])
            rates = live_rates.get(f"{hosted.name}:{model}")
            if rates is None and self._config is not None and self._config.require_pricing:
                msg = f"No pricing is configured for '{hosted.name}:{model}'. Set a price on the hosted model first."
                raise InvalidAgentRecommenderError(msg)
            input_rate, output_rate = (
                rates
                if rates is not None
                else (to_usd(body.input_price_per_million), to_usd(body.output_price_per_million))
            )
            async with self._uow:
                rows = await self._rows.list_all()
                row = await self._rows.insert(
                    hosted_provider_name=hosted.name,
                    hosted_provider_id=hosted.provider_id,
                    provider=hosted.implementation,
                    model=model,
                    api_base=None,
                    encrypted_api_key=None,
                    api_key_last4=None,
                    input_price_per_million=input_rate,
                    output_price_per_million=output_rate,
                    enabled=not rows,
                )
                rows = await self._rows.list_all()
            await self._sync(rows)
            return _public(row, live_rates=live_rates)

        provider = _require_trimmed(body.provider, "provider")
        api_base = normalize_api_base(body.api_base)
        price = RecommenderPrice(to_usd(body.input_price_per_million), to_usd(body.output_price_per_million))
        await self._check(provider=provider, has_api_key=body.api_key is not None, api_base=api_base, price=price)
        encrypted = self._encrypt(body.api_key)
        async with self._uow:
            rows = await self._rows.list_all()
            row = await self._rows.insert(
                hosted_provider_name=None,
                hosted_provider_id=None,
                provider=provider,
                model=model,
                api_base=api_base,
                encrypted_api_key=encrypted,
                api_key_last4=last4(body.api_key) if body.api_key is not None else None,
                input_price_per_million=price.input_price_per_million,
                output_price_per_million=price.output_price_per_million,
                enabled=not rows,
            )
            rows = await self._rows.list_all()
        await self._sync(rows)
        return _public(row)

    async def update(self, recommender_id: uuid.UUID, patch: AgentRecommenderUpdate) -> AgentRecommenderPublic:
        """The stored key is kept when none is sent and neither provider nor API base changed, since
        the key goes to that address.
        """
        async with self._uow:
            row = await self._get(recommender_id)
        # Readable after the block: the session does not expire on commit.
        model = _require_trimmed(patch.model, "model") if "model" in patch.model_fields_set else row.model
        switching_hosted = "hosted_provider_name" in patch.model_fields_set
        target_hosted_name = patch.hosted_provider_name if switching_hosted else row.hosted_provider_name

        if target_hosted_name is not None:
            hosted_name = _require_trimmed(target_hosted_name, "hosted_provider_name")
            disabling_only = (
                patch.enabled is False
                and not switching_hosted
                and "model" not in patch.model_fields_set
                and row.hosted_provider_name is not None
            )
            live_rates: dict[str, tuple[Decimal, Decimal]] = {}
            provider = row.provider
            stored_hosted_name = hosted_name
            stored_hosted_id = row.hosted_provider_id
            if not disabling_only:
                enforce_identity = not switching_hosted and row.hosted_provider_name is not None
                hosted = await self._require_hosted(
                    hosted_name,
                    model=model,
                    expected_provider_id=row.hosted_provider_id,
                    expected_implementation=row.provider,
                    enforce_identity=enforce_identity,
                )
                provider = hosted.implementation
                stored_hosted_name = hosted.name
                stored_hosted_id = hosted.provider_id
                live_rates = await latest_model_rates(self._uow, [f"{hosted.name}:{model}"])
                if (
                    f"{hosted.name}:{model}" not in live_rates
                    and self._config is not None
                    and self._config.require_pricing
                ):
                    msg = (
                        f"No pricing is configured for '{hosted.name}:{model}'. Set a price on the hosted model first."
                    )
                    raise InvalidAgentRecommenderError(msg)
            rates = live_rates.get(f"{stored_hosted_name}:{model}")
            input_rate = (
                rates[0] if rates is not None else _or(patch.input_price_per_million, row.input_price_per_million)
            )
            output_rate = (
                rates[1] if rates is not None else _or(patch.output_price_per_million, row.output_price_per_million)
            )
            async with self._uow:
                row.hosted_provider_name = stored_hosted_name
                row.hosted_provider_id = stored_hosted_id
                row.provider = provider
                row.model = model
                row.api_base = None
                row.encrypted_api_key = None
                row.api_key_last4 = None
                row.input_price_per_million = input_rate
                row.output_price_per_million = output_rate
                if patch.enabled:
                    await self._rows.switch_off_all_but(row.id)
                if patch.enabled is not None:
                    row.enabled = patch.enabled
                row = await self._rows.save(row)
                rows = await self._rows.list_all()
            await self._sync(rows)
            return _public(row, live_rates=live_rates)

        api_base = self._api_base(patch, stored=row.api_base)
        provider = (
            _require_trimmed(patch.provider, "provider") if "provider" in patch.model_fields_set else row.provider
        )
        was_hosted = row.hosted_provider_name is not None
        keeps_key = not was_hosted and patch.api_key is None and provider == row.provider and api_base == row.api_base
        has_key = patch.api_key is not None or (keeps_key and row.encrypted_api_key is not None)
        price = RecommenderPrice(
            _or(patch.input_price_per_million, row.input_price_per_million),
            _or(patch.output_price_per_million, row.output_price_per_million),
        )
        await self._check(provider=provider, has_api_key=has_key, api_base=api_base, price=price)
        encrypted = row.encrypted_api_key if keeps_key else self._encrypt(patch.api_key)
        async with self._uow:
            row.hosted_provider_name = None
            row.hosted_provider_id = None
            row.provider = provider
            row.model = model
            row.api_base = api_base
            if not keeps_key:
                row.encrypted_api_key = encrypted
                row.api_key_last4 = last4(patch.api_key) if patch.api_key is not None else None
            row.input_price_per_million = price.input_price_per_million
            row.output_price_per_million = price.output_price_per_million
            if patch.enabled:
                await self._rows.switch_off_all_but(row.id)
            if patch.enabled is not None:
                row.enabled = patch.enabled
            row = await self._rows.save(row)
            rows = await self._rows.list_all()
        await self._sync(rows)
        return _public(row)

    async def delete(self, recommender_id: uuid.UUID) -> None:
        async with self._uow:
            await self._rows.delete_row(await self._get(recommender_id))
            rows = await self._rows.list_all()
        await self._sync(rows)

    async def _sync(self, rows: Sequence[AgentRecommender]) -> None:
        if self._config is not None:
            await replace_agent_recommenders(self._uow, self._config)
        else:
            apply_agent_recommenders(rows)

    async def _live_rates_for(self, rows: Sequence[AgentRecommender]) -> dict[str, tuple[Decimal, Decimal]]:
        keys = [f"{row.hosted_provider_name}:{row.model}" for row in rows if row.hosted_provider_name is not None]
        return await latest_model_rates(self._uow, keys) if keys else {}

    async def _require_hosted(
        self,
        name: str,
        *,
        model: str | None = None,
        expected_provider_id: uuid.UUID | None = None,
        expected_implementation: str | None = None,
        enforce_identity: bool = False,
    ) -> HostedDecisionProvider:
        if self._config is None:
            msg = "Hosted providers are not available in this context."
            raise InvalidAgentRecommenderError(msg)
        hosted = await get_hosted_decision_provider(self._uow, self._config, name)
        if hosted is None:
            msg = f"Hosted provider '{name}' does not exist."
            raise InvalidAgentRecommenderError(msg)
        if not hosted.enabled:
            msg = f"Hosted provider '{name}' is disabled."
            raise InvalidAgentRecommenderError(msg)
        if hosted.implementation not in DECISION_PROVIDERS:
            msg = (
                f"Hosted provider '{name}' uses '{hosted.implementation}', which is not a supported decision provider "
                f"(one of: {', '.join(DECISION_PROVIDERS)})."
            )
            raise InvalidAgentRecommenderError(msg)
        if enforce_identity and (
            hosted.provider_id != expected_provider_id or hosted.implementation != expected_implementation
        ):
            msg = (
                f"Hosted provider '{name}' was replaced since this router was saved. "
                "Edit the router and re-select the provider to confirm."
            )
            raise InvalidAgentRecommenderError(msg)
        if not hosted.has_usable_credential:
            msg = f"Hosted provider '{name}' has no usable credential."
            raise InvalidAgentRecommenderError(msg)
        if model is not None and not hosted.allows_model(model):
            msg = f"Model '{model}' is not served on hosted provider '{name}'."
            raise InvalidAgentRecommenderError(msg)
        return hosted

    async def _get(self, recommender_id: uuid.UUID) -> AgentRecommender:
        row = await self._rows.get(recommender_id)
        if row is None:
            raise AgentRecommenderNotFoundError
        return row

    @staticmethod
    def _api_base(patch: AgentRecommenderUpdate, *, stored: str | None) -> str | None:
        if "api_base" not in patch.model_fields_set:
            return stored
        api_base = normalize_api_base(patch.api_base)
        if api_base is None:
            return None
        if api_base == public_api_base(stored):
            return stored
        if _carries_mask(api_base):
            raise InvalidAgentRecommenderError(
                "The endpoint carries a masked credential. Enter the endpoint in full to change it."
            )
        return api_base

    async def _check(self, *, provider: str, has_api_key: bool, api_base: str | None, price: RecommenderPrice) -> None:
        try:
            check_recommender(provider=provider, has_api_key=has_api_key, api_base=api_base, price=price)
        except ValueError as exc:
            raise InvalidAgentRecommenderError(str(exc)) from None
        if api_base is not None:
            try:
                await validate_provider_api_base(api_base)
            except UnsafeURLError as exc:
                raise AgentRecommenderUnsafeApiBaseError(str(exc)) from None

    @staticmethod
    def _encrypt(api_key: str | None) -> str | None:
        if api_key is None:
            return None
        try:
            return encrypt_secret(api_key)
        except SecretBoxUnavailableError:
            raise SecretBoxUnavailableTenancyError(_STORED) from None


def _or(value: float | None, stored: Decimal) -> Decimal:
    return stored if value is None else to_usd(value)


def _carries_mask(api_base: str) -> bool:
    try:
        parts = urlsplit(api_base)
        username, password = parts.username, parts.password
    except ValueError:
        return False
    if REDACTED_VALUE in (username, password):
        return True
    return any(value == REDACTED_VALUE for _, value in parse_qsl(parts.query, keep_blank_values=True))
