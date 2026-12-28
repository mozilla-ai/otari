"""The scaffold asks for a price synchronously with no session, so each worker keeps a copy,
reloaded every ``REFRESH_SECONDS``.
"""

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal

from gateway.core.config import DECISION_PROVIDERS, DECISION_PROVIDERS_SELF_HOSTED, GatewayConfig
from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.core.periodic_cache import PeriodicCache
from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work
from gateway.log_config import logger
from gateway.models.routing import AgentRecommender
from gateway.repositories.routing import AgentRecommenderRepository
from gateway.services.pricing import latest_model_rates
from gateway.services.providers import HostedDecisionProvider, list_hosted_decision_providers
from gateway.services.routing._agent_recommender_price import RecommenderPrice
from gateway.services.secret_box import SecretBoxUnavailableError, SecretDecryptionError, decrypt_secret

REFRESH_SECONDS = 30.0

_configured: GatewayConfig | None = None


@dataclass(frozen=True)
class StoredRecommender:
    id: uuid.UUID
    provider: str
    model: str
    api_base: str | None
    price: RecommenderPrice
    api_key: str | None = field(default=None, repr=False)
    hosted_provider_name: str | None = None
    zero_data_retention: bool = False


@dataclass(frozen=True)
class _RecommenderSnapshot:
    active: StoredRecommender | None = None
    by_selector: dict[str, StoredRecommender] = field(default_factory=dict)


def _index_stored(index: dict[str, StoredRecommender], stored: StoredRecommender) -> None:
    index[f"{stored.provider}:{stored.model}".lower()] = stored
    if stored.hosted_provider_name and stored.hosted_provider_name.lower() != stored.provider.lower():
        index[f"{stored.hosted_provider_name}:{stored.model}".lower()] = stored


def _from_row(
    row: AgentRecommender,
    *,
    hosted_by_name: Mapping[str, HostedDecisionProvider] | None = None,
    live_rates: Mapping[str, tuple[Decimal, Decimal]] | None = None,
) -> StoredRecommender | None:
    if row.hosted_provider_name is not None:
        if hosted_by_name is None:
            return None
        hosted = hosted_by_name.get(row.hosted_provider_name)
        if hosted is None or not hosted.enabled or hosted.implementation not in DECISION_PROVIDERS:
            logger.warning(
                "The subagent router references hosted provider %r, which is missing, disabled, or unsupported; "
                "no recommendation is served",
                row.hosted_provider_name,
            )
            return None
        self_hosted = hosted.implementation in DECISION_PROVIDERS_SELF_HOSTED
        if (not self_hosted and hosted.api_key is None) or (self_hosted and not hosted.api_base):
            logger.warning(
                "Hosted provider %r has no usable credential for the subagent router; no recommendation is served",
                row.hosted_provider_name,
            )
            return None
        price_key = f"{hosted.name}:{row.model}"
        rates = live_rates.get(price_key) if live_rates is not None else None
        input_rate, output_rate = (
            rates if rates is not None else (row.input_price_per_million, row.output_price_per_million)
        )
        return StoredRecommender(
            id=row.id,
            provider=hosted.implementation,
            model=row.model,
            api_base=hosted.api_base,
            price=RecommenderPrice(input_price_per_million=input_rate, output_price_per_million=output_rate),
            api_key=hosted.api_key,
            hosted_provider_name=hosted.name,
            zero_data_retention=hosted.zero_data_retention,
        )

    api_key = None
    if row.encrypted_api_key is not None:
        try:
            api_key = decrypt_secret(row.encrypted_api_key)
        except (SecretDecryptionError, SecretBoxUnavailableError):
            logger.error(
                "The subagent router's key cannot be decrypted with OTARI_SECRET_KEY; no recommendation is served"
            )
            return None
    return StoredRecommender(
        id=row.id,
        provider=row.provider,
        model=row.model,
        api_base=row.api_base,
        price=RecommenderPrice(
            input_price_per_million=row.input_price_per_million, output_price_per_million=row.output_price_per_million
        ),
        api_key=api_key,
    )


def _snapshot_from_rows(
    rows: Sequence[AgentRecommender],
    *,
    hosted_by_name: Mapping[str, HostedDecisionProvider] | None = None,
    live_rates: Mapping[str, tuple[Decimal, Decimal]] | None = None,
) -> _RecommenderSnapshot:
    by_selector: dict[str, StoredRecommender] = {}
    active: StoredRecommender | None = None
    for row in rows:
        stored = _from_row(row, hosted_by_name=hosted_by_name, live_rates=live_rates)
        if stored is None:
            continue
        _index_stored(by_selector, stored)
        if row.enabled:
            active = stored
    return _RecommenderSnapshot(active=active, by_selector=by_selector)


async def _build_snapshot(
    uow: UnitOfWork, rows: Sequence[AgentRecommender], config: GatewayConfig | None
) -> _RecommenderSnapshot:
    hosted_names = {row.hosted_provider_name for row in rows if row.hosted_provider_name is not None}
    hosted_by_name: dict[str, HostedDecisionProvider] | None = None
    live_rates: dict[str, tuple[Decimal, Decimal]] | None = None
    if hosted_names and config is not None:
        hosted = await list_hosted_decision_providers(uow, config)
        hosted_by_name = {provider.name: provider for provider in hosted}
        price_keys = [f"{row.hosted_provider_name}:{row.model}" for row in rows if row.hosted_provider_name is not None]
        live_rates = await latest_model_rates(uow, price_keys)
    return _snapshot_from_rows(rows, hosted_by_name=hosted_by_name, live_rates=live_rates)


async def _load_recommender_snapshot() -> _RecommenderSnapshot:
    async with create_unit_of_work() as uow:
        async with uow:
            rows = await AgentRecommenderRepository(uow).list_all()
        return await _build_snapshot(uow, rows, _configured)


def _describe_db_error(exc: Exception) -> str | None:
    if isinstance(exc, DATABASE_ERRORS):
        return describe_database_error(exc)
    return None


_store: PeriodicCache[_RecommenderSnapshot] = PeriodicCache(
    empty=_RecommenderSnapshot,
    loader=_load_recommender_snapshot,
    name="Subagent router",
    on_error=_describe_db_error,
)


def active_agent_recommender() -> StoredRecommender | None:
    return _store.snapshot.active


def stored_decision_model(selector: str) -> StoredRecommender | None:
    return _store.snapshot.by_selector.get(selector.strip().lower())


def apply_agent_recommenders(rows: Sequence[AgentRecommender]) -> None:
    _store.replace(_snapshot_from_rows(rows))


async def refresh_agent_recommenders(uow: UnitOfWork, config: GatewayConfig | None = None) -> None:
    global _configured  # noqa: PLW0603
    if config is not None:
        _configured = config
    effective_config = config if config is not None else _configured

    async def _read() -> _RecommenderSnapshot:
        async with uow:
            rows = await AgentRecommenderRepository(uow).list_all()
        return await _build_snapshot(uow, rows, effective_config)

    await _store.refresh_with(_read)


def reset_agent_recommenders() -> None:
    global _configured  # noqa: PLW0603
    _configured = None
    _store.reset()


async def load_agent_recommenders_at_startup(config: GatewayConfig | None = None) -> None:
    global _configured  # noqa: PLW0603
    if config is not None:
        _configured = config
    await _store.load_at_startup(
        failure_message="Failed to load the subagent routers; no recommendation is served until the next refresh"
    )


async def run_agent_recommender_refresher(
    config: GatewayConfig | None = None, interval: float = REFRESH_SECONDS
) -> None:
    global _configured  # noqa: PLW0603
    if config is not None:
        _configured = config
    await _store.run_refresher(interval, name="Subagent router")
