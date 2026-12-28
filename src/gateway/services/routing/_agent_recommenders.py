"""The scaffold asks for a price synchronously with no session, so each worker keeps a copy,
reloaded every ``REFRESH_SECONDS``.

Hosted-backed rows carry only metadata and live pricing in this snapshot; their
credentials are authorized and resolved per request through ``ModelProviderPort``.
"""

import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from decimal import Decimal

from gateway.core.config import DECISION_PROVIDERS, GatewayConfig
from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.core.periodic_cache import PeriodicCache
from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work
from gateway.log_config import logger
from gateway.models.routing import AgentRecommender
from gateway.ports.model_provider_port import HostedCredential
from gateway.repositories.routing import AgentRecommenderRepository
from gateway.services.pricing import latest_model_rates
from gateway.services.providers import HostedDecisionProvider, list_hosted_decision_providers
from gateway.services.routing._agent_recommender_price import RecommenderPrice
from gateway.services.secret_box import SecretBoxUnavailableError, SecretDecryptionError, decrypt_secret

REFRESH_SECONDS = 30.0

_configured: GatewayConfig | None = None
_write_seq = 0
_installed_write_seq = 0
_request_hosted_credential: ContextVar[HostedCredential | None] = ContextVar(
    "recommender_hosted_credential", default=None
)


@contextmanager
def using_recommender_hosted_credential(credential: HostedCredential | None) -> Iterator[None]:
    token = _request_hosted_credential.set(credential)
    try:
        yield
    finally:
        _request_hosted_credential.reset(token)


def current_recommender_hosted_credential() -> HostedCredential | None:
    return _request_hosted_credential.get()


@dataclass(frozen=True)
class StoredRecommender:
    id: uuid.UUID
    provider: str
    model: str
    api_base: str | None
    price: RecommenderPrice
    api_key: str | None = field(default=None, repr=False)
    hosted_provider_name: str | None = None
    hosted_provider_id: uuid.UUID | None = None
    zero_data_retention: bool = False


@dataclass(frozen=True)
class _RecommenderSnapshot:
    active: StoredRecommender | None = None
    by_selector: dict[str, StoredRecommender] = field(default_factory=dict)


def _index_stored(index: dict[str, StoredRecommender], stored: StoredRecommender) -> None:
    if stored.hosted_provider_name is not None:
        index[f"{stored.hosted_provider_name}:{stored.model}".lower()] = stored
    else:
        index[f"{stored.provider}:{stored.model}".lower()] = stored


def _from_row(
    row: AgentRecommender,
    *,
    hosted_by_name: Mapping[str, HostedDecisionProvider] | None = None,
    live_rates: Mapping[str, tuple[Decimal, Decimal]] | None = None,
    require_pricing: bool = False,
) -> StoredRecommender | None:
    if row.hosted_provider_name is not None:
        if hosted_by_name is None:
            return None
        hosted = hosted_by_name.get(row.hosted_provider_name)
        if (
            hosted is None
            or not hosted.enabled
            or hosted.implementation not in DECISION_PROVIDERS
            or hosted.implementation != row.provider
            or hosted.provider_id != row.hosted_provider_id
            or not hosted.has_usable_credential
            or not hosted.allows_model(row.model)
        ):
            logger.warning(
                "The subagent router references hosted provider %r model %r, which is missing, replaced, "
                "disabled, or unsupported; no recommendation is served",
                row.hosted_provider_name,
                row.model,
            )
            return None
        price_key = f"{hosted.name}:{row.model}"
        rates = live_rates.get(price_key) if live_rates is not None else None
        if require_pricing and rates is None:
            logger.warning(
                "The subagent router references hosted model %r with no pricing configured; "
                "no recommendation is served while require_pricing is enabled",
                price_key,
            )
            return None
        input_rate, output_rate = (
            rates if rates is not None else (row.input_price_per_million, row.output_price_per_million)
        )
        # Never cache hosted credentials in the deployment-wide snapshot: each request resolves and
        # authorizes them through ModelProviderPort.
        return StoredRecommender(
            id=row.id,
            provider=hosted.implementation,
            model=row.model,
            api_base=None,
            price=RecommenderPrice(input_price_per_million=input_rate, output_price_per_million=output_rate),
            api_key=None,
            hosted_provider_name=hosted.name,
            hosted_provider_id=hosted.provider_id,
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
    require_pricing: bool = False,
) -> _RecommenderSnapshot:
    by_selector: dict[str, StoredRecommender] = {}
    active: StoredRecommender | None = None
    for row in rows:
        stored = _from_row(row, hosted_by_name=hosted_by_name, live_rates=live_rates, require_pricing=require_pricing)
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
        try:
            hosted = await list_hosted_decision_providers(uow, config)
            hosted_by_name = {provider.name: provider for provider in hosted}
            price_keys = [
                f"{row.hosted_provider_name}:{row.model}" for row in rows if row.hosted_provider_name is not None
            ]
            live_rates = await latest_model_rates(uow, price_keys)
        except Exception as exc:
            detail = describe_database_error(exc) if isinstance(exc, DATABASE_ERRORS) else type(exc).__name__
            logger.warning(
                "Could not read hosted provider metadata for subagent routers (%s); hosted routers stay inactive",
                detail,
            )
    return _snapshot_from_rows(
        rows,
        hosted_by_name=hosted_by_name,
        live_rates=live_rates,
        require_pricing=bool(config.require_pricing) if config is not None else False,
    )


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
    global _write_seq, _installed_write_seq  # noqa: PLW0603
    _write_seq += 1
    _installed_write_seq = _write_seq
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


async def replace_agent_recommenders(uow: UnitOfWork, config: GatewayConfig | None = None) -> None:
    """Install a post-write snapshot in generation order so older reloads cannot overwrite newer ones."""
    global _configured, _write_seq, _installed_write_seq  # noqa: PLW0603
    if config is not None:
        _configured = config
    effective_config = config if config is not None else _configured
    _write_seq += 1
    seq = _write_seq
    async with uow:
        rows = await AgentRecommenderRepository(uow).list_all()
    snapshot = await _build_snapshot(uow, rows, effective_config)
    if seq > _installed_write_seq:
        _installed_write_seq = seq
        _store.replace(snapshot)


def reset_agent_recommenders() -> None:
    global _configured, _write_seq, _installed_write_seq  # noqa: PLW0603
    _configured = None
    _write_seq = 0
    _installed_write_seq = 0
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
