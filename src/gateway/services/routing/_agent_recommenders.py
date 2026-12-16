"""The stored decision models, held in memory for the adapter's quote and for smart routing.

The decisions scaffold asks the port for its price before every call,
synchronously and with no session, so the stored row cannot be read per
request. This keeps a copy per worker: loaded when the app starts, reloaded
every ``REFRESH_SECONDS``, and replaced at once by the worker that served a
write. Another worker sees a write within ``REFRESH_SECONDS``.

Which recommender answers a subagent's question follows the rows: the one
switched on answers at its rates. With none stored, or every row off, nothing
does, and nothing answers until the first load lands either.

Every row is kept, not only the switched-on one, because a routing policy names
its own decision model (``router: decisions``) and several policies may ask
different ones. The switch on the page is about subagent recommendations alone.
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field

from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.core.periodic_cache import PeriodicCache
from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work
from gateway.log_config import logger
from gateway.models.routing import AgentRecommender
from gateway.repositories.routing import AgentRecommenderRepository
from gateway.services.routing._agent_recommender_price import RecommenderPrice
from gateway.services.secret_box import SecretBoxUnavailableError, SecretDecryptionError, decrypt_secret

REFRESH_SECONDS = 30.0


@dataclass(frozen=True)
class StoredRecommender:
    """A stored decision model: where to ask, on what key, and what one answer costs."""

    id: uuid.UUID
    provider: str
    model: str
    api_base: str | None
    price: RecommenderPrice
    api_key: str | None = field(default=None, repr=False)
    enabled: bool = False
    """Whether it answers subagent recommendations. It answers a policy whether or not it is on."""

    @property
    def selector(self) -> str:
        """The name a policy writes to name this decision model, as the decisions endpoint spells one."""
        return f"{self.provider}:{self.model}"


@dataclass(frozen=True)
class _RecommenderSnapshot:
    """Every stored decision model, and the one switched on for subagent recommendations."""

    active: StoredRecommender | None = None
    stored: tuple[StoredRecommender, ...] = ()


def _snapshot_from_rows(rows: Sequence[AgentRecommender]) -> _RecommenderSnapshot:
    stored = tuple(row for row in (_from_row(item) for item in rows) if row is not None)
    return _RecommenderSnapshot(active=next((row for row in stored if row.enabled), None), stored=stored)


async def _load_recommender_snapshot() -> _RecommenderSnapshot:
    async with create_unit_of_work() as uow:
        async with uow:
            rows = await AgentRecommenderRepository(uow).list_all()
    return _snapshot_from_rows(rows)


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
    """The recommender to answer with now, or None where none can answer."""
    return _store.snapshot.active


def stored_decision_model(selector: str) -> StoredRecommender | None:
    """The stored decision model ``selector`` names, or None when no row matches.

    Matched on ``<provider>:<model>`` as the decisions endpoint spells one. The
    switched-on row wins when two rows name the same pair, so a policy and a
    subagent recommendation never disagree about which row answers.
    """
    wanted = selector.strip().lower()
    matches = [row for row in _store.snapshot.stored if row.selector.lower() == wanted]
    if not matches:
        return None
    return next((row for row in matches if row.enabled), matches[0])


def _from_row(row: AgentRecommender) -> StoredRecommender | None:
    api_key = None
    if row.encrypted_api_key is not None:
        try:
            api_key = decrypt_secret(row.encrypted_api_key)
        except (SecretDecryptionError, SecretBoxUnavailableError):
            logger.error(
                "The decision model '%s:%s' has a key that cannot be decrypted with OTARI_SECRET_KEY; "
                "it cannot answer, for a subagent or for a routing policy",
                row.provider,
                row.model,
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
        enabled=row.enabled,
    )


def apply_agent_recommenders(rows: Sequence[AgentRecommender]) -> None:
    """Take ``rows`` as every decision model stored, as the worker that wrote them does."""
    _store.replace(_snapshot_from_rows(rows))


async def refresh_agent_recommenders(uow: UnitOfWork) -> None:
    """Read the rows again, unless a write replaced them while they were read."""

    async def _read() -> _RecommenderSnapshot:
        async with uow:
            rows = await AgentRecommenderRepository(uow).list_all()
        return _snapshot_from_rows(rows)

    await _store.refresh_with(_read)


def reset_agent_recommenders() -> None:
    """Forget the rows, so nothing answers until the next load (startup and tests)."""
    _store.reset()


async def load_agent_recommenders_at_startup() -> None:
    """Read the rows before the first request. Until a read lands, nothing answers."""
    await _store.load_at_startup(
        failure_message="Failed to load the subagent routers; no recommendation is served until the next refresh"
    )


async def run_agent_recommender_refresher(interval: float = REFRESH_SECONDS) -> None:
    """Reload the rows forever, so another worker's writes arrive. Every error is retried next tick."""
    await _store.run_refresher(interval, name="Subagent router")
