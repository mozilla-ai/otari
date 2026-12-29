"""The price snapshot changes only when an operator or the auto policy accepts it; the catalog
carries facts that change no price.
"""

import asyncio
import hashlib
import json
import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS, create_session, describe_database_error
from gateway.core.heap import settle_heap
from gateway.log_config import logger
from gateway.models.pricing import PricingSnapshot, PricingSnapshotHistory
from gateway.services.model_catalog_service import (
    ModelsDevFetchError,
    ModelsDevRefusedError,
    background_catalog_enabled,
    catalog_refresh_interval,
    catalog_replacements,
    catalog_source_changed,
    clear_catalog_cache,
    fetch_models_dev_document,
    models_dev_base_url,
    serve_catalog,
)
from gateway.services.pricing import (
    MAX_RESIDENT_GENERATIONS,
    ModelsDevPriceIndex,
    PriceGeneration,
    add_accepted_generation,
    current_index,
    invalid_rate_count,
    reset_generations,
    set_accepted_generations,
)
from gateway.services.pricing_service import normalize_effective_at
from gateway.types.models_dev import ModelsDevCatalog, catalog_document, read_catalog_document, snapshot_document

_PREVIEW_CHANGE_LIMIT = 100
# A candidate losing or removing more than this share of active priced models is held for a person
# even under auto.
MAX_PRICED_MODELS_DROP_FRACTION = 0.10
MAX_REMOVED_MODELS_FRACTION = 0.10
MODELS_DEV_SOURCE = "models.dev"
MODELS_DEV_PENDING_SOURCE = "models.dev-pending"
# Not a snapshot: the row every worker's poller claims a tick on, kept in this table because a claim
# is one row with a timestamp.
MODELS_DEV_POLL_CLAIM_SOURCE = "models.dev-poll-claim"
PRICE_SNAPSHOT_REFRESH_TTL_SECONDS = 30.0
# Not a price snapshot: its changes take effect without review and it keeps no history.
MODELS_DEV_CATALOG_SOURCE = "models.dev-catalog"
MODELS_DEV_CATALOG_CLAIM_SOURCE = "models.dev-catalog-claim"
CATALOG_RETRY_SECONDS = 60.0

# Lets the refresher compare against the row's timestamp alone, so converging workers read no
# payload until the row changes.
_applied_updated_at: datetime | None = None
_catalog_applied_at: datetime | None = None


def _parse_snapshot(raw_snapshot: str, reuse: ModelsDevPriceIndex | None = None) -> ModelsDevPriceIndex:
    try:
        index = ModelsDevPriceIndex.from_document(json.loads(raw_snapshot), reuse=reuse)
    except Exception as exc:
        raise ValueError("Invalid models.dev snapshot") from exc
    if len(index) == 0:
        raise ValueError("Invalid models.dev snapshot")
    return index


@dataclass(frozen=True)
class _PendingSnapshot:
    index: ModelsDevPriceIndex
    raw_snapshot: str
    catalog: ModelsDevCatalog


class PricingRefreshError(Exception): ...


class PendingSnapshotChanged(PricingRefreshError): ...


@dataclass(frozen=True)
class PricingRefreshChange:
    model_key: str
    change: Literal["added", "changed", "removed"]


@dataclass(frozen=True)
class PricingRefreshPreview:
    fetched_at: datetime
    added_count: int
    changed_count: int
    removed_count: int
    changes: list[PricingRefreshChange]
    changes_truncated: bool
    digest: str = ""
    needs_review: bool = False
    review_reason: str | None = None

    @property
    def changes_nothing(self) -> bool:
        return self.added_count + self.changed_count + self.removed_count == 0


def _snapshot_prices(index: ModelsDevPriceIndex) -> dict[str, tuple[object, ...]]:
    """The price block is compared whole: an image or web search price moves no rate column but is a
    price change.
    """

    return {
        f"{entry.provider_id}:{entry.model_id}": (entry.price_signature(), entry.pricing)
        for entry in index.entries()
        if entry.priced
    }


def _review_reason(active_count: int, latest_count: int, removed_count: int) -> str | None:
    if active_count == 0:
        return None
    reasons: list[str] = []
    if (active_count - latest_count) / active_count > MAX_PRICED_MODELS_DROP_FRACTION:
        reasons.append(f"priced models fall from {active_count} to {latest_count}")
    if removed_count / active_count > MAX_REMOVED_MODELS_FRACTION:
        reasons.append(f"{removed_count} of {active_count} priced models are removed")
    return "; ".join(reasons) or None


def snapshot_digest(raw_snapshot: str) -> str:
    return hashlib.sha256(raw_snapshot.encode("utf-8")).hexdigest()


def _build_preview(
    current: ModelsDevPriceIndex, latest: ModelsDevPriceIndex, fetched_at: datetime, raw_snapshot: str
) -> PricingRefreshPreview:

    current_prices = _snapshot_prices(current)
    latest_prices = _snapshot_prices(latest)
    changes: list[PricingRefreshChange] = []
    added_count = 0
    changed_count = 0
    removed_count = 0

    for model_key in sorted(current_prices.keys() | latest_prices.keys()):
        change: Literal["added", "changed", "removed"]
        if model_key not in current_prices:
            added_count += 1
            change = "added"
        elif model_key not in latest_prices:
            removed_count += 1
            change = "removed"
        elif current_prices[model_key] != latest_prices[model_key]:
            changed_count += 1
            change = "changed"
        else:
            continue

        if len(changes) < _PREVIEW_CHANGE_LIMIT:
            changes.append(PricingRefreshChange(model_key=model_key, change=change))

    reason = _review_reason(len(current_prices), len(latest_prices), removed_count)
    return PricingRefreshPreview(
        fetched_at=fetched_at,
        added_count=added_count,
        changed_count=changed_count,
        removed_count=removed_count,
        changes=changes,
        changes_truncated=(added_count + changed_count + removed_count) > len(changes),
        digest=snapshot_digest(raw_snapshot),
        needs_review=reason is not None,
        review_reason=reason,
    )


def _prepare_document(catalog: ModelsDevCatalog) -> _PendingSnapshot:
    if (invalid := invalid_rate_count(catalog)) > 0:
        raise PricingRefreshError(f"The models.dev data carries {invalid} implausible rates")
    raw_snapshot = json.dumps(snapshot_document(catalog), separators=(",", ":"), ensure_ascii=False)
    index = _parse_snapshot(raw_snapshot)
    if not any(entry.priced for entry in index.entries()):
        raise PricingRefreshError("The models.dev data prices no models")
    return _PendingSnapshot(index=index, raw_snapshot=raw_snapshot, catalog=catalog)


async def _fetch_latest_snapshot(config: GatewayConfig | None, reuse_within: float) -> _PendingSnapshot:

    try:
        catalog = await fetch_models_dev_document(
            reuse_within=reuse_within, fill_cache=config is not None and config.models_dev_metadata
        )
    except ModelsDevRefusedError as exc:
        raise PricingRefreshError("The models.dev data has a shape the gateway cannot read") from exc
    return await asyncio.to_thread(_prepare_document, catalog)


async def prepare_price_refresh(
    session: AsyncSession, config: GatewayConfig | None = None, *, reuse_within: float = 0.0
) -> PricingRefreshPreview:
    """Storing the catalog never fails the preview; config only decides whether the download also
    becomes the catalog of model facts.
    """

    try:
        latest = await _fetch_latest_snapshot(config, reuse_within)
    except PricingRefreshError:
        logger.warning("Refusing the fetched models.dev data as implausible", exc_info=True)
        raise
    except Exception as exc:
        raise PricingRefreshError("Unable to fetch the latest models.dev data") from exc

    fetched_at = datetime.now(UTC)
    preview = _build_preview(current_index(), latest.index, fetched_at, latest.raw_snapshot)
    if config is not None and config.models_dev_metadata:
        try:
            await store_models_dev_catalog(session, latest.catalog)
        except DATABASE_ERRORS as exc:
            await session.rollback()
            logger.warning(
                "Unable to store the models.dev catalog fetched for the price refresh (%s)",
                describe_database_error(exc),
            )
    pending_row = await session.get(PricingSnapshot, MODELS_DEV_PENDING_SOURCE)
    if pending_row is None:
        session.add(PricingSnapshot(source=MODELS_DEV_PENDING_SOURCE, snapshot=latest.raw_snapshot))
    else:
        pending_row.snapshot = latest.raw_snapshot
    try:
        await session.commit()
    except SQLAlchemyError as exc:
        await session.rollback()
        raise PricingRefreshError("Unable to save the latest models.dev data") from exc
    return preview


async def _lock_pending(session: AsyncSession, digest: str | None) -> PricingSnapshot | None:
    pending_row = (
        await session.execute(
            select(PricingSnapshot).where(PricingSnapshot.source == MODELS_DEV_PENDING_SOURCE).with_for_update()
        )
    ).scalar_one_or_none()
    if pending_row is not None and digest is not None and digest != snapshot_digest(pending_row.snapshot):
        await session.rollback()
        raise PendingSnapshotChanged("The pending models.dev data changed since it was reviewed")
    return pending_row


async def _delete_pending(session: AsyncSession, raw_snapshot: str) -> bool:
    result = await session.execute(
        delete(PricingSnapshot).where(
            PricingSnapshot.source == MODELS_DEV_PENDING_SOURCE, PricingSnapshot.snapshot == raw_snapshot
        )
    )
    # ``rowcount`` lives on CursorResult, and mypy sees the result of ``execute()`` as Result.
    return getattr(result, "rowcount", 0) == 1


async def confirm_price_refresh(
    session: AsyncSession, *, accepted_by: str = "operator", digest: str | None = None
) -> bool:
    """The delete is conditional on the row's content so two confirms never both apply, even where
    FOR UPDATE is a no-op (SQLite).
    """

    pending_row = await _lock_pending(session, digest)
    if pending_row is None:
        return False
    raw_snapshot = pending_row.snapshot
    try:
        index = await asyncio.to_thread(_parse_snapshot, raw_snapshot, current_index())
    except ValueError as exc:
        await session.rollback()
        raise PricingRefreshError("The pending models.dev data is invalid") from exc
    if not await _delete_pending(session, raw_snapshot):
        await session.rollback()
        return False

    accepted_at = datetime.now(UTC)
    active_row = await session.get(PricingSnapshot, MODELS_DEV_SOURCE)
    if active_row is None:
        session.add(PricingSnapshot(source=MODELS_DEV_SOURCE, snapshot=raw_snapshot))
    else:
        active_row.snapshot = raw_snapshot
    session.add(
        PricingSnapshotHistory(
            source=MODELS_DEV_SOURCE,
            accepted_at=accepted_at,
            accepted_by=accepted_by,
            model_count=len(index),
            snapshot=raw_snapshot,
        )
    )
    pruned = await _prune_history(session)
    try:
        await session.commit()
    except SQLAlchemyError as exc:
        await session.rollback()
        raise PricingRefreshError("Unable to save the latest models.dev data") from exc

    global _applied_updated_at
    add_accepted_generation(PriceGeneration(effective_at=accepted_at, index=index), history_pruned=pruned)
    # Another worker may have accepted a snapshot not loaded here, so the next tick reloads the history.
    _applied_updated_at = None
    return True


async def preview_pending_refresh(session: AsyncSession) -> PricingRefreshPreview | None:
    pending_row = await session.get(PricingSnapshot, MODELS_DEV_PENDING_SOURCE)
    if pending_row is None:
        return None
    try:
        latest = await asyncio.to_thread(_parse_snapshot, pending_row.snapshot)
    except ValueError as exc:
        raise PricingRefreshError("The pending models.dev data is invalid") from exc
    fetched_at = normalize_effective_at(pending_row.updated_at)
    return _build_preview(current_index(), latest, fetched_at, pending_row.snapshot)


@dataclass(frozen=True)
class AcceptedSnapshot:
    id: uuid.UUID
    accepted_at: datetime
    accepted_by: str
    model_count: int


# Each snapshot is the whole upstream price dataset, over a megabyte, and auto can add one daily, so
# history is a bounded window.
PRICING_SNAPSHOT_HISTORY_KEEP = 30


async def _prune_history(session: AsyncSession) -> bool:
    """Returns whether the history is now at its limit, so older accepts may be gone."""
    keep = (
        select(PricingSnapshotHistory.id)
        .where(PricingSnapshotHistory.source == MODELS_DEV_SOURCE)
        .order_by(PricingSnapshotHistory.accepted_at.desc())
        .limit(PRICING_SNAPSHOT_HISTORY_KEEP)
    )
    kept = {row for row in (await session.execute(keep)).scalars()}
    if len(kept) < PRICING_SNAPSHOT_HISTORY_KEEP:
        return False
    await session.execute(
        delete(PricingSnapshotHistory).where(
            PricingSnapshotHistory.source == MODELS_DEV_SOURCE,
            PricingSnapshotHistory.id.not_in(kept),
        )
    )
    return True


async def list_accepted_snapshots(session: AsyncSession, limit: int = 50) -> list[AcceptedSnapshot]:
    stmt = (
        select(
            PricingSnapshotHistory.id,
            PricingSnapshotHistory.accepted_at,
            PricingSnapshotHistory.accepted_by,
            PricingSnapshotHistory.model_count,
        )
        .where(PricingSnapshotHistory.source == MODELS_DEV_SOURCE)
        .order_by(PricingSnapshotHistory.accepted_at.desc())
        .limit(limit)
    )
    return [
        AcceptedSnapshot(
            id=row.id,
            accepted_at=normalize_effective_at(row.accepted_at),
            accepted_by=row.accepted_by,
            model_count=row.model_count,
        )
        for row in (await session.execute(stmt)).all()
    ]


async def _discard_unchanged(session: AsyncSession, preview: PricingRefreshPreview) -> bool:
    try:
        await reject_price_refresh(session, digest=preview.digest)
    except PendingSnapshotChanged:
        return False
    return True


async def poll_price_updates(session: AsyncSession, policy: str, config: GatewayConfig | None = None) -> str:
    # A catalog the metadata refresher fetched within half an interval is reused.
    reuse_within = config.pricing_refresh_interval_seconds / 2 if config is not None else 0.0
    preview = await prepare_price_refresh(session, config, reuse_within=reuse_within)
    if preview.changes_nothing:
        return "unchanged" if await _discard_unchanged(session, preview) else "pending"
    if policy == "auto" and preview.needs_review:
        logger.warning("Leaving the models.dev price update pending for review: %s", preview.review_reason)
        return "pending"
    if policy == "auto":
        try:
            applied = await confirm_price_refresh(session, accepted_by="schedule", digest=preview.digest)
        except PendingSnapshotChanged:
            return "pending"
        return "applied" if applied else "pending"
    return "pending"


async def claim_poll_tick(
    session: AsyncSession, interval_seconds: float, source: str = MODELS_DEV_POLL_CLAIM_SOURCE
) -> bool:
    """One conditional UPDATE claims the tick so replicas do not each confirm the same update under
    auto; a claim older than an interval is void.
    """
    now = datetime.now(UTC)
    result = await session.execute(
        update(PricingSnapshot)
        .where(
            PricingSnapshot.source == source,
            PricingSnapshot.updated_at <= now - timedelta(seconds=interval_seconds),
        )
        .values(updated_at=now)
    )
    # ``rowcount`` lives on CursorResult, and mypy sees the result of ``execute()`` as Result.
    if getattr(result, "rowcount", 0) == 1:
        await session.commit()
        return True
    # Either a sibling holds the tick or the row was never written; the insert decides, and losing
    # that race is a sibling's claim too.
    session.add(PricingSnapshot(source=source, snapshot="", updated_at=now))
    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        return False
    return True


class ModelsDevPriceUpdates:
    """Each step opens its own session and commits there, so the caller holds none across a step."""

    def __init__(self, config: GatewayConfig) -> None:
        self.config = config

    async def claim(self, interval_seconds: float) -> bool:
        async with create_session() as session:
            return await claim_poll_tick(session, interval_seconds)

    async def fetch(self) -> PricingRefreshPreview | None:
        async with create_session() as session:
            preview = await prepare_price_refresh(session, self.config)
            if not preview.changes_nothing:
                return preview
            await _discard_unchanged(session, preview)
            return None

    async def poll(self, policy: str) -> str:
        async with create_session() as session:
            return await poll_price_updates(session, policy, self.config)

    async def approve(self, digest: str) -> bool:
        async with create_session() as session:
            return await confirm_price_refresh(session, digest=digest)


async def reject_price_refresh(session: AsyncSession, *, digest: str | None = None) -> bool:
    """Reject means not now: nothing records it, so the next check under review re-pends the same
    update.
    """

    pending_row = await _lock_pending(session, digest)
    if pending_row is None:
        return False
    deleted = await _delete_pending(session, pending_row.snapshot)
    try:
        await session.commit()
    except SQLAlchemyError as exc:
        await session.rollback()
        raise PricingRefreshError("Unable to discard the pending models.dev data") from exc
    return deleted


async def _get_active_snapshot_row(session: AsyncSession) -> PricingSnapshot | None:
    result = await session.execute(select(PricingSnapshot).where(PricingSnapshot.source == MODELS_DEV_SOURCE).limit(1))
    return result.scalar_one_or_none()


def _build_generations(
    history: list[tuple[datetime, str]], active: tuple[datetime, str] | None
) -> list[PriceGeneration]:
    """The active row is added on its own only when the history does not carry it."""
    rows = list(history)
    if active is not None and all(raw != active[1] for _, raw in rows):
        rows.append(active)
    generations: list[PriceGeneration] = []
    reuse: ModelsDevPriceIndex | None = None
    for effective_at, raw in rows:
        try:
            reuse = _parse_snapshot(raw, reuse)
            generations.append(PriceGeneration(effective_at=normalize_effective_at(effective_at), index=reuse))
        except ValueError:
            logger.warning("Ignoring invalid persisted %s pricing snapshot", MODELS_DEV_SOURCE)
    return generations


async def _active_updated_at(session: AsyncSession) -> datetime | None:
    try:
        return (
            await session.execute(select(PricingSnapshot.updated_at).where(PricingSnapshot.source == MODELS_DEV_SOURCE))
        ).scalar_one_or_none()
    except SQLAlchemyError:
        return None


async def _apply_persisted_snapshots(session: AsyncSession, active_row: PricingSnapshot) -> None:
    global _applied_updated_at
    active = (active_row.updated_at, active_row.snapshot)
    marker = active_row.updated_at
    rows = (
        await session.execute(
            select(PricingSnapshotHistory.accepted_at, PricingSnapshotHistory.snapshot)
            .where(PricingSnapshotHistory.source == MODELS_DEV_SOURCE)
            .order_by(PricingSnapshotHistory.accepted_at.desc())
            .limit(MAX_RESIDENT_GENERATIONS + 1)
        )
    ).all()
    # A full history window or a longer one means older accepts may be missing.
    complete = len(rows) <= MAX_RESIDENT_GENERATIONS and len(rows) < PRICING_SNAPSHOT_HISTORY_KEEP
    history = [(row.accepted_at, row.snapshot) for row in rows]
    generations = await asyncio.to_thread(_build_generations, history, active)
    _applied_updated_at = marker
    if generations:
        set_accepted_generations(generations, complete=complete)


async def load_persisted_price_snapshot(session: AsyncSession) -> None:

    active_row = await _get_active_snapshot_row(session)
    if active_row is None:
        return
    await _apply_persisted_snapshots(session, active_row)
    logger.info("Loaded persisted %s pricing snapshot", MODELS_DEV_SOURCE)


async def refresh_price_snapshot(session: AsyncSession) -> None:
    """The active row only appears or advances via confirm_price_refresh, so only its timestamp is
    read until it differs.
    """

    updated_at = await _active_updated_at(session)
    if updated_at is None or updated_at == _applied_updated_at:
        return
    active_row = await _get_active_snapshot_row(session)
    if active_row is None:
        return
    await _apply_persisted_snapshots(session, active_row)
    logger.info("Applied updated %s pricing snapshot accepted on another worker", MODELS_DEV_SOURCE)


async def run_price_snapshot_refresher(interval: float = PRICE_SNAPSHOT_REFRESH_TTL_SECONDS) -> None:
    """Every error is swallowed and retried: nothing would restart a dead refresher and the worker
    would serve frozen prices.
    """
    while True:
        await asyncio.sleep(interval)
        try:
            async with create_session() as db:
                await refresh_price_snapshot(db)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Pricing snapshot refresh failed; retrying in %ss", interval, exc_info=True)


def reset_price_refresh_state() -> None:

    global _applied_updated_at
    reset_generations()
    _applied_updated_at = None


def reset_catalog_refresh_state() -> None:
    global _catalog_applied_at
    clear_catalog_cache()
    _catalog_applied_at = None


def _catalog_text(catalog: ModelsDevCatalog, source: str) -> str:
    return json.dumps(catalog_document(catalog, source=source), separators=(",", ":"), ensure_ascii=False)


def _read_stored_catalog(raw: str) -> tuple[ModelsDevCatalog, str | None]:
    document = json.loads(raw)
    meta = document.get("_meta") if isinstance(document, dict) else None
    source = meta.get("source") if isinstance(meta, dict) else None
    return read_catalog_document(document), source if isinstance(source, str) else None


async def store_models_dev_catalog(session: AsyncSession, catalog: ModelsDevCatalog) -> bool:
    """An unchanged catalog is not rewritten so other workers read the row only on change; the
    stored base URL lets a worker on another one replace it.
    """
    global _catalog_applied_at
    raw = await asyncio.to_thread(_catalog_text, catalog, models_dev_base_url())
    row = await session.get(PricingSnapshot, MODELS_DEV_CATALOG_SOURCE)
    if row is not None and row.snapshot == raw:
        return False
    now = datetime.now(UTC)
    if row is None:
        session.add(PricingSnapshot(source=MODELS_DEV_CATALOG_SOURCE, snapshot=raw, updated_at=now))
    else:
        row.snapshot = raw
        row.updated_at = now
    await session.commit()
    _catalog_applied_at = now
    return True


async def load_stored_models_dev_catalog(session: AsyncSession) -> bool:
    """A row this version cannot read is logged once and skipped, so the worker keeps what it
    serves.
    """
    global _catalog_applied_at
    updated_at = (
        await session.execute(
            select(PricingSnapshot.updated_at).where(PricingSnapshot.source == MODELS_DEV_CATALOG_SOURCE)
        )
    ).scalar_one_or_none()
    if updated_at is None:
        return False
    updated_at = normalize_effective_at(updated_at)
    if updated_at == _catalog_applied_at:
        return False
    raw = (
        await session.execute(
            select(PricingSnapshot.snapshot).where(PricingSnapshot.source == MODELS_DEV_CATALOG_SOURCE)
        )
    ).scalar_one()
    _catalog_applied_at = updated_at
    try:
        catalog, source = await asyncio.to_thread(_read_stored_catalog, raw)
    except ValueError as exc:
        logger.warning("Ignoring the stored models.dev catalog: %s", exc)
        return False
    serve_catalog(catalog, updated_at, source)
    return True


async def _retry_catalog_download_soon(session: AsyncSession, interval_seconds: float) -> None:
    retry_at = datetime.now(UTC) - timedelta(seconds=interval_seconds - CATALOG_RETRY_SECONDS)
    await session.execute(
        update(PricingSnapshot)
        .where(PricingSnapshot.source == MODELS_DEV_CATALOG_CLAIM_SOURCE)
        .values(updated_at=retry_at)
    )
    await session.commit()


async def download_models_dev_catalog_if_due(config: GatewayConfig) -> bool:
    """A catalog from another base URL is replaced at the retry cadence, since the claim its
    download made was on the old source.
    """
    interval = catalog_refresh_interval(config)
    due_within = CATALOG_RETRY_SECONDS if catalog_source_changed() else interval
    async with create_session() as session:
        # Read first, so a tick with no download due writes nothing.
        claimed_at = (
            await session.execute(
                select(PricingSnapshot.updated_at).where(PricingSnapshot.source == MODELS_DEV_CATALOG_CLAIM_SOURCE)
            )
        ).scalar_one_or_none()
        if claimed_at is not None and datetime.now(UTC) - normalize_effective_at(claimed_at) < timedelta(
            seconds=due_within
        ):
            return False
        if not await claim_poll_tick(session, due_within, MODELS_DEV_CATALOG_CLAIM_SOURCE):
            return False
    try:
        catalog = await fetch_models_dev_document(reuse_within=interval / 2, fill_cache=True)
    except ModelsDevFetchError as exc:
        level = logging.ERROR if isinstance(exc, ModelsDevRefusedError) else logging.WARNING
        logger.log(level, "%s; keeping the stored copy", exc)
        async with create_session() as session:
            await _retry_catalog_download_soon(session, due_within)
        return False
    async with create_session() as session:
        await store_models_dev_catalog(session, catalog)
    return True


async def run_catalog_refresher(config: GatewayConfig, interval: float = PRICE_SNAPSHOT_REFRESH_TTL_SECONDS) -> None:
    """Re-checks background_catalog_enabled every tick because models_dev_metadata and
    models_dev_cache_ttl_seconds are runtime-settable.
    """
    settled = catalog_replacements()
    while True:
        try:
            async with create_session() as session:
                await load_stored_models_dev_catalog(session)
            if background_catalog_enabled(config):
                await download_models_dev_catalog_if_due(config)
        except asyncio.CancelledError:
            raise
        except DATABASE_ERRORS as exc:
            logger.warning(
                "models.dev catalog refresh failed (%s); retrying in %ss", describe_database_error(exc), interval
            )
        except Exception:
            logger.warning("models.dev catalog refresh failed; retrying in %ss", interval, exc_info=True)
        # With no caching every read replaces the catalog, so this would be a full pass at every tick.
        if config.models_dev_cache_ttl_seconds > 0 and (replaced := catalog_replacements()) != settled:
            settled = replaced
            settle_heap()
        await asyncio.sleep(interval)
