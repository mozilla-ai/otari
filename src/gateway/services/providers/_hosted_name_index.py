"""Selector resolution is synchronous and holds no session, so names live in a process-wide map
refreshed on a TTL and after a write. Each provider's declared routing locality, which a routing
policy with ``eligibility`` reads, is held beside them.
"""

import asyncio
from collections.abc import Collection, Sequence
from contextvars import ContextVar

from gateway.core.config import REGION_SEPARATOR, GatewayConfig, region_instance
from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work
from gateway.log_config import logger
from gateway.models.providers import HostedProviderRegion
from gateway.repositories.providers import HostedProviderRegionRepository, HostedProviderRepository

HOSTED_NAME_INDEX_TTL_SECONDS = 30.0

_names: dict[str, str] = {}
_zero_retention: frozenset[str] = frozenset()
_locations: dict[str, tuple[str | None, ...]] = {}
# Each hosted provider's own name -> where the operator declares its inference
# runs (``local``, ``private``, ``cloud``), for those that declared it.
_localities: dict[str, str] = {}
_region_parents: dict[str, str] = {}
_providers: frozenset[str] = frozenset()
# A refresh whose read began earlier never replaces what a later one already published.
_refresh_count = 0
_published_refresh = 0
# Writes this worker made are numbered, so a refresh whose read began before one replays it rather
# than overwriting with an older snapshot.
_write_count = 0
_recent_writes: dict[str, tuple[int, str | None]] = {}
_recent_retention: dict[str, tuple[int, bool]] = {}


def hosted_implementation(name: str) -> str | None:
    return _names.get(name)


def hosted_region_parent(name: str) -> str | None:
    """A region another worker just added is still recognized by its provider's name, so its price
    falls back to the provider's from the first request.
    """
    if (parent := _region_parents.get(name)) is not None:
        return parent
    if name in _providers:
        return None
    base, separator, slug = name.rpartition(REGION_SEPARATOR)
    return base if separator and slug and base in _providers else None


_served_locations: ContextVar[dict[str, str | None] | None] = ContextVar("hosted_served_locations", default=None)


def remember_served_location(name: str, location: str | None) -> None:
    _served_locations.set({**(_served_locations.get() or {}), name: location})


def hosted_data_location(name: str) -> str | None:
    served = _served_locations.get()
    if served is not None and name in served:
        return served[name]
    locations = _locations.get(name, ())
    return locations[0] if len(locations) == 1 else None


def hosted_provider_named(name: str) -> bool:
    return name in _providers


def serving_data_locations(
    name: str,
    provider_location: str | None,
    regions: Sequence[HostedProviderRegion],
    provider_names: Collection[str],
) -> tuple[str | None, ...]:
    """The one place this is decided, so the catalog and the workspace narrowing cannot disagree."""
    if not regions:
        return (provider_location,)
    return tuple(location for _, location in _serving_regions(name, regions, provider_names))


def serving_region_data_locations(
    name: str, regions: Sequence[HostedProviderRegion], provider_names: Collection[str]
) -> dict[str, str | None]:
    return dict(_serving_regions(name, regions, provider_names))


def _serving_regions(
    name: str, regions: Sequence[HostedProviderRegion], provider_names: Collection[str]
) -> list[tuple[str, str | None]]:
    return [
        (region_instance(name, region.slug), region.data_location)
        for region in regions
        if region.enabled and region_instance(name, region.slug) not in provider_names
    ]


def hosted_zero_data_retention(name: str) -> bool:
    if name in _zero_retention:
        return True
    parent = hosted_region_parent(name)
    return parent is not None and parent in _zero_retention


def hosted_routing_locality(name: str) -> str | None:
    """Where the operator declares the hosted provider ``name`` runs its inference, or None when undeclared.

    A region (``tokenhub@sg``) answers its provider's declaration: a region has
    no locality of its own. None too for a name this worker holds no hosted
    provider for.
    """
    if (locality := _localities.get(name)) is not None:
        return locality
    parent = hosted_region_parent(name)
    return _localities.get(parent) if parent is not None else None


class HostedRegionIndex:
    """The region lookups the composition root registers where a name is priced, re-keyed, recorded or routed."""

    parent_of = staticmethod(hosted_region_parent)
    data_location_of = staticmethod(hosted_data_location)
    routing_locality_of = staticmethod(hosted_routing_locality)


def hosted_data_locations(name: str) -> tuple[str | None, ...]:
    return _locations.get(name, ())


def remember_hosted_zero_data_retention(name: str, declared: bool) -> None:
    global _zero_retention  # noqa: PLW0603

    _recent_retention[name] = (_next_write(), declared)
    _zero_retention = _zero_retention | {name} if declared else _zero_retention - {name}


def _next_write() -> int:
    global _write_count  # noqa: PLW0603

    _write_count += 1
    return _write_count


def _record_write(name: str, implementation: str | None) -> None:
    _recent_writes[name] = (_next_write(), implementation)
    if implementation is None:
        _names.pop(name, None)
    else:
        _names[name] = implementation


def remember_hosted_name(name: str, implementation: str) -> None:
    _record_write(name, implementation if name != implementation else None)


def forget_hosted_name(name: str) -> None:
    _record_write(name, None)


async def refresh_hosted_name_index(uow: UnitOfWork, config: GatewayConfig) -> None:
    """A write made while the read was in flight is newer than the snapshot, so it is replayed over
    it rather than lost.
    """
    global _names, _recent_retention, _recent_writes, _zero_retention, _locations, _region_parents, _providers  # noqa: PLW0603
    global _refresh_count, _published_refresh, _localities  # noqa: PLW0603

    _refresh_count += 1
    number = _refresh_count
    read_from = _write_count
    async with uow:
        rows = await HostedProviderRepository(uow).list_all()
        regions = await HostedProviderRegionRepository(uow).list_for_providers([row.id for row in rows])
    entries = config.hosted_provider_entries()
    names = {name: entry.provider for name, entry in entries.items()}
    names.update({row.name: row.provider for row in rows})
    declared = {name for name, entry in entries.items() if entry.zero_data_retention}
    locations: dict[str, tuple[str | None, ...]] = {name: (entry.data_location,) for name, entry in entries.items()}
    localities = {name: entry.routing_locality for name, entry in entries.items() if entry.routing_locality is not None}
    parents: dict[str, str] = {}
    providers = frozenset(entries) | frozenset(row.name for row in rows)
    for row in rows:
        if row.zero_data_retention:
            declared.add(row.name)
        else:
            declared.discard(row.name)
        # A row wins over an entry of the same name, an undeclared row included.
        if row.routing_locality is not None:
            localities[row.name] = row.routing_locality
        else:
            localities.pop(row.name, None)
        # A region a provider of its whole name shadows does not serve, so it is not where data may go.
        locations[row.name] = serving_data_locations(row.name, row.data_location, regions.get(row.id, []), providers)
    for row in rows:
        for region in regions.get(row.id, []):
            instance = region_instance(row.name, region.slug)
            if instance in providers:
                continue
            names[instance] = row.provider
            locations[instance] = (region.data_location,)
            parents[instance] = row.name
    if number < _published_refresh:
        return
    fresh = {name: implementation for name, implementation in names.items() if name != implementation}
    newer = {name: write for name, write in _recent_writes.items() if write[0] > read_from}
    for name, (_, implementation) in newer.items():
        if implementation is None:
            fresh.pop(name, None)
        else:
            fresh[name] = implementation
    retention = _replay(_recent_retention, read_from, declared)
    _names, _recent_writes, _recent_retention, _zero_retention = fresh, newer, retention, frozenset(declared)
    _locations, _region_parents, _providers, _published_refresh = locations, parents, providers, number
    _localities = localities


def _replay(journal: dict[str, tuple[int, bool]], read_from: int, members: set[str]) -> dict[str, tuple[int, bool]]:
    newer = {name: write for name, write in journal.items() if write[0] > read_from}
    for name, (_, member) in newer.items():
        if member:
            members.add(name)
        else:
            members.discard(name)
    return newer


def reset_hosted_name_index() -> None:
    global _names, _recent_retention, _recent_writes, _zero_retention, _locations, _region_parents, _providers  # noqa: PLW0603
    global _published_refresh, _localities  # noqa: PLW0603

    _names, _recent_writes, _recent_retention, _zero_retention, _locations = {}, {}, {}, frozenset(), {}
    _region_parents, _providers, _published_refresh, _localities = {}, frozenset(), 0, {}


async def _refresh_on_a_session_of_its_own(config: GatewayConfig) -> None:
    async with create_unit_of_work() as uow:
        await refresh_hosted_name_index(uow, config)


async def load_hosted_names_at_startup(config: GatewayConfig) -> None:
    reset_hosted_name_index()
    try:
        await _refresh_on_a_session_of_its_own(config)
    except DATABASE_ERRORS as exc:
        # By class only: a database error's message can carry the row it read.
        logger.error(
            "Failed to load hosted provider names (%s); a named hosted provider is unreachable until the next refresh",
            describe_database_error(exc),
        )
    except Exception:
        logger.exception("Failed to load hosted provider names; a named hosted provider is unreachable until then")


async def run_hosted_name_refresher(config: GatewayConfig, interval: float = HOSTED_NAME_INDEX_TTL_SECONDS) -> None:
    while True:
        await asyncio.sleep(interval)
        try:
            await _refresh_on_a_session_of_its_own(config)
        except asyncio.CancelledError:
            raise
        except DATABASE_ERRORS as exc:
            logger.warning(
                "Hosted provider name refresh failed (%s); retrying in %ss", describe_database_error(exc), interval
            )
        except Exception:
            logger.warning("Hosted provider name refresh failed; retrying in %ss", interval, exc_info=True)
