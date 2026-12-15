"""Stored routing policies, held in a process-wide cache.

Why a cache rather than a query per request: policy lookup happens on the hot
path, and it also has to answer from synchronous call sites that have no database
session (the same constraint that shaped ``alias_service``, whose design this
follows). So rows are loaded into the process and refreshed on a timer.

Consequences worth stating plainly, because one of them is a security property:

* A newly written policy takes up to :data:`POLICY_CACHE_TTL_SECONDS` to reach
  other workers and replicas. The worker that served the write refreshes
  immediately, so a single-process gateway is consistent at once.
* That window also applies to *removing* a candidate and to *attaching a
  mandatory guardrail*. For up to the TTL, other replicas keep serving the old
  plan. An operator tightening a policy for security reasons needs to know the
  change is eventually consistent, not immediate.

Layering: this sits alongside ``alias_service`` rather than inside
``services/routing/`` on purpose. The routing package depends on
``provider_kwargs`` (via ``model_access``) to resolve selectors, and
``provider_kwargs`` needs policy lookup to resolve a static policy name, so a
store inside that package would close an import cycle. Being a leaf peer keeps the
graph one-directional.

Scoping matches ``alias_service`` exactly, workspace included: a stored policy
belongs to one workspace and, within it, is either workspace-wide or scoped to
one user. A ``config.yml`` policy has no workspace and is in force in all of them. A lookup
that names no workspace reads the deployment's default, which is where a
deployment-wide write lands (``services/workspace_scope``).

A stored spec is validated on write and again on load. A row written by
a newer version whose schema this build does not understand is skipped with a
warning rather than crashing the loader, so one bad row cannot take routing down
for every other policy.
"""

import uuid
from dataclasses import dataclass, field

from pydantic import ValidationError
from sqlalchemy import Select, select
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.config import GatewayConfig
from gateway.core.database import create_session
from gateway.core.periodic_cache import PeriodicCache
from gateway.log_config import logger
from gateway.models.routing import PolicySpec, RoutingPolicy
from gateway.services.workspace_scope import lookup_default_workspace_id

__all__ = [
    "POLICY_CACHE_TTL_SECONDS",
    "cached_policies",
    "effective_policies",
    "load_policies_at_startup",
    "refresh_policy_cache",
    "reset_policy_cache",
    "resolve_effective_policy",
    "run_policy_refresher",
]

# Matches the alias cache's TTL: the two are the same kind of indirection, and
# having them converge at different rates would be a surprise nobody benefits from.
POLICY_CACHE_TTL_SECONDS = 30.0


@dataclass(frozen=True)
class _PolicySnapshot:
    workspace: dict[uuid.UUID, dict[str, PolicySpec]] = field(default_factory=dict)
    user: dict[uuid.UUID, dict[str, dict[str, PolicySpec]]] = field(default_factory=dict)
    default_workspace: uuid.UUID | None = None


async def _fetch_policy_snapshot(db: AsyncSession) -> _PolicySnapshot:
    rows = (await db.execute(select(RoutingPolicy))).scalars().all()
    fresh_global: dict[uuid.UUID, dict[str, PolicySpec]] = {}
    fresh_scoped: dict[uuid.UUID, dict[str, dict[str, PolicySpec]]] = {}
    for row in rows:
        spec = _parse(row)
        if spec is None:
            continue
        if row.user_id is None:
            fresh_global.setdefault(row.workspace_id, {})[row.name] = spec
        else:
            fresh_scoped.setdefault(row.workspace_id, {}).setdefault(row.user_id, {})[row.name] = spec
    default_workspace = await lookup_default_workspace_id(db)
    return _PolicySnapshot(workspace=fresh_global, user=fresh_scoped, default_workspace=default_workspace)


async def _load_policy_snapshot() -> _PolicySnapshot:
    async with create_session() as db:
        return await _fetch_policy_snapshot(db)


_store: PeriodicCache[_PolicySnapshot] = PeriodicCache(
    empty=_PolicySnapshot,
    loader=_load_policy_snapshot,
    name="Routing policy",
)


async def list_stored_policies(
    db: AsyncSession, *, workspaces: Select[uuid.UUID], workspace_id: uuid.UUID | None
) -> list[RoutingPolicy]:
    """Return the stored routing policies in these workspaces, by name, narrowed to ``workspace_id`` when given."""
    statement = select(RoutingPolicy).where(RoutingPolicy.workspace_id.in_(workspaces))
    if workspace_id is not None:
        statement = statement.where(RoutingPolicy.workspace_id == workspace_id)
    return list((await db.execute(statement.order_by(RoutingPolicy.name))).scalars().all())


def _scope(workspace_id: uuid.UUID | None) -> uuid.UUID | None:
    """The workspace a lookup reads, resolving "none given" to the default."""
    return workspace_id if workspace_id is not None else _store.snapshot.default_workspace


def cached_policies(user_id: str | None = None, *, workspace_id: uuid.UUID | None = None) -> dict[str, PolicySpec]:
    """The stored policies this worker last loaded. Empty before the first load."""
    scope = _scope(workspace_id)
    if scope is None:
        return {}
    snap = _store.snapshot
    if user_id is None:
        return dict(snap.workspace.get(scope, {}))
    return dict(snap.user.get(scope, {}).get(user_id, {}))


def _parse(row: RoutingPolicy) -> PolicySpec | None:
    try:
        return PolicySpec.model_validate(row.spec)
    except ValidationError:
        logger.warning(
            "Stored routing policy %r (workspace=%s, user=%s) does not validate against this build's schema; "
            "skipping it. Other policies are unaffected.",
            row.name,
            row.workspace_id,
            row.user_id,
            exc_info=True,
        )
        return None


async def refresh_policy_cache(db: AsyncSession) -> dict[uuid.UUID, dict[str, PolicySpec]]:
    """Reload the policy cache from the database and return the workspace-wide layers.

    Builds new dicts and rebinds, rather than clearing and refilling in place: the
    swap is then atomic from a concurrent reader's point of view, which matters
    now that resolving the default workspace puts an ``await`` in the middle.
    """
    snap = await _fetch_policy_snapshot(db)
    _store.replace(snap)
    return {workspace: dict(specs) for workspace, specs in snap.workspace.items()}


def reset_policy_cache() -> None:
    """Drop the cache so the next load starts clean (startup and tests)."""
    _store.reset()


def effective_policies(
    config: GatewayConfig, user_id: str | None = None, *, workspace_id: uuid.UUID | None = None
) -> dict[str, PolicySpec]:
    """Every policy in force for this caller: stored ones plus configured ones.

    Precedence is most-specific-last, matching aliases exactly:
    ``user-scoped stored > config.yml > workspace-wide stored``.
    Returns nothing when routing is disabled.
    """
    if not config.routing.enabled:
        return {}
    snap = _store.snapshot
    scope = _scope(workspace_id)
    stored = snap.workspace.get(scope, {}) if scope is not None else {}
    merged: dict[str, PolicySpec] = {**stored, **config.routing.policies}
    if user_id is not None and scope is not None:
        merged.update(snap.user.get(scope, {}).get(user_id, {}))
    return merged


def resolve_effective_policy(
    config: GatewayConfig,
    name: str,
    user_id: str | None = None,
    *,
    workspace_id: uuid.UUID | None = None,
) -> PolicySpec | None:
    """The policy ``name`` resolves to for this caller, or ``None``."""
    return effective_policies(config, user_id, workspace_id=workspace_id).get(name)


def all_policy_names(config: GatewayConfig) -> set[str]:
    """Every name that is a policy to somebody, in any scope.

    Scope-blind on purpose, like ``all_alias_names``, across workspaces as well
    as users: for writes that must refuse to treat a policy name as a real model
    key, the name means "policy" to at least one caller, so storing it as a model
    key would be dead data regardless of whose request arrives.
    """
    if not config.routing.enabled:
        return set()
    snap = _store.snapshot
    names = set(config.routing.policies)
    for workspace_names in snap.workspace.values():
        names |= set(workspace_names)
    for per_user in snap.user.values():
        for scoped in per_user.values():
            names |= set(scoped)
    return names


async def run_policy_refresher(interval: float = POLICY_CACHE_TTL_SECONDS) -> None:
    """Reload the policy cache forever, so other writers' policies arrive."""
    await _store.run_refresher(interval, name="Routing policy")


async def load_policies_at_startup(db: AsyncSession) -> None:
    """Prime the cache so the first request does not race the first refresh."""
    reset_policy_cache()
    try:
        policies = await refresh_policy_cache(db)
    except Exception:
        logger.exception("Failed to load routing policies; continuing with config policies only")
        return
    snap = _store.snapshot
    workspace_global = sum(len(names) for names in policies.values())
    scoped = sum(len(names) for per_user in snap.user.values() for names in per_user.values())
    if workspace_global or scoped:
        logger.info(
            "Loaded %d workspace-wide and %d user-scoped routing policy/policies across %d workspace(s)",
            workspace_global,
            scoped,
            len(set(snap.workspace) | set(snap.user)),
        )
