"""Policy changes, including removing a candidate or attaching a mandatory guardrail, take up to
POLICY_CACHE_TTL_SECONDS to reach other replicas.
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

# Matches the alias cache's TTL so the two indirections converge at the same rate.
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
    statement = select(RoutingPolicy).where(RoutingPolicy.workspace_id.in_(workspaces))
    if workspace_id is not None:
        statement = statement.where(RoutingPolicy.workspace_id == workspace_id)
    return list((await db.execute(statement.order_by(RoutingPolicy.name))).scalars().all())


def _scope(workspace_id: uuid.UUID | None) -> uuid.UUID | None:
    return workspace_id if workspace_id is not None else _store.snapshot.default_workspace


def cached_policies(user_id: str | None = None, *, workspace_id: uuid.UUID | None = None) -> dict[str, PolicySpec]:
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
    """Rebinds new dicts rather than refilling in place, so the swap is atomic to concurrent readers
    despite the await.
    """
    snap = await _fetch_policy_snapshot(db)
    _store.replace(snap)
    return {workspace: dict(specs) for workspace, specs in snap.workspace.items()}


def reset_policy_cache() -> None:
    _store.reset()


def effective_policies(
    config: GatewayConfig, user_id: str | None = None, *, workspace_id: uuid.UUID | None = None
) -> dict[str, PolicySpec]:
    """On a name clash, user-scoped stored wins over config.yml, which wins over workspace-wide
    stored.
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
    return effective_policies(config, user_id, workspace_id=workspace_id).get(name)


def all_policy_names(config: GatewayConfig) -> set[str]:
    """Scope-blind on purpose: a policy name means policy to someone, so storing it as a model key
    would be dead data.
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
    await _store.run_refresher(interval, name="Routing policy")


async def load_policies_at_startup(db: AsyncSession) -> None:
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
