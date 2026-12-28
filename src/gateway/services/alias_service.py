"""Precedence is user-scoped, then ``config.yml``, then workspace-wide stored; the process cache
converges within ``ALIAS_CACHE_TTL_SECONDS``.
"""

import uuid
from dataclasses import dataclass, field

from sqlalchemy import Select, select
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.config import GatewayConfig
from gateway.core.database import create_session
from gateway.core.periodic_cache import PeriodicCache
from gateway.log_config import logger
from gateway.models.providers import ModelAlias
from gateway.services.workspace_scope import lookup_default_workspace_id

ALIAS_CACHE_TTL_SECONDS = 30.0


@dataclass(frozen=True)
class _AliasSnapshot:
    workspace: dict[uuid.UUID, dict[str, str]] = field(default_factory=dict)
    user: dict[uuid.UUID, dict[str, dict[str, str]]] = field(default_factory=dict)
    default_workspace: uuid.UUID | None = None


async def _fetch_alias_snapshot(db: AsyncSession) -> _AliasSnapshot:
    rows = (await db.execute(select(ModelAlias))).scalars().all()
    fresh_global: dict[uuid.UUID, dict[str, str]] = {}
    fresh_scoped: dict[uuid.UUID, dict[str, dict[str, str]]] = {}
    for row in rows:
        if row.user_id is None:
            fresh_global.setdefault(row.workspace_id, {})[row.name] = row.target
        else:
            fresh_scoped.setdefault(row.workspace_id, {}).setdefault(row.user_id, {})[row.name] = row.target
    default_workspace = await lookup_default_workspace_id(db)
    return _AliasSnapshot(workspace=fresh_global, user=fresh_scoped, default_workspace=default_workspace)


async def _load_alias_snapshot() -> _AliasSnapshot:
    async with create_session() as db:
        return await _fetch_alias_snapshot(db)


_store: PeriodicCache[_AliasSnapshot] = PeriodicCache(
    empty=_AliasSnapshot,
    loader=_load_alias_snapshot,
    name="Model alias",
)


async def list_stored_aliases(
    db: AsyncSession, *, workspaces: Select[uuid.UUID], workspace_id: uuid.UUID | None
) -> list[ModelAlias]:
    statement = select(ModelAlias).where(ModelAlias.workspace_id.in_(workspaces))
    if workspace_id is not None:
        statement = statement.where(ModelAlias.workspace_id == workspace_id)
    return list((await db.execute(statement.order_by(ModelAlias.name))).scalars().all())


def _scope(workspace_id: uuid.UUID | None) -> uuid.UUID | None:
    return workspace_id if workspace_id is not None else _store.snapshot.default_workspace


def cached_aliases(user_id: str | None = None, *, workspace_id: uuid.UUID | None = None) -> dict[str, str]:
    scope = _scope(workspace_id)
    if scope is None:
        return {}
    snap = _store.snapshot
    if user_id is None:
        return dict(snap.workspace.get(scope, {}))
    return dict(snap.user.get(scope, {}).get(user_id, {}))


async def refresh_alias_cache(db: AsyncSession) -> dict[uuid.UUID, dict[str, str]]:
    """Builds fresh dicts and rebinds them: the default workspace resolves with an ``await``, and
    clearing in place would let a request see an empty map.
    """
    snap = await _fetch_alias_snapshot(db)
    _store.replace(snap)
    return {workspace: dict(names) for workspace, names in snap.workspace.items()}


def reset_alias_cache() -> None:
    _store.reset()


def effective_aliases(
    config: GatewayConfig, user_id: str | None = None, *, workspace_id: uuid.UUID | None = None
) -> dict[str, str]:
    """User aliases win over ``config.yml``, which wins over stored workspace-wide ones; a caller
    with no user sees only the latter two.
    """
    snap = _store.snapshot
    scope = _scope(workspace_id)
    stored = snap.workspace.get(scope, {}) if scope is not None else {}
    merged = {**stored, **config.aliases}
    if user_id is not None and scope is not None:
        merged.update(snap.user.get(scope, {}).get(user_id, {}))
    return merged


def resolve_effective_alias(
    config: GatewayConfig, name: str, user_id: str | None = None, *, workspace_id: uuid.UUID | None = None
) -> str | None:
    target = effective_aliases(config, user_id, workspace_id=workspace_id).get(name)
    return target if isinstance(target, str) and target else None


def all_alias_names(config: GatewayConfig) -> set[str]:
    """Scope-blind on purpose: a name that is an alias to at least one caller would be dead data as
    a model key.
    """
    snap = _store.snapshot
    names = set(config.aliases)
    for workspace_names in snap.workspace.values():
        names |= set(workspace_names)
    for per_user in snap.user.values():
        for scoped in per_user.values():
            names |= set(scoped)
    return names


async def run_alias_refresher(interval: float = ALIAS_CACHE_TTL_SECONDS) -> None:
    await _store.run_refresher(interval, name="Model alias")


async def load_aliases_at_startup(db: AsyncSession) -> None:
    reset_alias_cache()
    try:
        aliases = await refresh_alias_cache(db)
    except Exception:
        logger.exception("Failed to load model aliases; continuing with config aliases only")
        return
    snap = _store.snapshot
    workspace_global = sum(len(names) for names in aliases.values())
    scoped = sum(len(names) for per_user in snap.user.values() for names in per_user.values())
    if workspace_global or scoped:
        logger.info(
            "Loaded %d workspace-wide and %d user-scoped model alias(es) across %d workspace(s)",
            workspace_global,
            scoped,
            len(set(snap.workspace) | set(snap.user)),
        )
