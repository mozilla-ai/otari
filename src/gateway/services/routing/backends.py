"""An unknown backend name is not an error: the policy serves its default target and warns once."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Protocol, runtime_checkable

from gateway.models.routing import WEIGHTED_BACKEND

__all__ = [
    "CHEAPEST_BACKEND",
    "PRIORITY_BACKEND",
    "WEIGHTED_BACKEND",
    "CheapestRouterBackend",
    "PriorityRouterBackend",
    "RouterBackend",
    "RoutingContext",
    "RoutingDecision",
    "backend_is_cheapest",
    "backend_is_priority",
    "backend_is_weighted",
    "clear_router_backend_cache",
    "get_router_backend",
    "known_backends",
    "owes_missing_backend_warning",
]

CHEAPEST_BACKEND = "cheapest"
PRIORITY_BACKEND = "priority"


@dataclass
class RoutingContext:
    user_id: str
    default_model: str
    """The policy's default target: what serves if the backend declines, and the
    safe choice a low-confidence decision leads with."""
    candidate_pool: list[str]
    """The policy's candidates, already filtered to what this caller may use."""
    workspace_id: uuid.UUID | None = None
    """The workspace this request bills to, when there is one. A backend that
    reads stored state partitions on it as well as on ``user_id``, so a user
    holding keys in two workspaces does not have one steer the other. ``None``
    only where there is no request (a synchronous surface), which is also where
    no backend is asked to rank."""
    weights: dict[str, float] = field(default_factory=dict)
    """Per-candidate traffic weights the policy declared, for a backend that takes
    its parameters from the policy document rather than from the environment. Empty
    for every other backend. Kept as declared: normalizing needs ``candidate_pool``,
    which is already filtered to this caller."""
    affinity: str | None = None
    """What ties this request to earlier turns of its conversation (its
    ``Otari-Conversation-Id``, else its prompt cache key, else a digest of its
    opening messages), for a backend that keeps a conversation on one provider.
    ``None`` when the request carries none of them."""

    costs: dict[str, Decimal | None] = field(default_factory=dict)
    """Estimated request cost by policy selector. Missing prices rank last."""


@dataclass
class RoutingDecision:
    """An empty ``ordered_models`` is a decline that leaves the policy's default target to serve."""

    ordered_models: list[str]
    confidence: float
    rationale: str
    log_decision: bool = True
    """Whether this decision earns its INFO line. A load balancer's draw is one
    line per request forever, and the usage row already records what served. The
    backend decides, because only it knows how often it is asked."""

    @classmethod
    def decline(cls, rationale: str) -> RoutingDecision:
        return cls(ordered_models=[], confidence=0.0, rationale=rationale)


@runtime_checkable
class RouterBackend(Protocol):
    async def rank(self, ctx: RoutingContext) -> RoutingDecision: ...


class CheapestRouterBackend:
    async def rank(self, ctx: RoutingContext) -> RoutingDecision:
        if not ctx.candidate_pool:
            return RoutingDecision.decline("no candidate in the pool is usable by this caller")

        def cost(selector: str) -> Decimal:
            estimate = ctx.costs.get(selector)
            return estimate if estimate is not None else Decimal("Infinity")

        return RoutingDecision(
            ordered_models=sorted(ctx.candidate_pool, key=cost),
            confidence=1.0,
            rationale="lowest estimated request cost first",
            log_decision=False,
        )


class PriorityRouterBackend:
    """The walker, not the backend, skips a candidate that a ``per: model`` rate limit has no room
    for.
    """

    async def rank(self, ctx: RoutingContext) -> RoutingDecision:
        pool = list(ctx.candidate_pool)
        if not pool:
            return RoutingDecision.decline("no candidate in the pool is usable by this caller")
        return RoutingDecision(
            ordered_models=pool,
            confidence=1.0,
            rationale=f"priority order ({', '.join(pool)})",
            log_decision=False,
        )


_warned_missing: set[tuple[uuid.UUID | None, str, str]] = set()


def clear_router_backend_cache() -> None:
    _warned_missing.clear()


def known_backends() -> tuple[str, ...]:
    return (CHEAPEST_BACKEND, PRIORITY_BACKEND, WEIGHTED_BACKEND)


def backend_is_cheapest(name: str | None) -> bool:
    return name is not None and name.strip().lower() == CHEAPEST_BACKEND


def backend_is_weighted(name: str | None) -> bool:
    return name is not None and name.strip().lower() == WEIGHTED_BACKEND


def backend_is_priority(name: str | None) -> bool:
    return name is not None and name.strip().lower() == PRIORITY_BACKEND


def owes_missing_backend_warning(workspace_id: uuid.UUID | None, policy_name: str, name: str) -> bool:
    key = (workspace_id, policy_name, name)
    if key in _warned_missing:
        return False
    _warned_missing.add(key)
    return True


def get_router_backend(name: str) -> RouterBackend | None:
    backend = name.strip().lower()
    if backend == CHEAPEST_BACKEND:
        return CheapestRouterBackend()
    if backend == PRIORITY_BACKEND:
        return PriorityRouterBackend()
    if backend == WEIGHTED_BACKEND:
        from gateway.services.routing.weighted import WeightedRouterBackend

        return WeightedRouterBackend()
    return None
