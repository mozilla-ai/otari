"""An unknown backend name is not an error: the policy serves its default target and warns once."""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from gateway.models.routing import DECISIONS_BACKEND, WEIGHTED_BACKEND
from gateway.types.decision_charge import DecisionCharge

__all__ = [
    "DECISIONS_BACKEND",
    "PRIORITY_BACKEND",
    "WEIGHTED_BACKEND",
    "DecisionBillingError",
    "DecisionCharge",
    "PriorityRouterBackend",
    "RouterBackend",
    "RoutingContext",
    "RoutingDecision",
    "backend_is_decisions",
    "backend_is_priority",
    "backend_is_weighted",
    "clear_router_backend_cache",
    "get_router_backend",
    "known_backends",
    "owes_missing_backend_warning",
]

PRIORITY_BACKEND = "priority"


class DecisionBillingError(Exception):
    """Wraps a billing failure so ``decide_ordering`` propagates it instead of declining."""

    def __init__(self, cause: BaseException) -> None:
        super().__init__(str(cause))
        self.cause = cause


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
    policy_name: str = ""
    """The policy the request named. A backend that remembers a decision keys on it,
    so two policies asking the same question keep separate answers."""
    decision_model: str | None = None
    """The decision model the policy names, for the decisions backend, as
    ``<provider>:<model>``. ``None`` for every other backend."""
    criteria: str | None = None
    """The policy's own words for how the routing must be, for the decisions backend."""
    task: str | None = None
    """What the caller asked for, as plain text: the request's first user message,
    which is the task a routing decision is about. ``None`` where the surface has no
    prompt or the caller sent none, which is also where a decision cannot be
    about a task."""
    session_id: str | None = None
    """The caller's conversation id (``Otari-Conversation-Id``), which is what a
    decision that is expensive to make is remembered under."""
    session_ttl_seconds: float = 1800.0
    """How long one session's decision stands before it is asked again."""
    affinity: str | None = None
    """What ties this request to earlier turns of its conversation (its
    ``Otari-Conversation-Id``, else its prompt cache key, else a digest of its
    opening messages), for a backend that keeps a conversation on one provider.
    ``None`` when the request carries none of them."""
    on_charge: Callable[[DecisionCharge], Awaitable[None]] | None = field(default=None, repr=False, compare=False)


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
    charge: DecisionCharge | None = None
    """What asking this backend cost, where it costs anything. ``None`` for a
    backend that answers from the policy alone, and for a decision this session
    already paid for."""

    @classmethod
    def decline(cls, rationale: str) -> RoutingDecision:
        return cls(ordered_models=[], confidence=0.0, rationale=rationale)


@runtime_checkable
class RouterBackend(Protocol):
    async def rank(self, ctx: RoutingContext) -> RoutingDecision: ...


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
    # Imported inside the function, as ``get_router_backend`` does, because
    # ``decisions`` imports this module at module scope.
    from gateway.services.routing.decisions import clear_smart_routing_memory

    clear_smart_routing_memory()


def known_backends() -> tuple[str, ...]:
    return (DECISIONS_BACKEND, PRIORITY_BACKEND, WEIGHTED_BACKEND)


def backend_is_decisions(name: str | None) -> bool:
    return name is not None and name.strip().lower() == DECISIONS_BACKEND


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
    if backend == PRIORITY_BACKEND:
        return PriorityRouterBackend()
    if backend == DECISIONS_BACKEND:
        # Instantiated per call like the weighted backend: what it asks arrives on
        # the RoutingContext, and the session memory it reads is the module's.
        from gateway.services.routing.decisions import DecisionRouterBackend

        return DecisionRouterBackend()
    if backend == WEIGHTED_BACKEND:
        from gateway.services.routing.weighted import WeightedRouterBackend

        return WeightedRouterBackend()
    return None
