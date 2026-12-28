"""A conversation's ``affinity`` seeds its draw so its turns keep one provider; zero-weight
candidates trail in declared order.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Mapping, Sequence

from gateway.models.routing import WEIGHTED_BACKEND
from gateway.services.routing.backends import RoutingContext, RoutingDecision

__all__ = [
    "WeightedRouterBackend",
    "declared_shares",
    "describe_split",
    "explain_ordering",
    "weighted_ordering",
]

# One process-wide stream, since a backend is built per request and a fresh Random would re-seed
# from OS entropy each time.
_DEFAULT_RNG = random.Random()


def declared_shares(weights: Mapping[str, float], pool: Sequence[str]) -> dict[str, float]:
    """Shares are normalized over the filtered pool, and an all-zero pool reports the head at 100%,
    matching what the draw does.
    """
    if not pool:
        return {}
    raw = {selector: max(0.0, float(weights.get(selector, 0.0))) for selector in pool}
    total = sum(raw.values())
    if total <= 0:
        return {selector: 100.0 if index == 0 else 0.0 for index, selector in enumerate(pool)}
    return {selector: weight * 100.0 / total for selector, weight in raw.items()}


def weighted_ordering(pool: Sequence[str], weights: Mapping[str, float], rng: random.Random) -> list[str]:
    remaining = list(pool)
    ordered: list[str] = []
    while remaining:
        weighted = [(selector, max(0.0, float(weights.get(selector, 0.0)))) for selector in remaining]
        total = sum(weight for _, weight in weighted)
        if total <= 0:
            # Candidates with no share keep declared order, so a drained provider is a predictable
            # last resort.
            ordered.extend(remaining)
            break
        draw = rng.random() * total
        cumulative = 0.0
        # Float drift can leave ``draw`` past the last boundary; fall back to the last positive
        # weight so a zero-weight candidate never wins.
        picked = next(selector for selector, weight in reversed(weighted) if weight > 0)
        for selector, weight in weighted:
            if weight <= 0:
                continue
            cumulative += weight
            if draw < cumulative:
                picked = selector
                break
        ordered.append(picked)
        remaining.remove(picked)
    return ordered


def explain_ordering(pool: Sequence[str], weights: Mapping[str, float]) -> list[str]:
    shares = declared_shares(weights, pool)
    positions = {selector: index for index, selector in enumerate(pool)}
    return sorted(pool, key=lambda selector: (-shares[selector], positions[selector]))


def describe_split(pool: Sequence[str], weights: Mapping[str, float]) -> str:
    shares = declared_shares(weights, pool)
    return ", ".join(f"{selector} {shares[selector]:.0f}%" for selector in explain_ordering(pool, weights))


class WeightedRouterBackend:
    def __init__(self, rng: random.Random | None = None) -> None:
        self._rng = rng if rng is not None else _DEFAULT_RNG

    def _rng_for(self, ctx: RoutingContext) -> random.Random:
        if not ctx.affinity:
            return self._rng
        seed = hashlib.sha256(f"{ctx.workspace_id}\0{ctx.user_id}\0{ctx.affinity}".encode()).digest()
        return random.Random(int.from_bytes(seed[:8], "big"))

    async def rank(self, ctx: RoutingContext) -> RoutingDecision:
        pool = list(ctx.candidate_pool)
        if not pool:
            return RoutingDecision.decline("no candidate in the pool is usable by this caller")
        if not ctx.weights:
            return RoutingDecision.decline(f"policy declares no weights for router '{WEIGHTED_BACKEND}'")
        ordered = weighted_ordering(pool, ctx.weights, self._rng_for(ctx))
        shares = declared_shares(ctx.weights, pool)
        return RoutingDecision(
            ordered_models=ordered,
            confidence=shares[ordered[0]] / 100.0,
            rationale=f"weighted split ({describe_split(pool, ctx.weights)})",
            log_decision=False,
        )
