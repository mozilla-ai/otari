"""Candidates are filtered before the backend ranks them, so a router never picks a model the
caller's allow-list forbids.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from any_llm.exceptions import AnyLLMError

from gateway.core.config import GatewayConfig
from gateway.log_config import logger
from gateway.models.routing import PolicySpec
from gateway.services.model_access import is_model_allowed
from gateway.services.provider_kwargs import resolve_provider_selector
from gateway.services.routing.backends import (
    DecisionBillingError,
    RoutingContext,
    backend_is_decisions,
    backend_is_priority,
    backend_is_weighted,
    get_router_backend,
    known_backends,
    owes_missing_backend_warning,
)
from gateway.services.routing.compiler import DroppedCandidate, RouterOrdering
from gateway.services.routing.weighted import declared_shares, describe_split, explain_ordering
from gateway.types.decision_charge import DecisionCharge

__all__ = [
    "ROUTER_DEADLINE_SECONDS",
    "RoutingSignal",
    "WeightedShare",
    "decide_ordering",
    "explain_router_ordering",
    "filter_router_pool",
    "usable_candidates",
]

ROUTER_DEADLINE_SECONDS = 5.0


@dataclass(frozen=True)
class RoutingSignal:
    conversation_id: str | None = None
    """The client's ``Otari-Conversation-Id``."""
    task: str | None = None
    """What the request asks for, as plain text: its first user message.

    The task a decision model is asked about (``router: decisions``). Absent on a
    surface that has no prompt, and on a request whose messages carry no user text:
    the decision is then asked under the criteria alone, with a statement that no
    task was given, and no task digest can key a remembered answer.
    """
    prompt_cache_key: str | None = None
    """The caller's own ``prompt_cache_key``, which automatic routing keeps a conversation on without a session."""
    opening: str | None = None
    """A digest of the conversation's opening messages, which automatic routing falls back to last."""
    opted_out: bool = False
    """The client sent ``Otari-Router: off`` for this request."""


def _affinity(signal: RoutingSignal) -> str | None:
    if signal.conversation_id:
        return f"conversation:{signal.conversation_id}"
    if signal.prompt_cache_key:
        return f"prompt_cache_key:{signal.prompt_cache_key}"
    if signal.opening:
        return f"opening:{signal.opening}"
    return None


async def decide_ordering(
    config: GatewayConfig,
    spec: PolicySpec,
    *,
    policy_name: str,
    user_id: str | None,
    allowlist: list[str] | None,
    signal: RoutingSignal | None,
    workspace_id: uuid.UUID | None = None,
    on_charge: Callable[[DecisionCharge], Awaitable[None]] | None = None,
) -> RouterOrdering | None:
    """Returns ``None`` for no router, unknown backend or no request; an empty ordering means the
    router declined.
    """
    backend_name = spec.router_backend
    if backend_name is None:
        return None
    if signal is None:
        return None
    if signal.opted_out:
        return RouterOrdering([], rationale="caller sent Otari-Router: off")

    backend = get_router_backend(backend_name)
    if backend is None:
        # Warn here, not in the compiler, which also runs with no request (``explain``, the CLI).
        if owes_missing_backend_warning(workspace_id, policy_name, backend_name):
            logger.warning(
                "Routing policy '%s' names router backend '%s', which this build does not have, so the "
                "policy serves '%s' on every request. Available backends: %s. Logged once per policy and "
                "workspace per process.",
                policy_name,
                backend_name,
                spec.default_target,
                ", ".join(known_backends()),
            )
        return None
    pool, dropped = filter_router_pool(
        config, spec.router_candidates, user_id=user_id, allowlist=allowlist, workspace_id=workspace_id
    )
    default_model = spec.default_target
    if not pool:
        return RouterOrdering([], rationale="no candidate in the pool is usable by this caller", dropped=dropped)

    # The decision model and criteria are the decisions backend's parameters, and
    # the schema guarantees they are there whenever it is the named backend.
    decisions = backend_is_decisions(backend_name)
    entry = spec.router_entry if decisions else None
    context = RoutingContext(
        user_id=user_id or "",
        default_model=default_model,
        candidate_pool=pool,
        workspace_id=workspace_id,
        weights=spec.router_weights,
        policy_name=policy_name,
        decision_model=entry.model if entry is not None else None,
        criteria=entry.criteria if entry is not None else None,
        task=signal.task,
        session_id=signal.conversation_id,
        session_ttl_seconds=float(config.smart_routing.session_ttl_seconds),
        affinity=_affinity(signal),
        on_charge=on_charge,
    )
    try:
        async with asyncio.timeout(ROUTER_DEADLINE_SECONDS):
            decision = await backend.rank(context)
    except DecisionBillingError as exc:
        raise exc.cause from exc
    except Exception as exc:
        logger.warning(
            "Router '%s' on policy '%s' failed or timed out (%s); serving '%s'",
            backend_name,
            policy_name,
            type(exc).__name__,
            spec.default_target,
        )
        return RouterOrdering([], rationale=f"router error ({type(exc).__name__})", dropped=dropped)
    logger.log(
        logging.INFO if decision.log_decision else logging.DEBUG,
        "Router '%s' on policy '%s': %s (confidence=%.2f) -> %s",
        backend_name,
        policy_name,
        decision.rationale,
        decision.confidence,
        decision.ordered_models[0] if decision.ordered_models else "policy default",
    )
    return RouterOrdering(
        selectors=list(decision.ordered_models),
        confidence=decision.confidence,
        rationale=decision.rationale,
        dropped=dropped,
        charge=decision.charge,
    )


@dataclass(frozen=True)
class WeightedShare:
    """``selector`` is the policy's spelling; ``canonical`` is ``instance:model``, which the CLI
    matches against compiled attempts.
    """

    selector: str
    canonical: str
    share_pct: float


def explain_router_ordering(
    config: GatewayConfig,
    spec: PolicySpec,
    *,
    user_id: str | None = None,
    allowlist: list[str] | None = None,
    workspace_id: uuid.UUID | None = None,
) -> tuple[RouterOrdering | None, list[WeightedShare]]:
    """Explain shows the weighted split rather than a draw, and keeps the declared pool so filtered
    candidates appear in ``dropped``.
    """
    if backend_is_priority(spec.router_backend):
        declared = spec.router_candidates
        rationale = f"priority order ({', '.join(declared)})"
        ordering = RouterOrdering(selectors=declared, confidence=1.0, rationale=rationale)
        return ordering, []
    if backend_is_decisions(spec.router_backend):
        # The order is the decision model's, which needs a request's task to answer.
        # So this shows the pool as declared, which is what the compiler would walk
        # if the decision declined, and says where the real order comes from.
        declared = spec.router_candidates
        ordering = RouterOrdering(
            selectors=declared,
            confidence=0.0,
            rationale=(
                f"asks decision model '{spec.router_entry.model if spec.router_entry else ''}' for one of these, "
                "per session; shown as declared"
            ),
        )
        return ordering, []
    if not backend_is_weighted(spec.router_backend):
        return None, []
    declared = spec.router_candidates
    usable = usable_candidates(config, declared, user_id=user_id, allowlist=allowlist, workspace_id=workspace_id)
    weights = spec.router_weights
    shares = declared_shares(weights, usable)
    displayed: list[WeightedShare] = []
    for selector in explain_ordering(usable, weights):
        try:
            resolved = resolve_provider_selector(config, selector, user_id, workspace_id=workspace_id)
        except (ValueError, AnyLLMError):  # pragma: no cover - usable_candidates already resolved these
            continue
        displayed.append(
            WeightedShare(
                selector=selector,
                canonical=f"{resolved.instance}:{resolved.model}",
                share_pct=shares[selector],
            )
        )
    ordering = RouterOrdering(
        selectors=explain_ordering(declared, weights),
        confidence=(displayed[0].share_pct / 100.0) if displayed else 0.0,
        rationale=(
            f"weighted split ({describe_split(usable, weights)})"
            if usable
            else "no candidate in the split is usable by this caller"
        ),
    )
    return ordering, displayed


def filter_router_pool(
    config: GatewayConfig,
    candidates: list[str],
    *,
    user_id: str | None,
    allowlist: list[str] | None,
    workspace_id: uuid.UUID | None = None,
) -> tuple[list[str], list[DroppedCandidate]]:
    """Refusals are returned as ``DroppedCandidate`` values because they happen before the compiler
    sees the pool.
    """
    usable: list[str] = []
    dropped: list[DroppedCandidate] = []
    for selector in candidates:
        try:
            resolved = resolve_provider_selector(config, selector, user_id, workspace_id=workspace_id)
        except (ValueError, AnyLLMError) as exc:
            # The detail is stored on the usage row and readable by organization members, so the
            # exception text stays in the log.
            logger.warning("Router pool: '%s' does not resolve (%s)", selector, type(exc).__name__)
            dropped.append(DroppedCandidate(selector, "unresolvable", "could not be resolved to a provider"))
            continue
        if not is_model_allowed(allowlist, f"{resolved.instance}:{resolved.model}"):
            dropped.append(DroppedCandidate(selector, "not_allowed", "is not in allowed_models for this caller"))
            continue
        usable.append(selector)
    return usable, dropped


def usable_candidates(
    config: GatewayConfig,
    candidates: list[str],
    *,
    user_id: str | None,
    allowlist: list[str] | None,
    workspace_id: uuid.UUID | None = None,
) -> list[str]:
    """``explain`` shares this pool because weighted shares are normalized over the candidates that
    survived filtering.
    """
    usable, _ = filter_router_pool(config, candidates, user_id=user_id, allowlist=allowlist, workspace_id=workspace_id)
    return usable
