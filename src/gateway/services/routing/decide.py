"""Run a policy's router backend for one request.

The bridge between the API layer, which knows the request, and a backend, which
knows how to rank models. Everything request-shaped arrives as a
:class:`RoutingSignal` of plain values, so this module (like the compiler) never
touches FastAPI, and a caller can simulate any request by constructing one.

The candidate pool is filtered *before* the backend sees it: a router that picked
a model the caller's allow-list forbids would have its choice dropped by the
compiler and silently serve something else, which reads as the router
misbehaving. Filtering first means the backend only ever ranks models this
request could actually use. What the filter refuses is reported back with the
ordering (see :func:`filter_router_pool`), since those candidates never reach the
compiler and would otherwise leave no trace in the plan.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass

from any_llm.exceptions import AnyLLMError

from gateway.core.config import GatewayConfig
from gateway.log_config import logger
from gateway.models.routing import PolicySpec
from gateway.services.model_access import is_model_allowed
from gateway.services.provider_kwargs import resolve_provider_selector
from gateway.services.routing.backends import (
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

__all__ = [
    "ROUTER_DEADLINE_SECONDS",
    "RoutingSignal",
    "WeightedShare",
    "decide_ordering",
    "explain_router_ordering",
    "filter_router_pool",
    "usable_candidates",
]

# A ranking that has not answered by now is not worth the caller's latency, so a
# backend that blocks cannot hold the request open. Expiring here serves the
# policy's default target, not an error.
ROUTER_DEADLINE_SECONDS = 5.0


@dataclass(frozen=True)
class RoutingSignal:
    """What a router needs to know about one request, in format-neutral form.

    Built by the endpoint from its own wire format (see
    ``api/routes/_helpers.py``), so a backend never learns which endpoint it is
    serving.
    """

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
) -> RouterOrdering | None:
    """Ask the policy's router to rank its candidates for this request.

    Returns ``None`` when there is nothing to ask: the policy names no router,
    this build has no such backend, or the surface has no request to route. The
    compiler treats all three as "no ordering" and serves the default target; only
    the unknown-backend case is logged, once per policy and workspace.

    Returns an *empty* :class:`RouterOrdering` when a router was asked and
    declined or when the caller opted out. That also serves the default target,
    but deliberately without the warning: a decline is normal operation.
    """
    backend_name = spec.router_backend
    if backend_name is None:
        return None
    if signal is None:
        # A synchronous surface (the model catalog, `explain`) has no request.
        return None
    if signal.opted_out:
        return RouterOrdering([], rationale="caller sent Otari-Router: off")

    backend = get_router_backend(backend_name)
    if backend is None:
        # This build has no such backend, which is the one "no ordering" case that
        # is a misconfiguration rather than normal operation, and the only one worth
        # a log line. Warned here rather than in the compiler because the compiler
        # also runs where there is no request at all (`explain`, the CLI), and
        # warning there reported a problem that did not exist.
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
    )
    try:
        async with asyncio.timeout(ROUTER_DEADLINE_SECONDS):
            decision = await backend.rank(context)
    except Exception as exc:
        # A router is an optimization, so it must never be the reason a request
        # cannot be served, or the reason it hangs. A broad guard here is what makes
        # that true for every backend and every failure rather than for the ones
        # each backend thought of. Declining serves the default target, not an error.
        logger.warning(
            "Router '%s' on policy '%s' failed or timed out (%s); serving '%s'",
            backend_name,
            policy_name,
            type(exc).__name__,
            spec.default_target,
        )
        return RouterOrdering([], rationale=f"router error ({type(exc).__name__})", dropped=dropped)
    # One line per routed request, at info, unless the backend's decision is
    # reconstructable (the weighted split is written in the policy, and the usage
    # row names what served): at load balancer volume this line would be the log.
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
    """One candidate's share of a weighted policy's traffic, for display.

    Carries both spellings because the two readers need different ones: the API
    reports ``selector`` (what the policy document says, so a form can bind it to
    the field the operator edits), and the CLI matches ``canonical`` against a
    compiled attempt, which identifies itself as ``instance:model``.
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
    """The ordering to show on a surface that has no request to route.

    Returns ``(None, [])`` for a backend this build does not have: the compiler
    falls through to the default target, and that decline path is what
    ``explain`` documents.

    The priority backend's order is the declared one, so it is shown as declared;
    which candidate has room is a request-time fact this surface does not read.

    The weighted backend is the other exception, because its split is written in the
    policy rather than derived from the request. So explain shows the real answer:
    candidates heaviest share first, with shares normalized over the pool that
    survived this caller's allow-list. Deliberately not a sample of the draw, which
    would make the same command print a different plan on every run.

    The *ordering* covers the whole declared pool, unlike the request path, which
    filters before ranking. Filtering here too would hand the compiler a pool with
    the forbidden candidates already gone, so they would never appear in
    :attr:`CompiledPlan.dropped` with their reason, and that list is most of the
    point of ``explain``: a balanced policy that compiles down to one provider for
    this caller is exactly what an operator needs to find before an outage does.

    That holds when *nothing* in the pool survives, which is the case the operator
    most needs to see. The shares are empty, because a split over no candidate is
    not a split, but the ordering still carries the declared pool so every filtered
    candidate is named in ``dropped``. Returning nothing here instead would compile
    the policy down to its ``on_failure`` chain with the whole split silently
    missing from both lists.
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
    """The candidates this caller may actually be served, and the ones left out of the pool.

    Selectors are kept in the form the policy wrote them (the compiler resolves
    them again for dispatch); resolution here is only to test the allow-list,
    which matches on the canonical ``instance:model``.

    The two refusals here are recorded as :class:`DroppedCandidate` values rather
    than skipped silently, because they happen *before* the compiler sees the pool:
    a candidate refused here never enters the plan, so the compiler cannot report
    it, and a router that then ranks the rest would look like it ignored a
    candidate the policy declared.

    ``workspace_id`` is passed for the same reason the compiler takes one: a
    candidate selector can itself name an alias, so resolving it in a workspace
    other than the one dispatch uses would filter the pool against a canonical
    key the request never sees.

    ``explain`` uses :func:`usable_candidates` instead: it shows the *declared*
    pool so the compiler can name every filtered candidate in ``dropped``, which
    is most of what ``explain`` is for.
    """
    usable: list[str] = []
    dropped: list[DroppedCandidate] = []
    for selector in candidates:
        try:
            resolved = resolve_provider_selector(config, selector, user_id, workspace_id=workspace_id)
        except (ValueError, AnyLLMError) as exc:
            # The detail is stored on the usage row and read back by organization
            # members, so it says what happened without echoing the exception: the
            # cause names provider config and belongs in the log, next to the
            # selector it is about. Same rule as the compiler's caller-facing text.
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
    """The candidates this caller may actually be served, in declared order.

    Public because ``explain`` needs the same pool: a weighted policy's shares are
    normalized over what survived filtering, so computing them from the declared
    pool would report a split that is not the one running.
    """
    usable, _ = filter_router_pool(config, candidates, user_id=user_id, allowlist=allowlist, workspace_id=workspace_id)
    return usable
