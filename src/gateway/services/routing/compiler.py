"""Compile a routing policy, or a catalog ID's offerings, into an ordered plan of attempts.

Pure and synchronous. Everything it needs about the request arrives as arguments
(:class:`BudgetState` and the allow-list), so it takes no database session, is
trivially testable, and adds no queries of its own. The caller decides whether
the budget numbers are even worth fetching, via :func:`needs_budget_state`: a
plain failover policy has no conditions, so the common case costs zero extra
queries.

What it deliberately does **not** do:

* **No pricing lookups.** The pricing gate prices the head as it does a plain
  model name, and the later candidates, in one batched read, only when the head
  is unpriced. The ``explain`` surface is where an operator sees an unpriced
  fallback before it matters.
* **No dispatch.** It returns candidates; the walker tries them.

Drops are values, not silence. Every candidate removed from the plan is recorded
in :attr:`CompiledPlan.dropped` with a reason, so the caller can log it, return it
from ``explain``, and record it on the usage row. A "failover" policy that
silently compiled down to one attempt is the failure mode this exists to prevent.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from any_llm.exceptions import AnyLLMError

from gateway.core.config import GatewayConfig
from gateway.core.error_codes import IP_CONSENT_REQUIRED, MODEL_NOT_ALLOWED, MODEL_NOT_FOUND, MODEL_NOT_SERVING
from gateway.log_config import logger
from gateway.models.guardrails import GuardrailConfig
from gateway.models.routing import MAX_CANDIDATES, PolicySpec, WhenClause
from gateway.services.model_access import is_model_allowed, organization_key_refusal
from gateway.services.provider_kwargs import resolve_catalog_fallback, resolve_provider_selector
from gateway.services.providers import CountryGate, CountryNotServedError, ensure_provider_country
from gateway.types.attempt import Attempt
from gateway.types.budget_state import BudgetState

__all__ = [
    "BudgetState",
    "CompiledPlan",
    "DroppedCandidate",
    "NoEligibleCandidatesError",
    "RouterOrdering",
    "compile_catalog_plan",
    "compile_policy",
    "needs_budget_state",
    "selection_consults_router",
]


class NoEligibleCandidatesError(Exception):
    """Every candidate in a policy was filtered out before dispatch.

    Carries both audiences' text. ``caller_detail`` names the policy and nothing
    else, because a policy exists partly to keep its targets off the wire.
    ``operator_detail`` enumerates each candidate and why it went, for the
    activity log and for ``explain``, which are master-key surfaces.

    The status is derived from *why* the candidates went, because the two cases
    are not the same fault. Access rules dropping them is the caller being denied
    something that does exist: a 403 they can act on by asking for access. Nothing
    resolving is a gateway whose provider configuration no longer matches its
    policies, which is a 502: the caller did nothing wrong and there is nothing
    they can do. Sending 403 for both told an operator whose provider instance had
    been deleted to go audit their allow-lists.

    Where any candidate went for the requester's missing IP consent, the caller
    can fix it alone: consent is the last check a candidate passes, so agreeing
    makes that candidate usable. ``error_code`` is then ``ip_consent_required``
    and the detail sends them to their account page; it is None otherwise.
    """

    def __init__(self, policy_name: str, dropped: list[DroppedCandidate]) -> None:
        self.policy_name = policy_name
        self.dropped = dropped
        unresolvable_only = bool(dropped) and all(item.reason == "unresolvable" for item in dropped)
        consent_would_open = any(item.reason == IP_CONSENT_REQUIRED for item in dropped)
        self.status_code = 502 if unresolvable_only else 403
        self.error_code: str | None = IP_CONSENT_REQUIRED if consent_would_open else None
        cause = (
            "None of its candidates resolve to a configured provider"
            if unresolvable_only
            else "Its candidates were all filtered out before dispatch"
        )
        if consent_would_open:
            self.caller_detail = (
                f"Routing policy '{policy_name}' needs your agreement that this deployment stores your IP "
                "address. You can agree on your account page."
            )
        else:
            self.caller_detail = (
                f"Routing policy '{policy_name}' has no usable candidate for this request, so it cannot be "
                f"served. {cause}. Ask your operator to check the policy."
            )
        reasons = "; ".join(f"'{item.selector}' {item.detail}" for item in dropped) or "no candidates declared"
        self.operator_detail = f"Routing policy '{policy_name}' compiled to 0 usable candidates. Dropped: {reasons}."
        super().__init__(self.operator_detail)


def _country_fragment(exc: CountryNotServedError) -> str:
    if exc.ip_consent:
        return "is on a provider ip_consent_providers closes to a requester without IP consent"
    return f"is on a provider provider_supported_countries closes to {exc.closed}"


@dataclass(frozen=True)
class DroppedCandidate:
    """A candidate that did not make it into the plan."""

    selector: str
    reason: str
    """Machine-readable: ``unresolvable``, ``not_allowed``, ``country_not_supported``, ``ip_consent_required``,
    ``duplicate``, ``over_cap``, ``cooling``."""
    detail: str
    """Human-readable, for an operator."""


@dataclass(frozen=True)
class RouterOrdering:
    """What a router backend decided for one request.

    Passed *into* the compiler rather than fetched by it. A backend's ``rank`` is
    asynchronous and the compiler is pure and synchronous on purpose, so that work
    stays in the request pipeline and the ordering arrives as a value. That also means ``explain`` and the tests can
    simulate a router without one existing.

    ``selectors`` is the pool in the router's preferred order, best first. Empty
    means the router declined, which is a normal outcome (no usable candidate, no
    weights) and compiles to the policy's default target.

    ``dropped`` is the part of the policy's pool the router never saw: the caller's
    allow-list or a selector that no longer resolves. Those are left out before
    ranking, so they are not in ``selectors`` and would otherwise be the only
    candidates a compiled-down plan could not account for.
    """

    selectors: list[str]
    confidence: float = 0.0
    rationale: str = ""
    dropped: list[DroppedCandidate] = field(default_factory=list)


# A dropped candidate's detail reads after its selector ("'openai:x' is ..."),
# so the organization-key refusals are phrased as fragments here rather than
# reusing the full sentence the request routes answer with.
_ORG_REFUSAL_FRAGMENTS: dict[str, str] = {
    MODEL_NOT_ALLOWED: "is not in this workspace's organization-key model allow-list",
    MODEL_NOT_SERVING: "is offered by the organization's provider key but not serving",
    MODEL_NOT_FOUND: "is not offered by the organization's provider key",
}


if TYPE_CHECKING:
    from gateway.services.routing._automatic import AutomaticSelection


@dataclass(frozen=True)
class CompiledPlan:
    """An ordered plan, plus everything that was left out and why."""

    policy_name: str
    attempts: list[Attempt]
    guardrails: list[GuardrailConfig] = field(default_factory=list)
    dropped: list[DroppedCandidate] = field(default_factory=list)
    router_ordering: RouterOrdering | None = None
    """The router decision this plan was built from, when a router was consulted.

    Kept so the decision can reach the usage row. A non-empty ordering is the
    ranking the plan used, and an empty one is a decline: the router was asked and
    had nothing to say, and its ``rationale`` is the only record of why the
    policy's default target served. ``None`` means no router was asked, or one
    answered and a ``when`` entry ahead of it discarded the answer.
    """

    automatic: AutomaticSelection | None = None

    @property
    def head(self) -> Attempt:
        """The candidate the request is priced and budgeted against."""
        return self.attempts[0]

    @property
    def selection_reason(self) -> str:
        """Why the head candidate was selected."""
        return self.attempts[0].selection_reason

    def is_fallback(self, served: Attempt) -> bool:
        """Whether ``served`` is a candidate other than the head, failed or skipped past."""
        return served.position != self.head.position


def needs_budget_state(spec: PolicySpec) -> bool:
    """Whether any condition in ``spec`` reads budget numbers.

    Lets the caller skip the budget query entirely for a policy that only does
    failover, which is the common case.
    """
    return any(
        entry.when is not None
        and (entry.when.budget_used_pct is not None or entry.when.budget_remaining_usd is not None)
        for entry in spec.select
    )


def _matches(when: WhenClause, *, user_id: str | None, key_id: str | None, budget: BudgetState) -> bool:
    """Whether every condition present in ``when`` holds. Undefined never matches."""
    if when.budget_used_pct is not None:
        if budget.used_pct is None or not when.budget_used_pct.matches(budget.used_pct):
            return False
    if when.budget_remaining_usd is not None:
        if budget.remaining_usd is None or not when.budget_remaining_usd.matches(budget.remaining_usd):
            return False
    if when.user_id is not None:
        allowed = [when.user_id] if isinstance(when.user_id, str) else when.user_id
        if user_id is None or user_id not in allowed:
            return False
    if when.key_id is not None:
        allowed = [when.key_id] if isinstance(when.key_id, str) else when.key_id
        if key_id is None or key_id not in allowed:
            return False
    return True


def selection_consults_router(
    spec: PolicySpec,
    *,
    user_id: str | None = None,
    key_id: str | None = None,
    budget: BudgetState | None = None,
) -> bool:
    """Whether this request would actually reach the policy's ``router`` entry.

    Entries are evaluated in order, so a ``when`` entry ahead of the router wins
    outright and the router's ranking is discarded. Asking first skips a ranking
    whose result nothing reads, and keeps the router's decision log line off
    requests it did not decide.

    Pure and synchronous like the rest of this module: it reads the same facts
    ``_select_head`` does, so the two cannot disagree about which entry wins.
    """
    budget = budget or BudgetState()
    for entry in spec.select:
        if entry.default is not None:
            return False
        if entry.router is not None:
            return True
        if entry.when is not None and _matches(entry.when, user_id=user_id, key_id=key_id, budget=budget):
            return False
    return False


def _select_head(
    spec: PolicySpec,
    *,
    user_id: str | None,
    key_id: str | None,
    budget: BudgetState,
    router_ordering: RouterOrdering | None,
) -> list[tuple[str, str]]:
    """The selected candidates, in order, each with the reason it is there.

    Normally one head candidate: entries are evaluated in order and the first whose
    ``when`` matches wins, with the ``default`` entry (last, enforced by the schema)
    as the fallthrough.

    A ``router`` entry is the exception, and returns several. The router ranked the
    whole pool, and the walker can try candidates in order, so the ranking *is* the
    plan: its pick leads, the rest follow ahead of ``on_failure``. Nothing is
    discarded, so a routed request that fails over lands on the router's second
    choice rather than jumping straight to the operator's failure chain.
    """
    for entry in spec.select:
        if entry.default is not None:
            return [(entry.default, "default")]
        if entry.router is not None:
            if router_ordering is not None and router_ordering.selectors:
                reason = f"router:{entry.router}"
                return [(selector, reason) for selector in router_ordering.selectors]
            # No ordering: the router declined, this build has no such backend, or
            # this surface (``explain``, the model catalog) has no request to route.
            # Falling through to the default is the safe reading in all three: a
            # router is an optimization, and must never be the reason a request
            # cannot be served.
            #
            # Nothing is logged here on purpose. Only the caller knows which of the
            # three happened, and warning about all of them made ``explain`` (which
            # has no request by design) report a misconfiguration. The
            # unknown-backend warning lives in ``services/routing/decide``.
            continue
        if entry.when is not None and _matches(entry.when, user_id=user_id, key_id=key_id, budget=budget):
            assert entry.target is not None  # schema: a `when` entry always carries a target
            return [(entry.target, f"condition:{','.join(entry.when.conditions())}")]
    return [(spec.default_target, "default")]


def compile_policy(
    config: GatewayConfig,
    policy_name: str,
    spec: PolicySpec,
    *,
    user_id: str | None = None,
    key_id: str | None = None,
    allowlist: list[str] | None = None,
    budget: BudgetState | None = None,
    router_ordering: RouterOrdering | None = None,
    workspace_id: uuid.UUID | None = None,
    country_gate: CountryGate | None = None,
) -> CompiledPlan:
    """Turn ``spec`` into an ordered plan for one request.

    Order: the selected candidate (or the router's whole ranking), then
    ``on_failure`` in declared order. Each selector is resolved locally (so the
    attempt carries this gateway's own credentials), then filtered by the caller's
    allow-list, deduplicated, and capped.

    ``router_ordering`` is the decision a router backend already made for this
    request; see :class:`RouterOrdering` for why it arrives as an argument. Omit
    it and a policy with a router compiles to its default target, which is what
    every synchronous surface (``explain``, the CLI) shows.

    ``workspace_id`` reaches ``resolve_provider_selector`` unchanged: it is a
    zero-I/O cache read (see that function), not a database call, so passing it
    here does not compromise this function's own "no DB and no I/O" contract.
    ``explain`` and the CLI omit it, which only affects a bare candidate
    selector with no matching ``config.providers`` instance.

    ``country_gate`` drops a candidate whose provider the request's country may
    not reach. ``explain`` and the CLI have no request, so they omit it.

    Raises :class:`NoEligibleCandidatesError` when nothing survives. That error
    derives its own status from why the candidates went: 403 when access rules
    filtered them, 502 when none of them resolve to a configured provider.
    """
    budget = budget or BudgetState()
    selected = _select_head(
        spec,
        user_id=user_id,
        key_id=key_id,
        budget=budget,
        router_ordering=router_ordering,
    )
    routed = selected[0][1].startswith("router:")

    ordered: list[tuple[str, str]] = list(selected)
    ordered.extend((selector, "on_failure") for selector in spec.on_failure)
    attempts, dropped = _resolve_candidates(
        config,
        ordered,
        display_model=policy_name,
        allowlist=allowlist,
        workspace_id=workspace_id,
        country_gate=country_gate,
    )
    # A router's pool is filtered before it ranks (so it never picks something the
    # caller may not use), which means those candidates never reach `ordered` and
    # their reasons would otherwise be lost. Merged in only when the plan keeps the
    # ordering, which is when the ranking was used or when the router declined and
    # the default target served: a `when` entry that won never consulted the router,
    # so its answer and the pool it was ranked from are both irrelevant.
    declined = router_ordering is not None and not router_ordering.selectors
    consulted = routed or (declined and selected[0][1] == "default")
    kept_ordering = router_ordering if consulted else None

    if not attempts:
        raise NoEligibleCandidatesError(policy_name, dropped)

    # Only the candidates in `ordered` are counted and logged here: the router's
    # pool drops are added below, for the row, and were never part of that list.
    if dropped:
        logger.warning(
            "Routing policy '%s' compiled to %d of %d candidates; dropped %s",
            policy_name,
            len(attempts),
            len(ordered),
            "; ".join(f"{item.selector} ({item.reason})" for item in dropped),
        )

    if kept_ordering is not None:
        dropped = _merged_dropped(kept_ordering.dropped, dropped)

    return CompiledPlan(
        policy_name=policy_name,
        attempts=attempts,
        router_ordering=kept_ordering,
        guardrails=[
            GuardrailConfig(
                profile=guardrail.profile,
                url=guardrail.url,
                mode=guardrail.mode,
                on=guardrail.on,
                on_unavailable=guardrail.on_unavailable,
                validate_kwargs=guardrail.validate_kwargs,
            )
            for guardrail in spec.guardrails
        ],
        dropped=dropped,
    )


def compile_catalog_plan(
    config: GatewayConfig,
    model_selector: str,
    *,
    user_id: str | None = None,
    allowlist: list[str] | None = None,
    workspace_id: uuid.UUID | None = None,
    candidate_limit: int = MAX_CANDIDATES,
    country_gate: CountryGate | None = None,
) -> CompiledPlan | None:
    """Turn a catalog ID into a failover plan over its offerings, best first, or ``None``.

    Each offering is filtered as a policy candidate is.
    ``None`` leaves the request to resolve as a plain model does: for a name an alias or a static policy claims,
    for a name with fewer than two offerings, and when the filters leave no offering. An offering with no
    stored credential stays in the plan, and the walk asks the hosted-credential port for it.
    """
    offerings = resolve_catalog_fallback(config, model_selector, user_id, workspace_id=workspace_id)
    if len(offerings) < 2:
        return None
    if any(selector.replace(":", "/", 1) == model_selector for selector in offerings):
        candidate_limit = min(candidate_limit, MAX_CANDIDATES)
    ordered = [(selector, "catalog") for selector in offerings]
    attempts, dropped = _resolve_candidates(
        config,
        ordered,
        display_model=model_selector,
        allowlist=allowlist,
        workspace_id=workspace_id,
        candidate_limit=candidate_limit,
        country_gate=country_gate,
    )
    if dropped and logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "Catalog ID '%s' compiled to %d of %d offerings; dropped %s",
            model_selector,
            len(attempts),
            len(offerings),
            "; ".join(f"{item.selector} ({item.reason})" for item in dropped),
        )
    if not attempts:
        return None
    # The first offering that survives the filters is the catalog's choice, and the rest follow it.
    attempts = [attempts[0], *(replace(attempt, selection_reason="on_failure") for attempt in attempts[1:])]
    return CompiledPlan(policy_name=model_selector, attempts=attempts, dropped=dropped)


def _merged_dropped(first: list[DroppedCandidate], second: list[DroppedCandidate]) -> list[DroppedCandidate]:
    """Both lists, once each, in the order they were found.

    A selector can be left out twice: the router's pool and the ``on_failure`` chain
    are separate lists, so one the allow-list refuses appears in both. The row names
    it once, with the reason it was refused for.
    """
    seen: set[tuple[str, str]] = set()
    merged: list[DroppedCandidate] = []
    for item in (*first, *second):
        key = (item.selector, item.reason)
        if key in seen:
            continue
        seen.add(key)
        merged.append(item)
    return merged


def _resolve_candidates(
    config: GatewayConfig,
    ordered: list[tuple[str, str]],
    *,
    display_model: str,
    allowlist: list[str] | None,
    workspace_id: uuid.UUID | None,
    country_gate: CountryGate | None,
    candidate_limit: int = MAX_CANDIDATES,
) -> tuple[list[Attempt], list[DroppedCandidate]]:
    """The attempts ``ordered`` resolves to for this caller, and every candidate dropped on the way."""
    attempts: list[Attempt] = []
    dropped: list[DroppedCandidate] = []
    seen: set[str] = set()

    for selector, selection_reason in ordered:
        if len(attempts) >= candidate_limit:
            dropped.append(DroppedCandidate(selector, "over_cap", f"exceeds the {candidate_limit}-candidate cap"))
            continue
        try:
            resolved = resolve_provider_selector(config, selector, workspace_id=workspace_id)
        except (ValueError, AnyLLMError) as exc:
            # Startup validation rejects an unresolvable selector, so reaching
            # this means the provider set changed under a running gateway. The
            # cause is logged rather than carried in `detail`, which `explain`
            # returns and the usage row stores: an exception message names provider
            # config and would ride into a tenant-readable field.
            logger.warning("Routing candidate '%s' does not resolve (%s)", selector, type(exc).__name__)
            dropped.append(DroppedCandidate(selector, "unresolvable", "could not be resolved to a provider"))
            continue

        canonical = f"{resolved.instance}:{resolved.model}"
        if canonical in seen:
            dropped.append(DroppedCandidate(selector, "duplicate", "already in the plan at an earlier position"))
            continue
        if not is_model_allowed(allowlist, canonical):
            dropped.append(DroppedCandidate(selector, "not_allowed", "is not in allowed_models for this caller"))
            continue
        # Organization-scoped model restriction (otari#643), applied where
        # `organization_key_refusal` says the candidate can reach an
        # organization key. Every candidate is checked here, not only the plan's head, so a
        # `router`/`on_failure` fallover cannot serve a model the workspace's
        # organization key excludes just because the head candidate passed.
        refusal = organization_key_refusal(
            config,
            workspace_id,
            resolved.instance,
            resolved.provider.value,
            resolved.model,
            selector=selector,
            through_alias=resolved.alias is not None,
        )
        if refusal is not None:
            dropped.append(DroppedCandidate(selector, "not_allowed", _ORG_REFUSAL_FRAGMENTS[refusal.code]))
            continue
        try:
            ensure_provider_country(config, country_gate, resolved.instance, resolved.provider.value)
        except CountryNotServedError as exc:
            dropped.append(DroppedCandidate(selector, exc.error_code, _country_fragment(exc)))
            continue
        seen.add(canonical)
        attempts.append(
            Attempt(
                position=len(attempts) + 1,
                instance=resolved.instance,
                provider=resolved.provider,
                model=resolved.model,
                kwargs=resolved.kwargs,
                display_model=display_model,
                selection_reason=selection_reason,
            )
        )

    return attempts, dropped
