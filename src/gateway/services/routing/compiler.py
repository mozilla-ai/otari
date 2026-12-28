from __future__ import annotations

import logging
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from any_llm.exceptions import AnyLLMError

from gateway.core.config import GatewayConfig
from gateway.core.error_codes import (
    IP_CONSENT_REQUIRED,
    MODEL_NOT_ALLOWED,
    MODEL_NOT_FOUND,
    MODEL_NOT_SERVING,
    PROVIDER_FILTERED,
)
from gateway.log_config import logger
from gateway.models.guardrails import GuardrailConfig
from gateway.models.routing import MAX_CANDIDATES, PolicySpec, WhenClause
from gateway.services.model_access import is_model_allowed, organization_key_refusal, provider_filtered_detail
from gateway.services.provider_kwargs import resolve_catalog_fallback, resolve_provider_selector
from gateway.services.providers import CountryGate, CountryNotServedError, ensure_provider_country
from gateway.types.attempt import Attempt
from gateway.types.budget_state import BudgetState
from gateway.types.decision_charge import DecisionCharge
from gateway.types.offering_rates import OfferingRates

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
    def __init__(self, policy_name: str, dropped: list[DroppedCandidate]) -> None:
        self.policy_name = policy_name
        self.dropped = dropped
        unresolvable_only = bool(dropped) and all(item.reason == "unresolvable" for item in dropped)
        consent_would_open = any(item.reason == IP_CONSENT_REQUIRED for item in dropped)
        filtered_only = bool(dropped) and all(item.reason == PROVIDER_FILTERED for item in dropped)
        self.status_code = 502 if unresolvable_only else 403
        self.error_code: str | None = (
            IP_CONSENT_REQUIRED if consent_would_open else PROVIDER_FILTERED if filtered_only else None
        )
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
        elif filtered_only:
            # One rule named only where every candidate fell to it; otherwise none is.
            rules = {item.provider_filter for item in dropped}
            levels = {rule.level for rule in rules if rule is not None}
            self.caller_detail = provider_filtered_detail(
                policy_name, rules.pop() if len(rules) == 1 else None, through_alias=True, levels=levels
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
    selector: str
    reason: str
    """Machine-readable: ``unresolvable``, ``not_allowed``, ``provider_filtered``, ``country_not_supported``,
    ``ip_consent_required``, ``duplicate``, ``over_cap``, ``cooling``."""
    detail: str
    """Human-readable, for an operator."""
    provider_filter: ProviderFilterRefusal | None = None


@dataclass(frozen=True)
class PlanRanking:
    """How the plan's order relates to the caller's first choice, kept for the usage row.

    ``first_choice`` is the head before any health or session reordering: the catalog's own order for a
    catalog plan, the policy's first target otherwise. ``same_model`` says every offering serves one model,
    so served tokens can be priced at the first choice's rates.
    """

    first_choice: str
    same_model: bool
    pinned: bool = False
    """The session pin put the head first, ahead of the first choice."""
    passed_over: Attempt | None = None
    """The first choice, when the candidate limit left it out of the plan's attempts."""
    reasons: Mapping[str, str] = field(default_factory=dict)
    """Why each attempt sits where it does, by ``instance:model``: ``first_choice``, ``pinned``,
    ``behind_pin``, ``behind_own_key``, ``cooling``, ``refused``, ``unpriced``, ``own_key``, ``region`` or
    ``ranked``."""
    rates: Mapping[str, OfferingRates | None] = field(default_factory=dict)
    """By ``instance:model``; ``None`` for an offering with no price on file."""


@dataclass(frozen=True)
class RouterOrdering:
    selectors: list[str]
    confidence: float = 0.0
    rationale: str = ""
    dropped: list[DroppedCandidate] = field(default_factory=list)
    charge: DecisionCharge | None = None
    """What asking the backend cost, where it costs anything, so the pipeline can
    bill it onto the request the decision was made for. ``None`` for a backend
    that answers from the policy alone, and for a decision this session already
    paid for (a remembered one is not charged twice)."""


_ORG_REFUSAL_FRAGMENTS: dict[str, str] = {
    MODEL_NOT_ALLOWED: "is not in this workspace's organization-key model allow-list",
    MODEL_NOT_SERVING: "is offered by the organization's provider key but not serving",
    MODEL_NOT_FOUND: "is not offered by the organization's provider key",
}


if TYPE_CHECKING:
    from gateway.services.providers import ProviderFilterRefusal
    from gateway.services.routing._automatic import AutomaticSelection


@dataclass(frozen=True)
class CompiledPlan:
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
    ranking: PlanRanking | None = None

    @property
    def head(self) -> Attempt:
        return self.attempts[0]

    @property
    def rated_candidates(self) -> list[tuple[str, str, bool]]:
        """Every offering whose rates the plan's record needs, by instance, model and who pays."""
        passed_over = self.ranking.passed_over if self.ranking is not None else None
        attempts = self.attempts if passed_over is None else [*self.attempts, passed_over]
        return [(attempt.instance, attempt.model, attempt.deployment_paid) for attempt in attempts]

    @property
    def selection_reason(self) -> str:
        return self.attempts[0].selection_reason

    def is_fallback(self, served: Attempt) -> bool:
        return served.position != self.head.position


def needs_budget_state(spec: PolicySpec) -> bool:
    return any(
        entry.when is not None
        and (entry.when.budget_used_pct is not None or entry.when.budget_remaining_usd is not None)
        for entry in spec.select
    )


def _matches(when: WhenClause, *, user_id: str | None, key_id: str | None, budget: BudgetState) -> bool:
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
    for entry in spec.select:
        if entry.default is not None:
            return [(entry.default, "default")]
        if entry.router is not None:
            if router_ordering is not None and router_ordering.selectors:
                reason = f"router:{entry.router}"
                return [(selector, reason) for selector in router_ordering.selectors]
            # Nothing is logged here: only the caller knows why there was no ordering, and
            # ``explain`` has no request by design.
            continue
        if entry.when is not None and _matches(entry.when, user_id=user_id, key_id=key_id, budget=budget):
            assert entry.target is not None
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
    declined = router_ordering is not None and not router_ordering.selectors
    consulted = routed or (declined and selected[0][1] == "default")
    kept_ordering = router_ordering if consulted else None

    if not attempts:
        raise NoEligibleCandidatesError(policy_name, dropped)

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
        levels = {item.provider_filter.level for item in dropped if item.provider_filter is not None}
        # Falling through would refuse on the first offering alone and name only its level.
        if len(levels) > 1 and all(item.reason == PROVIDER_FILTERED for item in dropped):
            raise NoEligibleCandidatesError(model_selector, dropped)
        return None
    attempts = [attempts[0], *(replace(attempt, selection_reason="on_failure") for attempt in attempts[1:])]
    return CompiledPlan(
        policy_name=model_selector,
        attempts=attempts,
        dropped=dropped,
        ranking=PlanRanking(first_choice=attempts[0].selector, same_model=True),
    )


def _merged_dropped(first: list[DroppedCandidate], second: list[DroppedCandidate]) -> list[DroppedCandidate]:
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
            # The cause is logged, not put in ``detail``: an exception message names provider config
            # and would reach a tenant-readable field.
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
        refusal = organization_key_refusal(
            config,
            workspace_id,
            resolved.instance,
            resolved.provider.value,
            resolved.model,
            selector=selector,
            through_alias=resolved.alias is not None,
        )
        if refusal is not None and refusal.code == PROVIDER_FILTERED:
            level = refusal.provider_filter.level if refusal.provider_filter else "organization"
            dropped.append(
                DroppedCandidate(
                    selector,
                    PROVIDER_FILTERED,
                    f"is excluded by this {level}'s provider filters",
                    provider_filter=refusal.provider_filter,
                )
            )
            continue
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
