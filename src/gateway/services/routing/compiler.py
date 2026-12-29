from __future__ import annotations

import logging
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from any_llm.exceptions import AnyLLMError

from gateway.core.config import GatewayConfig, OperationCapabilities
from gateway.core.error_codes import (
    IP_CONSENT_REQUIRED,
    MODEL_NOT_ALLOWED,
    MODEL_NOT_FOUND,
    MODEL_NOT_SERVING,
    PROVIDER_FILTERED,
)
from gateway.log_config import logger
from gateway.models.guardrails import GuardrailConfig
from gateway.models.routing import (
    MAX_CANDIDATES,
    DeploymentLocality,
    InferenceOperation,
    PolicyEligibility,
    PolicySpec,
    WhenClause,
)
from gateway.services.model_access import is_model_allowed, organization_key_refusal, provider_filtered_detail
from gateway.services.model_capabilities import resolve_capabilities
from gateway.services.provider_kwargs import (
    ResolvedProvider,
    missing_declared_credential,
    resolve_catalog_fallback,
    resolve_provider_selector,
)
from gateway.services.providers import CountryGate, CountryNotServedError, HostedRegionIndex, ensure_provider_country
from gateway.types.attempt import Attempt
from gateway.types.budget_state import BudgetState
from gateway.types.offering_rates import OfferingRates

__all__ = [
    "BudgetState",
    "CompiledPlan",
    "DroppedCandidate",
    "NoEligibleCandidatesError",
    "RouterOrdering",
    "RoutingRequirements",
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
class RoutingRequirements:
    """The operation and interaction mode the request needs."""

    operation: InferenceOperation = InferenceOperation.CHAT
    streaming: bool = False


@dataclass(frozen=True)
class DroppedCandidate:
    selector: str
    reason: str
    """Machine-readable: ``unresolvable``, ``not_allowed``, ``provider_filtered``, ``country_not_supported``,
    ``ip_consent_required``, ``duplicate``, ``over_cap``, ``cooling``, and for a policy with ``eligibility``:
    ``unknown_locality``, ``locality_not_allowed``, ``target_unavailable``, ``streaming_not_supported``,
    ``capability_not_supported``."""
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
    requirements: RoutingRequirements = RoutingRequirements(),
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
    candidates, dropped = _resolve_candidates(
        config,
        ordered,
        display_model=policy_name,
        allowlist=allowlist,
        workspace_id=workspace_id,
        country_gate=country_gate,
        eligibility=spec.eligibility,
        requirements=requirements,
    )
    attempts = [attempt for _, attempt in candidates]
    declined = router_ordering is not None and not router_ordering.selectors
    consulted = routed or (declined and selected[0][1] == "default")
    kept_ordering = router_ordering if consulted else None

    if spec.eligibility is not None:
        # Before the empty-plan refusal, so a policy nothing can serve says why.
        _warn_eligibility_drops(
            policy_name,
            workspace_id,
            _merged_dropped(kept_ordering.dropped, dropped) if kept_ordering is not None else dropped,
        )

    if not attempts:
        raise NoEligibleCandidatesError(policy_name, dropped)

    if spec.eligibility is not None:
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Routing eligibility policy=%s operation=%s streaming=%s selected=%s:%s reason=%s dropped=%s",
                policy_name,
                requirements.operation,
                requirements.streaming,
                attempts[0].instance,
                attempts[0].model,
                attempts[0].selection_reason,
                [(item.selector, item.reason) for item in dropped],
            )
    elif dropped:
        logger.warning(
            "Routing policy '%s' compiled to %d of %d candidates; dropped %s",
            policy_name,
            len(attempts),
            len(attempts) + len(dropped),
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
    candidates, dropped = _resolve_candidates(
        config,
        ordered,
        display_model=model_selector,
        allowlist=allowlist,
        workspace_id=workspace_id,
        candidate_limit=candidate_limit,
        country_gate=country_gate,
    )
    attempts = [attempt for _, attempt in candidates]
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


def eligible_router_pool(
    config: GatewayConfig,
    spec: PolicySpec,
    *,
    allowlist: list[str] | None,
    workspace_id: uuid.UUID | None,
    country_gate: CountryGate | None = None,
    requirements: RoutingRequirements = RoutingRequirements(),
) -> tuple[list[str], list[DroppedCandidate]]:
    """Apply the compiler's checks before ranking a constrained policy's pool."""
    candidates, dropped = _resolve_candidates(
        config,
        [(selector, "router") for selector in spec.router_candidates],
        display_model="",
        allowlist=allowlist,
        workspace_id=workspace_id,
        country_gate=country_gate,
        eligibility=spec.eligibility,
        requirements=requirements,
    )
    return [selector for selector, _ in candidates], dropped


def hosted_routing_locality(name: str) -> str | None:
    """The routing locality the hosted provider (or region) ``name`` declares, or None."""
    return HostedRegionIndex.routing_locality_of(name)


def _target_locality(config: GatewayConfig, resolved: ResolvedProvider) -> tuple[str | None, str]:
    """The declared locality of the deployment ``resolved`` would dispatch to, and where it was read.

    A ``providers:`` instance declares its own. A candidate nothing declared
    serves goes to the hosted provider of its name, which declares one on the
    Hosted providers page; the walker checks it again against the region the
    hosted rung picks. A credential the deployment did not declare (an
    organization key, a tenant's own endpoint) has no locality the operator
    vouched for.
    """
    if resolved.instance in config.providers:
        return config.providers[resolved.instance].get("routing_locality"), "config"
    if resolved.owned_endpoint is not None:
        return None, "tenant"
    if missing_declared_credential(config, resolved.instance, resolved.provider, resolved.kwargs) is None:
        return None, "tenant"
    return hosted_routing_locality(resolved.instance), "hosted"


def _declared_operation(
    config: GatewayConfig, resolved: ResolvedProvider, operation: InferenceOperation
) -> OperationCapabilities | None:
    """The model's own declaration for ``operation``, else its provider's ``<instance>:*`` default, else None."""
    for key in (
        f"{resolved.instance}:{resolved.model}",
        f"{resolved.instance}/{resolved.model}",
        f"{resolved.instance}:*",
    ):
        capabilities = config.model_capabilities.get(key)
        if capabilities is not None and (declared := capabilities.operations.get(operation)) is not None:
            return declared
    return None


def _eligibility_refusal(
    config: GatewayConfig,
    selector: str,
    resolved: ResolvedProvider,
    eligibility: PolicyEligibility,
    requirements: RoutingRequirements,
) -> DroppedCandidate | None:
    """Why ``resolved`` may not serve a policy with ``eligibility``, or None when it may.

    Locality is a closed world: an undeclared one excludes the target, because
    it decides where the request's data goes. Operations are an open world: an
    undeclared operation is served, streaming included, and a declaration only
    narrows it (``enabled: false``, ``streaming: false``). Native image and PDF
    input take the verdict the content normalizer acts on, with provider
    metadata counted only on the provider's own endpoint.
    """
    locality, source = _target_locality(config, resolved)
    if locality is None:
        detail = {
            "config": "has no routing_locality on its providers: entry",
            "hosted": "has no routing locality declared on its hosted provider",
            "tenant": "is served on a credential the deployment did not declare",
        }[source]
        return DroppedCandidate(selector, "unknown_locality", detail)
    if locality not in eligibility.allowed_localities:
        return DroppedCandidate(selector, "locality_not_allowed", f"has deployment locality '{locality}'")
    if source == "config":
        if locality != DeploymentLocality.CLOUD and not resolved.kwargs.get("api_base"):
            return DroppedCandidate(selector, "unknown_locality", "has no explicit upstream endpoint")
        # Without a credential of its own the hosted rung would serve it, on a
        # deployment the providers: entry's locality does not describe.
        if missing_declared_credential(config, resolved.instance, resolved.provider, resolved.kwargs) is not None:
            return DroppedCandidate(selector, "target_unavailable", "has no declared credential for this deployment")
    declared = _declared_operation(config, resolved, requirements.operation)
    if declared is not None and not declared.enabled:
        return DroppedCandidate(selector, "target_unavailable", f"is disabled for {requirements.operation}")
    if declared is not None and requirements.streaming and not declared.streaming:
        return DroppedCandidate(
            selector, "streaming_not_supported", f"declares no streaming for {requirements.operation}"
        )
    if eligibility.required_capabilities:
        native = resolve_capabilities(config, resolved.provider, resolved.model, instance=resolved.instance)
        # Provider metadata describes the provider's own endpoint. Behind any
        # other (an OpenAI-compatible server, a proxy) only a declaration counts.
        trusted = native.source != "provider_metadata" or not resolved.kwargs.get("api_base")
        supported = {"image": native.image and trusted, "pdf": native.pdf and trusted}
        missing = [name for name in eligibility.required_capabilities if not supported[name]]
        if missing:
            return DroppedCandidate(selector, "capability_not_supported", f"has no native {', '.join(missing)} input")
    return None


# (workspace, policy, selector, reason) already warned about by this process.
_warned_eligibility: set[tuple[uuid.UUID | None, str, str, str]] = set()


def _warn_eligibility_drops(policy_name: str, workspace_id: uuid.UUID | None, dropped: list[DroppedCandidate]) -> None:
    """Warn once per process for each candidate a policy's eligibility keeps out, then log at debug.

    The verdict comes from configuration, so it repeats on every request: a
    warning each time would bury the logs, and none would hide a policy that
    can never reach a target its author expected it to.
    """
    for item in dropped:
        key = (workspace_id, policy_name, item.selector, item.reason)
        if key in _warned_eligibility:
            continue
        _warned_eligibility.add(key)
        logger.warning(
            "Routing policy '%s' cannot use %s (%s): it %s. Logged once per policy, candidate and reason per process.",
            policy_name,
            item.selector,
            item.reason,
            item.detail,
        )


def _resolve_candidates(
    config: GatewayConfig,
    ordered: list[tuple[str, str]],
    *,
    display_model: str,
    allowlist: list[str] | None,
    workspace_id: uuid.UUID | None,
    country_gate: CountryGate | None,
    candidate_limit: int = MAX_CANDIDATES,
    eligibility: PolicyEligibility | None = None,
    requirements: RoutingRequirements = RoutingRequirements(),
) -> tuple[list[tuple[str, Attempt]], list[DroppedCandidate]]:
    """The attempts ``ordered`` resolves to for this caller, and every candidate dropped on the way."""
    attempts: list[tuple[str, Attempt]] = []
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
        if eligibility is not None:
            excluded = _eligibility_refusal(config, selector, resolved, eligibility, requirements)
            if excluded is not None:
                dropped.append(excluded)
                continue
        seen.add(canonical)
        attempts.append(
            (
                selector,
                Attempt(
                    position=len(attempts) + 1,
                    instance=resolved.instance,
                    provider=resolved.provider,
                    model=resolved.model,
                    kwargs=resolved.kwargs,
                    display_model=display_model,
                    selection_reason=selection_reason,
                    allowed_localities=(frozenset(eligibility.allowed_localities) if eligibility is not None else None),
                ),
            )
        )

    return attempts, dropped
