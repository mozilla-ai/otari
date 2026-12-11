"""Terms a billing port may offer a request its organization cannot pay for, and the proof they can be served.

A port offers terms from the organization alone. The gateway accepts them only
for a request it can serve on them: text in and text out, no tools, one choice,
and a forced selector this caller may use, resolved the way the request would
resolve it. Whatever fails leaves the request exactly as the caller sent it, so
it is priced, logged and refused on the model they named.
"""

import uuid
from collections.abc import Callable
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from any_llm.exceptions import AnyLLMError

from gateway.core.config import GatewayConfig
from gateway.log_config import logger
from gateway.ports.billing_port import (
    BillingPort,
    InvocationFacts,
    Sponsorship,
    SponsorshipRequest,
)
from gateway.services.inference import DeploymentCharge, actor_user_id_for, describe_port_error
from gateway.services.model_access import key_model_refusal, organization_key_refusal
from gateway.services.policy_store import resolve_effective_policy
from gateway.services.provider_kwargs import claimed_target, resolve_provider_selector
from gateway.services.routing import NoEligibleCandidatesError, compile_catalog_plan
from gateway.services.tools import Dialect

if TYPE_CHECKING:
    from gateway.services.providers import CountryGate

_TEXT = frozenset({"text"})


def servable_as_text(facts: InvocationFacts) -> bool:
    """Whether the request sends and asks for text alone, in full view, as one choice, declaring nothing to run."""
    return (
        facts.complete
        and facts.input_kinds == _TEXT
        and facts.output_modalities == _TEXT
        and facts.choices == 1
        and not facts.declares_tools
    )


async def offered_terms(
    *,
    billing: BillingPort | None,
    invocation: Callable[[], InvocationFacts] | None,
    organization_id: uuid.UUID | None,
    user_id: str | None,
    api_key_id: str | None,
    model: str,
    prompt_chars: int,
    config: GatewayConfig,
    workspace_id: uuid.UUID,
    key_allowlist: list[str] | None,
    country_gate: "CountryGate | None",
) -> Sponsorship | None:
    """The terms the request is served on, or ``None`` to serve it as the caller sent it.

    A port that offers nothing is never shown the request's body, and one that
    fails to answer is logged and read as offering nothing, since the request
    still has its ordinary path.
    """
    if billing is None or invocation is None or organization_id is None:
        return None
    # Looked up rather than called, so a port written before sponsorship, one that does
    # not subclass ``BillingPort``, reads as one that offers nothing.
    offers = getattr(billing, "offers_sponsorship", None)
    sponsor = getattr(billing, "sponsor_request", None)
    if offers is None or sponsor is None:
        return None
    terms: Sponsorship | None
    try:
        if not await offers():
            return None
        if not DeploymentCharge.accepted_as_sponsored_by(billing):
            # Its charge would fail once the response was served, so it is not put on terms.
            logger.error("BillingPort offers terms but its charge takes no `sponsored` keyword: none are offered")
            return None
        facts = invocation()
        if not servable_as_text(facts):
            return None
        terms = await sponsor(
            SponsorshipRequest(
                organization_id=organization_id,
                actor_user_id=actor_user_id_for(user_id),
                api_key_id=api_key_id,
                requested_model=model,
                prompt_chars=prompt_chars,
                invocation=facts,
            )
        )
    except Exception as exc:
        logger.error(
            "BillingPort failed to offer terms: organization=%s: %s", organization_id, describe_port_error(exc)
        )
        return None
    if terms is None or prompt_chars > terms.max_prompt_chars:
        return None
    if not _servable(
        terms.model,
        requested=model,
        config=config,
        user_id=user_id,
        workspace_id=workspace_id,
        key_allowlist=key_allowlist,
        country_gate=country_gate,
    ):
        return None
    return terms


def _servable(
    forced: str,
    *,
    requested: str,
    config: GatewayConfig,
    user_id: str | None,
    workspace_id: uuid.UUID,
    key_allowlist: list[str] | None,
    country_gate: "CountryGate | None",
) -> bool:
    """Whether ``forced`` is a selector this caller is served on, by candidates that all serve it.

    Reads what the request would read and writes nothing, so a refusal here
    leaves no row and no hold. The caller's own endpoint, which its owner pays
    for, is never replaced by terms.
    """
    try:
        asked = resolve_provider_selector(config, requested, user_id, workspace_id=workspace_id, owned_endpoints=True)
    except (ValueError, AnyLLMError):
        asked = None
    if asked is not None and asked.owned_endpoint is not None:
        return False

    # An operator policy that claims the forced name would serve something else.
    if resolve_effective_policy(config, forced, user_id, workspace_id=workspace_id) is not None:
        return False
    try:
        plan = compile_catalog_plan(
            config,
            forced,
            user_id=user_id,
            allowlist=key_allowlist,
            workspace_id=workspace_id,
            country_gate=country_gate,
        )
    except NoEligibleCandidatesError:
        return False
    if plan is not None:
        # Every offering the walk could reach must be the forced model's own.
        if plan.policy_name != forced or any(attempt.display_model != forced for attempt in plan.attempts):
            return False
        candidates = [(attempt.instance, attempt.provider.value, attempt.model) for attempt in plan.attempts]
    else:
        try:
            resolved = resolve_provider_selector(
                config, forced, user_id, workspace_id=workspace_id, owned_endpoints=True
            )
        except (ValueError, AnyLLMError):
            return False
        # An alias claiming the forced name serves something else, and an endpoint of the caller's is theirs.
        # A catalog spelling also resolves as an alias, so only the operator's own claim is refused.
        if claimed_target(config, forced, user_id, workspace_id) is not None or resolved.owned_endpoint is not None:
            return False
        candidates = [(resolved.instance, resolved.provider.value, resolved.model)]

    for instance, provider, model in candidates:
        if key_model_refusal(key_allowlist, f"{instance}:{model}", selector=forced) is not None:
            return False
        if (
            organization_key_refusal(
                config, workspace_id, instance, provider, model, selector=forced, through_alias=False
            )
            is not None
        ):
            return False
    return True


def clamp_output_cap(kwargs: dict[str, Any], cap: int | None, dialect: Dialect) -> dict[str, Any]:
    """``kwargs`` held to ``cap`` output tokens, under the field this wire format dispatches.

    Sets the field when the caller sent none (or something that is not a token count), and lowers it
    when the caller asked for more; a smaller ask stands. A Messages request's ``thinking`` is dropped,
    since the budget it names must stay below ``max_tokens`` and the cap can fall under it. A request on
    no terms (``cap`` is ``None``) comes back untouched.
    """
    if cap is None:
        return kwargs
    field = "max_output_tokens" if dialect is Dialect.RESPONSES else "max_tokens"
    asked = kwargs.get(field)
    held = min(asked, cap) if isinstance(asked, int) and not isinstance(asked, bool) else cap
    clamped = {**kwargs, field: held}
    if dialect is Dialect.MESSAGES:
        clamped.pop("thinking", None)
    return clamped


def output_tokens_held(terms: Sponsorship, caller_cap: int | None) -> int:
    """The output the request is estimated at: what the caller asked for, never above the terms' cap."""
    return min(caller_cap if caller_cap is not None else terms.max_output_tokens, terms.max_output_tokens)


def worst_case_total(costs: list[Decimal]) -> Decimal:
    """The dearest of the candidates' costs, which is what the port's ceiling is compared against."""
    return max(costs, default=Decimal(0))
