"""Terms a billing port may offer a request its organization cannot pay for, and the proof they can be served.

A port offers terms from the organization alone. The gateway accepts them only
for a request it can serve on them: text in and text out, no tool the gateway or
the provider would run (functions the caller runs itself are fine), one choice,
and a forced selector this caller may use, resolved the way the request would
resolve it. Whatever fails leaves the request exactly as the caller sent it, so
it is priced, logged and refused on the model they named, and the rule that
declined the terms travels with it (:class:`SponsorshipDecline`) so that a refusal
can name it.
"""

import uuid
from collections.abc import Callable
from dataclasses import dataclass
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
from gateway.ports.model_provider_port import ModelProviderPort
from gateway.services.inference import DeploymentCharge, actor_user_id_for, describe_port_error
from gateway.services.model_access import key_model_refusal, organization_key_refusal
from gateway.services.policy_store import resolve_effective_policy
from gateway.services.provider_kwargs import (
    ResolvedProvider,
    claimed_target,
    missing_declared_credential,
    resolve_provider_selector,
)
from gateway.services.providers import serve_on_hosted_provider
from gateway.services.routing import NoEligibleCandidatesError, compile_catalog_plan
from gateway.services.tools import Dialect

if TYPE_CHECKING:
    from gateway.services.providers import CountryGate

_TEXT = frozenset({"text"})


@dataclass(frozen=True)
class SponsorshipDecline:
    """The rule that left a request off terms, for a log line and for the refusal it ends in."""

    rule: str
    """A stable name, for logs."""
    reason: str
    """What the request did or asked, finishing the sentence "this request ..."."""


@dataclass(frozen=True)
class SponsorshipOffer:
    """What :func:`offered_terms` found: terms to serve on, or the rule that declined them, or neither when none."""

    terms: Sponsorship | None = None
    declined: SponsorshipDecline | None = None


_NOT_TEXT = SponsorshipDecline("not_text", "sends or asks for something other than text")
_STORED_CONTENT = SponsorshipDecline("stored_content", "refers to content stored at the provider")
_MANY_CHOICES = SponsorshipDecline("many_choices", "asks for more than one completion (n above 1)")
_RUNS_TOOLS = SponsorshipDecline(
    "gateway_run_tools", "asks for a tool Otari or the provider would run (web search, web fetch, code execution, MCP)"
)
_OWN_MODEL = SponsorshipDecline(
    "model_not_sponsorable", "names a model or routing policy the free request cannot replace"
)
_FORCED_MODEL = SponsorshipDecline(
    "forced_model_unavailable", "comes from a key that may not use the free request's model"
)
_CONTINUATION_NOT_COVERED = SponsorshipDecline(
    "continuation_not_covered", "continues a tool call, and the terms offered no cover for it"
)
_NO_HOSTED_CREDENTIAL = SponsorshipDecline(
    "hosted_credential_unavailable", "names a model Otari has no hosted credential for"
)


def text_only_decline(facts: InvocationFacts) -> SponsorshipDecline | None:
    """The rule a request breaks by not sending and asking for text alone, in full view, as one choice, or ``None``.

    Tools are judged by who runs them: functions the caller runs itself are text in, text out, and are
    allowed; anything the gateway or a provider would run declines the request.
    """
    if not facts.complete:
        return _STORED_CONTENT
    if facts.input_kinds != _TEXT or facts.output_modalities != _TEXT:
        return _NOT_TEXT
    if facts.choices != 1:
        return _MANY_CHOICES
    if facts.declares_tools:
        return _RUNS_TOOLS
    return None


def servable_as_text(facts: InvocationFacts) -> bool:
    """Whether the request sends and asks for text alone, in full view, as one choice, declaring nothing to run."""
    return text_only_decline(facts) is None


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
    model_provider: ModelProviderPort,
) -> SponsorshipOffer:
    """The terms the request is served on, or the rule that left it as the caller sent it.

    Only a request for a model the deployment would pay for is offered any: one
    its caller's own credential serves is served on it, funds or none. A port that
    offers nothing is never shown the request's body, and one that fails to answer
    is logged and read as offering nothing, since the request still has its
    ordinary path.

    A rule declines the request without asking the port, so nothing is logged
    for it here: a funded organization's tool request would write a line each.
    The decline travels on the offer, and is logged where the request is refused
    for funds, which is the only place it matters. One the port's own terms ran into
    is logged here, since the port had offered.
    """
    if billing is None or invocation is None or organization_id is None:
        return SponsorshipOffer()
    # Looked up rather than called, so a port written before sponsorship, one that does
    # not subclass ``BillingPort``, reads as one that offers nothing.
    offers = getattr(billing, "offers_sponsorship", None)
    sponsor = getattr(billing, "sponsor_request", None)
    if offers is None or sponsor is None:
        return SponsorshipOffer()
    terms: Sponsorship | None
    try:
        if not await offers():
            return SponsorshipOffer()
        if not DeploymentCharge.accepted_as_sponsored_by(billing):
            # Its charge would fail once the response was served, so it is not put on terms.
            logger.error("BillingPort offers terms but its charge takes no `sponsored` keyword: none are offered")
            return SponsorshipOffer()
        facts = invocation()
        if (decline := text_only_decline(facts)) is not None:
            return SponsorshipOffer(declined=decline)
        asked = _asked_without_declared_credential(
            config,
            model,
            user_id=user_id,
            workspace_id=workspace_id,
            key_allowlist=key_allowlist,
            country_gate=country_gate,
        )
        if asked is None:
            return SponsorshipOffer(declined=_OWN_MODEL)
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
        return SponsorshipOffer()
    if terms is None:
        # A tool call's follow-up is refused as any request is. A port that served the call on terms can say
        # its turn is over, which is the one thing worth telling a caller whose first reply worked.
        return SponsorshipOffer(declined=_CONTINUATION_NOT_COVERED if facts.continues_tool_call else None)
    if prompt_chars > terms.max_prompt_chars:
        return _declined_after_offer(
            organization_id,
            SponsorshipDecline(
                "prompt_too_large",
                f"has {prompt_chars:,} characters of input, over the {terms.max_prompt_chars:,} it covers",
            ),
        )
    if not _servable(
        terms.model,
        config=config,
        user_id=user_id,
        workspace_id=workspace_id,
        key_allowlist=key_allowlist,
        country_gate=country_gate,
    ):
        return _declined_after_offer(organization_id, _FORCED_MODEL)
    if not await _port_serves(
        asked,
        config=config,
        port=model_provider,
        organization_id=organization_id,
        workspace_id=workspace_id,
        country_gate=country_gate,
    ):
        return _declined_after_offer(organization_id, _NO_HOSTED_CREDENTIAL)
    return SponsorshipOffer(terms=terms)


def _declined_after_offer(organization_id: uuid.UUID, decline: SponsorshipDecline) -> SponsorshipOffer:
    """The offer for a request the port offered terms and the gateway then declined them, with the line saying why."""
    logger.info("Sponsored terms offered but declined: organization=%s rule=%s", organization_id, decline.rule)
    return SponsorshipOffer(declined=decline)


def _asked_without_declared_credential(
    config: GatewayConfig,
    requested: str,
    *,
    user_id: str | None,
    workspace_id: uuid.UUID,
    key_allowlist: list[str] | None,
    country_gate: "CountryGate | None",
) -> ResolvedProvider | None:
    """The candidate the caller's own model is first sent to, when no credential they declared serves it.

    ``None`` when a declared credential does (the caller's own key or endpoint, a stored provider or a
    ``config.yml`` entry), because that request is served on it without funds and is not the port's to
    replace. ``None`` too for a name the gateway cannot lay out, which is a policy (its candidates depend on
    state read at dispatch) or a selector it cannot resolve: the request is then served, or refused, as sent.
    """
    if resolve_effective_policy(config, requested, user_id, workspace_id=workspace_id) is not None:
        return None
    try:
        plan = compile_catalog_plan(
            config,
            requested,
            user_id=user_id,
            allowlist=key_allowlist,
            workspace_id=workspace_id,
            country_gate=country_gate,
        )
        if plan is not None:
            head = plan.attempts[0]
            candidate = ResolvedProvider(
                instance=head.instance, provider=head.provider, model=head.model, kwargs=head.kwargs
            )
        else:
            candidate = resolve_provider_selector(
                config, requested, user_id, workspace_id=workspace_id, owned_endpoints=True
            )
    except (NoEligibleCandidatesError, ValueError, AnyLLMError):
        return None
    if candidate.owned_endpoint is not None:
        return None
    if missing_declared_credential(config, candidate.instance, candidate.provider, candidate.kwargs) is None:
        return None
    return candidate


async def _port_serves(
    candidate: ResolvedProvider,
    *,
    config: GatewayConfig,
    port: ModelProviderPort,
    organization_id: uuid.UUID,
    workspace_id: uuid.UUID,
    country_gate: "CountryGate | None",
) -> bool:
    """Whether ``candidate`` is served on the deployment's hosted credential, which is what pays for it.

    A refusal or failure reads as no, so the request goes on as the caller sent it and meets that
    refusal there.
    """
    try:
        served = await serve_on_hosted_provider(
            config,
            port,
            candidate,
            organization_id=organization_id,
            workspace_id=workspace_id,
            country_gate=country_gate,
        )
    except Exception as exc:
        logger.info(
            "Hosted credential unavailable for the model asked, so no terms are offered: organization=%s: %s",
            organization_id,
            describe_port_error(exc),
        )
        return False
    return served is not None


def _servable(
    forced: str,
    *,
    config: GatewayConfig,
    user_id: str | None,
    workspace_id: uuid.UUID,
    key_allowlist: list[str] | None,
    country_gate: "CountryGate | None",
) -> bool:
    """Whether ``forced`` is a selector this caller is served on, by candidates that all serve it.

    Reads what the request would read and writes nothing, so a refusal here
    leaves no row and no hold.
    """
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


# The reasoning scale the forced model takes. A caller's hint was written for the model they named,
# so a level it lacks is read as the nearest one it has; a word outside the scale is dropped.
_EFFORT_ON_TERMS = {
    "none": "low",
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "high",
    "max": "high",
}
REASONING_FIELDS = ("reasoning_effort", "reasoning", "thinking")
ENCRYPTED_REASONING = "reasoning.encrypted_content"


def _effort_on_terms(effort: Any) -> str | None:
    return _EFFORT_ON_TERMS.get(effort) if isinstance(effort, str) else None


def _with_reasoning_the_terms_serve(kwargs: dict[str, Any]) -> dict[str, Any]:
    """``kwargs`` with the caller's reasoning hint read on the forced model's scale, or dropped where it has none.

    Covers each wire format's spelling: ``reasoning_effort``, a Responses ``reasoning`` object and its
    ``include`` of encrypted reasoning, and a Messages ``thinking`` budget and ``output_config.effort``
    (carried as ``output_format``). Only an effort the scale holds survives; what else the caller set beside it
    (a summary, a token budget) was sized for the model they named.
    """
    held = {key: value for key, value in kwargs.items() if key not in REASONING_FIELDS}
    if (effort := _effort_on_terms(kwargs.get("reasoning_effort"))) is not None:
        held["reasoning_effort"] = effort
    reasoning = kwargs.get("reasoning")
    if isinstance(reasoning, dict) and (effort := _effort_on_terms(reasoning.get("effort"))) is not None:
        held["reasoning"] = {"effort": effort}
    include = held.get("include")
    if isinstance(include, list):
        if kept := [item for item in include if item != ENCRYPTED_REASONING]:
            held["include"] = kept
        else:
            del held["include"]
    output_format = held.get("output_format")
    if isinstance(output_format, dict) and "effort" in output_format:
        rest = {key: value for key, value in output_format.items() if key != "effort"}
        if (effort := _effort_on_terms(output_format["effort"])) is not None:
            rest["effort"] = effort
        if rest:
            held["output_format"] = rest
        else:
            del held["output_format"]
    return held


def clamp_output_cap(kwargs: dict[str, Any], cap: int | None, dialect: Dialect) -> dict[str, Any]:
    """``kwargs`` held to ``cap`` output tokens, under the field this wire format dispatches.

    Sets the field when the caller sent none (or something that is not a token count), and lowers it
    when the caller asked for more; a smaller ask stands. The reasoning hint is read on the forced model's
    scale (:func:`_with_reasoning_the_terms_serve`), which also drops a Messages ``thinking``, whose budget
    must stay below ``max_tokens`` and the cap can fall under it. A request on no terms (``cap`` is
    ``None``) comes back untouched.
    """
    if cap is None:
        return kwargs
    field = "max_output_tokens" if dialect is Dialect.RESPONSES else "max_tokens"
    asked = kwargs.get(field)
    held = min(asked, cap) if isinstance(asked, int) and not isinstance(asked, bool) else cap
    return {**_with_reasoning_the_terms_serve(kwargs), field: held}


def output_tokens_held(terms: Sponsorship, caller_cap: int | None) -> int:
    """The output the request is estimated at: what the caller asked for, never above the terms' cap."""
    return min(caller_cap if caller_cap is not None else terms.max_output_tokens, terms.max_output_tokens)


def worst_case_total(costs: list[Decimal]) -> Decimal:
    """The dearest of the candidates' costs, which is what the port's ceiling is compared against."""
    return max(costs, default=Decimal(0))
