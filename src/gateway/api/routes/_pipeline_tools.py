"""Guardrail merge, tool/MCP/sandbox admission, and provider dispatch helpers."""

from __future__ import annotations

import asyncio
import contextlib
import operator
import uuid
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Iterable,
    Mapping,
    Sequence,
)
from contextlib import AsyncExitStack
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import reduce
from typing import Any, NoReturn

import httpx
import httpx2
from any_llm import AnyLLM, LLMProvider
from any_llm.exceptions import (
    AnyLLMError,
)
from any_llm.providers.anthropic.base import BaseAnthropicProvider
from fastapi import HTTPException, Response, status

from gateway.api.routes._guardrail_answers import guarded_stream
from gateway.api.routes._guardrails import RequestGuardrails, deployment_guardrails_url
from gateway.api.routes._pipeline_admission import (
    ReservationRoundGate,
    ReservationToolGate,
    _admit_or_refuse,
    _declares_mcp,
    _discard_failed_funding_check,
    _hold_at_deployment_paid_rate,
    _hosted_candidate,
    _serve_from_hosted_credential,
    _walks_candidates,
)
from gateway.api.routes._pipeline_types import (
    ORGANIZATION_GUARDRAIL_CREDENTIAL_UNREADABLE_DETAIL,
    ORGANIZATION_GUARDRAILS_UNRESOLVABLE_DETAIL,
    CandidateVariant,
    ChunkT,
    DeclaredTools,
    EffectiveGuardrails,
    FormatAdapter,
    RequestContext,
    ResultT,
    SharedToolUse,
    ToolBackends,
    ToolContext,
    _facade_attr,
    _request_use_budget,
    _terms_of,
    _tool_use_caps,
    _web_tool_names,
    domain_error,
)
from gateway.api.routes._sponsorship import (
    clamp_output_cap,
)
from gateway.api.routes._unavailable_files import UnavailableFiles
from gateway.core.config import (
    GatewayConfig,
)
from gateway.core.database import DATABASE_ERRORS, describe_database_error, release_session
from gateway.core.error_codes import (
    INSUFFICIENT_FUNDS,
    INVALID_MODEL,
    ErrorKind,
    error_headers,
)
from gateway.core.settings.tools import effective_web_search_max_calls
from gateway.exceptions import TenancyError
from gateway.exceptions.tools_exceptions import (
    CodeExecutionContainerBusyError,
    CodeExecutionDeclarationError,
    CodeExecutionRefusedError,
    GatewayToolPricingRequiredError,
    McpConnectionUnavailableError,
    McpServerConfigurationError,
    McpServerDeclarationError,
    McpSignInRequiredError,
    SearchToolMisconfiguredError,
    WebAccessRefusedError,
    WebSearchCredentialRefusedError,
    WebSearchInterceptedError,
    WebSearchOptionRefusedError,
    WebSearchPolicyResolutionFailedError,
    WebToolDeclarationError,
    WebToolExecutorPinnedError,
    WorkspaceMcpServerNotFoundError,
    WorkspaceWebSearchDomainsExcludedError,
)
from gateway.log_config import logger
from gateway.models.guardrails import GuardrailConfig
from gateway.models.tools import (
    ResolvedCodeExecutionPolicy,
    ResolvedWebSearchConfig,
    WebTool,
)
from gateway.ports.billing_port import (
    FUNDS_CHECK_UNAVAILABLE_DETAIL,
    BillingPort,
    InsufficientFundsError,
)
from gateway.ports.model_provider_port import ModelProviderPort
from gateway.services.code_execution import (
    ContainerLease,
)
from gateway.services.files import SandboxFileBridge
from gateway.services.guardrail_catalog import (
    held_arguments,
    reaches_service,
    refused_arguments,
    tenant_arguments,
)
from gateway.services.guardrails import InProcessGuardrail
from gateway.services.inference import (
    DeploymentCharge,
    admit_deployment_paid,
    describe_port_error,
)
from gateway.services.mcp_client import MCPClientPool
from gateway.services.mcp_loop import (
    DEFAULT_MAX_TOOL_ITERATIONS,
    MAX_TOOL_ITERATIONS_CAP,
    ToolBackend,
)
from gateway.services.mcp_stateless import failure_class
from gateway.services.model_access import (
    McpAccess,
    resolve_request_mcp_access,
    unresolvable_model_detail,
)
from gateway.services.pricing_service import (
    GATEWAY_TOOL_PRICING_PROVIDER,
    gateway_tool_pricing_key,
    resolve_tool_rate,
)
from gateway.services.provider_kwargs import (
    ResolvedProvider,
    resolve_provider_selector,
)
from gateway.services.providers import (
    owned_endpoint_sdk_client,
)
from gateway.services.sandbox_backend import (
    CODE_EXECUTION_TOOL_NAME,
    SandboxBackend,
)
from gateway.services.secret_box import SecretBoxUnavailableError, SecretDecryptionError
from gateway.services.tenancy.organization_guardrail_runner import handle as guardrail_handle

from gateway.services.tenancy.organization_guardrail_service import (  # isort: skip
    ResolvedOrganizationGuardrail,
    resolve_organization_guardrails as resolve_organization_guardrails,
)
from gateway.services.mcp_loop import RoundGate
from gateway.services.tenancy.workspace_mcp_server_service import WorkspaceMcpServers
from gateway.services.tenancy.workspace_web_search_service import WorkspaceWebSearchPolicies
from gateway.services.tools import (
    NO_WEB_TOOLS,
    WEB_FETCH_TOOL_NAME,
    WEB_SEARCH_TOOL_NAME,
    AdmittedCodeExecution,
    AdmittedMcpServers,
    AdmittedWebTools,
    CandidateTools,
    CombinedToolBackend,
    DeclaredCodeExecution,
    DeclaredWebTools,
    McpConnectionService,
    McpSignInBackend,
    McpSignInNeeded,
    McpSignInReason,
    PricedTool,
    ProviderToolDeclaration,
    WebClaims,
    WebToolCallCap,
    WorkspaceCodeExecutionPolicies,
    WorkspaceWebExecutors,
    admit_mcp_servers,
    admit_web_access,
    admitted_tools,
    decide_candidate_tools,
    declare_code_execution,
    declares_provider_mcp,
    extract_web_tools,
    mcp_server_contacts,
    read_web_declarations,
    refuse_shadowed_builtin_tools,
    screened_backend,
    tools_to_price,
    unfunded_tool_detail,
    unpriced_tool_detail,
    validate_web_declarations,
)
from gateway.services.traces import NativeToolCapture
from gateway.streaming import (
    close_stream_quietly,
    hold_for_first_chunk,
)
from gateway.types.key_scope import KeyScope
from gateway.types.provider_file import ProviderFile
from gateway.types.tool_charges import InstanceRateKey, describe_rate_key


async def log_gateway_rejection(*args: Any, **kwargs: Any) -> None:
    from gateway.api.routes import _pipeline_settlement as _s

    fn = _facade_attr("log_gateway_rejection", _s.log_gateway_rejection, _s._orig_log_gateway_rejection)
    await fn(*args, **kwargs)


async def release_reservation(*args: Any, **kwargs: Any) -> None:
    from gateway.api.routes import _pipeline_settlement as _s

    fn = _facade_attr("release_reservation", _s.release_reservation, _s._orig_release_reservation)
    await fn(*args, **kwargs)


def _raise_for_unresolvable_model(model_selector: str, exc: Exception, *, detail: str | None = None) -> NoReturn:
    """Convert a selector-parse failure into an HTTP 400 with a helpful detail.

    resolve_provider_selector raises ValueError for an unparseable
    selector (no provider: prefix) and AnyLLMError for an unknown
    provider.  Both are client input errors; surfacing them as a bare 500 is
    confusing. ``detail`` replaces the general one where the caller has a
    more specific reason.
    """
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=detail or unresolvable_model_detail(model_selector),
        headers=error_headers(INVALID_MODEL),
    ) from exc


async def resolve_dispatch_provider(
    ctx: RequestContext,
    config: GatewayConfig,
    model_selector: str,
    *,
    adapter: FormatAdapter[Any, Any],
    model_provider: ModelProviderPort,
    billing: BillingPort,
    defer_sponsorship_claim: bool = False,
) -> ResolvedProvider:
    """Get the ``ResolvedProvider`` for dispatch, reusing the one computed for
    the pricing/budget gate (``ctx.resolved_provider``) instead of resolving
    the selector a second time. Route handlers should call this rather than ``resolve_provider_selector`` directly.

    Falls back to a fresh ``resolve_provider_selector`` call only when
    ``ctx.resolved_provider`` is ``None``. The request preamble refuses a
    selector it cannot resolve before dispatch, so this is a guard for a
    context built without one rather than a path a request normally takes.

    Whichever of the two produced it, the result then passes through
    :func:`_serve_from_hosted_credential`, which is where ``model_provider`` is
    asked to serve a candidate no stored credential could. That is the last rung
    and never displaces an earlier one; see that function. The caller's own
    endpoint skips it, holding its credential already, and is given the one HTTP
    client allowed to dial it.

    A candidate the port served is deployment-paid, and is admitted only past
    :func:`_admit_or_refuse`. ``billing`` must be resolved on
    ``ctx.db``, because the charge it arms joins that session's settlement.

    A request on sponsored terms claims them here, which is the last gate for
    a route that refuses nothing after it. A route that refuses more after this
    (the Responses route checks its provider and guardrails) passes
    ``defer_sponsorship_claim`` and takes the claim itself with
    :func:`claim_deferred_sponsorship` once those have passed.
    """
    if ctx.resolved_provider is not None:
        return await _prepare_for_dispatch(
            ctx,
            ctx.resolved_provider,
            model_selector,
            adapter=adapter,
            port=model_provider,
            billing=billing,
            defer_sponsorship_claim=defer_sponsorship_claim,
        )
    try:
        resolved = _facade_attr(
            "resolve_provider_selector", resolve_provider_selector, _orig_resolve_provider_selector
        )(config, model_selector, ctx.user_id, workspace_id=ctx.workspace_id, owned_endpoints=True)
    except (ValueError, AnyLLMError) as exc:
        # A reservation is already held for this selector, so it is released before the rejection is recorded.
        await release_reservation(ctx)
        await log_gateway_rejection(
            db=ctx.db,
            log_writer=ctx.log_writer,
            api_key_id=ctx.api_key_id,
            user_id=ctx.user_id,
            model=model_selector,
            requested_model=ctx.requested_model,
            provider=None,
            endpoint=adapter.endpoint,
            detail=unresolvable_model_detail(model_selector),
            status_code=status.HTTP_400_BAD_REQUEST,
            started_at=ctx.started_at,
            request_id=ctx.request_id,
            tags=ctx.tags,
            safety_identifier=ctx.upstream_user,
        )
        _raise_for_unresolvable_model(model_selector, exc)
    return await _prepare_for_dispatch(
        ctx,
        resolved,
        model_selector,
        adapter=adapter,
        port=model_provider,
        billing=billing,
        defer_sponsorship_claim=defer_sponsorship_claim,
    )


async def _prepare_for_dispatch(
    ctx: RequestContext,
    resolved: ResolvedProvider,
    model_selector: str,
    *,
    adapter: FormatAdapter[Any, Any],
    port: ModelProviderPort,
    billing: BillingPort,
    defer_sponsorship_claim: bool = False,
) -> ResolvedProvider:
    """Prepare credentials and enforce admission, or pin the network client for an owned endpoint."""
    ctx.model_provider = port
    if _walks_candidates(ctx):
        ctx.credential_candidate = _hosted_candidate(ctx, port=port, billing=billing)
    if resolved.owned_endpoint is not None:
        # The client re-checks and pins the endpoint's address on every request
        # and follows no redirect; see ``services/providers``.
        client_args = {"http_client": owned_endpoint_sdk_client(resolved.provider)}
        return replace(resolved, kwargs={**resolved.kwargs, "client_args": client_args})
    served = await _serve_from_hosted_credential(ctx, resolved, model_selector, adapter=adapter, port=port)
    ctx.served_provider_type = served.provider.value
    ctx.deployment_paid = served.deployment_paid
    if served.deployment_paid:
        await _hold_at_deployment_paid_rate(ctx, served, adapter=adapter)
    await _admit_or_refuse(
        ctx, served, adapter=adapter, billing=billing, defer_sponsorship_claim=defer_sponsorship_claim
    )
    return served


def _overlay_mandate(merged: dict[str, GuardrailConfig], mandated: Iterable[GuardrailConfig]) -> None:
    """Fold one mandated layer over the effective guardrail set, in place.

    Union by profile, with the stricter setting winning on every axis: a layer
    below may *add* guardrails and may tighten one, but can never weaken what a
    layer above mandated. `block` beats `monitor` for both `mode` and
    `on_unavailable`, since each is a choice between enforcing and observing.
    What a guardrail reads (`on`) is the union of the layers, so a layer below
    can widen it and never narrow it.

    The mandating entry also owns the URL and the validate kwargs for a profile
    it names, so a caller cannot point a mandated check at a service of their
    choosing.
    """
    for guardrail in mandated:
        below = merged.get(guardrail.profile)
        if below is None:
            merged[guardrail.profile] = guardrail
            continue
        merged[guardrail.profile] = guardrail.model_copy(
            update={
                "mode": "block" if "block" in (guardrail.mode, below.mode) else "monitor",
                "on": list(dict.fromkeys([*guardrail.on, *below.on])),
                "on_unavailable": (
                    "block" if "block" in (guardrail.on_unavailable, below.on_unavailable) else "monitor"
                ),
            }
        )


def merge_guardrail_layers(
    ctx: RequestContext,
    requested: list[GuardrailConfig] | None,
    organization: Sequence[ResolvedOrganizationGuardrail],
    *,
    policy: Sequence[GuardrailConfig] | None = None,
) -> EffectiveGuardrails:
    """The effective guardrails for this request, and the credentials they need.

    Three layers fold in one order, each able to add a check or tighten one and
    none able to weaken what is already there: the caller's own request, then
    what the caller's organization mandates for this workspace (otari#654), then
    what the deployment's routing policy mandates. The operator's layer is last
    because it is the outermost one: where a policy and an organization name the
    same profile, the operator's entry owns the endpoint the check is sent to.

    That last point is also why a profile the policy layer claims loses its
    organization credential here, and its definition with it. The credential was
    stored for the endpoint the organization named; once the policy's URL has
    replaced it, sending the secret on would be sending it somewhere it was
    never meant for. A definition goes the same way for the same reason: an
    operator who named a URL meant the check to go there, not to be answered
    here.

    A caller's own credential is kept only for a profile no layer mandates: a
    mandate replaces the caller's entry, URL included, and the caller's secret
    was meant for the caller's URL.

    Returns the caller's own list unchanged, `None` included, when no layer
    mandated anything, alongside the caller's credentials, an empty mandated set
    and no in-process entries: that is the shape `RequestGuardrails` treats
    as "no guardrails ran", and it is what keeps a deployment that configures
    nothing behaving exactly as it did.
    """
    if policy is None:
        policy = ctx.plan.guardrails if ctx.plan is not None else []
    if not organization and not policy:
        return EffectiveGuardrails(requested, _caller_credentials(requested, frozenset()), frozenset(), {})

    # Caller entries first, so a mandating layer of the same profile overwrites them.
    merged: dict[str, GuardrailConfig] = {guardrail.profile: guardrail for guardrail in requested or []}
    credentials: dict[str, str] = {}
    mandated: set[str] = set()
    in_process: dict[str, uuid.UUID] = {}
    for entry in organization:
        _overlay_mandate(merged, (entry.config,))
        mandated.add(entry.config.profile)
        if entry.credential:
            credentials[entry.config.profile] = entry.credential
        if entry.definition_id is not None:
            in_process[entry.config.profile] = entry.definition_id
    if policy:
        _overlay_mandate(merged, policy)
        for guardrail in policy:
            mandated.add(guardrail.profile)
            credentials.pop(guardrail.profile, None)
            in_process.pop(guardrail.profile, None)
    credentials |= _caller_credentials(requested, mandated)
    return EffectiveGuardrails(list(merged.values()), credentials, frozenset(mandated), in_process)


def _caller_credentials(requested: list[GuardrailConfig] | None, mandated: Collection[str]) -> dict[str, str]:
    """The credentials the caller sent, keyed by profile, for the profiles no layer mandates.

    Keying by profile is sound because a request body may not name a profile
    twice when one of its entries carries a credential (``RequestedGuardrails``).
    """
    return {
        guardrail.profile: guardrail.credential.get_secret_value()
        for guardrail in requested or []
        if guardrail.credential is not None and guardrail.profile not in mandated
    }


def _in_process_guardrails(ctx: RequestContext, effective: EffectiveGuardrails) -> dict[str, InProcessGuardrail | None]:
    """The guardrails this worker already holds for the profiles the merge marked.

    One dictionary lookup per profile, with nothing awaited and nothing built:
    the runner holds what it holds, and a definition it does not is ``None``
    here. That value is what makes the profile unevaluable rather than a check
    the deployment's guardrails service is asked for, which it has never heard
    of.

    An empty map where the organization is unknown is the true answer rather
    than a fallback: an in-process entry can only come from
    :func:`_resolve_organization_guardrails`, which refuses the request before
    resolving anything when the organization is missing.
    """
    organization_id = ctx.organization_id
    if organization_id is None:
        return {}
    return {
        profile: guardrail_handle(organization_id, definition_id)
        for profile, definition_id in effective.in_process.items()
    }


_DROPPED_ARGUMENTS_REPORTED: set[tuple[str, tuple[str, ...]]] = set()


_DROPPED_ARGUMENTS_REPORT_LIMIT = 1024


async def _held_to_the_catalog(service: str, guardrail: GuardrailConfig) -> GuardrailConfig:
    """A stored entry with what it sends the operator's service held to `held_arguments`."""
    if not reaches_service(guardrail.url, service) or not guardrail.validate_kwargs:
        return guardrail
    kept = held_arguments(guardrail.validate_kwargs, await tenant_arguments(service, guardrail.profile))
    if kept == guardrail.validate_kwargs:
        return guardrail
    dropped = (guardrail.profile, tuple(sorted(set(guardrail.validate_kwargs) - set(kept))))
    if (
        dropped not in _DROPPED_ARGUMENTS_REPORTED
        and len(_DROPPED_ARGUMENTS_REPORTED) < _DROPPED_ARGUMENTS_REPORT_LIMIT
    ):
        _DROPPED_ARGUMENTS_REPORTED.add(dropped)
        logger.warning("Guardrail %s keeps arguments its service's catalog does not admit; dropped %s", *dropped)
    return guardrail.model_copy(update={"validate_kwargs": kept})


async def _hold_tenant_arguments_to_the_catalog(
    adapter: FormatAdapter[Any, Any],
    ctx: RequestContext,
    requested: list[GuardrailConfig] | None,
    organization: list[ResolvedOrganizationGuardrail],
) -> tuple[list[GuardrailConfig] | None, list[ResolvedOrganizationGuardrail], list[GuardrailConfig]]:
    """Every layer's guardrails, with what they send the operator's service held to its catalog.

    An entry with no ``url`` of its own, or one naming that service (`reaches_service`), goes to the
    deployment's guardrails service, which answers with the operator's provider keys and may let an
    argument choose where they go (an ``api_base``), so it is sent only what `tenant_arguments`
    admits for the profile. A caller's
    entry asking for more is refused; the caller's entry for a profile another layer mandates is
    replaced whole, so it is not checked. An organization's mandate and a routing policy's entry
    are stored configuration, which an organization writes too, so they keep what
    `held_arguments` holds and the check still runs. Returned in the three layers'
    order: the caller's, the organization's, the routing policy's.
    """
    policy = list(ctx.plan.guardrails) if ctx.plan is not None else []
    service = deployment_guardrails_url(ctx.config)
    if service is None:
        return requested, organization, policy
    mandated = {guardrail.profile for guardrail in policy} | {entry.config.profile for entry in organization}
    for guardrail in requested or []:
        if reaches_service(guardrail.url, service) and guardrail.validate_kwargs and guardrail.profile not in mandated:
            refused = refused_arguments(guardrail.validate_kwargs, await tenant_arguments(service, guardrail.profile))
            if refused:
                raise adapter.error(
                    400,
                    f"Guardrail '{guardrail.profile}' goes to this deployment's guardrails service, which takes "
                    "only the validate_kwargs its catalog declares for the profile, and never model_id or "
                    f"system_prompt: {', '.join(refused)} cannot be sent. Name a url of your own to send "
                    "anything else.",
                    ErrorKind.INVALID_REQUEST,
                )
    held: list[ResolvedOrganizationGuardrail] = []
    for entry in organization:
        if entry.definition_id is None:
            entry = replace(entry, config=await _held_to_the_catalog(service, entry.config))
        held.append(entry)
    return requested, held, [await _held_to_the_catalog(service, guardrail) for guardrail in policy]


async def _resolve_organization_guardrails(
    adapter: FormatAdapter[Any, Any], ctx: RequestContext
) -> list[ResolvedOrganizationGuardrail]:
    """The guardrails the request's organization mandates for its workspace.

    One read per request rather than a cached overlay, per the seam #655 settled
    and #678 wrote down. Unlike the MCP and code-execution resolves beside it,
    this one is unconditional: those run only when a request opts into the
    feature, and a mandate that only ran when the caller asked for it would not
    be a mandate. The cost is one indexed query on a table an organization edits
    by hand.

    A missing organization fails closed. ``workspace.organization_id`` is not
    nullable, so ``organization_for_workspace_id`` answers ``None`` only when the
    workspace row itself is missing, and treating that as "no organization to
    consult" would skip every mandate silently on the one input that proves the
    tenancy could not be resolved.
    """
    if ctx.organization_id is None:
        raise adapter.error(500, ORGANIZATION_GUARDRAILS_UNRESOLVABLE_DETAIL, ErrorKind.API)
    try:
        return await _facade_attr(
            "resolve_organization_guardrails", resolve_organization_guardrails, _orig_resolve_organization_guardrails
        )(ctx.db, organization_id=ctx.organization_id, workspace_id=ctx.workspace_id)
    except (SecretBoxUnavailableError, SecretDecryptionError) as exc:
        # The operator's problem, not the caller's, and the underlying message
        # names the environment variable, so it stays in the log.
        logger.error(
            "Organization guardrail credential could not be decrypted for organization %s: %s",
            ctx.organization_id,
            exc,
        )
        raise adapter.error(500, ORGANIZATION_GUARDRAIL_CREDENTIAL_UNREADABLE_DETAIL, ErrorKind.API) from exc


async def prepare_gateway_tools(
    *,
    adapter: FormatAdapter[Any, Any],
    ctx: RequestContext,
    response: Response,
    declared: DeclaredTools,
    backends: ToolBackends,
) -> ToolContext:
    """Admit the gateway-run tools one request declared, handling the reservation release on a refusal.

    The steps run in a fixed order, so a request that breaks two rules always gets the same refusal.
    Every backend URL comes from the deployment and never from the request.

    A built-in tool declared in a provider's own words is decided for each candidate
    the request may be sent to (``decide_candidate_tools``), and the candidates that
    share one answer are admitted together. A refusal of one answer skips only its
    candidates, and refuses the request only where no candidate is left.

    NOTE: callers must not release the budget reservation after a refusal from here.
    """
    web_policy = _RequestWebPolicy(backends.ports.web_search_policy, ctx.workspace_id)
    unpriced_tool: PricedTool | None = None
    try:
        web_candidates = await _admit_web_declarations(adapter, ctx, declared, web_policy)
        guardrails = await _facade_attr("_admit_guardrails", _admit_guardrails, _orig__admit_guardrails)(
            adapter, ctx, response, declared
        )
        mcp = await _admit_mcp_servers(adapter, ctx, declared, backends.ports.mcp_server)
        code = await _declare_code_execution(adapter, ctx, declared, backends)
        candidates = _combined(web_candidates, _decide_for_candidates(adapter, ctx, [code.provider_declaration()]))
        answers = await _admit_candidates(adapter, ctx, code, candidates, web_policy=web_policy)
        if not any(isinstance(answer, _AdmittedTools) for answer in answers.values()):
            refusal = answers[candidates[0].claimed]
            assert isinstance(refusal, _ToolRefusal)
            unpriced_tool = refusal.unpriced_tool
            raise refusal.error
    except TenancyError as exc:
        # The admission steps render their own refusals; this keeps the hold from leaking
        # should a new one escape them.
        await release_reservation(ctx)
        raise domain_error(adapter, exc) from exc
    except HTTPException:
        await release_reservation(ctx)
        # After the refund, which `log_gateway_rejection` requires of its callers.
        if unpriced_tool is not None:
            await _log_unpriced_tool_rejection(adapter, ctx, unpriced_tool)
        raise
    except DATABASE_ERRORS:
        # A database failure is not an HTTPException, so the reservation is released here too.
        # The rollback comes first, because a failed statement leaves the session unusable for the release.
        await ctx.uow.abandon()
        with contextlib.suppress(*DATABASE_ERRORS):
            await release_reservation(ctx)
        raise
    except asyncio.CancelledError:
        # The client disconnected during an admission step's I/O. Released as a database failure is,
        # rolling back first, because an interrupted statement leaves the session unusable.
        await ctx.uow.abandon()
        with contextlib.suppress(*DATABASE_ERRORS):
            await release_reservation(ctx)
        raise

    admitted = {claimed: answer for claimed, answer in answers.items() if isinstance(answer, _AdmittedTools)}
    if backends.billing is not None:
        unfunded = await _admit_tool_funding(adapter, ctx, backends.billing, admitted)
        answers = {**answers, **unfunded}
        admitted = {claimed: answer for claimed, answer in admitted.items() if claimed not in unfunded}

    # Gotcha: the connection must not be held across the provider call that follows.
    await _facade_attr("release_session", release_session, _orig_release_session)(ctx.db)

    caps: dict[str, int] = {}
    for answer in admitted.values():
        caps |= _tool_use_caps(answer.web_access.search_tool_entry, answer.web.fetch_tool_entry)
    web_call_cap = WebToolCallCap(effective_web_search_max_calls(ctx.config))
    web_tools = frozenset[str]().union(
        *(
            _web_tool_names(answer.web_access.search_tool_entry, answer.web.fetch_tool_entry)
            for answer in admitted.values()
        )
    )
    shared = SharedToolUse(
        use_budget=_request_use_budget(caps, web_tools=web_tools, web_call_cap=web_call_cap),
        web_call_cap=web_call_cap,
    )
    shared.tally.spend_gate = ReservationToolGate(ctx)
    shared.round_gate = ReservationRoundGate(ctx)

    def _tool_context(answer: _AdmittedTools) -> ToolContext:
        code, web, web_access = answer.code, answer.web, answer.web_access
        return ToolContext(
            config=ctx.config,
            workspace_id=ctx.workspace_id,
            mcp_server_configs=mcp.servers,
            mcp_sign_in=mcp.sign_in,
            use_sandbox=code.use_sandbox,
            sandbox_tool_entry=code.tool_entry,
            code_execution_port=backends.ports.code_execution,
            sandbox_exec_timeout_s=code.exec_timeout_s,
            sandbox_session_image=code.session_image,
            sandbox_allowed_tools=code.allowed_tools,
            sandbox_container_lease=code.container_lease,
            sandbox_containers=code.containers,
            web=web_access,
            remaining_user_tools=web.remaining_user_tools,
            max_tool_iterations=min(
                declared.max_tool_iterations or DEFAULT_MAX_TOOL_ITERATIONS,
                MAX_TOOL_ITERATIONS_CAP,
                # The workspace's code-exec max_iterations bounds the loop too (no-op when unset).
                code.max_iterations or MAX_TOOL_ITERATIONS_CAP,
            ),
            tools_header=declared.tools_header,
            trace=ctx.trace,
            sandbox_files=backends.sandbox_files,
            shared=shared,
            web_provider_client=backends.ports.web_provider_client,
            guardrails=guardrails,
            output_cap=terms.max_output_tokens if (terms := _terms_of(ctx)) is not None else None,
        )

    contexts = {claimed: _tool_context(answer) for claimed, answer in admitted.items()}
    reserved = frozenset[str]().union(*(context.reserved_tool_names for context in contexts.values()))
    for context in contexts.values():
        context.reserved_tool_names = reserved
    # The first candidate that can be served is the one the request's own fields are built for.
    tool_ctx = next(contexts[candidate.claimed] for candidate in candidates if candidate.claimed in contexts)
    if len(answers) > 1:
        variants = {
            claimed: CandidateVariant(tools=answer.error if isinstance(answer, _ToolRefusal) else contexts[claimed])
            for claimed, answer in answers.items()
        }
        tool_ctx.candidate_variants = {
            key: variants[candidate.claimed] for key, candidate in zip(_candidates(ctx), candidates, strict=True)
        }
    return tool_ctx


@dataclass(frozen=True)
class _DeclaredClaims:
    """The built-in tools the candidates that share one answer are sent, before the web policy applies."""

    code: AdmittedCodeExecution
    web: DeclaredWebTools


@dataclass(frozen=True)
class _AdmittedTools:
    """The built-in tools admitted for the candidates that share one answer about them."""

    code: AdmittedCodeExecution
    web: DeclaredWebTools
    web_access: AdmittedWebTools


@dataclass(frozen=True)
class _ToolRefusal:
    """Why the candidates that share one answer cannot be served.

    ``unpriced_tool`` is the tool ``require_pricing`` refused, logged as a rejection
    only where the refusal answers the request. ``admitted`` is the code execution
    admitted before the refusal, whose container claim the request gives back
    unless another candidate runs in that container.
    """

    error: HTTPException
    unpriced_tool: PricedTool | None = None
    admitted: AdmittedCodeExecution | None = None


def _decide_for_candidates(
    adapter: FormatAdapter[Any, Any], ctx: RequestContext, declarations: Iterable[ProviderToolDeclaration | None]
) -> list[CandidateTools]:
    """What each candidate of the request is sent for ``declarations``, head first."""
    candidates = _candidates(ctx)
    return decide_candidate_tools(
        [declaration for declaration in declarations if declaration is not None],
        providers=[provider for provider, _ in candidates],
        models=[model for _, model in candidates],
        dialect=adapter.name,
    )


def _combined(*decided: Sequence[CandidateTools]) -> list[CandidateTools]:
    """Each candidate's answers for every set of declarations, taken together, head first."""
    return [reduce(operator.or_, answers) for answers in zip(*decided, strict=True)]


async def _admit_candidates(
    adapter: FormatAdapter[Any, Any],
    ctx: RequestContext,
    code: DeclaredCodeExecution,
    candidates: Sequence[CandidateTools],
    *,
    web_policy: _RequestWebPolicy,
) -> dict[frozenset[str], _AdmittedTools | _ToolRefusal]:
    """The tools each set of claims among ``candidates`` is admitted with, or why it is refused, head's first.

    The checks admission makes for a whole request, made once for the candidates that
    share one answer. The web policy is read once, for every web tool the answers
    declare between them, and only after each answer's own checks. Nothing is logged
    for a refusal here: the walk records each candidate it skips, and the caller logs
    the one that answers the request.
    """
    beside_sandbox = any(CODE_EXECUTION_TOOL_NAME in candidate.claimed for candidate in candidates)
    claims: dict[frozenset[str], _DeclaredClaims | _ToolRefusal] = {}
    for candidate in candidates:
        if candidate.claimed not in claims:
            claims[candidate.claimed] = await _declare_claims(
                adapter, ctx, code, candidate.claimed, beside_sandbox=beside_sandbox
            )
    await _release_unused_claims(claims.values())
    requested = [
        tool
        for tool in (WebTool.SEARCH, WebTool.FETCH)
        if any(isinstance(claim, _DeclaredClaims) and tool in claim.web.requested_tools for claim in claims.values())
    ]
    answers: dict[frozenset[str], _AdmittedTools | _ToolRefusal] = {}
    for key, claim in claims.items():
        if isinstance(claim, _ToolRefusal):
            answers[key] = claim
        else:
            answers[key] = await _admit_claims(adapter, ctx, claim, web_policy=web_policy, requested=requested)
    return answers


async def _declare_claims(
    adapter: FormatAdapter[Any, Any],
    ctx: RequestContext,
    code: DeclaredCodeExecution,
    claimed: frozenset[str],
    *,
    beside_sandbox: bool,
) -> _DeclaredClaims | _ToolRefusal:
    """What a candidate is sent where Otari runs the provider keywords in ``claimed``, or why it cannot be."""
    try:
        admitted = await code.admit(claimed=CODE_EXECUTION_TOOL_NAME in claimed, beside_sandbox=beside_sandbox)
    except (CodeExecutionDeclarationError, CodeExecutionRefusedError, CodeExecutionContainerBusyError) as exc:
        return _ToolRefusal(domain_error(adapter, exc))
    web_claims = WebClaims(search=WEB_SEARCH_TOOL_NAME in claimed, fetch=WEB_FETCH_TOOL_NAME in claimed)
    try:
        web = extract_web_tools(admitted.tools_after_sandbox, config=ctx.config, claims=web_claims)
    except WebToolDeclarationError as exc:
        return _refuse_after_admission(adapter, admitted, exc)
    return _DeclaredClaims(code=admitted, web=web)


def _refuse_after_admission(
    adapter: FormatAdapter[Any, Any], admitted: AdmittedCodeExecution, error: TenancyError
) -> _ToolRefusal:
    """Refuse a candidate admission already ran for, keeping the admission so its claim can be given back."""
    return _ToolRefusal(domain_error(adapter, error), admitted=admitted)


async def _release_unused_claims(claims: Iterable[_DeclaredClaims | _ToolRefusal]) -> None:
    """Give back each container claim that only refused candidates took.

    Candidates resuming one container share one claim, so a claim is released only
    where no admitted candidate runs in that container. Left held, it would keep the
    caller's own next resume of the container busy until it expires.
    """
    held: dict[str, AdmittedCodeExecution] = {}
    in_use: set[str] = set()
    for claim in claims:
        admitted = claim.code if isinstance(claim, _DeclaredClaims) else claim.admitted
        if admitted is None or admitted.container_lease is None or admitted.containers is None:
            continue
        container_id = admitted.container_lease.container_id
        if isinstance(claim, _DeclaredClaims):
            in_use.add(container_id)
        else:
            held.setdefault(container_id, admitted)
    for container_id, admitted in held.items():
        if container_id in in_use or admitted.containers is None:
            continue
        try:
            await admitted.containers.release(container_id)
        except DATABASE_ERRORS as exc:
            logger.warning("could not release container claim %s: %s", container_id, describe_database_error(exc))


async def _admit_tool_funding(
    adapter: FormatAdapter[Any, Any],
    ctx: RequestContext,
    billing: BillingPort,
    admitted: Mapping[frozenset[str], _AdmittedTools],
) -> dict[frozenset[str], _ToolRefusal]:
    """Pass the gateway tools each answer may run on the deployment's account through the funding gate.

    The model's gate (:func:`_admit_or_refuse`) only sees the model call, so a
    request whose organization pays for its model would otherwise run searches
    and sandboxes on the deployment's account with nothing paid in. The gate is
    the same one, asked once per distinct set of tools, so a fallback whose tools
    cannot be funded is skipped (returned as refused) without refusing a head
    that needs none of them. Refuses the request only where no answer is left;
    the refusal names the tools, so a caller can tell it from the model's.
    Sets ``ctx.tool_funding``, which settlement charges those calls through.
    """
    paid_by_answer: dict[frozenset[str], list[Any]] = {}
    for claimed, answer in admitted.items():
        paid = [
            tool
            for tool in _facade_attr("admitted_tools", admitted_tools, _orig_admitted_tools)(
                code_execution=answer.code.use_sandbox, web=answer.web_access
            )
            if tool.deployment_paid
        ]
        if paid:
            paid_by_answer[claimed] = paid
    if not paid_by_answer:
        return {}
    funding: DeploymentCharge | None = None
    verdicts: dict[frozenset[str], InsufficientFundsError | None] = {}
    unfunded: dict[frozenset[str], _ToolRefusal] = {}
    last_refusal: tuple[str, InsufficientFundsError, str] | None = None
    for claimed, paid in paid_by_answer.items():
        tool_keys = frozenset(gateway_tool_pricing_key(tool.name) for tool in paid)
        if tool_keys not in verdicts:
            try:
                funding = (
                    await _facade_attr("admit_deployment_paid", admit_deployment_paid, _orig_admit_deployment_paid)(
                        billing,
                        deployment_paid=True,
                        organization_id=ctx.organization_id,
                        billed=None,
                        api_key_id=ctx.api_key_id,
                        user_id=ctx.user_id,
                        request_id=ctx.request_id,
                        tools=tool_keys,
                    )
                    or funding
                )
                verdicts[tool_keys] = None
            except InsufficientFundsError as exc:
                verdicts[tool_keys] = exc
            except Exception as exc:
                logger.error(
                    "BillingPort failed to admit deployment-paid gateway tools: organization=%s request_id=%s: %s",
                    ctx.organization_id,
                    ctx.request_id,
                    describe_port_error(exc),
                )
                await _discard_failed_funding_check(ctx.db)
                await _facade_attr("_refuse_tool_funding", _refuse_tool_funding, _orig__refuse_tool_funding)(
                    ctx,
                    adapter,
                    gateway_tool_pricing_key(paid[0].name),
                    FUNDS_CHECK_UNAVAILABLE_DETAIL,
                    status.HTTP_503_SERVICE_UNAVAILABLE,
                )
                raise adapter.error(503, FUNDS_CHECK_UNAVAILABLE_DETAIL, ErrorKind.API) from exc
        refusal = verdicts[tool_keys]
        if refusal is not None:
            detail = unfunded_tool_detail(
                list(dict.fromkeys(tool.type for tool in paid)), refusal.public_message, declared=True
            )
            last_refusal = (gateway_tool_pricing_key(paid[0].name), refusal, detail)
            headers = error_headers(INSUFFICIENT_FUNDS, billing_url=refusal.action_url)
            unfunded[claimed] = _ToolRefusal(adapter.error(402, detail, ErrorKind.INVALID_REQUEST, headers=headers))
    if last_refusal is not None and len(unfunded) == len(admitted):
        tool_key, refused, detail = last_refusal
        logger.info(
            "Gateway tools refused for insufficient funds: organization=%s request_id=%s",
            ctx.organization_id,
            ctx.request_id,
        )
        await _facade_attr("_refuse_tool_funding", _refuse_tool_funding, _orig__refuse_tool_funding)(
            ctx, adapter, tool_key, detail, status.HTTP_402_PAYMENT_REQUIRED, error_code=INSUFFICIENT_FUNDS
        )
        raise adapter.error(
            402,
            detail,
            ErrorKind.INVALID_REQUEST,
            headers=error_headers(INSUFFICIENT_FUNDS, billing_url=refused.action_url),
        ) from refused
    # The commit also lands any credit admission granted, so a request whose
    # admission did not commit is not served on it, as at the model's gate.
    if funding is not None and not await _facade_attr("release_session", release_session, _orig_release_session)(
        ctx.db
    ):
        logger.error(
            "Could not commit a deployment-paid tool admission: organization=%s request_id=%s",
            ctx.organization_id,
            ctx.request_id,
        )
        await _facade_attr("_refuse_tool_funding", _refuse_tool_funding, _orig__refuse_tool_funding)(
            ctx,
            adapter,
            gateway_tool_pricing_key(next(iter(paid_by_answer.values()))[0].name),
            FUNDS_CHECK_UNAVAILABLE_DETAIL,
            status.HTTP_503_SERVICE_UNAVAILABLE,
        )
        raise adapter.error(503, FUNDS_CHECK_UNAVAILABLE_DETAIL, ErrorKind.API)
    ctx.tool_funding = funding
    return unfunded


async def _refuse_tool_funding(
    ctx: RequestContext,
    adapter: FormatAdapter[Any, Any],
    tool_key: str,
    detail: str,
    status_code: int,
    error_code: str | None = None,
) -> None:
    """Release the reservation and record a request the tools' funding gate refused."""
    await release_reservation(ctx)
    await log_gateway_rejection(
        db=ctx.db,
        log_writer=ctx.log_writer,
        api_key_id=ctx.api_key_id,
        user_id=ctx.user_id,
        model=tool_key,
        requested_model=ctx.requested_model,
        provider=GATEWAY_TOOL_PRICING_PROVIDER,
        endpoint=adapter.endpoint,
        detail=detail,
        status_code=status_code,
        started_at=ctx.started_at,
        request_id=ctx.request_id,
        tags=ctx.tags,
        safety_identifier=ctx.upstream_user,
        error_code=error_code,
    )


async def _admit_claims(
    adapter: FormatAdapter[Any, Any],
    ctx: RequestContext,
    claim: _DeclaredClaims,
    *,
    web_policy: _RequestWebPolicy,
    requested: Sequence[WebTool],
) -> _AdmittedTools | _ToolRefusal:
    """The tools a candidate is dispatched with, once the web policy and tool pricing allow them.

    ``requested`` is every web tool the request's candidates declare between them, which the policy is read for.
    """
    admitted, web = claim.code, claim.web
    try:
        web_access = await _admit_web_access(adapter, ctx, web, web_policy, requested)
    except HTTPException as exc:
        return _ToolRefusal(exc)
    priced = _facade_attr("tools_to_price", tools_to_price, _orig_tools_to_price)(
        code_execution=admitted.use_sandbox,
        code_execution_image=admitted.session_image,
        web=web_access,
        require_pricing=ctx.config.require_pricing,
        budget_exempt=ctx.reservation is not None and not ctx.reservation.counts_toward_budget,
    )
    if (
        unpriced := await _facade_attr("_unpriced_tool", _unpriced_tool, _orig__unpriced_tool)(ctx, priced)
    ) is not None:
        # The model gate's kind and code, so both no-pricing refusals have one wire shape per format.
        error = domain_error(
            adapter,
            GatewayToolPricingRequiredError(
                unpriced_tool_detail(unpriced.name, unpriced.rate_keys[0], enrichment=unpriced.enrichment)
            ),
        )
        return _ToolRefusal(error, unpriced_tool=unpriced)
    return _AdmittedTools(code=admitted, web=web, web_access=web_access)


class _RequestWebPolicy:
    """The workspace's web search policy, read at most once per request.

    It is read for every web tool the request's candidates declare between them, so
    a request whose candidates need different tools asks for the same tools, and as
    often, as one that decides them all alike.
    """

    def __init__(self, policies: WorkspaceWebSearchPolicies, workspace_id: uuid.UUID) -> None:
        self._policies = policies
        self._workspace_id = workspace_id
        self._read = False
        self._policy: ResolvedWebSearchConfig | None = None
        self._failure: WebSearchPolicyResolutionFailedError | None = None

    async def read(self, requested_tools: Sequence[WebTool]) -> ResolvedWebSearchConfig | None:
        """The policy, read for ``requested_tools`` the first time it is asked for.

        Raises:
            WebSearchPolicyResolutionFailedError: the policy could not be resolved.
        """
        if not self._read:
            try:
                self._policy = await self._policies.resolve(self._workspace_id, requested_tools)
            except WebSearchPolicyResolutionFailedError as exc:
                self._failure = exc
            self._read = True
        if self._failure is not None:
            raise self._failure
        return self._policy

    async def executors(self) -> WorkspaceWebExecutors:
        """Who the workspace pinned to run a provider's own search and fetch keywords."""
        return await self._policies.executors(self._workspace_id)


async def _admit_guardrails(
    adapter: FormatAdapter[Any, Any], ctx: RequestContext, response: Response, declared: DeclaredTools
) -> RequestGuardrails:
    """Run the request's guardrails over what it carries, with its organization's and its policy's merged in.

    A ``block`` flag on its input refuses the request, a flag on a tool result
    withholds that result, and a ``monitor`` flag annotates ``response``. The
    answer goes on checking the results of the tools the gateway runs.
    """
    # Merged here rather than in each route, so no completion endpoint can skip a mandate.
    requested, organization, policy = await _hold_tenant_arguments_to_the_catalog(
        adapter,
        ctx,
        declared.guardrails,
        await _facade_attr(
            "_resolve_organization_guardrails", _resolve_organization_guardrails, _orig__resolve_organization_guardrails
        )(adapter, ctx),
    )
    effective = merge_guardrail_layers(ctx, requested, organization, policy=policy)
    guardrails = RequestGuardrails(
        effective.configs,
        response=response,
        config=ctx.config,
        credentials=effective.credentials,
        mandated=effective.mandated,
        in_process=_in_process_guardrails(ctx, effective),
        trace=ctx.trace,
    )
    await guardrails.admit(declared.guardrail_targets() if guardrails.reads_request else ())
    return guardrails


async def _admit_mcp_servers(
    adapter: FormatAdapter[Any, Any], ctx: RequestContext, declared: DeclaredTools, servers: WorkspaceMcpServers
) -> AdmittedMcpServers:
    """The MCP servers the request may reach: its own, the stored ones its IDs name, and its workspace's attached ones.

    Only a request made with an API key that may call MCP tools gets the attached servers. The Playground
    names the servers it uses, and a master key belongs to no workspace.
    """
    provider_mcp = declares_provider_mcp(declared.tools)
    declares_mcp = _declares_mcp(declared)
    try:
        attach = (
            ctx.api_key is not None
            and not ctx.session
            and KeyScope.MCP_EXECUTE in ctx.api_key.scopes
            and await servers.any_attached(ctx.workspace_id, ctx.organization_id)
        )
        access = (
            await resolve_request_mcp_access(
                ctx.db, ctx.api_key, ctx.workspace_id, session_user_id=ctx.user_id if ctx.session else None
            )
            if declares_mcp or attach
            else McpAccess()
        )
        return await admit_mcp_servers(
            declared.mcp_servers,
            declared.mcp_server_ids,
            servers=servers,
            workspace_id=ctx.workspace_id,
            access=access,
            provider_mcp=provider_mcp,
            attach=attach,
        )
    except (
        McpServerDeclarationError,
        WorkspaceMcpServerNotFoundError,
        McpSignInRequiredError,
        McpServerConfigurationError,
        McpConnectionUnavailableError,
    ) as exc:
        raise domain_error(adapter, exc) from exc


async def _web_declarations(
    ctx: RequestContext, declared: DeclaredTools, web_policy: _RequestWebPolicy
) -> list[ProviderToolDeclaration]:
    """The provider web keywords the request declared, and who its workspace or it asked to run each.

    Raises:
        WebToolDeclarationError: a header cannot be read.
        WebSearchInterceptedError: the header hands the provider a search this deployment runs itself.
        WebToolExecutorPinnedError: the header asks for other than what the workspace pinned.
    """
    return await read_web_declarations(
        declared.tools,
        web_search_header=declared.web_search_header,
        web_fetch_header=declared.web_fetch_header,
        config=ctx.config,
        uniform=False,
        resolve_executors=web_policy.executors,
    )


async def _admit_web_declarations(
    adapter: FormatAdapter[Any, Any], ctx: RequestContext, declared: DeclaredTools, web_policy: _RequestWebPolicy
) -> list[CandidateTools]:
    """Who runs the request's provider web keywords on each candidate, head first.

    A declaration ambiguous whatever a candidate claims is refused here, before any network
    work and before any database read but the workspace's pins; one ambiguous for only some
    candidates refuses them alone.
    """
    try:
        candidates = _decide_for_candidates(adapter, ctx, await _web_declarations(ctx, declared, web_policy))
        distinct = dict.fromkeys(
            WebClaims(search=WEB_SEARCH_TOOL_NAME in candidate.claimed, fetch=WEB_FETCH_TOOL_NAME in candidate.claimed)
            for candidate in candidates
        )
        refusals: list[WebToolDeclarationError] = []
        for claims in distinct:
            try:
                validate_web_declarations(declared.tools, claims=claims)
            except WebToolDeclarationError as exc:
                refusals.append(exc)
        if refusals and len(refusals) == len(distinct):
            raise refusals[0]
    except (WebToolDeclarationError, WebSearchInterceptedError, WebToolExecutorPinnedError) as exc:
        raise domain_error(adapter, exc) from exc
    return candidates


async def _declare_code_execution(
    adapter: FormatAdapter[Any, Any],
    ctx: RequestContext,
    declared: DeclaredTools,
    backends: ToolBackends,
) -> DeclaredCodeExecution:
    """Read the request's code execution, refusing what no candidate could serve."""
    try:
        return await declare_code_execution(
            declared.tools,
            container_id=declared.container_id,
            code_execution_header=declared.code_execution_header,
            config=ctx.config,
            resolve_policy=lambda: _resolve_code_execution_policy(ctx, backends.ports.code_execution_policy),
            container_registry=backends.sandbox_containers,
        )
    except (CodeExecutionDeclarationError, CodeExecutionRefusedError) as exc:
        raise domain_error(adapter, exc) from exc


async def _admit_web_access(
    adapter: FormatAdapter[Any, Any],
    ctx: RequestContext,
    web: DeclaredWebTools,
    web_policy: _RequestWebPolicy,
    requested: Sequence[WebTool],
) -> AdmittedWebTools:
    """Narrow the declared web tools to what the workspace's web search policy permits, and resolve them.

    ``requested`` is what the policy is read for, where this is the first to read it.
    """
    if not web.declared_any:
        return NO_WEB_TOOLS
    try:
        admitted = admit_web_access(web, policy=await web_policy.read(requested), config=ctx.config)
    except WebSearchPolicyResolutionFailedError as exc:
        raise adapter.error(status.HTTP_503_SERVICE_UNAVAILABLE, exc.message, ErrorKind.API) from exc
    except (WebAccessRefusedError, WorkspaceWebSearchDomainsExcludedError) as exc:
        headers = error_headers(exc.error_code) if exc.error_code is not None else None
        raise adapter.error(403, exc.message, ErrorKind.PERMISSION, headers=headers) from exc
    except (
        WebSearchOptionRefusedError,
        WebSearchCredentialRefusedError,
        SearchToolMisconfiguredError,
        WebToolDeclarationError,
    ) as exc:
        raise domain_error(adapter, exc) from exc
    return admitted


def _dispatch_provider_name(ctx: RequestContext) -> str | None:
    """The any-llm provider the request's first attempt dispatches to, if known.

    Resolved in the preamble. ``None`` when it could not be, which the executor reads as "not
    natively served", the answer that brings the code here rather than forwarding
    a declaration nobody may honor.
    """
    if ctx.resolved_provider is not None:
        return ctx.resolved_provider.provider.value
    return None


def _dispatch_model(ctx: RequestContext) -> str | None:
    """The bare model the request's first attempt dispatches to, found as :func:`_dispatch_provider_name` is."""
    if ctx.resolved_provider is not None:
        return ctx.resolved_provider.model
    return None


def _candidates(ctx: RequestContext) -> list[tuple[str | None, str | None]]:
    """The any-llm provider and bare model of every candidate the request may dispatch to, head first.

    A routing plan's attempts, which the dispatch walks on failure; otherwise just
    :func:`_dispatch_provider_name` and :func:`_dispatch_model`.
    """
    if ctx.plan is not None and len(ctx.plan.attempts) > 1:
        return [(attempt.provider.value, attempt.model) for attempt in ctx.plan.attempts]
    return [(_dispatch_provider_name(ctx), _dispatch_model(ctx))]


async def _resolve_code_execution_policy(
    ctx: RequestContext,
    policies: WorkspaceCodeExecutionPolicies,
) -> ResolvedCodeExecutionPolicy | None:
    """The workspace's code execution policy: the preamble's read where it made one, else a fresh one."""
    if ctx.code_execution_policy_loaded:
        return ctx.code_execution_policy
    return await policies.for_request(ctx.workspace_id)


def _single_candidate_implementation(ctx: RequestContext) -> LLMProvider | None:
    """The any-llm provider a request's only candidate was sent to.

    The deployment's upstream when the hosted rung served it, whose instance (a
    region's ``<name>@<slug>``, say) names no provider, else the one its selector resolved to.
    """
    if ctx.served_provider_type is not None:
        return LLMProvider(ctx.served_provider_type)
    return ctx.resolved_provider.provider if ctx.resolved_provider is not None else None


async def _copy_provider_files(
    ctx: RequestContext,
    files_bridge: SandboxFileBridge | None,
    files: list[ProviderFile],
    *,
    provider: LLMProvider | None,
    instance: Any,
    call_kwargs: Mapping[str, Any],
) -> None:
    """Copy the files a provider's own sandbox produced for this request into ``/v1/files``.

    ``provider`` and ``instance`` are the candidate that served and ``call_kwargs`` what it was sent, whose
    credential can read the files.
    """
    if files_bridge is None or not files or provider is None or not isinstance(instance, str):
        return
    await files_bridge.copy_provider_files(
        files, provider=provider.value, provider_instance=instance, call_kwargs=call_kwargs
    )


async def _copying_produced_files(
    stream: AsyncIterator[ChunkT],
    dialect: str,
    copy: Callable[[list[ProviderFile]], Awaitable[None]],
    files_bridge: SandboxFileBridge | None,
    report: UnavailableFiles | None = None,
    client_left: asyncio.Event | None = None,
) -> AsyncIterator[ChunkT]:
    """Track and try to copy the provider files an outgoing event cites before forwarding it.

    Once ``client_left`` is set, the stream is only being read on for its usage, so events pass untouched.
    """
    try:
        async for chunk in stream:
            if client_left is not None and client_left.is_set():
                yield chunk
                continue
            files = SandboxFileBridge.produced_files(dialect, chunk)
            if report is not None:
                report.record(files)
            if files_bridge is not None:
                await files_bridge.store_inline_outputs(dialect, chunk)
                if files:
                    await copy(files)
            yield chunk
    finally:
        await close_stream_quietly(stream)


async def _log_unpriced_tool_rejection(adapter: FormatAdapter[Any, Any], ctx: RequestContext, tool: PricedTool) -> None:
    """Record a request refused because ``tool`` has no price, under the row its calls lack.

    A search or fetch tool's refusal is recorded under the tool and its
    provider, and any other tool's under ``otari:<tool>``. Logged for the same
    reason the model gate logs its 402: an operator who turns require_pricing on
    has to be able to see that live traffic is being dropped, and by what.
    """
    rate_key = tool.rate_keys[0]
    if isinstance(rate_key, InstanceRateKey) and rate_key.legacy_key is not None:
        provider, model = rate_key.legacy_key.partition(":")[0], rate_key.name
    else:
        provider, model = GATEWAY_TOOL_PRICING_PROVIDER, gateway_tool_pricing_key(tool.name)
    logger.warning("Rejecting request: gateway tool '%s' has no pricing for %s", tool.name, describe_rate_key(rate_key))
    await log_gateway_rejection(
        db=ctx.db,
        log_writer=ctx.log_writer,
        api_key_id=ctx.api_key_id,
        user_id=ctx.user_id,
        model=model,
        requested_model=ctx.requested_model,
        provider=provider,
        endpoint=adapter.endpoint,
        detail=unpriced_tool_detail(tool.name, rate_key, enrichment=tool.enrichment),
        status_code=status.HTTP_402_PAYMENT_REQUIRED,
        started_at=ctx.started_at,
        request_id=ctx.request_id,
        tags=ctx.tags,
    )


async def _unpriced_tool(ctx: RequestContext, tools: Sequence[PricedTool]) -> PricedTool | None:
    """The first of ``tools`` no pricing row prices, looked up as settlement looks it up.

    Checked at admission, rather than mid-loop, so the caller pays nothing for a
    request that was never going to settle. Which tools are checked, and which
    requests skip the check, is :func:`tools_to_price`'s to say.
    """
    for tool in tools:
        rate = await resolve_tool_rate(
            ctx.db,
            tool.rate_keys,
            label=tool.label,
            deployment_paid=tool.deployment_paid,
            organization_id=ctx.organization_id,
        )
        if rate is None:
            return tool
    return None


def _round_gate_of(tool_ctx: ToolContext) -> RoundGate | None:
    """The round gate in force for this request, or ``None``."""
    return tool_ctx.round_gate if tool_ctx.round_gate is not None and tool_ctx.round_gate.in_force else None


def _container_loop_option(adapter: FormatAdapter[Any, Any], backend: Any) -> dict[str, Any]:
    """The lease the Messages loop reports on its response, presence-encoded like the rest.

    Only the Messages dialect has a field for it, Anthropic's ``container``. The
    Responses items already carry the id, and every dialect gets the headers.
    """
    lease = getattr(backend, "lease", None)
    # An isinstance check rather than a None check: a test double stands in for
    # the backend here, and an attribute it never defined is not a lease.
    if not isinstance(lease, ContainerLease) or adapter.name != "messages":
        return {}
    return {"container": lease}


def _container_headers(lease: ContainerLease | None) -> dict[str, str]:
    """The response headers that name the held sandbox, for dialects with no field for it."""
    if lease is None:
        return {}
    return {
        "Otari-Container-Id": lease.container_id,
        "Otari-Container-Expires-At": lease.expires_at.isoformat(),
    }


def _declared_tool_names(tools: list[dict[str, Any]] | None) -> frozenset[str]:
    """The names of the tools a request declares for its client to run, in any of the three formats."""
    names: set[str] = set()
    for tool in tools or []:
        function = tool.get("function")
        name = function.get("name") if isinstance(function, dict) else tool.get("name")
        if isinstance(name, str):
            names.add(name)
    return frozenset(names)


@dataclass(frozen=True)
class _OpenedTools:
    """The tool backends one request opened, as the pool its tool loop drives."""

    pool: ToolBackend
    # The entered sandbox, whose lease the Messages loop reports. ``None`` without one.
    sandbox: SandboxBackend | None


async def _open_tool_backends(
    adapter: FormatAdapter[Any, Any], tool_ctx: ToolContext, stack: AsyncExitStack
) -> _OpenedTools:
    """Open each tool backend the request declared on ``stack``, combined into one pool when there are several.

    The MCP servers open first, so a request whose servers shadow a built-in tool any
    of its attempts runs here is refused before a sandbox is leased. The built-in
    backends come first in the pool, so a call that more than one backend owns reaches
    the gateway's own.
    """
    mcp: MCPClientPool | None = None
    if tool_ctx.mcp_server_configs:
        try:
            mcp = await stack.enter_async_context(
                _facade_attr("MCPClientPool", MCPClientPool, _orig_MCPClientPool)(
                    tool_ctx.mcp_server_configs,
                    tally=tool_ctx.tally,
                    trace=tool_ctx.trace,
                    ceded_tool_names=_declared_tool_names(tool_ctx.remaining_user_tools),
                    builtin_tool_names=tool_ctx.reserved_tool_names,
                    contacts=mcp_server_contacts,
                )
            )
        except McpConnectionUnavailableError as exc:
            raise domain_error(adapter, exc) from exc
        except McpServerDeclarationError as exc:
            # A request's own server whose allowed_tools names a tool it does not offer.
            raise domain_error(adapter, exc) from exc
        try:
            refuse_shadowed_builtin_tools(mcp, tool_ctx.reserved_tool_names)
        except McpServerDeclarationError as exc:
            raise domain_error(adapter, exc) from exc
    backends: list[ToolBackend] = []
    if tool_ctx.use_web_search or tool_ctx.use_web_fetch:
        backends.extend([await stack.enter_async_context(backend) for backend in tool_ctx.build_web_backends()])
    sandbox: SandboxBackend | None = None
    if tool_ctx.use_sandbox:
        sandbox = await stack.enter_async_context(tool_ctx.build_sandbox_backend())
        backends.append(sandbox)
    if mcp is not None:
        backends.append(mcp)
    # A server that refused the user's token at connect time, whose sign-in is over, gets a stand-in too.
    signed_out = [
        McpSignInNeeded(
            server_id=exc.mcp_server_id,
            name=cfg.name,
            purpose_hint=cfg.purpose_hint,
            user_id=exc.user_id,
            reason=McpSignInReason.NOT_SIGNED_IN,
        )
        for cfg, exc in (mcp.signed_out if mcp is not None else [])
    ]
    if tool_ctx.mcp_sign_in or signed_out:
        taken = {tool["function"]["name"] for backend in backends for tool in backend.openai_tools}
        backends.append(
            McpSignInBackend(
                [*tool_ctx.mcp_sign_in, *signed_out],
                mint=lambda server_id, user_id: McpConnectionService.sign_in_link(
                    tool_ctx.config, server_id=server_id, user_id=user_id, workspace_id=tool_ctx.workspace_id
                ),
                link_prefix=McpConnectionService.sign_in_link_prefix(tool_ctx.config),
                taken=taken | tool_ctx.reserved_tool_names | _declared_tool_names(tool_ctx.remaining_user_tools),
            )
        )
    if (guardrails := tool_ctx.guardrails) is not None and guardrails.guards_tools:
        backends = [screened_backend(backend, guardrails) for backend in backends]
    return _OpenedTools(pool=backends[0] if len(backends) == 1 else CombinedToolBackend(backends), sandbox=sandbox)


_PROVIDER_CONNECT_TIMEOUT_S = 5.0


_BOTH_SDK_PROVIDERS = frozenset({LLMProvider.DEEPSEEK, LLMProvider.META})


def _with_provider_timeout(kwargs: dict[str, Any], config: GatewayConfig) -> dict[str, Any]:
    """``kwargs`` with ``provider_request_timeout_seconds``, when the provider takes a per-request timeout.

    Without one the anthropic SDK refuses a non-streaming call whose ``max_tokens``
    could outlast its default limit. A ``native`` provider's SDK takes a
    ``Timeout`` (httpx2's for Anthropic's SDK, httpx's otherwise), so its
    connect stays short; a ``mapped`` one converts a float into its own
    setting. any-llm rejects any timeout for an ``unsupported`` provider, and
    for a pre-built client it cannot rebuild (Bedrock's bearer-token shape), so
    those keep their client's own timeout, as does a client the operator gave a
    ``timeout`` in ``client_args``.
    """
    client_args = kwargs.get("client_args") or {}
    if "timeout" in client_args or "client" in client_args:
        return kwargs
    provider = kwargs.get("provider")
    try:
        if provider is None:
            provider, _ = AnyLLM.split_model_provider(kwargs["model"])
        provider_class = AnyLLM.get_provider_class(provider)
        support = provider_class.TIMEOUT_SUPPORT
    except (KeyError, TypeError, ValueError, ImportError, AttributeError, AnyLLMError):
        # Unresolvable here means unresolvable in any-llm too, which reports it.
        return kwargs
    seconds = config.provider_request_timeout_seconds
    connect = min(seconds, _PROVIDER_CONNECT_TIMEOUT_S)
    if support == "native" and issubclass(provider_class, BaseAnthropicProvider):
        return {**kwargs, "timeout": httpx2.Timeout(seconds, connect=connect)}
    if support == "native" and LLMProvider(provider) not in _BOTH_SDK_PROVIDERS:
        return {**kwargs, "timeout": httpx.Timeout(seconds, connect=connect)}
    if support in ("native", "mapped"):
        return {**kwargs, "timeout": seconds}
    return kwargs


async def dispatch_non_stream(
    *,
    adapter: FormatAdapter[ResultT, Any],
    tool_ctx: ToolContext,
    call_kwargs: dict[str, Any],
    on_first_response: Callable[[], None] | None = None,
    on_dispatch: Callable[[], None] | None = None,
    native_capture: NativeToolCapture | None = None,
) -> ResultT:
    """Non-streaming dispatch: plain provider call, or the tool loop over every
    backend the request declared (MCP pool / sandbox / web retrieval), opened for
    the duration of the loop. ``on_dispatch`` runs once the backends are open,
    right before the first provider call.
    """
    call_kwargs = clamp_output_cap(
        _with_provider_timeout(call_kwargs, tool_ctx.config), tool_ctx.output_cap, adapter.name
    )
    if not tool_ctx.use_tool_loop:
        if on_dispatch is not None:
            on_dispatch()
        options = {"native_capture": native_capture} if native_capture is not None else {}
        return await adapter.call_provider(call_kwargs, **options)

    async with AsyncExitStack() as stack:
        opened = await _facade_attr("_open_tool_backends", _open_tool_backends, _orig__open_tool_backends)(
            adapter, tool_ctx, stack
        )
        kwargs = adapter.inject_hints(call_kwargs, opened.pool.purpose_hints(), header=tool_ctx.tools_header)
        if on_dispatch is not None:
            on_dispatch()
        return await adapter.run_tool_loop(
            kwargs,
            opened.pool,
            tool_ctx.max_tool_iterations,
            on_first_response,
            native_tools=tool_ctx.native_tools(adapter.name),
            use_budget=tool_ctx.use_budget,
            round_gate=_round_gate_of(tool_ctx),
            native_capture=native_capture,
            **_container_loop_option(adapter, opened.sandbox),
        )


class _ToolBackendKind(StrEnum):
    """The kind of tool backend a streamed request holds open, as its log lines name it."""

    MCP = "MCP"
    SANDBOX = "sandbox"
    WEB_RETRIEVAL = "web retrieval"
    COMBINED = "combined"

    @classmethod
    def of(cls, tool_ctx: ToolContext) -> _ToolBackendKind:
        declared = [
            kind
            for kind, used in (
                (cls.MCP, bool(tool_ctx.mcp_server_configs) or bool(tool_ctx.mcp_sign_in)),
                (cls.SANDBOX, tool_ctx.use_sandbox),
                (cls.WEB_RETRIEVAL, tool_ctx.use_web_search or tool_ctx.use_web_fetch),
            )
            if used
        ]
        return declared[0] if len(declared) == 1 else cls.COMBINED


async def _close_tool_backend(closing: Awaitable[object], kind: _ToolBackendKind) -> None:
    """Await a tool backend's close, logging an ordinary failure rather than raising it.

    A failed close must not replace or cut off what the stream produced, but a cancellation still propagates.
    """
    try:
        await closing
    except BaseExceptionGroup as group:
        ordinary, fatal = group.split(Exception)
        if ordinary is not None:
            logger.warning("The %s tool backend failed to close: %s", kind, failure_class(ordinary))
        if fatal is not None:
            raise fatal from None
    except Exception as exc:
        logger.warning("The %s tool backend failed to close: %s", kind, failure_class(exc))


async def _enter_tool_backends(
    adapter: FormatAdapter[Any, Any], tool_ctx: ToolContext, stack: AsyncExitStack
) -> _OpenedTools:
    """:func:`_open_tool_backends`, closing whatever it entered on ``stack`` when it raises."""
    try:
        # May raise SandboxNotReachableError or a refusal.
        return await _facade_attr("_open_tool_backends", _open_tool_backends, _orig__open_tool_backends)(
            adapter, tool_ctx, stack
        )
    except BaseException as exc:
        await _close_tool_backend(stack.__aexit__(type(exc), exc, exc.__traceback__), _ToolBackendKind.of(tool_ctx))
        raise


async def _opening_backend_stream(
    adapter: FormatAdapter[Any, ChunkT],
    kwargs: dict[str, Any],
    tool_ctx: ToolContext,
    on_first_response: Callable[[], None] | None = None,
    on_dispatch: Callable[[], None] | None = None,
    native_capture: NativeToolCapture | None = None,
) -> AsyncIterator[ChunkT]:
    """The tool loop's stream, opening its backends on the first read."""
    stack = AsyncExitStack()
    opened = await _enter_tool_backends(adapter, tool_ctx, stack)
    if on_dispatch is not None:
        on_dispatch()
    async with contextlib.aclosing(
        _eager_backend_stream(adapter, kwargs, opened, stack, tool_ctx, on_first_response, native_capture)
    ) as stream:
        async for event in stream:
            yield event


async def _eager_backend_stream(
    adapter: FormatAdapter[Any, ChunkT],
    kwargs: dict[str, Any],
    opened: _OpenedTools,
    stack: AsyncExitStack,
    tool_ctx: ToolContext,
    on_first_response: Callable[[], None] | None = None,
    native_capture: NativeToolCapture | None = None,
) -> AsyncGenerator[ChunkT]:
    # The backends on ``stack`` were entered by the caller; this generator
    # closes them once the stream finishes or errors, and hands them the error
    # so a backend can abandon work nobody will read.
    kind = _ToolBackendKind.of(tool_ctx)
    try:
        hinted = adapter.inject_hints(kwargs, opened.pool.purpose_hints(), header=tool_ctx.tools_header)
        stream = adapter.open_tool_loop_stream(
            hinted,
            opened.pool,
            tool_ctx.max_tool_iterations,
            native_tools=tool_ctx.native_tools(adapter.name),
            use_budget=tool_ctx.use_budget,
            round_gate=_round_gate_of(tool_ctx),
            native_capture=native_capture,
            on_first_response=on_first_response,
            rounds=tool_ctx.rounds,
            **_container_loop_option(adapter, opened.sandbox),
        )
        try:
            async for event in stream:
                yield event
        finally:
            await close_stream_quietly(stream)
    except BaseException as exc:
        await _close_tool_backend(stack.__aexit__(type(exc), exc, exc.__traceback__), kind)
        raise
    await _close_tool_backend(stack.aclose(), kind)


async def open_stream(
    *,
    adapter: FormatAdapter[Any, ChunkT],
    tool_ctx: ToolContext,
    call_kwargs: dict[str, Any],
    on_first_response: Callable[[], None] | None = None,
    on_dispatch: Callable[[], None] | None = None,
    native_capture: NativeToolCapture | None = None,
) -> AsyncIterator[ChunkT]:
    """Open the upstream stream for a single-attempt streaming request.

    A provider stream, and a tool loop, is held for its first chunk
    (:func:`hold_for_first_chunk`), so a provider failure before any output raises
    here, where a routing walk can still fall over. A tool loop calls
    ``on_first_response`` once its first provider round has ended, since the
    gateway's tools may run before anything reaches the hold.

    The tool backends open before the response commits, so a backend-unreachable
    error or a refused MCP tool name surfaces as an HTTP error rather than landing
    in the SSE channel after a 200 OK. With a hold, opening counts toward its
    window, so a slow MCP server cannot keep the headers waiting past it; a backend
    slower than that still opens, and its failure arrives as an error event.

    When a guardrail reads the answer, the stream is held for it on its way
    out (:func:`guarded_stream`). ``on_dispatch`` runs once any backends are
    open, right before the first provider call.
    """
    stream = await _open_unguarded_stream(
        adapter, tool_ctx, call_kwargs, on_first_response, on_dispatch, native_capture
    )
    guardrails = tool_ctx.guardrails
    if guardrails is None or not guardrails.reads_answer:
        return stream
    return guarded_stream(stream, guardrails, adapter.name, adapter.extract_stream_usage)


async def _open_unguarded_stream(
    adapter: FormatAdapter[Any, ChunkT],
    tool_ctx: ToolContext,
    call_kwargs: dict[str, Any],
    on_first_response: Callable[[], None] | None,
    on_dispatch: Callable[[], None] | None = None,
    native_capture: NativeToolCapture | None = None,
) -> AsyncIterator[ChunkT]:
    kwargs = adapter.prepare_stream_kwargs(clamp_output_cap(call_kwargs, tool_ctx.output_cap, adapter.name))

    if not tool_ctx.use_tool_loop:
        if on_dispatch is not None:
            on_dispatch()
        options = {"native_capture": native_capture} if native_capture is not None else {}
        stream = await adapter.open_provider_stream(kwargs, **options)
        if native_capture is not None:
            stream = native_capture.stream(stream)
        return await hold_for_first_chunk(stream, tool_ctx.config)

    if tool_ctx.config.streaming_first_chunk_hold_ms > 0:
        return await hold_for_first_chunk(
            _opening_backend_stream(adapter, kwargs, tool_ctx, on_first_response, on_dispatch, native_capture),
            tool_ctx.config,
        )
    stack = AsyncExitStack()
    opened = await _enter_tool_backends(adapter, tool_ctx, stack)
    # The response's timing headers are built before this generator is first read,
    # so the dispatch is noted now that the backends are open rather than on that read.
    if on_dispatch is not None:
        on_dispatch()
    return _eager_backend_stream(adapter, kwargs, opened, stack, tool_ctx, on_first_response, native_capture)


_orig_MCPClientPool = MCPClientPool

_orig__admit_guardrails = _admit_guardrails

_orig__open_tool_backends = _open_tool_backends

_orig__refuse_tool_funding = _refuse_tool_funding

_orig__resolve_organization_guardrails = _resolve_organization_guardrails

_orig__unpriced_tool = _unpriced_tool
_orig_admitted_tools = admitted_tools

_orig_admit_deployment_paid = admit_deployment_paid

_orig_release_session = release_session

_orig_resolve_organization_guardrails = resolve_organization_guardrails

_orig_resolve_provider_selector = resolve_provider_selector

_orig_tools_to_price = tools_to_price
