"""Private inference on Tinfoil, relayed without reading it.

A client attests a Tinfoil enclave itself and encrypts each request body to the
enclave's attested key, so this route never holds anything that decrypts a
prompt or a completion. It authenticates the caller's Otari key, admits and
budgets the request on the model ``X-Tinfoil-Model`` names (which the enclave
refuses to serve under any other model), replaces the credential with the
deployment's Tinfoil key, and settles on the usage Tinfoil reports in plaintext.

Point a Tinfoil client here: ``api_base`` is ``<otari>/api/v1/tinfoil/`` and
``attestation_bundle_url`` is ``<otari>/api/v1/tinfoil``, or Tinfoil's own
``https://atc.tinfoil.sh``, since a bundle is verified wherever it comes from.

Before sending, the relay verifies that the enclave it connected to is one
Tinfoil attested, and each usage row records that attestation.

Nothing that reads content runs here: no guardrails, no gateway-run tools, no
content traces, no fallback to another provider. Tinfoil's own web search runs
inside its enclave and is billed from the same usage report. Because that holds
only for a sealed request, a request without an EHBP key is refused, and an
answer that comes back unsealed is never relayed.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Annotated

import anyio
from any_llm import LLMProvider
from any_llm.exceptions import AnyLLMError, MissingApiKeyError
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from gateway.api.deps import (
    OrganizationServiceDep,
    PortSessionDep,
    UsageRowBuilderDep,
    billing_port_on,
    get_config,
    get_log_writer,
    model_provider_port_on,
    verify_api_key_or_master_key_for_upload,
)
from gateway.api.key_scopes import key_scope
from gateway.api.routes._helpers import bounded_body, country_gate_for, country_not_supported, missing_credential_error
from gateway.api.routes._passthrough import resolve_passthrough_user_id
from gateway.api.routes._pipeline import (
    _ORGANIZATION_SLOT_LEASE_SEC,
    _ORGANIZATION_SLOT_RULE,
    _ORGANIZATION_SLOT_WAIT_SEC,
    HOSTED_CREDENTIAL_UNUSABLE_DETAIL,
    _discard_failed_funding_check,
    _elapsed_ms,
    _session_trace_id,
    log_gateway_rejection,
)
from gateway.api.routes._policy_model_access import model_access_check, policy_only_error
from gateway.api.trace_capture import begin_request_trace, mark_answer_delivered
from gateway.core.config import REQUEST_ID_HEADER, GatewayConfig
from gateway.core.database import release_session
from gateway.core.error_codes import (
    INSUFFICIENT_FUNDS,
    MODEL_NOT_ALLOWED,
    PRICING_REQUIRED,
    PRIVATE_INFERENCE_NOT_ALLOWED,
    PROVIDER_CREDENTIAL_REJECTED,
    error_headers,
)
from gateway.core.error_details import ProviderDetail
from gateway.core.retry_after import bounded_retry_after
from gateway.inflight import track_request
from gateway.log_config import logger
from gateway.models.api_keys import APIKey
from gateway.models.usage import UsageLog
from gateway.ports.billing_port import FUNDS_CHECK_UNAVAILABLE_DETAIL, InsufficientFundsError
from gateway.ports.model_provider_port import HostedAccessDeniedError
from gateway.rate_limit import check_rate_limit, open_rate_limit_grant, rate_limit_headers
from gateway.services.budgets import (
    BudgetScopeRequest,
    estimate_cost,
    reconcile_reservation,
    refund_reservation,
    reserve_budget,
)
from gateway.services.inference import (
    DeploymentCharge,
    TinfoilSettlement,
    admit_deployment_paid,
    billed_model,
    describe_port_error,
    organization_slot_key,
)
from gateway.services.log_writer import LogWriter
from gateway.services.model_access import (
    is_model_allowed,
    model_not_allowed_detail,
    organization_key_refusal,
    resolve_request_allowlist,
)
from gateway.services.pricing_service import (
    no_pricing_error_detail,
    resolve_model_pricing,
)
from gateway.services.provider_kwargs import MissingCredential, require_declared_credential, resolve_provider_selector
from gateway.services.providers import (
    CountryNotServedError,
    EnclaveOrigin,
    RelayedResponse,
    TinfoilAnswerLostError,
    TinfoilAttestationQuestionError,
    TinfoilEnclaveUnverifiedError,
    TinfoilRelay,
    TinfoilRelayError,
    ensure_provider_country,
    serve_on_hosted_provider,
)
from gateway.services.traces import RequestClient, RequestTrace, is_subagent, resolve_session
from gateway.services.workspace_scope import organization_for_workspace_id, resolve_workspace_id
from gateway.types.key_scope import KeyScope

router = APIRouter(prefix="/tinfoil", tags=["tinfoil"])

USAGE_ENDPOINT_PREFIX = "/v1/tinfoil/"

# The Tinfoil API paths a client may reach through this route.
RELAYED_PATHS = frozenset({"chat/completions", "responses", "embeddings"})

MODEL_HEADER = "X-Tinfoil-Model"
MAX_OUTPUT_TOKENS_HEADER = "X-Tinfoil-Max-Output-Tokens"
COMPLETION_COUNT_HEADER = "X-Tinfoil-Completion-Count"
REQUEST_USAGE_HEADER = "X-Tinfoil-Request-Usage-Metrics"

# An EHBP request's encapsulated key: an X25519 public key, 32 bytes as lowercase hex.
_ENCAPSULATED_KEY = re.compile(r"[0-9a-f]{64}")
ENCAPSULATED_KEY_HEADER = "Ehbp-Encapsulated-Key"
# EHBP's own unsealed answer when the client encrypted to a key the enclave no longer holds.
_KEY_CONFIG_PROBLEM_TYPE = "urn:ietf:params:ehbp:error:key-config"
_MAX_PROBLEM_BYTES = 16 * 1024
# How much the relay still reads of an answer its client stopped reading, for a usage report about to arrive.
_TRAILER_GRACE_BYTES = 1024 * 1024
MAX_ATTESTATION_REQUEST_BYTES = 4096

# Headers passed through as the client sent them. ``X-Tinfoil-Enclave-Url`` is
# not among them: it chooses where the relay dials and is not sent on.
_FORWARDED_REQUEST_HEADERS = ("content-type", "accept", "ehbp-encapsulated-key", MODEL_HEADER.lower())
_RETURNED_RESPONSE_HEADERS = ("content-type", "ehbp-response-nonce", "cache-control")

_MISSING_MODEL_DETAIL = f"A Tinfoil request must name its model in the {MODEL_HEADER} header"
_BAD_ENCLAVE_DETAIL = (
    f"{EnclaveOrigin.HEADER} must name one of Tinfoil's inference routers, such as https://inference.tinfoil.sh"
)
_UNSEALED_DETAIL = (
    "A Tinfoil request through Otari must be encrypted to the enclave (EHBP). "
    "Send it with any-llm's tinfoil provider or one of Tinfoil's SDKs."
)
_UNSEALED_ANSWER_DETAIL = "Tinfoil answered without encrypting to the client, so nothing was relayed"
_REFUSED_DETAIL = "Tinfoil refused the request"
_RATE_LIMITED_DETAIL = "Tinfoil is rate limiting requests; retry with backoff"
_UNREACHABLE_DETAIL = "Could not reach the Tinfoil enclave"
_UNVERIFIED_DETAIL = "Could not verify the Tinfoil enclave's attestation, so nothing was sent to it"
_ANSWER_LOST_DETAIL = "Tinfoil received the request, and its answer never arrived; it was charged its reservation"
_ATTESTATION_UNAVAILABLE_DETAIL = "Could not fetch the Tinfoil attestation bundle"


_RELAY = TinfoilRelay()


def _relay(config: Annotated[GatewayConfig, Depends(get_config)]) -> TinfoilRelay:
    """The one relay every request shares, so its TLS context and attestation cache are built once."""
    _RELAY.configure(
        connect_timeout=config.tinfoil_connect_timeout_seconds, read_timeout=config.tinfoil_read_timeout_seconds
    )
    return _RELAY


@router.get("/attestation")
async def tinfoil_attestation(raw_request: Request, relay: Annotated[TinfoilRelay, Depends(_relay)]) -> Response:
    """Relay Tinfoil's attestation bundle to a client, which verifies it against AMD's root and Sigstore.

    Unauthenticated, as Tinfoil's SDKs fetch it without a credential, and it is
    public: the only upstream it reaches is Tinfoil's bundle service.
    """
    return await _attestation(raw_request, relay)


@router.post("/attestation")
async def tinfoil_enclave_attestation(
    raw_request: Request, relay: Annotated[TinfoilRelay, Depends(_relay)]
) -> Response:
    """Relay the attestation bundle of the enclave or repository a client names, as the GET does for the default."""
    return await _attestation(raw_request, relay)


async def _attestation(raw_request: Request, relay: TinfoilRelay) -> Response:
    body = await bounded_body(raw_request, MAX_ATTESTATION_REQUEST_BYTES, "Attestation request too large").body()
    try:
        status_code, content_type, content = await relay.attestation(body or None)
    except TinfoilAttestationQuestionError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except TinfoilRelayError as exc:
        logger.warning("Tinfoil attestation relay failed: %s", exc)
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=_ATTESTATION_UNAVAILABLE_DETAIL) from exc
    if status_code != status.HTTP_200_OK:
        logger.warning("Tinfoil's attestation service answered %s", status_code)
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=_ATTESTATION_UNAVAILABLE_DETAIL)
    # Always JSON, and sandboxed: the body is the attestation service's, served from this origin.
    return Response(content=content, media_type="application/json", headers={"Content-Security-Policy": "sandbox"})


@router.post("/{path:path}", openapi_extra=key_scope(KeyScope.INFERENCE_RUN))
async def tinfoil_relay(
    path: str,
    raw_request: Request,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key_for_upload)],
    db: PortSessionDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
    log_writer: Annotated[LogWriter, Depends(get_log_writer)],
    relay: Annotated[TinfoilRelay, Depends(_relay)],
    new_row: UsageRowBuilderDep,
    organizations: OrganizationServiceDep,
) -> Response:
    """Relay one encrypted request to a Tinfoil enclave and stream its encrypted answer back."""
    if path not in RELAYED_PATHS:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not Found")
    endpoint = f"{USAGE_ENDPOINT_PREFIX}{path}"
    started_at = time.monotonic()
    request_id = str(uuid.uuid4())

    if not _ENCAPSULATED_KEY.fullmatch(raw_request.headers.get(ENCAPSULATED_KEY_HEADER) or ""):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=_UNSEALED_DETAIL)
    model = (raw_request.headers.get(MODEL_HEADER) or "").strip()
    if not model:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=_MISSING_MODEL_DETAIL)
    origin = EnclaveOrigin.parse(raw_request.headers.get(EnclaveOrigin.HEADER))
    if origin is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=_BAD_ENCLAVE_DETAIL)
    max_output_tokens = _max_output_tokens(
        raw_request.headers.get(MAX_OUTPUT_TOKENS_HEADER), config.tinfoil_max_output_tokens
    )
    # The auth dependency released its connection, so a slow upload pins none while this reads.
    body = await bounded_body(raw_request, config.tinfoil_max_request_bytes, "Request body too large").body()

    api_key, _ = auth_result
    api_key_id = api_key.id if api_key else None
    budget_exempt = api_key is not None and api_key.exclude_from_budget
    workspace_id = await resolve_workspace_id(db, api_key)
    organization_id = await organization_for_workspace_id(db, workspace_id)
    user_id = resolve_passthrough_user_id(auth_result, None, reject_mismatch=config.reject_user_mismatch)
    # The session a client names travels in plaintext headers, beside the model, so a sealed
    # request groups with the rest of its session as any other request does.
    session = resolve_session(raw_request.headers, session_label=None, tags=None)
    source_label = _session_trace_id(session, workspace_id, user_id, api_key_id)
    rate_limit_info = await check_rate_limit(raw_request, user_id)
    country_gate = await country_gate_for(config, raw_request, db, organization_id, api_key=api_key)

    selector = f"{LLMProvider.TINFOIL.value}:{model}"

    async def refuse(
        detail: str, status_code: int, *, provider: str | None, headers: dict[str, str] | None = None
    ) -> HTTPException:
        await log_gateway_rejection(
            db=db,
            log_writer=log_writer,
            api_key_id=api_key_id,
            user_id=user_id,
            model=model,
            requested_model=selector,
            provider=provider,
            endpoint=endpoint,
            detail=detail,
            status_code=status_code,
            started_at=started_at,
            request_id=request_id,
            source_label=source_label,
        )
        return HTTPException(status_code=status_code, detail=detail, headers=headers)

    async def refuse_country(exc: CountryNotServedError) -> HTTPException:
        refused = country_not_supported(exc.gate, selector)
        return await refuse(
            str(refused.detail),
            refused.status_code,
            provider=resolved.instance,
            headers=dict(refused.headers) if refused.headers else None,
        )

    try:
        resolved = resolve_provider_selector(config, selector, user_id, workspace_id=workspace_id, tinfoil_relay=True)
    except (ValueError, AnyLLMError) as exc:
        raise await refuse(f"Unknown Tinfoil model '{model}'", status.HTTP_400_BAD_REQUEST, provider=None) from exc
    if resolved.provider != LLMProvider.TINFOIL or resolved.model != model:
        raise await refuse(f"'{selector}' does not name a Tinfoil model", status.HTTP_400_BAD_REQUEST, provider=None)
    label = f"{resolved.instance}:{resolved.model}"

    # The one gate an organization holds over private inference itself: its mandated guardrails cannot
    # run on a request Otari cannot read. A workspace with no organization fails closed.
    private_refusal = (
        await organizations.private_inference_refusal(organization_id=organization_id, workspace_id=workspace_id)
        if organization_id is not None
        else "This request belongs to no organization"
    )
    if private_refusal is not None:
        raise await refuse(
            private_refusal,
            status.HTTP_403_FORBIDDEN,
            provider=resolved.instance,
            headers=error_headers(PRIVATE_INFERENCE_NOT_ALLOWED),
        )

    allowlist = await resolve_request_allowlist(db, api_key)
    if allowlist is not None and not is_model_allowed(allowlist, label):
        raise await refuse(
            model_not_allowed_detail(selector),
            status.HTTP_403_FORBIDDEN,
            provider=resolved.instance,
            headers=error_headers(MODEL_NOT_ALLOWED),
        )
    allows_model = await model_access_check(db, config, workspace_id, user_id, selector, allow_policy=False)
    if not allows_model(label):
        denied = policy_only_error()
        raise await refuse(
            str(denied.detail), denied.status_code, provider=resolved.instance, headers=dict(denied.headers or {})
        )
    refusal = organization_key_refusal(
        config,
        workspace_id,
        resolved.instance,
        resolved.provider.value,
        resolved.model,
        selector=selector,
        through_alias=False,
    )
    if refusal is not None:
        raise await refuse(
            refusal.detail, refusal.status_code, provider=resolved.instance, headers=error_headers(refusal.code)
        )
    try:
        ensure_provider_country(config, country_gate, resolved.instance)
    except CountryNotServedError as exc:
        raise await refuse_country(exc) from exc
    # Where nothing declared serves Tinfoil, the deployment's own hosted provider may, paid for by the
    # organization's funds rather than a key it brought.
    try:
        hosted = await serve_on_hosted_provider(
            config,
            model_provider_port_on(raw_request, db),
            resolved,
            organization_id=organization_id,
            workspace_id=workspace_id,
            country_gate=country_gate,
            tinfoil_relay=True,
        )
    except HostedAccessDeniedError as exc:
        raise await refuse(
            model_not_allowed_detail(selector),
            status.HTTP_403_FORBIDDEN,
            provider=resolved.instance,
            headers=error_headers(MODEL_NOT_ALLOWED),
        ) from exc
    except CountryNotServedError as exc:
        raise await refuse_country(exc) from exc
    except Exception as exc:
        logger.error("ModelProviderPort failed to resolve a credential for %s: %s", label, describe_port_error(exc))
        raise await refuse(
            HOSTED_CREDENTIAL_UNUSABLE_DETAIL, status.HTTP_502_BAD_GATEWAY, provider=resolved.instance
        ) from exc
    deployment_paid = hosted is not None
    if hosted is not None:
        if hosted.provider != LLMProvider.TINFOIL:
            logger.error("The hosted provider serving %s is %s, not Tinfoil", label, hosted.provider.value)
            raise await refuse(
                HOSTED_CREDENTIAL_UNUSABLE_DETAIL, status.HTTP_502_BAD_GATEWAY, provider=resolved.instance
            )
        resolved = hosted
        label = f"{resolved.instance}:{resolved.model}"
        if not allows_model(label):
            denied = policy_only_error()
            raise await refuse(
                str(denied.detail), denied.status_code, provider=resolved.instance, headers=dict(denied.headers or {})
            )
    else:
        try:
            require_declared_credential(config, resolved.instance, resolved.provider, resolved.kwargs)
        except MissingApiKeyError as exc:
            raise missing_credential_error(MissingCredential.from_error(exc)) from exc
    tinfoil_key = resolved.kwargs.get("api_key")
    if not isinstance(tinfoil_key, str) or not tinfoil_key:
        raise missing_credential_error(MissingCredential(provider=LLMProvider.TINFOIL.value, env_var=None))

    # A deployment-paid request settles at the deployment's rate, which no organization override reaches.
    found_pricing = await resolve_model_pricing(
        db, resolved.instance, resolved.model, organization_id=organization_id, deployment_paid=deployment_paid
    )
    pricing = found_pricing.pricing if found_pricing is not None else None
    # Unlike other routes, an unpriced model is refused whatever require_pricing says: the
    # body is sealed, so the hold is the only bound on what a request may spend, and an
    # unpriced hold is zero. A budget-exempt key is spared only on the deployment's own key:
    # its exemption covers the organization's budgets, not what the deployment pays for.
    if pricing is None and (deployment_paid or not budget_exempt):
        raise await refuse(
            no_pricing_error_detail(label),
            status.HTTP_402_PAYMENT_REQUIRED,
            provider=resolved.instance,
            headers=error_headers(PRICING_REQUIRED),
        )

    # A token covers at least one byte of the text it encodes, and the encrypted body is longer than
    # the text, so its length in bytes bounds the prompt in tokens. ``estimate_cost`` reads characters
    # as quarter tokens, hence the four. Embeddings produce no output, and the enclave ignores the
    # output cap there, so holding one would reserve tokens the request can never spend.
    held_output_tokens = 0 if path == "embeddings" else max_output_tokens
    held_tokens = len(body) + held_output_tokens
    estimate = estimate_cost(
        pricing,
        prompt_chars=len(body) * 4,
        max_output_tokens=held_output_tokens,
        default_output_tokens=held_output_tokens,
    )
    # The answer must end before the sweeper may reclaim its hold, whatever the hold's lifetime,
    # so the clock starts with the hold.
    ttl = config.budget_reservation_ttl_sec
    deadline = time.monotonic() + ttl - min(30.0, ttl / 4)
    try:
        reservation = await reserve_budget(
            db,
            user_id,
            estimate,
            model=selector,
            estimated_tokens=held_tokens,
            strategy=config.budget_strategy,
            counts_toward_budget=not budget_exempt,
            scope=BudgetScopeRequest(api_key=api_key, provider_instance=resolved.instance, workspace_id=workspace_id),
            organization_id=organization_id,
            reservation_ttl_sec=config.budget_reservation_ttl_sec,
            reserved_output_tokens=held_output_tokens,
        )
    except HTTPException as exc:
        if exc.status_code != status.HTTP_404_NOT_FOUND:
            await refuse(str(exc.detail), exc.status_code, provider=resolved.instance)
        raise

    deployment_charge: DeploymentCharge | None = None
    if deployment_paid:
        try:
            deployment_charge = await admit_deployment_paid(
                billing_port_on(raw_request, db),
                deployment_paid=True,
                organization_id=organization_id,
                billed=billed_model(resolved.provider, resolved.model),
                api_key_id=api_key_id,
                user_id=user_id,
                request_id=request_id,
            )
        except InsufficientFundsError as exc:
            await refund_reservation(db, reservation)
            raise await refuse(
                exc.public_message,
                status.HTTP_402_PAYMENT_REQUIRED,
                provider=resolved.instance,
                headers=error_headers(INSUFFICIENT_FUNDS, billing_url=exc.action_url),
            ) from exc
        except Exception as exc:
            logger.error(
                "BillingPort failed to admit a deployment-paid request: organization=%s: %s",
                organization_id,
                describe_port_error(exc),
            )
            await _discard_failed_funding_check(db)
            await refund_reservation(db, reservation)
            raise await refuse(
                FUNDS_CHECK_UNAVAILABLE_DETAIL, status.HTTP_503_SERVICE_UNAVAILABLE, provider=resolved.instance
            ) from exc
        except BaseException:
            # Cancelled while checking funds: nothing was sent, so the hold goes back now rather than
            # waiting for the sweeper.
            with anyio.CancelScope(shield=True):
                await refund_reservation(db, reservation)
            raise

    async def reconcile(cost: Decimal, tokens: int) -> None:
        await reconcile_reservation(db, reservation, cost, actual_tokens=tokens)

    async def refund() -> None:
        await refund_reservation(db, reservation)

    settlement = TinfoilSettlement(
        deployment_charge,
        reconcile=reconcile,
        refund=refund,
        savepoint=db.begin_nested,
        discard=functools.partial(_discard_failed_funding_check, db),
        label=label,
        hold=estimate,
        hold_tokens=held_tokens,
        log_writer=log_writer,
    )

    def usage_row(row_status: str, **outcome: object) -> UsageLog:
        return new_row(
            workspace_id=workspace_id,
            api_key_id=api_key_id,
            user_id=user_id,
            model=resolved.model,
            requested_model=selector,
            provider=resolved.instance,
            endpoint=endpoint,
            status=row_status,
            latency_ms=_elapsed_ms(started_at) or 0,
            counts_toward_budget=not budget_exempt,
            request_group_id=request_id,
            deployment_paid=deployment_paid,
            source_label=source_label,
            **outcome,
        )

    # The commit also lands any credit the admission granted, so a request whose admission did
    # not commit is not served on it.
    try:
        committed = await release_session(db)
    except BaseException:
        with anyio.CancelScope(shield=True):
            await settlement.refund()
        raise
    if not committed and deployment_charge is not None:
        logger.error("Could not commit a deployment-paid admission: organization=%s", organization_id)
        await settlement.refund()
        raise await refuse(
            FUNDS_CHECK_UNAVAILABLE_DETAIL, status.HTTP_503_SERVICE_UNAVAILABLE, provider=resolved.instance
        )
    # Funds are checked, not held, so the organization's concurrency limit is what bounds how far
    # its requests in flight can overdraw them, as on the completion pipeline.
    grant = open_rate_limit_grant(raw_request)
    if deployment_charge is not None and deployment_charge.concurrency_limit is not None and grant is not None:
        try:
            await grant.hold_slot(
                organization_slot_key(deployment_charge.organization_id),
                deployment_charge.concurrency_limit,
                wait_sec=_ORGANIZATION_SLOT_WAIT_SEC,
                lease_sec=_ORGANIZATION_SLOT_LEASE_SEC,
                rule=_ORGANIZATION_SLOT_RULE,
            )
        except HTTPException as exc:
            await settlement.refund()
            raise await refuse(
                str(exc.detail),
                exc.status_code,
                provider=resolved.instance,
                headers=dict(exc.headers) if exc.headers else None,
            ) from exc
        except BaseException:
            with anyio.CancelScope(shield=True):
                await settlement.refund()
            raise
    track_request(
        raw_request,
        endpoint=endpoint,
        model=resolved.model,
        provider=resolved.instance,
        user_id=user_id,
        api_key_id=api_key_id,
    )
    if config.trace_capture_enabled:
        # Its spans come from the usage rows, and it never holds content: the relay has none to give it.
        sender = RequestClient.of(raw_request.headers)
        begin_request_trace(
            raw_request,
            RequestTrace(
                session=session,
                harness=sender.harness,
                client_language=sender.language,
                client_version=sender.version,
                subagent=is_subagent(raw_request.headers),
                request_id=request_id,
                workspace_id=workspace_id,
                user_id=user_id,
                api_key_id=api_key_id,
                endpoint=endpoint,
                started_at=datetime.now(UTC) - timedelta(seconds=time.monotonic() - started_at),
                max_spans=config.trace_max_spans_per_request,
            ),
        )

    forwarded = [
        (name, raw_request.headers[name]) for name in _FORWARDED_REQUEST_HEADERS if name in raw_request.headers
    ]
    forwarded += [
        ("Authorization", f"Bearer {tinfoil_key}"),
        (REQUEST_USAGE_HEADER, "true"),
        (MAX_OUTPUT_TOKENS_HEADER, str(max_output_tokens)),
        (COMPLETION_COUNT_HEADER, "1"),
    ]
    try:
        upstream = await relay.send(origin, path, forwarded, body, deadline=deadline)
    except TinfoilAnswerLostError as exc:
        # The enclave has the request and may have served it, at the deployment's cost: charged, not refunded.
        logger.warning("Tinfoil received a request for %s and its answer never arrived: %s", label, exc)
        with anyio.CancelScope(shield=True):
            await settlement.charge_hold()
            await settlement.record(
                usage_row(
                    "error",
                    cost=estimate,
                    error_message=_ANSWER_LOST_DETAIL,
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                )
            )
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=_ANSWER_LOST_DETAIL) from exc
    except TinfoilEnclaveUnverifiedError as exc:
        logger.error("Refused to relay to an unverified Tinfoil enclave for %s: %s", label, exc)
        await settlement.refund()
        await settlement.record(
            usage_row("error", error_message=_UNVERIFIED_DETAIL, status_code=status.HTTP_502_BAD_GATEWAY)
        )
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=_UNVERIFIED_DETAIL) from exc
    except TinfoilRelayError as exc:
        logger.warning("Tinfoil relay failed for %s: %s", label, exc)
        await settlement.refund()
        await settlement.record(
            usage_row("error", error_message=_UNREACHABLE_DETAIL, status_code=status.HTTP_502_BAD_GATEWAY)
        )
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=_UNREACHABLE_DETAIL) from exc
    except BaseException as exc:
        # Anything else, cancellation included, must not strand the hold until the sweeper finds it;
        # once the enclave has the request it is charged, as a lost answer is.
        with anyio.CancelScope(shield=True):
            if getattr(exc, "tinfoil_delivered", False):
                await settlement.charge_hold()
            else:
                await settlement.refund()
        raise

    # The attestation says the enclave received an encrypted request, which only an encrypted answer proves.
    sealed = upstream.sealed
    attested_row = functools.partial(usage_row, enclave_attestation=upstream.enclave.record() if sealed else None)

    async def settle() -> None:
        await settlement.settle(upstream, usage_row=attested_row, pricing_found=found_pricing)

    if not sealed and _may_be_key_rotation(upstream):
        # EHBP's key-rotation answer is unsealed by design and the client needs it to attest again,
        # but only that answer is relayed: any other unsealed problem may name the deployment's account.
        try:
            problem = await _read_small(upstream, _MAX_PROBLEM_BYTES)
        finally:
            with anyio.CancelScope(shield=True):
                await upstream.aclose()
                await settle()
        if problem is not None and _names_key_config(problem):
            # The client attests again next; a bundle cached from before the rotation would fail it.
            relay.forget_attestations()
            return Response(
                content=problem,
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                media_type="application/problem+json",
                headers={REQUEST_ID_HEADER: request_id},
            )
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=_REFUSED_DETAIL)

    unsealed = _unsealed_answer(upstream)
    if unsealed is not None:
        # Never relayed: an unsealed body is plaintext the client did not encrypt, or an error
        # naming the deployment's own Tinfoil account.
        with anyio.CancelScope(shield=True):
            await upstream.aclose()
            await settle()
        raise unsealed

    pump = _UpstreamPump(upstream, label)
    finished = False

    async def finish() -> None:
        nonlocal finished
        if finished:
            return
        finished = True
        delivered = await _finish(
            upstream, pump, deadline=deadline, grace=config.tinfoil_usage_grace_seconds, settle=settle, label=label
        )
        if delivered:
            mark_answer_delivered(raw_request)

    headers = {name: value for name, value in upstream.headers if name in _RETURNED_RESPONSE_HEADERS}
    headers.update(rate_limit_headers(rate_limit_info) if rate_limit_info else {})
    headers[REQUEST_ID_HEADER] = request_id
    return RelayedStreamingResponse(
        pump.chunks(), finish=finish, deadline=deadline, status_code=upstream.status_code, headers=headers
    )


class RelayedStreamingResponse(StreamingResponse):
    """The enclave's answer streamed to the client, its settlement tied to the response rather than the body.

    Starlette cancels a streamed body when the client disconnects, which can be
    before the body has started and so before any cleanup inside it could run,
    and a client that stops reading leaves the body suspended for as long as it
    likes. So the response runs until ``deadline`` at most, which ends before the
    budget hold may be reclaimed, and ``finish`` runs once, shielded, however
    the response ends.
    """

    def __init__(
        self,
        content: AsyncIterator[bytes],
        *,
        finish: Callable[[], Awaitable[None]],
        deadline: float,
        status_code: int,
        headers: dict[str, str],
    ) -> None:
        super().__init__(content, status_code=status_code, headers=headers)
        self._finish = finish
        self._deadline = deadline

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            with anyio.move_on_after(self._deadline - time.monotonic()) as scope_limit:
                await super().__call__(scope, receive, send)
            if scope_limit.cancelled_caught:
                logger.warning("A Tinfoil response outlasted its deadline; it was cut off and charged its hold")
        finally:
            with anyio.CancelScope(shield=True):
                await self._finish()


def _max_output_tokens(requested: str | None, cap: int) -> int:
    """The output cap sent to the enclave: the caller's, when it asks for less than ``cap``."""
    if requested is None:
        return cap
    try:
        asked = int(requested)
    except ValueError:
        asked = 0
    if asked <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{MAX_OUTPUT_TOKENS_HEADER} must be a positive integer",
        )
    return min(asked, cap)


def _may_be_key_rotation(upstream: RelayedResponse) -> bool:
    content_type = (upstream.header("content-type") or "").split(";")[0].strip().lower()
    return upstream.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT and content_type == "application/problem+json"


def _names_key_config(problem: bytes) -> bool:
    try:
        parsed = json.loads(problem)
    except ValueError:
        return False
    return isinstance(parsed, dict) and parsed.get("type") == _KEY_CONFIG_PROBLEM_TYPE


async def _read_small(upstream: RelayedResponse, limit: int) -> bytes | None:
    """The whole body of a short answer, or ``None`` when it is longer than ``limit`` or breaks off."""
    content = bytearray()
    try:
        async for chunk in upstream.body:
            content += chunk
            if len(content) > limit:
                return None
    except TinfoilRelayError:
        return None
    return bytes(content) if upstream.complete else None


async def _finish(
    upstream: RelayedResponse,
    pump: "_UpstreamPump",
    *,
    deadline: float,
    grace: float,
    settle: Callable[[], Awaitable[None]],
    label: str,
) -> bool:
    """End a relayed answer however its response ended: wait briefly for usage still on its way, close, settle.

    Returns whether the client received the whole answer: the enclave finished it, and every chunk of it
    reached the client before the client hung up, if it did.
    """
    if not upstream.complete:
        await pump.drain(min(grace, deadline - time.monotonic()))
    delivered = upstream.complete and pump.delivered_everything
    await pump.stop()
    try:
        await upstream.aclose()
    except Exception as exc:
        logger.warning("Could not close the Tinfoil connection for %s: %s", label, type(exc).__name__)
    await settle()
    return delivered


class _UpstreamPump:
    """Reads the enclave's answer in a task of its own, and hands it to the response through a short queue.

    A client that hangs up has its response cancelled, and a cancellation that
    lands in a read of the enclave closes the connection, taking with it the usage
    report that follows the last chunk as a trailer. So the response only takes
    from the queue, and the reading goes on in this task, which ``drain`` keeps
    reading for a bounded grace so the report can still arrive.
    """

    _QUEUED_CHUNKS = 16

    def __init__(self, upstream: RelayedResponse, label: str) -> None:
        self._upstream = upstream
        self._label = label
        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=self._QUEUED_CHUNKS)
        self._task: asyncio.Task[None] | None = None
        self._discard = False
        self._discarded = 0
        self._undelivered = 0
        self._queued = 0

    def _start(self) -> asyncio.Task[None]:
        if self._task is None:
            self._task = asyncio.ensure_future(self._read())
        return self._task

    async def _read(self) -> None:
        try:
            async for chunk in self._upstream.body:
                if not self._discard:
                    await self._queue.put(chunk)
                    self._queued += 1
                    continue
                self._discarded += len(chunk)
                if self._discarded > _TRAILER_GRACE_BYTES:
                    return
        except Exception as exc:
            logger.warning("Tinfoil relay for %s ended early: %s", self._label, exc)
        # Queued behind the answer's last chunks, however full the queue is, so the response ends after them.
        # Not once the response has stopped reading, which ``drain`` and ``stop`` say first, and not when
        # this task is cancelled, which skips this line.
        if not self._discard:
            await self._queue.put(None)

    async def chunks(self) -> AsyncIterator[bytes]:
        """The answer's chunks, in order, until it ends."""
        self._start()
        while (chunk := await self._queue.get()) is not None:
            yield chunk
            # Counted delivered only once the response asks for the next one, so after it was sent.
            self._queued -= 1

    async def drain(self, timeout: float) -> None:
        """Read on for at most ``timeout`` with nobody taking the chunks, so a usage trailer can arrive."""
        if timeout <= 0:
            return
        self._discard = True
        task = self._start()
        self._undelivered += self._queued
        self._queued = 0
        while not self._queue.empty():
            self._queue.get_nowait()
        # Whatever ends the reading, the answer settles on what it got.
        with contextlib.suppress(TimeoutError, asyncio.CancelledError, Exception):
            await asyncio.wait_for(asyncio.shield(task), timeout)

    @property
    def delivered_everything(self) -> bool:
        """Whether every chunk read from the enclave was taken by the response, none left queued or discarded."""
        return self._undelivered == 0 and self._discarded == 0 and self._queued == 0

    async def stop(self) -> None:
        """Stop reading, and wait until the reading task has let go of the connection."""
        if self._task is None or self._task.done():
            return
        self._discard = True
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await self._task


def _unsealed_answer(upstream: RelayedResponse) -> HTTPException | None:
    """The refusal to answer with in place of an answer Tinfoil did not seal, or ``None`` for a sealed one."""
    if upstream.sealed:
        return None
    if upstream.status_code < status.HTTP_400_BAD_REQUEST:
        return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=_UNSEALED_ANSWER_DETAIL)
    if upstream.status_code in (status.HTTP_401_UNAUTHORIZED, status.HTTP_403_FORBIDDEN):
        return HTTPException(
            status_code=status.HTTP_424_FAILED_DEPENDENCY,
            detail=ProviderDetail.CREDENTIALS,
            headers=error_headers(PROVIDER_CREDENTIAL_REJECTED),
        )
    if upstream.status_code == status.HTTP_429_TOO_MANY_REQUESTS:
        retry_after = bounded_retry_after(upstream.header("retry-after"))
        return HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=_RATE_LIMITED_DETAIL,
            headers={"Retry-After": retry_after} if retry_after is not None else None,
        )
    return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=_REFUSED_DETAIL)
