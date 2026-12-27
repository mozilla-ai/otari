from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Awaitable, Callable, Coroutine, Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Literal

from fastapi import HTTPException, Request, Response, status
from fastapi.routing import APIRoute
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col
from starlette.types import Message

from gateway.api.deps import account_country_port_on, get_config
from gateway.api.request_id import set_request_id
from gateway.core.config import (
    CONVERSATION_HEADER,
    COST_USD_HEADER,
    END_USER_BUDGET_HEADER,
    PRICING_SOURCE_HEADER,
    ROUTER_HEADER,
)
from gateway.core.database import DATA_ERRORS, DATABASE_IO_ERRORS, describe_database_error
from gateway.core.error_codes import error_headers
from gateway.log_config import logger
from gateway.models.api_keys import APIKey
from gateway.models.tenancy import User as TenancyUser
from gateway.models.tenancy import Workspace
from gateway.ports.account_country_port import AccountCountryUnavailableError
from gateway.ports.telemetry_storage_port import TelemetryStoragePort
from gateway.services.api_keys import USER_MISMATCH_DETAIL
from gateway.services.inference import is_retry_futile, request_country_gate
from gateway.services.routing import RoutingSignal
from gateway.services.tenancy import OrganizationService, providers_closed_for_ip_consent
from gateway.services.tools import DirectCaller
from gateway.services.traces import TraceService, TraceWriter
from gateway.services.workspace_scope import (
    organization_default_workspace_id,
    organization_for_workspace_id,
    resolve_workspace_id,
)

if TYPE_CHECKING:
    from decimal import Decimal

    from gateway.core.config import GatewayConfig
    from gateway.models.api_keys import APIKey
    from gateway.ports.billing_port import BillingPort
    from gateway.services.provider_kwargs import MissingCredential
    from gateway.services.providers import CountryGate, CountryNotServedError
    from gateway.services.tools import DirectToolOutcome


GUARDRAILS_RESULT_HEADER = "Otari-Guardrails"
"""Response header carrying a compact JSON summary of guardrail verdicts when a
``monitor``-mode (or otherwise non-blocking) check ran."""

USER_MISMATCH_END_USER_DETAIL = f"{USER_MISMATCH_DETAIL} To bill each end user separately, use a service key."
USER_MISMATCH_METADATA_DETAIL = (
    f"{USER_MISMATCH_END_USER_DETAIL} To tag a request with a free-form ID, put it in metadata instead."
)


_CACHE_WRITE_CONTAINERS = ("content", "system", "messages", "tools", "function")


def requested_cache_write_ttl(*values: Any) -> Literal["5m", "1h"] | None:
    found_cache_write = False

    def note(control: Mapping[str, Any]) -> bool:
        nonlocal found_cache_write
        found_cache_write = True
        return control.get("ttl") == "1h"

    def visit(value: Any, *, bare_control: bool) -> bool:
        if isinstance(value, list):
            return any(visit(item, bare_control=False) for item in value)
        if not isinstance(value, dict):
            return False
        # Messages passes a top-level cache_control object. Nested dicts are
        # cache controls only when they carry a cache_control field.
        if bare_control and value.get("type") == "ephemeral" and note(value):
            return True
        cache_control = value.get("cache_control")
        if isinstance(cache_control, dict) and cache_control.get("type") == "ephemeral" and note(cache_control):
            return True
        return any(visit(value[key], bare_control=False) for key in _CACHE_WRITE_CONTAINERS if key in value)

    if any(visit(value, bare_control=True) for value in values):
        return "1h"
    return "5m" if found_cache_write else None


DIRECT_TOOL_COST_HEADERS: dict[str, Any] = {
    COST_USD_HEADER: {
        "description": "What the call cost, as a six-decimal USD string; absent when it was not priced",
        "schema": {"type": "string"},
    },
    PRICING_SOURCE_HEADER: {
        "description": (
            "What priced it: organization, deployment or defaults (a rate), or reported (the provider's own "
            "charge); absent when it was not priced"
        ),
        "schema": {"type": "string"},
    },
}


def billed_input_chars(request: Any, fields: tuple[str, ...]) -> int:
    extras = getattr(request, "extra_fields", None)
    if not isinstance(extras, Mapping):
        # A body that accepts undeclared fields keeps them in one field named ``extra_fields``.
        extras = {}
    total = 0
    for name in fields:
        value = getattr(request, name, None)
        if value is None:
            value = extras.get(name)
        if value is not None:
            total += len(str(value))
    return total


def hold_releaser(billing: BillingPort, organization_id: uuid.UUID | None) -> Callable[[Decimal, str], Awaitable[None]]:

    async def release_hold(held: Decimal, hold_id: str) -> None:
        if organization_id is not None:
            await billing.release_hold(organization_id=organization_id, amount=held, hold_id=hold_id)

    return release_hold


def bounded_body(
    request: Request, max_bytes: int, too_large: str, interrupted: str = "The upload was interrupted."
) -> Request:
    """FastAPI parses ``File`` parameters before any dependency runs, so the body is bounded on the
    request itself.
    """
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > max_bytes:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, too_large)
    received = 0

    async def receive() -> Message:
        nonlocal received
        message = await request.receive()
        if message["type"] == "http.disconnect":
            raise HTTPException(status.HTTP_400_BAD_REQUEST, interrupted)
        received += len(message.get("body", b""))
        if received > max_bytes:
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, too_large)
        return message

    return Request(request.scope, receive)


class InferenceBodyLimitRoute(APIRoute):
    """A model-declared body is read by FastAPI before any dependency runs, so the bound goes on the
    request the parsing reads.
    """

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def handle_bounded_body(request: Request) -> Response:
            config = await get_config(request)
            return await handler(
                bounded_body(
                    request,
                    config.inference_max_request_bytes,
                    "Request body too large",
                    interrupted="The request body was interrupted.",
                )
            )

        return handle_bounded_body


def text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "\n".join(parts)
    return ""


_ROUTER_HEADER_OFF = frozenset({"off", "false", "0", "no", "none", "disabled"})
_ROUTER_HEADER_ON = frozenset({"on", "true", "1", "yes", "auto", "default"})


def routing_signal(
    raw_request: Request, *, prompt_cache_key: str | None = None, opening: str | None = None
) -> RoutingSignal:
    return RoutingSignal(
        conversation_id=_header_value(raw_request, CONVERSATION_HEADER),
        opted_out=routing_opted_out(raw_request),
        prompt_cache_key=prompt_cache_key or None,
        opening=opening,
    )


_INSTRUCTION_ROLES = frozenset({"system", "developer"})


def opening_digest(instructions: Any, items: Any) -> str | None:
    """Only text is read, so a cache breakpoint that moves between turns does not change the digest."""
    leading = text_from_content(instructions) if instructions is not None else None
    if isinstance(items, str):
        first = items
    elif isinstance(items, list):
        first = None
        for item in items:
            if not isinstance(item, dict):
                return None
            if item.get("role") in _INSTRUCTION_ROLES:
                if leading is None:
                    leading = text_from_content(item.get("content"))
                continue
            first = text_from_content(item.get("content"))
            break
    else:
        return None
    if not first or not first.strip():
        return None
    payload = json.dumps([leading or "", first], ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _header_value(raw_request: Request, header: str) -> str | None:
    """Blank counts as absent so a client that always sends an empty header gets the default
    behavior.
    """
    raw = raw_request.headers.get(header)
    if raw is None:
        return None
    return raw.strip() or None


def routing_opted_out(raw_request: Request) -> bool:
    """An unrecognized value is a 400, since ignoring it silently would leave a client believing it
    had opted out.
    """
    raw = raw_request.headers.get(ROUTER_HEADER)
    if raw is None:
        return False
    value = raw.strip().lower()
    if value in _ROUTER_HEADER_OFF:
        return True
    if value in _ROUTER_HEADER_ON:
        return False
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=f"Invalid {ROUTER_HEADER} header '{raw}': expected 'on' or 'off'.",
    )


async def resolve_managed_workspace_id(
    db: AsyncSession, organization_id: uuid.UUID, workspace_id: uuid.UUID | None
) -> uuid.UUID:
    """A named workspace is checked, not left to the foreign key, which would answer 500 for a value
    the caller can fix.
    """
    if workspace_id is None:
        resolved = await organization_default_workspace_id(db, organization_id)
        if resolved is None:
            # Refused rather than provisioned, as the key mint refuses it.
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This organization has no workspace to write into; create one first.",
            )
        return resolved
    named = (
        await db.execute(
            select(col(Workspace.id)).where(
                col(Workspace.id) == workspace_id,
                col(Workspace.organization_id) == organization_id,
            )
        )
    ).scalar_one_or_none()
    if named is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workspace '{workspace_id}' not found",
        )
    return named


@contextmanager
def retryable_on_database_outage(what: str) -> Iterator[None]:
    """An OTLP exporter retries a 503 and drops the batch on a 500; every row is keyed, so a retried
    batch stores each event once.
    """
    try:
        yield
    except DATA_ERRORS:
        raise
    except DATABASE_IO_ERRORS as exc:
        logger.warning("%s: database unavailable, asking the sender to retry: %s", what, describe_database_error(exc))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not store the batch right now. Retry it.",
            headers={"Retry-After": "2"},
        ) from exc


def database_error(operation: str, exc: BaseException) -> HTTPException:
    """Logs only the class, SQLSTATE and constraint, never the message or traceback, which carry
    statement values.
    """
    logger.error("%s failed: %s", operation, describe_database_error(exc))
    return HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Database error")


def missing_credential_error(missing: MissingCredential) -> HTTPException:
    return HTTPException(status_code=missing.status_code, detail=missing.detail, headers=error_headers(missing.code))


# The OpenAI and Anthropic SDKs read this header before their own retry rule, so ``false`` stops
# them retrying a 5xx.
SHOULD_RETRY_HEADER = "x-should-retry"


def with_retry_hint(exc: BaseException, status_code: int, headers: dict[str, str] | None) -> dict[str, str] | None:
    """Only a 5xx carries it: SDKs do not retry 4xx answers anyway."""
    if status_code < status.HTTP_500_INTERNAL_SERVER_ERROR or not is_retry_futile(exc):
        return headers
    return {**(headers or {}), SHOULD_RETRY_HEADER: "false"}


async def erase_user_records(
    request: Request, storage: TelemetryStoragePort, traces: TraceService, user_id: str
) -> None:
    # Erasure runs before the soft-delete commits, so a failed one leaves the user active and the
    # request retryable instead of a 404 on retry.
    try:
        await storage.purge_user(user_id=user_id)
    except Exception:
        logger.exception("Telemetry erasure failed for user %s; user was not deleted", user_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not erase this user's telemetry; the user was not deleted",
        ) from None
    # The trace writer stops writing the user's traces first, or it would write some after the
    # purge.
    trace_writer: TraceWriter | None = getattr(request.app.state, "trace_writer", None)
    if trace_writer is not None:
        await trace_writer.erase_user(user_id)
    try:
        await traces.purge_user(user_id)
    except Exception:
        logger.exception("Trace erasure failed for user %s; user was not deleted", user_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not erase this user's agent traces; the user was not deleted",
        ) from None


# Holds the country of the request a gateway-built ASGI scope acts for; no client can set a scope
# key.
RECORDED_COUNTRY_SCOPE_KEY = "otari.recorded_country"


async def country_gate_for(
    config: GatewayConfig,
    raw_request: Request,
    db: AsyncSession,
    organization_id: uuid.UUID | None,
    *,
    api_key: APIKey | None,
    session_user_id: str | None = None,
    accepted_work: bool = False,
) -> CountryGate:
    """A master key or a workspace outside every organization has no account and is gated on the
    request's country alone.
    ``accepted_work`` marks a call on work a provider already accepted, which IP consent does not hold.
    """
    client = raw_request.client
    client_host = client.host if client is not None else None
    session = session_user_id is not None
    recorded: dict[str, Any] = {
        "ip_consent_closes": await providers_closed_for_ip_consent(
            db, config, api_key=api_key, session_user_id=session_user_id, accepted_work=accepted_work
        )
    }
    if RECORDED_COUNTRY_SCOPE_KEY in raw_request.scope:
        recorded["recorded_country"] = (raw_request.scope[RECORDED_COUNTRY_SCOPE_KEY],)
    if organization_id is None or (api_key is None and not session):
        return request_country_gate(config, raw_request.headers, client_host, **recorded)
    port = account_country_port_on(raw_request, db)
    read: list[CountryGate] = []

    async def with_account() -> CountryGate:
        if read:
            return read[0]
        try:
            account_countries = await port.countries(organization_id=organization_id)
        except AccountCountryUnavailableError as exc:
            logger.warning(
                "Account country unavailable for organization %s: %s; a listed provider refuses", organization_id, exc
            )
            gate = request_country_gate(config, raw_request.headers, client_host, account_unresolved=True, **recorded)
        else:
            gate = request_country_gate(
                config, raw_request.headers, client_host, account_countries=account_countries, **recorded
            )
        read.append(gate)
        return gate

    if config.provider_supported_countries:
        return await with_account()
    return request_country_gate(config, raw_request.headers, client_host, account_lookup=with_account, **recorded)


def country_not_supported(exc: CountryNotServedError, selector: str, *, noun: str = "Model") -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail=exc.refusal_detail(selector, noun=noun),
        headers=error_headers(exc.error_code),
    )


async def answer_direct_tool_call[T](
    raw_request: Request,
    response: Response,
    *,
    auth_result: tuple[APIKey | None, bool],
    user: str | None,
    run: Callable[[DirectCaller], Awaitable[DirectToolOutcome[T]]],
) -> T:
    api_key, is_master_key = auth_result
    request_id = str(uuid.uuid4())
    set_request_id(raw_request, response, request_id)
    caller = DirectCaller(
        api_key=api_key,
        is_master_key=is_master_key,
        user=user,
        end_user_budget_id=raw_request.headers.get(END_USER_BUDGET_HEADER) or None,
        request_id=request_id,
    )
    outcome = await run(caller)
    for name, value in outcome.headers.items():
        response.headers[name] = value
    return outcome.response


async def private_inference_allowed(
    db: AsyncSession,
    organizations: OrganizationService,
    auth: tuple[APIKey | None, bool] | None,
    session_identity: TenancyUser | None,
    workspace_id: uuid.UUID | None,
) -> bool:
    if auth is None and session_identity is None:
        return False
    api_key = auth[0] if auth else None
    if api_key is not None:
        workspace_id = api_key.workspace_id
    elif session_identity is None:
        workspace_id = await resolve_workspace_id(db, None)
    if workspace_id is None:
        return False
    organization_id = await organization_for_workspace_id(db, workspace_id)
    if organization_id is None:
        return False
    return (
        await organizations.private_inference_refusal(organization_id=organization_id, workspace_id=workspace_id)
        is None
    )
