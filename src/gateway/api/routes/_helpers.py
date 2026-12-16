from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Awaitable, Callable, Coroutine, Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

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
from gateway.core.database import DATA_ERRORS, DATABASE_ERRORS, describe_database_error
from gateway.core.error_codes import COUNTRY_NOT_SUPPORTED, error_headers
from gateway.log_config import logger
from gateway.models.api_keys import APIKey
from gateway.models.tenancy import User as TenancyUser
from gateway.models.tenancy import Workspace
from gateway.ports.account_country_port import AccountCountryUnavailableError
from gateway.ports.telemetry_storage_port import TelemetryStoragePort
from gateway.services.api_keys import USER_MISMATCH_DETAIL
from gateway.services.inference import is_retry_futile, request_country_gate
from gateway.services.routing import RoutingSignal
from gateway.services.tenancy import OrganizationService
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
    from gateway.services.providers import CountryGate
    from gateway.services.tools import DirectToolOutcome


GUARDRAILS_RESULT_HEADER = "Otari-Guardrails"
"""Response header carrying a compact JSON summary of guardrail verdicts when a
``monitor``-mode (or otherwise non-blocking) check ran."""

# The mismatch refusal of a route where a service key bills each end user it names.
USER_MISMATCH_END_USER_DETAIL = f"{USER_MISMATCH_DETAIL} To bill each end user separately, use a service key."
# The same, on a route whose body also takes ``metadata``.
USER_MISMATCH_METADATA_DETAIL = (
    f"{USER_MISMATCH_END_USER_DETAIL} To tag a request with a free-form ID, put it in metadata instead."
)

# How the OpenAPI spec describes the inline-cost headers a served direct tool call answers with.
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
    """The characters of each of ``fields`` the request sets, read as a budget estimate reads a prompt.

    A provider bills a request's tool definitions, tool choice and response schema as input
    as it does its messages, so a hold that sized the messages alone would admit a request
    whose definitions it never priced. A field the schema does not declare is read from the
    request's undeclared fields, where a route keeps those aside.
    """
    extras = getattr(request, "extra_fields", None)
    if not isinstance(extras, Mapping):
        # A body that accepts undeclared fields keeps one named ``extra_fields`` as a field of its own.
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
    """Release a deferred job's hold on ``organization_id``'s funds; a no-op where no organization is charged."""

    async def release_hold(held: Decimal, hold_id: str) -> None:
        if organization_id is not None:
            await billing.release_hold(organization_id=organization_id, amount=held, hold_id=hold_id)

    return release_hold


def bounded_body(
    request: Request, max_bytes: int, too_large: str, interrupted: str = "The upload was interrupted."
) -> Request:
    """``request``, refusing its body with 413 once more than ``max_bytes`` arrive, whatever ``Content-Length`` says.

    For a route that reads its own multipart form after its auth check: FastAPI
    parses ``File`` parameters before any dependency runs. A declared length over
    the limit is refused before any byte is read, and a client that disconnects
    mid-upload gets 400 rather than surfacing as a server error.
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
    """Refuses a body over ``inference_max_request_bytes`` with 413 before FastAPI parses it.

    A route that declares its body as a model has it read by FastAPI before any
    dependency runs, so the bound belongs on the request the parsing reads rather
    than on the parsed body. The refusal is raised inside the route, so the
    dialect's error envelope answers it as it does any other ``HTTPException``.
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
    """Flatten a message ``content`` value to plain text for guardrail checks.

    Handles the two wire shapes shared across the chat and Anthropic-messages
    formats: a bare string, or a list of content parts where text parts look
    like ``{"type": "text", "text": "..."}``. Non-text parts (images, tool
    results, etc.) are ignored; a tool result is read as content of its own.

    Returns:
        The flattened text, or an empty string for unrecognized shapes.
    """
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


def task_text(items: Any) -> str | None:
    """What a request asks for: its first user message, flattened to plain text.

    The *first* user message rather than the last, because a routing decision is
    about the task a conversation is doing, and a later turn of that conversation
    is a follow-up on it (a tool result, a clarification). Taking the first one
    also means a client with no conversation id gets the same text on every turn,
    which is what lets a decision be remembered without one.

    Reads the Chat and Messages ``messages`` list and the Responses ``input``, as
    strings or as item lists, and returns ``None`` when there is no user text.
    """
    if isinstance(items, str):
        return items.strip() or None
    if not isinstance(items, list):
        return None
    for item in items:
        if not isinstance(item, dict) or item.get("role") != "user":
            continue
        text = text_from_content(item.get("content")).strip()
        if text:
            return text
    return None


_ROUTER_HEADER_OFF = frozenset({"off", "false", "0", "no", "none", "disabled"})
_ROUTER_HEADER_ON = frozenset({"on", "true", "1", "yes", "auto", "default"})


def routing_signal(
    raw_request: Request,
    task: str | None = None,
    *,
    prompt_cache_key: str | None = None,
    opening: str | None = None,
) -> RoutingSignal:
    """Build the router's view of a request from its headers, its task and what its body says about the conversation.

    ``task`` is what the caller asked for (see :func:`task_text`), which is what a
    policy naming a decision model is decided about. It is a parameter rather than
    something read here because only the route knows its own wire format.
    ``prompt_cache_key`` is the caller's own cache key and ``opening`` a digest of
    the conversation's opening messages: automatic routing keeps a conversation on
    one of those when no session names one.
    """
    return RoutingSignal(
        conversation_id=_header_value(raw_request, CONVERSATION_HEADER),
        task=task,
        opted_out=routing_opted_out(raw_request),
        prompt_cache_key=prompt_cache_key or None,
        opening=opening,
    )


_INSTRUCTION_ROLES = frozenset({"system", "developer"})


def opening_digest(instructions: Any, items: Any) -> str | None:
    """Digest a conversation's instructions and first other message, which every later turn repeats.

    ``items`` is the request's message list, or a bare string prompt. Instructions come from
    ``instructions`` or else the first system or developer message. Only text is read, so a cache
    breakpoint that moves between turns does not change the digest. None when the first message has no text.
    """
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
    """A trimmed header value, or ``None`` when absent or blank.

    Blank is treated as absent so a client that always sends the header with an
    empty value gets the default behavior rather than an empty-string identity.
    """
    raw = raw_request.headers.get(header)
    if raw is None:
        return None
    return raw.strip() or None


def routing_opted_out(raw_request: Request) -> bool:
    """Whether the caller asked to skip routing for this request (``Otari-Router``).

    Absent or an "on" value means "use the policy as written". An "off" value
    serves the policy's default target without consulting its router, which is the
    escape hatch for a request the caller knows is hard. Anything else is a 400:
    silently ignoring an unrecognized value would leave a client believing it had
    opted out.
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
    """The workspace a master-key management write lands in, validated.

    ``None`` means the operator's own organization's default workspace, which is
    the one ``POST /api/v1/keys`` mints into when no workspace is named
    (``services/workspace_scope.organization_default_workspace_id``).

    A named workspace is checked rather than left to the foreign key, matching
    ``POST /api/v1/keys``: it has to belong to ``organization_id``, so a write
    cannot reach another tenant's rows through a bare id, and an id naming no
    such workspace answers the same 404 as one naming nothing, so the refusal
    reports no more than the scoped list does. Letting a foreign id reach the
    constraint instead answered 500 "Database error" for a value the caller
    supplied and can fix.
    """
    if workspace_id is None:
        resolved = await organization_default_workspace_id(db, organization_id)
        if resolved is None:
            # Refused rather than provisioned, as the key mint refuses it: no
            # path that creates an organization here leaves it without one.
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
    """Answer a database outage while storing an idempotent batch with a 503 to retry.

    For ingest only: every row it writes is keyed, so a sender that retries a
    batch this refused stores each event once. An OTLP exporter retries a 503 and
    drops the batch on a 500. A row the database refuses for what it holds is not
    an outage, and is raised unchanged.
    """
    try:
        yield
    except DATA_ERRORS:
        raise
    except DATABASE_ERRORS as exc:
        logger.warning("%s: database unavailable, asking the sender to retry: %s", what, describe_database_error(exc))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not store the batch right now. Retry it.",
            headers={"Retry-After": "2"},
        ) from exc


def database_error(operation: str, exc: BaseException) -> HTTPException:
    """Log a failed database operation safely and return the generic 500 for the client.

    Logs the error's class, SQLSTATE and constraint only, never its message or a
    traceback, which carry the statement's values (see ``describe_database_error``).
    """
    logger.error("%s failed: %s", operation, describe_database_error(exc))
    return HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Database error")


def missing_credential_error(missing: MissingCredential) -> HTTPException:
    """The answer for a call refused because no credential resolved for its provider."""
    return HTTPException(status_code=missing.status_code, detail=missing.detail, headers=error_headers(missing.code))


# The OpenAI and Anthropic SDKs read this header before their own retry rule
# (``_should_retry`` in each SDK's ``_base_client.py``), so ``false`` stops them
# retrying a 5xx they would otherwise retry. The name is theirs, not Otari's.
SHOULD_RETRY_HEADER = "x-should-retry"


def with_retry_hint(exc: BaseException, status_code: int, headers: dict[str, str] | None) -> dict[str, str] | None:
    """``headers`` for a provider failure answered with ``status_code``, telling the client not to retry a futile 5xx.

    Only a 5xx carries it: an SDK does not retry the 4xx answers anyway.
    """
    if status_code < status.HTTP_500_INTERNAL_SERVER_ERROR or not is_retry_futile(exc):
        return headers
    return {**(headers or {}), SHOULD_RETRY_HEADER: "false"}


async def erase_user_records(
    request: Request, storage: TelemetryStoragePort, traces: TraceService, user_id: str
) -> None:
    """Erase a user's telemetry and agent traces, ahead of soft-deleting the user.

    Raises a 500 when either erasure fails, before anything else is written, so
    the caller deletes nothing and the request can be retried.
    """
    # First, and outside the soft-delete's transaction. Telemetry storage settles
    # its own writes and a deployment can be storing them out of process, where
    # no transaction of ours reaches, so the two cannot be made atomic and the
    # order is a choice about which way to fail. This way a failed erasure
    # commits nothing else and answers 5xx, leaving the user active and the whole
    # request retryable. The other order strands it: the repeat request would
    # find the user already deleted and answer 404, so nothing would ever erase
    # what was left behind. The cost is the narrow window where a
    # later failure leaves an active user whose telemetry is gone, which is
    # analytics lost rather than an erasure silently not performed, and the
    # operator asked for that user's deletion either way.
    #
    # Broad on purpose: what this raises depends on the store this build bound,
    # so an out-of-process adapter's transport error must not escape as a 500
    # with a stack trace.
    try:
        await storage.purge_user(user_id=user_id)
    except Exception:
        logger.exception("Telemetry erasure failed for user %s; user was not deleted", user_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not erase this user's telemetry; the user was not deleted",
        ) from None
    # Agent traces follow the same rule, for the same reason. The trace writer
    # stops writing the user's traces first, or it would write some after the purge.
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


# The ASGI scope key of a request the gateway builds itself for a call made on an earlier request's behalf
# (the vector store ingestion worker's), holding that request's country. No client can set a scope key.
RECORDED_COUNTRY_SCOPE_KEY = "otari.recorded_country"


async def country_gate_for(
    config: GatewayConfig,
    raw_request: Request,
    db: AsyncSession,
    organization_id: uuid.UUID | None,
    *,
    api_key: APIKey | None,
    session: bool = False,
) -> CountryGate:
    """The country gate for ``raw_request``: its country, and the countries of the account it is served to.

    The account is ``organization_id``'s, an API key's organization or a
    dashboard session's, asked of ``AccountCountryPort`` only where a list can
    refuse it. With a ``provider_supported_countries`` list it is read now,
    since the routing compiler checks those lists and does no I/O; otherwise
    the gate reads it when a hosted credential turns out to carry a list of its
    own (``CountryGate.for_list``), once per request. A master key is the
    operator, not the default workspace's organization, and a workspace outside
    every organization has no account, so both are gated on the request's
    country alone. A port that cannot answer leaves the account unresolved,
    which a list refuses, and is logged.
    """
    client = raw_request.client
    client_host = client.host if client is not None else None
    recorded: dict[str, Any] = {}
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


def country_not_supported(gate: CountryGate, selector: str, *, noun: str = "Model") -> HTTPException:
    """The 403 for a ``selector`` whose provider ``gate`` closes to the request's country."""
    return HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail=gate.refusal_detail(selector, noun=noun),
        headers=error_headers(COUNTRY_NOT_SUPPORTED),
    )


async def answer_direct_tool_call[T](
    raw_request: Request,
    response: Response,
    *,
    auth_result: tuple[APIKey | None, bool],
    user: str | None,
    run: Callable[[DirectCaller], Awaitable[DirectToolOutcome[T]]],
) -> T:
    """Run a direct tool call for the authenticated caller under a fresh request id, and answer with its headers."""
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
    """Whether the caller's workspace may use private inference; false where unknown, and for a visitor.

    The workspace is the one the listing was scoped to: the key's own, whatever the query names, the default one
    for the master key, or the one a session narrowed the listing to, which the scope has already checked it may
    see. Its organization is the one the relay asks.
    """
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
