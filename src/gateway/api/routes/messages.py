import json
import math
import uuid
from collections.abc import AsyncIterator, Callable, Coroutine, Mapping
from functools import partial
from http import HTTPStatus
from typing import Annotated, Any, Literal, cast

from any_llm import AnyLLM
from any_llm.types.completion import CompletionUsage
from any_llm.types.messages import (
    MessageDeltaEvent,
    MessageIterationUsage,
    MessageResponse,
    MessagesParams,
    MessageStartEvent,
    MessageStreamEvent,
)
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, model_validator
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.exceptions import HTTPException as StarletteHTTPException

from gateway.api.deps import (
    BillingPortDep,
    ModelProviderPortDep,
    OptionalFileServiceDep,
    ToolPortsDep,
    build_sandbox_container_registry,
    build_sandbox_file_bridge,
    get_config,
    get_db,
    get_log_writer,
    get_unit_of_work,
    verify_api_key_or_master_key,
)
from gateway.api.error_body import BodyHTTPException
from gateway.api.key_scopes import key_scope, may_read_files
from gateway.api.routes._guardrail_targets import messages_targets
from gateway.api.routes._helpers import (
    InferenceBodyLimitRoute,
    billed_input_chars,
    opening_digest,
    routing_signal,
    with_retry_hint,
)
from gateway.api.routes._idempotency import IdempotencyGuardDep, IdempotentReplay
from gateway.api.routes._normalize import (
    container_copies_step,
    normalize_request_messages,
    provider_container_requested,
    sandbox_requested,
)
from gateway.api.routes._pipeline import (
    DeclaredTools,
    ToolBackends,
    ToolContext,
    domain_error,
    prepare_gateway_tools,
    release_reservation,
    resolve_dispatch_provider,
    resolve_request_context,
    run_non_stream,
    run_single_attempt_stream,
    scope_prompt_cache_key,
)
from gateway.api.routes._request_tags import (
    ANTHROPIC_USER_KEY,
    AnthropicRequestMetadata,
    RequestTagsHeader,
    resolved_tags,
)
from gateway.api.routes._schema_derive import SESSION_LABEL_DESC, SESSION_LABEL_MAX_LENGTH, derive_request_base
from gateway.api.routes._tools import _strip_gateway_fields
from gateway.api.routes._unavailable_files import report_unavailable_files
from gateway.core.config import GatewayConfig
from gateway.core.error_codes import (
    INVALID_REQUEST,
    PRICING_REQUIRED,
    ErrorKind,
    body_fields_of,
    error_code_of,
    error_headers,
)
from gateway.core.unit_of_work import UnitOfWork
from gateway.core.usage import GatewayUsage, folded_code_sessions
from gateway.exceptions import TenancyError
from gateway.exceptions.files_exceptions import ProviderUploadFailedError
from gateway.exceptions.guardrails_exceptions import AnswerRefused
from gateway.log_config import logger
from gateway.models.guardrails import RequestedGuardrails
from gateway.models.mcp import MAX_MCP_SERVER_IDS, McpServerConfig
from gateway.schemas.inference import AnthropicErrorResponse, SettledCost
from gateway.services.code_execution import ContainerLease, gateway_container_value
from gateway.services.content_normalizer import stage_container_blocks
from gateway.services.files import StagedFile
from gateway.services.inference import (
    CONVERSATION_CACHE_KEY_FIELD,
    InvocationClassifier,
    UpstreamFailure,
    bind_upstream_user,
    call_messages,
    conversation_cache_key,
    messages_user_fields,
    upstream_exception_chain,
    upstream_exception_shape,
    usage_unreported,
    with_responses_instance,
    with_upstream_user,
)
from gateway.services.log_writer import LogWriter
from gateway.services.mcp_loop import LoopRounds, RoundGate, ToolBackend, prompt_chars
from gateway.services.mcp_loop_messages import (
    MAX_TOOL_ITERATIONS_CAP,
    MCP_ACTIVITY_ID_PREFIX,
    MCP_CLIENT_BETA,
    anthropic_tool_loop,
    anthropic_tool_loop_stream,
    provider_message_containers,
)
from gateway.services.pricing import PriceFacts
from gateway.services.provider_kwargs import ProviderAccounts, apply_endpoint_defaults
from gateway.services.providers import amessages
from gateway.services.sandbox_backend import CODE_EXECUTION_TOOL_NAME
from gateway.services.tool_format import inject_purpose_hints_anthropic, openai_to_anthropic_tools
from gateway.services.tools import (
    CODE_EXECUTION_HEADER,
    SERVER_TOOL_USE_ID_PREFIX,
    WEB_FETCH_HEADER,
    WEB_SEARCH_HEADER,
    Dialect,
    ToolUseBudget,
    provider_attempt_kwargs,
    with_typed_code_execution_tool,
)
from gateway.services.traces import NativeToolCapture, read_context, read_turn
from gateway.streaming import ANTHROPIC_STREAM_FORMAT, IncompleteStreamError, StreamFormat
from gateway.types.attempt import Attempt
from gateway.types.key_scope import KeyScope
from gateway.types.normalization_target import NormalizationTarget


class _AnthropicErrorRoute(InferenceBodyLimitRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handle = super().get_route_handler()

        async def handle_in_anthropic_envelope(request: Request) -> Response:
            try:
                return await handle(request)
            except RequestValidationError as exc:
                raise _anthropic_error(
                    _ERR_INVALID_REQUEST,
                    _validation_message(exc),
                    status.HTTP_400_BAD_REQUEST,
                    error_headers(INVALID_REQUEST),
                ) from exc
            except StarletteHTTPException as exc:
                enveloped = _ensure_anthropic_error(exc)
                if enveloped is exc:
                    raise
                raise enveloped from exc
            except TenancyError as exc:
                raise domain_error(_ADAPTER, exc) from exc
            except Exception as exc:
                # Not ``BaseException``: a cancelled request is a disconnected client, not a failure.
                logger.exception("Messages request failed: %s", type(exc).__name__)
                raise _anthropic_error(
                    _ERR_API, "Internal server error", status.HTTP_500_INTERNAL_SERVER_ERROR
                ) from exc

        return handle_in_anthropic_envelope


router = APIRouter(tags=["messages"], route_class=_AnthropicErrorRoute)

USAGE_ENDPOINT = "/v1/messages"


def _merge_anthropic_betas(body_betas: list[str] | None, raw_request: Request) -> list[str] | None:
    betas = list(body_betas or [])
    for header_value in raw_request.headers.getlist("anthropic-beta"):
        betas.extend(beta.strip() for beta in header_value.split(",") if beta.strip())
    return list(dict.fromkeys(betas)) or None


def _serves_messages_natively(dispatch_model: Any) -> bool:
    """any-llm refuses betas on a bridged model; an unparseable selector answers yes so nothing is
    stripped on a guess.
    """
    if not isinstance(dispatch_model, str) or not dispatch_model:
        return True
    try:
        provider, model = AnyLLM.split_model_provider(dispatch_model)
        return AnyLLM.get_provider_class(provider).serves_messages_natively(model)
    except Exception:  # noqa: BLE001 - any-llm raises its own types for an unknown provider
        return True


def _dispatched_natively(kwargs: dict[str, Any]) -> bool:
    """Bedrock serves a Claude request with output_format through the bridge, whatever the model."""
    model = kwargs.get("model")
    provider, _, _ = str(model).partition(":")
    if provider == "bedrock" and kwargs.get("output_format") is not None:
        return False
    return _serves_messages_natively(model)


def _user_fields(kwargs: dict[str, Any], identifier: str, overrides: Mapping[str, str] | None) -> dict[str, Any]:
    implementation, _, model = str(kwargs.get("model")).partition(":")
    return messages_user_fields(
        implementation, identifier, native=_dispatched_natively(kwargs), model=model, overrides=overrides
    )


def _with_upstream_user(kwargs: dict[str, Any]) -> dict[str, Any]:
    return with_upstream_user(kwargs, _user_fields)


def _split_client_betas(kwargs: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Betas are dropped for a model with no Messages API of its own, where any-llm refuses them;
    context_management and safeguards go too.
    """
    native = None
    provider_kwargs = kwargs
    dropped = [key for key in ("context_management", "safeguards") if kwargs.get(key) is not None]
    if dropped:
        native = _dispatched_natively(kwargs)
        if not native:
            provider_kwargs = {key: value for key, value in kwargs.items() if key not in dropped}

    betas = kwargs.get("betas")
    if not isinstance(betas, list) or not betas:
        return provider_kwargs, False

    if native is None:
        native = _dispatched_natively(kwargs)
    saw_mcp_beta = MCP_CLIENT_BETA in betas
    provider_betas = [beta for beta in betas if beta != MCP_CLIENT_BETA] if native else []
    if provider_betas == betas:
        return provider_kwargs, False

    provider_kwargs = {**provider_kwargs}
    if provider_betas:
        provider_kwargs["betas"] = provider_betas
    else:
        provider_kwargs.pop("betas")
    return provider_kwargs, saw_mcp_beta


class MessagesRequest(derive_request_base(MessagesParams)):  # type: ignore[misc]
    """Anthropic Messages API-compatible request.

    The wire fields are derived from any-llm's ``MessagesParams`` (see
    ``_schema_derive``) so the schema cannot silently drop a param any-llm
    forwards. Gateway-internal fields (``mcp_servers``, ``mcp_server_ids``,
    ``guardrails``, ``tools_header``, ``max_tool_iterations``) opt the request
    into gateway-managed MCP / sandbox / web_search / guardrails without
    changing the upstream wire shape. They're stripped before the request is
    forwarded.
    """

    messages: list[dict[str, Any]] = Field(min_length=1)
    # any-llm types stream as bool | None; the Anthropic wire contract is a non-nullable boolean.
    stream: bool = False

    mcp_servers: list[McpServerConfig] | None = None
    # Bounded on the list arm so the ceiling caps the id count, not the length of one value.
    mcp_server_ids: Annotated[list[uuid.UUID], Field(max_length=MAX_MCP_SERVER_IDS)] | None = None
    guardrails: RequestedGuardrails | None = None
    tools_header: str | None = None
    max_tool_iterations: int | None = Field(default=None, ge=1, le=MAX_TOOL_ITERATIONS_CAP)
    session_label: str | None = Field(default=None, max_length=SESSION_LABEL_MAX_LENGTH, description=SESSION_LABEL_DESC)
    metadata: AnthropicRequestMetadata = None
    # Declared so the published contract carries Anthropic's wire name; the validator moves it into
    # output_format.
    output_config: dict[str, Any] | None = Field(
        default=None,
        exclude=True,
        description=(
            "Anthropic's output configuration (`effort`, `format`). Forwarded to the provider as "
            "`output_config`. An alternative to `output_format`; send one or the other."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _accept_output_config(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "output_config" not in data:
            return data
        if data.get("output_format") is not None:
            raise ValueError("Send output_config or output_format, not both.")
        data = dict(data)
        output_config = data.pop("output_config")
        if output_config is not None:
            data["output_format"] = output_config
        return data


class CountTokensRequest(BaseModel):
    """Anthropic ``/v1/messages/count_tokens`` request.

    A subset of :class:`MessagesRequest`: the input fields that affect the token
    count, minus ``max_tokens`` and the streaming/sampling controls, since the
    endpoint only counts input tokens. ``context_management`` and ``betas`` are
    accepted for wire compatibility, but the local estimate does not apply
    provider-side context edits. Clients such as Claude Code call this on every
    turn to keep their prompt within the model's context window.
    """

    model: str
    messages: list[dict[str, Any]] = Field(min_length=1)
    system: str | list[dict[str, Any]] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: dict[str, Any] | None = None
    thinking: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    cache_control: dict[str, Any] | None = None
    context_management: dict[str, Any] | None = None
    betas: list[str] | None = None


class CountTokensResponse(BaseModel):
    """Anthropic ``/v1/messages/count_tokens`` response."""

    input_tokens: int


_ANTHROPIC_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    "4XX": {"model": AnthropicErrorResponse, "description": "The request was refused."},
    "5XX": {"model": AnthropicErrorResponse, "description": "The request failed."},
}


def _is_gateway_minted_result(block: Any) -> bool:
    """Provenance is the reserved server_tool_use id prefix; an empty encrypted_content or empty
    content list marks older gateway transcripts.
    """
    if not isinstance(block, dict) or block.get("type") not in {"web_search_tool_result", "web_fetch_tool_result"}:
        return False
    if str(block.get("tool_use_id") or "").startswith(SERVER_TOOL_USE_ID_PREFIX):
        return True
    if block.get("type") == "web_fetch_tool_result":
        return False
    hits = block.get("content")
    if not isinstance(hits, list):
        return False
    return all(isinstance(hit, dict) and not hit.get("encrypted_content") for hit in hits)


def _is_gateway_minted_code_execution_result(block: Any) -> bool:
    if not isinstance(block, dict) or block.get("type") != "code_execution_tool_result":
        return False
    return str(block.get("tool_use_id") or "").startswith(SERVER_TOOL_USE_ID_PREFIX)


def _code_execution_pair_as_text(use: dict[str, Any] | None, result: dict[str, Any]) -> dict[str, Any]:
    """A gateway-minted execution's output exists nowhere else and tool_result must open a user
    turn, so the pair is folded into assistant text.
    """
    code = str(((use or {}).get("input") or {}).get("code") or "")
    raw_content = result.get("content")
    content: dict[str, Any] = raw_content if isinstance(raw_content, dict) else {}
    parts = [f"[code executed]\n```\n{code}\n```"] if code else ["[code executed]"]
    if content.get("type") == "code_execution_tool_result_error":
        parts.append(f"error: {content.get('error_code') or 'unavailable'}")
    else:
        for label in ("stdout", "stderr"):
            value = content.get(label)
            if isinstance(value, str) and value:
                parts.append(f"{label}:\n{value}")
        return_code = content.get("return_code")
        if isinstance(return_code, int) and return_code != 0:
            parts.append(f"return_code: {return_code}")
    return {"type": "text", "text": "\n".join(parts)}


def _is_gateway_minted_mcp_block(block: Any) -> bool:
    if not isinstance(block, dict):
        return False
    block_type = block.get("type")
    if block_type == "mcp_tool_use":
        activity_id = block.get("id")
    elif block_type == "mcp_tool_result":
        activity_id = block.get("tool_use_id")
    else:
        return False
    return str(activity_id or "").startswith(MCP_ACTIVITY_ID_PREFIX)


def _strip_gateway_minted_blocks(messages: Any) -> Any:
    """Minted pairs are matched by their Otari-prefixed id so a provider's pair is never split; a
    web-fetch pair is dropped, not folded, as untrusted text.
    """
    if not isinstance(messages, list):
        return messages
    kept_messages: list[Any] = []
    dropped = 0
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            kept_messages.append(message)
            continue
        minted_web_ids = {block.get("tool_use_id") for block in content if _is_gateway_minted_result(block)}
        minted_mcp_ids = {
            block.get("id") if block.get("type") == "mcp_tool_use" else block.get("tool_use_id")
            for block in content
            if _is_gateway_minted_mcp_block(block)
        }
        minted_code_uses = {
            block.get("id"): block
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "server_tool_use"
            and block.get("name") == CODE_EXECUTION_TOOL_NAME
            and str(block.get("id") or "").startswith(SERVER_TOOL_USE_ID_PREFIX)
        }
        kept_blocks: list[Any] = []
        for block in content:
            if _is_minted_pair_member(block, minted_web_ids, minted_mcp_ids):
                continue
            if _is_gateway_minted_code_execution_result(block):
                kept_blocks.append(_code_execution_pair_as_text(minted_code_uses.get(block.get("tool_use_id")), block))
                continue
            if isinstance(block, dict) and block.get("id") in minted_code_uses:
                continue
            kept_blocks.append(block)
        if kept_blocks == content:
            kept_messages.append(message)
            continue
        dropped += len(content) - len(kept_blocks)
        if kept_blocks:
            kept_messages.append({**message, "content": kept_blocks})
    if dropped:
        logger.debug("Stripped %d gateway-minted content block(s) from the inbound messages", dropped)
    return kept_messages


def _is_minted_pair_member(
    block: Any,
    minted_web_ids: set[Any],
    minted_mcp_ids: set[Any],
) -> bool:
    if not isinstance(block, dict):
        return False
    if _is_gateway_minted_result(block):
        return block.get("tool_use_id") in minted_web_ids
    block_type = block.get("type")
    if block_type == "server_tool_use":
        return block.get("id") in minted_web_ids
    if block_type == "mcp_tool_use":
        return block.get("id") in minted_mcp_ids
    return block_type == "mcp_tool_result" and block.get("tool_use_id") in minted_mcp_ids


def _anthropic_error(
    error_type: str,
    message: str,
    status_code: int,
    headers: Mapping[str, str] | None = None,
    *,
    details: Mapping[str, Any] | None = None,
) -> BodyHTTPException:
    error = {**(details or {}), "type": error_type, "message": message}
    return BodyHTTPException(status_code, {"type": "error", "error": error}, headers)


def _validation_message(exc: RequestValidationError) -> str:
    failures = []
    for error in exc.errors():
        # A JSON decode error's location is a character offset, not a field.
        loc = () if error.get("type") == "json_invalid" else error.get("loc", ())[1:]
        field = ".".join(str(part) for part in loc)
        failures.append(f"{field}: {error.get('msg', '')}" if field else error.get("msg", ""))
    return "; ".join(failures)


_ERR_INVALID_REQUEST = "invalid_request_error"
_ERR_API = "api_error"
_ERR_PERMISSION = "permission_error"
_ERR_AUTHENTICATION = "authentication_error"
_ERR_NOT_FOUND = "not_found_error"
_ERR_RATE_LIMIT = "rate_limit_error"
_ERR_REQUEST_TOO_LARGE = "request_too_large"

_ERROR_KIND_TO_ANTHROPIC_TYPE = {
    ErrorKind.API: _ERR_API,
    ErrorKind.AUTHENTICATION: _ERR_AUTHENTICATION,
    ErrorKind.INVALID_REQUEST: _ERR_INVALID_REQUEST,
    ErrorKind.NOT_FOUND: _ERR_NOT_FOUND,
    ErrorKind.PERMISSION: _ERR_PERMISSION,
    ErrorKind.RATE_LIMIT: _ERR_RATE_LIMIT,
    ErrorKind.REQUEST_TOO_LARGE: _ERR_REQUEST_TOO_LARGE,
}


def _ensure_anthropic_error(exc: StarletteHTTPException) -> BodyHTTPException:
    if isinstance(exc, BodyHTTPException):
        return exc
    kind = (
        ErrorKind.INVALID_REQUEST
        if error_code_of(exc.headers) == PRICING_REQUIRED
        else ErrorKind.from_status(exc.status_code)
    )
    error_type = _ERROR_KIND_TO_ANTHROPIC_TYPE[kind]
    detail = exc.detail
    if isinstance(detail, dict):
        details = {key: value for key, value in detail.items() if key != "message"}
        message = str(detail.get("message", HTTPStatus(exc.status_code).phrase))
        enveloped = _anthropic_error(error_type, message, exc.status_code, exc.headers, details=details)
    else:
        enveloped = _anthropic_error(error_type, str(detail), exc.status_code, exc.headers)
    enveloped.body.update(body_fields_of(exc))
    return enveloped


_ERR_OVERLOADED = "overloaded_error"
_ERR_TIMEOUT = "timeout_error"

# A failure after the stream committed can only be an SSE error event, so only transient upstream
# conditions are named; the rest stay api_error.
_STREAM_ERROR_MESSAGES = {
    _ERR_OVERLOADED: "The upstream provider is overloaded. Retry the request.",
    _ERR_RATE_LIMIT: "The upstream provider rate limited the request. Retry the request later.",
    _ERR_TIMEOUT: "The upstream provider stopped responding before completing the message. Retry the request.",
}
_INCOMPLETE_STREAM_MESSAGE = "The upstream provider ended the stream before completing the message."


def _reached_message_stop() -> Callable[[Any], bool]:
    stopped = False

    def completes(chunk: Any) -> bool:
        nonlocal stopped
        stopped = stopped or getattr(chunk, "type", None) == "message_stop"
        return stopped

    return completes


_STREAM_ERROR_STATUS_TYPES = {
    status.HTTP_429_TOO_MANY_REQUESTS: _ERR_RATE_LIMIT,
    status.HTTP_504_GATEWAY_TIMEOUT: _ERR_TIMEOUT,
    529: _ERR_OVERLOADED,
}


def _upstream_stream_error_type(exc: BaseException) -> str | None:
    """Anthropic reports a mid-stream failure as an SSE error event whose APIStatusError status is
    the original 200; the body's type is the signal.
    """
    for candidate in upstream_exception_chain(exc):
        body = getattr(candidate, "body", None)
        error = body.get("error") if isinstance(body, dict) else None
        error_type = error.get("type") if isinstance(error, dict) else None
        if error_type in _STREAM_ERROR_MESSAGES:
            return str(error_type)
    kind, status_code = upstream_exception_shape(exc)
    if kind == "timeout":
        return _ERR_TIMEOUT
    return _STREAM_ERROR_STATUS_TYPES.get(status_code) if status_code is not None else None


_MASTER_KEY_USER_REQUIRED = "When using master key, 'metadata.user_id' is required in request body"

_BILLED_INPUT_FIELDS = ("system", "tools", "tool_choice", "output_format", "output_config")
_USER_FORBIDDEN = (
    "'metadata.user_id' does not match the authenticated API key's user. "
    "To bill each end user separately, use a service key; to accept it and bill the key's own user, "
    "set the key's mismatched user field option to Always accept (reject_user_mismatch: false)."
)
_PROVIDER_ERROR = "The request could not be completed by the provider"


def _billable_messages_usage(usage: Any, *, container: Any = None) -> GatewayUsage:
    billable_parts = list(getattr(usage, "iterations", None) or []) or [usage]
    input_tokens = sum((getattr(part, "input_tokens", None) or 0) for part in billable_parts)
    output_tokens = sum((getattr(part, "output_tokens", None) or 0) for part in billable_parts)
    cache_read_values = [
        getattr(part, "cache_read_input_tokens", None)
        for part in billable_parts
        if not isinstance(part, MessageIterationUsage) or "cache_read_input_tokens" in part.model_fields_set
    ]
    return GatewayUsage(
        prompt_tokens=input_tokens,
        completion_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        cache_read_tokens=sum(value or 0 for value in cache_read_values),
        cache_read_tokens_reported=any(value is not None for value in cache_read_values),
        cache_write_tokens=sum((getattr(part, "cache_creation_input_tokens", None) or 0) for part in billable_parts),
        cache_write_1h_tokens=sum(_cache_write_1h_tokens(part) for part in billable_parts),
        cache_tokens_in_prompt=False,
        reasoning_tokens=getattr(getattr(usage, "output_tokens_details", None), "thinking_tokens", None) or 0,
        provider_web_searches=getattr(getattr(usage, "server_tool_use", None), "web_search_requests", None) or 0,
        provider_code_executions=folded_code_sessions(usage) or len(provider_message_containers(container)),
        service_tier=_served_tier(usage),
        inference_geo=_served_region(usage),
    )


def _messages_stream_usage(event: MessageStreamEvent) -> CompletionUsage | None:
    if isinstance(event, MessageDeltaEvent):
        if usage_unreported(event.usage):
            return None
        return _billable_messages_usage(event.usage, container=getattr(event.delta, "container", None))
    if isinstance(event, MessageStartEvent):
        usage = event.message.usage
        input_tokens = usage.input_tokens or 0
        cache_read = usage.cache_read_input_tokens or 0
        cache_write = usage.cache_creation_input_tokens or 0
        if input_tokens or cache_read or cache_write:
            return GatewayUsage(
                prompt_tokens=input_tokens,
                completion_tokens=0,
                total_tokens=input_tokens,
                cache_read_tokens=cache_read,
                cache_read_tokens_reported=usage.cache_read_input_tokens is not None,
                cache_write_tokens=cache_write,
                cache_write_1h_tokens=_cache_write_1h_tokens(usage),
                cache_tokens_in_prompt=False,
                service_tier=_served_tier(usage),
                inference_geo=_served_region(usage),
            )
    return None


def _served_tier(usage: Any) -> str | None:
    tier = getattr(usage, "service_tier", None)
    return tier if isinstance(tier, str) else None


def _served_region(usage: Any) -> str | None:
    region = getattr(usage, "inference_geo", None)
    return region if isinstance(region, str) else None


def _cache_write_1h_tokens(usage: Any) -> int:
    cache_creation = getattr(usage, "cache_creation", None)
    return getattr(cache_creation, "ephemeral_1h_input_tokens", 0) or 0


def _requested_cache_write_ttl(*values: Any) -> Literal["5m", "1h"] | None:
    found_cache_write = False

    def visit(value: Any) -> bool:
        nonlocal found_cache_write
        if isinstance(value, dict):
            cache_control = value.get("cache_control")
            if value.get("type") == "ephemeral":
                found_cache_write = True
                if value.get("ttl") == "1h":
                    return True
            if isinstance(cache_control, dict) and cache_control.get("type") == "ephemeral":
                found_cache_write = True
                if cache_control.get("ttl") == "1h":
                    return True
            return any(visit(child) for child in value.values())
        if isinstance(value, list):
            return any(visit(item) for item in value)
        return False

    if any(visit(value) for value in values):
        return "1h"
    return "5m" if found_cache_write else None


class _MessagesAdapter:
    """Provider-call and tool-loop functions are module globals at call time so tests can
    monkeypatch gateway.api.routes.messages.
    """

    name = Dialect.MESSAGES
    endpoint = USAGE_ENDPOINT
    stream_format: StreamFormat = ANTHROPIC_STREAM_FORMAT
    log_success_without_usage = False

    def __init__(self, messages_api: Mapping[str, str] | None = None) -> None:
        self._messages_api = dict(messages_api or {})

    def for_instance(self, kwargs: dict[str, Any], instance: str) -> dict[str, Any]:
        return with_responses_instance(kwargs, instance, messages_api=self._messages_api.get(instance))

    def error(
        self,
        status_code: int,
        message: str,
        kind: ErrorKind = ErrorKind.API,
        headers: dict[str, str] | None = None,
    ) -> HTTPException:
        return _anthropic_error(_ERROR_KIND_TO_ANTHROPIC_TYPE[kind], message, status_code, headers)

    def provider_error(self, exc: BaseException, model: str | None = None) -> HTTPException:
        failure = UpstreamFailure(exc, model=model)
        mapping = failure.mapping
        if mapping is not None:
            error_type = _ERROR_KIND_TO_ANTHROPIC_TYPE[ErrorKind.from_status(mapping.status_code)]
            return _anthropic_error(
                error_type,
                mapping.detail,
                mapping.status_code,
                with_retry_hint(exc, mapping.status_code, failure.headers),
            )
        # The status decides: another 5xx whose body says overloaded keeps the generic answer.
        if upstream_exception_shape(exc)[1] == 529:
            return _anthropic_error(
                _ERR_OVERLOADED, _STREAM_ERROR_MESSAGES[_ERR_OVERLOADED], 529, with_retry_hint(exc, 529, None)
            )
        return _anthropic_error(
            _ERR_API,
            failure.unclassified_detail(_PROVIDER_ERROR),
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            with_retry_hint(exc, status.HTTP_500_INTERNAL_SERVER_ERROR, None),
        )

    def stream_completion(self) -> Callable[[Any], bool] | None:
        # any-llm's bridge emits nothing for an upstream that produced no chunks, so a stream may
        # never reach message_stop.
        return _reached_message_stop()

    def stream_error_payload(self, exc: BaseException, provider: str | None = None) -> str:
        if isinstance(exc, AnswerRefused):
            refused = {"type": "error", "error": {"type": _ERR_PERMISSION, **cast("dict[str, Any]", exc.detail)}}
            return f"event: error\ndata: {json.dumps(refused)}\n\n"
        if isinstance(exc, IncompleteStreamError):
            error_type, message = _ERR_API, _INCOMPLETE_STREAM_MESSAGE
        else:
            upstream_type = _upstream_stream_error_type(exc)
            if upstream_type is None:
                return self.stream_format.error_payload
            error_type, message = upstream_type, _STREAM_ERROR_MESSAGES[upstream_type]
        event = {"type": "error", "error": {"type": error_type, "message": message}}
        return f"event: error\ndata: {json.dumps(event)}\n\n"

    def format_chunk(self, chunk: MessageStreamEvent) -> str:
        return f"event: {chunk.type}\ndata: {chunk.model_dump_json(exclude_none=True)}\n\n"

    def extract_stream_usage(self, chunk: MessageStreamEvent) -> CompletionUsage | None:
        return _messages_stream_usage(chunk)

    def extract_usage(self, result: MessageResponse) -> CompletionUsage | None:
        if not result.usage or usage_unreported(result.usage):
            return None
        return _billable_messages_usage(result.usage, container=result.container)

    def attach_cost(
        self,
        value: MessageResponse | MessageStreamEvent,
        settlement: SettledCost,
    ) -> bool:
        usage: Any
        if isinstance(value, MessageResponse):
            usage = value.usage
        elif isinstance(value, MessageDeltaEvent):
            usage = value.usage
        else:
            return False
        if usage is None:
            return False
        updated = usage.model_copy(update=settlement.usage_fields())
        value.usage = updated
        return True

    def is_stream_cost_carrier(self, chunk: MessageStreamEvent) -> bool:
        return isinstance(chunk, MessageDeltaEvent)

    async def call_provider(
        self, kwargs: dict[str, Any], *, native_capture: NativeToolCapture | None = None
    ) -> MessageResponse:
        provider_kwargs, _ = _split_client_betas(_with_upstream_user(kwargs))
        options = {"native_capture": native_capture} if native_capture is not None else {}
        result = await call_messages(amessages, provider_kwargs, **options)
        if native_capture is not None:
            native_capture.observe(result)
        return result  # type: ignore[no-any-return]

    async def open_provider_stream(
        self, kwargs: dict[str, Any], *, native_capture: NativeToolCapture | None = None
    ) -> AsyncIterator[MessageStreamEvent]:
        provider_kwargs, _ = _split_client_betas(_with_upstream_user(kwargs))
        options = {"native_capture": native_capture} if native_capture is not None else {}
        return await call_messages(amessages, provider_kwargs, **options)  # type: ignore[no-any-return]

    def prepare_stream_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        kwargs["stream"] = True
        return kwargs

    async def run_tool_loop(
        self,
        kwargs: dict[str, Any],
        pool: ToolBackend,
        max_iterations: int,
        on_first_response: Callable[[], None] | None = None,
        *,
        native_tools: frozenset[str] = frozenset(),
        use_budget: ToolUseBudget | None = None,
        round_gate: RoundGate | None = None,
        container: ContainerLease | None = None,
        native_capture: NativeToolCapture | None = None,
    ) -> MessageResponse:
        provider_kwargs, _ = _split_client_betas(_with_upstream_user(kwargs))
        return await anthropic_tool_loop(
            completion_kwargs=provider_kwargs,
            pool=pool,
            max_iterations=max_iterations,
            on_first_response=on_first_response,
            use_budget=use_budget,
            round_gate=round_gate,
            native_tools=native_tools,
            container=container,
            native_capture=native_capture,
        )

    def open_tool_loop_stream(
        self,
        kwargs: dict[str, Any],
        pool: ToolBackend,
        max_iterations: int,
        *,
        native_tools: frozenset[str] = frozenset(),
        use_budget: ToolUseBudget | None = None,
        round_gate: RoundGate | None = None,
        container: ContainerLease | None = None,
        rounds: LoopRounds | None = None,
        on_first_response: Callable[[], None] | None = None,
        native_capture: NativeToolCapture | None = None,
    ) -> AsyncIterator[MessageStreamEvent]:
        provider_kwargs, emit_native_mcp = _split_client_betas(_with_upstream_user(kwargs))
        return anthropic_tool_loop_stream(
            completion_kwargs=provider_kwargs,
            pool=pool,
            max_iterations=max_iterations,
            rounds=rounds,
            on_first_response=on_first_response,
            emit_native_mcp=emit_native_mcp,
            use_budget=use_budget,
            round_gate=round_gate,
            native_tools=native_tools,
            container=container,
            native_capture=native_capture,
        )

    def inject_hints(
        self,
        kwargs: dict[str, Any],
        hints: list[tuple[str, str]],
        *,
        header: str | None,
    ) -> dict[str, Any]:
        return inject_purpose_hints_anthropic({**kwargs}, hints, header=header)

    def local_attempt_kwargs(
        self,
        attempt: Attempt,
        base_request_fields: dict[str, Any],
    ) -> dict[str, Any]:
        return self.for_instance(provider_attempt_kwargs(attempt.call_kwargs(base_request_fields)), attempt.instance)


_ADAPTER = _MessagesAdapter()


def _adapter_for(config: GatewayConfig) -> _MessagesAdapter:
    settings = {
        name: str(entry["messages_api"])
        for name, entry in config.providers.items()
        if isinstance(entry, dict) and entry.get("messages_api") is not None
    }
    return _MessagesAdapter(settings) if settings else _ADAPTER


@router.post(
    "/messages",
    response_model=None,
    responses=_ANTHROPIC_ERROR_RESPONSES,
    openapi_extra=key_scope(KeyScope.INFERENCE_RUN),
)
async def create_message(
    raw_request: Request,
    response: Response,
    request: MessagesRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    uow: Annotated[UnitOfWork, Depends(get_unit_of_work)],
    files: OptionalFileServiceDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
    log_writer: Annotated[LogWriter, Depends(get_log_writer)],
    model_provider: ModelProviderPortDep,
    billing: BillingPortDep,
    tool_ports: ToolPortsDep,
    idempotency: IdempotencyGuardDep,
    tags_header: RequestTagsHeader,
) -> dict[str, Any] | Response:
    """Anthropic Messages API-compatible endpoint.

    Supports MCP tool-use loops, sandboxed code execution, and SearXNG
    web_search.
    """
    adapter = _adapter_for(config)
    report_files = report_unavailable_files(
        raw_request, lambda detail: adapter.error(400, detail, ErrorKind.INVALID_REQUEST)
    )
    user_from_metadata = request.metadata.get("user_id") if request.metadata else None
    merged_betas = _merge_anthropic_betas(request.betas, raw_request)
    if merged_betas is not None:
        request.betas = merged_betas

    # Stripped before admission sizes the prompt, or it would reserve against replayed result
    # content and falsely reject or overcharge.
    request.messages = _strip_gateway_minted_blocks(request.messages)
    if (typed_tools := with_typed_code_execution_tool(request.tools)) is not request.tools:
        request.tools = typed_tools

    sandbox_inputs: list[StagedFile] = []
    container_inputs: list[StagedFile] = []

    def _prompt_chars() -> int:
        return prompt_chars(request.messages) + billed_input_chars(request, _BILLED_INPUT_FIELDS)

    async def _normalize(target: NormalizationTarget) -> tuple[int, CompletionUsage | None]:
        code_execution_header = raw_request.headers.get(CODE_EXECUTION_HEADER)
        request.messages, stats = await normalize_request_messages(
            request.messages,
            fmt="anthropic",
            config=config,
            provider=target.provider,
            model=target.model,
            files=files,
            user_id=target.file_user_id,
            may_read_files=target.may_read_files,
            instance=target.instance,
            workspace_id=target.file_workspace_id,
            candidates=target.candidate_providers,
            credential_workspace_id=target.credential_workspace_id,
            hosted_credential=target.hosted_credential,
            upstream_user=target.upstream_user,
            country_gate=target.country_gate,
            vision_spend=target.vision_spend,
            sandbox_requested=sandbox_requested(
                request.tools,
                config=config,
                providers=target.candidate_providers,
                dialect=adapter.name,
                code_execution_header=code_execution_header,
                workspace_executor=target.workspace_executor,
                container_id=request.container,
            ),
            provider_container=provider_container_requested(
                request.tools,
                config=config,
                providers=target.candidate_providers,
                dialect=adapter.name,
                code_execution_header=code_execution_header,
                workspace_executor=target.workspace_executor,
                container_id=request.container,
            ),
        )
        container_inputs.extend(stats.container_inputs)
        sandbox_inputs.extend(stats.sandbox_inputs)
        return _prompt_chars(), stats.vision_usage()

    declared = DeclaredTools(
        guardrails=request.guardrails,
        guardrail_targets=lambda: messages_targets(request),
        tools=request.tools,
        mcp_servers=request.mcp_servers,
        mcp_server_ids=request.mcp_server_ids,
        max_tool_iterations=request.max_tool_iterations,
        tools_header=request.tools_header,
        code_execution_header=raw_request.headers.get(CODE_EXECUTION_HEADER),
        web_fetch_header=raw_request.headers.get(WEB_FETCH_HEADER),
        web_search_header=raw_request.headers.get(WEB_SEARCH_HEADER),
        container_id=request.container,
    )

    try:
        ctx = await resolve_request_context(
            adapter=adapter,
            price_facts=PriceFacts(service_tier=request.service_tier, region=request.inference_geo),
            raw_request=raw_request,
            response=response,
            db=db,
            uow=uow,
            config=config,
            log_writer=log_writer,
            model=request.model,
            user_id_from_request=str(user_from_metadata) if user_from_metadata else None,
            estimate_prompt_chars=_prompt_chars(),
            estimate_max_output_tokens=request.max_tokens,
            estimate_cache_write_ttl=_requested_cache_write_ttl(
                request.cache_control,
                request.system,
                request.messages,
                request.tools,
            ),
            master_key_user_required_detail=_MASTER_KEY_USER_REQUIRED,
            user_forbidden_detail=_USER_FORBIDDEN,
            streaming=bool(request.stream),
            routing_signal=lambda: routing_signal(
                raw_request,
                prompt_cache_key=request.prompt_cache_key,
                opening=opening_digest(request.system, request.messages),
            ),
            normalize_messages=_normalize,
            declared=declared,
            code_execution_policies=tool_ports.code_execution_policy,
            model_provider=model_provider,
            idempotency=None if request.stream else idempotency,
            tags=resolved_tags(tags_header, request.metadata, ignore=frozenset({ANTHROPIC_USER_KEY})),
            turn=read_turn("messages", request.messages),
            context=lambda: read_context("messages", request.messages, tools=request.tools, system=request.system),
            session_label=request.session_label,
            billing=billing,
            invocation=lambda: InvocationClassifier.classify(
                request.model_dump(exclude_none=True),
                operation=adapter.endpoint,
                declares_tools=declared.declares_any(),
                dialect="messages",
            ),
        )
    except IdempotentReplay as replay:
        return replay.response()

    tool_ctx = await prepare_gateway_tools(
        adapter=adapter,
        ctx=ctx,
        response=response,
        declared=declared,
        backends=ToolBackends(
            ports=tool_ports,
            sandbox_containers=build_sandbox_container_registry(
                config=config,
                uow=uow,
                user_id=ctx.user_id,
                workspace_id=ctx.workspace_id,
                port=tool_ports.code_execution,
                may_read_stored_files=may_read_files(ctx.api_key),
            ),
            sandbox_files=build_sandbox_file_bridge(
                raw_request=raw_request,
                config=config,
                uow=uow,
                user_id=ctx.user_id,
                workspace_id=ctx.workspace_id,
                inputs=sandbox_inputs,
            ),
            billing=billing,
        ),
    )

    def _request_fields(tools: ToolContext) -> dict[str, Any]:
        fields = _strip_gateway_fields(
            request.model_dump(exclude_unset=True),
            tools_extracted=tools.tools_extracted,
            remaining_user_tools=tools.remaining_user_tools,
            web_search_declared_name=tools.web_search_declared_name,
        )
        fields.pop("metadata", None)
        fields.update(conversation_cache_key(raw_request.headers, session_label=request.session_label))
        scope_prompt_cache_key(fields, ctx)
        scope_prompt_cache_key(fields, ctx, field=CONVERSATION_CACHE_KEY_FIELD)
        bind_upstream_user(fields, ctx.upstream_user, overrides=config.model_end_user_fields)
        if fields.get("tools"):
            fields["tools"] = openai_to_anthropic_tools(fields["tools"])
        if tools.use_sandbox:
            # container is the gateway's when the sandbox runs the code; forwarding it would attach
            # a container no tool call reaches.
            fields.pop("container", None)
            if container_inputs:
                fields["messages"] = stage_container_blocks(fields["messages"], sandbox_inputs)
        elif gateway_container_value(fields.get("container")) is not None:
            fields.pop("container")
        return fields

    request_fields = tool_ctx.build_request_fields(_request_fields)

    prepare_kwargs = None
    if container_inputs:
        pepper = config.provider_account_pepper
        if files is None or pepper is None:
            await release_reservation(ctx)
            raise domain_error(adapter, ProviderUploadFailedError())
        prepare_kwargs = container_copies_step(
            files=files,
            inputs=container_inputs,
            accounts=ProviderAccounts(pepper=pepper, workspace_id=ctx.workspace_id),
            render=partial(domain_error, adapter),
        )

    if request.stream:
        resolved = await resolve_dispatch_provider(
            ctx, config, ctx.selector, adapter=adapter, model_provider=model_provider, billing=billing
        )
        call_kwargs = adapter.for_instance(
            provider_attempt_kwargs(
                apply_endpoint_defaults(
                    {**resolved.kwargs, **request_fields, "model": resolved.dispatch_model}, resolved
                )
            ),
            resolved.instance,
        )
        return await run_single_attempt_stream(
            adapter=adapter,
            ctx=ctx,
            tool_ctx=tool_ctx,
            call_kwargs=call_kwargs,
            provider=resolved.instance,
            model=resolved.model,
            display_model=resolved.alias,
            base_request_fields=request_fields,
            prepare_kwargs=prepare_kwargs,
            response=response,
            report_unavailable_files=report_files,
        )

    resolved = await resolve_dispatch_provider(
        ctx, config, ctx.selector, adapter=adapter, model_provider=model_provider, billing=billing
    )
    call_kwargs = adapter.for_instance(
        provider_attempt_kwargs(
            apply_endpoint_defaults({**resolved.kwargs, **request_fields, "model": resolved.dispatch_model}, resolved)
        ),
        resolved.instance,
    )
    result = await run_non_stream(
        adapter=adapter,
        ctx=ctx,
        tool_ctx=tool_ctx,
        call_kwargs=call_kwargs,
        response=response,
        provider=resolved.instance,
        model=resolved.model,
        display_model=resolved.alias,
        base_request_fields=request_fields,
        prepare_kwargs=prepare_kwargs,
    )

    body = result.model_dump(exclude_none=True)
    await idempotency.complete(body, response)
    return body


# Input tokens are approximated as chars / 4 rounded up, because the gateway has no tokenizer.
_CHARS_PER_TOKEN = 4


def _estimate_input_tokens(request: CountTokensRequest) -> int:
    chars = prompt_chars(request.messages)
    if request.system:
        chars += len(str(request.system))
    if request.tools:
        chars += len(str(request.tools))
    return max(1, math.ceil(chars / _CHARS_PER_TOKEN))


@router.post(
    "/messages/count_tokens", responses=_ANTHROPIC_ERROR_RESPONSES, openapi_extra=key_scope(KeyScope.INFERENCE_RUN)
)
async def count_message_tokens(
    raw_request: Request,
    request: CountTokensRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> CountTokensResponse:
    """Anthropic ``/v1/messages/count_tokens``-compatible endpoint.

    Returns ``{"input_tokens": N}`` without contacting an upstream provider:
    counting is local, so there is no budget reservation, pricing, or usage
    logging. Authentication mirrors :func:`create_message`, validating the API
    key, so the endpoint is not an open token-counting oracle.
    """
    await verify_api_key_or_master_key(raw_request, db, config)

    return CountTokensResponse(input_tokens=_estimate_input_tokens(request))
