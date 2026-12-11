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
from gateway.core.usage import GatewayUsage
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
    """A route whose every error, a request that fails validation included, is answered in Anthropic's envelope.

    Anthropic's SDKs, and the clients built on them, read no other error body.
    """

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

# See chat.USAGE_ENDPOINT.
USAGE_ENDPOINT = "/v1/messages"


def _merge_anthropic_betas(body_betas: list[str] | None, raw_request: Request) -> list[str] | None:
    """Combine legacy body betas with Anthropic's standard beta header."""
    betas = list(body_betas or [])
    for header_value in raw_request.headers.getlist("anthropic-beta"):
        betas.extend(beta.strip() for beta in header_value.split(",") if beta.strip())
    return list(dict.fromkeys(betas)) or None


def _serves_messages_natively(dispatch_model: Any) -> bool:
    """Whether the dispatched model is served by an Anthropic Messages API of its own.

    any-llm answers per model (Bedrock serves only its Claude models natively).
    A bridged model goes through any-llm's Messages-to-Completions conversion,
    which refuses ``betas``. An unknown or unparseable selector answers yes, so
    nothing is stripped on a guess; any-llm then refuses the beta itself.
    """
    if not isinstance(dispatch_model, str) or not dispatch_model:
        return True
    try:
        provider, model = AnyLLM.split_model_provider(dispatch_model)
        return AnyLLM.get_provider_class(provider).serves_messages_natively(model)
    except Exception:  # noqa: BLE001 - any-llm raises its own types for an unknown provider
        return True


def _dispatched_natively(kwargs: dict[str, Any]) -> bool:
    """Whether this call reaches its model's own Messages API, as any-llm will dispatch it.

    Bedrock serves a Claude request with ``output_format`` through the bridge, whatever the model.
    """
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
    """Put the carried end-user identifier in the field this call's provider reads."""
    return with_upstream_user(kwargs, _user_fields)


def _split_client_betas(kwargs: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Take out the betas (and the Messages fields) no provider should see, and say whether MCP's was among them.

    Four never travel. The MCP client capability is the gateway's own, consumed
    here. And every beta is dropped for a model served with no Messages API of
    its own, where any-llm refuses the request outright: a beta names an Anthropic
    feature that model was never going to serve, so forwarding it would make
    a request stop working purely because its model changed, which is the swap
    `auto` exists to keep invisible. ``context_management`` and ``safeguards`` go
    with them, for the same reason: both ask Anthropic to do work on the server,
    and Claude Code sends them on every request.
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
    # any-llm types ``stream`` as ``bool | None``; keep the Anthropic wire
    # contract (a non-nullable boolean defaulting to false) for stable SDK
    # generation.
    stream: bool = False

    # Gateway-internal: identical semantics to ChatCompletionRequest.
    mcp_servers: list[McpServerConfig] | None = None
    # Bounded on the list arm, not the union, so the ceiling caps the number of
    # ids rather than the length of any one value (see `core/sql.MAX_FILTER_VALUES`).
    mcp_server_ids: Annotated[list[uuid.UUID], Field(max_length=MAX_MCP_SERVER_IDS)] | None = None
    guardrails: RequestedGuardrails | None = None
    tools_header: str | None = None
    max_tool_iterations: int | None = Field(default=None, ge=1, le=MAX_TOOL_ITERATIONS_CAP)
    session_label: str | None = Field(default=None, max_length=SESSION_LABEL_MAX_LENGTH, description=SESSION_LABEL_DESC)
    metadata: AnthropicRequestMetadata = None
    # Declared so the published contract carries Anthropic's wire name; the
    # validator below moves it into ``output_format``, so it is never set or forwarded.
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
        """Read Anthropic's ``output_config`` as the ``output_format`` any-llm forwards.

        ``output_config`` (``effort``, ``format``) is the Messages API's wire name, and
        what Claude Code and the Anthropic SDK send; any-llm takes the same object as
        ``output_format`` and sends it on as ``output_config``.
        """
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
    """Whether a web search or fetch result block was minted by this gateway.

    Provenance is the reserved id prefix the gateway mints its ``server_tool_use``
    with (:data:`~gateway.services.tools.SERVER_TOOL_USE_ID_PREFIX`), matched here on the
    ``tool_use_id`` the result carries back. Anthropic issues ``srvtoolu_`` ids of its
    own and cannot produce that prefix, so a provider's blocks survive untouched
    whatever they contain, including a ``max_uses_exceeded`` error from its own capped
    search. Same rule as :func:`_is_gateway_minted_mcp_block`.

    The empty ``encrypted_content`` below is the older signal, kept for search
    transcripts minted before the prefix existed: Anthropic always populates that field with a
    signed blob and the gateway cannot, so hits that all carry an empty value are
    ours. It only recognizes the success shape, which is why the prefix replaced it.
    An empty ``content`` list counts as ours too: that is what a gateway search with
    no usable hits produces, and a provider reporting no results uses the error shape.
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
    """Whether a ``code_execution_tool_result`` block was minted by this gateway.

    Provenance is the reserved ``server_tool_use`` id prefix, as for web search.
    Anthropic's own results, which a caller echoes when the provider ran the
    code, carry ``srvtoolu_`` ids and survive untouched.
    """
    if not isinstance(block, dict) or block.get("type") != "code_execution_tool_result":
        return False
    return str(block.get("tool_use_id") or "").startswith(SERVER_TOOL_USE_ID_PREFIX)


def _code_execution_pair_as_text(use: dict[str, Any] | None, result: dict[str, Any]) -> dict[str, Any]:
    """Fold a gateway-minted code-execution pair into one assistant ``text`` block.

    Unlike a web-search pair, whose hits are already in the transcript, an
    execution's output exists nowhere else, so dropping the pair would make the
    model forget what its code printed on the previous turn. A ``tool_use`` /
    ``tool_result`` rewrite is not available either: ``tool_result`` must open a
    user turn, which would mean splitting the echoed assistant message. A text
    block keeps the code and its output in the model's view in a shape every
    provider accepts.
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
    """Whether ``block`` carries this gateway's reserved MCP activity prefix."""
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
    """Drop this gateway's own server-tool blocks from inbound ``messages``.

    Continuing an Anthropic conversation means echoing the previous assistant turn.
    A gateway-minted ``web_search_tool_result`` carries an ``encrypted_content`` the
    gateway cannot sign, while a gateway-minted MCP pair describes execution the
    internal loop already consumed. Neither should be shipped to a provider on the
    next request. Mirrors ``inference.strip_gateway_minted_items``, but where
    Responses has no way to tell its own minted items from a provider's, here it can:
    both web search and MCP mint an Otari-prefixed call id a provider cannot produce.
    Genuine provider-run pairs therefore round-trip untouched. Each use is removed
    only alongside the result that answers it, matched by ``tool_use_id``, so a
    provider's pair is never split.

    A gateway-minted code-execution pair is not dropped but folded into a text
    block (:func:`_code_execution_pair_as_text`), because its output lives nowhere
    else in the transcript. A web-fetch pair is dropped like a search pair: folding
    it would hand untrusted page text back to the model as its own words.

    A message left with no content is dropped: an empty ``content`` array is rejected
    by the API, and a turn that held nothing but our pair has nothing left to say.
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
        # Two passes: identify our web-search results and our provenance-prefixed
        # MCP uses, then drop each complete pair. A provider's pair matches neither.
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
    """Whether ``block`` is one half of a gateway-minted server-tool pair."""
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
    """An error answered in Anthropic's envelope, with any ``details`` beside its ``type`` and ``message``."""
    error = {**(details or {}), "type": error_type, "message": message}
    return BodyHTTPException(status_code, {"type": "error", "error": error}, headers)


def _validation_message(exc: RequestValidationError) -> str:
    """Each failure as ``field: reason``, never echoing the rejected value."""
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

# Every Anthropic ``error.type`` comes from this table. A bare status reaches it
# through ``ErrorKind.from_status``, so one status cannot be classified two ways.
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
    """``exc`` in the Anthropic error envelope, keeping its status code and headers (a 429's ``Retry-After``).

    One already in the envelope is returned as it is. A string detail becomes the
    message; a dict detail gives its ``message``, and its other fields ride beside it.
    A ``RefusalException``'s fields go at the top of the body, where ``code`` goes.
    """
    if isinstance(exc, BodyHTTPException):
        return exc
    # A walk that skipped every candidate as unpriced sends the pricing gate's 402, which declares its kind.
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

# A failure after the stream committed can only be reported in the SSE error
# event, so its type is what tells a client whether retrying makes sense. Only
# transient upstream conditions are named; every other failure stays the generic
# ``api_error``, and the message is always the gateway's own text, never the
# provider's.
_STREAM_ERROR_MESSAGES = {
    _ERR_OVERLOADED: "The upstream provider is overloaded. Retry the request.",
    _ERR_RATE_LIMIT: "The upstream provider rate limited the request. Retry the request later.",
    _ERR_TIMEOUT: "The upstream provider stopped responding before completing the message. Retry the request.",
}
_INCOMPLETE_STREAM_MESSAGE = "The upstream provider ended the stream before completing the message."


def _reached_message_stop() -> Callable[[Any], bool]:
    """A predicate, for one stream, that holds from its ``message_stop`` on."""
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
    """The transient Anthropic ``error.type`` behind a mid-stream failure, if any.

    Anthropic reports a failure after the stream began as an SSE ``error`` event,
    which its SDK raises as an ``APIStatusError`` whose status is the stream's
    original 200 and whose ``body`` holds the event. The body's type is the
    signal; the status is read only for a provider that failed with a real one.
    A provider whose SDK reads the stream itself (Bedrock's botocore, for one)
    reports a stalled stream as a read timeout, with neither a body nor a status.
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

# What a Messages request carries beside its messages that the provider bills as input.
_BILLED_INPUT_FIELDS = ("system", "tools", "tool_choice", "output_format", "output_config")
_USER_FORBIDDEN = (
    "'metadata.user_id' does not match the authenticated API key's user. "
    "To bill each end user separately, use a service key; to accept it and bill the key's own user, "
    "set the key's mismatched user field option to Always accept (reject_user_mismatch: false)."
)
_PROVIDER_ERROR = "The request could not be completed by the provider"


def _billable_messages_usage(usage: Any) -> GatewayUsage:
    """Use per-iteration totals when Anthropic reports compaction sampling."""
    billable_parts = list(getattr(usage, "iterations", None) or []) or [usage]
    input_tokens = sum((getattr(part, "input_tokens", None) or 0) for part in billable_parts)
    output_tokens = sum((getattr(part, "output_tokens", None) or 0) for part in billable_parts)
    return GatewayUsage(
        prompt_tokens=input_tokens,
        completion_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        cache_read_tokens=sum((getattr(part, "cache_read_input_tokens", None) or 0) for part in billable_parts),
        cache_write_tokens=sum((getattr(part, "cache_creation_input_tokens", None) or 0) for part in billable_parts),
        cache_write_1h_tokens=sum(_cache_write_1h_tokens(part) for part in billable_parts),
        cache_tokens_in_prompt=False,
        reasoning_tokens=getattr(getattr(usage, "output_tokens_details", None), "thinking_tokens", None) or 0,
        provider_web_searches=getattr(getattr(usage, "server_tool_use", None), "web_search_requests", None) or 0,
        service_tier=_served_tier(usage),
        inference_geo=_served_region(usage),
    )


def _messages_stream_usage(event: MessageStreamEvent) -> CompletionUsage | None:
    if isinstance(event, MessageDeltaEvent):
        return None if usage_unreported(event.usage) else _billable_messages_usage(event.usage)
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
                cache_write_tokens=cache_write,
                cache_write_1h_tokens=_cache_write_1h_tokens(usage),
                cache_tokens_in_prompt=False,
                service_tier=_served_tier(usage),
                inference_geo=_served_region(usage),
            )
    return None


def _served_tier(usage: Any) -> str | None:
    """The tier Anthropic says it served the call at, which it reports in ``usage``."""
    tier = getattr(usage, "service_tier", None)
    return tier if isinstance(tier, str) else None


def _served_region(usage: Any) -> str | None:
    """The region Anthropic says it ran the call in, which it reports in ``usage``."""
    region = getattr(usage, "inference_geo", None)
    return region if isinstance(region, str) else None


def _cache_write_1h_tokens(usage: Any) -> int:
    """Read Anthropic's optional 1-hour cache-creation breakdown."""
    cache_creation = getattr(usage, "cache_creation", None)
    return getattr(cache_creation, "ephemeral_1h_input_tokens", 0) or 0


def _requested_cache_write_ttl(*values: Any) -> Literal["5m", "1h"] | None:
    """Return the longest explicitly requested Anthropic cache-write TTL."""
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
    """Anthropic Messages edges of the shared pipeline.

    Provider-call and tool-loop functions are resolved as module globals at
    call time so tests can monkeypatch ``gateway.api.routes.messages.amessages``
    and friends.
    """

    name = Dialect.MESSAGES
    endpoint = USAGE_ENDPOINT
    stream_format: StreamFormat = ANTHROPIC_STREAM_FORMAT
    # A successful non-streaming call without provider usage data skips the
    # usage-log row (only the reservation is settled), matching the wire
    # behavior this endpoint has always had.
    log_success_without_usage = False

    def __init__(self, messages_api: Mapping[str, str] | None = None) -> None:
        # Each provider instance's ``messages_api`` setting, where it has one.
        self._messages_api = dict(messages_api or {})

    def for_instance(self, kwargs: dict[str, Any], instance: str) -> dict[str, Any]:
        """``kwargs`` for a call to ``instance``, marked for its Responses API where it goes through it."""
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
        # Anthropic's own answer to an overload, so its clients back off as they would from Anthropic.
        # The status decides, so another 5xx whose body says overloaded keeps the generic answer.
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
        # Every complete Messages stream ends in ``message_stop``. A non-Anthropic
        # provider reaches here through any-llm's bridge, which emits nothing at all
        # for an upstream that produced no chunks, and a tool-loop round can end the
        # same way after ``message_start`` went out.
        return _reached_message_stop()

    def stream_error_payload(self, exc: BaseException, provider: str | None = None) -> str:
        if isinstance(exc, AnswerRefused):
            # The same type and fields the refusal has as a 403 before the stream commits.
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
        return _billable_messages_usage(result.usage)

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
        # Only pass the lock-in callback when given, so test fakes can mirror each call shape.
        extra: dict[str, Any] = {}
        if on_first_response is not None:
            extra["on_first_response"] = on_first_response
        if use_budget is not None:
            extra["use_budget"] = use_budget
        if round_gate is not None:
            extra["round_gate"] = round_gate
        if native_tools:
            extra["native_tools"] = native_tools
        if container is not None:
            extra["container"] = container
        provider_kwargs, _ = _split_client_betas(_with_upstream_user(kwargs))
        if native_capture is not None:
            extra["native_capture"] = native_capture
        return await anthropic_tool_loop(
            completion_kwargs=provider_kwargs,
            pool=pool,
            max_iterations=max_iterations,
            **extra,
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
        extra: dict[str, Any] = {}
        if rounds is not None:
            extra["rounds"] = rounds
        if on_first_response is not None:
            extra["on_first_response"] = on_first_response
        if emit_native_mcp:
            extra["emit_native_mcp"] = True
        if use_budget is not None:
            extra["use_budget"] = use_budget
        if round_gate is not None:
            extra["round_gate"] = round_gate
        if native_tools:
            extra["native_tools"] = native_tools
        if container is not None:
            extra["container"] = container
        if native_capture is not None:
            extra["native_capture"] = native_capture
        return anthropic_tool_loop_stream(
            completion_kwargs=provider_kwargs,
            pool=pool,
            max_iterations=max_iterations,
            **extra,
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
    """The adapter for a request under ``config``: the shared one unless an instance set ``messages_api``."""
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

    # Remove replayed gateway-owned activity before admission derives prompt
    # size. Waiting until request_fields are built below would reserve against
    # result content that never reaches the provider and can falsely reject or
    # overcharge the request. Provenance comes from each block, so this is
    # independent of whether the current request enables the same tool again.
    request.messages = _strip_gateway_minted_blocks(request.messages)
    if (typed_tools := with_typed_code_execution_tool(request.tools)) is not request.tools:
        request.tools = typed_tools

    # Uploads the normalizer found for the code-execution sandbox, handed to the
    # sandbox session once the billed user and workspace are resolved.
    sandbox_inputs: list[StagedFile] = []
    # Uploads a container_upload block names for the provider's own container.
    # Each candidate is sent copies in its own account, made as it is dispatched.
    container_inputs: list[StagedFile] = []

    def _prompt_chars() -> int:
        return prompt_chars(request.messages) + billed_input_chars(request, _BILLED_INPUT_FIELDS)

    async def _normalize(target: NormalizationTarget) -> tuple[int, CompletionUsage | None]:
        # Resolve uploaded file/image blocks into the Anthropic wire payload
        # before the cost estimate. A no-op when the request has no attachments.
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
            ),
            provider_container=provider_container_requested(
                request.tools,
                config=config,
                providers=target.candidate_providers,
                dialect=adapter.name,
                code_execution_header=code_execution_header,
                workspace_executor=target.workspace_executor,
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
        # Anthropic's own field, which is where an Anthropic SDK puts the id it
        # read off the last response. Resolved at admission against this caller's
        # leases; the provider never sees it when the sandbox runs the code.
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
        # Strip gateway-internal fields, convert any caller-supplied OpenAI-shaped
        # tools to Anthropic shape so a mixed list works.
        fields = _strip_gateway_fields(
            request.model_dump(exclude_unset=True),
            tools_extracted=tools.tools_extracted,
            remaining_user_tools=tools.remaining_user_tools,
            web_search_declared_name=tools.web_search_declared_name,
        )
        # Only ``user_id`` means anything to a provider here, and the identifier replaces it.
        fields.pop("metadata", None)
        fields.update(conversation_cache_key(raw_request.headers, session_label=request.session_label))
        scope_prompt_cache_key(fields, ctx)
        scope_prompt_cache_key(fields, ctx, field=CONVERSATION_CACHE_KEY_FIELD)
        bind_upstream_user(fields, ctx.upstream_user, overrides=config.model_end_user_fields)
        if fields.get("tools"):
            fields["tools"] = openai_to_anthropic_tools(fields["tools"])
        if tools.use_sandbox:
            # ``container`` is the gateway's to honor when the sandbox runs the code:
            # admission has already resolved it against this caller's leases, or
            # refused the request. Forwarding it would ask the provider to attach a
            # container no tool call will reach. ``prepare_gateway_tools`` either
            # claimed the provider-native declaration or refused the request, so no
            # provider tool survives alongside the sandbox and dropping it here cannot
            # strand a container the provider would have used.
            fields.pop("container", None)
            if container_inputs:
                # This candidate's sandbox holds the files the others' containers are sent copies of.
                fields["messages"] = stage_container_blocks(fields["messages"], sandbox_inputs)
        elif gateway_container_value(fields.get("container")) is not None:
            # Otari's own ``auto``, there for the candidates whose code the sandbox runs.
            fields.pop("container")
        return fields

    request_fields = tool_ctx.build_request_fields(_request_fields)

    prepare_kwargs = None
    if container_inputs:
        pepper = config.provider_account_pepper
        if files is None or pepper is None:
            # The blocks still name Otari's files, which no provider account holds.
            await release_reservation(ctx)
            raise domain_error(adapter, ProviderUploadFailedError())
        prepare_kwargs = container_copies_step(
            files=files,
            inputs=container_inputs,
            accounts=ProviderAccounts(pepper=pepper, workspace_id=ctx.workspace_id),
            render=partial(domain_error, adapter),
        )

    # ------------------------------------------------------------------
    # Streaming path
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Non-streaming path
    # ------------------------------------------------------------------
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


# Input tokens are approximated as ``chars / 4``, because the gateway has no tokenizer.
# The count rounds up, so a caller that gauges context-window headroom stays inside the limit.
_CHARS_PER_TOKEN = 4


def _estimate_input_tokens(request: CountTokensRequest) -> int:
    """Approximate the prompt's input-token count from its serialized length.

    Each inline image in a message counts at a fixed allowance rather than at its encoded length.
    """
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
    # No session cookie here either, for the reason the completions path
    # gives (`_pipeline.resolve_request_context`): this counts tokens for
    # the plane a cookie may not reach, so it must not report on one.
    await verify_api_key_or_master_key(raw_request, db, config)

    return CountTokensResponse(input_tokens=_estimate_input_tokens(request))
