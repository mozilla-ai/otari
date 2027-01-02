import json
import uuid
from collections.abc import AsyncIterator, Callable, Mapping
from typing import Annotated, Any

from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionChunk,
    CompletionParams,
    CompletionUsage,
)
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import Field, PrivateAttr, field_validator, model_validator
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import (
    BillingPortDep,
    ModelProviderPortDep,
    OptionalFileServiceDep,
    ToolPorts,
    ToolPortsDep,
    build_sandbox_container_registry,
    build_sandbox_file_bridge,
    get_config,
    get_db,
    get_log_writer,
    get_unit_of_work,
)
from gateway.api.error_body import answers_in_openai_errors
from gateway.api.key_scopes import key_scope, may_read_files
from gateway.api.routes._guardrail_targets import chat_targets
from gateway.api.routes._helpers import (
    USER_MISMATCH_METADATA_DETAIL,
    InferenceBodyLimitRoute,
    billed_input_chars,
    opening_digest,
    requested_cache_write_ttl,
    routing_signal,
    with_retry_hint,
)
from gateway.api.routes._idempotency import IdempotencyGuard, IdempotencyGuardDep, IdempotentReplay
from gateway.api.routes._normalize import normalize_request_messages, sandbox_requested
from gateway.api.routes._pipeline import (
    DeclaredTools,
    ToolBackends,
    ToolContext,
    log_usage,
    prepare_gateway_tools,
    resolve_dispatch_provider,
    resolve_request_context,
    run_non_stream,
    run_single_attempt_stream,
    scope_prompt_cache_key,
)
from gateway.api.routes._request_tags import RequestMetadata, RequestTagsHeader, resolved_tags
from gateway.api.routes._schema_derive import SESSION_LABEL_DESC, SESSION_LABEL_MAX_LENGTH, derive_request_base
from gateway.api.routes._tools import _strip_gateway_fields
from gateway.core.config import GatewayConfig
from gateway.core.error_codes import ErrorKind
from gateway.core.unit_of_work import UnitOfWork
from gateway.core.usage import (
    GatewayUsage,
    cache_write_1h_tokens_of,
    image_output_tokens_of,
    provider_web_searches_of,
    reasoning_tokens_of,
)
from gateway.log_config import logger
from gateway.models.guardrails import RequestedGuardrails
from gateway.models.mcp import MAX_MCP_SERVER_IDS, McpServerConfig
from gateway.models.usage import PLAYGROUND_USAGE_ENDPOINT
from gateway.ports.billing_port import BillingPort
from gateway.ports.model_provider_port import ModelProviderPort
from gateway.provider_fields import surface_provider_fields
from gateway.schemas.inference import SettledCost
from gateway.services.files import FileService, StagedFile
from gateway.services.inference import (
    InvocationClassifier,
    UpstreamFailure,
    bind_upstream_user,
    chat_user_fields,
    is_chat_stream_cost_carrier,
    provider_failure,
    require_choices,
    with_upstream_user,
)
from gateway.services.log_writer import LogWriter
from gateway.services.mcp_loop import (
    MAX_TOOL_ITERATIONS_CAP,
    LoopRounds,
    RoundGate,
    ToolBackend,
    inject_purpose_hints,
    mcp_tool_loop,
    mcp_tool_loop_stream,
    prompt_chars,
    reports_tool_activity,
)
from gateway.services.pricing import PriceFacts
from gateway.services.provider_kwargs import apply_endpoint_defaults, with_request_fields
from gateway.services.providers import acompletion
from gateway.services.tools import (
    CODE_EXECUTION_HEADER,
    WEB_FETCH_HEADER,
    WEB_SEARCH_HEADER,
    Dialect,
    ToolUseBudget,
    provider_attempt_kwargs,
    with_typed_code_execution_tool,
    without_otari_tool_calls,
)
from gateway.services.traces import NativeToolCapture, read_context, read_turn
from gateway.streaming import OPENAI_STREAM_FORMAT, StreamFormat, openai_error_event
from gateway.types.attempt import Attempt
from gateway.types.key_scope import KeyScope
from gateway.types.normalization_target import NormalizationTarget
from gateway.types.session_principal import SessionPrincipal

router = APIRouter(prefix="/chat", tags=["chat"], route_class=InferenceBodyLimitRoute)

# An identifier, not a URL: it stays as is so new usage rows compare with old ones.
USAGE_ENDPOINT = "/v1/chat/completions"

_ROLES_WITH_CONTENT = frozenset({"system", "developer", "user"})

__all__ = [
    "ChatCompletionRequest",
    "chat_completions",
    "log_usage",
    "router",
    "run_chat_completion",
]


class ChatCompletionRequest(derive_request_base(CompletionParams)):  # type: ignore[misc]
    # Extras stay off the model so model_dump never carries one (a caller's api_key would override
    # the gateway's).
    """OpenAI-compatible chat completion request.

    The completion-param fields are derived from any-llm's ``CompletionParams``
    (see ``_schema_derive``) so the schema cannot silently drop a param any-llm
    forwards. Fields below either tighten a derived field (``messages``,
    ``response_format``), add gateway-internal behavior (``mcp_servers``,
    ``mcp_server_ids``, ``guardrails``, ``tools_header``,
    ``max_tool_iterations``) that is stripped before the request is forwarded
    upstream, or restate a derived field unchanged to document it
    (``max_completion_tokens``), which is only worth doing where the wire
    contract is not guessable from the field itself.
    """

    _extra_fields: dict[str, Any] = PrivateAttr(default_factory=dict)

    messages: list[dict[str, Any]] = Field(min_length=1)
    response_format: dict[str, Any] | None = None
    # any-llm types stream as bool | None; the OpenAI wire contract is a non-nullable boolean.
    stream: bool = False
    max_completion_tokens: int | None = Field(
        default=None,
        description=(
            "Upper bound on generated tokens. OpenAI's current name for the cap `max_tokens` "
            "used to carry; either field is accepted, and this one wins when a request sends both."
        ),
    )

    @field_validator("messages")
    @classmethod
    def validate_message_structure(cls, v: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Mistral's SDK validates message content before sending, so a malformed message surfaced
        as a 502 without this.
        """
        for i, message in enumerate(v):
            if "role" not in message:
                msg = f"messages[{i}]: 'role' is required"
                raise ValueError(msg)
            if not isinstance(message["role"], str) or message["role"] not in _ROLES_WITH_CONTENT:
                continue
            content = message.get("content")
            if not isinstance(content, str) and not (
                isinstance(content, list) and all(isinstance(part, dict) for part in content)
            ):
                msg = f"messages[{i}]: 'content' must be a string or a list of content parts"
                raise ValueError(msg)
        return v

    mcp_servers: list[McpServerConfig] | None = None
    # Bounded on the list arm so the ceiling caps the id count, not the length of one value.
    mcp_server_ids: Annotated[list[uuid.UUID], Field(max_length=MAX_MCP_SERVER_IDS)] | None = None
    guardrails: RequestedGuardrails | None = None
    tools_header: str | None = Field(
        default=None,
        max_length=4000,
        description=(
            "Optional override for the lead-in that the gateway prepends before the "
            "per-tool hint block in the system message. Useful for expressing "
            "global tool-selection policy (e.g. 'prefer MCP tools over code_execution'). "
            "Falls back to OTARI_TOOLS_HEADER env, then to the built-in default."
        ),
    )
    max_tool_iterations: int | None = Field(default=None, ge=1, le=MAX_TOOL_ITERATIONS_CAP)
    session_label: str | None = Field(default=None, max_length=SESSION_LABEL_MAX_LENGTH, description=SESSION_LABEL_DESC)
    # Absent from CompletionParams; the provider gets a digest (bind_upstream_user), never the
    # caller's value.
    safety_identifier: str | None = Field(
        default=None,
        description=(
            "A stable identifier for the end user behind the request, used as the tag the provider's "
            "end-user identifier is derived from. Wins over `user` for that, and is never sent upstream. "
            "The dashboard's Playground ignores it."
        ),
    )
    # Read for request tags and never forwarded, since providers other than OpenAI would reject it.
    metadata: RequestMetadata = None

    @model_validator(mode="wrap")
    @classmethod
    def _set_extra_fields_aside(cls, data: Any, handler: Any) -> "ChatCompletionRequest":
        request: ChatCompletionRequest = handler(data)
        if isinstance(data, dict):
            request._extra_fields = {name: value for name, value in data.items() if name not in cls.model_fields}
        return request

    @property
    def extra_fields(self) -> dict[str, Any]:
        return dict(self._extra_fields)


def _every_choice_finishes() -> Callable[[ChatCompletionChunk], bool]:
    seen: set[int] = set()
    finished: set[int] = set()

    def completes(chunk: ChatCompletionChunk) -> bool:
        for choice in chunk.choices or ():
            seen.add(choice.index)
            if choice.finish_reason:
                finished.add(choice.index)
        return bool(finished) and seen <= finished

    return completes


def _without_nulls(obj: ChatCompletion | ChatCompletionChunk) -> dict[str, Any]:
    """OpenAI-required nulls stay: finish_reason, logprobs, message.content and message.refusal on a
    completion's choices.
    """
    body = surface_provider_fields(obj).model_dump(mode="json", exclude_none=True)
    for choice in body["choices"]:
        choice.setdefault("finish_reason", None)
        if (message := choice.get("message")) is not None:
            choice.setdefault("logprobs", None)
            message.setdefault("content", None)
            message.setdefault("refusal", None)
    return body


class _ChatAdapter:
    """Provider-call and tool-loop functions are module globals at call time so tests can
    monkeypatch gateway.api.routes.chat.
    """

    name = Dialect.CHAT
    stream_format: StreamFormat = OPENAI_STREAM_FORMAT
    log_success_without_usage = True

    def __init__(self, endpoint: str = USAGE_ENDPOINT, *, forwards_usage_chunk: bool = True) -> None:
        self.endpoint = endpoint
        self.forwards_usage_chunk = forwards_usage_chunk

    def for_stream_options(self, stream_options: dict[str, Any] | None) -> "_ChatAdapter":
        """The provider is asked for the usage chunk regardless because the stream is billed on it."""
        if stream_options is None or stream_options.get("include_usage"):
            return self
        return _ChatAdapter(self.endpoint, forwards_usage_chunk=False)

    def error(
        self,
        status_code: int,
        message: str,
        kind: ErrorKind = ErrorKind.API,
        headers: dict[str, str] | None = None,
    ) -> HTTPException:
        return HTTPException(status_code=status_code, detail=message, headers=headers)

    def provider_error(self, exc: BaseException, model: str | None = None) -> HTTPException:
        failure = UpstreamFailure(exc, model=model)
        mapping = failure.mapping
        if mapping is not None:
            return HTTPException(
                status_code=mapping.status_code,
                detail=mapping.detail,
                headers=with_retry_hint(exc, mapping.status_code, failure.headers),
            )
        return HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=failure.unclassified_detail(),
            headers=with_retry_hint(exc, status.HTTP_502_BAD_GATEWAY, None),
        )

    def stream_completion(self) -> Callable[[Any], bool] | None:
        return _every_choice_finishes()

    def stream_error_payload(self, exc: BaseException, provider: str | None = None) -> str:
        failure = provider_failure(exc, provider)
        upstream = UpstreamFailure(exc)
        return openai_error_event(
            self.stream_format,
            upstream.stream_code,
            upstream.stream_message,
            failure.as_dict() if failure is not None else None,
        )

    def format_chunk(self, chunk: ChatCompletionChunk) -> str:
        if not self.forwards_usage_chunk and chunk.usage is not None and not chunk.choices:
            return ""
        return f"data: {json.dumps(_without_nulls(chunk), separators=(',', ':'))}\n\n"

    def extract_stream_usage(self, chunk: ChatCompletionChunk) -> CompletionUsage | None:
        if not chunk.usage:
            return None
        details = chunk.usage.prompt_tokens_details
        fields = GatewayUsage.external_extras(chunk.usage)
        fields.update(
            prompt_tokens=chunk.usage.prompt_tokens or 0,
            completion_tokens=chunk.usage.completion_tokens or 0,
            total_tokens=chunk.usage.total_tokens or 0,
            prompt_tokens_details=details,
            cache_read_tokens=(details.cached_tokens or 0) if details is not None else 0,
            cache_read_tokens_reported=details is not None and details.cached_tokens is not None,
            cache_write_tokens=(details.cache_write_tokens or 0) if details is not None else 0,
            cache_write_1h_tokens=cache_write_1h_tokens_of(chunk.usage),
            reasoning_tokens=reasoning_tokens_of(chunk.usage),
            image_output_tokens=image_output_tokens_of(chunk.usage),
            provider_web_searches=provider_web_searches_of(chunk.usage),
            service_tier=chunk.service_tier,
            inference_geo=chunk.usage.inference_geo,
        )
        return GatewayUsage(**fields)

    def extract_usage(self, result: ChatCompletion) -> CompletionUsage | None:
        if result.usage is None:
            return None
        return GatewayUsage.from_completion_usage(result.usage, service_tier=result.service_tier)

    def attach_cost(
        self,
        value: ChatCompletion | ChatCompletionChunk,
        settlement: SettledCost,
    ) -> bool:
        if value.usage is None:
            return False
        value.usage = value.usage.model_copy(update=settlement.usage_fields())
        return True

    def is_stream_cost_carrier(self, chunk: ChatCompletionChunk) -> bool:
        return is_chat_stream_cost_carrier(chunk)

    async def call_provider(
        self, kwargs: dict[str, Any], *, native_capture: NativeToolCapture | None = None
    ) -> ChatCompletion:
        completion: ChatCompletion = await acompletion(**_with_upstream_user(kwargs))  # type: ignore[assignment]
        if native_capture is not None:
            native_capture.observe(completion)
        return require_choices(completion)

    async def open_provider_stream(
        self, kwargs: dict[str, Any], *, native_capture: NativeToolCapture | None = None
    ) -> AsyncIterator[ChatCompletionChunk]:
        return await acompletion(**_with_upstream_user(kwargs))  # type: ignore[return-value]

    def prepare_stream_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        # The usage chunk is what the stream is billed on, so it is asked for whatever the caller sent.
        kwargs["stream_options"] = {**(kwargs.get("stream_options") or {}), "include_usage": True}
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
        native_capture: NativeToolCapture | None = None,
    ) -> ChatCompletion:
        return await mcp_tool_loop(
            completion_kwargs=_with_upstream_user(kwargs),
            pool=pool,
            max_iterations=max_iterations,
            on_first_response=on_first_response,
            use_budget=use_budget,
            round_gate=round_gate,
            native_tools=native_tools,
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
        rounds: LoopRounds | None = None,
        on_first_response: Callable[[], None] | None = None,
        native_capture: NativeToolCapture | None = None,
    ) -> AsyncIterator[ChatCompletionChunk]:
        return mcp_tool_loop_stream(
            completion_kwargs=_with_upstream_user(kwargs),
            pool=pool,
            max_iterations=max_iterations,
            rounds=rounds,
            on_first_response=on_first_response,
            use_budget=use_budget,
            round_gate=round_gate,
            native_tools=native_tools,
            emit_activity=reports_tool_activity(self.endpoint),
            native_capture=native_capture,
        )

    def inject_hints(
        self,
        kwargs: dict[str, Any],
        hints: list[tuple[str, str]],
        *,
        header: str | None,
    ) -> dict[str, Any]:
        return {
            **kwargs,
            "messages": inject_purpose_hints(kwargs["messages"], hints, header=header),
        }

    def local_attempt_kwargs(
        self,
        attempt: Attempt,
        base_request_fields: dict[str, Any],
    ) -> dict[str, Any]:
        return provider_attempt_kwargs(attempt.call_kwargs(base_request_fields))


def _user_fields(kwargs: dict[str, Any], identifier: str, overrides: Mapping[str, str] | None) -> dict[str, Any]:
    implementation, _, model = str(kwargs.get("model", "")).partition(":")
    return chat_user_fields(implementation, identifier, model=model, overrides=overrides)


def _with_upstream_user(kwargs: dict[str, Any]) -> dict[str, Any]:
    return with_upstream_user(kwargs, _user_fields)


_ADAPTER = _ChatAdapter()
_PLAYGROUND_ADAPTER = _ChatAdapter(PLAYGROUND_USAGE_ENDPOINT)


def _effective_output_cap(max_tokens: int | None, max_completion_tokens: int | None) -> int | None:
    """any-llm remaps max_tokens to max_completion_tokens, so folding into max_tokens is lossless;
    when both are sent, max_completion_tokens wins.
    """
    if max_completion_tokens is None:
        return max_tokens
    if max_tokens is not None and max_tokens != max_completion_tokens:
        logger.warning(
            "Request sent both output caps; using max_completion_tokens=%s and ignoring max_tokens=%s",
            max_completion_tokens,
            max_tokens,
        )
    return max_completion_tokens


_BILLED_INPUT_FIELDS = ("tools", "tool_choice", "response_format", "functions", "function_call")


_MASTER_KEY_USER_REQUIRED = "When using master key, 'user' field is required in request body"


@router.post("/completions", response_model=None, openapi_extra=key_scope(KeyScope.INFERENCE_RUN))
@answers_in_openai_errors
async def chat_completions(
    raw_request: Request,
    response: Response,
    request: ChatCompletionRequest,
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
    """OpenAI-compatible chat completions endpoint.

    Supports both streaming and non-streaming responses.
    Handles reasoning content from otari providers.

    Authentication modes:
    - Master key: the ``user`` field is required and may name any existing user.
    - API key: usage and spend bind to the key's own user; a ``user`` naming a
      different user is rejected with 403, or ignored when ``reject_user_mismatch`` is off.
    - Service key: a ``user`` other than the key's own names one of its end users.
    """
    return await run_chat_completion(
        raw_request=raw_request,
        response=response,
        request=request,
        db=db,
        uow=uow,
        files=files,
        config=config,
        log_writer=log_writer,
        model_provider=model_provider,
        billing=billing,
        tool_ports=tool_ports,
        idempotency=idempotency,
        tags_header=tags_header,
    )


async def run_chat_completion(
    *,
    raw_request: Request,
    response: Response,
    request: ChatCompletionRequest,
    db: AsyncSession,
    uow: UnitOfWork,
    files: FileService | None,
    config: GatewayConfig,
    log_writer: LogWriter,
    model_provider: ModelProviderPort,
    billing: BillingPort,
    tool_ports: ToolPorts,
    session_principal: SessionPrincipal | None = None,
    idempotency: IdempotencyGuard | None = None,
    tags_header: str | None = None,
) -> dict[str, Any] | Response:
    """``session_principal`` may only be set by a route that authenticated a session and proved
    membership of the workspace it bills.
    """
    adapter = (_PLAYGROUND_ADAPTER if session_principal is not None else _ADAPTER).for_stream_options(
        request.stream_options
    )
    if not request.model.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid request: model is required",
        )

    # A provider rejects the stored web tool call report, so it is stripped before admission sizes
    # the prompt.
    request.messages = without_otari_tool_calls(request.messages)
    if (typed_tools := with_typed_code_execution_tool(request.tools)) is not request.tools:
        request.tools = typed_tools

    sandbox_inputs: list[StagedFile] = []

    def _prompt_chars() -> int:
        return prompt_chars(request.messages) + billed_input_chars(request, _BILLED_INPUT_FIELDS)

    async def _normalize(target: NormalizationTarget) -> tuple[int, CompletionUsage | None]:
        request.messages, stats = await normalize_request_messages(
            request.messages,
            fmt="openai",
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
                code_execution_header=raw_request.headers.get(CODE_EXECUTION_HEADER),
                workspace_executor=target.workspace_executor,
            ),
        )
        sandbox_inputs.extend(stats.sandbox_inputs)
        return _prompt_chars(), stats.vision_usage()

    output_cap = _effective_output_cap(request.max_tokens, request.max_completion_tokens)

    declared = DeclaredTools(
        guardrails=request.guardrails,
        guardrail_targets=lambda: chat_targets(request.messages),
        tools=request.tools,
        mcp_servers=request.mcp_servers,
        mcp_server_ids=request.mcp_server_ids,
        max_tool_iterations=request.max_tool_iterations,
        tools_header=request.tools_header,
        code_execution_header=raw_request.headers.get(CODE_EXECUTION_HEADER),
        web_fetch_header=raw_request.headers.get(WEB_FETCH_HEADER),
        web_search_header=raw_request.headers.get(WEB_SEARCH_HEADER),
    )

    try:
        ctx = await resolve_request_context(
            adapter=adapter,
            raw_request=raw_request,
            response=response,
            db=db,
            uow=uow,
            config=config,
            log_writer=log_writer,
            model=request.model,
            user_id_from_request=request.user,
            safety_identifier=request.safety_identifier,
            price_facts=PriceFacts(service_tier=request.service_tier),
            estimate_prompt_chars=_prompt_chars(),
            estimate_max_output_tokens=output_cap,
            estimate_choices=max(request.n or 1, 1),
            estimate_cache_write_ttl=requested_cache_write_ttl(request.messages, request.tools),
            master_key_user_required_detail=_MASTER_KEY_USER_REQUIRED,
            user_forbidden_detail=USER_MISMATCH_METADATA_DETAIL,
            session_principal=session_principal,
            streaming=bool(request.stream),
            routing_signal=lambda: routing_signal(
                raw_request,
                prompt_cache_key=request.prompt_cache_key,
                opening=opening_digest(None, request.messages),
            ),
            normalize_messages=_normalize,
            declared=declared,
            code_execution_policies=tool_ports.code_execution_policy,
            model_provider=model_provider,
            idempotency=None if request.stream else idempotency,
            tags=resolved_tags(tags_header, request.metadata),
            turn=read_turn("chat", request.messages),
            context=lambda: read_context("chat", request.messages, tools=request.tools),
            session_label=request.session_label,
            billing=billing if session_principal is None else None,
            invocation=lambda: InvocationClassifier.classify(
                {**request.model_dump(exclude_unset=True), **request.extra_fields},
                operation=adapter.endpoint,
                choices=request.n or 1,
                declares_tools=declared.declares_any(),
                dialect="chat",
            ),
        )
    except IdempotentReplay as replay:
        return replay.response()
    ctx.request_extras = request.extra_fields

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
        scope_prompt_cache_key(fields, ctx)
        bind_upstream_user(fields, ctx.upstream_user, overrides=config.model_end_user_fields)
        # Popped unconditionally so exactly one cap spelling reaches the provider, whether the
        # caller sent a value or an explicit null.
        fields.pop("max_completion_tokens", None)
        if output_cap is not None:
            fields["max_tokens"] = output_cap
        return fields

    request_fields = tool_ctx.build_request_fields(_request_fields)

    # Mid-stream failover after the first chunk is out of scope: later errors propagate to the
    # client.
    if request.stream:
        resolved = await resolve_dispatch_provider(
            ctx, config, ctx.selector, adapter=adapter, model_provider=model_provider, billing=billing
        )
        call_kwargs = provider_attempt_kwargs(
            apply_endpoint_defaults(
                {
                    **resolved.kwargs,
                    **with_request_fields(config, resolved.instance, request_fields, ctx.request_extras),
                    "model": resolved.dispatch_model,
                },
                resolved,
            )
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
            response=response,
        )

    resolved = await resolve_dispatch_provider(
        ctx, config, ctx.selector, adapter=adapter, model_provider=model_provider, billing=billing
    )
    call_kwargs = provider_attempt_kwargs(
        apply_endpoint_defaults(
            {
                **resolved.kwargs,
                **with_request_fields(config, resolved.instance, request_fields, ctx.request_extras),
                "model": resolved.dispatch_model,
            },
            resolved,
        )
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
    )
    body = _without_nulls(result)
    if idempotency is not None:
        await idempotency.complete(body, response)
    return body
