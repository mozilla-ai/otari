import json
import uuid
from collections.abc import AsyncIterator, Callable
from functools import partial
from typing import Annotated, Any

from any_llm import LLMProvider
from any_llm.types.completion import CompletionUsage
from any_llm.types.responses import Response as ResponsesResponse
from any_llm.types.responses import ResponsesParams, ResponseStreamEvent
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi import Response as FastAPIResponse
from openai.types.responses import ResponseUsage
from openresponses_types.types import Usage as OpenResponsesUsage
from pydantic import ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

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
)
from gateway.api.deps.vector_stores import VectorStoreServiceDep, get_vector_database_opener
from gateway.api.error_body import answers_in_openai_errors
from gateway.api.key_scopes import key_scope, may_read_files
from gateway.api.routes._file_search_tool import RouteFileSearch, file_search_request_fields
from gateway.api.routes._guardrail_targets import responses_targets
from gateway.api.routes._helpers import (
    USER_MISMATCH_METADATA_DETAIL,
    InferenceBodyLimitRoute,
    billed_input_chars,
    opening_digest,
    routing_signal,
    with_retry_hint,
)
from gateway.api.routes._idempotency import IdempotencyGuardDep, IdempotentReplay
from gateway.api.routes._normalize import (
    interpreter_copies_step,
    interpreter_file_ids,
    normalize_request_messages,
    resolve_interpreter_files,
    sandbox_requested,
)
from gateway.api.routes._pipeline import (
    DeclaredTools,
    ToolBackends,
    ToolContext,
    claim_deferred_sponsorship,
    domain_error,
    names_stored_provider_state,
    prepare_gateway_tools,
    release_reservation,
    resolve_dispatch_provider,
    resolve_request_context,
    run_non_stream,
    run_single_attempt_stream,
    scope_prompt_cache_key,
)
from gateway.api.routes._recall import responses_recall_context, responses_recall_query, responses_with_recall
from gateway.api.routes._request_tags import RequestMetadata, RequestTagsHeader, forwarded_metadata, resolved_tags
from gateway.api.routes._schema_derive import SESSION_LABEL_DESC, SESSION_LABEL_MAX_LENGTH, derive_request_base
from gateway.api.routes._tools import _strip_gateway_fields
from gateway.api.routes._unavailable_files import report_unavailable_files
from gateway.core.config import MEMORY_HEADER, GatewayConfig
from gateway.core.error_codes import ErrorKind
from gateway.core.unit_of_work import UnitOfWork
from gateway.core.usage import GatewayUsage, folded_code_sessions
from gateway.models.guardrails import RequestedGuardrails
from gateway.models.mcp import MAX_MCP_SERVER_IDS, McpServerConfig
from gateway.schemas.inference import SettledCost
from gateway.services.files import StagedFile
from gateway.services.inference import (
    OMIT_REASONING_EFFORT_HEADER,
    InvocationClassifier,
    UpstreamFailure,
    apply_reasoning_preference,
    bind_upstream_user,
    call_responses,
    provider_failure,
    responses_user_fields,
    serves_responses,
    strip_gateway_minted_items,
    with_upstream_user,
)
from gateway.services.log_writer import LogWriter
from gateway.services.mcp_loop import LoopRounds, RoundGate, ToolBackend, prompt_chars
from gateway.services.mcp_loop_responses import (
    MAX_TOOL_ITERATIONS_CAP,
    responses_tool_loop,
    responses_tool_loop_stream,
)
from gateway.services.pricing import PriceFacts
from gateway.services.provider_kwargs import ProviderAccounts, apply_endpoint_defaults
from gateway.services.providers import aresponses
from gateway.services.tool_format import inject_purpose_hints_responses, openai_to_responses_tools
from gateway.services.tools import (
    CODE_EXECUTION_HEADER,
    WEB_FETCH_HEADER,
    WEB_SEARCH_HEADER,
    Dialect,
    ToolUseBudget,
    adjust_omitted_search_choice,
    provider_code_containers,
    provider_web_searches,
    responses_search_defaults,
)
from gateway.services.traces import NativeToolCapture, read_context, read_turn
from gateway.services.vector_stores import VectorDatabaseOpener
from gateway.streaming import RESPONSES_STREAM_FORMAT, RESPONSES_TERMINAL_EVENTS, StreamFormat, openai_error_event
from gateway.types.attempt import Attempt
from gateway.types.key_scope import KeyScope
from gateway.types.normalization_target import NormalizationTarget

router = APIRouter(tags=["responses"], route_class=InferenceBodyLimitRoute)

USAGE_ENDPOINT = "/v1/responses"

_MASTER_KEY_USER_REQUIRED = "When using master key, 'user' field is required in request body"

_BILLED_INPUT_FIELDS = ("instructions", "tools", "tool_choice", "text", "response_format")
_STORED_INPUT_FIELDS = ("previous_response_id", "conversation", "prompt")
_CODEX_CLIENT_METADATA_FIELD = "client_metadata"
_CODEX_INPUT_METADATA_FIELD = "internal_chat_message_metadata_passthrough"
_CODEX_EXTRA_BODY_FIELD = "_codex_extra_body"


class ResponsesRequest(derive_request_base(ResponsesParams)):  # type: ignore[misc]
    """OpenAI Responses API-compatible request.

    The wire fields are derived from any-llm's ``ResponsesParams`` (see
    ``_schema_derive``) so the schema cannot silently drop a param any-llm
    forwards. Gateway-internal fields (``mcp_servers``, ``mcp_server_ids``,
    ``guardrails``, ``tools_header``, ``max_tool_iterations``) opt the request
    into gateway-managed MCP / sandbox / web_search / guardrails without
    changing the upstream wire shape. They're stripped before the request is
    forwarded.
    """

    model_config = ConfigDict(extra="allow")

    # any-llm types input as a large union; the gateway keeps loose Any (still required), and
    # response_format only carries the dict form.
    input: Any
    response_format: dict[str, Any] | None = None
    # any-llm types stream as bool | None; the OpenAI Responses wire contract is a non-nullable
    # boolean.
    stream: bool = False

    mcp_servers: list[McpServerConfig] | None = None
    # Bounded on the list arm so the ceiling caps the id count, not the length of one value.
    mcp_server_ids: Annotated[list[uuid.UUID], Field(max_length=MAX_MCP_SERVER_IDS)] | None = None
    guardrails: RequestedGuardrails | None = None
    tools_header: str | None = None
    max_tool_iterations: int | None = Field(default=None, ge=1, le=MAX_TOOL_ITERATIONS_CAP)
    session_label: str | None = Field(default=None, max_length=SESSION_LABEL_MAX_LENGTH, description=SESSION_LABEL_DESC)
    metadata: RequestMetadata = None


def _split_codex_input_metadata(value: Any) -> tuple[Any, bool]:
    """any-llm validates Responses input against public OpenAI item shapes, so Codex metadata is
    stripped and restored via the SDK's raw-body extension.
    """
    if isinstance(value, list):
        cleaned_items: list[Any] | None = None
        for index, item in enumerate(value):
            cleaned_item, item_changed = _split_codex_input_metadata(item)
            if item_changed:
                if cleaned_items is None:
                    cleaned_items = list(value)
                cleaned_items[index] = cleaned_item
        return (cleaned_items if cleaned_items is not None else value), cleaned_items is not None
    if isinstance(value, dict):
        cleaned_fields: dict[str, Any] | None = None
        for key, item in value.items():
            if key == _CODEX_INPUT_METADATA_FIELD:
                if cleaned_fields is None:
                    cleaned_fields = dict(value)
                cleaned_fields.pop(key)
                continue
            cleaned_item, item_changed = _split_codex_input_metadata(item)
            if item_changed:
                if cleaned_fields is None:
                    cleaned_fields = dict(value)
                cleaned_fields[key] = cleaned_item
        return (cleaned_fields if cleaned_fields is not None else value), cleaned_fields is not None
    return value, False


def _codex_extra_body(input_data: Any, client_metadata: Any | None) -> tuple[Any, dict[str, Any] | None]:
    input_data = strip_gateway_minted_items(input_data)
    cleaned_input, input_has_codex_metadata = _split_codex_input_metadata(input_data)
    extra_body: dict[str, Any] = {}
    if input_has_codex_metadata:
        extra_body["input"] = input_data
    if client_metadata is not None:
        extra_body[_CODEX_CLIENT_METADATA_FIELD] = client_metadata
    return cleaned_input, extra_body or None


def _with_codex_extra_body(fields: dict[str, Any], provider: LLMProvider) -> dict[str, Any]:
    result = {key: value for key, value in fields.items() if key != _CODEX_EXTRA_BODY_FIELD}
    extra_body = fields.get(_CODEX_EXTRA_BODY_FIELD)
    if provider == LLMProvider.OPENAI and extra_body is not None:
        result["extra_body"] = extra_body
    return result


def _usage_to_completion_usage(
    usage: ResponseUsage | OpenResponsesUsage | None,
    *,
    service_tier: str | None = None,
    provider_searches: int = 0,
    provider_code: int = 0,
) -> CompletionUsage | None:
    if usage is None:
        return None
    details = getattr(usage, "input_tokens_details", None)
    cache_read_tokens = (getattr(details, "cached_tokens", 0) or 0) if details is not None else 0
    cache_write_tokens = (getattr(details, "cache_write_tokens", 0) or 0) if details is not None else 0
    output_details = getattr(usage, "output_tokens_details", None)
    return GatewayUsage(
        prompt_tokens=getattr(usage, "input_tokens", 0) or 0,
        completion_tokens=getattr(usage, "output_tokens", 0) or 0,
        total_tokens=getattr(usage, "total_tokens", 0) or 0,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        reasoning_tokens=getattr(output_details, "reasoning_tokens", 0) or 0,
        image_output_tokens=getattr(output_details, "image_tokens", None) or 0,
        provider_web_searches=provider_searches,
        provider_code_executions=provider_code,
        service_tier=service_tier,
    )


def _response_usage(response: Any) -> CompletionUsage | None:
    usage = getattr(response, "usage", None)
    return _usage_to_completion_usage(
        usage,
        service_tier=_served_tier(response),
        provider_searches=provider_web_searches(response),
        provider_code=folded_code_sessions(usage) or len(provider_code_containers(response)),
    )


def _served_tier(response: Any) -> str | None:
    tier = getattr(response, "service_tier", None)
    return tier if isinstance(tier, str) else None


def _ends_a_response(chunk: Any) -> bool:
    """A provider sends nothing after an ending event, and the tool loop forwards only its final
    round's after everything else.
    """
    return getattr(chunk, "type", None) in RESPONSES_TERMINAL_EVENTS


def _ensure_provider_supports_responses(provider: LLMProvider) -> None:
    if not serves_responses(provider):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Provider '{provider.value}' does not support the Responses API",
        )


class _ResponsesAdapter:
    """Provider-call and tool-loop functions are module globals at call time so tests can
    monkeypatch gateway.api.routes.responses.
    """

    name = Dialect.RESPONSES
    endpoint = USAGE_ENDPOINT
    stream_format: StreamFormat = RESPONSES_STREAM_FORMAT
    log_success_without_usage = True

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
        # A cut native stream ends without a terminal event; the chat bridge raises on a stream that
        # never reported a finish_reason.
        return _ends_a_response

    def stream_error_payload(self, exc: BaseException, provider: str | None = None) -> str:
        failure = provider_failure(exc, provider)
        upstream = UpstreamFailure(exc)
        return openai_error_event(
            self.stream_format,
            upstream.stream_code,
            upstream.stream_message,
            failure.as_dict() if failure is not None else None,
        )

    def format_chunk(self, chunk: ResponseStreamEvent) -> str:
        # By alias so a JSON schema format's schema keeps its wire name, not schema_.
        data = chunk.model_dump_json(exclude_none=True, by_alias=True)
        if chunk.type in RESPONSES_TERMINAL_EVENTS:
            event = json.loads(data)
            if isinstance(event.get("response"), dict):
                _with_cache_writes(event["response"])
            data = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
        return f"event: {chunk.type}\ndata: {data}\n\n"

    def extract_stream_usage(self, chunk: ResponseStreamEvent) -> CompletionUsage | None:
        response_obj = getattr(chunk, "response", None)
        if response_obj and getattr(response_obj, "usage", None):
            return _response_usage(response_obj)
        return None

    def extract_usage(self, result: ResponsesResponse) -> CompletionUsage | None:
        return _response_usage(result)

    def attach_cost(
        self,
        value: ResponsesResponse | ResponseStreamEvent,
        settlement: SettledCost,
    ) -> bool:
        response_obj: Any = getattr(value, "response", None)
        target: Any = response_obj if getattr(value, "type", None) == "response.completed" else value
        usage = getattr(target, "usage", None)
        if usage is None:
            return False
        target.usage = usage.model_copy(update=settlement.usage_fields())
        return True

    def is_stream_cost_carrier(self, chunk: ResponseStreamEvent) -> bool:
        response_obj: Any = getattr(chunk, "response", None)
        return (
            chunk.type == "response.completed"
            and response_obj is not None
            and getattr(response_obj, "usage", None) is not None
        )

    async def call_provider(
        self, kwargs: dict[str, Any], *, native_capture: NativeToolCapture | None = None
    ) -> ResponsesResponse:
        options = {"native_capture": native_capture} if native_capture is not None else {}
        result = await call_responses(aresponses, _with_upstream_user(kwargs), **options)
        if native_capture is not None:
            native_capture.observe(result)
        return result  # type: ignore[no-any-return]

    async def open_provider_stream(
        self, kwargs: dict[str, Any], *, native_capture: NativeToolCapture | None = None
    ) -> AsyncIterator[ResponseStreamEvent]:
        options = {"native_capture": native_capture} if native_capture is not None else {}
        return await call_responses(aresponses, _with_upstream_user(kwargs), **options)  # type: ignore[no-any-return]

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
        native_capture: NativeToolCapture | None = None,
    ) -> ResponsesResponse:
        return await responses_tool_loop(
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
    ) -> AsyncIterator[ResponseStreamEvent]:
        return responses_tool_loop_stream(
            completion_kwargs=_with_upstream_user(kwargs),
            pool=pool,
            max_iterations=max_iterations,
            rounds=rounds,
            on_first_response=on_first_response,
            use_budget=use_budget,
            round_gate=round_gate,
            native_tools=native_tools,
            native_capture=native_capture,
        )

    def inject_hints(
        self,
        kwargs: dict[str, Any],
        hints: list[tuple[str, str]],
        *,
        header: str | None,
    ) -> dict[str, Any]:
        return inject_purpose_hints_responses({**kwargs}, hints, header=header)

    def local_attempt_kwargs(
        self,
        attempt: Attempt,
        base_request_fields: dict[str, Any],
    ) -> dict[str, Any]:
        request_fields = _with_codex_extra_body(base_request_fields, attempt.provider)
        return {
            **attempt.kwargs,
            **{k: v for k, v in request_fields.items() if k != "provider"},
            "model": attempt.model,
            "provider": attempt.provider,
        }


def _with_upstream_user(kwargs: dict[str, Any]) -> dict[str, Any]:
    return with_upstream_user(
        kwargs,
        lambda out, identifier, overrides: responses_user_fields(
            out.get("provider"), identifier, model=out.get("model"), overrides=overrides
        ),
    )


_ADAPTER = _ResponsesAdapter()

BACKGROUND_REFUSED_DETAIL = (
    "background is not supported: the gateway cannot read a background response back to bill it. "
    "Send the request without background, and stream it if it runs long."
)


@router.post("/responses", response_model=None, openapi_extra=key_scope(KeyScope.INFERENCE_RUN))
@answers_in_openai_errors
async def create_response(
    raw_request: Request,
    response: FastAPIResponse,
    request_body: ResponsesRequest,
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
    vector_stores: VectorStoreServiceDep,
    vector_databases: Annotated[VectorDatabaseOpener, Depends(get_vector_database_opener)],
) -> dict[str, Any] | FastAPIResponse:
    """OpenAI-compatible Responses endpoint.

    Supports MCP tool-use loops, sandboxed code execution, web search, and file search
    over the vector stores the calling key reaches (``file_search`` or ``otari_file_search``).
    """
    if getattr(request_body, "background", None):
        # The provider bills a queued response later with no usage and nothing here can fetch it, so
        # no budget or funds would see it.
        raise _ADAPTER.error(400, BACKGROUND_REFUSED_DETAIL, ErrorKind.INVALID_REQUEST)
    report_files = report_unavailable_files(
        raw_request, lambda detail: _ADAPTER.error(400, detail, ErrorKind.INVALID_REQUEST)
    )
    # max_output_tokens comes from an extra=allow body, so only a non-negative int is trusted for
    # the estimate.
    raw_max_output = getattr(request_body, "max_output_tokens", None)
    max_output_tokens = raw_max_output if isinstance(raw_max_output, int) and raw_max_output >= 0 else None

    sandbox_inputs: list[StagedFile] = []
    interpreter_inputs: list[StagedFile] = []

    def _prompt_chars() -> int:
        return prompt_chars(request_body.input) + billed_input_chars(request_body, _BILLED_INPUT_FIELDS)

    async def _normalize(target: NormalizationTarget) -> tuple[int, CompletionUsage | None]:
        interpreter_inputs.extend(
            await resolve_interpreter_files(
                interpreter_file_ids(request_body.tools), files=files, target=target, config=config
            )
        )
        request_body.input, stats = await normalize_request_messages(
            request_body.input,
            fmt="responses",
            config=config,
            provider=target.provider,
            model=target.model,
            files=files,
            user_id=target.file_user_id,
            may_read_files=target.may_read_files,
            instance=target.instance,
            workspace_id=target.file_workspace_id,
            credential_workspace_id=target.credential_workspace_id,
            upstream_user=target.upstream_user,
            country_gate=target.country_gate,
            vision_spend=target.vision_spend,
            sandbox_requested=sandbox_requested(
                request_body.tools,
                config=config,
                providers=target.candidate_providers,
                dialect=_ADAPTER.name,
                code_execution_header=raw_request.headers.get(CODE_EXECUTION_HEADER),
                workspace_executor=target.workspace_executor,
            ),
        )
        sandbox_inputs.extend(stats.sandbox_inputs)
        return _prompt_chars(), stats.vision_usage()

    recall_input = request_body.model_dump(include={"input"}).get("input")
    declared = DeclaredTools(
        guardrails=request_body.guardrails,
        guardrail_targets=lambda: responses_targets(request_body),
        tools=request_body.tools,
        mcp_servers=request_body.mcp_servers,
        mcp_server_ids=request_body.mcp_server_ids,
        max_tool_iterations=request_body.max_tool_iterations,
        tools_header=request_body.tools_header,
        code_execution_header=raw_request.headers.get(CODE_EXECUTION_HEADER),
        web_fetch_header=raw_request.headers.get(WEB_FETCH_HEADER),
        web_search_header=raw_request.headers.get(WEB_SEARCH_HEADER),
        memory_header=raw_request.headers.get(MEMORY_HEADER),
        recall_query=responses_recall_query(recall_input),
        recall_context=responses_recall_context(recall_input),
        search_defaults=responses_search_defaults(raw_request.headers, request_body.tools, request_body.tool_choice),
    )

    try:
        ctx = await resolve_request_context(
            adapter=_ADAPTER,
            raw_request=raw_request,
            response=response,
            db=db,
            uow=uow,
            config=config,
            log_writer=log_writer,
            model=request_body.model,
            user_id_from_request=request_body.user,
            safety_identifier=request_body.safety_identifier,
            price_facts=PriceFacts(service_tier=request_body.service_tier),
            estimate_prompt_chars=_prompt_chars(),
            estimate_max_output_tokens=max_output_tokens,
            estimate_stored_context=any(getattr(request_body, name, None) for name in _STORED_INPUT_FIELDS),
            master_key_user_required_detail=_MASTER_KEY_USER_REQUIRED,
            user_forbidden_detail=USER_MISMATCH_METADATA_DETAIL,
            streaming=bool(request_body.stream),
            routing_signal=lambda: routing_signal(
                raw_request,
                prompt_cache_key=request_body.prompt_cache_key,
                opening=None
                if request_body.previous_response_id or request_body.conversation
                else opening_digest(request_body.instructions, request_body.input),
            ),
            normalize_messages=_normalize,
            declared=declared,
            code_execution_policies=tool_ports.code_execution_policy,
            model_provider=model_provider,
            idempotency=None if bool(request_body.stream) else idempotency,
            tags=resolved_tags(tags_header, request_body.metadata),
            turn=read_turn("responses", request_body.input),
            context=lambda: read_context(
                "responses",
                request_body.input,
                tools=request_body.tools,
                system=getattr(request_body, "instructions", None),
            ),
            session_label=request_body.session_label,
            billing=billing,
            invocation=lambda: InvocationClassifier.classify(
                request_body.model_dump(exclude_none=True),
                operation=_ADAPTER.endpoint,
                declares_tools=declared.declares_any(),
                dialect="responses",
            ),
        )
    except IdempotentReplay as replay:
        return replay.response()

    # The claim on sponsored terms waits until the route has nothing left to refuse, so a refused
    # request claims nothing.
    resolved = await resolve_dispatch_provider(
        ctx,
        config,
        ctx.selector,
        adapter=_ADAPTER,
        model_provider=model_provider,
        billing=billing,
        defer_sponsorship_claim=True,
        stored_state=names_stored_provider_state(
            {
                "previous_response_id": request_body.previous_response_id,
                "conversation": request_body.conversation,
                "input_data": strip_gateway_minted_items(request_body.input),
            }
        ),
    )
    provider, model = resolved.provider, resolved.model
    provider_kwargs = resolved.kwargs
    billing_instance = resolved.instance
    try:
        _ensure_provider_supports_responses(provider)
    except HTTPException:
        # The preamble already pre-debited the estimate; release it before rejecting so the held
        # amount does not shrink the budget.
        await release_reservation(ctx)
        raise

    tool_ctx = await prepare_gateway_tools(
        adapter=_ADAPTER,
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
            file_search=RouteFileSearch(
                stores=vector_stores,
                include=getattr(request_body, "include", None),
                raw_request=raw_request,
                config=config,
                log_writer=log_writer,
                databases=vector_databases,
                # The end user the request is billed to, and the id it answers under, for the tool's embeddings.
                user=request_body.user,
                request_id=ctx.request_id,
            ),
        ),
    )

    await claim_deferred_sponsorship(ctx, resolved, adapter=_ADAPTER, billing=billing)

    def _request_fields(tools: ToolContext) -> dict[str, Any]:
        request_fields = _strip_gateway_fields(
            request_body.model_dump(exclude_none=True),
            tools_extracted=tools.tools_extracted,
            remaining_user_tools=tools.remaining_user_tools,
            web_search_declared_name=tools.web_search_declared_name,
        )
        if tools.omitted_search:
            adjust_omitted_search_choice(request_fields, use_tool_loop=tools.use_tool_loop)
        if tools.file_search is not None:
            file_search_request_fields(request_fields)
        forwarded_metadata(request_fields)
        scope_prompt_cache_key(request_fields, ctx)
        # ResponsesRequest permits extra fields, so a caller-supplied value for this internal
        # handoff is removed.
        request_fields.pop(_CODEX_EXTRA_BODY_FIELD, None)
        client_metadata = request_fields.pop(_CODEX_CLIENT_METADATA_FIELD, None)
        if request_fields.get("tools"):
            request_fields["tools"] = openai_to_responses_tools(request_fields["tools"])

        input_value = responses_with_recall(request_fields.pop("input"), tools.memory_recall)
        input_payload, codex_extra_body = _codex_extra_body(input_value, client_metadata)
        request_fields.pop("stream", None)
        request_fields.pop("model", None)
        bind_upstream_user(request_fields, ctx.upstream_user, overrides=config.model_end_user_fields)

        base_request_fields = {**request_fields}
        base_request_fields["provider"] = provider
        base_request_fields["input_data"] = input_payload
        if codex_extra_body is not None:
            base_request_fields[_CODEX_EXTRA_BODY_FIELD] = codex_extra_body
        return base_request_fields

    base_request_fields = tool_ctx.build_request_fields(_request_fields)
    copy_files = None
    if interpreter_inputs:
        assert files is not None and config.provider_account_pepper is not None
        copy_files = interpreter_copies_step(
            files=files,
            inputs=interpreter_inputs,
            accounts=ProviderAccounts(pepper=config.provider_account_pepper, workspace_id=ctx.workspace_id),
            render=partial(domain_error, _ADAPTER),
        )

    async def prepare_kwargs(instance: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        apply_reasoning_preference(kwargs, raw_request.headers.get(OMIT_REASONING_EFFORT_HEADER))
        return await copy_files(instance, kwargs) if copy_files is not None else kwargs

    stream = bool(request_body.stream)

    if stream:
        call_kwargs = apply_endpoint_defaults(
            {**provider_kwargs, **_with_codex_extra_body(base_request_fields, provider), "model": model}, resolved
        )
        return await run_single_attempt_stream(
            adapter=_ADAPTER,
            ctx=ctx,
            tool_ctx=tool_ctx,
            call_kwargs=call_kwargs,
            provider=billing_instance,
            model=model,
            display_model=resolved.alias,
            base_request_fields=base_request_fields,
            prepare_kwargs=prepare_kwargs,
            response=response,
            report_unavailable_files=report_files,
        )

    call_kwargs = apply_endpoint_defaults(
        {**provider_kwargs, **_with_codex_extra_body(base_request_fields, provider), "model": model}, resolved
    )
    result = await run_non_stream(
        adapter=_ADAPTER,
        ctx=ctx,
        tool_ctx=tool_ctx,
        call_kwargs=call_kwargs,
        response=response,
        provider=billing_instance,
        model=model,
        display_model=resolved.alias,
        base_request_fields=base_request_fields,
        prepare_kwargs=prepare_kwargs,
    )

    body = response_body(result)
    await idempotency.complete(body, response)
    return body


_INLINE_COST_FIELDS = ("cost_usd", "pricing_source", "tool_cost_usd")


def response_body(result: Any) -> dict[str, Any]:
    """A native Responses provider's usage type drops undeclared fields, so the cost attach_cost put
    on it is copied across.
    """
    body: dict[str, Any] = result.model_dump(exclude_none=True, by_alias=True)
    usage = getattr(result, "usage", None)
    if isinstance(body.get("usage"), dict) and isinstance(usage, OpenResponsesUsage):
        for name in _INLINE_COST_FIELDS:
            value = getattr(usage, name, None)
            if value is not None:
                body["usage"].setdefault(name, value)
    return _with_cache_writes(body)


def _with_cache_writes(body: dict[str, Any]) -> dict[str, Any]:
    """Providers answered through OpenResponses types have no cache write count, so its absence is
    read as no cache writes.
    """
    usage = body.get("usage")
    details = usage.get("input_tokens_details") if isinstance(usage, dict) else None
    if isinstance(details, dict):
        details.setdefault("cache_write_tokens", 0)
    return body
