from __future__ import annotations

import json
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import aclosing
from typing import TYPE_CHECKING, Any, Protocol, TypedDict, runtime_checkable

from anthropic.types import ServerToolUsage
from anthropic.types.beta import BetaMCPToolResultBlock, BetaMCPToolUseBlock
from anthropic.types.beta.beta_container import BetaContainer
from any_llm.types.messages import (
    BetaContextManagementResponse,
    ContentBlockStartEvent,
    ContentBlockStopEvent,
    MessageIterationUsage,
)

from gateway.core.usage import fold_code_sessions
from gateway.log_config import logger
from gateway.services._tool_loop import (
    INVALID_ARGUMENTS_ERROR,
    LoopRounds,
    RoundGate,
    StreamAction,
    log_tool_failure,
    parse_tool_arguments,
    run_tool_loop,
    run_tool_loop_stream,
    tool_failure_detail,
)
from gateway.services.code_execution import CONTAINER_ID_PREFIX, ContainerLease
from gateway.services.inference import call_messages
from gateway.services.mcp_loop import (
    DEFAULT_MAX_TOOL_ITERATIONS,
    MAX_TOOL_ITERATIONS_CAP,
    MaxToolIterationsExceeded,
    ToolBackend,
)
from gateway.services.providers import amessages
from gateway.services.tool_format import openai_to_anthropic_tools
from gateway.services.tool_usage import is_tool_error
from gateway.services.tools import (
    MAX_USES_EXCEEDED_ERROR,
    Dialect,
    NativeCall,
    Refusal,
    ToolUseBudget,
    is_capped_call,
    native_rendering,
    owning_backend,
)

if TYPE_CHECKING:
    from any_llm.types.messages import (
        MessageResponse,
        MessageStreamEvent,
    )

    from gateway.services.mcp_client import MCPToolCallOutcome
    from gateway.services.traces import NativeToolCapture


@runtime_checkable
class MCPToolBackend(Protocol):
    def server_name_for_tool(self, name: str) -> str | None: ...

    async def call_tool_outcome(self, name: str, arguments: dict[str, Any]) -> MCPToolCallOutcome: ...


__all__ = [
    "DEFAULT_MAX_TOOL_ITERATIONS",
    "MAX_TOOL_ITERATIONS_CAP",
    "MaxToolIterationsExceeded",
    "MCP_ACTIVITY_ID_PREFIX",
    "MCP_CLIENT_BETA",
    "anthropic_tool_loop",
    "anthropic_tool_loop_stream",
]


# The Messages route uses this prefix to remove only our synthetic pair from an echoed assistant
# message, keeping provider-native MCP blocks.
MCP_ACTIVITY_ID_PREFIX = "otari_mcptoolu_"

# Anthropic beta capability a caller must declare before the Messages stream includes the beta-only
# MCP activity blocks.
MCP_CLIENT_BETA = "mcp-client-2025-11-20"


class _NativeSink:
    """A request may declare one tool in a provider's words and another in the gateway's, so a call
    is dropped unless its caller asked for it.
    """

    def __init__(self, tools: frozenset[str], blocks: list[Any]) -> None:
        self._tools = tools
        self._blocks = blocks

    def wants(self, name: str) -> bool:
        return name in self._tools

    def extend(self, blocks: list[Any]) -> None:
        self._blocks.extend(blocks)


def _refused_result(call: NativeCall, native: _NativeSink | None, reason: Refusal) -> dict[str, Any]:
    if native is not None and native.wants(call.name):
        rendering = native_rendering(call.name, Dialect.MESSAGES)
        if rendering is not None:
            native.extend(rendering.refused(call, reason))
    error = MAX_USES_EXCEEDED_ERROR if reason is Refusal.CALL_LIMIT else INVALID_ARGUMENTS_ERROR
    return {"type": "tool_result", "tool_use_id": call.id, "content": error}


def _native_blocks_for_call(pool: ToolBackend, call: NativeCall) -> list[Any]:
    """An MCP call has no Anthropic block that would be honest to emit and stays invisible."""
    rendering = native_rendering(call.name, Dialect.MESSAGES)
    return rendering.ran(call, pool) if rendering is not None else []


def _split_tool_uses(
    content: list[Any],
    pool: ToolBackend,
) -> tuple[list[Any], bool]:
    owned: list[Any] = []
    has_foreign = False
    for block in content:
        if getattr(block, "type", None) != "tool_use":
            continue
        if pool.owns_tool(block.name):
            owned.append(block)
        else:
            has_foreign = True
    return owned, has_foreign


async def _execute_tool_uses(
    pool: ToolBackend,
    blocks: list[Any],
    *,
    native: _NativeSink | None = None,
    budget: ToolUseBudget | None = None,
) -> list[dict[str, Any]]:
    """Collecting right after each awaited call keeps the backend's result buffer safe, since calls
    run one at a time.
    """
    out: list[dict[str, Any]] = []
    for block in blocks:
        arguments = dict(block.input or {})
        capped = is_capped_call(budget, pool, block.name)
        if capped and budget is not None and budget.exhausted(block.name):
            out.append(_refused_result(NativeCall(block.name, block.id, arguments), native, Refusal.CALL_LIMIT))
            continue
        owner = owning_backend(pool, block.name)
        try:
            text = await owner.call_tool(block.name, arguments)
        except Exception as exc:  # noqa: BLE001 - see docstring
            detail = tool_failure_detail(owner, block.name)
            log_tool_failure(block.name, detail, exc)
            text = f"[tool error] {detail}"
        else:
            if capped and budget is not None:
                budget.record(block.name, text)
        if native is not None and native.wants(block.name):
            call = NativeCall(block.name, block.id, arguments, failed=is_tool_error(text))
            native.extend(_native_blocks_for_call(owner, call))
        out.append({"type": "tool_result", "tool_use_id": block.id, "content": text})
    return out


def _content_to_dicts(content: list[Any]) -> list[dict[str, Any]]:
    """Anthropic expects plain dicts for an assistant message, while the model returned pydantic
    objects.
    """
    out: list[dict[str, Any]] = []
    for block in content:
        if hasattr(block, "model_dump"):
            out.append(block.model_dump(exclude_none=True))
        elif isinstance(block, dict):
            out.append(block)
        else:
            out.append(dict(block))
    return out


def provider_message_containers(container: Any) -> set[str]:
    """Anthropic names the container even for file preloads; Otari's sandbox is billed separately."""
    container_id = getattr(container, "id", None)
    if isinstance(container_id, str) and container_id and not container_id.startswith(CONTAINER_ID_PREFIX):
        return {container_id}
    return set()


type _RoundUsage = tuple[list[Any] | None, tuple[int, int, int | None, int, int]]


def _cache_read_reported(rounds: list[_RoundUsage]) -> bool:
    return any(cache_read is not None for _, (_, _, cache_read, _, _) in rounds)


class _MessagesUsageAccumulator(TypedDict):
    containers: set[str]
    input: int
    output: int
    cache_read: int
    cache_creation: int
    # The provider's own server-tool calls over every round, which a round's usage counts for that round only.
    web_search_requests: int
    web_fetch_requests: int
    iterations: list[Any]
    rounds: list[_RoundUsage]
    native_blocks: list[Any]


def _fold_usage(result: MessageResponse, acc: _MessagesUsageAccumulator) -> None:
    """Anthropic counts cached input apart from ``input_tokens``."""
    if result.usage is None:
        return
    result.usage.input_tokens = acc["input"]
    result.usage.output_tokens = acc["output"]
    if _cache_read_reported(acc["rounds"]):
        result.usage.cache_read_input_tokens = acc["cache_read"]
    if acc["cache_creation"]:
        result.usage.cache_creation_input_tokens = acc["cache_creation"]
    if acc["web_search_requests"] or acc["web_fetch_requests"]:
        result.usage.server_tool_use = ServerToolUsage(
            web_search_requests=acc["web_search_requests"], web_fetch_requests=acc["web_fetch_requests"]
        )


def _server_tool_requests(usage: Any) -> tuple[int, int]:
    server_tool_use = getattr(usage, "server_tool_use", None)
    return (
        getattr(server_tool_use, "web_search_requests", None) or 0,
        getattr(server_tool_use, "web_fetch_requests", None) or 0,
    )


class _MessagesStreamAccumulator(TypedDict):
    containers: set[str]
    output_tokens: int
    input_tokens: int
    cache_read_input_tokens: int
    cache_creation_input_tokens: int
    # The one-hour slice of cache writes bills at its own, dearer rate.
    cache_creation_1h_input_tokens: int
    web_search_requests: int
    web_fetch_requests: int
    started: int
    next_index: int
    iterations: list[Any]
    rounds: list[_RoundUsage]
    applied_edits: list[Any]


def _cache_creation_1h_input_tokens(usage: Any) -> int:
    cache_creation = getattr(usage, "cache_creation", None)
    if isinstance(cache_creation, dict):
        return cache_creation.get("ephemeral_1h_input_tokens", 0) or 0
    return getattr(cache_creation, "ephemeral_1h_input_tokens", 0) or 0


def _fold_message_start_usage(event: Any, state: _MessagesStreamState) -> None:
    """Anthropic reports input and cache tokens on ``message_start``, leaving them unset on its
    delta; the Responses bridge reports them only on the delta.
    """
    state.start_usage = getattr(getattr(event, "message", None), "usage", None)


def _round_figures(usage: Any, start: Any) -> tuple[int, int | None, int, int]:
    """A delta's figures are cumulative within its round, so a delta that grew past its start (a
    server tool run mid-round) counts at the delta's figure.
    """
    fields = [
        (getattr(usage, field, 0) or 0) or (getattr(start, field, 0) or 0)
        for field in ("input_tokens", "cache_creation_input_tokens")
    ]
    cache_read = getattr(usage, "cache_read_input_tokens", None)
    if not cache_read and (start_read := getattr(start, "cache_read_input_tokens", None)) is not None:
        cache_read = start_read
    one_hour = _cache_creation_1h_input_tokens(usage) or _cache_creation_1h_input_tokens(start)
    return fields[0], cache_read, fields[1], one_hour


def _fold_round_usage(event: Any, state: _MessagesStreamState, acc: _MessagesStreamAccumulator) -> None:
    """The forwarded start settles input and cache figures on its own, and the total on the last
    delta replaces them.
    """
    earlier: dict[str, int] = {}
    earlier_sent: list[Any] = []
    if state.round_settled:
        earlier, earlier_count = state.round_contribution
        earlier_sent = acc["iterations"][len(acc["iterations"]) - earlier_count :]
        _unfold_round(state, acc)
        start = state.round_start
    else:
        state.round_settled = True
        start, state.start_usage = state.start_usage, None
        state.round_start = start
    usage = getattr(event, "usage", None)
    input_tokens, cache_read, cache_write, one_hour = _round_figures(usage, start)
    searches, fetches = _server_tool_requests(usage)
    start_searches, start_fetches = _server_tool_requests(start)
    sent = list(getattr(usage, "iterations", None) or earlier_sent or getattr(start, "iterations", None) or [])
    round_output = getattr(usage, "output_tokens", 0) or 0
    # A later delta's figures are cumulative, so one it leaves out keeps the
    # figure an earlier delta of the round reported.
    contribution = {
        field: max(value, earlier.get(field, 0))
        for field, value in (
            ("input_tokens", input_tokens),
            ("cache_creation_input_tokens", cache_write),
            ("cache_creation_1h_input_tokens", one_hour),
            ("web_search_requests", searches or start_searches),
            ("web_fetch_requests", fetches or start_fetches),
        )
    }
    if cache_read is not None or "cache_read_input_tokens" in earlier:
        contribution["cache_read_input_tokens"] = max(cache_read or 0, earlier.get("cache_read_input_tokens", 0))
    for field, value in contribution.items():
        acc[field] += value  # type: ignore[literal-required]
    acc["iterations"].extend(sent)
    figures = (
        contribution["input_tokens"],
        round_output,
        contribution.get("cache_read_input_tokens"),
        contribution["cache_creation_input_tokens"],
        contribution["cache_creation_1h_input_tokens"],
    )
    acc["rounds"].append((sent or None, figures))
    state.round_contribution = (contribution, len(sent))


def _unfold_round(state: _MessagesStreamState, acc: _MessagesStreamAccumulator) -> None:
    """A round may send several cumulative ``message_delta`` events, so the latest replaces what the
    earlier one counted.
    """
    contribution, sent_count = state.round_contribution
    for field, value in contribution.items():
        acc[field] -= value  # type: ignore[literal-required]
    if sent_count:
        del acc["iterations"][-sent_count:]
    acc["rounds"].pop()


def _settled_iterations(rounds: list[_RoundUsage]) -> list[Any]:
    """Settlement prices iterations in place of totals, so the list must add up to what the rounds
    spent; empty means price the totals.
    """
    if all(sent is None and not one_hour for sent, (_, _, _, _, one_hour) in rounds):
        return []
    entries: list[Any] = []
    for sent, (input_tokens, output_tokens, cache_read, cache_write, one_hour) in rounds:
        if sent is not None:
            entries.extend(sent)
            continue
        entry = MessageIterationUsage.model_validate(
            {
                "type": "message",
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cache_read_input_tokens": cache_read or 0,
                "cache_creation_input_tokens": cache_write,
                "cache_creation": {
                    "ephemeral_5m_input_tokens": cache_write - one_hour,
                    "ephemeral_1h_input_tokens": one_hour,
                },
            }
        )
        # The SDK requires an integer on the wire, even when the provider omitted the count.
        if cache_read is None:
            entry.model_fields_set.discard("cache_read_input_tokens")
        entries.append(entry)
    return entries


def _maybe_fold_message_delta(event: Any, state: _MessagesStreamState, acc: _MessagesStreamAccumulator) -> Any:
    if getattr(event, "type", None) != "message_delta":
        return event
    usage = getattr(event, "usage", None)
    if usage is None or not hasattr(usage, "model_copy"):
        return event

    # Settlement keeps the last non-zero figure per field, so the delta that ends the stream carries
    # every round's total.
    output_tokens = (usage.output_tokens or 0) + acc["output_tokens"]
    usage_update: dict[str, Any] = {"output_tokens": output_tokens}
    if _cache_read_reported(acc["rounds"]):
        usage_update["cache_read_input_tokens"] = acc["cache_read_input_tokens"]
    for field in ("input_tokens", "cache_creation_input_tokens"):
        if acc[field]:
            usage_update[field] = acc[field]
    if acc["web_search_requests"] or acc["web_fetch_requests"]:
        usage_update["server_tool_use"] = ServerToolUsage(
            web_search_requests=acc["web_search_requests"],
            web_fetch_requests=acc["web_fetch_requests"],
        )
    iterations = _settled_iterations(acc["rounds"])
    event_update: dict[str, Any] = {}
    if iterations:
        usage_update["iterations"] = iterations
        event_update["usage"] = type(usage).model_validate(
            {**usage.model_dump(), **usage_update, "cache_creation": None}
        )
    else:
        event_update["usage"] = usage.model_copy(update=usage_update)
    fold_code_sessions(event_update["usage"], acc["containers"])
    if acc["applied_edits"]:
        context_management = getattr(event, "context_management", None)
        applied_edits = [
            *acc["applied_edits"],
            *(getattr(context_management, "applied_edits", None) or []),
        ]
        if context_management is not None and hasattr(context_management, "model_copy"):
            event_update["context_management"] = context_management.model_copy(update={"applied_edits": applied_edits})
        else:
            event_update["context_management"] = BetaContextManagementResponse(applied_edits=applied_edits)

    return event.model_copy(update=event_update) if event_update else event


def _reindexed(event: Any, visible_index: int) -> Any:
    """A no-op when the index already matches, so a single-iteration stream stays byte-identical
    with no pydantic copy.
    """
    if getattr(event, "index", None) == visible_index or not hasattr(event, "model_copy"):
        return event
    return event.model_copy(update={"index": visible_index})


class _MessagesStreamState:
    """Blocks are tracked by original index so the replayed assistant message keeps the model's
    ordering and every block type.
    """

    def __init__(self) -> None:
        self.blocks_by_index: dict[int, dict[str, Any]] = {}
        self.tool_use_json_bufs: dict[int, str] = {}
        self.native_blocks: list[Any] = []
        self.stop_reason: str | None = None
        self.deferred_terminal: list[MessageStreamEvent] = []
        self.owned_specs: list[dict[str, Any]] = []
        self.hidden_indices: set[int] = set()
        # Each iteration's blocks restart at 0 upstream, but the client sees one message, so
        # forwarded blocks are renumbered.
        self.visible_index: dict[int, int] = {}
        self.start_usage: Any = None
        self.round_settled = False
        self.round_start: Any = None
        self.round_contribution: tuple[dict[str, int], int] = ({}, 0)


# A client tool and a provider server tool both stream their input as ``input_json_delta``.
_STREAMED_INPUT_BLOCKS = frozenset({"tool_use", "server_tool_use", "mcp_tool_use"})


def _parsed_stream_input(state: _MessagesStreamState, spec: dict[str, Any]) -> dict[str, Any]:
    try:
        value = json.loads(state.tool_use_json_bufs.get(spec["index"], "") or "{}")
    except (json.JSONDecodeError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


def _as_mcp_tool_backend(pool: ToolBackend) -> MCPToolBackend | None:
    return pool if isinstance(pool, MCPToolBackend) else None


def _mcp_server_name(pool: MCPToolBackend | None, tool_name: str) -> str | None:
    if pool is None:
        return None
    value = pool.server_name_for_tool(tool_name)
    return value if value else None


async def _call_stream_tool(
    pool: ToolBackend,
    name: str,
    arguments: dict[str, Any],
    *,
    mcp_backend: MCPToolBackend | None,
) -> tuple[str, str, bool, bool]:
    try:
        if mcp_backend is not None:
            outcome = await mcp_backend.call_tool_outcome(name, arguments)
            return (
                outcome.content,
                outcome.activity_content,
                outcome.is_error,
                outcome.transport_error,
            )
        text = await pool.call_tool(name, arguments)
        return text, text, is_tool_error(text), False
    except Exception as exc:  # noqa: BLE001 - recoverable tool failure is model input
        detail = tool_failure_detail(pool, name)
        log_tool_failure(name, detail, exc)
        return f"[tool error] {detail}", detail, True, True


def _content_block_events(block: Any, acc: _MessagesStreamAccumulator) -> list[Any]:
    index = acc["next_index"]
    acc["next_index"] += 1
    return [
        ContentBlockStartEvent(content_block=block, index=index, type="content_block_start"),
        ContentBlockStopEvent(index=index, type="content_block_stop"),
    ]


async def _execute_stream_owned_events(
    state: _MessagesStreamState,
    pool: ToolBackend,
    acc: _MessagesStreamAccumulator,
    results: list[dict[str, Any]],
    *,
    emit_mcp_activity: bool,
    native: _NativeSink | None = None,
    budget: ToolUseBudget | None = None,
) -> AsyncGenerator[MessageStreamEvent, None]:
    """A search past ``budget``, or a call whose arguments are not a JSON object, is refused before
    the backend, so it emits no activity and spends nothing.
    """
    for spec in state.owned_specs:
        name = str(spec["name"])
        parsed_input = parse_tool_arguments(name, state.tool_use_json_bufs.get(spec["index"], ""))
        if parsed_input is None:
            results.append(_refused_result(NativeCall(name, spec["id"], {}), native, Refusal.INVALID_INPUT))
            continue
        capped = is_capped_call(budget, pool, name)
        if capped and budget is not None and budget.exhausted(name):
            results.append(_refused_result(NativeCall(name, spec["id"], parsed_input), native, Refusal.CALL_LIMIT))
            continue
        owner = owning_backend(pool, name)
        mcp_backend = _as_mcp_tool_backend(owner)
        server_name = _mcp_server_name(mcp_backend, name)
        activity_id: str | None = None
        if emit_mcp_activity and server_name is not None:
            activity_id = f"{MCP_ACTIVITY_ID_PREFIX}{uuid.uuid4().hex}"
            start = BetaMCPToolUseBlock(
                type="mcp_tool_use",
                id=activity_id,
                name=name,
                server_name=server_name,
                input=parsed_input,
            )
            for event in _content_block_events(start, acc):
                yield event

        text, activity_content, is_error, transport_error = await _call_stream_tool(
            owner,
            name,
            parsed_input,
            mcp_backend=mcp_backend if server_name is not None else None,
        )
        if capped and budget is not None:
            budget.record(name, text)
        if native is not None and native.wants(name):
            call = NativeCall(name, spec["id"], parsed_input, failed=is_error)
            native.extend(_native_blocks_for_call(owner, call))
        results.append({"type": "tool_result", "tool_use_id": spec["id"], "content": text})

        if activity_id is not None:
            completion = BetaMCPToolResultBlock(
                type="mcp_tool_result",
                tool_use_id=activity_id,
                content=activity_content,
                is_error=is_error,
            )
            for event in _content_block_events(completion, acc):
                yield event


class _MessagesToolLoopStrategy:
    """``amessages`` is resolved as a module global at call time so tests can monkeypatch
    ``gateway.services.mcp_loop_messages.amessages``.
    """

    transcript_key = "messages"

    def __init__(
        self,
        *,
        native_tools: frozenset[str] = frozenset(),
        emit_native_mcp: bool = False,
        budget: ToolUseBudget | None = None,
        container: ContainerLease | None = None,
        native_capture: NativeToolCapture | None = None,
    ) -> None:
        # Each native tool's blocks go out only to a client that declared it in Anthropic's own
        # vocabulary.
        self._native_tools = native_tools
        self._emit_native_mcp = emit_native_mcp
        self._budget = budget
        # The sandbox is reported on the message as Anthropic reports its own, so an SDK client
        # reads it off the response and sends it back to resume.
        self._container = container
        self._native_capture = native_capture

    def _native_sink(self, blocks: list[Any]) -> _NativeSink | None:
        return _NativeSink(self._native_tools, blocks) if self._native_tools else None

    def coerce_transcript(self, value: Any) -> list[Any]:
        return list(value or [])

    def convert_pool_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return openai_to_anthropic_tools(tools)

    async def call(self, kwargs: dict[str, Any]) -> MessageResponse:
        options = {"native_capture": self._native_capture} if self._native_capture is not None else {}
        result: MessageResponse = await call_messages(amessages, kwargs, **options)
        return result

    def new_usage_accumulator(self) -> _MessagesUsageAccumulator:
        return {
            "input": 0,
            "output": 0,
            "cache_read": 0,
            "cache_creation": 0,
            "web_search_requests": 0,
            "web_fetch_requests": 0,
            "containers": set(),
            "iterations": [],
            "rounds": [],
            "native_blocks": [],
        }

    def output_tokens(self, acc: _MessagesUsageAccumulator) -> int:
        return acc["output"]

    def accumulate_usage(self, acc: _MessagesUsageAccumulator, result: MessageResponse) -> None:
        acc["containers"].update(provider_message_containers(result.container))
        if result.usage:
            input_tokens = result.usage.input_tokens or 0
            output_tokens = result.usage.output_tokens or 0
            cache_read = result.usage.cache_read_input_tokens
            cache_creation = result.usage.cache_creation_input_tokens or 0
            one_hour = _cache_creation_1h_input_tokens(result.usage)
            acc["input"] += input_tokens
            acc["output"] += output_tokens
            acc["cache_read"] += cache_read or 0
            acc["cache_creation"] += cache_creation
            searches, fetches = _server_tool_requests(result.usage)
            acc["web_search_requests"] += searches
            acc["web_fetch_requests"] += fetches
            sent = list(result.usage.iterations or [])
            acc["iterations"].extend(sent)
            acc["rounds"].append((sent or None, (input_tokens, output_tokens, cache_read, cache_creation, one_hour)))

    def fold_usage(self, result: MessageResponse, acc: _MessagesUsageAccumulator) -> None:
        _fold_usage(result, acc)
        iterations = _settled_iterations(acc["rounds"])
        if result.usage is not None and iterations:
            result.usage = type(result.usage).model_validate({**result.usage.model_dump(), "iterations": iterations})
        fold_code_sessions(result.usage, acc["containers"])
        if self._container is not None:
            result.container = _beta_container(self._container)
        # The loop consumed the model's own tool_use blocks, so a native client needs these
        # prepended to know a search happened.
        if acc["native_blocks"]:
            try:
                result.content = [*acc["native_blocks"], *(result.content or [])]
            except (AttributeError, TypeError):
                logger.warning("Could not add native server-tool blocks to the response content")

    def exit_before_split(self, result: MessageResponse) -> bool:
        # A round stopped for any reason but ``tool_use`` (token limit, refusal) may hold a call
        # with cut input.
        return result.stop_reason != "tool_use"

    def split_owned(self, result: MessageResponse, pool: ToolBackend) -> tuple[list[Any], bool]:
        return _split_tool_uses(list(result.content or []), pool)

    async def execute_owned(
        self, pool: ToolBackend, owned: list[Any], acc: _MessagesUsageAccumulator | None = None
    ) -> list[dict[str, Any]]:
        native_sink = self._native_sink(acc["native_blocks"]) if acc is not None else None
        return await _execute_tool_uses(
            pool,
            owned,
            native=native_sink,
            budget=self._budget,
        )

    def filter_owned(self, result: MessageResponse, owned: list[Any], pool: ToolBackend) -> None:
        owned_ids = {b.id for b in owned}
        content = list(result.content or [])
        try:
            result.content = [
                b
                for b in content
                if not (getattr(b, "type", None) == "tool_use" and getattr(b, "id", None) in owned_ids)
            ]
        except (AttributeError, TypeError):
            logger.warning(
                "Anthropic-mixed: could not filter content on response; client will see tool_use "
                "blocks the gateway already executed (no-op on the client side).",
            )

    def end_answer(self, result: MessageResponse) -> None:
        if not any(getattr(block, "type", None) == "tool_use" for block in result.content or []):
            result.stop_reason = "end_turn"

    async def advance_transcript(
        self,
        transcript: list[Any],
        result: MessageResponse,
        owned: list[Any],
        pool: ToolBackend,
        acc: Any = None,
    ) -> None:
        content = list(result.content or [])
        transcript.append({"role": "assistant", "content": _content_to_dicts(content)})
        native_sink = self._native_sink(acc["native_blocks"]) if acc is not None else None
        transcript.append(
            {
                "role": "user",
                "content": await _execute_tool_uses(
                    pool,
                    owned,
                    native=native_sink,
                    budget=self._budget,
                ),
            }
        )

    async def open_stream(self, kwargs: dict[str, Any]) -> AsyncIterator[MessageStreamEvent]:
        options = {"native_capture": self._native_capture} if self._native_capture is not None else {}
        stream: AsyncIterator[MessageStreamEvent] = await call_messages(amessages, kwargs, **options)
        return stream

    def new_stream_state(self) -> _MessagesStreamState:
        return _MessagesStreamState()

    def new_stream_accumulator(self) -> _MessagesStreamAccumulator:
        # Only the first ``message_start`` is forwarded and blocks renumbered: SDK stream
        # accumulators reject a second start or reused index 0.
        return {
            "output_tokens": 0,
            "input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_creation_1h_input_tokens": 0,
            "web_search_requests": 0,
            "web_fetch_requests": 0,
            "containers": set(),
            "started": 0,
            "next_index": 0,
            "iterations": [],
            "rounds": [],
            "applied_edits": [],
        }

    def observe(
        self,
        state: _MessagesStreamState,
        event: MessageStreamEvent,
        pool: ToolBackend,
        acc: _MessagesStreamAccumulator,
    ) -> tuple[StreamAction, MessageStreamEvent]:
        event_type = getattr(event, "type", None)

        if event_type == "message_start":
            # Held, not counted: the round's own figure is settled when its delta arrives, so a
            # delta that grew past its start is not lost.
            _fold_message_start_usage(event, state)
            state.round_settled = False
            if acc["started"]:
                return StreamAction.DEFER, event
            acc["started"] = 1
            if self._container is not None:
                _attach_container(event, self._container)
            return StreamAction.FORWARD, event

        if event_type == "content_block_start":
            block = event.content_block  # type: ignore[union-attr]
            idx = event.index  # type: ignore[union-attr]
            if block is not None and hasattr(block, "model_dump"):
                state.blocks_by_index[idx] = block.model_dump(exclude_none=True)
            else:
                state.blocks_by_index[idx] = dict(block) if isinstance(block, dict) else {}
            recorded = state.blocks_by_index[idx]
            if recorded.get("type") in _STREAMED_INPUT_BLOCKS:
                state.tool_use_json_bufs[idx] = ""
            if recorded.get("type") == "tool_use" and pool.owns_tool(recorded.get("name", "")):
                state.hidden_indices.add(idx)
                return StreamAction.DEFER, event
            return StreamAction.FORWARD, _reindexed(event, self._visible_for(state, acc, idx))

        elif event_type == "content_block_delta":
            idx = event.index  # type: ignore[union-attr]
            delta = event.delta  # type: ignore[union-attr]
            dtype = getattr(delta, "type", None)
            block_dict = state.blocks_by_index.get(idx)
            if block_dict is None:
                pass
            elif dtype == "input_json_delta" and idx in state.tool_use_json_bufs:
                state.tool_use_json_bufs[idx] += getattr(delta, "partial_json", "") or ""
            elif dtype == "text_delta":
                block_dict["text"] = (block_dict.get("text") or "") + (getattr(delta, "text", "") or "")
            elif dtype == "compaction_delta":
                block_dict["content"] = (block_dict.get("content") or "") + (getattr(delta, "content", "") or "")
            elif dtype == "thinking_delta":
                block_dict["thinking"] = (block_dict.get("thinking") or "") + (getattr(delta, "thinking", "") or "")
            elif dtype == "signature_delta":
                block_dict["signature"] = (block_dict.get("signature") or "") + (getattr(delta, "signature", "") or "")

        elif event_type == "message_delta":
            delta = getattr(event, "delta", None)
            acc["containers"].update(provider_message_containers(getattr(delta, "container", None)))
            state.stop_reason = getattr(event.delta, "stop_reason", None) or state.stop_reason  # type: ignore[union-attr]
            state.deferred_terminal.append(event)
            _fold_round_usage(event, state, acc)
            return StreamAction.DEFER, event

        elif event_type == "message_stop":
            state.deferred_terminal.append(event)
            return StreamAction.BREAK, event

        idx = getattr(event, "index", None)
        if isinstance(idx, int):
            if idx in state.hidden_indices:
                return StreamAction.DEFER, event
            return StreamAction.FORWARD, _reindexed(event, self._visible_for(state, acc, idx))
        return StreamAction.FORWARD, event

    @staticmethod
    def _visible_for(state: _MessagesStreamState, acc: _MessagesStreamAccumulator, idx: int) -> int:
        if idx not in state.visible_index:
            state.visible_index[idx] = acc["next_index"]
            acc["next_index"] += 1
        return state.visible_index[idx]

    def stream_exiting(self, state: _MessagesStreamState, pool: ToolBackend) -> bool:
        owned_specs: list[dict[str, Any]] = []
        has_foreign = False
        for idx in sorted(state.blocks_by_index):
            block_dict = state.blocks_by_index[idx]
            if block_dict.get("type") != "tool_use":
                continue
            if pool.owns_tool(block_dict.get("name", "")):
                owned_specs.append({"index": idx, **block_dict})
            else:
                has_foreign = True
        state.owned_specs = owned_specs
        return not owned_specs or has_foreign or state.stop_reason != "tool_use"

    async def finalize_exit(
        self,
        state: _MessagesStreamState,
        pool: ToolBackend,
        acc: _MessagesStreamAccumulator,
    ) -> AsyncIterator[MessageStreamEvent]:
        # A mixed batch's withheld gateway tool_use blocks run for their side effects, as the non-
        # streaming loop does.
        if state.stop_reason == "tool_use" and state.owned_specs:
            # Collected so a native client is owed the pair describing the search even though this
            # round exits for the caller's own tool.
            discarded: list[dict[str, Any]] = []
            async for event in _execute_stream_owned_events(
                state,
                pool,
                acc,
                discarded,
                emit_mcp_activity=self._emit_native_mcp,
                native=self._native_sink(state.native_blocks),
                budget=self._budget,
            ):
                yield event

    def end_stream_answer(self, state: _MessagesStreamState) -> None:
        state.stop_reason = "end_turn"
        for term in state.deferred_terminal:
            delta = getattr(term, "delta", None) if getattr(term, "type", None) == "message_delta" else None
            if delta is not None and getattr(delta, "stop_reason", None) == "tool_use":
                delta.stop_reason = "end_turn"

    def terminal_events(
        self,
        state: _MessagesStreamState,
        acc: _MessagesStreamAccumulator,
    ) -> list[MessageStreamEvent]:
        # Native blocks a mixed-batch exit collected go out first: ``message_delta`` and
        # ``message_stop`` must stay last.
        blocks, state.native_blocks = state.native_blocks, []
        return [
            *self._native_block_events(blocks, acc),
            *(_maybe_fold_message_delta(term, state, acc) for term in state.deferred_terminal),
        ]

    def stream_output_tokens(self, acc: _MessagesStreamAccumulator) -> int:
        return acc["output_tokens"]

    def accumulate_stream_usage(self, acc: _MessagesStreamAccumulator, state: _MessagesStreamState) -> None:
        deltas = [term for term in state.deferred_terminal if getattr(term, "type", None) == "message_delta"]
        # A round's deltas are cumulative, so its output is the latest one's.
        usage = getattr(deltas[-1], "usage", None) if deltas else None
        if usage is not None:
            acc["output_tokens"] += getattr(usage, "output_tokens", 0) or 0
        for term in deltas:
            context_management = getattr(term, "context_management", None)
            if context_management is not None:
                acc["applied_edits"].extend(getattr(context_management, "applied_edits", None) or [])

    @staticmethod
    def _native_block_events(blocks: list[Any], acc: _MessagesStreamAccumulator) -> list[Any]:
        """No ``input_json_delta``: the SDK accumulator appends the start block wholesale and
        overwrites ``input`` only on a delta, so the query is kept.
        """
        return [event for block in blocks for event in _content_block_events(block, acc)]

    def synthetic_events(self, state: _MessagesStreamState, acc: _MessagesStreamAccumulator) -> list[Any]:
        blocks, state.native_blocks = state.native_blocks, []
        return self._native_block_events(blocks, acc)

    async def advance_stream_transcript(
        self,
        transcript: list[Any],
        state: _MessagesStreamState,
        pool: ToolBackend,
        acc: _MessagesStreamAccumulator,
    ) -> AsyncIterator[MessageStreamEvent]:
        assistant_content: list[dict[str, Any]] = []
        for idx in sorted(state.blocks_by_index):
            block_dict = state.blocks_by_index[idx]
            # An empty buffer is a client tool with no arguments. A server tool with no deltas
            # already carries its input on the start block, so that object is left in place.
            if block_dict.get("type") == "tool_use" or state.tool_use_json_bufs.get(idx):
                block_dict = {**block_dict, "input": _parsed_stream_input(state, {"index": idx})}
            assistant_content.append(block_dict)

        transcript.append({"role": "assistant", "content": assistant_content})
        tool_results: list[dict[str, Any]] = []
        async for event in _execute_stream_owned_events(
            state,
            pool,
            acc,
            tool_results,
            emit_mcp_activity=self._emit_native_mcp,
            native=self._native_sink(state.native_blocks),
            budget=self._budget,
        ):
            yield event
        transcript.append({"role": "user", "content": tool_results})


_MESSAGES_STRATEGY = _MessagesToolLoopStrategy()


def _beta_container(lease: ContainerLease) -> BetaContainer:
    return BetaContainer(id=lease.container_id, expires_at=lease.expires_at)


def _attach_container(event: Any, lease: ContainerLease) -> None:
    message = getattr(event, "message", None)
    if message is None:
        return
    try:
        message.container = _beta_container(lease)
    except (AttributeError, TypeError, ValueError):
        logger.warning("Could not report the container on the message_start event")


def _strategy_for(
    native_tools: frozenset[str],
    budget: ToolUseBudget | None,
    *,
    emit_native_mcp: bool = False,
    container: ContainerLease | None = None,
    native_capture: NativeToolCapture | None = None,
) -> _MessagesToolLoopStrategy:
    """A budget, a container and a trace capture each belong to one request, so a request carrying
    any never reuses the module-level instance.
    """
    if not native_tools and not emit_native_mcp and budget is None and container is None and native_capture is None:
        return _MESSAGES_STRATEGY
    return _MessagesToolLoopStrategy(
        native_tools=native_tools,
        emit_native_mcp=emit_native_mcp,
        budget=budget,
        container=container,
        native_capture=native_capture,
    )


async def anthropic_tool_loop(
    *,
    completion_kwargs: dict[str, Any],
    pool: ToolBackend,
    max_iterations: int,
    on_first_response: Callable[[], None] | None = None,
    native_tools: frozenset[str] = frozenset(),
    use_budget: ToolUseBudget | None = None,
    container: ContainerLease | None = None,
    round_gate: RoundGate | None = None,
    native_capture: NativeToolCapture | None = None,
) -> MessageResponse:
    """A mixed batch's owned subset runs for its side effects and is filtered out of the response,
    so the caller sees only what it can dispatch.
    """
    return await run_tool_loop(
        strategy=_strategy_for(native_tools, use_budget, container=container, native_capture=native_capture),
        native_capture=native_capture,
        completion_kwargs=completion_kwargs,
        pool=pool,
        max_iterations=max_iterations,
        on_first_response=on_first_response,
        round_gate=round_gate,
        use_budget=use_budget,
    )


async def anthropic_tool_loop_stream(
    *,
    completion_kwargs: dict[str, Any],
    pool: ToolBackend,
    max_iterations: int,
    native_tools: frozenset[str] = frozenset(),
    emit_native_mcp: bool = False,
    use_budget: ToolUseBudget | None = None,
    container: ContainerLease | None = None,
    on_first_response: Callable[[], None] | None = None,
    round_gate: RoundGate | None = None,
    rounds: LoopRounds | None = None,
    native_capture: NativeToolCapture | None = None,
) -> AsyncGenerator[MessageStreamEvent, None]:
    """The terminal events of an iteration about to continue are withheld: a new ``message_start``
    after the message ended confuses SDK consumers.
    """
    # ``aclosing`` propagates downstream closes (client disconnect) to the upstream provider stream
    # instead of waiting for generator finalization.
    async with aclosing(
        run_tool_loop_stream(
            strategy=_strategy_for(
                native_tools,
                use_budget,
                emit_native_mcp=emit_native_mcp,
                container=container,
                native_capture=native_capture,
            ),
            completion_kwargs=completion_kwargs,
            pool=pool,
            max_iterations=max_iterations,
            on_first_response=on_first_response,
            round_gate=round_gate,
            use_budget=use_budget,
            rounds=rounds,
            native_capture=native_capture,
        )
    ) as inner:
        async for event in inner:
            yield event
