"""Anthropic Messages API variant of the MCP tool-use loop.

Mirrors :mod:`gateway.services.mcp_loop` but speaks the Anthropic wire shape:
``content`` blocks instead of ``tool_calls``, ``tool_use`` / ``tool_result``
blocks, ``stop_reason == "tool_use"`` as the round-continuation signal.

The loop skeleton itself lives in :mod:`gateway.services._tool_loop`; this
module supplies the Anthropic strategy and thin public wrappers.

The duck-typed pool interface (``owns_tool`` / ``call_tool`` /
``openai_tools`` / ``purpose_hints``) is reused unchanged; the
``openai_tools`` shape is converted at the boundary in :mod:`tool_format`.
"""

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
)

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
from gateway.services.code_execution import ContainerLease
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
    """MCP-specific capabilities used to emit streaming activity blocks."""

    def server_name_for_tool(self, name: str) -> str | None: ...

    async def call_tool_outcome(self, name: str, arguments: dict[str, Any]) -> MCPToolCallOutcome: ...


# Re-export so callers in routes/messages.py have a single import surface.
__all__ = [
    "DEFAULT_MAX_TOOL_ITERATIONS",
    "MAX_TOOL_ITERATIONS_CAP",
    "MaxToolIterationsExceeded",
    "MCP_ACTIVITY_ID_PREFIX",
    "MCP_CLIENT_BETA",
    "anthropic_tool_loop",
    "anthropic_tool_loop_stream",
]


# Provenance marker for MCP activity blocks minted by this gateway. Clients may
# echo the accumulated assistant message on their next request; the Messages
# route uses this prefix to remove only our synthetic pair while preserving
# provider-native MCP blocks.
MCP_ACTIVITY_ID_PREFIX = "otari_mcptoolu_"

# Anthropic beta capability a caller must declare before the Messages stream
# includes the beta-only MCP activity block vocabulary.
MCP_CLIENT_BETA = "mcp-client-2025-11-20"


class _NativeSink:
    """The native blocks one iteration collects, and the tools whose calls belong in them.

    A request may declare one tool in a provider's words and another in the gateway's,
    so a call is dropped unless this caller asked to hear about its tool.
    """

    def __init__(self, tools: frozenset[str], blocks: list[Any]) -> None:
        self._tools = tools
        self._blocks = blocks

    def wants(self, name: str) -> bool:
        return name in self._tools

    def extend(self, blocks: list[Any]) -> None:
        self._blocks.extend(blocks)


def _refused_result(call: NativeCall, native: _NativeSink | None, reason: Refusal) -> dict[str, Any]:
    """The tool_result for a call refused before it ran, collecting its native blocks."""
    if native is not None and native.wants(call.name):
        rendering = native_rendering(call.name, Dialect.MESSAGES)
        if rendering is not None:
            native.extend(rendering.refused(call, reason))
    error = MAX_USES_EXCEEDED_ERROR if reason is Refusal.CALL_LIMIT else INVALID_ARGUMENTS_ERROR
    return {"type": "tool_result", "tool_use_id": call.id, "content": error}


def _native_blocks_for_call(pool: ToolBackend, call: NativeCall) -> list[Any]:
    """Native blocks describing one gateway tool call, if its tool has any in this dialect.

    An MCP call has no Anthropic block that would be honest to emit and stays invisible.
    """
    rendering = native_rendering(call.name, Dialect.MESSAGES)
    return rendering.ran(call, pool) if rendering is not None else []


def _split_tool_uses(
    content: list[Any],
    pool: ToolBackend,
) -> tuple[list[Any], bool]:
    """Return (owned_tool_use_blocks, has_foreign).

    Walks ``content`` for blocks with ``type == "tool_use"`` and partitions
    them by ``pool.owns_tool(block.name)``. Foreign = caller-supplied tool the
    gateway can't execute itself; the caller dispatches it.
    """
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
    """Run each owned tool_use block and return the Anthropic tool_result blocks.

    Tool failures convert to a ``[tool error] ...`` string in the result so the
    model can recover. Only cancellation-class exceptions
    (``asyncio.CancelledError``, ``KeyboardInterrupt``) escape; they inherit
    from ``BaseException`` and skip the ``Exception`` clause. Same idiom as
    :func:`gateway.services.mcp_loop._execute_mcp_calls`.

    When ``native`` is given, each call appends the native server-tool blocks
    describing it, per :func:`_native_blocks_for_call`. Collecting immediately after
    each awaited call is what makes the backend's result buffer safe, since the calls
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
    """Serialize a list of Anthropic content blocks back to wire shape.

    The model returned them as pydantic objects (TextBlock, ToolUseBlock,
    ThinkingBlock, ...); when we feed them back as an assistant message on the
    next turn, Anthropic expects plain dicts.
    """
    out: list[dict[str, Any]] = []
    for block in content:
        if hasattr(block, "model_dump"):
            out.append(block.model_dump(exclude_none=True))
        elif isinstance(block, dict):
            out.append(block)
        else:
            # Defensive: any_llm should always hand us pydantic models, but
            # if a provider adapter returns a raw dict-like, accept it.
            out.append(dict(block))
    return out


class _MessagesUsageAccumulator(TypedDict):
    input: int
    output: int
    cache_read: int
    cache_creation: int
    # The provider's own server-tool calls over every round, which a round's usage counts for that round only.
    web_search_requests: int
    web_fetch_requests: int
    # Every round's iterated usage, in order, as ``_settled_iterations`` takes it.
    iterations: list[Any]
    rounds: list[tuple[list[Any] | None, tuple[int, int, int, int, int]]]
    # Native server-tool blocks for the searches this loop ran, prepended to the
    # final content by ``fold_usage``. Always present, only filled when the
    # strategy was built with native emission on.
    native_blocks: list[Any]


def _fold_usage(result: MessageResponse, acc: _MessagesUsageAccumulator) -> None:
    """Replace ``result.usage`` token counts with the loop's running totals.

    Mirrors :func:`gateway.services.mcp_loop._fold_usage` but in Anthropic
    field naming, where cached input is counted apart from ``input_tokens``.
    """
    if result.usage is None:
        return
    result.usage.input_tokens = acc["input"]
    result.usage.output_tokens = acc["output"]
    if acc["cache_read"]:
        result.usage.cache_read_input_tokens = acc["cache_read"]
    if acc["cache_creation"]:
        result.usage.cache_creation_input_tokens = acc["cache_creation"]
    if acc["web_search_requests"] or acc["web_fetch_requests"]:
        result.usage.server_tool_use = ServerToolUsage(
            web_search_requests=acc["web_search_requests"], web_fetch_requests=acc["web_fetch_requests"]
        )


def _server_tool_requests(usage: Any) -> tuple[int, int]:
    """The searches and fetches the provider ran itself, as one round's usage reports them."""
    server_tool_use = getattr(usage, "server_tool_use", None)
    return (
        getattr(server_tool_use, "web_search_requests", None) or 0,
        getattr(server_tool_use, "web_fetch_requests", None) or 0,
    )


class _MessagesStreamAccumulator(TypedDict):
    output_tokens: int
    # Every round's input and cache tokens, each at the figure its delta reports where
    # that reports one and its start's otherwise, carried by the delta that ends the stream.
    input_tokens: int
    cache_read_input_tokens: int
    cache_creation_input_tokens: int
    # The one-hour slice of those cache writes, which bills at its own, dearer rate.
    cache_creation_1h_input_tokens: int
    # The provider's own server-tool calls over every round.
    web_search_requests: int
    web_fetch_requests: int
    started: int
    next_index: int
    iterations: list[Any]
    # What each round contributes to the delta settlement prices, in order: its own
    # iterations where it sent some, else its own tokens and one-hour cache writes,
    # written out only when settlement cannot price those from the delta itself.
    rounds: list[tuple[list[Any] | None, tuple[int, int, int, int, int]]]
    applied_edits: list[Any]


def _cache_creation_1h_input_tokens(usage: Any) -> int:
    """Read the one-hour slice of a round's cache writes, ``0`` where it breaks them out none."""
    cache_creation = getattr(usage, "cache_creation", None)
    if isinstance(cache_creation, dict):
        return cache_creation.get("ephemeral_1h_input_tokens", 0) or 0
    return getattr(cache_creation, "ephemeral_1h_input_tokens", 0) or 0


def _fold_message_start_usage(event: Any, state: _MessagesStreamState) -> None:
    """Hold a round's ``message_start`` usage until its ``message_delta`` settles the round.

    Anthropic reports a round's input and cache tokens there and leaves them
    unset on its delta, while the Responses bridge reports them only on the delta.
    """
    state.start_usage = getattr(getattr(event, "message", None), "usage", None)


def _round_figures(usage: Any, start: Any) -> tuple[int, int, int, int]:
    """A round's input, cache-read and cache-write tokens, and its one-hour cache writes.

    A field's figure is the delta's where it is non-zero, else the start's, which
    includes the one-hour split. A delta's figures are cumulative within its round,
    so a round whose delta grew past its start, which a native server tool run
    mid-round can do, is counted at the delta's figure.
    """
    fields = [
        (getattr(usage, field, 0) or 0) or (getattr(start, field, 0) or 0)
        for field in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
    ]
    one_hour = _cache_creation_1h_input_tokens(usage) or _cache_creation_1h_input_tokens(start)
    return fields[0], fields[1], fields[2], one_hour


def _fold_round_usage(event: Any, state: _MessagesStreamState, acc: _MessagesStreamAccumulator) -> None:
    """Add the round that ``event`` ends to ``acc``, once, at the latest figure the round reports.

    Its server-tool calls and iterations are its own once too, which settlement
    never prices. The forwarded start settles the round's input and cache figures
    on its own, and the total on the last delta replaces them.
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
            ("cache_read_input_tokens", cache_read),
            ("cache_creation_input_tokens", cache_write),
            ("cache_creation_1h_input_tokens", one_hour),
            ("web_search_requests", searches or start_searches),
            ("web_fetch_requests", fetches or start_fetches),
        )
    }
    for field, value in contribution.items():
        acc[field] += value  # type: ignore[literal-required]
    acc["iterations"].extend(sent)
    figures = (
        contribution["input_tokens"],
        round_output,
        contribution["cache_read_input_tokens"],
        contribution["cache_creation_input_tokens"],
        contribution["cache_creation_1h_input_tokens"],
    )
    acc["rounds"].append((sent or None, figures))
    state.round_contribution = (contribution, len(sent))


def _unfold_round(state: _MessagesStreamState, acc: _MessagesStreamAccumulator) -> None:
    """Take back the contribution an earlier ``message_delta`` of this round added.

    A round may send more than one ``message_delta``, each cumulative within the
    round, so the latest one replaces what the earlier one counted.
    """
    contribution, sent_count = state.round_contribution
    for field, value in contribution.items():
        acc[field] -= value  # type: ignore[literal-required]
    if sent_count:
        del acc["iterations"][-sent_count:]
    acc["rounds"].pop()


def _settled_iterations(rounds: list[tuple[list[Any] | None, tuple[int, int, int, int, int]]]) -> list[Any]:
    """The iterations settlement prices usage from, one contribution per round.

    Settlement prices a usage's iterations in place of its totals, so the list has
    to add up to what the rounds spent. A round that sent iterations of its own is
    priced from those, at its own output. Every other round is written out at its
    own figures, which the usage cannot carry for it once an earlier round sent
    iterations, or once a round writes one-hour cache that the usage aggregates.
    When no round sends any and none writes one-hour cache, the list is empty and
    settlement prices the usage's totals, as without the loop.
    """
    if all(sent is None and not one_hour for sent, (_, _, _, _, one_hour) in rounds):
        return []
    entries: list[Any] = []
    for sent, (input_tokens, output_tokens, cache_read, cache_write, one_hour) in rounds:
        if sent is not None:
            entries.extend(sent)
            continue
        entries.append(
            {
                "type": "message",
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cache_read_input_tokens": cache_read,
                "cache_creation_input_tokens": cache_write,
                "cache_creation": {
                    "ephemeral_5m_input_tokens": cache_write - one_hour,
                    "ephemeral_1h_input_tokens": one_hour,
                },
            }
        )
    return entries


def _maybe_fold_message_delta(event: Any, state: _MessagesStreamState, acc: _MessagesStreamAccumulator) -> Any:
    """Fold the loop's usage and context-management telemetry onto the delta that ends the stream."""
    if getattr(event, "type", None) != "message_delta":
        return event
    usage = getattr(event, "usage", None)
    if usage is None or not hasattr(usage, "model_copy"):
        return event

    # Settlement keeps the last non-zero figure per field, so the delta that ends
    # the stream carries every round's total, and the iterations that settle it.
    output_tokens = (usage.output_tokens or 0) + acc["output_tokens"]
    usage_update: dict[str, Any] = {"output_tokens": output_tokens}
    for field in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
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
        # Validated, so the iterations reach settlement as the model it prices them
        # from, and the delta's own breakdown, which it cannot read, is dropped.
        event_update["usage"] = type(usage).model_validate(
            {**usage.model_dump(), **usage_update, "cache_creation": None}
        )
    else:
        event_update["usage"] = usage.model_copy(update=usage_update)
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
    """Return ``event`` with its content-block ``index`` set to ``visible_index``.

    A no-op when the index already matches, which is every event of a
    single-iteration stream, so the common case stays byte-identical and no
    pydantic copy is made.
    """
    if getattr(event, "index", None) == visible_index or not hasattr(event, "model_copy"):
        return event
    return event.model_copy(update={"index": visible_index})


class _MessagesStreamState:
    """Per-iteration bookkeeping for the Anthropic streaming loop.

    All blocks (text, tool_use, thinking, redacted_thinking, ...) are tracked
    by their original ``content_block_start.index`` so the assistant message
    fed back into the next round preserves the model's original ordering and
    doesn't silently drop non-text / non-tool_use block types. The per-tool_use
    JSON-arg buffer is stored separately so no internal field has to be
    stripped before serializing the assistant message.
    """

    def __init__(self) -> None:
        self.blocks_by_index: dict[int, dict[str, Any]] = {}
        self.tool_use_json_bufs: dict[int, str] = {}
        # Native server-tool blocks for this iteration's searches, drained by
        # ``synthetic_events`` into content_block start/stop pairs.
        self.native_blocks: list[Any] = []
        self.stop_reason: str | None = None
        self.deferred_terminal: list[MessageStreamEvent] = []
        self.owned_specs: list[dict[str, Any]] = []
        # Blocks the gateway runs itself. Their caller-owned ``tool_use`` events are
        # swallowed because the gateway consumes them. MCP calls may instead get a
        # server-owned ``mcp_tool_use`` / ``mcp_tool_result`` representation.
        self.hidden_indices: set[int] = set()
        # Upstream block index -> the index the client sees. Each iteration's
        # blocks start again at 0 upstream, but the client is being shown one
        # single message, so forwarded blocks are renumbered.
        self.visible_index: dict[int, int] = {}
        # The usage this iteration's ``message_start`` reported, held until its
        # ``message_delta`` settles the round.
        self.start_usage: Any = None
        # Whether the round was added to the totals, which happens once.
        self.round_settled = False
        self.round_start: Any = None
        self.round_contribution: tuple[dict[str, int], int] = ({}, 0)


def _parsed_stream_input(state: _MessagesStreamState, spec: dict[str, Any]) -> dict[str, Any]:
    """One buffered tool input as the assistant turn replays it, an empty object where it is not one."""
    try:
        value = json.loads(state.tool_use_json_bufs.get(spec["index"], "") or "{}")
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _as_mcp_tool_backend(pool: ToolBackend) -> MCPToolBackend | None:
    """Narrow ``pool`` when it exposes the MCP streaming activity surface."""
    return pool if isinstance(pool, MCPToolBackend) else None


def _mcp_server_name(pool: MCPToolBackend | None, tool_name: str) -> str | None:
    """Return MCP ownership metadata when ``pool`` is an MCP client pool."""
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
    """Return model content, activity content, error status, and transport status."""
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
    """A complete synthetic content block at the next client-visible index."""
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
    """Execute owned calls and optionally yield MCP activity representations.

    A search past ``budget``, or a call whose arguments are not a JSON object, is
    refused before it reaches the backend, so it emits no activity for work that
    never happened and spends nothing.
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
    """Anthropic Messages strategy for the generic tool loop.

    ``amessages`` is resolved as a module global at call time so tests can
    monkeypatch ``gateway.services.mcp_loop_messages.amessages``.

    Native server-tool emission, MCP activity emission and trace capture are
    per-request capabilities, so a request wanting any gets its own strategy instance
    rather than sharing the module-level default one.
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
        # The gateway-run tools this caller declared in Anthropic's own words, so
        # each one's blocks go out only to a client that asked in the vocabulary.
        self._native_tools = native_tools
        self._emit_native_mcp = emit_native_mcp
        # Absent unless the caller capped the searches, so the shared instance in
        # ``_strategy_for`` stays free of per-request state.
        self._budget = budget
        # The sandbox this request holds, reported where Anthropic reports its
        # own: on the message, so an SDK client reads it off the response and
        # sends it back to resume the workspace.
        self._container = container
        self._native_capture = native_capture

    def _native_sink(self, blocks: list[Any]) -> _NativeSink | None:
        """A sink over ``blocks`` when native emission is on, else ``None`` (collect nothing)."""
        return _NativeSink(self._native_tools, blocks) if self._native_tools else None

    def coerce_transcript(self, value: Any) -> list[Any]:
        return list(value or [])

    def convert_pool_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return openai_to_anthropic_tools(tools)

    # ---- non-streaming hooks ----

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
            "iterations": [],
            "rounds": [],
            "native_blocks": [],
        }

    def output_tokens(self, acc: _MessagesUsageAccumulator) -> int:
        return acc["output"]

    def accumulate_usage(self, acc: _MessagesUsageAccumulator, result: MessageResponse) -> None:
        if result.usage:
            input_tokens = result.usage.input_tokens or 0
            output_tokens = result.usage.output_tokens or 0
            cache_read = result.usage.cache_read_input_tokens or 0
            cache_creation = result.usage.cache_creation_input_tokens or 0
            one_hour = _cache_creation_1h_input_tokens(result.usage)
            acc["input"] += input_tokens
            acc["output"] += output_tokens
            acc["cache_read"] += cache_read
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
            # Validated, so each written-out round is the usage model settlement
            # reads its figures from rather than a dict it sees no tokens on.
            result.usage = type(result.usage).model_validate({**result.usage.model_dump(), "iterations": iterations})
        if self._container is not None:
            result.container = _beta_container(self._container)
        # Prepend the native blocks for the searches this loop ran. The loop consumed
        # the model's own tool_use blocks, so without these a native client has no
        # way to know a search happened; they come first because they did.
        if acc["native_blocks"]:
            try:
                result.content = [*acc["native_blocks"], *(result.content or [])]
            except (AttributeError, TypeError):
                logger.warning("Could not add native server-tool blocks to the response content")

    def exit_before_split(self, result: MessageResponse) -> bool:
        # A round that stopped for any reason but ``tool_use`` (the token limit, a
        # refusal) may hold a call with cut input, even beside the caller's own calls.
        return result.stop_reason != "tool_use"

    def split_owned(self, result: MessageResponse, pool: ToolBackend) -> tuple[list[Any], bool]:
        return _split_tool_uses(list(result.content or []), pool)

    async def execute_owned(
        self, pool: ToolBackend, owned: list[Any], acc: _MessagesUsageAccumulator | None = None
    ) -> list[dict[str, Any]]:
        # Reached on the mixed-batch exit, where the owned subset runs for its side
        # effects. Collect its native blocks too: ``fold_usage`` runs on that path and
        # prepends them, so a native client still sees the search it paid for.
        native_sink = self._native_sink(acc["native_blocks"]) if acc is not None else None
        return await _execute_tool_uses(
            pool,
            owned,
            native=native_sink,
            budget=self._budget,
        )

    def filter_owned(self, result: MessageResponse, owned: list[Any], pool: ToolBackend) -> None:
        # Mixed batch: the owned subset was executed for its side effects;
        # filter it from the returned content so the caller only sees blocks
        # it can dispatch. Mirrors the chat-completions mixed-batch handling.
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
        """End the round as an answer once the gateway's calls are dropped and none of the caller's remain."""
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
        # All-owned: continue the loop. Append the assistant turn (so the model
        # sees its own tool_use blocks) and a user turn carrying tool_result.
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

    # ---- streaming hooks ----

    async def open_stream(self, kwargs: dict[str, Any]) -> AsyncIterator[MessageStreamEvent]:
        options = {"native_capture": self._native_capture} if self._native_capture is not None else {}
        stream: AsyncIterator[MessageStreamEvent] = await call_messages(amessages, kwargs, **options)
        return stream

    def new_stream_state(self) -> _MessagesStreamState:
        return _MessagesStreamState()

    def new_stream_accumulator(self) -> _MessagesStreamAccumulator:
        # output_tokens and telemetry come from dropped intermediate
        # ``message_delta`` events. The final forwarded delta carries the
        # accumulated values so clients see the complete logical response.
        #
        # started / next_index: the client is shown ONE message even though the
        # gateway may have consumed several upstream ones, so only the first
        # ``message_start`` is forwarded and forwarded blocks are renumbered
        # continuously. Without this a tool-loop stream contains two
        # ``message_start`` events and reuses block index 0, which every SDK
        # stream accumulator rejects.
        return {
            "output_tokens": 0,
            "input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_creation_1h_input_tokens": 0,
            "web_search_requests": 0,
            "web_fetch_requests": 0,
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
            # Held, not counted: the round's own figure is settled when its delta
            # arrives, so a delta that grew past its start is not lost.
            _fold_message_start_usage(event, state)
            state.round_settled = False
            if acc["started"]:
                # A hidden round: the client saw the first envelope, so this round's
                # usage is folded onto the final delta rather than dropped.
                return StreamAction.DEFER, event
            # One envelope per response, no matter how many upstream messages the
            # tool loop consumed to produce it.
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
            if recorded.get("type") == "tool_use":
                state.tool_use_json_bufs[idx] = ""
                if pool.owns_tool(recorded.get("name", "")):
                    # Still recorded above: the loop needs the block and its
                    # buffered arguments to execute the call. Just not shown.
                    state.hidden_indices.add(idx)
                    return StreamAction.DEFER, event
            return StreamAction.FORWARD, _reindexed(event, self._visible_for(state, acc, idx))

        elif event_type == "content_block_delta":
            idx = event.index  # type: ignore[union-attr]
            delta = event.delta  # type: ignore[union-attr]
            dtype = getattr(delta, "type", None)
            block_dict = state.blocks_by_index.get(idx)
            if block_dict is None:
                pass  # delta for an unknown index; defensive no-op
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
            state.stop_reason = getattr(event.delta, "stop_reason", None) or state.stop_reason  # type: ignore[union-attr]
            state.deferred_terminal.append(event)
            # The round is whole now, whichever event reported each of its figures,
            # whether or not the loop continues.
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
        """The client-visible index for an upstream block index, assigned in order."""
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
        # Loop exits when: no tool_use blocks, stop_reason isn't tool_use,
        # the batch is mixed/foreign, or nothing owned. In all of those cases
        # the deferred terminal events get forwarded (and the message_delta
        # is rewritten to carry cumulative output_tokens from any prior
        # dropped iterations).
        return not owned_specs or has_foreign or state.stop_reason != "tool_use"

    async def finalize_exit(
        self,
        state: _MessagesStreamState,
        pool: ToolBackend,
        acc: _MessagesStreamAccumulator,
    ) -> AsyncIterator[MessageStreamEvent]:
        # Mixed batch: the gateway's tool_use blocks were withheld from the stream, so
        # run them for their side effects rather than dropping the model's request.
        # Matches the non-streaming loop, which executes the owned subset and filters
        # it out of the returned content.
        if state.stop_reason == "tool_use" and state.owned_specs:
            # Collected, not discarded: the search ran, so a native client is owed the
            # pair describing it even though this round exits for the caller to
            # dispatch its own tool. ``terminal_events`` emits them. MCP activity is
            # yielded around the call itself so the start signal is truthful.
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
        # Only the gateway's tool_use blocks reach here, and they were never forwarded.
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
        # Any native blocks a mixed-batch exit collected go out first: they describe
        # work that happened before the message ended, and message_delta /
        # message_stop must stay last.
        blocks, state.native_blocks = state.native_blocks, []
        return [
            *self._native_block_events(blocks, acc),
            *(_maybe_fold_message_delta(term, state, acc) for term in state.deferred_terminal),
        ]

    def stream_output_tokens(self, acc: _MessagesStreamAccumulator) -> int:
        return acc["output_tokens"]

    def accumulate_stream_usage(self, acc: _MessagesStreamAccumulator, state: _MessagesStreamState) -> None:
        deltas = [term for term in state.deferred_terminal if getattr(term, "type", None) == "message_delta"]
        # The round's usage was settled at its delta; this adds the output and the
        # context-management telemetry only the delta carries. A round's deltas are
        # cumulative, so its output is the latest one's.
        usage = getattr(deltas[-1], "usage", None) if deltas else None
        if usage is not None:
            acc["output_tokens"] += getattr(usage, "output_tokens", 0) or 0
        for term in deltas:
            context_management = getattr(term, "context_management", None)
            if context_management is not None:
                acc["applied_edits"].extend(getattr(context_management, "applied_edits", None) or [])

    @staticmethod
    def _native_block_events(blocks: list[Any], acc: _MessagesStreamAccumulator) -> list[Any]:
        """content_block start/stop pairs for ``blocks``, numbered off ``acc``.

        Each block gets a ``content_block_start`` carrying the complete block plus a
        ``content_block_stop``, and no ``input_json_delta``: the SDK accumulator
        appends the start event's block wholesale and only overwrites ``input`` when a
        delta actually arrives, so a start/stop pair preserves the query.
        """
        return [event for block in blocks for event in _content_block_events(block, acc)]

    def synthetic_events(self, state: _MessagesStreamState, acc: _MessagesStreamAccumulator) -> list[Any]:
        """Announce this iteration's gateway-run calls as native content blocks.

        The model's own ``tool_use`` events were swallowed, so each tool's native
        server-tool blocks take their place for a caller that declared the tool
        natively. MCP activity is yielded directly around execution and therefore does
        not pass through this deferred hook.

        Each block gets a ``content_block_start`` carrying the complete block plus a
        ``content_block_stop``, and no ``input_json_delta``: the SDK accumulator
        appends the start event's block wholesale and only overwrites ``input`` when a
        delta actually arrives, so a start/stop pair preserves the query.
        """
        blocks, state.native_blocks = state.native_blocks, []
        return self._native_block_events(blocks, acc)

    async def advance_stream_transcript(
        self,
        transcript: list[Any],
        state: _MessagesStreamState,
        pool: ToolBackend,
        acc: _MessagesStreamAccumulator,
    ) -> AsyncIterator[MessageStreamEvent]:
        # Assistant message for the next round; preserve original block
        # ordering. tool_use blocks pick up the parsed input from their
        # JSON buffer.
        assistant_content: list[dict[str, Any]] = []
        for idx in sorted(state.blocks_by_index):
            block_dict = state.blocks_by_index[idx]
            if block_dict.get("type") == "tool_use":
                spec = {"index": idx}
                block_dict = {**block_dict, "input": _parsed_stream_input(state, spec)}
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
    """Put the held sandbox on a ``message_start``'s message, where Anthropic puts its own."""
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
    """The shared strategy, or a per-request one when any of the options is set.

    A budget, a container and a trace capture each belong to one request, so a
    request carrying any of them never reuses the module-level instance; one
    wanting none of them nor native emission keeps reusing it.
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
    """Non-streaming Anthropic Messages tool-use loop.

    Each iteration calls ``amessages``, walks the response's content blocks for
    ``tool_use`` entries, and if any are gateway-owned, executes them and
    appends the assistant + tool_result messages for the next round.

    Loop terminates when:
      * the response has no ``tool_use`` blocks (final answer);
      * ``stop_reason != "tool_use"`` (model decided to stop);
      * the response contains foreign ``tool_use`` blocks, which are returned
        to the caller for client-side dispatch. If the batch is mixed
        (owned + foreign), the owned subset is executed for its side effects
        but the response is returned with the owned blocks filtered out so
        the caller only sees what it can dispatch.

    Accumulates usage across iterations into the returned ``MessageResponse``.

    ``on_first_response`` follows the provider lock-in contract documented on
    :func:`gateway.services._tool_loop.run_tool_loop`.

    ``native_tools`` names the gateway-run tools whose calls the returned content is
    prefixed with native server-tool blocks for. ``container`` is the sandbox the
    request holds, reported on the returned message.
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
    """Streaming Anthropic Messages tool-use loop.

    Forwards every Anthropic event downstream **except** the terminal
    ``message_delta`` / ``message_stop`` of an iteration that's about to
    continue (a new ``message_start`` after the client thought the message
    ended would confuse most SDK consumers).

    Per iteration:
      1. Set ``stream=True`` on ``amessages`` and iterate the event stream.
      2. Track tool_use content blocks by ``index`` from ``content_block_start``
         (when ``content_block.type == "tool_use"``). Buffer their
         ``input_json_delta`` chunks until ``content_block_stop``.
      3. Forward caller-owned blocks, but hide gateway-owned ``tool_use`` events.
         Defer ``message_delta`` and ``message_stop`` until the loop knows whether
         the logical message will continue.
      4. On ``message_stop``: if all buffered tool uses are gateway-owned, execute
         them, append the hidden call and result to the internal transcript, and
         continue. For a caller that declared :data:`MCP_CLIENT_BETA`, MCP
         execution is represented live as server-owned ``mcp_tool_use`` /
         ``mcp_tool_result`` blocks. If foreign blocks exist or no owned blocks
         were buffered, forward the terminal events and exit.

    Re-emitting a synthetic ``message_start`` for the next iteration is not
    needed because ``amessages`` produces a fresh stream; the next call's
    natural ``message_start`` arrives downstream as if nothing had happened.
    """
    # aclosing makes downstream closes (client disconnect) propagate to the
    # engine generator, and through it to the upstream provider stream,
    # instead of waiting for event-loop async-generator finalization.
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
