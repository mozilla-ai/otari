"""OpenAI Responses API variant of the MCP tool-use loop.

Mirrors :mod:`gateway.services.mcp_loop` and
:mod:`gateway.services.mcp_loop_messages` but speaks the OpenAI Responses wire
shape: ``Response.output`` items (``function_call`` entries) instead of
``tool_calls``; ``function_call_output`` input items as tool results;
``response.output_item.*`` / ``response.function_call_arguments.*`` /
``response.completed`` stream events.

The loop skeleton itself lives in :mod:`gateway.services._tool_loop`; this
module supplies the Responses strategy and thin public wrappers.

The duck-typed pool interface (``owns_tool`` / ``call_tool`` /
``openai_tools`` / ``purpose_hints``) is reused unchanged; the
``openai_tools`` shape is converted at the boundary in :mod:`tool_format`.

Native server-managed tools that the Responses API can run upstream
(``web_search_call``, ``code_interpreter_call``, ``mcp_call``, etc.) are not
intercepted here; those output items belong to the provider's own tool
execution path and the gateway has nothing to dispatch against.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import aclosing
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from openai.types.responses import (
    ResponseFileSearchCallCompletedEvent,
    ResponseFileSearchCallInProgressEvent,
    ResponseFileSearchCallSearchingEvent,
)
from openai.types.responses.response_output_item_added_event import ResponseOutputItemAddedEvent
from openai.types.responses.response_output_item_done_event import ResponseOutputItemDoneEvent
from openai.types.responses.response_usage import InputTokensDetails, OutputTokensDetails, ResponseUsage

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
from gateway.services.inference import call_responses
from gateway.services.mcp_loop import (
    DEFAULT_MAX_TOOL_ITERATIONS,
    MAX_TOOL_ITERATIONS_CAP,
    MaxToolIterationsExceeded,
    ToolBackend,
)
from gateway.services.providers import aresponses
from gateway.services.tool_format import openai_to_responses_tools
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
    provider_web_searches,
    with_provider_web_searches,
)
from gateway.streaming import RESPONSES_TERMINAL_EVENTS

if TYPE_CHECKING:
    from any_llm.types.responses import Response, ResponseStreamEvent


__all__ = [
    "DEFAULT_MAX_TOOL_ITERATIONS",
    "MAX_TOOL_ITERATIONS_CAP",
    "MaxToolIterationsExceeded",
    "responses_tool_loop",
    "responses_tool_loop_stream",
]


def _split_function_calls(
    output: list[Any],
    pool: ToolBackend,
) -> tuple[list[Any], bool]:
    """Return (owned_function_call_items, has_foreign).

    Walks ``output`` for items with ``type == "function_call"`` and partitions
    by ``pool.owns_tool(item.name)``. Non-function-call items (text messages,
    web_search_call, code_interpreter_call, mcp_call, ...) are ignored; they're
    not gateway-managed tool dispatch.
    """
    owned: list[Any] = []
    has_foreign = False
    for item in output:
        if getattr(item, "type", None) != "function_call":
            continue
        if pool.owns_tool(item.name):
            owned.append(item)
        else:
            has_foreign = True
    return owned, has_foreign


async def _execute_function_calls(
    pool: ToolBackend,
    items: list[Any],
    *,
    budget: ToolUseBudget | None = None,
    native_items: list[Any] | None = None,
    tools: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Run each owned function_call and return the Responses function_call_output items.

    Tool failures convert to a ``[tool error] ...`` string in the output so the
    model can recover. Only cancellation-class exceptions escape; same idiom
    as :func:`gateway.services.mcp_loop._execute_mcp_calls`. A call past ``budget``,
    or one whose arguments are not a JSON object, is refused as one of those errors.

    When ``native_items`` is given, each call appends the native items announcing it
    right after it ran, so they keep the order the calls ran in and a rendering that
    reads a backend's buffer reads only that call's entries.
    """
    out: list[dict[str, Any]] = []
    for item in items:
        args = parse_tool_arguments(str(item.name or ""), item.arguments)
        call = NativeCall(str(item.name or ""), str(item.call_id or ""), args or {})
        if args is None:
            if native_items is not None:
                native_items.extend(_native_items(call, pool, tools, refused=Refusal.INVALID_INPUT))
            out.append({"type": "function_call_output", "call_id": item.call_id, "output": INVALID_ARGUMENTS_ERROR})
            continue
        capped = is_capped_call(budget, pool, item.name)
        if capped and budget is not None and budget.exhausted(item.name):
            if native_items is not None:
                native_items.extend(_native_items(call, pool, tools, refused=Refusal.CALL_LIMIT))
            out.append({"type": "function_call_output", "call_id": item.call_id, "output": MAX_USES_EXCEEDED_ERROR})
            continue
        owner = owning_backend(pool, item.name)
        try:
            text = await owner.call_tool(item.name, args)
        except Exception as exc:  # noqa: BLE001 - see docstring
            detail = tool_failure_detail(owner, item.name)
            log_tool_failure(item.name, detail, exc)
            text = f"[tool error] {detail}"
        else:
            if capped and budget is not None:
                budget.record(item.name, text)
        if native_items is not None:
            native_items.extend(_native_items(replace(call, failed=is_tool_error(text)), owner, tools, refused=None))
        out.append({"type": "function_call_output", "call_id": item.call_id, "output": text})
    return out


def _items_to_dicts(items: list[Any]) -> list[dict[str, Any]]:
    """Serialize Response output items back to wire shape for the next round's input."""
    out: list[dict[str, Any]] = []
    for item in items:
        if hasattr(item, "model_dump"):
            out.append(item.model_dump(exclude_none=True))
        elif isinstance(item, dict):
            out.append(item)
        else:
            out.append(dict(item))
    return out


def _coerce_input_to_list(input_data: Any) -> list[Any]:
    """Normalize ``input_data`` to a list so the tool loop can append items.

    The Responses API accepts ``input`` as either a string (treated as a single
    user message) or a list of input items. To continue the conversation after
    a tool round we have to append items, which requires the list form.
    """
    if input_data is None:
        return []
    if isinstance(input_data, list):
        return list(input_data)
    if isinstance(input_data, str):
        return [{"role": "user", "content": input_data}]
    return [input_data]


_USAGE_COUNTS = (
    "input_tokens",
    "cached_tokens",
    "cache_write_tokens",
    "output_tokens",
    "reasoning_tokens",
    "image_tokens",
    "total_tokens",
)


def _round_usage(usage: Any) -> dict[str, int]:
    """The ``_USAGE_COUNTS`` one round's usage reports; a missing count is 0."""
    input_details = getattr(usage, "input_tokens_details", None)
    output_details = getattr(usage, "output_tokens_details", None)
    return {
        "input_tokens": getattr(usage, "input_tokens", 0) or 0,
        "cached_tokens": getattr(input_details, "cached_tokens", 0) or 0,
        "cache_write_tokens": getattr(input_details, "cache_write_tokens", 0) or 0,
        "output_tokens": getattr(usage, "output_tokens", 0) or 0,
        "reasoning_tokens": getattr(output_details, "reasoning_tokens", 0) or 0,
        "image_tokens": getattr(output_details, "image_tokens", 0) or 0,
        "total_tokens": getattr(usage, "total_tokens", 0) or 0,
    }


def _add_round_usage(acc: dict[str, Any], usage: Any) -> None:
    """Add one round's counts to the loop's running totals."""
    for name, count in _round_usage(usage).items():
        acc[name] += count


def _output_detail_counts(counts: dict[str, Any]) -> dict[str, int]:
    """The output token details ``counts`` reports, ``image_tokens`` only where a round drew an image."""
    details = {"reasoning_tokens": counts["reasoning_tokens"]}
    if counts["image_tokens"]:
        details["image_tokens"] = counts["image_tokens"]
    return details


def _with_usage(usage: Any, counts: dict[str, Any]) -> Any:
    """A copy of ``usage`` that reports ``counts``, its token details included."""
    input_details = usage.input_tokens_details or InputTokensDetails(cached_tokens=0, cache_write_tokens=0)
    # A round's retention breakdown no longer adds up once earlier rounds' writes join it.
    # Read leniently: a provider any-llm bridges to Responses reports openresponses-types
    # usage, whose input details carry ``cached_tokens`` alone.
    writes_details = getattr(input_details, "cache_write_tokens_details", None)
    if counts["cache_write_tokens"] != (getattr(input_details, "cache_write_tokens", 0) or 0):
        writes_details = None
    output_details = usage.output_tokens_details or OutputTokensDetails(reasoning_tokens=0)
    # The SDK declares no field for ``tool_usage``, so it is an extra; rebuilding without
    # the rest of the extras is what dropped the provider's own search count.
    extras = dict(getattr(usage, "model_extra", None) or {})
    return usage.model_copy(
        update={
            "input_tokens": counts["input_tokens"],
            "input_tokens_details": input_details.model_copy(
                update={
                    "cached_tokens": counts["cached_tokens"],
                    "cache_write_tokens": counts["cache_write_tokens"],
                    "cache_write_tokens_details": writes_details,
                }
            ),
            "output_tokens": counts["output_tokens"],
            "output_tokens_details": output_details.model_copy(update=_output_detail_counts(counts)),
            "total_tokens": counts["total_tokens"],
            **extras,
        }
    )


def _usage_from_counts(counts: dict[str, Any]) -> Any:
    """A ``ResponseUsage`` reporting ``counts``, for a final round that reported no usage at all."""
    return ResponseUsage(
        input_tokens=counts["input_tokens"],
        input_tokens_details=InputTokensDetails(
            cached_tokens=counts["cached_tokens"], cache_write_tokens=counts["cache_write_tokens"]
        ),
        output_tokens=counts["output_tokens"],
        output_tokens_details=OutputTokensDetails.model_validate(_output_detail_counts(counts)),
        total_tokens=counts["total_tokens"],
    )


def _with_earlier_rounds_usage(event: Any, acc: dict[str, Any], final_searches: int) -> Any:
    """Return a terminal event whose usage adds the rounds the loop hid to the final round's.

    Pass-through when no round was hidden and the final round reported no search of
    its own. ``streaming_generator`` reads the usage row off ``event.response.usage``,
    so it is the only report that counts. A final round that reports none stays
    none: the missing-usage policy decides how to bill it, and a synthesized report
    would hide that from settlement. ``final_searches`` is the final round's own
    provider searches, counted before its output was rewritten.
    """
    if not any(acc[name] for name in _USAGE_COUNTS) and not acc["provider_web_searches"]:
        return event
    response_obj = getattr(event, "response", None)
    usage = getattr(response_obj, "usage", None) if response_obj is not None else None
    if usage is None or not hasattr(usage, "model_copy") or response_obj is None:
        return event
    final = _round_usage(usage)
    new_usage = _with_usage(usage, {name: final[name] + acc[name] for name in _USAGE_COUNTS})
    if acc["provider_web_searches"]:
        new_usage = with_provider_web_searches(new_usage, final_searches + acc["provider_web_searches"])
    new_response = response_obj.model_copy(update={"usage": new_usage})
    return event.model_copy(update={"response": new_response})


def _reoutput_indexed(event: Any, visible_index: int) -> Any:
    """Return ``event`` with its ``output_index`` set to ``visible_index``.

    A no-op when it already matches, so a single-iteration stream stays
    byte-identical to the upstream one.
    """
    if getattr(event, "output_index", None) == visible_index or not hasattr(event, "model_copy"):
        return event
    return event.model_copy(update={"output_index": visible_index})


def _native_items(call: NativeCall, pool: ToolBackend, tools: frozenset[str], *, refused: Refusal | None) -> list[Any]:
    """Native items announcing one gateway-run call, if this caller asked to hear about it.

    A call ``refused`` before it ran is announced through its tool's refusal rendering, which for a
    search is nothing: no search ran. An MCP call has no native equivalent at all and
    stays invisible.
    """
    if call.name not in tools:
        return []
    rendering = native_rendering(call.name, Dialect.RESPONSES)
    if rendering is None:
        return []
    return rendering.ran(call, pool) if refused is None else rendering.refused(call, refused)


def _compaction_items(output: list[Any]) -> list[Any]:
    """Return provider compaction items in output order."""
    return [item for item in output if getattr(item, "type", None) == "compaction"]


def _replay_items(output: list[Any], owned: list[Any]) -> list[Any]:
    """Keep compaction, reasoning and owned function calls in provider output order.

    A reasoning model's function call is replayed with its id, and OpenAI refuses
    that id without the reasoning item the call came from.
    """
    owned_call_ids = {getattr(item, "call_id", None) for item in owned}
    return [
        item
        for item in output
        if getattr(item, "type", None) in ("compaction", "reasoning")
        or (getattr(item, "type", None) == "function_call" and getattr(item, "call_id", None) in owned_call_ids)
    ]


async def _execute_stream_owned(
    state: "_ResponsesStreamState",
    pool: ToolBackend,
    *,
    budget: ToolUseBudget | None = None,
    tools: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Run the stream's gateway-owned function calls, returning their output items.

    Shared by the continue path and the mixed-batch exit so both parse the buffered
    arguments identically. Each call's native items are minted here rather than in
    ``synthetic_events``, which runs afterwards and holds no backend to read them from.
    """
    results: list[dict[str, Any]] = []
    for spec in state.owned_specs:
        args = parse_tool_arguments(str(spec["name"]), spec.get("arguments"))
        call = NativeCall(str(spec["name"]), str(spec.get("call_id") or ""), args or {})
        if args is None:
            state.native_items.extend(_native_items(call, pool, tools, refused=Refusal.INVALID_INPUT))
            results.append({"type": "function_call_output", "call_id": call.id, "output": INVALID_ARGUMENTS_ERROR})
            continue
        capped = is_capped_call(budget, pool, call.name)
        if capped and budget is not None and budget.exhausted(call.name):
            state.native_items.extend(_native_items(call, pool, tools, refused=Refusal.CALL_LIMIT))
            results.append({"type": "function_call_output", "call_id": call.id, "output": MAX_USES_EXCEEDED_ERROR})
            continue
        owner = owning_backend(pool, call.name)
        try:
            text = await owner.call_tool(call.name, args)
        except Exception as exc:  # noqa: BLE001 (same tool-error-as-message idiom as the non-stream loop)
            detail = tool_failure_detail(owner, call.name)
            log_tool_failure(call.name, detail, exc)
            text = f"[tool error] {detail}"
        else:
            if capped and budget is not None:
                budget.record(call.name, text)
        state.native_items.extend(_native_items(replace(call, failed=is_tool_error(text)), owner, tools, refused=None))
        results.append({"type": "function_call_output", "call_id": call.id, "output": text})
    return results


def _hidden_call_ids(state: "_ResponsesStreamState") -> set[str]:
    """``call_id``s of the gateway-owned calls whose item events were withheld."""
    return {
        str(spec.get("call_id"))
        for idx, spec in state.function_calls.items()
        if idx in state.hidden_output_indices and spec.get("call_id")
    }


def _with_output_as_shown(event: Any, state: "_ResponsesStreamState", shown: dict[int, Any]) -> Any:
    """Return a terminal response whose ``output`` is what the stream showed, in ``output_index`` order.

    The final round's items keep the upstream response's own objects, placed at the
    index each was shown under: an item's ``output_index`` is its position in that
    response's ``output``. The gateway's own calls stay out, and an item the stream
    never showed goes after the rest.
    """
    response_obj = getattr(event, "response", None)
    if response_obj is None:
        return event
    hidden_call_ids = _hidden_call_ids(state)
    placed = dict(shown)
    unshown: list[Any] = []
    for raw_index, item in enumerate(getattr(response_obj, "output", None) or []):
        if raw_index in state.hidden_output_indices or (
            getattr(item, "type", None) == "function_call" and getattr(item, "call_id", None) in hidden_call_ids
        ):
            continue
        visible_index = state.visible_output_index.get(raw_index)
        if visible_index is None:
            unshown.append(item)
        else:
            placed[visible_index] = item
    output = [item for _, item in sorted(placed.items())] + unshown
    try:
        return event.model_copy(update={"response": response_obj.model_copy(update={"output": output})})
    except (AttributeError, TypeError):
        logger.warning("Could not set the shown Responses output items on the terminal event")
        return event


class _ResponsesStreamState:
    """Per-iteration bookkeeping for the Responses streaming loop."""

    def __init__(self) -> None:
        # output_index -> {"call_id", "name", "arguments"}
        self.function_calls: dict[int, dict[str, Any]] = {}
        self.compaction_items: dict[int, Any] = {}
        self.deferred_terminal: ResponseStreamEvent | None = None
        self.owned_specs: list[dict[str, Any]] = []
        # Native items for this iteration's gateway-run calls, minted right after
        # each call ran and drained by ``synthetic_events``.
        self.native_items: list[Any] = []
        # Output items the gateway runs itself. Their events are swallowed: the
        # client can never be sent a ``function_call_output`` for a call the
        # gateway consumed, so showing it the call is a dead end.
        self.hidden_output_indices: set[int] = set()
        # Upstream output index -> the index the client sees. Each iteration
        # numbers its own output from 0, but the client is shown one response, so
        # forwarded items are renumbered continuously.
        self.visible_output_index: dict[int, int] = {}


class _ResponsesToolLoopStrategy:
    """OpenAI Responses strategy for the generic tool loop.

    ``aresponses`` is resolved as a module global at call time so tests can
    monkeypatch ``gateway.services.mcp_loop_responses.aresponses``.
    """

    transcript_key = "input_data"

    def __init__(self, *, budget: ToolUseBudget | None = None, native_tools: frozenset[str] = frozenset()) -> None:
        # Absent unless the caller capped the searches, which keeps the shared
        # instance in ``_strategy_for`` free of per-request state.
        self._budget = budget
        # The gateway-run tools this caller declared in OpenAI's own words, so each
        # one's items go out only to a client that asked in the vocabulary.
        self._native_tools = native_tools

    def coerce_transcript(self, value: Any) -> list[Any]:
        return _coerce_input_to_list(value)

    def convert_pool_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return openai_to_responses_tools(tools)

    # ---- non-streaming hooks ----

    async def call(self, kwargs: dict[str, Any]) -> Response:
        result: Response = await call_responses(aresponses, kwargs)
        return result

    def new_usage_accumulator(self) -> dict[str, Any]:
        # ``native_items`` collects the gateway-run searches and executions so the
        # final response can announce them natively; ``compactions`` keeps replay
        # state produced by hidden iterations available to the caller. See
        # ``fold_usage``.
        return {
            **dict.fromkeys(_USAGE_COUNTS, 0),
            "provider_web_searches": 0,
            "native_items": [],
            "compactions": [],
        }

    def output_tokens(self, acc: dict[str, Any]) -> int:
        return int(acc["output_tokens"])

    def accumulate_usage(self, acc: dict[str, Any], result: Response) -> None:
        if result.usage:
            _add_round_usage(acc, result.usage)
        acc["provider_web_searches"] += provider_web_searches(result)

    def fold_usage(self, result: Response, acc: dict[str, Any]) -> None:
        if result.usage is not None:
            result.usage = _with_usage(result.usage, acc)
        elif any(acc[name] for name in _USAGE_COUNTS) or acc["provider_web_searches"]:
            # A non-streamed result is settled from its usage alone, with no missing-usage
            # policy, so a final round that omits usage would bill the hidden rounds as nothing.
            result.usage = _usage_from_counts(acc)
        if result.usage is not None and acc["provider_web_searches"]:
            # Each round reports its own searches, so the final one alone undercounts.
            result.usage = with_provider_web_searches(result.usage, acc["provider_web_searches"])
        # Prepend a native item per gateway-run search or execution. The loop
        # consumed the raw ``function_call`` items, so without this the caller has
        # no way to know the call happened; they come first because they did.
        hidden_output = list(acc["compactions"]) + list(acc["native_items"])
        if hidden_output:
            try:
                result.output = hidden_output + list(result.output or [])
            except (AttributeError, TypeError):
                logger.warning("Could not add hidden tool-loop items to the response output")

    def exit_before_split(self, result: Response) -> bool:
        # The provider said why the round stopped short (the token limit, a content
        # filter), so a call's arguments may be cut, even beside the caller's own calls.
        # Not ``status``: any-llm's Gemini adapter reports a round that asks for a
        # function call as ``incomplete`` too.
        return result.incomplete_details is not None

    def split_owned(self, result: Response, pool: ToolBackend) -> tuple[list[Any], bool]:
        return _split_function_calls(list(result.output or []), pool)

    async def execute_owned(
        self, pool: ToolBackend, owned: list[Any], acc: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        # Mixed-batch exit: the owned subset runs for its side effects. Collect
        # its native items too, since ``fold_usage`` runs on that path and
        # prepends them, so the caller still sees the search or run it paid for.
        return await _execute_function_calls(
            pool,
            owned,
            budget=self._budget,
            native_items=acc["native_items"] if acc is not None else None,
            tools=self._native_tools,
        )

    def filter_owned(self, result: Response, owned: list[Any], pool: ToolBackend) -> None:
        # Mixed batch: the owned subset was executed for its side effects;
        # filter it from the returned output so the caller only sees the
        # foreign function_call items it can dispatch itself.
        owned_call_ids = {item.call_id for item in owned}
        output = list(result.output or [])
        try:
            result.output = [
                item
                for item in output
                if not (
                    getattr(item, "type", None) == "function_call" and getattr(item, "call_id", None) in owned_call_ids
                )
            ]
        except (AttributeError, TypeError):
            logger.warning(
                "Responses-mixed: could not filter output on response; client will see function_call "
                "items the gateway already executed (no-op on the client side).",
            )

    def end_answer(self, result: Response) -> None:
        """Mark the answer complete: Gemini reports a round that called a function as incomplete."""
        result.status = "completed"

    async def advance_transcript(
        self,
        transcript: list[Any],
        result: Response,
        owned: list[Any],
        pool: ToolBackend,
        acc: dict[str, Any] | None = None,
    ) -> None:
        # All-owned: continue. Replay compaction and reasoning items and the
        # assistant's function calls in their original output order, then append matching
        # function_call_output items. Stateless compaction requires the opaque
        # compaction item on every continuation.
        output = list(result.output or [])
        transcript.extend(_items_to_dicts(_replay_items(output, owned)))
        outputs = await _execute_function_calls(
            pool,
            owned,
            budget=self._budget,
            native_items=acc["native_items"] if acc is not None else None,
            tools=self._native_tools,
        )
        transcript.extend(outputs)
        if acc is not None:
            acc["compactions"].extend(_compaction_items(output))

    # ---- streaming hooks ----

    async def open_stream(self, kwargs: dict[str, Any]) -> AsyncIterator[ResponseStreamEvent]:
        stream: AsyncIterator[ResponseStreamEvent] = await call_responses(aresponses, kwargs)
        return stream

    def new_stream_state(self) -> _ResponsesStreamState:
        return _ResponsesStreamState()

    def new_stream_accumulator(self) -> dict[str, Any]:
        # Each iteration's terminal event carries that iteration's usage on
        # ``event.response.usage``. When the loop continues, that event is
        # dropped, so its counts are kept here and added to the final round's.
        #
        # started / next_sequence: the client is shown ONE response even when the
        # loop consumed several upstream ones, so only the first
        # ``response.created`` is forwarded and every forwarded event's
        # ``sequence_number`` is renumbered continuously. Without this a tool-loop
        # stream repeats ``response.created`` and restarts sequence numbers, which
        # the SDK's stream helper treats as a protocol error.
        return {
            **dict.fromkeys(_USAGE_COUNTS, 0),
            # Searches the provider ran on hidden rounds, added to the final round's.
            "provider_web_searches": 0,
            "started": 0,
            "next_sequence": 0,
            "next_output_index": 0,
            # Every item the client was shown, by the output index it was shown at,
            # and whether the loop changed the stream at all. The terminal event
            # lists the shown items in that order, so it agrees with the item events
            # the client already accumulated.
            "shown_items": {},
            "rewritten": False,
        }

    def observe(
        self,
        state: _ResponsesStreamState,
        event: ResponseStreamEvent,
        pool: ToolBackend,
        acc: dict[str, Any],
    ) -> tuple[StreamAction, ResponseStreamEvent]:
        etype = getattr(event, "type", None)

        if etype == "response.created":
            if acc["started"]:
                return StreamAction.DEFER, event
            acc["started"] = 1
            return StreamAction.FORWARD, self._resequenced(event, acc)

        if etype in {"response.output_item.added", "response.output_item.done"}:
            item = getattr(event, "item", None)
            output_index = getattr(event, "output_index", None)
            if item is not None and isinstance(output_index, int) and getattr(item, "type", None) == "compaction":
                # The done event replaces the added snapshot when both arrive,
                # ensuring the replay uses the complete encrypted payload.
                state.compaction_items[output_index] = item
            if (
                etype == "response.output_item.added"
                and item is not None
                and output_index is not None
                and getattr(item, "type", None) == "function_call"
            ):
                name = getattr(item, "name", "")
                state.function_calls[output_index] = {
                    "call_id": getattr(item, "call_id", ""),
                    "name": name,
                    "arguments": getattr(item, "arguments", "") or "",
                }
                if pool.owns_tool(name):
                    # Recorded above so the loop can execute it; hidden from the
                    # client because it will never see the matching output item.
                    state.hidden_output_indices.add(output_index)
                    return StreamAction.DEFER, event

        elif etype == "response.function_call_arguments.delta":
            idx = getattr(event, "output_index", None)
            if idx is not None and idx in state.function_calls:
                state.function_calls[idx]["arguments"] += getattr(event, "delta", "") or ""

        elif etype == "response.function_call_arguments.done":
            # The terminal arguments value overrides the running buffer;
            # the SDK uses this event for completeness even when the
            # deltas already concatenate cleanly.
            idx = getattr(event, "output_index", None)
            if idx is not None and idx in state.function_calls:
                final_args = getattr(event, "arguments", None)
                if final_args:
                    state.function_calls[idx]["arguments"] = final_args
                final_name = getattr(event, "name", None)
                if final_name:
                    state.function_calls[idx]["name"] = final_name

        elif etype in RESPONSES_TERMINAL_EVENTS:
            # Defer: whether it is forwarded or dropped depends on the
            # tool-call accounting in ``stream_exiting``, and a forwarded one
            # goes after the gateway's own announcements so it is the last
            # thing the client is sent.
            state.deferred_terminal = event
            return StreamAction.BREAK, event

        raw_index = getattr(event, "output_index", None)
        if raw_index in state.hidden_output_indices:
            return StreamAction.DEFER, event
        visible = event
        if isinstance(raw_index, int):
            visible_index = self._visible_output_for(state, acc, raw_index)
            visible = _reoutput_indexed(event, visible_index)
            shown = getattr(event, "item", None)
            if shown is not None and etype in {"response.output_item.added", "response.output_item.done"}:
                # The done event's item replaces the added snapshot.
                acc["shown_items"][visible_index] = shown
        return StreamAction.FORWARD, self._resequenced(visible, acc)

    @staticmethod
    def _visible_output_for(state: _ResponsesStreamState, acc: dict[str, int], raw_index: int) -> int:
        """The client-visible output index for an upstream one, assigned in order."""
        if raw_index not in state.visible_output_index:
            state.visible_output_index[raw_index] = acc["next_output_index"]
            acc["next_output_index"] += 1
        return state.visible_output_index[raw_index]

    @staticmethod
    def _resequenced(event: Any, acc: dict[str, int]) -> Any:
        """Stamp the next client-visible ``sequence_number`` on a forwarded event.

        No-op when the number already matches, so a single-iteration stream is
        byte-identical to the upstream one.
        """
        nxt = acc["next_sequence"]
        acc["next_sequence"] = nxt + 1
        if getattr(event, "sequence_number", None) == nxt or not hasattr(event, "model_copy"):
            return event
        return event.model_copy(update={"sequence_number": nxt})

    def stream_exiting(self, state: _ResponsesStreamState, pool: ToolBackend) -> bool:
        if not state.function_calls:
            return True
        if getattr(state.deferred_terminal, "type", None) != "response.completed":
            # The round stopped short (incomplete, failed, or cut), so a call's
            # arguments may be cut too: run none of them and end the stream here.
            return True
        owned_specs: list[dict[str, Any]] = []
        has_foreign = False
        for idx in sorted(state.function_calls):
            spec = state.function_calls[idx]
            if pool.owns_tool(spec["name"]):
                owned_specs.append(spec)
            else:
                has_foreign = True
        state.owned_specs = owned_specs
        # Mixed batches in streaming mode forward everything as-is (rewriting
        # the output_items mid-stream to remove owned ones would be too
        # invasive); the client sees what it sees and the loop exits. Same
        # trade-off as the Anthropic streaming variant.
        return has_foreign or not owned_specs

    async def finalize_exit(
        self,
        state: _ResponsesStreamState,
        pool: ToolBackend,
        acc: dict[str, Any],
    ) -> AsyncIterator[ResponseStreamEvent]:
        # Mixed batch: the gateway's function_call items were withheld from the
        # stream, so run them for their side effects rather than dropping the model's
        # request. Matches the non-streaming loop's mixed-batch handling, and like
        # it announces the runs natively before the round exits.
        if state.owned_specs:
            await _execute_stream_owned(state, pool, budget=self._budget, tools=self._native_tools)
            for event in self.synthetic_events(state, acc):
                yield event

    def end_stream_answer(self, state: _ResponsesStreamState) -> None:
        # The gateway's function_call items were hidden, and ``terminal_events`` drops
        # them from the completed response too, so nothing else marks the round.
        del state

    def terminal_events(self, state: _ResponsesStreamState, acc: dict[str, Any]) -> list[ResponseStreamEvent]:
        if state.deferred_terminal is None:
            return []
        final_searches = provider_web_searches(getattr(state.deferred_terminal, "response", None))
        # The terminal event carries the whole response, whose ``output`` still lists
        # the gateway's own function_call items even though their item events were
        # hidden. Left in, ``get_final_response()`` would contradict the stream the
        # client just accumulated, and hand it a call it cannot dispatch.
        if acc["rewritten"] or state.hidden_output_indices:
            # Earlier rounds' items and the native items were shown at the indices the
            # client holds them under, which the final upstream response knows nothing of.
            folded = _with_output_as_shown(state.deferred_terminal, state, acc["shown_items"])
        else:
            folded = state.deferred_terminal
        folded = _with_earlier_rounds_usage(folded, acc, final_searches)
        # The terminal event is the last thing the client sees, so it continues the
        # same sequence as the events forwarded before it.
        return [self._resequenced(folded, acc)]

    def stream_output_tokens(self, acc: dict[str, Any]) -> int:
        return int(acc["output_tokens"])

    def accumulate_stream_usage(self, acc: dict[str, Any], state: _ResponsesStreamState) -> None:
        # All-owned continuation: keep the counts of the terminal event the loop drops.
        acc["rewritten"] = True
        if state.deferred_terminal is not None:
            iter_response = getattr(state.deferred_terminal, "response", None)
            iter_usage = getattr(iter_response, "usage", None) if iter_response is not None else None
            if iter_usage is not None:
                _add_round_usage(acc, iter_usage)
            acc["provider_web_searches"] += provider_web_searches(iter_response)

    def synthetic_events(self, state: _ResponsesStreamState, acc: dict[str, Any]) -> list[ResponseStreamEvent]:
        """Announce this iteration's gateway-run calls in the Responses API's own vocabulary.

        The raw ``function_call`` events were swallowed (the client can never be sent
        their output), so each tool's native item takes their place. The items were
        minted where the calls ran, since this hook holds no backend to read them from.
        """
        events: list[ResponseStreamEvent] = []
        items = state.native_items
        state.native_items = []
        for item in items:
            output_index = acc["next_output_index"]
            acc["next_output_index"] += 1
            acc["shown_items"][output_index] = item
            acc["rewritten"] = True
            events.append(
                ResponseOutputItemAddedEvent(
                    type="response.output_item.added",
                    item=_as_started(item),
                    output_index=output_index,
                    sequence_number=_take_sequence(acc),
                )
            )
            for event_cls, event_type in _progress_events(item):
                events.append(
                    event_cls(
                        type=event_type,
                        item_id=item.id,
                        output_index=output_index,
                        sequence_number=_take_sequence(acc),
                    )
                )
            events.append(
                ResponseOutputItemDoneEvent(
                    type="response.output_item.done",
                    item=item,
                    output_index=output_index,
                    sequence_number=_take_sequence(acc),
                )
            )
        return events

    async def advance_stream_transcript(
        self,
        transcript: list[Any],
        state: _ResponsesStreamState,
        pool: ToolBackend,
        acc: dict[str, Any],
    ) -> AsyncIterator[ResponseStreamEvent]:
        del acc
        replay_items: list[Any] = []
        for output_index in sorted(set(state.compaction_items) | set(state.function_calls)):
            if output_index in state.compaction_items:
                replay_items.append(state.compaction_items[output_index])
            if output_index in state.function_calls:
                spec = state.function_calls[output_index]
                replay_items.append(
                    {
                        "type": "function_call",
                        "call_id": spec["call_id"],
                        "name": spec["name"],
                        "arguments": spec["arguments"] or "{}",
                    }
                )
        transcript.extend(_items_to_dicts(replay_items))
        transcript.extend(await _execute_stream_owned(state, pool, budget=self._budget, tools=self._native_tools))
        return
        yield  # pragma: no cover - makes this a no-event async iterator


def _take_sequence(acc: dict[str, Any]) -> int:
    sequence: int = acc["next_sequence"]
    acc["next_sequence"] = sequence + 1
    return sequence


# The events a native item's own type announces between its added and done events, as OpenAI streams them.
_FILE_SEARCH_PROGRESS: tuple[tuple[Any, str], ...] = (
    (ResponseFileSearchCallInProgressEvent, "response.file_search_call.in_progress"),
    (ResponseFileSearchCallSearchingEvent, "response.file_search_call.searching"),
)


def _as_started(item: Any) -> Any:
    """``item`` as ``output_item.added`` carries it: a file search still in progress, with no results yet."""
    if getattr(item, "type", None) != "file_search_call":
        return item
    return item.model_copy(update={"status": "in_progress", "results": None})


def _progress_events(item: Any) -> tuple[tuple[Any, str], ...]:
    """The progress events ``item`` is streamed with: a file search's, ending in completed where it completed."""
    if getattr(item, "type", None) != "file_search_call":
        return ()
    if getattr(item, "status", None) != "completed":
        return _FILE_SEARCH_PROGRESS
    return (*_FILE_SEARCH_PROGRESS, (ResponseFileSearchCallCompletedEvent, "response.file_search_call.completed"))


_RESPONSES_STRATEGY = _ResponsesToolLoopStrategy()


def _strategy_for(
    budget: ToolUseBudget | None, *, native_tools: frozenset[str] = frozenset()
) -> _ResponsesToolLoopStrategy:
    """The shared strategy, or a per-request one when either option is set.

    Only a request with a budget, or one owed a tool's native items, has anything
    per-request to hold, so every other request keeps reusing the single
    module-level instance.
    """
    if budget is None and not native_tools:
        return _RESPONSES_STRATEGY
    return _ResponsesToolLoopStrategy(budget=budget, native_tools=native_tools)


async def responses_tool_loop(
    *,
    completion_kwargs: dict[str, Any],
    pool: ToolBackend,
    max_iterations: int,
    on_first_response: Callable[[], None] | None = None,
    use_budget: ToolUseBudget | None = None,
    native_tools: frozenset[str] = frozenset(),
    round_gate: RoundGate | None = None,
) -> Response:
    """Non-streaming OpenAI Responses tool-use loop.

    Each iteration calls ``aresponses``, walks ``result.output`` for owned
    ``function_call`` items, executes them, and appends the originals plus
    matching ``function_call_output`` items to ``input_data`` for the next
    round. Loop terminates when:

    - the response has no owned ``function_call`` items (final answer);
    - the response includes foreign ``function_call`` items, which are
      returned to the caller for client-side dispatch. Mixed batches execute
      the owned subset for its side effects and filter those out of the
      returned ``output`` so the caller only sees the foreign ones.

    The returned ``Response`` reports the final round's usage, plus every hidden
    round's tokens and every round's provider searches. When the final round
    reports no usage, the hidden rounds' counts are reported instead.

    ``on_first_response`` follows the provider lock-in contract documented on
    :func:`gateway.services._tool_loop.run_tool_loop`. Lock-in matters even
    more here: a Responses transcript carries provider-specific call_ids and
    reasoning items that can't be replayed against another provider.
    """
    return await run_tool_loop(
        strategy=_strategy_for(use_budget, native_tools=native_tools),
        completion_kwargs=completion_kwargs,
        pool=pool,
        max_iterations=max_iterations,
        on_first_response=on_first_response,
        round_gate=round_gate,
        use_budget=use_budget,
    )


async def responses_tool_loop_stream(
    *,
    completion_kwargs: dict[str, Any],
    pool: ToolBackend,
    max_iterations: int,
    use_budget: ToolUseBudget | None = None,
    native_tools: frozenset[str] = frozenset(),
    on_first_response: Callable[[], None] | None = None,
    round_gate: RoundGate | None = None,
    rounds: LoopRounds | None = None,
) -> AsyncGenerator[ResponseStreamEvent, None]:
    """Streaming OpenAI Responses tool-use loop.

    Forwards every event downstream and tracks ``function_call`` output items
    by buffering ``response.function_call_arguments.delta`` chunks per
    ``output_index``. ``response.function_call_arguments.done``, if present,
    overrides the running buffer with the terminal argument string.

    Loop continuation is decided on the round's terminal event. A round that
    ended in ``response.completed`` with buffered function_call items all owned
    by the pool has them executed, the originals plus the
    ``function_call_output`` items appended to ``input_data``, its terminal
    event dropped, and the next round started. Every other round ends the
    stream, with its terminal event, if it had one, forwarded last: one with a
    foreign function_call (or none at all), and one that ended in
    ``response.incomplete`` or ``response.failed`` or without a terminal event,
    whose calls may be cut short and are not run.
    """
    # aclosing makes downstream closes (client disconnect) propagate to the
    # engine generator, and through it to the upstream provider stream,
    # instead of waiting for event-loop async-generator finalization.
    async with aclosing(
        run_tool_loop_stream(
            strategy=_strategy_for(use_budget, native_tools=native_tools),
            completion_kwargs=completion_kwargs,
            pool=pool,
            max_iterations=max_iterations,
            on_first_response=on_first_response,
            round_gate=round_gate,
            use_budget=use_budget,
            rounds=rounds,
        )
    ) as inner:
        async for event in inner:
            yield event
