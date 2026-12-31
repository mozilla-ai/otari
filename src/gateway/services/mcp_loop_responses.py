"""Provider-run server tools (``web_search_call``, ``code_interpreter_call``, ``mcp_call``) are not
intercepted; the gateway has nothing to dispatch.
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

from gateway.core.usage import fold_code_sessions, reported_responses_cache_read_tokens_of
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
    AdmittedFileSearch,
    CitedResponsesStream,
    Dialect,
    FileSearchCitations,
    NativeCall,
    Refusal,
    ToolUseBudget,
    cite_response,
    is_capped_call,
    native_rendering,
    owning_backend,
    provider_code_containers,
    provider_web_searches,
    with_provider_web_searches,
)
from gateway.streaming import RESPONSES_TERMINAL_EVENTS

if TYPE_CHECKING:
    from any_llm.types.responses import Response, ResponseStreamEvent

    from gateway.services.traces import NativeToolCapture


__all__ = [
    "DEFAULT_MAX_TOOL_ITERATIONS",
    "MAX_TOOL_ITERATIONS_CAP",
    "MaxToolIterationsExceeded",
    "responses_tool_loop",
    "responses_tool_loop_stream",
]


def is_caller_run_call(item: Any) -> bool:
    """A call item the caller executes; the gateway's tools are only ever ``function_call`` items."""
    kind = getattr(item, "type", None)
    if kind == "shell_call":
        # A container reference marks a shell the provider runs itself.
        return getattr(getattr(item, "environment", None), "type", None) != "container_reference"
    return kind in ("custom_tool_call", "local_shell_call", "apply_patch_call", "computer_call")


def _awaits_caller(item: Any) -> bool:
    """An item only the caller can answer, so no further round may run."""
    kind = getattr(item, "type", None)
    if kind == "tool_search_call":
        return getattr(item, "execution", None) == "client"
    return kind == "mcp_approval_request" or is_caller_run_call(item)


def _split_function_calls(
    output: list[Any],
    pool: ToolBackend,
) -> tuple[list[Any], bool]:
    owned: list[Any] = []
    has_foreign = False
    for item in output:
        if getattr(item, "type", None) != "function_call":
            has_foreign = has_foreign or _awaits_caller(item)
            continue
        if not getattr(item, "namespace", None) and pool.owns_tool(item.name):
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
    """Native items are appended right after each call, so a rendering reading a backend's buffer
    reads only that call's entries.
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
    """``input`` may be a string; appending items after a tool round requires the list form."""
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
    for name, count in _round_usage(usage).items():
        acc[name] += count
    acc["cache_read_reported"] |= reported_responses_cache_read_tokens_of(usage.input_tokens_details) is not None


def _output_detail_counts(counts: dict[str, Any]) -> dict[str, int]:
    details = {"reasoning_tokens": counts["reasoning_tokens"]}
    if counts["image_tokens"]:
        details["image_tokens"] = counts["image_tokens"]
    return details


def _input_details_with_usage(details: Any, counts: dict[str, Any]) -> Any:
    details = details or InputTokensDetails(cached_tokens=0, cache_write_tokens=0)
    # A round's retention breakdown no longer adds up once earlier writes join it.
    writes_details = getattr(details, "cache_write_tokens_details", None)
    if counts["cache_write_tokens"] != (getattr(details, "cache_write_tokens", 0) or 0):
        writes_details = None
    details = details.model_copy(
        update={
            "cached_tokens": counts["cached_tokens"],
            "cache_write_tokens": counts["cache_write_tokens"],
            "cache_write_tokens_details": writes_details,
        }
    )
    if not counts["cache_read_reported"]:
        details.model_fields_set.discard("cached_tokens")
    return details


def _with_usage(usage: Any, counts: dict[str, Any]) -> Any:
    output_details = usage.output_tokens_details or OutputTokensDetails(reasoning_tokens=0)
    # The SDK declares no ``tool_usage`` field, so it is an extra; rebuilding without the extras
    # dropped the provider's own search count.
    extras = dict(getattr(usage, "model_extra", None) or {})
    return usage.model_copy(
        update={
            "input_tokens": counts["input_tokens"],
            "input_tokens_details": _input_details_with_usage(usage.input_tokens_details, counts),
            "output_tokens": counts["output_tokens"],
            "output_tokens_details": output_details.model_copy(update=_output_detail_counts(counts)),
            "total_tokens": counts["total_tokens"],
            **extras,
        }
    )


def _usage_from_counts(counts: dict[str, Any]) -> Any:
    return ResponseUsage(
        input_tokens=counts["input_tokens"],
        input_tokens_details=_input_details_with_usage(None, counts),
        output_tokens=counts["output_tokens"],
        output_tokens_details=OutputTokensDetails.model_validate(_output_detail_counts(counts)),
        total_tokens=counts["total_tokens"],
    )


def _with_earlier_rounds_usage(event: Any, acc: dict[str, Any], final_searches: int) -> Any:
    """A final round reporting no usage stays none, so the missing-usage policy decides how to bill
    it instead of a synthesized report.
    """
    if not any(acc[name] for name in _USAGE_COUNTS) and not acc["provider_web_searches"] and not acc["containers"]:
        return event
    response_obj = getattr(event, "response", None)
    usage = getattr(response_obj, "usage", None) if response_obj is not None else None
    if usage is None or not hasattr(usage, "model_copy") or response_obj is None:
        return event
    counts = {name: acc[name] for name in (*_USAGE_COUNTS, "cache_read_reported")}
    _add_round_usage(counts, usage)
    new_usage = _with_usage(usage, counts)
    if acc["provider_web_searches"]:
        new_usage = with_provider_web_searches(new_usage, final_searches + acc["provider_web_searches"])
    if acc["containers"]:
        fold_code_sessions(
            new_usage,
            acc["containers"] | provider_code_containers(response_obj),
            completed=acc["completed_containers"] | provider_code_containers(response_obj, completed_only=True),
        )
    new_response = response_obj.model_copy(update={"usage": new_usage})
    return event.model_copy(update={"response": new_response})


def _reoutput_indexed(event: Any, visible_index: int) -> Any:
    if getattr(event, "output_index", None) == visible_index or not hasattr(event, "model_copy"):
        return event
    return event.model_copy(update={"output_index": visible_index})


def _native_items(call: NativeCall, pool: ToolBackend, tools: frozenset[str], *, refused: Refusal | None) -> list[Any]:
    """A call refused before it ran is announced through its tool's refusal rendering, which for a
    search is nothing; an MCP call has no native equivalent.
    """
    if call.name not in tools:
        return []
    rendering = native_rendering(call.name, Dialect.RESPONSES)
    if rendering is None:
        return []
    return rendering.ran(call, pool) if refused is None else rendering.refused(call, refused)


def _compaction_items(output: list[Any]) -> list[Any]:
    return [item for item in output if getattr(item, "type", None) == "compaction"]


def _replay_items(output: list[Any], owned: list[Any]) -> list[Any]:
    """A reasoning model's function call is replayed with its id, and OpenAI refuses that id without
    the reasoning item the call came from.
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
    """Native items are minted here, not in ``synthetic_events``, which runs afterwards and holds no
    backend to read them from.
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
    return {
        str(spec.get("call_id"))
        for idx, spec in state.function_calls.items()
        if idx in state.hidden_output_indices and spec.get("call_id")
    }


def _with_output_as_shown(event: Any, state: "_ResponsesStreamState", shown: dict[int, Any]) -> Any:
    """An item's ``output_index`` is its position in the upstream response's ``output``; the
    gateway's own calls stay out and unshown items go last.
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
    def __init__(self) -> None:
        self.function_calls: dict[int, dict[str, Any]] = {}
        self.compaction_items: dict[int, Any] = {}
        self.reasoning_items: dict[int, Any] = {}
        self.deferred_terminal: ResponseStreamEvent | None = None
        self.owned_specs: list[dict[str, Any]] = []
        self.has_caller_call = False
        self.native_items: list[Any] = []
        # A ``function_call_output`` can never be sent for a call the gateway consumed, so its
        # events are swallowed.
        self.hidden_output_indices: set[int] = set()
        # Each iteration numbers its output from 0 but the client sees one response, so forwarded
        # items are renumbered.
        self.visible_output_index: dict[int, int] = {}


def _with_grown_extra_input(kwargs: dict[str, Any]) -> dict[str, Any]:
    """The SDK merges ``extra_body`` over the request body, so an ``input`` there has to grow with
    the transcript.
    """
    extra_body = kwargs.get("extra_body")
    if not extra_body or not isinstance(original := extra_body.get("input"), list):
        return kwargs
    appended = kwargs["input_data"][len(original) :]
    return {**kwargs, "extra_body": {**extra_body, "input": [*original, *appended]}}


class _ResponsesToolLoopStrategy:
    """``aresponses`` is resolved as a module global at call time so tests can monkeypatch
    ``gateway.services.mcp_loop_responses.aresponses``.
    """

    transcript_key = "input_data"

    def __init__(
        self,
        *,
        budget: ToolUseBudget | None = None,
        native_tools: frozenset[str] = frozenset(),
        native_capture: NativeToolCapture | None = None,
    ) -> None:
        self._budget = budget
        self._native_tools = native_tools
        self._native_capture = native_capture

    def _call_options(self) -> dict[str, Any]:
        return {"native_capture": self._native_capture} if self._native_capture is not None else {}

    def coerce_transcript(self, value: Any) -> list[Any]:
        return _coerce_input_to_list(value)

    def convert_pool_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return openai_to_responses_tools(tools)

    async def call(self, kwargs: dict[str, Any]) -> Response:
        result: Response = await call_responses(aresponses, _with_grown_extra_input(kwargs), **self._call_options())
        return result

    def new_usage_accumulator(self) -> dict[str, Any]:
        return {
            **dict.fromkeys(_USAGE_COUNTS, 0),
            "cache_read_reported": False,
            "provider_web_searches": 0,
            "containers": set(),
            "completed_containers": set(),
            "native_items": [],
            "compactions": [],
        }

    def output_tokens(self, acc: dict[str, Any]) -> int:
        return int(acc["output_tokens"])

    def accumulate_usage(self, acc: dict[str, Any], result: Response) -> None:
        if result.usage:
            _add_round_usage(acc, result.usage)
        acc["provider_web_searches"] += provider_web_searches(result)
        acc["containers"].update(provider_code_containers(result))
        acc["completed_containers"].update(provider_code_containers(result, completed_only=True))

    def fold_usage(self, result: Response, acc: dict[str, Any]) -> None:
        if result.usage is not None:
            result.usage = _with_usage(result.usage, acc)
        elif any(acc[name] for name in _USAGE_COUNTS) or acc["provider_web_searches"] or acc["containers"]:
            # A non-streamed result is settled from its usage alone, so a final round omitting usage
            # would bill the hidden rounds as nothing.
            result.usage = _usage_from_counts(acc)
        if result.usage is not None and acc["provider_web_searches"]:
            # Each round reports its own searches, so the final one alone undercounts.
            result.usage = with_provider_web_searches(result.usage, acc["provider_web_searches"])
        fold_code_sessions(result.usage, acc["containers"], completed=acc["completed_containers"])
        # The loop consumed the raw ``function_call`` items, so these native items are prepended for
        # the caller to know the call happened.
        hidden_output = list(acc["compactions"]) + list(acc["native_items"])
        if hidden_output:
            try:
                result.output = hidden_output + list(result.output or [])
            except (AttributeError, TypeError):
                logger.warning("Could not add hidden tool-loop items to the response output")

    def exit_before_split(self, result: Response) -> bool:
        # Not ``status``: any-llm's Gemini adapter reports a round that asks for a function call as
        # ``incomplete`` too.
        return result.incomplete_details is not None

    def split_owned(self, result: Response, pool: ToolBackend) -> tuple[list[Any], bool]:
        return _split_function_calls(list(result.output or []), pool)

    async def execute_owned(
        self, pool: ToolBackend, owned: list[Any], acc: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        return await _execute_function_calls(
            pool,
            owned,
            budget=self._budget,
            native_items=acc["native_items"] if acc is not None else None,
            tools=self._native_tools,
        )

    def filter_owned(self, result: Response, owned: list[Any], pool: ToolBackend) -> None:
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
        """Gemini reports a round that called a function as incomplete."""
        result.status = "completed"

    async def advance_transcript(
        self,
        transcript: list[Any],
        result: Response,
        owned: list[Any],
        pool: ToolBackend,
        acc: dict[str, Any] | None = None,
    ) -> None:
        # Stateless compaction requires the opaque compaction item on every continuation.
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
        _sent_to_the_model(pool)
        if acc is not None:
            acc["compactions"].extend(_compaction_items(output))

    async def open_stream(self, kwargs: dict[str, Any]) -> AsyncIterator[ResponseStreamEvent]:
        stream: AsyncIterator[ResponseStreamEvent] = await call_responses(
            aresponses, _with_grown_extra_input(kwargs), **self._call_options()
        )
        return stream

    def new_stream_state(self) -> _ResponsesStreamState:
        return _ResponsesStreamState()

    def new_stream_accumulator(self) -> dict[str, Any]:
        # Only the first ``response.created`` is forwarded and sequence numbers renumbered: the
        # SDK's stream helper rejects repeats and restarts.
        return {
            **dict.fromkeys(_USAGE_COUNTS, 0),
            "cache_read_reported": False,
            "provider_web_searches": 0,
            "containers": set(),
            "completed_containers": set(),
            "started": 0,
            "next_sequence": 0,
            "next_output_index": 0,
            # The terminal event lists the shown items by output index, so it agrees with the item
            # events the client already accumulated.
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
                # The done event replaces the added snapshot, so the replay uses the complete
                # encrypted payload.
                state.compaction_items[output_index] = item
            if item is not None and isinstance(output_index, int) and getattr(item, "type", None) == "reasoning":
                state.reasoning_items[output_index] = item
            # A shell's ``environment`` can be null until the item is done.
            undecided = (
                etype == "response.output_item.added"
                and getattr(item, "type", None) == "shell_call"
                and getattr(item, "environment", None) is None
            )
            if item is not None and not undecided and _awaits_caller(item):
                state.has_caller_call = True
            if (
                etype == "response.output_item.added"
                and item is not None
                and output_index is not None
                and getattr(item, "type", None) == "function_call"
            ):
                name = getattr(item, "name", "")
                state.function_calls[output_index] = {
                    "id": getattr(item, "id", None),
                    "call_id": getattr(item, "call_id", ""),
                    "name": name,
                    "arguments": getattr(item, "arguments", "") or "",
                }
                if not getattr(item, "namespace", None) and pool.owns_tool(name):
                    state.hidden_output_indices.add(output_index)
                    return StreamAction.DEFER, event

        elif etype == "response.function_call_arguments.delta":
            idx = getattr(event, "output_index", None)
            if idx is not None and idx in state.function_calls:
                state.function_calls[idx]["arguments"] += getattr(event, "delta", "") or ""

        elif etype == "response.function_call_arguments.done":
            idx = getattr(event, "output_index", None)
            if idx is not None and idx in state.function_calls:
                final_args = getattr(event, "arguments", None)
                if final_args:
                    state.function_calls[idx]["arguments"] = final_args
                final_name = getattr(event, "name", None)
                if final_name:
                    state.function_calls[idx]["name"] = final_name

        elif etype in RESPONSES_TERMINAL_EVENTS:
            # Deferred so a forwarded terminal goes after the gateway's own announcements and is the
            # last thing the client is sent.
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
                acc["shown_items"][visible_index] = shown
        return StreamAction.FORWARD, self._resequenced(visible, acc)

    @staticmethod
    def _visible_output_for(state: _ResponsesStreamState, acc: dict[str, int], raw_index: int) -> int:
        if raw_index not in state.visible_output_index:
            state.visible_output_index[raw_index] = acc["next_output_index"]
            acc["next_output_index"] += 1
        return state.visible_output_index[raw_index]

    @staticmethod
    def _resequenced(event: Any, acc: dict[str, int]) -> Any:
        nxt = acc["next_sequence"]
        acc["next_sequence"] = nxt + 1
        if getattr(event, "sequence_number", None) == nxt or not hasattr(event, "model_copy"):
            return event
        return event.model_copy(update={"sequence_number": nxt})

    def stream_exiting(self, state: _ResponsesStreamState, pool: ToolBackend) -> bool:
        if not state.function_calls:
            return True
        if getattr(state.deferred_terminal, "type", None) != "response.completed":
            # The round stopped short, so a call's arguments may be cut: run none of them and end
            # the stream.
            return True
        owned_specs: list[dict[str, Any]] = []
        has_foreign = state.has_caller_call
        for idx in sorted(state.function_calls):
            spec = state.function_calls[idx]
            if idx in state.hidden_output_indices and pool.owns_tool(spec["name"]):
                owned_specs.append(spec)
            else:
                has_foreign = True
        state.owned_specs = owned_specs
        # Mixed batches in streaming forward everything as-is, since rewriting output items mid-
        # stream is too invasive; same trade-off as the Anthropic variant.
        return has_foreign or not owned_specs

    async def finalize_exit(
        self,
        state: _ResponsesStreamState,
        pool: ToolBackend,
        acc: dict[str, Any],
    ) -> AsyncIterator[ResponseStreamEvent]:
        if state.owned_specs:
            await _execute_stream_owned(state, pool, budget=self._budget, tools=self._native_tools)
            for event in self.synthetic_events(state, acc):
                yield event

    def end_stream_answer(self, state: _ResponsesStreamState) -> None:
        del state

    def terminal_events(self, state: _ResponsesStreamState, acc: dict[str, Any]) -> list[ResponseStreamEvent]:
        if state.deferred_terminal is None:
            return []
        final_searches = provider_web_searches(getattr(state.deferred_terminal, "response", None))
        # The terminal response still lists the gateway's function_call items, so
        # ``get_final_response()`` would contradict the stream the client accumulated.
        if acc["rewritten"] or state.hidden_output_indices:
            folded = _with_output_as_shown(state.deferred_terminal, state, acc["shown_items"])
        else:
            folded = state.deferred_terminal
        folded = _with_earlier_rounds_usage(folded, acc, final_searches)
        return [self._resequenced(folded, acc)]

    def stream_output_tokens(self, acc: dict[str, Any]) -> int:
        return int(acc["output_tokens"])

    def accumulate_stream_usage(self, acc: dict[str, Any], state: _ResponsesStreamState) -> None:
        acc["rewritten"] = True
        if state.deferred_terminal is not None:
            iter_response = getattr(state.deferred_terminal, "response", None)
            iter_usage = getattr(iter_response, "usage", None) if iter_response is not None else None
            if iter_usage is not None:
                _add_round_usage(acc, iter_usage)
            acc["provider_web_searches"] += provider_web_searches(iter_response)
            acc["containers"].update(provider_code_containers(iter_response))
            acc["completed_containers"].update(provider_code_containers(iter_response, completed_only=True))

    def synthetic_events(self, state: _ResponsesStreamState, acc: dict[str, Any]) -> list[ResponseStreamEvent]:
        """The raw ``function_call`` events were swallowed, so each tool's native item takes their
        place, minted where the calls ran.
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
        kept = set(state.compaction_items) | set(state.reasoning_items) | set(state.function_calls)
        for output_index in sorted(kept):
            if output_index in state.compaction_items:
                replay_items.append(state.compaction_items[output_index])
            if output_index in state.reasoning_items:
                replay_items.append(state.reasoning_items[output_index])
            if output_index in state.function_calls:
                spec = state.function_calls[output_index]
                call = {
                    "type": "function_call",
                    "call_id": spec["call_id"],
                    "name": spec["name"],
                    "arguments": spec["arguments"] or "{}",
                }
                if spec["id"]:
                    call["id"] = spec["id"]
                replay_items.append(call)
        transcript.extend(_items_to_dicts(replay_items))
        transcript.extend(await _execute_stream_owned(state, pool, budget=self._budget, tools=self._native_tools))
        _sent_to_the_model(pool)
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


def _file_search_citations(pool: ToolBackend) -> FileSearchCitations | None:
    """The passages the request's file search showed the model, which the answer may cite; ``None`` without it."""
    owner = owning_backend(pool, AdmittedFileSearch.TOOL_NAME)
    if not owner.owns_tool(AdmittedFileSearch.TOOL_NAME):
        return None
    citations = getattr(owner, "citations", None)
    return citations if isinstance(citations, FileSearchCitations) else None


def _sent_to_the_model(pool: ToolBackend) -> None:
    """Passages become citable only once a transcript carrying them goes to the model's next round."""
    if (citations := _file_search_citations(pool)) is not None:
        citations.sent()


def _strategy_for(
    budget: ToolUseBudget | None,
    *,
    native_tools: frozenset[str] = frozenset(),
    native_capture: NativeToolCapture | None = None,
) -> _ResponsesToolLoopStrategy:
    if budget is None and not native_tools and native_capture is None:
        return _RESPONSES_STRATEGY
    return _ResponsesToolLoopStrategy(budget=budget, native_tools=native_tools, native_capture=native_capture)


async def responses_tool_loop(
    *,
    completion_kwargs: dict[str, Any],
    pool: ToolBackend,
    max_iterations: int,
    on_first_response: Callable[[], None] | None = None,
    use_budget: ToolUseBudget | None = None,
    native_tools: frozenset[str] = frozenset(),
    round_gate: RoundGate | None = None,
    native_capture: NativeToolCapture | None = None,
) -> Response:
    """Lock-in matters more here: call_ids and reasoning items in a Responses transcript cannot be
    replayed against another provider.
    """
    result = await run_tool_loop(
        strategy=_strategy_for(use_budget, native_tools=native_tools, native_capture=native_capture),
        native_capture=native_capture,
        completion_kwargs=completion_kwargs,
        pool=pool,
        max_iterations=max_iterations,
        on_first_response=on_first_response,
        round_gate=round_gate,
        use_budget=use_budget,
    )
    if (citations := _file_search_citations(pool)) is not None:
        cite_response(result, citations)
    return result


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
    native_capture: NativeToolCapture | None = None,
) -> AsyncGenerator[ResponseStreamEvent, None]:
    """A round ending in ``response.incomplete``, ``response.failed`` or no terminal event runs none
    of its calls, which may be cut short.
    """
    # ``aclosing`` propagates downstream closes (client disconnect) to the upstream provider stream
    # instead of waiting for generator finalization.
    async with aclosing(
        run_tool_loop_stream(
            strategy=_strategy_for(use_budget, native_tools=native_tools, native_capture=native_capture),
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
        citations = _file_search_citations(pool)
        if citations is None:
            async for event in inner:
                yield event
            return
        cited = CitedResponsesStream(citations)
        try:
            async for event in inner:
                for shown in cited.events(event):
                    yield shown
        except Exception:
            # Text held back as a possible marker was written by the model; the client gets it before the error.
            for shown in cited.flush():
                yield shown
            raise
        for shown in cited.flush():
            yield shown
