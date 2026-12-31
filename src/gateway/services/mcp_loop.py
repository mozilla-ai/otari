from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from any_llm.types.completion import (
    CacheCreationTokenDetails,
    ChatCompletionChunk,
    ChoiceDelta,
    ChunkChoice,
    CompletionTokensDetails,
    CompletionUsage,
    PromptTokensDetails,
    ServerToolUsage,
)

from gateway.core.env import otari_env
from gateway.core.usage import (
    cache_read_tokens_of,
    cache_read_tokens_reported_of,
    cache_write_1h_tokens_of,
    cache_write_tokens_of,
    image_output_tokens_of,
    provider_web_searches_of,
    reasoning_tokens_of,
)
from gateway.log_config import logger
from gateway.models.usage import PLAYGROUND_USAGE_ENDPOINT
from gateway.services._tool_loop import (
    INVALID_ARGUMENTS_ERROR,
    AnsweredRounds,
    LoopRounds,
    MaxToolIterationsExceeded,
    RoundGate,
    StreamAction,
    ToolBackend,
    log_tool_failure,
    parse_tool_arguments,
    prompt_chars,
    run_tool_loop,
    run_tool_loop_stream,
    tool_failure_detail,
)
from gateway.services.inference import require_choices
from gateway.services.providers import acompletion
from gateway.services.tool_usage import is_tool_error
from gateway.services.tools import (
    MAX_TOOL_ITERATIONS_CAP,
    MAX_USES_EXCEEDED_ERROR,
    OTARI_SEARCH_TRACE_FIELD,
    OTARI_TOOL_CALLS_FIELD,
    WEB_FETCH_TOOL_NAME,
    WEB_SEARCH_TOOL_NAME,
    Dialect,
    NativeCall,
    Refusal,
    ToolUseBudget,
    is_capped_call,
    mcp_entry,
    native_rendering,
    owning_backend,
    page_reads,
    search_trace,
)

if TYPE_CHECKING:
    from any_llm.types.completion import ChatCompletion

    from gateway.services.traces import NativeToolCapture

DEFAULT_MAX_TOOL_ITERATIONS = 10


__all__ = [
    "DEFAULT_MAX_TOOL_ITERATIONS",
    "MAX_TOOL_ITERATIONS_CAP",
    "PURPOSE_HINT_HEADER",
    "TOOL_ACTIVITY_FIELD",
    "AnsweredRounds",
    "LoopRounds",
    "MaxToolIterationsExceeded",
    "RoundGate",
    "ToolBackend",
    "inject_purpose_hints",
    "mcp_tool_loop",
    "mcp_tool_loop_stream",
    "prompt_chars",
    "reports_tool_activity",
]


PURPOSE_HINT_HEADER = "You have access to the following tools:"


def inject_purpose_hints(
    messages: list[dict[str, Any]],
    hints: list[tuple[str, str]],
    *,
    header: str | None = None,
) -> list[dict[str, Any]]:
    """Header priority: the request's ``header``, then ``OTARI_TOOLS_HEADER``, then
    ``PURPOSE_HINT_HEADER``; a developer message may precede the system one.
    """
    if not hints:
        return messages

    effective_header = header or otari_env("TOOLS_HEADER") or PURPOSE_HINT_HEADER
    lines = [effective_header]
    for name, hint in hints:
        lines.append(f"- {name}: {hint}")
    block = "\n".join(lines)

    out = list(messages)
    system_idx = next((i for i, m in enumerate(out) if m.get("role") == "system"), None)
    if system_idx is None:
        out.insert(0, {"role": "system", "content": block})
        return out

    existing = out[system_idx].get("content")
    if existing is None:
        new_content: Any = block
    elif isinstance(existing, str):
        new_content = f"{existing}\n\n{block}" if existing else block
    elif isinstance(existing, list):
        new_content = [{"type": "text", "text": block}, *existing]
    else:
        new_content = block
    out[system_idx] = {**out[system_idx], "content": new_content}
    return out


def _accumulate_tool_call_deltas(slots: dict[int, dict[str, Any]], deltas: list[Any]) -> None:
    for delta in deltas:
        idx = delta.index
        slot = slots.setdefault(idx, {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
        if getattr(delta, "id", None):
            slot["id"] = delta.id
        if getattr(delta, "type", None):
            slot["type"] = delta.type
        fn = getattr(delta, "function", None)
        if fn is not None:
            if getattr(fn, "name", None):
                slot["function"]["name"] += fn.name
            if getattr(fn, "arguments", None):
                slot["function"]["arguments"] += fn.arguments
        if extra_content := getattr(delta, "extra_content", None):
            slot["extra_content"] = extra_content


def _tool_call_dict(tc: Any) -> dict[str, Any]:
    """``extra_content`` carries provider state the next request must echo back, such as Gemini's
    ``thought_signature``.
    """
    out: dict[str, Any] = {
        "id": tc.id,
        "type": "function",
        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
    }
    if extra_content := getattr(tc, "extra_content", None):
        out["extra_content"] = extra_content
    return out


def _with_tool_calls(event: ChatCompletionChunk, tool_calls: list[Any] | None) -> ChatCompletionChunk | None:
    """``None`` means the rewrite failed and the chunk is dropped: forwarding it would hand the
    client a gateway tool call it can never answer.
    """
    try:
        choice = event.choices[0]
        new_delta = choice.delta.model_copy(update={"tool_calls": tool_calls})
        new_choice = choice.model_copy(update={"delta": new_delta})
        return event.model_copy(update={"choices": [new_choice]})
    except (AttributeError, TypeError, IndexError):
        logger.warning("Could not strip gateway tool_calls from a streamed chunk; dropping it")
        return None


def _stripped_tool_calls(event: ChatCompletionChunk) -> ChatCompletionChunk:
    """The finish reason must reach the client, and a terminal with no tool_calls is a valid stream
    while one carrying the gateway's own call is not.
    """
    stripped = _with_tool_calls(event, None)
    return stripped if stripped is not None else event


def _finalize_tool_calls(slots: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    return [slots[i] for i in sorted(slots)]


def _execute_split(tool_calls: list[dict[str, Any]], pool: ToolBackend) -> tuple[list[dict[str, Any]], bool]:
    mcp_calls: list[dict[str, Any]] = []
    has_foreign = False
    for tc in tool_calls:
        name = tc.get("function", {}).get("name", "")
        if pool.owns_tool(name):
            mcp_calls.append(tc)
        else:
            has_foreign = True
    return mcp_calls, has_foreign


async def _run_owned_calls(
    pool: ToolBackend,
    mcp_calls: list[dict[str, Any]],
    results: list[dict[str, Any]],
    *,
    budget: ToolUseBudget | None,
    native_tools: frozenset[str],
) -> AsyncGenerator[tuple[bool, list[dict[str, Any]]], None]:
    """Tool failures become a ``[tool error]`` message so the model can recover; only cancellation-
    class exceptions (``BaseException``) propagate.
    """
    for tc in mcp_calls:
        name = tc["function"]["name"]
        args = parse_tool_arguments(name, tc["function"]["arguments"])
        rendering = native_rendering(name, Dialect.CHAT) if name in native_tools else None
        call = NativeCall(name, tc["id"] or "", args or {})
        if args is None:
            results.append({"role": "tool", "tool_call_id": tc["id"] or "", "content": INVALID_ARGUMENTS_ERROR})
            if rendering is not None:
                yield True, rendering.refused(call, Refusal.INVALID_INPUT)
            continue
        capped = is_capped_call(budget, pool, name)
        if capped and budget is not None and budget.exhausted(name):
            results.append({"role": "tool", "tool_call_id": tc["id"] or "", "content": MAX_USES_EXCEEDED_ERROR})
            if rendering is not None:
                yield True, rendering.refused(call, Refusal.CALL_LIMIT)
            continue
        owner = owning_backend(pool, name)
        server = _mcp_server(owner, name) if rendering is None else None
        if rendering is not None:
            yield False, rendering.started(call)
        elif server is not None:
            yield False, [mcp_entry(call, server, "in_progress")]
        raised = False
        try:
            text = await owner.call_tool(name, args)
        except Exception as exc:  # noqa: BLE001 - see docstring
            detail = tool_failure_detail(owner, name)
            log_tool_failure(name, detail, exc)
            text = f"[tool error] {detail}"
            raised = True
        else:
            if capped and budget is not None:
                budget.record(name, text)
        results.append({"role": "tool", "tool_call_id": tc["id"] or "", "content": text})
        if rendering is not None:
            yield True, rendering.ran(replace(call, failed=is_tool_error(text), raised=raised), owner)
        elif server is not None:
            yield True, [mcp_entry(call, server, "failed" if is_tool_error(text) else "completed", text)]


def _mcp_server(backend: ToolBackend, name: str) -> str | None:
    server_name_for_tool = getattr(backend, "server_name_for_tool", None)
    return server_name_for_tool(name) if callable(server_name_for_tool) else None


async def _execute_mcp_calls(
    pool: ToolBackend,
    mcp_calls: list[dict[str, Any]],
    *,
    budget: ToolUseBudget | None = None,
    native_tools: frozenset[str] = frozenset(),
    ended: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """The ``otari_tool_calls`` entries of each ended call go to ``ended``, which a response that is
    not streamed carries.
    """
    results: list[dict[str, Any]] = []
    async with aclosing(
        _run_owned_calls(pool, mcp_calls, results, budget=budget, native_tools=native_tools)
    ) as reports:
        async for call_ended, entries in reports:
            if call_ended and ended is not None:
                ended.extend(entries)
    return results


def _gateway_chunk(template: ChatCompletionChunk, field_name: str, value: Any) -> ChatCompletionChunk:
    """One choice with an empty ``delta`` keeps the chunk ordinary to a client that reads only
    ``choices``.
    """
    chunk = ChatCompletionChunk(
        id=template.id,
        object="chat.completion.chunk",
        created=template.created,
        model=template.model,
        choices=[ChunkChoice(index=0, delta=ChoiceDelta(), finish_reason=None)],
    )
    setattr(chunk, field_name, value)
    return chunk


@dataclass
class _ChatTotals:
    """``tool_calls`` stays empty in a stream, which sends each entry as its call starts and ends;
    ``stream_id`` is the first chunk's id.
    """

    prompt: int = 0
    completion: int = 0
    cache_read: int = 0
    cache_read_reported: bool = False
    cache_write: int = 0
    cache_write_5m: int = 0
    cache_write_1h: int = 0
    reasoning: int = 0
    image: int = 0
    web_searches: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    stream_id: str | None = None


def _add_usage(acc: _ChatTotals, usage: CompletionUsage | None) -> None:
    if usage is None:
        return
    acc.prompt += usage.prompt_tokens or 0
    acc.completion += usage.completion_tokens or 0
    acc.cache_read += cache_read_tokens_of(usage)
    acc.cache_read_reported |= cache_read_tokens_reported_of(usage)
    acc.cache_write += cache_write_tokens_of(usage)
    ttl = getattr(usage.prompt_tokens_details, "cache_creation_token_details", None)
    acc.cache_write_5m += getattr(ttl, "ephemeral_5m_input_tokens", None) or 0
    acc.cache_write_1h += cache_write_1h_tokens_of(usage)
    acc.reasoning += reasoning_tokens_of(usage)
    acc.image += image_output_tokens_of(usage)
    acc.web_searches += provider_web_searches_of(usage)


def _fold_usage(completion: ChatCompletion | ChatCompletionChunk, totals: _ChatTotals) -> None:
    usage = completion.usage
    if usage is None:
        return
    usage.prompt_tokens = totals.prompt
    usage.completion_tokens = totals.completion
    usage.total_tokens = totals.prompt + totals.completion
    # Chat counts cache reads and writes inside ``prompt_tokens`` and breaks them out in the
    # details.
    details = usage.prompt_tokens_details
    if details is None and (totals.cache_read_reported or totals.cache_write):
        details = usage.prompt_tokens_details = PromptTokensDetails()
    if details is not None:
        details.cached_tokens = totals.cache_read if totals.cache_read_reported else None
        if totals.cache_write or details.cache_write_tokens is not None:
            details.cache_write_tokens = totals.cache_write
        if totals.cache_write_5m or totals.cache_write_1h or details.cache_creation_token_details is not None:
            details.cache_creation_token_details = CacheCreationTokenDetails(
                ephemeral_5m_input_tokens=totals.cache_write_5m,
                ephemeral_1h_input_tokens=totals.cache_write_1h,
            )
    reasoning = usage.completion_tokens_details
    if reasoning is None and (totals.reasoning or totals.image):
        reasoning = usage.completion_tokens_details = CompletionTokensDetails()
    if reasoning is not None:
        reasoning.reasoning_tokens = totals.reasoning
        if totals.image:
            reasoning.image_tokens = totals.image
    if totals.web_searches:
        usage.server_tool_use = ServerToolUsage(web_search_requests=totals.web_searches)


# Reported beside ``choices``, not in the delta, where it would also be copied under
# ``provider_specific_fields`` and sent twice.
TOOL_ACTIVITY_FIELD = "otari_tool_activity"

_ACTIVITY_RESULT_LIMIT = 8_000


def reports_tool_activity(endpoint: str) -> bool:
    return endpoint == PLAYGROUND_USAGE_ENDPOINT


def _call_activity(call: dict[str, Any]) -> dict[str, Any]:
    function = call.get("function", {})
    return {
        "type": "tool_call",
        "id": call.get("id") or "",
        "name": function.get("name", ""),
        "arguments": function.get("arguments") or "",
    }


def _result_activity(call: dict[str, Any], message: dict[str, Any]) -> dict[str, Any]:
    content = str(message.get("content") or "")
    return {
        "type": "tool_result",
        "id": call.get("id") or "",
        "name": call.get("function", {}).get("name", ""),
        "content": content[:_ACTIVITY_RESULT_LIMIT],
        "truncated": len(content) > _ACTIVITY_RESULT_LIMIT,
        "is_error": is_tool_error(content),
    }


# OpenAI ends a round that answers a named ``tool_choice`` with ``stop``.
_TOOL_ROUND_FINISH_REASONS = ("tool_calls", "stop")


class _ChatStreamState:
    def __init__(self) -> None:
        self.slots: dict[int, dict[str, Any]] = {}
        self.finish_reason: str | None = None
        self.pending_terminal: ChatCompletionChunk | None = None
        # ``include_usage`` chunks sent after the finish chunk are held back with it, so the rounds
        # the loop hides are billed on the one the client sees.
        self.usage_chunks: list[ChatCompletionChunk] = []
        self.mcp_calls: list[dict[str, Any]] = []
        # A provider's preamble chunk with no choices may carry no id, model or created, so the
        # first chunk with choices is the template.
        self.first: ChatCompletionChunk | None = None
        # Gateway-owned calls are dropped, so survivors are renumbered gapless: a first fragment
        # numbered 1 makes the official OpenAI client raise IndexError.
        self.visible_tool_index: dict[int, int] = {}
        self.next_visible_tool_index = 0
        self.template: ChatCompletionChunk | None = None

    def deferred_terminal(self) -> list[ChatCompletionChunk]:
        head = [self.pending_terminal] if self.pending_terminal is not None else []
        return [*head, *self.usage_chunks]

    def usage_carrier(self) -> ChatCompletionChunk | None:
        return next((c for c in reversed(self.deferred_terminal()) if c.usage is not None), None)


class _ChatToolLoopStrategy:
    """``acompletion`` is resolved as a module global at call time so tests can monkeypatch
    ``gateway.services.mcp_loop.acompletion``.
    """

    transcript_key = "messages"

    def __init__(
        self,
        *,
        budget: ToolUseBudget | None = None,
        native_tools: frozenset[str] = frozenset(),
        emit_activity: bool = False,
    ) -> None:
        # Absent unless the caller capped searches, is owed a report or asked for activity, which
        # keeps the shared instance in ``_strategy_for`` stateless.
        self._budget = budget
        self._native_tools = native_tools
        self._emit_activity = emit_activity

    def coerce_transcript(self, value: Any) -> list[Any]:
        return list(value or [])

    def convert_pool_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return tools

    async def call(self, kwargs: dict[str, Any]) -> ChatCompletion:
        completion: ChatCompletion = await acompletion(**kwargs)  # type: ignore[assignment]
        return completion

    def new_usage_accumulator(self) -> _ChatTotals:
        return _ChatTotals()

    def accumulate_usage(self, acc: _ChatTotals, result: ChatCompletion) -> None:
        _add_usage(acc, result.usage)

    def output_tokens(self, acc: _ChatTotals) -> int:
        return acc.completion

    def fold_usage(self, result: ChatCompletion, acc: _ChatTotals) -> None:
        if result.usage is None and (acc.prompt or acc.completion or acc.web_searches):
            # A non-streamed result is settled from its usage alone, so a final round omitting usage
            # would bill the hidden rounds as nothing.
            result.usage = CompletionUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        _fold_usage(result, acc)
        if acc.tool_calls:
            setattr(result, OTARI_TOOL_CALLS_FIELD, list(acc.tool_calls))

    def exit_before_split(self, result: ChatCompletion) -> bool:
        return not result.choices or result.choices[0].finish_reason not in _TOOL_ROUND_FINISH_REASONS

    def split_owned(self, result: ChatCompletion, pool: ToolBackend) -> tuple[list[Any], bool]:
        if not result.choices:
            return [], False
        sdk_calls = result.choices[0].message.tool_calls or []
        # Duck-type on ``.function``: ``acompletion`` returns the OpenAI SDK's class while any_llm
        # exposes a distinct same-named alias, so ``isinstance`` fails.
        tool_calls = [_tool_call_dict(tc) for tc in sdk_calls if hasattr(tc, "function")]
        owned, has_foreign = _execute_split(tool_calls, pool)
        # A custom tool call is always the caller's: the gateway's tools are functions.
        return owned, has_foreign or len(tool_calls) < len(sdk_calls)

    async def _run_into(self, pool: ToolBackend, owned: list[Any], acc: _ChatTotals | None) -> list[dict[str, Any]]:
        ended = acc.tool_calls if acc is not None else None
        return await _execute_mcp_calls(pool, owned, budget=self._budget, native_tools=self._native_tools, ended=ended)

    async def execute_owned(
        self, pool: ToolBackend, owned: list[Any], acc: _ChatTotals | None = None
    ) -> list[dict[str, Any]]:
        return await self._run_into(pool, owned, acc)

    def filter_owned(self, result: ChatCompletion, owned: list[Any], pool: ToolBackend) -> None:
        choice = result.choices[0]
        sdk_calls = choice.message.tool_calls or []
        foreign_sdk_calls = [
            tc for tc in sdk_calls if not (hasattr(tc, "function") and pool.owns_tool(tc.function.name))
        ]
        try:
            choice.message.tool_calls = foreign_sdk_calls or None
        except (AttributeError, TypeError):
            logger.warning(
                "MCP-mixed: could not filter tool_calls on response; client will see MCP calls "
                "the gateway already executed (no-op on the client side).",
            )

    def end_answer(self, result: ChatCompletion) -> None:
        choice = result.choices[0]
        if not choice.message.tool_calls:
            choice.finish_reason = "stop"

    async def advance_transcript(
        self,
        transcript: list[Any],
        result: ChatCompletion,
        owned: list[Any],
        pool: ToolBackend,
        acc: _ChatTotals | None = None,
    ) -> None:
        transcript.append({"role": "assistant", "tool_calls": owned})
        transcript.extend(await self._run_into(pool, owned, acc))

    async def open_stream(self, kwargs: dict[str, Any]) -> AsyncIterator[ChatCompletionChunk]:
        stream: AsyncIterator[ChatCompletionChunk] = await acompletion(**kwargs)  # type: ignore[assignment]
        return stream

    def new_stream_state(self) -> _ChatStreamState:
        return _ChatStreamState()

    def new_stream_accumulator(self) -> _ChatTotals:
        return self.new_usage_accumulator()

    def observe(
        self,
        state: _ChatStreamState,
        event: ChatCompletionChunk,
        pool: ToolBackend,
        acc: _ChatTotals,
    ) -> tuple[StreamAction, ChatCompletionChunk]:
        # Each round has its own provider id but the client reads one completion, so every chunk
        # carries the first id; a choiceless preamble does not set it.
        if acc.stream_id is None:
            if event.choices and event.id:
                acc.stream_id = event.id
        elif event.id != acc.stream_id:
            event = event.model_copy(update={"id": acc.stream_id})
        if state.template is None or (event.choices and not state.template.choices):
            state.template = event
        if state.first is None and event.choices:
            state.first = event
        if not event.choices and event.usage is not None:
            state.usage_chunks.append(event)
            return StreamAction.DEFER, event
        chunk_is_terminal = False
        hide = False
        visible = event
        if event.choices:
            choice = event.choices[0]
            delta = getattr(choice, "delta", None)
            if delta is not None and getattr(delta, "tool_calls", None):
                _accumulate_tool_call_deltas(state.slots, delta.tool_calls)
                # A fragment carrying only arguments has no name, so ownership is resolved from the
                # accumulated slot for its index.
                foreign = [tc for tc in delta.tool_calls if not self._owned_fragment(state, pool, tc)]
                renumbered = [self._renumbered(state, tc) for tc in foreign]
                rewritten: ChatCompletionChunk | None = None
                if len(foreign) != len(delta.tool_calls):
                    if foreign or getattr(delta, "content", None):
                        rewritten = _with_tool_calls(event, renumbered or None)
                        hide = rewritten is None
                    else:
                        hide = True
                elif any(tc is not original for tc, original in zip(renumbered, foreign, strict=True)):
                    rewritten = _with_tool_calls(event, renumbered)
                    hide = rewritten is None
                if rewritten is not None:
                    visible = rewritten
            if choice.finish_reason:
                # A trailing ``stop`` chunk from Anthropic must not override ``tool_calls`` already
                # seen in the same iteration.
                if not (state.finish_reason == "tool_calls" and choice.finish_reason != "tool_calls"):
                    state.finish_reason = choice.finish_reason
                chunk_is_terminal = True
        if chunk_is_terminal:
            # Use the rewritten chunk, since a provider packing tool_calls and finish_reason
            # together would otherwise leak the gateway's own call.
            state.pending_terminal = visible if not hide else _stripped_tool_calls(event)
            return StreamAction.DEFER, state.pending_terminal
        if hide:
            return StreamAction.DEFER, event
        return StreamAction.FORWARD, visible

    @staticmethod
    def _renumbered(state: _ChatStreamState, fragment: Any) -> Any:
        """Identity is returned when the index already matches, so a stream with no hidden calls
        forwards byte-identical fragments.
        """
        index = getattr(fragment, "index", None)
        if not isinstance(index, int):
            return fragment
        if index not in state.visible_tool_index:
            state.visible_tool_index[index] = state.next_visible_tool_index
            state.next_visible_tool_index += 1
        visible = state.visible_tool_index[index]
        if visible == index or not hasattr(fragment, "model_copy"):
            return fragment
        return fragment.model_copy(update={"index": visible})

    @staticmethod
    def _owned_fragment(state: _ChatStreamState, pool: ToolBackend, fragment: Any) -> bool:
        index = getattr(fragment, "index", None)
        if not isinstance(index, int):
            return False
        slot = state.slots.get(index)
        name = (slot or {}).get("function", {}).get("name") or ""
        return bool(name) and pool.owns_tool(name)

    def stream_exiting(self, state: _ChatStreamState, pool: ToolBackend) -> bool:
        if state.finish_reason not in _TOOL_ROUND_FINISH_REASONS:
            return True
        tool_calls = _finalize_tool_calls(state.slots)
        state.mcp_calls, has_foreign = _execute_split(tool_calls, pool)
        # Gateway calls in a mixed batch are filtered from the stream but still executed in
        # ``finalize_exit``, as the non-streaming loop does.
        return has_foreign or not state.mcp_calls

    async def finalize_exit(
        self, state: _ChatStreamState, pool: ToolBackend, acc: _ChatTotals
    ) -> AsyncIterator[ChatCompletionChunk]:
        del acc
        async for chunk in self._run_reported(state, pool, []):
            yield chunk

    def end_stream_answer(self, state: _ChatStreamState) -> None:
        state.finish_reason = "stop"
        if state.pending_terminal is not None:
            for choice in state.pending_terminal.choices:
                if choice.finish_reason == "tool_calls":
                    choice.finish_reason = "stop"

    def terminal_events(self, state: _ChatStreamState, acc: _ChatTotals) -> list[ChatCompletionChunk]:
        carrier = state.usage_carrier()
        if carrier is not None:
            totals = replace(acc, tool_calls=[])
            _add_usage(totals, carrier.usage)
            _fold_usage(carrier, totals)
        return state.deferred_terminal()

    def stream_output_tokens(self, acc: _ChatTotals) -> int:
        return acc.completion

    def accumulate_stream_usage(self, acc: _ChatTotals, state: _ChatStreamState) -> None:
        carrier = state.usage_carrier()
        _add_usage(acc, carrier.usage if carrier is not None else None)

    def synthetic_events(self, state: _ChatStreamState, acc: _ChatTotals) -> list[Any]:
        return []

    async def advance_stream_transcript(
        self,
        transcript: list[Any],
        state: _ChatStreamState,
        pool: ToolBackend,
        acc: _ChatTotals,
    ) -> AsyncIterator[ChatCompletionChunk]:
        del acc
        results: list[dict[str, Any]] = []
        async for chunk in self._run_reported(state, pool, results):
            yield chunk
        transcript.append({"role": "assistant", "tool_calls": state.mcp_calls})
        transcript.extend(results)

    async def _run_reported(
        self, state: _ChatStreamState, pool: ToolBackend, results: list[dict[str, Any]]
    ) -> AsyncIterator[ChatCompletionChunk]:
        template = state.template if self._emit_activity else None
        if template is None:
            async for chunk in self._run_calls(state, pool, state.mcp_calls, results):
                yield chunk
            return
        for call in state.mcp_calls:
            yield _gateway_chunk(template, TOOL_ACTIVITY_FIELD, _call_activity(call))
            ran: list[dict[str, Any]] = []
            async for chunk in self._run_calls(state, pool, [call], ran):
                yield chunk
            results.extend(ran)
            yield _gateway_chunk(template, TOOL_ACTIVITY_FIELD, _result_activity(call, ran[0]))

    async def _run_calls(
        self, state: _ChatStreamState, pool: ToolBackend, calls: list[dict[str, Any]], results: list[dict[str, Any]]
    ) -> AsyncIterator[ChatCompletionChunk]:
        reports = _run_owned_calls(pool, calls, results, budget=self._budget, native_tools=self._native_tools)
        async with aclosing(reports):
            async for _ended, entries in reports:
                if entries and state.first is not None:
                    yield _gateway_chunk(state.first, OTARI_TOOL_CALLS_FIELD, entries)


_CHAT_STRATEGY = _ChatToolLoopStrategy()

_WEB_TOOLS = frozenset({WEB_SEARCH_TOOL_NAME, WEB_FETCH_TOOL_NAME})
_CALLER_TOOL_TYPES = ("function", "custom")
_WEB_SEARCH_OPTIONS = "web_search_options"


def _sent_to_provider(completion_kwargs: dict[str, Any], field: str) -> list[Any]:
    """A field reaches the provider as an argument of the call or forwarded in ``extra_body``, which
    carries an instance's ``request_fields`` and an endpoint's default parameters.
    """
    extra_body = completion_kwargs.get("extra_body")
    forwarded = extra_body if isinstance(extra_body, dict) else {}
    return [fields[field] for fields in (completion_kwargs, forwarded) if fields.get(field) is not None]


def _reports_search_trace(completion_kwargs: dict[str, Any], native_tools: frozenset[str]) -> bool:
    """Whether the request has a search or fetch tool and the gateway runs every one it has.

    A tool the provider runs may search or read pages that no entry here reports, so a request
    that leaves the provider one, or ``web_search_options``, gets no trace.
    """
    if not native_tools & _WEB_TOOLS or _sent_to_provider(completion_kwargs, _WEB_SEARCH_OPTIONS):
        return False
    return all(
        isinstance(tools, list)
        and all(isinstance(tool, dict) and tool.get("type") in _CALLER_TOOL_TYPES for tool in tools)
        for tools in _sent_to_provider(completion_kwargs, "tools")
    )


def _search_trace_of(entries: list[Any], pool: ToolBackend, answer: str) -> dict[str, Any] | None:
    """``None`` when the trace cannot be built: the answer goes out without it."""
    try:
        return search_trace([entry for entry in entries if isinstance(entry, dict)], page_reads(pool), answer)
    except Exception as exc:  # noqa: BLE001 - the answer never fails for its trace
        # The class alone: the exception's text can carry a query, a URL or the answer.
        logger.warning("Search trace left out of a chat completion: %s", type(exc).__name__)
        return None


def _report_search_trace(result: ChatCompletion, pool: ToolBackend) -> None:
    content = result.choices[0].message.content if result.choices else None
    entries = getattr(result, OTARI_TOOL_CALLS_FIELD, None) or []
    trace = _search_trace_of(list(entries), pool, content if isinstance(content, str) else "")
    if trace is not None:
        setattr(result, OTARI_SEARCH_TRACE_FIELD, trace)


class _TracedStream:
    """The first choice's text and the ended tool call entries of a stream, read as its chunks go to
    the client, so positions in the trace count in the text the client received.
    """

    def __init__(self, pool: ToolBackend) -> None:
        self._pool = pool
        self._text: list[str] = []
        self._entries: list[Any] = []
        self._reported = False

    def report_before(self, chunk: ChatCompletionChunk) -> ChatCompletionChunk | None:
        """The chunk carrying the trace, once, when ``chunk`` is the one that finishes the answer.

        The stream strategy holds back the chunk whose first listed choice carries a
        ``finish_reason`` and sends it after every other chunk with choices, so that chunk finishes
        the answer whichever choice it is for, and the first choice's text is whole by then.
        """
        self._entries.extend(getattr(chunk, OTARI_TOOL_CALLS_FIELD, None) or [])
        choices = chunk.choices or []
        for choice in choices:
            content = getattr(choice.delta, "content", None)
            if choice.index == 0 and isinstance(content, str):
                self._text.append(content)
        finishes = bool(choices and choices[0].finish_reason)
        if not finishes or self._reported:
            return None
        self._reported = True
        trace = _search_trace_of(self._entries, self._pool, "".join(self._text))
        return _gateway_chunk(chunk, OTARI_SEARCH_TRACE_FIELD, trace) if trace is not None else None


def _strategy_for(
    budget: ToolUseBudget | None, native_tools: frozenset[str] = frozenset(), *, emit_activity: bool = False
) -> _ChatToolLoopStrategy:
    if budget is None and not native_tools and not emit_activity:
        return _CHAT_STRATEGY
    return _ChatToolLoopStrategy(budget=budget, native_tools=native_tools, emit_activity=emit_activity)


async def mcp_tool_loop_stream(
    *,
    completion_kwargs: dict[str, Any],
    pool: ToolBackend,
    max_iterations: int,
    use_budget: ToolUseBudget | None = None,
    native_tools: frozenset[str] = frozenset(),
    emit_activity: bool = False,
    on_first_response: Callable[[], None] | None = None,
    round_gate: RoundGate | None = None,
    rounds: LoopRounds | None = None,
    native_capture: NativeToolCapture | None = None,
) -> AsyncGenerator[ChatCompletionChunk, None]:
    """An intermediate terminal chunk is dropped when the loop iterates again: forwarding it would
    tell SDKs it is the final answer and truncate the rest.
    """
    traced = _TracedStream(pool) if _reports_search_trace(completion_kwargs, native_tools) else None
    # ``aclosing`` propagates downstream closes (client disconnect) to the upstream provider stream
    # instead of waiting for generator finalization.
    async with aclosing(
        run_tool_loop_stream(
            strategy=_strategy_for(use_budget, native_tools, emit_activity=emit_activity),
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
        async for chunk in inner:
            if traced is not None and (report := traced.report_before(chunk)) is not None:
                yield report
            yield chunk


async def mcp_tool_loop(
    *,
    completion_kwargs: dict[str, Any],
    pool: ToolBackend,
    max_iterations: int,
    on_first_response: Callable[[], None] | None = None,
    use_budget: ToolUseBudget | None = None,
    native_tools: frozenset[str] = frozenset(),
    round_gate: RoundGate | None = None,
    native_capture: NativeToolCapture | None = None,
) -> ChatCompletion:
    """A first response with no choices is a provider failure; a later one is returned as the answer
    so the rounds before it are billed.
    """
    result = await run_tool_loop(
        strategy=_strategy_for(use_budget, native_tools),
        completion_kwargs=completion_kwargs,
        pool=pool,
        max_iterations=max_iterations,
        on_first_response=on_first_response,
        check_first_response=require_choices,
        native_capture=native_capture,
        round_gate=round_gate,
        use_budget=use_budget,
    )
    if _reports_search_trace(completion_kwargs, native_tools):
        _report_search_trace(result, pool)
    return result
