"""Each strategy resolves ``acompletion``, ``amessages`` and ``aresponses`` as a module global of
its own format module, so tests monkeypatch them there.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import copy
import json
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, aclosing, nullcontext, suppress
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar, cast

from gateway.log_config import logger
from gateway.services.file_extractors import pdf_page_and_text_chars

if TYPE_CHECKING:
    from gateway.services.tools import ToolUseBudget
    from gateway.services.traces import NativeToolCapture

ResultT = TypeVar("ResultT")
ChunkT = TypeVar("ChunkT")
StateT = TypeVar("StateT")
AccT = TypeVar("AccT")


class ToolBackend(Protocol):
    @property
    def openai_tools(self) -> list[dict[str, Any]]: ...

    def owns_tool(self, name: str) -> bool: ...

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str: ...

    def purpose_hints(self) -> list[tuple[str, str]]: ...


class RoundGate(Protocol):
    """Every later round resends the whole transcript and is billed, so it is held on its own; a
    round the budgets cannot hold is sent as the last.
    """

    async def admit(self, prompt_chars: int, output_tokens: int | None) -> bool:
        """``output_tokens`` is what the round before reported writing, or None where it reported no
        usage.
        """
        ...


def tool_failure_detail(pool: ToolBackend, name: str) -> str:
    """Never names the exception: its text can carry a URL with a query credential, a header value
    or an internal hostname.
    """
    server_name_for_tool = getattr(pool, "server_name_for_tool", None)
    if callable(server_name_for_tool) and server_name_for_tool(name):
        return "MCP tool execution failed"
    return "Gateway tool execution failed"


def log_tool_failure(name: str, detail: str, exc: BaseException) -> None:
    logger.warning("%s: %s", detail, name, extra={"error_type": type(exc).__name__})


INVALID_ARGUMENTS_ERROR = (
    "[tool error] invalid_input: the arguments were not a JSON object, so the tool did not run. "
    "Call the tool again with its arguments as a JSON object."
)


def parse_tool_arguments(name: str, raw: str | None) -> dict[str, Any] | None:
    """Empty or blank arguments read as none; ``None`` is refused with ``INVALID_ARGUMENTS_ERROR``
    rather than run with arguments it did not send.
    """
    try:
        parsed = json.loads((raw or "").strip() or "{}")
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        return parsed
    logger.warning("Tool call arguments are not a JSON object; not running %s", name)
    return None


class MaxToolIterationsExceeded(Exception): ...


_ANSWERED_ROUNDS = "otari_answered_rounds"


@dataclass(frozen=True)
class AnsweredRounds:
    """A loop failing after answered rounds has no answer to fold their usage onto, so it rides on
    the exception for the failure row to bill.
    """

    result: Any = None
    events: tuple[Any, ...] = ()

    def attach(self, exc: BaseException) -> None:
        with suppress(AttributeError):
            setattr(exc, _ANSWERED_ROUNDS, self)

    @staticmethod
    def of(exc: BaseException | None) -> AnsweredRounds | None:
        return getattr(exc, _ANSWERED_ROUNDS, None)


class LoopRounds:
    """A client disconnect closes the loop at a ``yield`` with nothing raised, and continued rounds
    forward no usage, so settlement reads them here.
    """

    __slots__ = ("_answered", "_strategy")

    def __init__(self) -> None:
        self._strategy: StreamToolLoopStrategy[Any, Any, Any] | None = None
        self._answered: Any = None

    def start(self) -> None:
        self._strategy, self._answered = None, None

    def keep(self, strategy: StreamToolLoopStrategy[Any, Any, Any], answered: Any) -> None:
        self._strategy, self._answered = strategy, answered

    def answered(self) -> AnsweredRounds | None:
        if self._strategy is None or self._answered is None:
            return None
        return AnsweredRounds(events=_rendered(self._strategy, self._answered))


def _rendered(strategy: StreamToolLoopStrategy[Any, Any, Any], answered: Any) -> tuple[Any, ...]:
    """Rendering folds usage into the state it reads, so it works on a copy."""
    return tuple(strategy.terminal_events(*copy.deepcopy(answered)))


def _carry_answered(exc: BaseException, strategy: ToolLoopStrategy[Any, Any], answered: Any, acc: Any) -> None:
    if answered is not None:
        strategy.fold_usage(answered, acc)
        AnsweredRounds(result=answered).attach(exc)


def _carry_answered_stream(exc: BaseException, strategy: StreamToolLoopStrategy[Any, Any, Any], answered: Any) -> None:
    if answered is not None:
        AnsweredRounds(events=_rendered(strategy, answered)).attach(exc)


async def _carrying_answered(
    stream: AsyncIterator[Any], strategy: StreamToolLoopStrategy[Any, Any, Any], answered: Any
) -> AsyncGenerator[Any]:
    try:
        async for event in stream:
            yield event
    except Exception as exc:
        _carry_answered_stream(exc, strategy, answered)
        raise


class StreamAction(Enum):
    FORWARD = auto()
    DEFER = auto()
    BREAK = auto()


class ToolLoopStrategy(Protocol, Generic[ResultT, AccT]):
    transcript_key: str

    def coerce_transcript(self, value: Any) -> list[Any]: ...

    def convert_pool_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]: ...

    async def call(self, kwargs: dict[str, Any]) -> ResultT: ...

    def new_usage_accumulator(self) -> AccT: ...

    def accumulate_usage(self, acc: AccT, result: ResultT) -> None: ...

    def output_tokens(self, acc: AccT) -> int: ...

    def fold_usage(self, result: ResultT, acc: AccT) -> None: ...

    def exit_before_split(self, result: ResultT) -> bool: ...

    def split_owned(self, result: ResultT, pool: ToolBackend) -> tuple[list[Any], bool]: ...

    async def execute_owned(
        self, pool: ToolBackend, owned: list[Any], acc: AccT | None = None
    ) -> list[dict[str, Any]]: ...

    def filter_owned(self, result: ResultT, owned: list[Any], pool: ToolBackend) -> None: ...

    def end_answer(self, result: ResultT) -> None: ...

    async def advance_transcript(
        self,
        transcript: list[Any],
        result: ResultT,
        owned: list[Any],
        pool: ToolBackend,
        acc: AccT,
    ) -> None: ...


class StreamToolLoopStrategy(Protocol, Generic[ChunkT, StateT, AccT]):
    transcript_key: str

    def coerce_transcript(self, value: Any) -> list[Any]: ...

    def convert_pool_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]: ...

    async def open_stream(self, kwargs: dict[str, Any]) -> AsyncIterator[ChunkT]: ...

    def new_stream_state(self) -> StateT: ...

    def new_stream_accumulator(self) -> AccT: ...

    def observe(self, state: StateT, event: ChunkT, pool: ToolBackend, acc: AccT) -> tuple[StreamAction, ChunkT]: ...

    def stream_exiting(self, state: StateT, pool: ToolBackend) -> bool: ...

    def terminal_events(self, state: StateT, acc: AccT) -> list[ChunkT]: ...

    def accumulate_stream_usage(self, acc: AccT, state: StateT) -> None: ...

    def stream_output_tokens(self, acc: AccT) -> int: ...

    def advance_stream_transcript(
        self,
        transcript: list[Any],
        state: StateT,
        pool: ToolBackend,
        acc: AccT,
    ) -> AsyncIterator[ChunkT]: ...

    def synthetic_events(self, state: StateT, acc: AccT) -> list[ChunkT]: ...

    def finalize_exit(self, state: StateT, pool: ToolBackend, acc: AccT) -> AsyncIterator[ChunkT]: ...

    def end_stream_answer(self, state: StateT) -> None: ...


def _prepare(
    strategy_key: str,
    coerce: Callable[[Any], list[Any]],
    convert: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
    completion_kwargs: dict[str, Any],
    pool: ToolBackend,
    *,
    drop_stream: bool,
) -> tuple[list[Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    transcript = coerce(completion_kwargs.get(strategy_key))
    user_tools = list(completion_kwargs.get("tools") or [])
    merged_tools = user_tools + convert(pool.openai_tools)
    excluded = {strategy_key, "tools", "stream"} if drop_stream else {strategy_key, "tools"}
    base = {k: v for k, v in completion_kwargs.items() if k not in excluded}
    return transcript, merged_tools, user_tools, base


def _tool_identity(entry: Any) -> tuple[str | None, str] | None:
    if not isinstance(entry, dict):
        return None
    nested = entry.get("function") or entry.get("custom")
    spec = nested if isinstance(nested, dict) else entry
    name = spec.get("name")
    namespace = entry.get("namespace", spec.get("namespace"))
    if not isinstance(name, str) or (namespace is not None and not isinstance(namespace, str)):
        return None
    return namespace, name


def _unqualified_tool_name(entry: Any) -> str | None:
    identity = _tool_identity(entry)
    return identity[1] if identity is not None and identity[0] is None else None


def _pool_tool_names(pool: ToolBackend) -> frozenset[str]:
    return frozenset(name for tool in pool.openai_tools if (name := _unqualified_tool_name(tool)) is not None)


def _spent_tools(
    budget: ToolUseBudget | None, pool_names: frozenset[str], *, user_tools: list[dict[str, Any]]
) -> tuple[frozenset[str], bool]:
    if budget is None:
        return frozenset(), False
    spent = frozenset(name for name in pool_names if budget.used_up(name))
    return spent, bool(spent) and spent == pool_names and not user_tools


def _allowed_tools(choice: dict[str, Any]) -> dict[str, Any]:
    """Chat Completions nests them under ``allowed_tools``; Responses has them at the top level."""
    nested = choice.get("allowed_tools")
    return nested if isinstance(nested, dict) else choice


def _with_allowed_tools(choice: dict[str, Any], **changes: Any) -> dict[str, Any]:
    nested = choice.get("allowed_tools")
    if isinstance(nested, dict):
        return {**choice, "allowed_tools": {**nested, **changes}}
    return {**choice, **changes}


def _without_withheld(choice: Any, withheld: Callable[[str], bool]) -> Any:
    """Providers refuse an ``allowed_tools`` list naming an undeclared tool."""
    name = _unqualified_tool_name(choice)
    if name is not None:
        return _released_tool_choice(choice) if withheld(name) else choice
    if not isinstance(choice, dict) or choice.get("type") != "allowed_tools":
        return choice
    entries = _allowed_tools(choice).get("tools")
    if not isinstance(entries, list):
        return choice
    kept = [
        entry for entry in entries if (entry_name := _unqualified_tool_name(entry)) is None or not withheld(entry_name)
    ]
    if not kept:
        return "none"
    if len(kept) == len(entries):
        return choice
    return _with_allowed_tools(choice, tools=kept)


def _released_tool_choice(choice: Any) -> Any:
    """A forced choice is met by the round that ran it, since sending it again would make the model
    call a tool every round.
    """
    if choice == "required":
        return None
    if not isinstance(choice, dict) or choice.get("type") in {"auto", "none"}:
        return choice
    if choice.get("type") == "allowed_tools":
        return _with_allowed_tools(choice, mode="auto")
    if "disable_parallel_tool_use" in choice:
        return {"type": "auto", "disable_parallel_tool_use": choice["disable_parallel_tool_use"]}
    return None


# Withholding tools is not enough: Gemini 2.5, denied the call it wants mid-task, ends with no
# answer at all.
FINAL_ROUND_NOTE = "No more tool calls are available for this request. Answer now from the results you already have."
FORCED_FINAL_ROUND_NOTE = (
    "Only the tools offered now remain available. Call one of them, using the results you already have."
)


def spent_tools_note(spent: frozenset[str]) -> str:
    names = ", ".join(sorted(spent))
    return f"These tools have reached their limit for this request and are no longer available: {names}."


# Counts about the tokens an image (or a PDF page's rendered image) costs, not its encoded length;
# audio bills by duration, so a request counts it at that length.
_INLINE_MEDIA_CHARS = 6_000

_ESTIMATE_MEDIA_KINDS = ("image", "pdf")
_ROUND_MEDIA_KINDS = ("image", "audio", "pdf")


def _is_pdf_data_url(url: Any) -> bool:
    if not isinstance(url, str):
        return False
    header, sep, _ = url.partition(",")
    if not sep:
        return False
    header_lower = header.lower()
    if not header_lower.startswith("data:"):
        return False
    params = [part.strip() for part in header_lower[5:].split(";")]
    return bool(params) and params[0] == "application/pdf" and "base64" in params[1:]


def _inline_media_kind(part: dict[str, Any]) -> str | None:
    """A base64 source with a media type outside image/* or application/pdf keeps its encoded length."""
    kind = part.get("type")
    if not isinstance(kind, str):
        return None
    if kind == "input_audio":
        return "audio"
    if kind == "image":
        source = part.get("source")
        if isinstance(source, dict) and source.get("type") == "base64":
            media_type = source.get("media_type")
            if isinstance(media_type, str) and media_type.startswith("image/"):
                return "image"
        return None
    if kind in {"image_url", "input_image"}:
        # Chat Completions nests the URL in an object; Responses gives it as a string.
        url = part.get("image_url")
        if isinstance(url, dict):
            url = url.get("url")
        return "image" if isinstance(url, str) and url.startswith("data:image/") else None
    if kind == "document":
        source = part.get("source")
        if isinstance(source, dict) and source.get("type") == "base64":
            media_type = source.get("media_type")
            if (
                isinstance(media_type, str)
                and media_type.split(";", 1)[0].strip().lower() == "application/pdf"
                and isinstance(source.get("data"), str)
            ):
                return "pdf"
        return None
    if kind == "file":
        file_obj = part.get("file")
        if isinstance(file_obj, dict) and _is_pdf_data_url(file_obj.get("file_data")):
            return "pdf"
        return None
    if kind == "input_file":
        return "pdf" if _is_pdf_data_url(part.get("file_data")) else None
    return None


def _pdf_base64_payload(part: dict[str, Any]) -> str | None:
    kind = part.get("type")
    if kind == "document":
        source = part.get("source")
        data = source.get("data") if isinstance(source, dict) else None
        return data if isinstance(data, str) else None
    if kind == "file":
        file_obj = part.get("file")
        file_data = file_obj.get("file_data") if isinstance(file_obj, dict) else None
    elif kind == "input_file":
        file_data = part.get("file_data")
    else:
        return None
    if not isinstance(file_data, str):
        return None
    _, sep, payload = file_data.partition(",")
    return payload if sep else None


def _inline_pdf_chars(part: dict[str, Any]) -> int | None:
    """Pages bill as their rendered image plus their extracted text; unreadable PDFs fail closed."""
    payload = _pdf_base64_payload(part)
    if payload is None:
        return None
    try:
        raw = base64.b64decode(payload, validate=False)
    except (binascii.Error, ValueError):
        return None
    sized = pdf_page_and_text_chars(raw)
    if sized is None:
        return None
    pages, text_chars = sized
    return pages * _INLINE_MEDIA_CHARS + text_chars


def _request_chars(kwargs: dict[str, Any], transcript_key: str) -> int:
    """Media in content-block positions counts at its allowance: its encoded length would grow the
    hold by hundreds of thousands of tokens each round.
    """
    transcript = kwargs.get(transcript_key)
    stripped, allowance = _without_transcript_media(transcript, kinds=_ROUND_MEDIA_KINDS)
    if not allowance:
        return len(str(kwargs))
    return len(str({**kwargs, transcript_key: stripped})) + allowance


def _data_url_header(url: Any) -> Any:
    """A data URL's header is caller data that says what it holds, so it counts in full; a URL with
    no delimiter keeps its length.
    """
    if not isinstance(url, str):
        return url
    header, delimiter, _ = url.partition(",")
    return header + delimiter


def _without_media_payload(part: dict[str, Any]) -> dict[str, Any]:
    kept = dict(part)
    kind = part.get("type")
    if kind == "input_audio":
        audio = part.get("input_audio")
        if isinstance(audio, dict):
            kept["input_audio"] = {**audio, "data": None}
    elif kind in {"image", "document"}:
        kept["source"] = {**part["source"], "data": None}
    elif kind == "file":
        file_obj = part.get("file")
        if isinstance(file_obj, dict):
            kept["file"] = {**file_obj, "file_data": _data_url_header(file_obj.get("file_data"))}
    elif kind == "input_file":
        kept["file_data"] = _data_url_header(part.get("file_data"))
    else:
        # Chat Completions nests the URL in an object; Responses gives it as a string.
        url = part.get("image_url")
        if isinstance(url, dict):
            kept["image_url"] = {**url, "url": _data_url_header(url.get("url"))}
        else:
            kept["image_url"] = _data_url_header(url)
    return kept


def _without_media_parts(parts: Any, *, kinds: tuple[str, ...], in_tool_result: bool = False) -> tuple[Any, int]:
    """A ``tool_result`` part nests its content list, searched once, so the walk's depth is fixed."""
    if not isinstance(parts, list):
        return parts, 0
    kept: list[Any] = []
    allowance = 0
    for part in parts:
        if isinstance(part, dict):
            media_kind = _inline_media_kind(part)
            if media_kind in kinds:
                if media_kind == "pdf":
                    pdf_chars = _inline_pdf_chars(part)
                    if pdf_chars is not None:
                        part = _without_media_payload(part)
                        allowance += pdf_chars
                else:
                    part = _without_media_payload(part)
                    allowance += _INLINE_MEDIA_CHARS
            elif not in_tool_result and part.get("type") == "tool_result":
                inner, found = _without_media_parts(part.get("content"), kinds=kinds, in_tool_result=True)
                if found:
                    part = {**part, "content": inner}
                    allowance += found
        kept.append(part)
    return kept, allowance


def _without_item_media(item: Any, *, kinds: tuple[str, ...]) -> tuple[Any, int]:
    if not isinstance(item, dict):
        return item, 0
    allowance = 0
    keys = ("content", "output") if item.get("type") == "function_call_output" else ("content",)
    for key in keys:
        stripped, found = _without_media_parts(item.get(key), kinds=kinds)
        if found:
            item = {**item, key: stripped}
            allowance += found
    return item, allowance


def _without_transcript_media(value: Any, *, kinds: tuple[str, ...]) -> tuple[Any, int]:
    """Only content-block positions are emptied; media-shaped dicts elsewhere, such as a
    ``tool_use`` input, are caller data that keeps its length.
    """
    if not isinstance(value, list):
        return value, 0
    items: list[Any] = []
    allowance = 0
    for item in value:
        kept, found = _without_item_media(item, kinds=kinds)
        items.append(kept)
        allowance += found
    return items, allowance


def _parts_have_inline_pdf(parts: Any, *, in_tool_result: bool = False) -> bool:
    if not isinstance(parts, list):
        return False
    for part in parts:
        if not isinstance(part, dict):
            continue
        if _inline_media_kind(part) == "pdf":
            return True
        if not in_tool_result and part.get("type") == "tool_result":
            if _parts_have_inline_pdf(part.get("content"), in_tool_result=True):
                return True
    return False


def _has_inline_pdf(value: Any) -> bool:
    if not isinstance(value, list):
        return False
    for item in value:
        if not isinstance(item, dict):
            continue
        keys = ("content", "output") if item.get("type") == "function_call_output" else ("content",)
        for key in keys:
            if _parts_have_inline_pdf(item.get(key)):
                return True
    return False


def prompt_chars(value: Any) -> int:
    """Audio counts at its length: it bills by duration, which its encoded size follows, so a flat
    allowance would hold far less than it costs.
    """
    stripped, allowance = _without_transcript_media(value, kinds=_ESTIMATE_MEDIA_KINDS)
    if not allowance:
        return len(str(value))
    return len(str(stripped)) + allowance


async def prompt_chars_async(value: Any) -> int:
    """Offload inline PDF inspection to a worker thread so PDF parsing does not block the event loop."""
    if _has_inline_pdf(value):
        return await asyncio.to_thread(prompt_chars, value)
    return prompt_chars(value)


async def _round_fits(
    gate: RoundGate | None,
    iteration: int,
    kwargs: dict[str, Any],
    output_tokens: int | None,
    transcript_key: str,
) -> bool:
    if gate is None or iteration == 1:
        return True
    chars = (
        await asyncio.to_thread(_request_chars, kwargs, transcript_key)
        if _has_inline_pdf(kwargs.get(transcript_key))
        else _request_chars(kwargs, transcript_key)
    )
    return await gate.admit(chars, output_tokens)


def _written(before: int, after: int) -> int | None:
    """A round the loop continues from wrote at least its tool calls, so an unmoved count means the
    round reported no usage.
    """
    return after - before or None


def _round_request(
    transcript_key: str,
    base: dict[str, Any],
    merged_tools: list[dict[str, Any]],
    user_tools: list[dict[str, Any]],
    pool: ToolBackend,
    transcript: list[Any],
    *,
    first: bool,
    final: bool,
    spent: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    kwargs = _round_kwargs(base, merged_tools, user_tools, pool, first=first, final=final, spent=spent)
    forced = final and _forces_caller_tool(kwargs.get("tool_choice"), user_tools, pool)
    kwargs[transcript_key] = _round_transcript(transcript, final=final, spent=spent, forced=forced)
    return kwargs


def _forces_caller_tool(choice: Any, user_tools: list[dict[str, Any]], pool: ToolBackend) -> bool:
    """A force on the gateway's own tools or a provider's built-in tool is met by the round that ran
    it; the caller's function tools must be called.
    """
    own: set[tuple[str | None, str]] = set()
    for tool in user_tools:
        if tool.get("type") == "namespace" and isinstance(namespace := tool.get("name"), str):
            for child in tool.get("tools") or []:
                if (name := _unqualified_tool_name(child)) is not None:
                    own.add((namespace, name))
                    if not pool.owns_tool(name):
                        own.add((None, name))
        elif tool.get("type") in (None, "function", "custom"):
            if (identity := _tool_identity(tool)) is not None and not pool.owns_tool(identity[1]):
                own.add(identity)
    if not own:
        return False
    if choice == "required" or (isinstance(choice, dict) and choice.get("type") == "any"):
        return True
    if isinstance(choice, dict) and choice.get("type") == "allowed_tools":
        spec = _allowed_tools(choice)
        return spec.get("mode") == "required" and any(_tool_identity(tool) in own for tool in spec.get("tools") or [])
    return _tool_identity(choice) in own


def _round_kwargs(
    base: dict[str, Any],
    merged_tools: list[dict[str, Any]],
    user_tools: list[dict[str, Any]],
    pool: ToolBackend,
    *,
    first: bool,
    final: bool,
    spent: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """The last round withholds the gateway's tools; every provider the loop serves accepts a
    transcript holding calls of a tool no longer declared.
    """
    if final:
        tools = user_tools
    else:
        gateway_tools = merged_tools[len(user_tools) :]
        tools = user_tools + [tool for tool in gateway_tools if _unqualified_tool_name(tool) not in spent]
    kwargs = dict(base)
    if tools:
        kwargs["tools"] = tools
    if not first and "tool_choice" in kwargs and not _forces_caller_tool(kwargs["tool_choice"], user_tools, pool):
        released = _released_tool_choice(kwargs["tool_choice"])
        if released is None:
            kwargs.pop("tool_choice")
        else:
            kwargs["tool_choice"] = released
    if "tool_choice" in kwargs:
        choice = _without_withheld(
            kwargs["tool_choice"], lambda name: name in spent or (final and pool.owns_tool(name))
        )
        if choice is None:
            kwargs.pop("tool_choice")
        else:
            kwargs["tool_choice"] = choice
    if not tools:
        kwargs.pop("tool_choice", None)
        # OpenAI refuses parallel_tool_calls on a request that declares no tools.
        kwargs.pop("parallel_tool_calls", None)
    return kwargs


def _round_transcript(
    transcript: list[Any], *, final: bool, spent: frozenset[str] = frozenset(), forced: bool = False
) -> list[Any]:
    if final:
        return [*transcript, {"role": "user", "content": FORCED_FINAL_ROUND_NOTE if forced else FINAL_ROUND_NOTE}]
    if spent:
        return [*transcript, {"role": "user", "content": spent_tools_note(spent)}]
    return transcript


def _stream_scope(stream: AsyncIterator[Any]) -> AbstractAsyncContextManager[Any]:
    """Streaming loops stop at the terminal event, so without an explicit close the upstream
    generator and connection would wait for garbage collection.
    """
    if hasattr(stream, "aclose"):
        return aclosing(cast(Any, stream))
    return nullcontext(stream)


async def run_tool_loop(
    *,
    strategy: ToolLoopStrategy[ResultT, Any],
    completion_kwargs: dict[str, Any],
    pool: ToolBackend,
    max_iterations: int,
    on_first_response: Callable[[], None] | None = None,
    check_first_response: Callable[[ResultT], ResultT] | None = None,
    round_gate: RoundGate | None = None,
    use_budget: ToolUseBudget | None = None,
    native_capture: NativeToolCapture | None = None,
) -> ResultT:
    """``on_first_response`` locks in the provider after the first call returns, so later failures
    cannot swap providers.
    """
    transcript, merged_tools, user_tools, base = _prepare(
        strategy.transcript_key,
        strategy.coerce_transcript,
        strategy.convert_pool_tools,
        completion_kwargs,
        pool,
        drop_stream=True,
    )
    acc = strategy.new_usage_accumulator()
    first_response_signaled = False
    written: int | None = None
    answered: ResultT | None = None

    pool_names = _pool_tool_names(pool)

    for iteration in range(1, max_iterations + 1):
        spent, nothing_left = _spent_tools(use_budget, pool_names, user_tools=user_tools)
        final = iteration == max_iterations or nothing_left
        kwargs = _round_request(
            strategy.transcript_key,
            base,
            merged_tools,
            user_tools,
            pool,
            transcript,
            first=iteration == 1,
            final=final,
            spent=spent,
        )
        if not await _round_fits(round_gate, iteration, kwargs, written, strategy.transcript_key):
            final = True
            kwargs = _round_request(
                strategy.transcript_key,
                base,
                merged_tools,
                user_tools,
                pool,
                transcript,
                first=iteration == 1,
                final=True,
                spent=spent,
            )
        kwargs["stream"] = False

        try:
            if native_capture is not None:
                native_capture.begin_round(iteration)
            result = await strategy.call(kwargs)
            if native_capture is not None:
                native_capture.observe(result, loop_round=iteration)
        except Exception as exc:
            _carry_answered(exc, strategy, answered, acc)
            raise
        if not first_response_signaled:
            if check_first_response is not None:
                result = check_first_response(result)
            first_response_signaled = True
            if on_first_response is not None:
                on_first_response()
        before = strategy.output_tokens(acc)
        strategy.accumulate_usage(acc, result)
        written = _written(before, strategy.output_tokens(acc))
        answered = result

        stopped = strategy.exit_before_split(result)
        owned, has_foreign = strategy.split_owned(result, pool)
        if has_foreign and not stopped:
            if owned:
                try:
                    await strategy.execute_owned(pool, owned, acc)
                except Exception as exc:
                    _carry_answered(exc, strategy, answered, acc)
                    raise
                strategy.filter_owned(result, owned, pool)
            strategy.fold_usage(result, acc)
            return result
        if stopped or not owned or final:
            if owned:
                # The gateway does not run these calls (the model stopped early, or called a tool on
                # the last round) and the caller never declared the tools.
                strategy.filter_owned(result, owned, pool)
            if owned and not stopped:
                strategy.end_answer(result)
            strategy.fold_usage(result, acc)
            return result

        try:
            await strategy.advance_transcript(transcript, result, owned, pool, acc)
        except Exception as exc:
            _carry_answered(exc, strategy, answered, acc)
            raise

    raise MaxToolIterationsExceeded(f"Exceeded max_tool_iterations={max_iterations}")


async def run_tool_loop_stream(
    *,
    strategy: StreamToolLoopStrategy[ChunkT, Any, Any],
    completion_kwargs: dict[str, Any],
    pool: ToolBackend,
    max_iterations: int,
    on_first_response: Callable[[], None] | None = None,
    round_gate: RoundGate | None = None,
    use_budget: ToolUseBudget | None = None,
    rounds: LoopRounds | None = None,
    native_capture: NativeToolCapture | None = None,
) -> AsyncGenerator[ChunkT, None]:
    """``on_first_response`` fires when the first upstream stream ends, since a round can run the
    gateway's tools without forwarding anything.
    """
    if rounds is not None:
        rounds.start()
    transcript, merged_tools, user_tools, base = _prepare(
        strategy.transcript_key,
        strategy.coerce_transcript,
        strategy.convert_pool_tools,
        completion_kwargs,
        pool,
        drop_stream=False,
    )
    base["stream"] = True
    acc = strategy.new_stream_accumulator()
    written: int | None = None
    answered: tuple[Any, Any] | None = None

    pool_names = _pool_tool_names(pool)

    for iteration in range(1, max_iterations + 1):
        spent, nothing_left = _spent_tools(use_budget, pool_names, user_tools=user_tools)
        final = iteration == max_iterations or nothing_left
        kwargs = _round_request(
            strategy.transcript_key,
            base,
            merged_tools,
            user_tools,
            pool,
            transcript,
            first=iteration == 1,
            final=final,
            spent=spent,
        )
        if not await _round_fits(round_gate, iteration, kwargs, written, strategy.transcript_key):
            final = True
            kwargs = _round_request(
                strategy.transcript_key,
                base,
                merged_tools,
                user_tools,
                pool,
                transcript,
                first=iteration == 1,
                final=True,
                spent=spent,
            )

        try:
            if native_capture is not None:
                native_capture.begin_round(iteration)
            stream = await strategy.open_stream(kwargs)
        except Exception as exc:
            _carry_answered_stream(exc, strategy, answered)
            raise
        if native_capture is not None:
            stream = native_capture.stream(stream, loop_round=iteration)
        state = strategy.new_stream_state()
        events = 0

        async with _stream_scope(stream), aclosing(_carrying_answered(stream, strategy, answered)) as carried:
            async for event in carried:
                events += 1
                action, visible = strategy.observe(state, event, pool, acc)
                if action is StreamAction.BREAK:
                    break
                if action is StreamAction.FORWARD:
                    yield visible

        if iteration == 1 and on_first_response is not None:
            on_first_response()
        if events == 0:
            # Nothing to continue from, so the loop exits with whatever it has sent.
            # The route decides whether that is a complete stream; this line says
            # which round came back empty.
            # codeql[py/clear-text-logging-sensitive-data]
            logger.warning("Tool-loop upstream round %d returned no events model=%s", iteration, kwargs.get("model"))
        if strategy.stream_exiting(state, pool):
            # Gateway tool calls in a mixed batch were hidden from the stream, so they are executed
            # here for side effects, as the non-streaming loop does.
            exiting = (state, copy.deepcopy(acc))
            async for activity in _carrying_answered(strategy.finalize_exit(state, pool, acc), strategy, exiting):
                yield activity
            for terminal in strategy.terminal_events(state, acc):
                yield terminal
            return
        if final:
            # A provider that must declare already-called tools (Bedrock) offers them on the last
            # round, so their hidden calls end the round as the answer.
            strategy.end_stream_answer(state)
            for terminal in strategy.terminal_events(state, acc):
                yield terminal
            return

        before = strategy.stream_output_tokens(acc)
        answered = (state, copy.deepcopy(acc))
        if rounds is not None:
            rounds.keep(strategy, answered)
        strategy.accumulate_stream_usage(acc, state)
        written = _written(before, strategy.stream_output_tokens(acc))
        advancing = strategy.advance_stream_transcript(transcript, state, pool, acc)
        async for activity in _carrying_answered(advancing, strategy, answered):
            yield activity
        for synthetic in strategy.synthetic_events(state, acc):
            yield synthetic

    raise MaxToolIterationsExceeded(f"Exceeded max_tool_iterations={max_iterations}")
