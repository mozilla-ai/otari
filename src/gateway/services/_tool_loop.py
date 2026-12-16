"""Format-agnostic engine for the gateway's agentic tool-use loop.

The chat-completions (:mod:`gateway.services.mcp_loop`), Anthropic Messages
(:mod:`gateway.services.mcp_loop_messages`), and OpenAI Responses
(:mod:`gateway.services.mcp_loop_responses`) tool loops run the same
algorithm: call the provider, split the tool calls it produced into
gateway-owned and caller-supplied (foreign) ones, execute the owned calls,
append the assistant turn plus tool results to the transcript, and re-call
the provider until a terminal answer arrives. Only the wire vocabulary
differs (message shapes, terminal events, usage field names). This module
owns the algorithm once; each format contributes a small strategy object
implementing :class:`ToolLoopStrategy` (non-streaming) and
:class:`StreamToolLoopStrategy` (streaming).

Provider functions are intentionally not called from here: each strategy's
``call`` / ``open_stream`` resolves ``acompletion`` / ``amessages`` /
``aresponses`` as a module global of its own format module at call time, so
tests can keep monkeypatching them there.
"""

from __future__ import annotations

import copy
import json
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, aclosing, nullcontext, suppress
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar, cast

from gateway.log_config import logger

if TYPE_CHECKING:
    from gateway.services.tools import ToolUseBudget
    from gateway.services.traces import NativeToolCapture

ResultT = TypeVar("ResultT")
ChunkT = TypeVar("ChunkT")
StateT = TypeVar("StateT")
AccT = TypeVar("AccT")


class ToolBackend(Protocol):
    """Subset of the tool-backend surface the loop drives.

    Structurally implemented by ``MCPClientPool``, ``SandboxBackend``,
    ``WebSearchBackend``, ``WebFetchBackend`` and ``CombinedToolBackend`` (``services/tools``); each exposes the
    same members the loop and the route pipeline need to advertise tools, decide
    ownership, execute a call, and describe each tool's purpose for the
    system-message hint block. Widening ``pool`` to this Protocol lets the routes
    pass any of those backends without casts.
    """

    @property
    def openai_tools(self) -> list[dict[str, Any]]: ...

    def owns_tool(self, name: str) -> bool: ...

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str: ...

    def purpose_hints(self) -> list[tuple[str, str]]: ...


class RoundGate(Protocol):
    """Holds each tool-loop round after the first on the request's budgets before the round is sent.

    The request's own hold covers its first round and one output limit. Every
    later round resends the whole transcript and is billed too, so it is held on
    its own, together with what the round before it wrote, which leaves the one
    output limit free for the round being sent. A round the budgets cannot hold
    is sent as the loop's last, without the gateway's tools, so the request still
    ends with an answer.
    """

    async def admit(self, prompt_chars: int, output_tokens: int | None) -> bool:
        """Whether a round whose request is ``prompt_chars`` long fits the request's budgets.

        ``output_tokens`` is what the round before reported writing, or None where
        it reported no usage.
        """
        ...


def tool_failure_detail(pool: ToolBackend, name: str) -> str:
    """What the model and the caller are told when a call to ``name`` raised.

    It names the kind of tool and never the exception, whose text can carry a URL
    with a query credential, a header value or an internal hostname. One call gets
    the same words on every path.
    """
    server_name_for_tool = getattr(pool, "server_name_for_tool", None)
    if callable(server_name_for_tool) and server_name_for_tool(name):
        return "MCP tool execution failed"
    return "Gateway tool execution failed"


def log_tool_failure(name: str, detail: str, exc: BaseException) -> None:
    """Log a call that raised, keeping the exception's text out of the line for the same reason."""
    logger.warning("%s: %s", detail, name, extra={"error_type": type(exc).__name__})


INVALID_ARGUMENTS_ERROR = (
    "[tool error] invalid_input: the arguments were not a JSON object, so the tool did not run. "
    "Call the tool again with its arguments as a JSON object."
)


def parse_tool_arguments(name: str, raw: str | None) -> dict[str, Any] | None:
    """The arguments the model sent for a call to ``name``, or ``None`` when they are not a JSON object.

    Empty or blank arguments read as none. A call whose arguments are ``None`` here is refused
    with :data:`INVALID_ARGUMENTS_ERROR` rather than run with arguments it did not send.
    """
    try:
        parsed = json.loads((raw or "").strip() or "{}")
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        return parsed
    logger.warning("Tool call arguments are not a JSON object; not running %s", name)
    return None


class MaxToolIterationsExceeded(Exception):
    """Raised when the loop fails to reach a non-tool-call finish in N rounds."""


_ANSWERED_ROUNDS = "otari_answered_rounds"


@dataclass(frozen=True)
class AnsweredRounds:
    """The usage of the rounds a failed tool loop had answered, carried on the exception it raised.

    The provider bills every round it answers, but a loop that fails on a later round,
    or in one of the gateway's own tool steps, returns no answer to fold their usage onto. The rounds'
    summed usage rides on the exception instead, so the failure row can bill it:
    ``result`` is the last answered round as a finished loop would have returned it,
    and ``events`` are a stream's terminal events in the same form.
    """

    result: Any = None
    events: tuple[Any, ...] = ()

    def attach(self, exc: BaseException) -> None:
        """Leave these rounds on ``exc``, for whichever handler records the failure."""
        with suppress(AttributeError):
            setattr(exc, _ANSWERED_ROUNDS, self)

    @staticmethod
    def of(exc: BaseException | None) -> AnsweredRounds | None:
        """The rounds a tool loop left on ``exc``, or None when it raised before one was answered."""
        return getattr(exc, _ANSWERED_ROUNDS, None)


class LoopRounds:
    """The rounds a streaming tool loop has answered, kept where a request abandoned mid-loop can read them.

    A client that disconnects closes the loop at a ``yield`` with nothing raised
    to carry the rounds on, as :class:`AnsweredRounds` does for a failure, and a
    round the loop continued past forwards no usage: it reaches the caller only
    with the final terminal events. The provider billed those rounds all the
    same, so the request's settlement reads them here.
    """

    __slots__ = ("_answered", "_strategy")

    def __init__(self) -> None:
        self._strategy: StreamToolLoopStrategy[Any, Any, Any] | None = None
        self._answered: Any = None

    def start(self) -> None:
        """Forget the rounds of a previous run, such as a fallover candidate the request did not end on."""
        self._strategy, self._answered = None, None

    def keep(self, strategy: StreamToolLoopStrategy[Any, Any, Any], answered: Any) -> None:
        """Keep the last round the loop continued past, with the usage of the rounds before it."""
        self._strategy, self._answered = strategy, answered

    def answered(self) -> AnsweredRounds | None:
        """The rounds answered so far, in the form a failure carries them, or None before the first."""
        if self._strategy is None or self._answered is None:
            return None
        return AnsweredRounds(events=_rendered(self._strategy, self._answered))


def _rendered(strategy: StreamToolLoopStrategy[Any, Any, Any], answered: Any) -> tuple[Any, ...]:
    """``answered``'s terminal events, rendered from a copy: rendering folds usage into the state it reads."""
    return tuple(strategy.terminal_events(*copy.deepcopy(answered)))


def _carry_answered(exc: BaseException, strategy: ToolLoopStrategy[Any, Any], answered: Any, acc: Any) -> None:
    """Fold the rounds answered so far onto the last of them, and leave it on ``exc``."""
    if answered is not None:
        strategy.fold_usage(answered, acc)
        AnsweredRounds(result=answered).attach(exc)


def _carry_answered_stream(exc: BaseException, strategy: StreamToolLoopStrategy[Any, Any, Any], answered: Any) -> None:
    """Leave the terminal events of the last continued round, with every answered round's usage, on ``exc``.

    ``answered`` is that round's state and the usage of the rounds before it.
    """
    if answered is not None:
        AnsweredRounds(events=_rendered(strategy, answered)).attach(exc)


async def _carrying_answered(
    stream: AsyncIterator[Any], strategy: StreamToolLoopStrategy[Any, Any, Any], answered: Any
) -> AsyncGenerator[Any]:
    """``stream``'s events, leaving the rounds answered before it on an exception it raises."""
    try:
        async for event in stream:
            yield event
    except Exception as exc:
        _carry_answered_stream(exc, strategy, answered)
        raise


class StreamAction(Enum):
    """What the engine does with one upstream stream event.

    ``FORWARD`` yields the event downstream, ``DEFER`` swallows it (the
    strategy stashed it as a pending terminal), and ``BREAK`` additionally
    stops consuming the current upstream stream.
    """

    FORWARD = auto()
    DEFER = auto()
    BREAK = auto()


class ToolLoopStrategy(Protocol, Generic[ResultT, AccT]):
    """Per-format hooks for :func:`run_tool_loop`.

    ``transcript_key`` names the kwargs entry carrying the conversation
    (``messages`` for chat/messages, ``input_data`` for responses).
    """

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
    """Per-format hooks for :func:`run_tool_loop_stream`.

    ``observe`` performs the format's per-event bookkeeping (tool-call delta
    accumulation, terminal-event capture) on the per-iteration ``state`` and
    tells the engine what to do with the event. ``stream_exiting`` makes the
    loop-or-exit decision after the stream ends and stashes whatever the
    continuation needs (owned tool specs) on the state.
    """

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
    """Split ``completion_kwargs`` into (transcript, merged tools, caller's tools, base kwargs)."""
    transcript = coerce(completion_kwargs.get(strategy_key))
    user_tools = list(completion_kwargs.get("tools") or [])
    merged_tools = user_tools + convert(pool.openai_tools)
    excluded = {strategy_key, "tools", "stream"} if drop_stream else {strategy_key, "tools"}
    base = {k: v for k, v in completion_kwargs.items() if k not in excluded}
    return transcript, merged_tools, user_tools, base


def _tool_name(entry: Any) -> str | None:
    """The name a tool or ``tool_choice`` entry names, in any of the three wire shapes.

    Chat Completions nests it under ``function``, or ``custom`` for a custom tool.
    """
    if not isinstance(entry, dict):
        return None
    nested = entry.get("function") or entry.get("custom")
    name = nested.get("name") if isinstance(nested, dict) else entry.get("name")
    return name if isinstance(name, str) else None


def _pool_tool_names(pool: ToolBackend) -> frozenset[str]:
    """The names of the tools ``pool`` runs for the gateway."""
    return frozenset(name for tool in pool.openai_tools if (name := _tool_name(tool)) is not None)


def _spent_tools(
    budget: ToolUseBudget | None, pool_names: frozenset[str], *, user_tools: list[dict[str, Any]]
) -> tuple[frozenset[str], bool]:
    """The pool's tools this request can no longer call, and whether nothing is left to call.

    A tool is used up as ``ToolUseBudget.used_up`` says. A round with every one of them
    used up and none of the caller's tools has nothing left to call, so it is the last
    one, with its note and its handling of a call the model makes anyway.
    """
    if budget is None:
        return frozenset(), False
    spent = frozenset(name for name in pool_names if budget.used_up(name))
    return spent, bool(spent) and spent == pool_names and not user_tools


def _allowed_tools(choice: dict[str, Any]) -> dict[str, Any]:
    """The mode and list of an ``allowed_tools`` choice.

    Chat Completions nests them under ``allowed_tools``; Responses has them at the top level.
    """
    nested = choice.get("allowed_tools")
    return nested if isinstance(nested, dict) else choice


def _with_allowed_tools(choice: dict[str, Any], **changes: Any) -> dict[str, Any]:
    """``choice``, an ``allowed_tools`` choice, with ``changes`` made where its wire shape keeps them."""
    nested = choice.get("allowed_tools")
    if isinstance(nested, dict):
        return {**choice, "allowed_tools": {**nested, **changes}}
    return {**choice, **changes}


def _without_withheld(choice: Any, withheld: Callable[[str], bool]) -> Any:
    """``choice`` without the tools its round withholds; ``None`` drops it.

    A choice naming a withheld tool is released as after its round (see
    :func:`_released_tool_choice`), so Messages keeps ``disable_parallel_tool_use``.
    An ``allowed_tools`` choice loses the withheld entries of its list, and is dropped
    once none is left, since a provider refuses a list naming an undeclared tool.
    """
    name = _tool_name(choice)
    if name is not None:
        return _released_tool_choice(choice) if withheld(name) else choice
    if not isinstance(choice, dict) or choice.get("type") != "allowed_tools":
        return choice
    entries = _allowed_tools(choice).get("tools")
    if not isinstance(entries, list):
        return choice
    kept = [entry for entry in entries if (entry_name := _tool_name(entry)) is None or not withheld(entry_name)]
    if not kept:
        return None
    if len(kept) == len(entries):
        return choice
    return _with_allowed_tools(choice, tools=kept)


def _released_tool_choice(choice: Any) -> Any:
    """``choice`` once its round has run, with any force lifted; ``None`` drops it.

    A forced choice (``required``, Messages' ``any``, a named tool) is met by the
    round that ran it, unless the caller's own tools must meet it (see
    :func:`_forces_caller_tool`). Sent again, it would make the model call a tool every
    round. Messages keeps ``disable_parallel_tool_use`` and an ``allowed_tools``
    choice keeps its list, since neither is a force.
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


# What the last round tells the model. Withholding the tools is not enough on its own:
# Gemini 2.5, denied the call it wants mid-task, ends with no answer at all.
FINAL_ROUND_NOTE = "No more tool calls are available for this request. Answer now from the results you already have."
# What the last round tells the model when it must still call one of the caller's tools.
FORCED_FINAL_ROUND_NOTE = (
    "Only the tools offered now remain available. Call one of them, using the results you already have."
)


def spent_tools_note(spent: frozenset[str]) -> str:
    """What a round tells the model of the tools it no longer offers because they are used up (see ``_spent_tools``).

    Withholding a tool says nothing on its own, and a model denied a call it wants
    mid-task can end with no answer (see :data:`FINAL_ROUND_NOTE`).
    """
    names = ", ".join(sorted(spent))
    return f"These tools have reached their limit for this request and are no longer available: {names}."


# What one inline image counts toward a request's size, and one image or audio clip
# toward a round's: about the tokens an image costs, not its encoded length. Audio
# bills by its duration, so a request counts it at that length instead.
_INLINE_MEDIA_CHARS = 6_000

# Which media a count discounts: an estimate discounts an image payload, and a round
# discounts an audio clip's as well, as the loop has since it gained the allowance.
_ESTIMATE_MEDIA_KINDS = ("image",)
_ROUND_MEDIA_KINDS = ("image", "audio")


def _inline_media_kind(part: dict[str, Any]) -> str | None:
    """Which kind of inline media a content part is, ``"image"`` or ``"audio"``, or ``None``.

    A file such as a PDF is not inline media: it bills by its pages, which its
    encoded length overstates but an image's allowance can understate many times
    over. Nor is a base64 source labeled with a media type that is not an image,
    which keeps its encoded length, since a provider that accepts one bills it as
    what it says it holds.
    """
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
    return None


def _request_chars(kwargs: dict[str, Any], transcript_key: str) -> int:
    """The characters a round's request counts, from ``kwargs`` and the key carrying its transcript.

    The whole request the round sends, its transcript, prompt and tools, at its
    serialized length, except that each inline image or audio clip in a content-block
    position of the transcript counts as :data:`_INLINE_MEDIA_CHARS`. Every round
    resends the whole transcript, so media counted at its encoded length would grow the
    hold by hundreds of thousands of tokens on each round for what the provider bills a
    few thousand for. Only a content-block position is discounted, as
    :func:`prompt_chars` discounts one, so a tool call's input and a tool's schema keep
    the length admission counts them at.
    """
    transcript = kwargs.get(transcript_key)
    stripped, media = _without_transcript_media(transcript, kinds=_ROUND_MEDIA_KINDS)
    if not media:
        return len(str(kwargs))
    return len(str({**kwargs, transcript_key: stripped})) + media * _INLINE_MEDIA_CHARS


def _data_url_header(url: Any) -> Any:
    """``url``, a data URL, with the payload after its delimiter gone and its own header kept.

    ``data:<media type>[;parameters];base64,`` is caller data that says what the URL
    holds, so it counts in full, as an ``image`` part's own ``media_type`` does. A URL
    with no delimiter has no payload section, so it keeps its length.
    """
    if not isinstance(url, str):
        return url
    header, delimiter, _ = url.partition(",")
    return header + delimiter


def _without_media_payload(part: dict[str, Any]) -> dict[str, Any]:
    """A copy of an inline media part with only its encoded payload emptied, so every other key still counts."""
    kept = dict(part)
    if part.get("type") == "input_audio":
        audio = part.get("input_audio")
        if isinstance(audio, dict):
            kept["input_audio"] = {**audio, "data": None}
    elif part.get("type") == "image":
        kept["source"] = {**part["source"], "data": None}
    else:
        # Chat Completions nests the URL in an object; Responses gives it as a string.
        url = part.get("image_url")
        if isinstance(url, dict):
            kept["image_url"] = {**url, "url": _data_url_header(url.get("url"))}
        else:
            kept["image_url"] = _data_url_header(url)
    return kept


def _without_media_parts(parts: Any, *, kinds: tuple[str, ...], in_tool_result: bool = False) -> tuple[Any, int]:
    """``parts``, a content list, with each payload of a kind in ``kinds`` emptied, and how many were emptied.

    A ``tool_result`` part nests its own content list, searched once; that list
    is not searched for another ``tool_result``, so the walk's depth is fixed.
    """
    if not isinstance(parts, list):
        return parts, 0
    kept: list[Any] = []
    count = 0
    for part in parts:
        if isinstance(part, dict):
            if _inline_media_kind(part) in kinds:
                part = _without_media_payload(part)
                count += 1
            elif not in_tool_result and part.get("type") == "tool_result":
                inner, found = _without_media_parts(part.get("content"), kinds=kinds, in_tool_result=True)
                if found:
                    part = {**part, "content": inner}
                    count += found
        kept.append(part)
    return kept, count


def _without_item_media(item: Any, *, kinds: tuple[str, ...]) -> tuple[Any, int]:
    """One message or input item with the media in its content (or a Responses call output) emptied."""
    if not isinstance(item, dict):
        return item, 0
    count = 0
    keys = ("content", "output") if item.get("type") == "function_call_output" else ("content",)
    for key in keys:
        stripped, found = _without_media_parts(item.get(key), kinds=kinds)
        if found:
            item = {**item, key: stripped}
            count += found
    return item, count


def _without_transcript_media(value: Any, *, kinds: tuple[str, ...]) -> tuple[Any, int]:
    """``value``, a list of messages or input items, with each inline media payload emptied, and how many were.

    Only media in a content-block position is emptied (a message's ``content``, a
    ``tool_result``'s ``content``, a Responses ``function_call_output``'s ``output``).
    An image-shaped dict anywhere else, such as a ``tool_use`` input or a tool
    schema, is caller data that keeps its length. Only the payload goes: every
    other key still counts, since a caller controls each one, and a data URL's
    header is kept at its length (see :func:`_data_url_header`).
    """
    if not isinstance(value, list):
        return value, 0
    items: list[Any] = []
    count = 0
    for item in value:
        kept, found = _without_item_media(item, kinds=kinds)
        items.append(kept)
        count += found
    return items, count


def prompt_chars(value: Any) -> int:
    """The characters a budget estimate counts for ``value``, a request's messages or input items.

    Its serialized length, except that each inline image in a content-block position
    counts as :data:`_INLINE_MEDIA_CHARS` rather than its base64 length, as a
    tool-loop round does (see :func:`_request_chars`). Everything else counts at its
    length, an audio clip too: audio bills by its duration, which its encoded size
    follows, so a flat allowance would hold far less than it costs. A payload
    without an inline image counts exactly ``len(str(value))``.
    """
    stripped, images = _without_transcript_media(value, kinds=_ESTIMATE_MEDIA_KINDS)
    if not images:
        return len(str(value))
    return len(str(stripped)) + images * _INLINE_MEDIA_CHARS


async def _round_fits(
    gate: RoundGate | None,
    iteration: int,
    kwargs: dict[str, Any],
    output_tokens: int | None,
    transcript_key: str,
) -> bool:
    """Whether round ``iteration``, sent as ``kwargs``, fits the request's budgets; the first rides on its own hold."""
    return gate is None or iteration == 1 or await gate.admit(_request_chars(kwargs, transcript_key), output_tokens)


def _written(before: int, after: int) -> int | None:
    """What one round wrote, from the loop's output count before and after it.

    A round the loop continues from wrote at least its tool calls, so a count that
    did not move means the round reported no usage.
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
    """What one round sends: its tool arguments and its transcript."""
    kwargs = _round_kwargs(base, merged_tools, user_tools, pool, first=first, final=final, spent=spent)
    forced = final and _forces_caller_tool(kwargs.get("tool_choice"), user_tools, pool)
    kwargs[transcript_key] = _round_transcript(transcript, final=final, spent=spent, forced=forced)
    return kwargs


def _forces_caller_tool(choice: Any, user_tools: list[dict[str, Any]], pool: ToolBackend) -> bool:
    """Whether ``choice`` still owes the caller a call of one of its own function tools.

    ``required``, Messages' ``any``, an ``allowed_tools`` choice in ``required``
    mode that lists one of them, or one of them by name: the response must end
    in a call the caller can run, and a round that ran only the gateway's tools
    has not made one. A force on the gateway's own tools, or on a provider's
    built-in tool, is met by the round that ran it.
    """
    own = {
        name
        for tool in user_tools
        if tool.get("type") in (None, "function", "custom")
        and (name := _tool_name(tool)) is not None
        and not pool.owns_tool(name)
    }
    if not own:
        return False
    if choice == "required" or (isinstance(choice, dict) and choice.get("type") == "any"):
        return True
    if isinstance(choice, dict) and choice.get("type") == "allowed_tools":
        spec = _allowed_tools(choice)
        return spec.get("mode") == "required" and any(_tool_name(tool) in own for tool in spec.get("tools") or [])
    return _tool_name(choice) in own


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
    """The tool arguments for one round.

    A forced ``tool_choice`` applies to the first round only (see
    :func:`_released_tool_choice`), unless it is still owed to the caller (see
    :func:`_forces_caller_tool`). The last round the loop allows withholds the gateway's own tools, so the model
    answers from what its earlier rounds gathered rather than calling a tool whose
    result could never reach it. The caller's tools stay, since a call of one ends
    the loop anyway. Every provider the loop serves accepts a transcript holding
    calls of a tool the round no longer declares.

    A gateway tool in ``spent`` is used up (see :func:`_spent_tools`), so the round leaves it
    out too, since a call of it could only be refused. A ``tool_choice`` loses every
    tool the round withholds (see :func:`_without_withheld`).
    """
    if final:
        tools = user_tools
    else:
        gateway_tools = merged_tools[len(user_tools) :]
        tools = user_tools + [tool for tool in gateway_tools if _tool_name(tool) not in spent]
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
    """The transcript one round sends, ending with a note on the tools the round withholds.

    The last round's note is :data:`FINAL_ROUND_NOTE`, or :data:`FORCED_FINAL_ROUND_NOTE`
    when its choice still forces a call of the caller's tools; an earlier round that withholds
    ``spent`` tools names them (:func:`spent_tools_note`). A plain user message reads
    the same in all three formats. The note goes to the provider only, never into the
    transcript the loop keeps.
    """
    if final:
        return [*transcript, {"role": "user", "content": FORCED_FINAL_ROUND_NOTE if forced else FINAL_ROUND_NOTE}]
    if spent:
        return [*transcript, {"role": "user", "content": spent_tools_note(spent)}]
    return transcript


def _stream_scope(stream: AsyncIterator[Any]) -> AbstractAsyncContextManager[Any]:
    """Close ``stream`` on scope exit when it supports ``aclose``.

    The streaming loops stop consuming the upstream stream as soon as they see
    the format's terminal event; without an explicit close, the async
    generator (and any underlying connection) would be left to garbage
    collection. The scope also closes the upstream when the downstream
    consumer closes the tool-loop generator mid-stream.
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
    """Non-streaming tool loop, generic over the wire format.

    Each iteration calls the provider through the strategy, accumulates usage,
    and then walks the exit ladder:

    1. ``exit_before_split``: format-level terminal check that runs before any
       tool accounting (chat: no choices, or finish_reason is not
       ``tool_calls``; messages: stop_reason is not ``tool_use``; responses:
       ``incomplete_details`` is set). When it fires, nothing is executed even
       if the result carries gateway-owned calls. They are filtered out as in
       step 3.
    2. Foreign tools present: mixed batches execute the owned subset for its
       side effects and filter it from the returned result, so the caller only
       sees calls it can dispatch itself.
    3. Nothing owned, the round stopped in step 1, or it is the last round the
       loop allows: return the result as the final answer, without the owned
       calls, as the streaming loop does.
    4. Otherwise execute the owned calls, extend the transcript, and iterate.

    ``on_first_response`` is invoked once, right after the first upstream call
    returns successfully. Callers use it to lock in the chosen provider: once
    the model has produced any assistant output, the conversation state is
    provider-specific and subsequent failures must not silently swap
    providers.
    ``check_first_response`` runs before it and may raise to refuse that
    response as a provider failure, which leaves the attempt free to fall over.

    A tool ``use_budget`` reports used up (its ``max_uses``, or the request's shared
    ``web_search_max_calls``) is left out of later rounds, and once every gateway tool
    is, with none of the caller's, the next round is the last one.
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
                # The model stopped before finishing these calls (a token limit, say), or
                # called a tool on the last round the loop allows, so the gateway does not
                # run them, and the caller never declared the tools.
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
    """Streaming tool loop, generic over the wire format.

    Every upstream event flows through ``strategy.observe``, which does the
    format's bookkeeping and returns both what to do with the event and the
    event to forward. The returned event may differ from the upstream one:
    a format that stitches several provider messages into one client-visible
    response has to renumber the indices it forwards, and it must swallow the
    gateway's own tool calls entirely, since the client can never receive a
    result for a tool the gateway ran itself.

    ``acc`` is passed to ``observe`` because that stitching is cross-iteration
    state (has the envelope been opened, which index comes next), while ``state``
    is per-iteration. After each upstream stream ends,
    ``strategy.stream_exiting`` decides between exiting (the deferred terminal
    events are forwarded, with cumulative usage folded in where the format
    supports it) and continuing (the terminal events are dropped, their usage
    accumulated, the owned calls executed, and the next round dispatched).
    Execution hooks are async iterators so a format can yield truthful server-tool
    start and completion events around the awaited call without transferring
    execution ownership to the client.

    The upstream stream is closed when the loop stops consuming it early;
    see :func:`_stream_scope`.

    ``on_first_response`` is invoked once the first upstream stream has ended, as
    :func:`run_tool_loop` invokes it: a round can run the gateway's tools without
    forwarding anything, so this, not the first forwarded event, is the lock-in.

    ``use_budget`` shapes each round as in :func:`run_tool_loop`. ``rounds``
    keeps the rounds answered so far, for a request abandoned before the loop ends.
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
    # The last round the loop continued past, and the usage of the rounds before it.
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
            # A mixed batch (the gateway's own tools plus the caller's) exits here so
            # the caller can dispatch its own, but the gateway's calls were hidden
            # from the stream and would otherwise never run: the model asked for a
            # search and would get silence. Executing them for their side effects is
            # what the non-streaming loop already does before returning a mixed
            # result (see ``run_tool_loop``), so the two agree.
            exiting = (state, copy.deepcopy(acc))
            async for activity in _carrying_answered(strategy.finalize_exit(state, pool, acc), strategy, exiting):
                yield activity
            for terminal in strategy.terminal_events(state, acc):
                yield terminal
            return
        if final:
            # The model called the gateway's tools on the last round the loop allows,
            # which withholds them (a provider that must declare the tools a
            # conversation already called, such as Bedrock, offers them anyway). Their
            # calls were hidden from the stream, so the round ends as the answer.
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
        # A format with a native vocabulary for server-side tool calls announces
        # the calls the gateway just ran, in place of the raw tool-call events that
        # were swallowed. Formats without one return nothing.
        for synthetic in strategy.synthetic_events(state, acc):
            yield synthetic

    raise MaxToolIterationsExceeded(f"Exceeded max_tool_iterations={max_iterations}")
