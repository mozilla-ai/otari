"""Normalize explicit Anthropic server-tool evidence, from Messages or any-llm's Chat Completions shapes."""

from collections.abc import Callable, Sequence

from gateway.services.traces._native_tool_state import NativeToolState, field
from gateway.services.traces._native_tool_types import NativeToolLimits, NativeToolObservation


def _chat_server_blocks(choices: list[object], key: str) -> list[object]:
    """The raw server-tool blocks any-llm keeps beside a Chat Completions message or delta."""
    blocks: list[object] = []
    for choice in choices:
        extra = field(field(choice, key), "extra_content")
        kept = field(field(extra, "anthropic"), "content_blocks")
        if isinstance(kept, list):
            blocks.extend(kept)
    return blocks


def _search_hits(result: object) -> list[object] | None:
    if isinstance(result, list) and all(field(hit, "type") == "web_search_result" for hit in result):
        return result
    return None


def _fetched_page(result: object) -> list[object] | None:
    if field(result, "type") != "web_fetch_result":
        return None
    # The fetched document's body is never kept, only where it came from.
    return [
        {
            "url": field(result, "url"),
            "title": field(field(result, "content"), "title"),
            "retrieved_at": field(result, "retrieved_at"),
        }
    ]


# Each server tool's action and input keys, named as OpenAI's so a provider-run call's input reads alike for both.
_INPUTS = {
    "web_search": ("search", ("query",)),
    "web_fetch": ("fetch", ("url",)),
    "code_execution": ("python", ("code",)),
    "bash_code_execution": ("bash", ("command",)),
    "text_editor_code_execution": ("text_editor", ("command", "path", "old_str", "new_str", "file_text")),
}


def _is_server_tool(name: object) -> bool:
    return isinstance(name, str) and name in _INPUTS


# Each result block's successful records and the public fields kept from them; its error is ``<type>_error``.
_RESULTS: dict[str, tuple[Callable[[object], list[object] | None], tuple[str, ...]]] = {
    "web_search_tool_result": (_search_hits, ("title", "url", "page_age")),
    "web_fetch_tool_result": (_fetched_page, ("url", "title", "retrieved_at")),
}

# Each result block kept as one record: its successful content types and fields, the last cut first to fit.
_RECORDS: dict[str, tuple[frozenset[str], tuple[str, ...]]] = {
    # An encrypted result's stdout is ``encrypted_stdout``, which is never kept.
    "code_execution_tool_result": (
        frozenset({"code_execution_result", "encrypted_code_execution_result"}),
        ("return_code", "stderr", "stdout"),
    ),
    "bash_code_execution_tool_result": (frozenset({"bash_code_execution_result"}), ("return_code", "stderr", "stdout")),
    "text_editor_code_execution_tool_result": (
        frozenset(
            {
                "text_editor_code_execution_create_result",
                "text_editor_code_execution_str_replace_result",
                "text_editor_code_execution_view_result",
            }
        ),
        (
            "is_file_update",
            "old_start",
            "old_lines",
            "new_start",
            "new_lines",
            "file_type",
            "num_lines",
            "start_line",
            "total_lines",
            "lines",
            "content",
        ),
    ),
}


class _AnthropicAccumulator:
    def __init__(self, limits: NativeToolLimits) -> None:
        self.state = NativeToolState("anthropic", limits)
        self._highest_index = -1

    def block(self, block: object, *, new: bool = True) -> None:
        kind = field(block, "type")
        name = field(block, "name")
        if kind == "server_tool_use" and _is_server_tool(name):
            action, keys = _INPUTS[name]
            identity = self.state.invoke(field(block, "id"), name, new=new)
            arguments = {key: field(field(block, "input"), key) for key in keys}
            self.state.arguments(identity, {"type": action, **arguments}, ("type", *keys))
        elif isinstance(kind, str) and kind in _RESULTS:
            identity = field(block, "tool_use_id")
            result = field(block, "content")
            read, fields = _RESULTS[kind]
            if (records := read(result)) is not None:
                self.state.conclude(identity, "ok")
                self.state.output(identity, records, fields)
            elif field(result, "type") == f"{kind}_error":
                self.state.conclude(identity, "error", field(result, "error_code"))
        elif isinstance(kind, str) and kind in _RECORDS:
            identity = field(block, "tool_use_id")
            result = field(block, "content")
            succeeded, fields = _RECORDS[kind]
            if field(result, "type") in succeeded:
                self.state.conclude(identity, "ok")
                self.state.record(identity, result, fields)
            elif field(result, "type") == f"{kind}_error":
                self.state.conclude(identity, "error", field(result, "error_code"))

    def feed(self, event: object) -> None:
        choices = field(event, "choices")
        if isinstance(choices, list):
            # any-llm sends each finished server block once, whole, on a Chat Completions chunk.
            for block in _chat_server_blocks(choices, "delta"):
                self.block(block)
            return
        # Parsed stop blocks carry complete arguments; partial JSON is not retained.
        if field(event, "type") not in ("content_block_start", "content_block_stop"):
            return
        index = field(event, "index")
        if type(index) is not int or index < 0:
            return
        block = field(event, "content_block")
        # Messages block indices increase; start and parsed stop share an index.
        new = index > self._highest_index
        if field(block, "type") == "server_tool_use" and _is_server_tool(field(block, "name")):
            self._highest_index = max(self._highest_index, index)
        self.block(block, new=new)

    def finalize(self) -> Sequence[NativeToolObservation]:
        return self.state.finalize()


class AnthropicNativeTools:
    """Read explicit server search, fetch, and code-execution invocations and their structured results."""

    provider = "anthropic"

    def __init__(self, limits: NativeToolLimits) -> None:
        self.limits = limits

    def extract(self, response: object) -> Sequence[NativeToolObservation]:
        choices = field(response, "choices")
        content = _chat_server_blocks(choices, "message") if isinstance(choices, list) else field(response, "content")
        if not isinstance(content, list):
            return ()
        accumulator = _AnthropicAccumulator(self.limits)
        for block in content:
            accumulator.block(block)
        return accumulator.finalize()

    def accumulator(self) -> _AnthropicAccumulator:
        return _AnthropicAccumulator(self.limits)
