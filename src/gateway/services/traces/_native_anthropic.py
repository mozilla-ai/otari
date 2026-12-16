"""Normalize explicit Anthropic web search and fetch evidence, from Messages or any-llm's Chat Completions shapes."""

from collections.abc import Sequence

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


class _AnthropicAccumulator:
    def __init__(self, limits: NativeToolLimits) -> None:
        self.state = NativeToolState("anthropic", limits)
        self._highest_index = -1

    def block(self, block: object, *, new: bool = True) -> None:
        kind = field(block, "type")
        if kind == "server_tool_use" and field(block, "name") == "web_search":
            identity = self.state.invoke(field(block, "id"), new=new)
            # The same shape as an OpenAI search, so a provider-run search's input reads alike for both.
            query = {"type": "search", "query": field(field(block, "input"), "query")}
            self.state.arguments(identity, query, ("type", "query"))
        elif kind == "web_search_tool_result":
            identity = field(block, "tool_use_id")
            result = field(block, "content")
            if isinstance(result, list) and all(field(hit, "type") == "web_search_result" for hit in result):
                self.state.conclude(identity, "ok")
                self.state.output(identity, result, ("title", "url", "page_age"))
            elif field(result, "type") == "web_search_tool_result_error":
                self.state.conclude(identity, "error", field(result, "error_code"))
        elif kind == "server_tool_use" and field(block, "name") == "web_fetch":
            identity = self.state.invoke(field(block, "id"), "web_fetch", new=new)
            self.state.arguments(
                identity, {"type": "fetch", "url": field(field(block, "input"), "url")}, ("type", "url")
            )
        elif kind == "web_fetch_tool_result":
            identity = field(block, "tool_use_id")
            result = field(block, "content")
            if field(result, "type") == "web_fetch_result":
                self.state.conclude(identity, "ok")
                # The fetched document's body is never kept, only where it came from.
                page = {
                    "url": field(result, "url"),
                    "title": field(field(result, "content"), "title"),
                    "retrieved_at": field(result, "retrieved_at"),
                }
                self.state.output(identity, [page], ("url", "title", "retrieved_at"))
            elif field(result, "type") == "web_fetch_tool_result_error":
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
        if field(block, "type") == "server_tool_use" and field(block, "name") in ("web_search", "web_fetch"):
            self._highest_index = max(self._highest_index, index)
        self.block(block, new=new)

    def finalize(self) -> Sequence[NativeToolObservation]:
        return self.state.finalize()


class AnthropicNativeTools:
    """Read explicit server search and fetch invocations and their structured results."""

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
