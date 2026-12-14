"""Normalize identified OpenAI Responses web-search calls."""

from collections.abc import Sequence

from gateway.services.traces._native_tool_state import NativeToolState, field
from gateway.services.traces._native_tool_types import NativeToolLimits, NativeToolObservation


class _OpenAIAccumulator:
    def __init__(self, limits: NativeToolLimits) -> None:
        self.state = NativeToolState("openai", limits)
        self._highest_index = -1

    def _new(self, index: object) -> bool | None:
        if type(index) is not int or index < 0:
            return None
        # Ordered output-item indices are reused by done and final-response events.
        new = index > self._highest_index
        self._highest_index = max(self._highest_index, index)
        return new

    def item(self, item: object, *, new: bool = True) -> None:
        if field(item, "type") != "web_search_call":
            return
        identity = self.state.invoke(field(item, "id"), new=new)
        status = field(item, "status")
        if status == "completed":
            self.state.conclude(identity, "ok")
        elif status == "failed":
            self.state.conclude(identity, "error", field(field(item, "error"), "code"))
        action = field(item, "action")
        kind = field(action, "type")
        if kind == "search":
            self.state.arguments(identity, action, ("type", "query", "queries"))
            sources = field(action, "sources")
            if isinstance(sources, list):
                self.state.output(identity, sources, ("title", "url"))
        elif kind == "open_page":
            self.state.arguments(identity, action, ("type", "url"))

    def feed(self, event: object) -> None:
        kind = field(event, "type")
        if kind in ("response.output_item.added", "response.output_item.done"):
            item = field(event, "item")
            if field(item, "type") == "web_search_call":
                new = self._new(field(event, "output_index"))
                if new is not None:
                    self.item(item, new=new)
        elif kind in (
            "response.web_search_call.in_progress",
            "response.web_search_call.searching",
            "response.web_search_call.completed",
        ):
            new = self._new(field(event, "output_index"))
            if new is not None:
                identity = self.state.invoke(field(event, "item_id"), new=new)
                if kind == "response.web_search_call.completed":
                    self.state.conclude(identity, "ok")
        elif kind in ("response.completed", "response.incomplete", "response.failed"):
            output = field(field(event, "response"), "output")
            if isinstance(output, list):
                for index, item in enumerate(output):
                    if field(item, "type") == "web_search_call":
                        self.item(item, new=bool(self._new(index)))

    def finalize(self) -> Sequence[NativeToolObservation]:
        return self.state.finalize()


class OpenAINativeTools:
    """Read explicit web-search items without interpreting prose or citations."""

    provider = "openai"

    def __init__(self, limits: NativeToolLimits) -> None:
        self.limits = limits

    def extract(self, response: object) -> Sequence[NativeToolObservation]:
        output = field(response, "output")
        if not isinstance(output, list):
            return ()
        accumulator = _OpenAIAccumulator(self.limits)
        for item in output:
            accumulator.item(item)
        return accumulator.finalize()

    def accumulator(self) -> _OpenAIAccumulator:
        return _OpenAIAccumulator(self.limits)
