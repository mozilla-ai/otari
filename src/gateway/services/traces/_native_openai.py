"""Normalize identified OpenAI Responses web-search and code-interpreter calls."""

from collections.abc import Sequence

from gateway.services.traces._native_tool_state import NativeToolState, field
from gateway.services.traces._native_tool_types import NativeToolLimits, NativeToolObservation

_ITEMS = frozenset({"web_search_call", "code_interpreter_call"})
_PROGRESS = {
    f"response.{item}.{phase}": name
    for item, name, phases in (
        ("web_search_call", "web_search", ("in_progress", "searching", "completed")),
        ("code_interpreter_call", "code_interpreter", ("in_progress", "interpreting", "completed")),
    )
    for phase in phases
}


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
        kind = field(item, "type")
        if kind == "web_search_call":
            self._search(item, new=new)
        elif kind == "code_interpreter_call":
            self._code(item, new=new)

    def _code(self, item: object, *, new: bool) -> None:
        identity = self.state.invoke(field(item, "id"), "code_interpreter", new=new)
        status = field(item, "status")
        if status == "completed":
            self.state.conclude(identity, "ok")
        elif status == "failed":
            self.state.conclude(identity, "error")
        self._code_input(identity, field(item, "code"))
        outputs = field(item, "outputs")
        if isinstance(outputs, list):
            logs = [field(output, "logs") for output in outputs if field(output, "type") == "logs"]
            images = [field(output, "url") for output in outputs if field(output, "type") == "image"]
            self.state.record(identity, {"images": images, "logs": logs}, ("images", "logs"))

    def _code_input(self, identity: str | None, code: object) -> None:
        # The added item carries an empty placeholder until the code is streamed.
        if isinstance(code, str) and code:
            self.state.arguments(identity, {"type": "python", "code": code}, ("type", "code"))

    def _search(self, item: object, *, new: bool) -> None:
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
            if field(item, "type") in _ITEMS:
                new = self._new(field(event, "output_index"))
                if new is not None:
                    self.item(item, new=new)
        elif isinstance(kind, str) and kind in _PROGRESS:
            new = self._new(field(event, "output_index"))
            if new is not None:
                identity = self.state.invoke(field(event, "item_id"), _PROGRESS[kind], new=new)
                if kind.endswith(".completed"):
                    self.state.conclude(identity, "ok")
        elif kind == "response.code_interpreter_call_code.done":
            new = self._new(field(event, "output_index"))
            if new is not None:
                self._code_input(
                    self.state.invoke(field(event, "item_id"), "code_interpreter", new=new), field(event, "code")
                )
        elif kind in ("response.completed", "response.incomplete", "response.failed"):
            output = field(field(event, "response"), "output")
            if isinstance(output, list):
                for index, item in enumerate(output):
                    if field(item, "type") in _ITEMS:
                        self.item(item, new=bool(self._new(index)))

    def finalize(self) -> Sequence[NativeToolObservation]:
        return self.state.finalize()


class OpenAINativeTools:
    """Read explicit web-search and code-interpreter items without interpreting prose or citations."""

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
