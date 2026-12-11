"""Provider-neutral contracts for evidence-backed native tool observations."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from gateway.types.traces import SpanRecord


def is_native_tool(span: SpanRecord) -> bool:
    """Whether a span is a provider-native observation, outside measured time."""
    return span.kind == "tool" and span.attributes.get("otari.tool.executor") == "provider"


@dataclass(frozen=True)
class NativeToolObservation:
    """One finalized invocation, with content only where capture permits it."""

    identity: str
    provider: str
    tool_name: str
    ordinal: int
    outcome: Literal["ok", "error", "unknown"] = "unknown"
    error_code: str | None = None
    input: str | None = None
    output: str | None = None
    loop_round: int | None = None


class NativeToolAccumulator(Protocol):
    """Attempt-local normalization of parsed events, never an inference consumer."""

    def feed(self, event: object) -> None: ...

    def finalize(self) -> Sequence[NativeToolObservation]: ...


class NativeToolExtractor(Protocol):
    """Normalize identified invocations without settlement or pricing data."""

    provider: str

    def extract(self, response: object) -> Sequence[NativeToolObservation]: ...

    def accumulator(self) -> NativeToolAccumulator: ...


@dataclass(frozen=True)
class NativeToolLimits:
    """Capture-time retention and invocation capacity, shared with factories."""

    max_observations: int
    keep_input: bool = False
    keep_output: bool = False


_FACTORIES: Mapping[str, Callable[[NativeToolLimits], NativeToolExtractor]] = {}


class NativeToolExtractors:
    """Select fresh extractors by executing provider, without discovery."""

    @staticmethod
    def for_provider(provider: str, *, limits: NativeToolLimits) -> NativeToolExtractor | None:
        factory = _FACTORIES.get(provider)
        return factory(limits) if factory is not None else None
