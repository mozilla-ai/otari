"""Normalization contracts shared by native capture and provider extractors."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol


def is_gateway_minted(identity: object) -> bool:
    return isinstance(identity, str) and identity.startswith(("otari_srvtoolu_", "otari_ws_", "otari_ci_"))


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
    remaining: Callable[[], int] | None = None
    on_drop: Callable[[int], None] | None = None
    known: Callable[[str], bool] | None = None

    @property
    def capacity(self) -> int:
        return max(
            0, min(self.max_observations, self.remaining() if self.remaining is not None else self.max_observations)
        )
