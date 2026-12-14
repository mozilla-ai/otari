"""The native-tool facade stays inert until a provider is registered."""

from collections.abc import Sequence
from dataclasses import fields

import pytest

from gateway.services.traces import (
    NativeToolAccumulator,
    NativeToolExtractor,
    NativeToolExtractors,
    NativeToolLimits,
    NativeToolObservation,
    _native_tools,
)
from gateway.types.traces import SPAN_ATTRIBUTES, InvalidSpanError, SpanRecord


def test_empty_registry_is_inert(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_native_tools, "_FACTORIES", {})
    assert not _native_tools._FACTORIES
    for provider in ("anthropic", "openai", "unknown"):
        assert NativeToolExtractors.for_provider(provider, limits=NativeToolLimits(10)) is None


class _Accumulator:
    def feed(self, event: object) -> None:
        pass

    def finalize(self) -> Sequence[NativeToolObservation]:
        return ()


class _Extractor:
    provider = "stub"

    def __init__(self, limits: NativeToolLimits) -> None:
        self.limits = limits

    def extract(self, response: object) -> Sequence[NativeToolObservation]:
        return ()

    def accumulator(self) -> NativeToolAccumulator:
        return _Accumulator()


def test_factory_receives_capture_policy_and_builds_fresh_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_native_tools, "_FACTORIES", {"stub": _Extractor})
    limits = NativeToolLimits(3, keep_input=True)
    first: NativeToolExtractor | None = NativeToolExtractors.for_provider("stub", limits=limits)
    second = NativeToolExtractors.for_provider("stub", limits=limits)
    assert isinstance(first, _Extractor)
    assert first.limits is limits
    assert first is not second
    assert first.accumulator() is not first.accumulator()
    assert first.extract(object()) == ()
    accumulator = first.accumulator()
    accumulator.feed(object())
    assert accumulator.finalize() == ()


def test_observations_do_not_carry_billing_or_settlement() -> None:
    assert {field.name for field in fields(NativeToolObservation)} == {
        "identity",
        "provider",
        "tool_name",
        "ordinal",
        "outcome",
        "error_code",
        "input",
        "output",
        "loop_round",
    }


def test_native_attribute_contract() -> None:
    expected = {"otari.tool.executor": str, "otari.tool.timing_source": str, "otari.tool.ordinal": int}
    assert {key: SPAN_ATTRIBUTES[key] for key in expected} == expected
    span = SpanRecord(
        span_id="native-1",
        kind="tool",
        origin="gateway",
        name="execute_tool",
        outcome="unknown",
        attributes={
            "otari.tool.executor": "provider",
            "otari.tool.timing_source": "unavailable",
            "otari.tool.ordinal": 0,
        },
    )
    assert all(value is None for value in (span.start_time, span.end_time, span.duration_ms))


@pytest.mark.parametrize("ordinal", [True, "0", 0.0])
def test_ordinal_requires_an_exact_integer(ordinal: object) -> None:
    with pytest.raises(InvalidSpanError, match="must be a int"):
        SpanRecord(
            span_id="native-1",
            kind="tool",
            origin="gateway",
            name="execute_tool",
            outcome="unknown",
            attributes={"otari.tool.ordinal": ordinal},  # type: ignore[dict-item]
        )
