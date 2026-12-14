"""Finalized native observations have bounded, last-priority admission."""

import uuid
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from gateway.services.tools._native import SERVER_TOOL_USE_ID_PREFIX
from gateway.services.tools._web_search_responses import WEB_SEARCH_CALL_ID_PREFIX
from gateway.services.traces import AnsweredCall, LlmCall, NativeToolObservation, RequestTrace, TurnFacts, read_turn
from gateway.services.traces._collector import call_id_digest
from gateway.types.traces import SpanRecord

T0 = datetime(2026, 12, 10, tzinfo=UTC)
WORKSPACE = uuid.uuid4()


def trace(*, capacity: int = 20, generation: int | None = None, output: bool = False) -> RequestTrace:
    return RequestTrace(
        "req",
        WORKSPACE,
        None,
        None,
        "/v1/messages",
        T0,
        capacity,
        content_generation=generation,
        keep_tool_output=output,
    )


def observation(**changes: object) -> NativeToolObservation:
    return replace(NativeToolObservation("search-0", "anthropic", "web_search", 0), **changes)  # type: ignore[arg-type]


def model(collector: RequestTrace, attempt: str = "attempt") -> None:
    collector.record_llm_call(
        LlmCall(attempt, T0, 0, "success", 200, "model", "named-instance", 10, 5, Decimal("0.01"))
    )


def finish(collector: RequestTrace) -> tuple[SpanRecord, ...]:
    return collector.finish(status_code=200, completed=True).spans


def test_mapping_and_attempt_scoped_identity() -> None:
    collector = trace()
    model(collector)
    collector.record_native_tool(
        attempt_id="attempt", observation=observation(outcome="error", error_code="unavailable", loop_round=2)
    )
    native = finish(collector)[-1]
    assert (native.kind, native.origin, native.operation, native.name) == (
        "tool",
        "gateway",
        "execute_tool",
        "execute_tool",
    )
    assert (native.parent_span_id, native.provider, native.tool_type, native.tool_name) == (
        "attempt",
        "anthropic",
        "provider",
        "web_search",
    )
    assert native.tool_call_id == call_id_digest(WORKSPACE, "search-0")
    assert native.error_class == "unavailable"
    assert native.attributes == {
        "otari.tool.executor": "provider",
        "otari.tool.timing_source": "unavailable",
        "otari.tool.ordinal": 0,
        "otari.tool_loop.round": 2,
    }
    assert all(
        value is None for value in (native.start_time, native.end_time, native.duration_ms, native.cost_snapshot)
    )
    assert not collector._native_pending
    ids = []
    for attempt, workspace in [("attempt", WORKSPACE), ("other", WORKSPACE), ("attempt", uuid.uuid4())]:
        other = trace()
        other.workspace_id = workspace
        model(other, attempt)
        other.record_native_tool(attempt_id=attempt, observation=observation())
        ids.append(finish(other)[-1].span_id)
    assert native.span_id == ids[0]
    assert len(set(ids)) == 3
    assert all(len(value) <= 64 for value in ids)


@pytest.mark.parametrize("code", [None, "error prose with a secret", "a" * 129, "alice@example.com"])
def test_unsafe_error_code_falls_back_to_tool_error(code: str | None) -> None:
    collector = trace()
    model(collector)
    collector.record_native_tool(attempt_id="attempt", observation=observation(outcome="error", error_code=code))
    assert finish(collector)[-1].error_class == "tool_error"
    assert collector.dropped == 0


@pytest.mark.parametrize("prefix", [SERVER_TOOL_USE_ID_PREFIX, WEB_SEARCH_CALL_ID_PREFIX])
def test_gateway_ids_are_excluded(prefix: str) -> None:
    collector = trace()
    collector.record_native_tool(attempt_id="attempt", observation=observation(identity=prefix + "search"))
    assert len(finish(collector)) == 1
    assert collector.dropped == 0


@pytest.mark.parametrize(
    ("generation", "output", "keys"),
    [(None, False, set()), (1, False, {"tool.input"}), (1, True, {"tool.input", "tool.output"})],
)
def test_retention_and_clipping(generation: int | None, output: bool, keys: set[str]) -> None:
    collector = trace(generation=generation, output=output)
    model(collector)
    collector.record_native_tool(attempt_id="attempt", observation=observation(input="q" * 5000, output="r" * 5000))
    content = finish(collector)[-1].content
    assert set(content) == keys
    assert all(len(value) == 4000 for value in content.values())


def test_model_append_order_wins_over_observation_arrival_and_routing_position() -> None:
    collector = trace()
    for attempt, ordinal in [("later", 0), ("first", 1), ("first", 0)]:
        collector.record_native_tool(
            attempt_id=attempt,
            observation=observation(identity=f"search-{ordinal}", ordinal=ordinal, loop_round=ordinal),
        )
    model(collector, "first")
    model(collector, "later")
    native = [span for span in finish(collector) if span.tool_type == "provider"]
    assert [(span.parent_span_id, span.attributes["otari.tool.ordinal"]) for span in native] == [
        ("first", 0),
        ("first", 1),
        ("later", 0),
    ]


def test_pending_saturation_preserves_model_append_priority() -> None:
    collector = trace(capacity=3)
    for ordinal in range(3):
        collector.record_native_tool(
            attempt_id="later", observation=observation(identity=f"later-{ordinal}", ordinal=ordinal)
        )
    collector.record_native_tool(attempt_id="first", observation=observation(identity="first-0"))
    model(collector, "first")
    model(collector, "later")
    native = [span for span in finish(collector) if span.tool_type == "provider"]
    assert [span.parent_span_id for span in native] == ["first"]
    assert collector.dropped == 3


def test_pending_saturation_keeps_lowest_ordinal_within_attempt() -> None:
    collector = trace(capacity=3)
    for ordinal in [4, 3, 2, 1, 0]:
        collector.record_native_tool(
            attempt_id="attempt", observation=observation(identity=f"search-{ordinal}", ordinal=ordinal)
        )
    assert len(collector._native_pending) == 3
    model(collector)
    native = [span for span in finish(collector) if span.tool_type == "provider"]
    assert [span.attributes["otari.tool.ordinal"] for span in native] == [0, 1]
    assert collector.dropped == 3


@pytest.mark.parametrize("capacity", [0, 1, 2, 3])
def test_native_admission_never_displaces_ordinary_spans(capacity: int) -> None:
    collector = trace(capacity=capacity)
    collector.record_native_tool(attempt_id="attempt", observation=observation())
    model(collector)
    collector.record_mcp_connect(server="server", tool_count=1, started=T0, ok=True)
    spans = finish(collector)
    assert len(spans) == 1 + min(capacity, 3)
    assert spans[0].kind == "step"
    assert [span.kind for span in spans[1:3]] == ["llm", "mcp_connect"][:capacity]
    assert collector.dropped == 3 - min(capacity, 3)


def test_repeated_retained_observations_and_first_received_saturation() -> None:
    collector = trace(capacity=3, generation=1)
    for _ in range(1000):
        collector.record_native_tool(attempt_id="attempt", observation=observation(input="private"))
    assert len(collector._native_pending) == 1
    for ordinal in range(1, 1000):
        collector.record_native_tool(
            attempt_id="attempt", observation=observation(identity=f"search-{ordinal}", ordinal=ordinal)
        )
    assert len(collector._native_pending) == 3
    model(collector)
    native = [span for span in finish(collector) if span.tool_type == "provider"]
    assert [span.attributes["otari.tool.ordinal"] for span in native] == [0, 1]
    assert collector.dropped == 998


def test_client_tools_take_priority() -> None:
    collector = trace(capacity=2)
    collector.turn = TurnFacts(False, (AnsweredCall("client-call", "Bash", False),))
    model(collector)
    collector.record_native_tool(attempt_id="attempt", observation=observation())
    spans = finish(collector)
    assert [span.tool_type for span in spans if span.kind == "tool"] == ["client"]
    assert collector.dropped == 1


def test_echoed_native_evidence_is_not_a_client_tool() -> None:
    facts = read_turn(
        "messages",
        [
            {
                "role": "assistant",
                "content": [
                    {"type": "server_tool_use", "id": "search", "name": "web_search", "input": {"query": "fixture"}}
                ],
            },
            {"role": "user", "content": [{"type": "web_search_tool_result", "tool_use_id": "search", "content": []}]},
        ],
    )
    assert not facts.answered
    facts = read_turn("responses", [{"type": "web_search_call", "id": "search", "status": "completed"}])
    assert not facts.answered


def test_missing_parent_drops_once_at_finish() -> None:
    collector = trace()
    collector.record_native_tool(attempt_id="missing", observation=observation())
    assert len(finish(collector)) == 1
    assert collector.dropped == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"ordinal": True},
        {"ordinal": -1},
        {"loop_round": True},
        {"loop_round": -1},
        {"outcome": "blocked"},
        {"tool_name": "private query"},
        {"provider": "private provider prose"},
    ],
)
def test_invalid_normalized_fields_are_dropped(changes: dict[str, object]) -> None:
    collector = trace()
    collector.record_native_tool(attempt_id="attempt", observation=observation(**changes))
    assert len(finish(collector)) == 1
    assert collector.dropped == 1


@pytest.mark.parametrize("identity", [None, "", " \n", "a" * 513])
def test_unusable_identity_is_dropped(identity: str | None) -> None:
    collector = trace()
    collector.record_native_tool(attempt_id="attempt", observation=observation(identity=identity))
    assert len(finish(collector)) == 1
    assert collector.dropped == 1


@pytest.mark.parametrize(("generation", "output"), [(None, True), (1, False), (1, True)])
def test_extractor_limits_match_what_staging_enforces(generation: int | None, output: bool) -> None:
    collector = trace(capacity=2, generation=generation, output=output)
    limits = collector.native_tool_limits()
    assert (limits.max_observations, limits.keep_input, limits.keep_output) == (
        2,
        generation is not None,
        generation is not None and output,
    )
    for ordinal in range(limits.max_observations + 1):
        collector.record_native_tool(
            attempt_id="attempt", observation=observation(identity=f"search-{ordinal}", ordinal=ordinal)
        )
    assert len(collector._native_pending) == limits.max_observations
