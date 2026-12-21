"""How a read derives a turn's totals from its spans."""

import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from gateway.services.traces._reading import (
    _attach_gates,
    _fill_client_tool_starts,
    _gate_summaries,
    _nearest_tool,
    _price_requests,
    _settle_tools,
    _turns,
    counted_errors,
    trace_view,
)
from gateway.types.traces import SpanRecord, TraceDetail, TraceSummary
from native_tool_storage_cases import native

_T0 = datetime(2026, 10, 7, 12, tzinfo=UTC)


def _span(span_id: str, kind: str, parent: str | None = None, **fields: object) -> SpanRecord:
    return SpanRecord(
        span_id=span_id,
        kind=kind,
        origin="gateway",
        name="x",
        outcome="ok",
        parent_span_id=parent,
        start_time=_T0,
        end_time=_T0 + timedelta(seconds=1),
        **fields,  # type: ignore[arg-type]
    )


def test_native_tools_never_gate_match_or_receive_approximate_timing() -> None:
    tool = replace(native(), tool_call_id="shared")
    step = _span("step", "step")
    gate = replace(_span("gate", "guardrail"), origin="otlp", tool_call_id="shared")
    assert _nearest_tool([tool], gate) is None
    assert _attach_gates([tool, gate], [step])[-1].parent_span_id == "step"
    timed_tool = replace(_span("timed", "tool"), tool_call_id="shared")
    assert _nearest_tool([tool, timed_tool], gate) == "timed"
    filled, approximate = _fill_client_tool_starts([tool], [step])
    assert filled == [tool]
    assert not approximate


def test_native_ancestry_counts_tools_without_adopting_exported_descendants() -> None:
    spans = [
        _span("step", "step", opens_turn=True),
        _span("model", "llm", "step"),
        _span("nested", "other", "model"),
        native(parent="nested"),
        _span("exported", "tool", "nested"),
        _span("cycle-a", "other", "cycle-b"),
        _span("cycle-b", "other", "cycle-a"),
        native("cycle", parent="cycle-a"),
        native("orphan", parent="missing"),
    ]
    [turn] = _turns(spans, now=_T0 + timedelta(hours=1), last_activity=_T0)
    assert (turn.tool_calls, turn.errors, turn.state) == (1, 1, "completed")


def test_native_tools_follow_their_attempts_order_not_their_attempt_ids() -> None:
    first = replace(_span("zz-first", "llm", "step"), start_time=_T0, end_time=_T0 + timedelta(seconds=1))
    later = replace(
        _span("aa-later", "llm", "step"), start_time=_T0 + timedelta(seconds=5), end_time=_T0 + timedelta(seconds=6)
    )
    spans = (
        _span("step", "step", opens_turn=True),
        native("later-1", parent="aa-later", ordinal=1),
        native("later-0", parent="aa-later", ordinal=0),
        native("first-1", parent="zz-first", ordinal=1),
        native("first-0", parent="zz-first", ordinal=0),
        later,
        first,
    )
    summary = TraceSummary(
        uuid.uuid4(), "t", None, None, "none", None, None, None, None, _T0, _T0, 1, 7, 0, 0, 0, Decimal(0)
    )
    view = trace_view(TraceDetail(summary, spans, truncated=False), now=_T0)
    assert [span.span_id for span in view.spans if span.kind == "tool"] == ["first-0", "first-1", "later-0", "later-1"]


def test_each_round_of_a_tool_loop_is_an_llm_call_and_only_the_billed_span_is_counted_for_cost() -> None:
    spans = [
        _span("req-1", "step", opens_turn=True),
        _span(
            "llm-1",
            "llm",
            "req-1",
            input_tokens=30,
            output_tokens=6,
            cache_read_tokens=20,
            cost_snapshot=Decimal("0.03"),
        ),
        _span("round-1", "llm", "llm-1", attributes={"otari.tool_loop.round": 1}),
        _span("round-2", "llm", "llm-1", attributes={"otari.tool_loop.round": 2}),
        _span("round-3", "llm", "llm-1", attributes={"otari.tool_loop.round": 3}),
        _span("req-2", "step"),
        _span(
            "llm-2", "llm", "req-2", input_tokens=5, output_tokens=1, cache_read_tokens=4, cost_snapshot=Decimal("0.01")
        ),
    ]

    [turn] = _turns(spans, now=_T0 + timedelta(hours=1), last_activity=_T0)

    assert turn.llm_calls == 4
    assert (turn.input_tokens, turn.output_tokens, turn.cache_read_tokens, turn.cost) == (35, 7, 24, Decimal("0.04"))


def test_a_client_tool_starts_when_the_step_that_ended_last_before_it_ended() -> None:
    """A long step can start first and end last, so the asker is chosen by end, not start."""
    long_step = replace(_span("long", "step"), end_time=_T0 + timedelta(seconds=9))
    short_step = replace(
        _span("short", "step"), start_time=_T0 + timedelta(seconds=2), end_time=_T0 + timedelta(seconds=3)
    )
    tool = SpanRecord(
        span_id="call-1", kind="tool", origin="gateway", name="x", outcome="ok", end_time=_T0 + timedelta(seconds=10)
    )

    [filled, *_], approximate = _fill_client_tool_starts([tool], [long_step, short_step])

    assert (filled.parent_span_id, filled.start_time) == ("long", _T0 + timedelta(seconds=9))
    assert approximate == {"call-1"}


def test_each_client_tool_in_a_long_session_starts_after_the_step_that_asked_for_it() -> None:
    """A long session answers a tool every step; each must find its own asker, in any order."""
    steps = [
        replace(
            _span(f"req-{n}", "step"),
            start_time=_T0 + timedelta(seconds=10 * n),
            end_time=_T0 + timedelta(seconds=10 * n + 5),
        )
        for n in range(2_500)
    ]
    tools = [
        SpanRecord(
            span_id=f"call-{n}",
            kind="tool",
            origin="gateway",
            name="x",
            outcome="ok",
            end_time=_T0 + timedelta(seconds=10 * n + 7),
        )
        for n in range(2_500)
    ]

    filled, approximate = _fill_client_tool_starts(tools[::-1], steps[::-1])

    assert len(approximate) == 2_500
    assert all(span.parent_span_id == f"req-{span.span_id.removeprefix('call-')}" for span in filled)


def test_a_tool_a_guardrail_blocked_is_not_an_error() -> None:
    spans = [_span("turn-1", "step", opens_turn=True), replace(_span("tool-1", "tool", "turn-1"), outcome="blocked")]

    [turn] = _turns(spans, now=_T0 + timedelta(hours=1), last_activity=_T0)

    assert (turn.state, turn.errors, turn.tool_calls) == ("completed", 0, 1)


def test_a_refusal_stored_apart_from_its_tool_still_blocks_it() -> None:
    """An agent may export a tool's children in another batch than the tool."""
    tool = _span("tool-1", "tool")
    decision = _span(
        "ask-1",
        "other",
        "tool-1",
        attributes={"otari.tool.decision": "reject", "otari.tool.decision_source": "hook"},
    )

    [settled, _] = _settle_tools([tool, decision])

    assert settled.outcome == "blocked"
    assert settled.attributes["otari.tool.decision_source"] == "hook"


def test_a_failed_run_stored_apart_from_its_tool_still_marks_it_as_returning_an_error() -> None:
    tool = _span("tool-1", "tool")
    run = _span("run-1", "other", "tool-1", attributes={"otari.tool.succeeded": False})

    [settled, _] = _settle_tools([tool, run])

    assert (settled.outcome, settled.attributes["otari.tool.succeeded"]) == ("ok", False)


def _gate(span_id: str, at: datetime, **fields: object) -> SpanRecord:
    return SpanRecord(
        span_id=span_id,
        kind="guardrail",
        origin="otlp",
        name="gate:no-changelog",
        outcome="error",
        start_time=at,
        end_time=at,
        **fields,  # type: ignore[arg-type]
    )


def test_a_reported_gate_hangs_under_the_tool_call_it_checked() -> None:
    step = _span("turn-1", "step", opens_turn=True)
    tool = _span("tool-1", "tool", "turn-1", tool_call_id="toolu_01Y5eZnM7cScX5y8GyV7fT7q")
    gate = _gate("gate-1", _T0, tool_call_id="toolu_01Y5eZnM7cScX5y8GyV7fT7q")

    attached = _attach_gates([step, tool, gate], [step])

    assert attached[2].parent_span_id == "tool-1"


def test_a_gate_with_no_tool_call_hangs_under_the_step_it_ran_in() -> None:
    first = _span("turn-1", "step", opens_turn=True)
    second = replace(_span("turn-2", "step", opens_turn=True), start_time=_T0 + timedelta(minutes=1))
    stop_gate = _gate("gate-1", _T0 + timedelta(seconds=30))

    [*_, attached] = _attach_gates([first, second, stop_gate], [first, second])

    assert attached.parent_span_id == "turn-1"


def test_a_gate_the_agent_already_parented_is_left_where_it_is() -> None:
    step = _span("turn-1", "step", opens_turn=True)
    gate = _gate("gate-1", _T0, parent_span_id="elsewhere")

    [_, attached] = _attach_gates([step, gate], [step])

    assert attached.parent_span_id == "elsewhere"


def test_a_guardrail_doing_its_job_is_not_an_error() -> None:
    spans = [
        _span("turn-1", "step", opens_turn=True),
        replace(_span("tool-1", "tool", "turn-1"), outcome="blocked"),
        replace(_gate("gate-1", _T0), outcome="blocked", parent_span_id="turn-1"),
    ]

    [turn] = _turns(spans, now=_T0 + timedelta(hours=1), last_activity=_T0)

    assert (turn.state, turn.errors, turn.tool_calls) == ("completed", 0, 1)


def _checked(span_id: str, gate_id: str, outcome: str, *, blocked: bool = False, seconds: int = 0) -> SpanRecord:
    return _gate(
        span_id,
        _T0 + timedelta(seconds=seconds),
        attributes={"otari.gate.id": gate_id, "otari.gate.outcome": outcome, "otari.gate.blocked": blocked},
    )


def test_a_sessions_gates_are_counted_by_what_they_decided_the_ones_that_acted_first() -> None:
    spans = [
        _checked("a1", "python-needs-check", "pass", seconds=1),
        _checked("b1", "no-changelog", "pass", seconds=2),
        _checked("b2", "no-changelog", "fail", blocked=True, seconds=3),
        _checked("b3", "no-changelog", "fail", blocked=True, seconds=4),
        _checked("c1", "docs-updated", "fail", seconds=5),
        _checked("d1", "judge-review", "error", seconds=6),
        _span("turn-1", "step", opens_turn=True),
    ]

    gates = _gate_summaries(spans)

    assert [(g.gate_id, g.passed, g.blocked, g.flagged, g.undecided, g.span_id) for g in gates] == [
        ("no-changelog", 1, 2, 0, 0, "b2"),
        ("docs-updated", 0, 0, 1, 0, "c1"),
        ("judge-review", 0, 0, 0, 1, "d1"),
        ("python-needs-check", 1, 0, 0, 0, "a1"),
    ]


def test_a_required_gate_that_could_not_decide_is_counted_as_holding_the_agent() -> None:
    spans = [
        _checked("j1", "judge-review", "error", blocked=True, seconds=1),
        _checked("j2", "advisory-review", "error", seconds=2),
    ]

    gates = {gate.gate_id: gate for gate in _gate_summaries(spans)}

    assert (gates["judge-review"].refused, gates["judge-review"].undecided) == (1, 0)
    assert (gates["advisory-review"].refused, gates["advisory-review"].undecided) == (0, 1)


def test_a_gate_hangs_under_the_call_it_checked_when_a_client_reuses_call_ids() -> None:
    steps = [
        _span("turn-1", "step", opens_turn=True),
        replace(_span("turn-2", "step", opens_turn=True), start_time=_T0 + timedelta(seconds=50)),
    ]
    first = _span("tool-1", "tool", "turn-1", tool_call_id="call_1")
    second = replace(_span("tool-2", "tool", "turn-2", tool_call_id="call_1"), start_time=_T0 + timedelta(seconds=51))
    early = _gate("gate-1", _T0 + timedelta(seconds=1), tool_call_id="call_1")
    late = _gate("gate-2", _T0 + timedelta(seconds=52), tool_call_id="call_1")

    attached = {
        span.span_id: span.parent_span_id for span in _attach_gates([*steps, first, second, early, late], steps)
    }

    assert (attached["gate-1"], attached["gate-2"]) == ("tool-1", "tool-2")


def test_a_judge_gates_cost_is_read_on_the_gate_and_not_counted_as_a_turns_request() -> None:
    usage = _span("usage-1", "llm", operation="usage", request_id="00000000000000b2", cost_snapshot=Decimal("0.02"))
    spans = _price_requests(
        [
            _span("turn", "step", opens_turn=True),
            _span("gate-1", "guardrail", "turn", request_id="00000000000000b2"),
            usage,
        ]
    )

    assert [(span.span_id, span.cost_snapshot) for span in spans] == [("turn", None), ("gate-1", Decimal("0.02"))]
    [turn] = _turns(spans, now=_T0 + timedelta(hours=1), last_activity=_T0)
    assert turn.cost == Decimal(0)


def test_a_judges_further_model_is_added_to_its_gates_cost() -> None:
    main = _span("usage-1", "llm", operation="usage", request_id="00000000000000b2", cost_snapshot=Decimal("0.02"))
    side = replace(
        main, span_id="usage-2", request_id="00000000000000b2:00000000000000c3", cost_snapshot=Decimal("0.005")
    )
    spans = _price_requests([_span("gate-1", "guardrail", request_id="00000000000000b2"), main, side])

    assert [(span.span_id, span.cost_snapshot) for span in spans] == [("gate-1", Decimal("0.025"))]


def test_a_requests_cost_the_ledger_priced_later_is_read_on_the_request_and_counted_in_its_turn() -> None:
    usage = _span("usage-1", "llm", operation="usage", request_id="req_1", cost_snapshot=Decimal("0.25"))
    spans = _price_requests(
        [
            _span("turn", "step", opens_turn=True),
            _span("llm-1", "llm", "turn", request_id="req_1", input_tokens=10, output_tokens=2),
            usage,
            # A cost whose request was never exported is the session's, not a span to read.
            replace(usage, span_id="usage-2", request_id="req_lost"),
        ]
    )

    assert [(span.span_id, span.cost_snapshot) for span in spans] == [("turn", None), ("llm-1", Decimal("0.25"))]
    [turn] = _turns(spans, now=_T0 + timedelta(hours=1), last_activity=_T0)
    assert turn.cost == Decimal("0.25")


def test_a_call_two_instrumentations_both_exported_is_priced_on_one_of_its_spans() -> None:
    usage = _span("usage-1", "llm", operation="usage", request_id="msg_1", cost_snapshot=Decimal("0.25"))
    spans = _price_requests(
        [
            replace(_span("sdk", "llm", request_id="msg_1"), origin="otlp"),
            replace(_span("openllmetry", "llm", request_id="msg_1"), origin="otlp"),
            usage,
        ]
    )

    assert [(span.span_id, span.cost_snapshot) for span in spans] == [
        ("sdk", Decimal("0.25")),
        ("openllmetry", None),
    ]


def test_a_call_two_instrumentations_both_exported_counts_its_tokens_once_in_its_turn() -> None:
    call = {"request_id": "msg_1", "input_tokens": 500, "output_tokens": 20, "cache_read_tokens": 300}
    spans = [
        _span("turn", "step", opens_turn=True),
        replace(_span("sdk", "llm", "turn", **call), origin="otlp"),
        replace(_span("openllmetry", "llm", "turn", **call), origin="otlp"),
    ]

    [turn] = _turns(spans, now=_T0 + timedelta(hours=1), last_activity=_T0)

    assert (turn.llm_calls, turn.input_tokens, turn.output_tokens, turn.cache_read_tokens) == (1, 500, 20, 300)


def test_a_call_two_instrumentations_reported_alike_keeps_the_span_that_counted_its_cache() -> None:
    call = {"request_id": "msg_1", "input_tokens": 500, "output_tokens": 20}
    spans = [
        _span("turn", "step", opens_turn=True),
        replace(_span("plain", "llm", "turn", **call), origin="otlp"),
        replace(_span("cached", "llm", "turn", **call, cache_read_tokens=300), origin="otlp"),
    ]

    [turn] = _turns(spans, now=_T0 + timedelta(hours=1), last_activity=_T0)

    assert turn.cache_read_tokens == 300


def test_two_calls_whose_only_id_is_their_own_span_id_both_count_in_their_turn() -> None:
    def call(span_id: str, trace: str) -> SpanRecord:
        span = _span(span_id, "llm", "turn", request_id="00000000000000a1", input_tokens=500, output_tokens=20)
        return replace(span, origin="otlp", otel_span_id="00000000000000a1", otel_trace_id=trace)

    spans = [_span("turn", "step", opens_turn=True), call("a", "t1"), call("b", "t2")]

    [turn] = _turns(spans, now=_T0 + timedelta(hours=1), last_activity=_T0)

    assert (turn.llm_calls, turn.input_tokens) == (2, 1000)


def test_a_call_whose_two_spans_fall_in_two_turns_counts_in_one() -> None:
    call = {"request_id": "msg_1", "input_tokens": 500, "output_tokens": 20}
    first = _span("turn-1", "step", opens_turn=True)
    second = replace(_span("turn-2", "step", opens_turn=True), start_time=_T0 + timedelta(seconds=5))
    spans = [
        first,
        second,
        replace(_span("sdk", "llm", "turn-1", **call), origin="otlp"),
        replace(_span("openllmetry", "llm", "turn-2", **call), origin="otlp"),
    ]

    turns = _turns(spans, now=_T0 + timedelta(hours=1), last_activity=_T0)

    assert sum(turn.input_tokens for turn in turns) == 500
    assert sum(turn.llm_calls for turn in turns) == 1


def test_a_copy_of_a_call_no_turn_holds_never_takes_the_call_out_of_its_turn() -> None:
    spans = [
        _span("turn", "step", opens_turn=True),
        replace(_span("in-turn", "llm", "turn", request_id="msg_1", input_tokens=500), origin="otlp"),
        replace(_span("orphan", "llm", request_id="msg_1", input_tokens=900), origin="otlp"),
    ]

    [turn] = _turns(spans, now=_T0 + timedelta(hours=1), last_activity=_T0)

    assert (turn.llm_calls, turn.input_tokens) == (1, 500)


def test_a_call_reported_twice_keeps_the_rounds_its_uncounted_copy_holds() -> None:
    spans = [
        _span("turn", "step", opens_turn=True),
        replace(_span("rich", "llm", "turn", request_id="msg_1", input_tokens=900), origin="otlp"),
        replace(_span("loop", "llm", "turn", request_id="msg_1", input_tokens=100), origin="otlp"),
        _span("round-1", "llm", "loop"),
        _span("round-2", "llm", "loop"),
    ]

    [turn] = _turns(spans, now=_T0 + timedelta(hours=1), last_activity=_T0)

    assert (turn.llm_calls, turn.input_tokens) == (2, 900)


def test_a_failed_request_counts_once_though_its_step_and_its_call_both_failed() -> None:
    step = replace(_span("req-1", "step", error_class="status_402", request_id="req-1"), outcome="error")
    call = replace(_span("call-1", "llm", "req-1", error_class="status_402", request_id="req-1"), outcome="error")
    lone = replace(_span("req-2", "step", error_class="status_403", request_id="req-2"), outcome="error")

    assert counted_errors([step, call, lone]) == [call, lone]


def test_a_recovered_or_cancelled_call_counts_no_error_and_leaves_its_failed_step_to_count() -> None:
    step = replace(_span("req-1", "step", error_class="status_502", request_id="req-1"), outcome="error")
    absorbed = replace(_span("call-1", "llm", "req-1", recovered=True, request_id="req-1"), outcome="error")
    cancelled = replace(_span("call-2", "llm", "req-1", request_id="req-1"), outcome="cancelled")

    assert counted_errors([step, absorbed, cancelled]) == [step]


def test_a_recent_turn_ends_when_the_last_step_fails_or_is_interrupted() -> None:
    step = _span("turn", "step", opens_turn=True)
    for outcome, error_class, state, errors in (
        ("cancelled", "client_disconnected", "incomplete", 0),
        ("error", "incomplete", "incomplete", 1),
        ("error", "rate_limit", "failed", 1),
    ):
        last = replace(step, outcome=outcome, error_class=error_class)
        [turn] = _turns([last], now=_T0 + timedelta(seconds=2), last_activity=_T0)
        assert (turn.state, turn.errors) == (state, errors)
