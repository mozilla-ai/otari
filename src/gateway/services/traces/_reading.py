"""Reading traces back: the session list, one session with its turns, and the per-bucket counts.

A trace is stored as spans; what a person reads is turns. A turn is derived here,
from step order, each time a trace is read, so a span that arrives late is part
of the answer as soon as it is stored and no stored state can disagree with it:

- a step whose last input was the user's own text opens a turn, and the steps
  after it, which hand tool results back, belong to it;
- a tool the client ran ends when the next step arrived, and starts when the
  step before it ended, which is when the model asked for it, so its duration
  is marked approximate;
- a turn's state follows its last step: failed when that step failed, active
  while the session has been busy within the idle window, completed otherwise.
  A failed attempt a fallback recovered does not fail anything;
- a gate an agent's hook reported hangs under the tool call it checked, by call
  id, or else under the step it ran in (a Stop gate checks no tool call).
  It arrives on its own export, so this is the only place the two meet;
- what a model request or a judge gate's model calls cost, where the usage
  ledger priced it afterwards, is folded onto it by its id, and the span that
  carried it is not read.
"""

from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from gateway.log_config import logger
from gateway.services.traces._native_tools import is_native_tool
from gateway.services.traces._search_charges import search_charges
from gateway.services.traces._tool_costs import tool_costs
from gateway.types.trace_views import GateSummary, TraceView, TurnState, TurnView
from gateway.types.traces import (
    GATE_USAGE_SEPARATOR,
    USAGE_OPERATION,
    GuardrailDefinition,
    SearchChargeLine,
    SpanRecord,
    TraceDetail,
)

# How long a session may be quiet and still count as in progress.
IDLE_TIMEOUT = timedelta(minutes=10)
# The most spans one read returns; past it the detail says it was cut.
MAX_SPANS_PER_READ = 5_000


@dataclass
class _Turn:
    continued: bool
    steps: list[SpanRecord] = field(default_factory=list)
    children: list[SpanRecord] = field(default_factory=list)


def _moment(span: SpanRecord) -> datetime:
    return span.start_time or span.end_time or datetime.min.replace(tzinfo=UTC)


def _fill_client_tool_starts(spans: list[SpanRecord], steps: list[SpanRecord]) -> tuple[list[SpanRecord], set[str]]:
    """Give each client-run tool the end of the step before the one that answered it as its start."""
    approximate: set[str] = set()
    filled: list[SpanRecord] = []
    # By end, not start: the step that ended last, which a long or overlapping step may not be the last to start.
    ended = sorted(
        ((step.end_time, step.span_id, step) for step in steps if step.end_time is not None), key=lambda e: e[:2]
    )
    ends = [end for end, _, _ in ended]
    for span in spans:
        if span.kind == "tool" and span.start_time is None and span.end_time is not None:
            position = bisect_right(ends, span.end_time)
            if position:
                start, _, asker = ended[position - 1]
                duration = max(0, round((span.end_time - start).total_seconds() * 1000))
                span = replace(span, start_time=start, duration_ms=duration, parent_span_id=asker.span_id)
                approximate.add(span.span_id)
        filled.append(span)
    return filled, approximate


# A model request, or a judge gate, whose model calls the usage ledger prices.
_PRICED_KINDS = frozenset({"llm", "guardrail"})


def _price_requests(spans: list[SpanRecord]) -> list[SpanRecord]:
    """Each model request and judge gate with what the usage ledger says it cost.

    No span is left that only carried a cost.
    """
    priced: dict[str, SpanRecord] = {}
    further: dict[str, Decimal] = {}
    for span in spans:
        if span.operation != USAGE_OPERATION or not span.request_id or span.cost_snapshot is None:
            continue
        gate, separator, _ = span.request_id.partition(GATE_USAGE_SEPARATOR)
        if separator:
            further[gate] = further.get(gate, Decimal(0)) + span.cost_snapshot
        priced[span.request_id] = span
    read: list[SpanRecord] = []
    for span in spans:
        if span.operation == USAGE_OPERATION:
            continue
        # Popped, so a call two instrumentations both exported is priced on one of its spans.
        usage = (
            priced.pop(span.request_id or "", None)
            if span.kind in _PRICED_KINDS and span.cost_snapshot is None
            else None
        )
        if usage is not None and usage.cost_snapshot is not None:
            cost = usage.cost_snapshot + (
                further.get(span.request_id or "", Decimal(0)) if span.kind == "guardrail" else Decimal(0)
            )
            span = replace(span, cost_snapshot=cost, attributes={**span.attributes, **usage.attributes})
        read.append(span)
    return read


def _settle_tools(spans: list[SpanRecord]) -> list[SpanRecord]:
    """Give a tool call what its decision and its run say about it, wherever they were stored.

    An agent may export a tool's children apart from the tool itself, and the
    projection only sees the children of one export, so a refusal or a failed run
    the tool never heard of is settled here.
    """
    decided: dict[str, SpanRecord] = {}
    failed: set[str] = set()
    for span in spans:
        if span.parent_span_id is None:
            continue
        if span.attributes.get("otari.tool.decision") is not None and span.kind != "tool":
            decided[span.parent_span_id] = span
        if span.attributes.get("otari.tool.succeeded") is False:
            failed.add(span.parent_span_id)
    settled: list[SpanRecord] = []
    for span in spans:
        if span.kind == "tool" and span.outcome == "ok":
            decision = decided.get(span.span_id)
            if decision is not None and decision.attributes.get("otari.tool.decision") == "reject":
                span = replace(span, outcome="blocked", attributes={**span.attributes, **decision.attributes})
            elif span.span_id in failed:
                span = replace(span, attributes={**span.attributes, "otari.tool.succeeded": False})
        settled.append(span)
    return settled


def _nearest_tool(candidates: list[SpanRecord], gate: SpanRecord) -> str | None:
    """The tool call a gate checked, among those sharing its call id.

    A client may reuse a call id across turns (``call_1`` each time), so the one
    that started last at or before the check wins; failing that, the earliest.
    """
    candidates = [tool for tool in candidates if not is_native_tool(tool)]
    if not candidates:
        return None
    at = _moment(gate)
    started = [tool for tool in candidates if _moment(tool) <= at]
    if started:
        return max(started, key=_moment).span_id
    return min(candidates, key=_moment).span_id


def _attach_gates(spans: list[SpanRecord], steps: list[SpanRecord]) -> list[SpanRecord]:
    """Give each reported gate with no parent the tool call it checked, or else the step it ran in."""
    tools: dict[str, list[SpanRecord]] = {}
    for span in spans:
        if span.kind == "tool" and span.tool_call_id and not is_native_tool(span):
            tools.setdefault(span.tool_call_id, []).append(span)
    starts = [_moment(step) for step in steps]
    attached: list[SpanRecord] = []
    for span in spans:
        if span.kind == "guardrail" and span.origin == "otlp" and span.parent_span_id is None:
            parent = _nearest_tool(tools.get(span.tool_call_id or "", []), span)
            if parent is None:
                position = bisect_right(starts, _moment(span))
                parent = steps[position - 1].span_id if position else None
            if parent is not None:
                span = replace(span, parent_span_id=parent)
        attached.append(span)
    return attached


_VERDICTS = ("passed", "blocked", "flagged", "refused", "undecided")


def _gate_verdict(span: SpanRecord) -> str:
    outcome = span.attributes.get("otari.gate.outcome")
    if outcome == "pass":
        return "passed"
    stopped = span.attributes.get("otari.gate.blocked") is True
    if outcome == "fail":
        return "blocked" if stopped else "flagged"
    # A required gate that could not decide still holds the agent; an advisory one lets it through.
    return "refused" if stopped else "undecided"


def _gate_summaries(
    spans: list[SpanRecord], definitions: tuple[GuardrailDefinition, ...] = ()
) -> tuple[GateSummary, ...]:
    """Each gate the session's guardrail declares or its hook reported, the ones that did something first.

    A declared gate that never ran is listed with no checks. Where the guardrail
    changed during the session, the version seen last describes each gate.
    """
    counts: dict[str, dict[str, int]] = {}
    first: dict[str, str] = {}
    notable: dict[str, str] = {}
    seen: list[str] = []
    for span in spans:
        gate_id = span.attributes.get("otari.gate.id")
        if span.kind != "guardrail" or not isinstance(gate_id, str):
            continue
        digest = span.attributes.get("otari.policy.digest")
        if isinstance(digest, str) and digest not in seen:
            seen.append(digest)
        verdict = _gate_verdict(span)
        counts.setdefault(gate_id, dict.fromkeys(_VERDICTS, 0))[verdict] += 1
        first.setdefault(gate_id, span.span_id)
        if verdict != "passed":
            notable.setdefault(gate_id, span.span_id)
    by_digest = {definition.digest: definition for definition in definitions}
    declared = {gate.gate_id: gate for digest in seen if digest in by_digest for gate in by_digest[digest].gates}
    summaries = [
        GateSummary(
            gate_id=gate_id,
            span_id=notable.get(gate_id, first.get(gate_id)),
            gate_type=declared[gate_id].gate_type if gate_id in declared else None,
            enforcement=declared[gate_id].enforcement if gate_id in declared else None,
            message=(declared[gate_id].message or None) if gate_id in declared else None,
            runs=declared[gate_id].runs if gate_id in declared else (),
            origin=declared[gate_id].origin if gate_id in declared else None,
            **counts.get(gate_id, dict.fromkeys(_VERDICTS, 0)),
        )
        for gate_id in {**counts, **declared}
    ]

    def order(gate: GateSummary) -> tuple[int, bool, str]:
        acted = gate.blocked + gate.refused + gate.undecided + gate.flagged
        return (-acted, gate.passed + acted == 0, gate.gate_id)

    return tuple(sorted(summaries, key=order))


def counted_once(llm: list[SpanRecord]) -> list[SpanRecord]:
    """The LLM spans whose tokens count: one per call an agent exported.

    Two instrumentations of one process can each describe the same call, sharing its
    response id; both spans are kept, and the tokens of the one reporting most are
    counted, its cache counts breaking a tie. A gateway request's spans share its
    request id across calls, and a span's own id stands in where it carried no
    response id, so neither is matched.
    """

    def shared(span: SpanRecord) -> bool:
        return (
            span.origin == "otlp"
            and bool(span.request_id)
            and span.request_id != span.otel_span_id
            and span.operation != USAGE_OPERATION
        )

    def tokens(span: SpanRecord) -> tuple[int, int, int]:
        calls = (span.input_tokens or 0) + (span.output_tokens or 0)
        return calls, span.cache_read_tokens or 0, span.cache_write_tokens or 0

    richest: dict[str, SpanRecord] = {}
    for span in llm:
        if not shared(span):
            continue
        kept = richest.get(span.request_id or "")
        if kept is None or tokens(span) > tokens(kept):
            richest[span.request_id or ""] = span
    return [span for span in llm if not shared(span) or richest[span.request_id or ""] is span]


def _turns(spans: list[SpanRecord], *, now: datetime, last_activity: datetime) -> tuple[TurnView, ...]:
    steps = sorted((span for span in spans if span.kind == "step"), key=_moment)
    turns: list[_Turn] = []
    owner: dict[str, _Turn] = {}
    for step in steps:
        if step.opens_turn or not turns:
            turns.append(_Turn(continued=not step.opens_turn))
        turns[-1].steps.append(step)
        owner[step.span_id] = turns[-1]
    by_id = {span.span_id: span for span in spans}
    for span in spans:
        parent = span.parent_span_id
        if is_native_tool(span):
            visited = {span.span_id}
            while parent not in owner and parent in by_id and parent not in visited:
                visited.add(parent)
                parent = by_id[parent].parent_span_id
        if span.kind != "step" and parent in owner:
            owner[parent].children.append(span)
    # Over every turn at once, so a call whose two spans fall in two turns counts in one,
    # and only over spans in a turn, so a copy no turn holds never displaces one that is.
    in_turns = [span for turn in turns for span in turn.children if span.kind == "llm"]
    counted = {span.span_id for span in counted_once(in_turns)}
    # A gateway tool loop records each model round as an unbilled LLM span under the billed one.
    llm_ids = {span.span_id for span in spans if span.kind == "llm"}
    rounds: dict[str, int] = {}
    for span in spans:
        if span.kind == "llm" and span.parent_span_id in llm_ids:
            assert span.parent_span_id is not None
            rounds[span.parent_span_id] = rounds.get(span.parent_span_id, 0) + 1
    # A call's rounds may sit under the copy that is not counted; the counted copy carries them.
    kept = {span.request_id: span.span_id for span in in_turns if span.span_id in counted and span.origin == "otlp"}
    for span in in_turns:
        if span.span_id not in counted and span.span_id in rounds and span.request_id in kept:
            copy = kept[span.request_id]
            rounds[copy] = max(rounds.get(copy, 1), rounds[span.span_id])
    recent = now - last_activity < IDLE_TIMEOUT
    views: list[TurnView] = []
    for index, turn in enumerate(turns):
        last = turn.steps[-1]
        if last.outcome == "error":
            state: TurnState = "incomplete" if last.error_class == "incomplete" else "failed"
        elif recent and index == len(turns) - 1:
            state = "active"
        else:
            state = "completed"
        llm = [span for span in turn.children if span.kind == "llm"]
        calls = [span for span in llm if span.span_id in counted]
        views.append(
            TurnView(
                index=index,
                state=state,
                started_at=turn.steps[0].start_time,
                ended_at=last.end_time,
                step_ids=tuple(step.span_id for step in turn.steps),
                tool_calls=sum(1 for span in turn.children if span.kind == "tool"),
                llm_calls=sum(rounds.get(span.span_id, 1) for span in calls),
                errors=sum(1 for span in turn.children + turn.steps if span.outcome == "error" and not span.recovered),
                input_tokens=sum(span.input_tokens or 0 for span in calls),
                output_tokens=sum(span.output_tokens or 0 for span in calls),
                cache_read_tokens=sum(span.cache_read_tokens or 0 for span in calls),
                cost=sum((span.cost_snapshot or Decimal(0) for span in llm), Decimal(0)),
                continued=turn.continued,
            )
        )
    return tuple(views)


ContextWindowOf = Callable[[str | None, str], int | None]


def _context_windows(spans: Sequence[SpanRecord], window_of: ContextWindowOf) -> dict[str, int]:
    """The context window of each model request's model, looked up once per distinct model.

    A lookup that fails reads as an unknown window: this is metadata for the reader,
    never a reason the session cannot be read.
    """
    known: dict[tuple[str | None, str], int | None] = {}
    windows: dict[str, int] = {}
    for span in spans:
        if span.kind != "llm" or span.model is None:
            continue
        key = (span.provider, span.model)
        if key not in known:
            try:
                known[key] = window_of(*key)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Context window not resolved (%s)", type(exc).__name__)
                known[key] = None
        window = known[key]
        if window is not None:
            windows[span.span_id] = window
    return windows


def trace_view(
    detail: TraceDetail,
    *,
    now: datetime,
    context_window_of: ContextWindowOf | None = None,
    charge_lines: Mapping[str, tuple[SearchChargeLine, ...]] | None = None,
) -> TraceView:
    """One stored trace as a person reads it: its spans in order, grouped into turns.

    ``charge_lines`` holds the web search lines of each settled usage row, by its
    model request's span id, which the search nodes and model requests show.
    """
    steps = sorted((span for span in detail.spans if span.kind == "step"), key=_moment)
    priced = _price_requests(list(detail.spans))
    spans, approximate = _fill_client_tool_starts(_settle_tools(_attach_gates(priced, steps)), steps)
    native = [span for span in spans if is_native_tool(span)]
    spans = sorted((span for span in spans if not is_native_tool(span)), key=_moment)
    position = {span.span_id: index for index, span in enumerate(spans)}
    native.sort(
        key=lambda span: (
            position.get(span.parent_span_id or "", len(spans)),
            span.attributes.get("otari.tool.ordinal", 0),
            span.span_id,
        )
    )
    spans.extend(native)
    last_activity = detail.summary.last_activity_at
    turns = _turns(spans, now=now, last_activity=last_activity)
    costs = tool_costs(spans)
    charges, lines = search_charges(spans, charge_lines or {})
    return TraceView(
        summary=detail.summary,
        state="active" if now - last_activity < IDLE_TIMEOUT else "idle",
        turns=turns,
        spans=tuple(spans),
        approximate=frozenset(approximate),
        truncated=detail.truncated,
        gates=_gate_summaries(spans, detail.definitions),
        tool_costs=costs,
        context_windows=_context_windows(spans, context_window_of) if context_window_of is not None else {},
        search_charges=charges,
        search_lines=lines,
        content_access=detail.content_access,
        content_share=detail.content_share,
    )
