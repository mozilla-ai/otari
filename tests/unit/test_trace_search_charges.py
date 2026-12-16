"""Which search nodes of a trace show what settlement charged for them, read beside the token-cost estimate."""

import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Literal

import pytest

from gateway.services.traces._charge_labels import charge_label_key
from gateway.services.traces._collector import RequestTrace
from gateway.services.traces._reading import trace_view
from gateway.services.traces._search_charges import search_charges
from gateway.services.traces._tool_costs import tool_costs
from gateway.services.usage_and_telemetry._search_lines import search_charge_lines
from gateway.types.trace_views import SearchCharge
from gateway.types.traces import SearchChargeLine, SpanRecord, TraceDetail, TraceSummary, is_identifier

_T0 = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)


def _line(
    label: str,
    *,
    units: int = 1,
    rate: str = "0.01",
    cost: str | None = None,
    rate_priced: bool = True,
    per: Literal["search", "request"] | None = "search",
) -> SearchChargeLine:
    unit_rate = Decimal(rate)
    return SearchChargeLine(
        label=label,
        units=units,
        unit_rate=unit_rate,
        cost=Decimal(cost) if cost is not None else unit_rate * units,
        deployment_paid=False,
        rate_priced=rate_priced,
        per=per,
    )


def _attempt(span_id: str = "att-1", *, request_id: str = "req-1", status: str = "ok") -> SpanRecord:
    return SpanRecord(
        span_id=span_id,
        parent_span_id=request_id,
        kind="llm",
        origin="gateway",
        name="chat",
        operation="chat",
        outcome=status,
        start_time=_T0,
        end_time=_T0 + timedelta(seconds=2),
        duration_ms=2000,
        model="model",
        provider="anthropic",
        cost_snapshot=Decimal("0.003"),
        request_id=request_id,
    )


def _native(
    span_id: str,
    *,
    provider: str = "anthropic",
    parent: str = "att-1",
    outcome: str = "ok",
    tool_name: str = "web_search",
    ordinal: int = 0,
) -> SpanRecord:
    return SpanRecord(
        span_id=span_id,
        parent_span_id=parent,
        kind="tool",
        origin="gateway",
        name="execute_tool",
        operation="execute_tool",
        outcome=outcome,
        error_class="max_uses_exceeded" if outcome == "error" else None,
        provider=provider,
        tool_name=tool_name,
        tool_type="provider",
        request_id="req-1",
        attributes={
            "otari.tool.executor": "provider",
            "otari.tool.timing_source": "unavailable",
            "otari.tool.ordinal": ordinal,
        },
    )


def _otari(span_id: str, label: str | None, *, outcome: str = "ok", request_id: str = "req-1") -> SpanRecord:
    return SpanRecord(
        span_id=span_id,
        parent_span_id=request_id,
        kind="tool",
        origin="gateway",
        name="execute_tool:web_search",
        operation="execute_tool",
        outcome=outcome,
        error_class="tool_error" if outcome == "error" else None,
        start_time=_T0 + timedelta(milliseconds=500),
        end_time=_T0 + timedelta(seconds=1),
        duration_ms=500,
        tool_name="web_search",
        tool_type="otari_web_search",
        request_id=request_id,
        attributes={"otari.tool.charge_label": label} if label is not None else {},
    )


def _charges(spans: list[SpanRecord], lines: dict[str, tuple[SearchChargeLine, ...]]) -> dict[str, SearchCharge]:
    return search_charges(spans, lines)[0]


# ---------------------------------------------------------------------------
# Provider-run searches
# ---------------------------------------------------------------------------


def test_each_anthropic_search_that_succeeded_shows_its_rows_per_search_rate() -> None:
    spans = [_attempt(), _native("n-1"), _native("n-2", ordinal=1)]

    charges = _charges(spans, {"att-1": (_line("anthropic:web_search", units=2),)})

    assert charges == {
        "n-1": SearchCharge(amount=Decimal("0.01"), label="anthropic:web_search"),
        "n-2": SearchCharge(amount=Decimal("0.01"), label="anthropic:web_search"),
    }


@pytest.mark.parametrize("outcome", ["error", "unknown"])
def test_an_anthropic_search_that_did_not_succeed_shows_nothing(outcome: str) -> None:
    spans = [_attempt(), _native("n-1", outcome=outcome)]

    assert _charges(spans, {"att-1": (_line("anthropic:web_search"),)}) == {}


def test_an_openai_search_shows_nothing_and_its_line_stays_on_the_model_request() -> None:
    """A web_search_call that only opened a page is not billed, and the span cannot tell which it was."""
    spans = [_attempt(), _native("n-1", provider="openai"), _native("n-2", provider="openai", ordinal=1)]
    line = _line("openai:web_search")

    charges, lines = search_charges(spans, {"att-1": (line,)})

    assert charges == {}
    assert lines == {"att-1": (line,)}


def test_a_native_tool_that_is_not_a_search_takes_no_search_charge() -> None:
    spans = [_attempt(), _native("n-1", tool_name="web_fetch")]

    assert _charges(spans, {"att-1": (_line("anthropic:web_search"),)}) == {}


@pytest.mark.parametrize(
    "line",
    [
        pytest.param(_line("anthropic:web_search", rate="0", cost="0"), id="unpriced"),
        pytest.param(_line("anthropic:web_search", rate_priced=False), id="reported-cost"),
        pytest.param(_line("anthropic:web_search", rate_priced=False, per=None), id="settled-before-flags"),
        pytest.param(_line("anthropic:web_search", per="request"), id="per-request"),
        pytest.param(_line("anthropic:other"), id="other-label"),
    ],
)
def test_a_line_that_does_not_price_one_search_shows_no_figure(line: SearchChargeLine) -> None:
    assert _charges([_attempt(), _native("n-1")], {"att-1": (line,)}) == {}


def test_a_search_whose_row_was_never_settled_shows_nothing() -> None:
    assert _charges([_attempt(), _native("n-1")], {}) == {}


def test_observed_and_billed_searches_that_differ_each_show_the_unit_rate_and_the_line_keeps_its_own_units() -> None:
    """Three billed, one observed (say a span cap): the node still shows one search's rate, never the total."""
    spans = [_attempt(), _native("n-1")]
    line = _line("anthropic:web_search", units=3)

    charges, lines = search_charges(spans, {"att-1": (line,)})

    assert charges["n-1"].amount == Decimal("0.01")
    assert lines["att-1"] == (line,)


def test_a_per_request_line_with_several_searches_shows_only_its_one_charge_on_the_model_request() -> None:
    spans = [_attempt(), _native("n-1"), _native("n-2", ordinal=1)]
    line = _line("anthropic:web_search", rate="0.05", per="request")

    charges, lines = search_charges(spans, {"att-1": (line,)})

    assert charges == {}
    assert lines == {"att-1": (line,)}


def test_retries_and_fallback_candidates_each_match_their_own_row() -> None:
    spans = [
        _attempt("att-1", status="error"),
        _attempt("att-2"),
        _native("n-1", parent="att-1"),
        _native("n-2", parent="att-2"),
    ]

    charges = _charges(
        spans,
        {
            "att-1": (_line("anthropic:web_search", rate="0.01"),),
            "att-2": (_line("anthropic:web_search", rate="0.02"),),
        },
    )

    assert charges["n-1"].amount == Decimal("0.01")
    assert charges["n-2"].amount == Decimal("0.02")


def test_a_free_line_is_not_listed_on_the_model_request() -> None:
    _, lines = search_charges([_attempt()], {"att-1": (_line("anthropic:web_search", rate="0", cost="0"),)})

    assert lines == {}


# ---------------------------------------------------------------------------
# Otari-run searches
# ---------------------------------------------------------------------------


def test_a_rate_priced_otari_search_shows_its_backends_rate() -> None:
    spans = [_attempt(), _otari("s-1", "exa:exa-search")]

    assert _charges(spans, {"att-1": (_line("exa:exa-search", rate="0.005"),)}) == {
        "s-1": SearchCharge(amount=Decimal("0.005"), label="exa:exa-search")
    }


@pytest.mark.parametrize(
    "label",
    ["searxng:my search", "searxng:検索", "searxng:" + "a" * 128, "searxng:alice@example.com"],
)
def test_a_search_with_a_non_identifier_label_matches_without_storing_the_raw_label(label: str) -> None:
    trace = RequestTrace(
        request_id="req-1",
        workspace_id=uuid.UUID(int=1),
        user_id="alice",
        api_key_id=None,
        endpoint="/v1/chat/completions",
        started_at=_T0,
        max_spans=10,
    )
    trace.record_tool_call(
        tool_name="web_search",
        tool_type="otari_web_search",
        started=_T0,
        ok=True,
        arguments=None,
        charge_label=label,
    )
    [span] = trace.spans
    stored_key = span.attributes["otari.tool.charge_label"]
    assert isinstance(stored_key, str)
    assert is_identifier(stored_key)
    assert label not in stored_key
    assert _charges([_attempt(), span], {"att-1": (_line(label),)}) == {
        span.span_id: SearchCharge(amount=Decimal("0.01"), label=label)
    }


def test_ordinary_charge_labels_keep_their_existing_keys() -> None:
    assert charge_label_key("exa:exa-search") == "exa:exa-search"


def test_charge_label_keys_do_not_alias_similar_names_or_literal_digest_labels() -> None:
    labels = ["searxng:my search", "searxng:my-search", "searxng:my_search", "searxng:my  search"]
    labels.append(charge_label_key(labels[0]))
    keys = [charge_label_key(label) for label in labels]

    assert len(set(keys)) == len(labels)
    assert all(is_identifier(key) for key in keys)
    spans = [_attempt(), *(_otari(f"s-{index}", key) for index, key in enumerate(keys))]
    lines = tuple(_line(label, rate=str(Decimal(index + 1) / 100)) for index, label in enumerate(labels))
    charges = _charges(spans, {"att-1": lines})

    assert charges == {
        f"s-{index}": SearchCharge(amount=line.unit_rate, label=line.label) for index, line in enumerate(lines)
    }


def test_an_otari_search_on_a_line_with_a_provider_reported_cost_shows_nothing() -> None:
    spans = [_attempt(), _otari("s-1", "exa:exa-search")]

    assert _charges(spans, {"att-1": (_line("exa:exa-search", rate_priced=False),)}) == {}


def test_backends_of_one_label_at_different_rates_show_no_figure() -> None:
    """Label granularity is enough: settlement marks such a line not rate-priced, so its average is never shown."""
    spans = [_attempt(), _otari("s-1", "exa:exa-search"), _otari("s-2", "exa:exa-search")]
    averaged = _line("exa:exa-search", units=2, rate="0.02", cost="0.04", rate_priced=False)

    charges, lines = search_charges(spans, {"att-1": (averaged,)})

    assert charges == {}
    assert lines == {"att-1": (averaged,)}


def test_a_fallback_requests_searches_match_the_one_row_their_tally_settled_on() -> None:
    spans = [
        _attempt("att-1", status="error"),
        _attempt("att-2"),
        _otari("s-1", "exa:exa-search"),
        _otari("s-2", "exa:exa-search"),
    ]

    charges = _charges(spans, {"att-2": (_line("exa:exa-search", units=2),)})

    assert set(charges) == {"s-1", "s-2"}


def test_an_otari_search_never_matches_another_requests_row() -> None:
    spans = [
        _attempt("att-1", request_id="req-1"),
        _attempt("att-2", request_id="req-2"),
        _otari("s-1", "exa:exa-search", request_id="req-2"),
    ]

    assert _charges(spans, {"att-1": (_line("exa:exa-search"),)}) == {}


def test_a_failed_or_unlabeled_otari_search_shows_nothing() -> None:
    spans = [_attempt(), _otari("s-1", "exa:exa-search", outcome="error"), _otari("s-2", None)]

    assert _charges(spans, {"att-1": (_line("exa:exa-search"),)}) == {}


def test_a_search_matches_only_its_search_line_never_the_pages_read_to_enrich_it() -> None:
    """Enrichment fetches settle as web_fetch_calls, which never reach a trace."""
    breakdown = [
        {
            "meter": "web_search_calls",
            "label": "exa:exa-search",
            "units": 1,
            "unit_rate": 0.005,
            "cost": 0.005,
            "deployment_paid": True,
            "rate_priced": True,
            "per": "search",
        },
        {
            "meter": "web_fetch_calls",
            "label": "exa:exa-search",
            "units": 3,
            "unit_rate": 0.002,
            "cost": 0.006,
            "deployment_paid": True,
            "rate_priced": True,
        },
    ]

    charges = _charges([_attempt(), _otari("s-1", "exa:exa-search")], {"att-1": search_charge_lines(breakdown)})

    assert charges["s-1"].amount == Decimal("0.005")


# ---------------------------------------------------------------------------
# Reading the lines settlement wrote
# ---------------------------------------------------------------------------


def test_a_line_written_before_the_flags_reads_as_not_rate_priced() -> None:
    [line] = search_charge_lines(
        [
            {
                "meter": "web_search_calls",
                "label": "anthropic:web_search",
                "units": 1,
                "unit_rate": 0.01,
                "cost": 0.01,
                "deployment_paid": False,
            }
        ]
    )

    assert (line.rate_priced, line.per) == (False, None)
    assert _charges([_attempt(), _native("n-1")], {"att-1": (line,)}) == {}


def test_malformed_lines_are_left_out() -> None:
    assert (
        search_charge_lines(
            [
                "not a line",
                {"meter": "web_search_calls", "label": 3, "units": 1, "unit_rate": 0.01, "cost": 0.01},
                {"meter": "web_search_calls", "label": "a:b", "units": True, "unit_rate": 0.01, "cost": 0.01},
                {"meter": "web_search_calls", "label": "a:b", "units": 1, "unit_rate": -1, "cost": 0.01},
                {"meter": "web_search_calls", "label": "a:b", "units": 1, "unit_rate": 0.01},
            ]
        )
        == ()
    )


def _code_line(label: str) -> dict[str, object]:
    return {
        "meter": "code_execution_calls",
        "label": label,
        "units": 1,
        "unit_rate": 0.004167,
        "cost": 0.004167,
        "deployment_paid": False,
        "rate_priced": True,
        "per": "session",
        "estimate": True,
    }


def test_the_model_request_lists_its_providers_code_sessions_but_no_code_node_takes_a_charge() -> None:
    """The provider bills a container session, not a call, so no node can carry a share of it."""
    lines = search_charge_lines([_code_line("anthropic:code_execution")])
    spans = [_attempt(), _native("n-1", tool_name="code_execution"), _native("n-2", tool_name="bash_code_execution")]

    charges, shown = search_charges(spans, {"att-1": lines})

    [line] = lines
    assert (line.label, line.units, line.per, line.estimate) == ("anthropic:code_execution", 1, "session", True)
    assert charges == {}
    assert shown == {"att-1": lines}


def test_an_unpriced_code_session_is_still_listed_on_the_model_request() -> None:
    """Anthropic's code sessions carry no default price, and the request still ran them."""
    lines = search_charge_lines([{**_code_line("anthropic:code_execution"), "unit_rate": 0.0, "cost": 0.0}])

    _charges_by_node, shown = search_charges([_attempt()], {"att-1": lines})

    assert shown == {"att-1": lines}


def test_the_gateways_own_code_execution_lines_are_not_listed() -> None:
    assert search_charge_lines([{**_code_line("otari:code_execution"), "per": None, "estimate": None}]) == ()


# ---------------------------------------------------------------------------
# Display only
# ---------------------------------------------------------------------------


def _detail(spans: list[SpanRecord]) -> TraceDetail:
    return TraceDetail(
        summary=TraceSummary(
            workspace_id=uuid.UUID(int=1),
            trace_id="trace-1",
            user_id="alice",
            api_key_id=None,
            session_source="client",
            harness=None,
            client_language=None,
            client_version=None,
            name=None,
            started_at=_T0,
            last_activity_at=_T0 + timedelta(seconds=2),
            step_count=1,
            span_count=len(spans),
            error_count=0,
            input_tokens=0,
            output_tokens=0,
            cost_snapshot=Decimal("0.003"),
        ),
        spans=tuple(spans),
        truncated=False,
    )


def test_no_turn_total_or_tool_cost_estimate_changes() -> None:
    step = SpanRecord(
        span_id="req-1",
        kind="step",
        origin="gateway",
        name="/v1/messages",
        outcome="ok",
        opens_turn=True,
        start_time=_T0,
        end_time=_T0 + timedelta(seconds=2),
        duration_ms=2000,
        request_id="req-1",
    )
    spans = [step, _attempt(), _native("n-1"), _otari("s-1", "exa:exa-search")]
    lines = {"att-1": (_line("anthropic:web_search"), _line("exa:exa-search", rate="0.005"))}
    now = _T0 + timedelta(hours=1)

    without = trace_view(_detail(spans), now=now)
    with_charges = trace_view(_detail(spans), now=now, charge_lines=lines)

    assert set(with_charges.search_charges) == {"n-1", "s-1"}
    assert with_charges.turns == without.turns
    assert with_charges.tool_costs == without.tool_costs == tool_costs(list(without.spans))
    assert with_charges.spans == without.spans
