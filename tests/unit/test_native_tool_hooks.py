"""Candidate capture binds only to settlement's row identity."""

import asyncio
import logging
import uuid
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from any_llm import LLMProvider
from fastapi import HTTPException, Response
from test_pipeline_settlement import _chunk, _completion, _ctx, _drain, _reservation, _stub_pricing, _tool_ctx, _usage

import gateway.api.routes._pipeline as pipeline
import gateway.services.traces as traces
from gateway.api.routes import chat
from gateway.core.config import GatewayConfig
from gateway.services.budgets import MissingUsageSettlement
from gateway.services.log_writer import _llm_call
from gateway.services.mcp_loop import MaxToolIterationsExceeded
from gateway.services.routing import CompiledPlan
from gateway.services.sandbox_backend import SandboxNotReachableError
from gateway.services.traces import NativeToolLimits, NativeToolObservation, RequestTrace, _native_tools
from gateway.services.traces._collector import call_id_digest
from gateway.types.attempt import Attempt


class StubExtractor:
    provider = "stub"

    def __init__(self, limits: NativeToolLimits) -> None:
        self.limits = limits

    def extract(self, response: object) -> Sequence[NativeToolObservation]:
        return [
            NativeToolObservation(
                str(response),
                self.provider,
                "web_search",
                0,
                outcome="ok",
                input="private query",
                output="private result",
            )
        ]


def collector() -> RequestTrace:
    return RequestTrace("req", uuid.uuid4(), None, None, "/v1/messages", datetime.now(UTC), 20)


def capture(trace: RequestTrace | None, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(_native_tools, "_FACTORIES", {"stub": StubExtractor})
    capture_type = getattr(traces, "NativeToolCapture", None)
    assert capture_type is not None, "The traces root must expose candidate capture"
    return capture_type.for_provider("stub", trace=trace)


@pytest.mark.asyncio
async def test_capture_binds_to_the_usage_row_before_writer_submission(monkeypatch: pytest.MonkeyPatch) -> None:
    trace = collector()
    native = capture(trace, monkeypatch)
    native.observe("search")
    rows = []

    async def put(row: Any) -> bool:
        rows.append(row)
        assert {span.parent_span_id for span in trace._native_pending.values()} == {row.id}
        trace.record_llm_call(_llm_call(row))
        return True

    writer = AsyncMock()
    writer.put.side_effect = put
    await pipeline.record_usage(
        db=cast(Any, object()),
        log_writer=writer,
        api_key_id=None,
        model="model",
        provider="named-instance",
        endpoint="/v1/messages",
        workspace_id=trace.workspace_id,
        error="fixture failure",
        native_capture=native,
    )
    spans = trace.finish(status_code=502, completed=True).spans
    [tool] = [span for span in spans if span.tool_type == "provider"]
    assert tool.parent_span_id == rows[0].id
    assert tool.provider == "stub"
    assert len([span for span in spans if span.kind == "llm"]) == len(rows) == 1


def test_rounds_continue_ordinals_after_binding_without_rebinding(monkeypatch: pytest.MonkeyPatch) -> None:
    trace = collector()
    native = capture(trace, monkeypatch)
    native.observe("round-one", loop_round=1)
    native.bind("attempt")
    native.observe("round-two", loop_round=2)
    native.bind("winner")
    spans = list(trace._native_pending.values())
    assert [span.parent_span_id for span in spans] == ["attempt", "attempt"]
    assert [span.attributes["otari.tool.ordinal"] for span in spans] == [0, 1]
    assert [span.attributes["otari.tool_loop.round"] for span in spans] == [1, 2]
    assert not native._pending


@pytest.mark.parametrize(
    ("generation", "output", "expected"),
    [(None, False, (None, None)), (1, False, ("private query", None)), (1, True, ("private query", "private result"))],
)
def test_capture_projects_content_before_settlement(
    monkeypatch: pytest.MonkeyPatch, generation: int | None, output: bool, expected: tuple[str | None, str | None]
) -> None:
    trace = collector()
    trace.content_generation = generation
    trace.keep_tool_output = output
    native = capture(trace, monkeypatch)
    native.observe("search")
    [pending] = native._pending
    assert (pending.input, pending.output) == expected


def test_capture_is_bounded_across_rounds(monkeypatch: pytest.MonkeyPatch) -> None:
    trace = replace(collector(), max_spans=2)
    native = capture(trace, monkeypatch)
    for ordinal in range(10):
        native.observe(f"search-{ordinal}")
    assert len(native._pending) == 2
    assert trace.dropped == 8


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", [False, True])
@pytest.mark.parametrize("streamed", [False, True])
async def test_candidate_captures_follow_background_absorbed_and_terminal_rows(
    monkeypatch: pytest.MonkeyPatch, terminal: bool, streamed: bool
) -> None:
    trace = collector()
    capture(trace, monkeypatch)
    monkeypatch.setattr(_native_tools, "_FACTORIES", {"openai": StubExtractor})
    _stub_pricing(monkeypatch, None)
    rows = []
    captures = []

    async def put(row: Any) -> bool:
        rows.append(row)
        trace.record_llm_call(_llm_call(row))
        return True

    async def dispatch(**kwargs: Any) -> Any:
        native = kwargs.get("native_capture")
        assert native is not None, "Each dispatched candidate needs its own capture"
        captures.append(native)
        native.observe(f"search-{len(captures)}")
        if terminal or len(captures) == 1:
            raise RuntimeError("fixture failure")

        async def events() -> Any:
            yield _chunk(_usage())

        return events() if streamed else _completion(usage=_usage())

    monkeypatch.setattr(pipeline, "dispatch_non_stream", dispatch)
    monkeypatch.setattr(pipeline, "open_stream", dispatch)
    writer = AsyncMock()
    writer.put.side_effect = put
    ctx = _ctx(GatewayConfig(), db=AsyncMock(), log_writer=writer, workspace_id=trace.workspace_id)
    ctx.trace = trace
    ctx.request_group_id = "req"
    ctx.plan = CompiledPlan(
        "model",
        [
            Attempt(1, "first", LLMProvider.OPENAI, "m", {"api_key": "fixture-key"}),
            Attempt(1, "second", LLMProvider.OPENAI, "m", {"api_key": "fixture-key"}),
        ],
    )
    runner = pipeline.run_single_attempt_stream if streamed else pipeline.run_non_stream
    call = runner(
        adapter=chat._ADAPTER,
        ctx=ctx,
        tool_ctx=_tool_ctx(),
        call_kwargs={},
        response=Response(),
        provider="first",
        model="m",
        base_request_fields={},
    )
    if terminal:
        with pytest.raises(HTTPException):
            await call
    else:
        result = await call
        if streamed:
            await _drain(result)
    assert len(captures) == len(rows) == 2
    assert captures[0] is not captures[1]
    tools = [
        span
        for span in trace.finish(status_code=502 if terminal else 200, completed=True).spans
        if span.tool_type == "provider"
    ]
    parents = {row.provider: row.id for row in rows}
    assert {span.parent_span_id for span in tools} == set(parents.values())
    assert {span.tool_call_id: span.parent_span_id for span in tools} == {
        call_id_digest(trace.workspace_id, "search-1"): parents["first"],
        call_id_digest(trace.workspace_id, "search-2"): parents["second"],
    }
    assert all(span.attributes["otari.tool.ordinal"] == 0 for span in tools)


def test_extraction_failure_uses_safe_drop_diagnostics(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    trace = collector()
    native = capture(trace, monkeypatch)

    def fail(_response: object) -> Sequence[NativeToolObservation]:
        raise ValueError("private query https://private.test result title")

    monkeypatch.setattr(native._extractor, "extract", fail)
    with caplog.at_level(logging.DEBUG, logger="gateway"):
        native.observe(object())
    assert trace.dropped == 1
    assert "private" not in caplog.text
    assert not native._pending


def test_factory_failure_never_breaks_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    trace = collector()
    native = capture(trace, monkeypatch)

    def fail(_limits: NativeToolLimits) -> Any:
        raise ValueError("private factory error")

    monkeypatch.setattr(_native_tools, "_FACTORIES", {"stub": fail})
    assert type(native).for_provider("stub", trace=trace) is None
    assert trace.dropped == 1
    assert type(native).for_provider("stub", trace=None) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ending", ["complete", "error", "disconnect", "no_usage_free", "no_usage_estimate", "no_usage_request"]
)
async def test_every_stream_settlement_branch_binds_the_same_capture(
    monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    trace = collector()
    native = capture(trace, monkeypatch)
    native.observe("search")
    _stub_pricing(monkeypatch, None)
    callbacks: dict[str, Any] = {}

    def generator(**kwargs: Any) -> Any:
        callbacks.update(kwargs)

        async def empty() -> Any:
            if False:
                yield None

        return empty()

    monkeypatch.setattr(pipeline, "streaming_generator", generator)
    monkeypatch.setattr(pipeline, "bills_per_request", AsyncMock(return_value=ending == "no_usage_request"))
    monkeypatch.setattr(
        pipeline,
        "_missing_usage_settlement",
        AsyncMock(return_value=MissingUsageSettlement(None, None, ending == "no_usage_free")),
    )
    monkeypatch.setattr(pipeline, "reconcile_reservation", AsyncMock())
    monkeypatch.setattr(pipeline, "refund_reservation", AsyncMock())
    rows = []

    async def put(row: Any) -> bool:
        rows.append(row)
        trace.record_llm_call(_llm_call(row))
        return True

    writer = AsyncMock()
    writer.put.side_effect = put
    response = pipeline.build_streaming_response(
        adapter=chat._ADAPTER,
        stream=cast(Any, object()),
        provider="openai",
        model="m",
        config=GatewayConfig(),
        db=cast(Any, object()),
        log_writer=writer,
        report_refusal=lambda _: None,
        api_key_id=None,
        user_id=None,
        rate_limit_info=None,
        reservation=_reservation(),
        workspace_id=trace.workspace_id,
        uow=cast(Any, object()),
        native_capture=native,
    )
    if ending == "complete":
        await callbacks["on_complete"](_usage())
    elif ending == "error":
        await callbacks["on_error"](RuntimeError("fixture failure"))
    elif ending == "disconnect":
        callbacks["extract_usage"](_chunk(_usage()))
        await callbacks["on_incomplete"]()
    else:
        await callbacks["on_no_usage"]()
    await _drain(response)
    assert len(rows) == 1
    tools = [span for span in trace.finish(status_code=200, completed=True).spans if span.tool_type == "provider"]
    assert [span.parent_span_id for span in tools] == [rows[0].id]


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("failure", ["provider", "refusal", "cap", "sandbox"])
async def test_standalone_failures_bind_capture(monkeypatch: pytest.MonkeyPatch, streamed: bool, failure: str) -> None:
    trace = collector()
    capture(trace, monkeypatch)
    monkeypatch.setattr(_native_tools, "_FACTORIES", {"openai": StubExtractor})
    _stub_pricing(monkeypatch, None)
    monkeypatch.setattr(pipeline, "answered_rounds_usage", lambda *_: _usage())
    rows = []

    async def put(row: Any) -> bool:
        rows.append(row)
        trace.record_llm_call(_llm_call(row))
        return True

    async def dispatch(**kwargs: Any) -> Any:
        native = kwargs.get("native_capture")
        assert native is not None
        native.observe("search")
        raise {
            "provider": RuntimeError("fixture failure"),
            "refusal": HTTPException(422, "fixture refusal"),
            "cap": MaxToolIterationsExceeded("fixture cap"),
            "sandbox": SandboxNotReachableError("fixture sandbox"),
        }[failure]

    monkeypatch.setattr(pipeline, "open_stream" if streamed else "dispatch_non_stream", dispatch)
    writer = AsyncMock()
    writer.put.side_effect = put
    ctx = _ctx(GatewayConfig(), db=AsyncMock(), log_writer=writer, workspace_id=trace.workspace_id)
    ctx.trace = trace
    runner = pipeline.run_single_attempt_stream if streamed else pipeline.run_non_stream
    with pytest.raises(HTTPException):
        await runner(
            adapter=chat._ADAPTER,
            ctx=ctx,
            tool_ctx=_tool_ctx(),
            call_kwargs={},
            response=Response(),
            provider="openai",
            model="m",
        )
    assert len(rows) == 1
    tools = [span for span in trace.finish(status_code=502, completed=True).spans if span.tool_type == "provider"]
    assert [span.parent_span_id for span in tools] == [rows[0].id]


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
async def test_omitted_usage_row_drops_and_clears_the_capture(monkeypatch: pytest.MonkeyPatch, streamed: bool) -> None:
    trace = collector()
    capture(trace, monkeypatch)
    monkeypatch.setattr(_native_tools, "_FACTORIES", {"openai": StubExtractor})
    monkeypatch.setattr(chat._ADAPTER, "log_success_without_usage", False)
    _stub_pricing(monkeypatch, None)
    captures = []

    async def dispatch(**kwargs: Any) -> Any:
        native = kwargs.get("native_capture")
        assert native is not None
        captures.append(native)
        native.observe("search")

        async def events() -> Any:
            yield _chunk()

        return events() if streamed else _completion()

    monkeypatch.setattr(pipeline, "open_stream" if streamed else "dispatch_non_stream", dispatch)
    writer = AsyncMock()
    ctx = _ctx(GatewayConfig(), db=AsyncMock(), log_writer=writer, workspace_id=trace.workspace_id)
    ctx.trace = trace
    runner = pipeline.run_single_attempt_stream if streamed else pipeline.run_non_stream
    result = await runner(
        adapter=chat._ADAPTER,
        ctx=ctx,
        tool_ctx=_tool_ctx(),
        call_kwargs={},
        response=Response(),
        provider="openai",
        model="m",
    )
    if streamed:
        await _drain(result)
    writer.put.assert_not_called()
    assert trace.dropped == 1
    assert not captures[0]._pending
    assert not trace._native_pending


def test_gateway_minted_calls_do_not_consume_capture_capacity_or_ordinals(monkeypatch: pytest.MonkeyPatch) -> None:
    trace = replace(collector(), max_spans=2)
    native = capture(trace, monkeypatch)
    for identity in ["otari_ws_fixture", "otari_srvtoolu_fixture", "real-search"]:
        native.observe(identity)
    native.bind("attempt")
    spans = list(trace._native_pending.values())
    assert len(spans) == 1
    assert spans[0].attributes["otari.tool.ordinal"] == 0
    assert trace.dropped == 0


def test_repeated_invocation_does_not_spend_capture_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    trace = replace(collector(), max_spans=2)
    native = capture(trace, monkeypatch)
    for _ in range(100):
        native.observe("first-search")
    native.observe("second-search")
    native.bind("attempt")
    assert len(trace._native_pending) == 2
    assert [span.attributes["otari.tool.ordinal"] for span in trace._native_pending.values()] == [0, 1]
    assert trace.dropped == 0


@pytest.mark.asyncio
async def test_capture_close_propagates_before_discard(monkeypatch: pytest.MonkeyPatch) -> None:
    trace = collector()
    native = capture(trace, monkeypatch)
    closed = []

    async def source() -> Any:
        try:
            native.observe("search")
            yield "first"
        finally:
            closed.append(True)

    stream = native.closing(source())
    assert await anext(stream) == "first"
    await stream.aclose()
    assert closed == [True]
    assert trace.dropped == 1
    assert not native._pending


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
async def test_cancelled_dispatch_discards_without_creating_usage(
    monkeypatch: pytest.MonkeyPatch, streamed: bool
) -> None:
    trace = collector()
    capture(trace, monkeypatch)
    monkeypatch.setattr(_native_tools, "_FACTORIES", {"openai": StubExtractor})

    async def dispatch(**kwargs: Any) -> Any:
        kwargs["native_capture"].observe("search")
        raise asyncio.CancelledError

    monkeypatch.setattr(pipeline, "open_stream" if streamed else "dispatch_non_stream", dispatch)
    writer = AsyncMock()
    ctx = _ctx(GatewayConfig(), db=AsyncMock(), log_writer=writer, workspace_id=trace.workspace_id)
    ctx.trace = trace
    runner = pipeline.run_single_attempt_stream if streamed else pipeline.run_non_stream
    with pytest.raises(asyncio.CancelledError):
        await runner(
            adapter=chat._ADAPTER,
            ctx=ctx,
            tool_ctx=_tool_ctx(),
            call_kwargs={},
            response=Response(),
            provider="openai",
            model="m",
        )
    writer.put.assert_not_called()
    assert trace.dropped == 1


def test_capture_does_not_retain_raw_error_prose(monkeypatch: pytest.MonkeyPatch) -> None:
    trace = collector()
    native = capture(trace, monkeypatch)
    observation = NativeToolObservation(
        "search", "stub", "web_search", 0, outcome="error", error_code="private error prose"
    )
    monkeypatch.setattr(native._extractor, "extract", lambda _: [observation])
    native.observe(object())
    assert native._pending[0].error_code is None


@pytest.mark.asyncio
async def test_writer_failure_cannot_leave_an_orphan_search(monkeypatch: pytest.MonkeyPatch) -> None:
    trace = collector()
    native = capture(trace, monkeypatch)
    native.observe("search")
    writer = AsyncMock()
    writer.put.side_effect = RuntimeError("fixture writer failure")
    with pytest.raises(RuntimeError, match="fixture writer failure"):
        await pipeline.record_usage(
            db=cast(Any, object()),
            log_writer=writer,
            api_key_id=None,
            model="m",
            provider="openai",
            endpoint="/v1/messages",
            workspace_id=trace.workspace_id,
            error="fixture failure",
            native_capture=native,
        )
    native.finish()
    assert not native._pending
    assert not [span for span in trace.finish(status_code=502, completed=True).spans if span.tool_type == "provider"]
    assert trace.dropped == 1
