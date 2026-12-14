"""Candidate capture binds only to settlement's row identity."""

import asyncio
import logging
import uuid
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, cast
from unittest.mock import AsyncMock

import anyio
import pytest
from any_llm import LLMProvider
from fastapi import HTTPException, Response
from test_pipeline_settlement import _chunk, _completion, _ctx, _drain, _reservation, _stub_pricing, _tool_ctx, _usage

import gateway.api.routes._pipeline as pipeline
import gateway.services.traces as traces
from gateway.api.routes import chat, messages, responses
from gateway.core.config import GatewayConfig
from gateway.services.budgets import MissingUsageSettlement
from gateway.services.inference import EmptyCompletionError
from gateway.services.log_writer import _llm_call
from gateway.services.mcp_loop import MaxToolIterationsExceeded
from gateway.services.routing import CompiledPlan
from gateway.services.sandbox_backend import SandboxNotReachableError
from gateway.services.traces import NativeToolLimits, NativeToolObservation, RequestTrace, _native_tools
from gateway.services.traces._collector import call_id_digest
from gateway.types.attempt import Attempt


class StubAccumulator:
    def __init__(self) -> None:
        self.events: list[object] = []
        self.finalized = 0

    def feed(self, event: object) -> None:
        self.events.append(event)

    def finalize(self) -> Sequence[NativeToolObservation]:
        self.finalized += 1
        return [
            NativeToolObservation(str(event), "stub", "web_search", index, outcome="ok")
            for index, event in enumerate(self.events)
        ]


class StubExtractor:
    provider = "stub"

    def __init__(self, limits: NativeToolLimits) -> None:
        self.limits = limits
        self.accumulators: list[StubAccumulator] = []
        self.responses: list[object] = []

    def accumulator(self) -> StubAccumulator:
        accumulator = StubAccumulator()
        self.accumulators.append(accumulator)
        return accumulator

    def extract(self, response: object) -> Sequence[NativeToolObservation]:
        self.responses.append(response)
        return [
            NativeToolObservation(
                getattr(response, "id", str(response)),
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


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["complete", "close", "error", "cancel"])
async def test_parsed_events_are_forwarded_once_and_finalized_once(
    monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    trace = collector()
    native = capture(trace, monkeypatch)
    consumed = []
    closed = []

    async def source() -> Any:
        try:
            consumed.append("first")
            yield "first"
            if ending == "error":
                raise RuntimeError("fixture failure")
            if ending == "cancel":
                raise asyncio.CancelledError
            consumed.append("second")
            yield "second"
        finally:
            closed.append(True)

    wrap = getattr(native, "stream", None)
    assert wrap is not None, "Candidate capture must wrap the parsed event stream"
    stream = wrap(source(), loop_round=2)
    native.bind("attempt")
    assert await anext(stream) == "first"
    if ending == "error":
        with pytest.raises(RuntimeError, match="fixture failure"):
            await anext(stream)
    elif ending == "cancel":
        with pytest.raises(asyncio.CancelledError):
            await anext(stream)
    elif ending == "complete":
        assert [event async for event in stream] == ["second"]
    await stream.aclose()
    [accumulator] = native._extractor.accumulators
    assert accumulator.events == consumed
    assert accumulator.finalized == 1
    assert closed == [True]
    tools = list(trace._native_pending.values())
    assert len(tools) == len(consumed)
    assert all(span.attributes["otari.tool_loop.round"] == 2 for span in tools)
    assert all(span.outcome == "ok" for span in tools)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["accumulator", "feed", "finalize"])
async def test_accumulation_failure_never_changes_stream_output(
    monkeypatch: pytest.MonkeyPatch, stage: str, caplog: pytest.LogCaptureFixture
) -> None:
    trace = collector()
    native = capture(trace, monkeypatch)
    accumulator = StubAccumulator()

    def fail(*_: object) -> Any:
        raise ValueError("private query private title private error https://private.test")

    monkeypatch.setattr(native._extractor, "accumulator", fail if stage == "accumulator" else lambda: accumulator)
    if stage != "accumulator":
        monkeypatch.setattr(accumulator, stage, fail)

    async def events() -> Any:
        yield "event"

    with caplog.at_level(logging.DEBUG, logger="gateway"):
        assert [event async for event in native.stream(events())] == ["event"]
    assert trace.dropped == 1
    assert "private" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("dialect", ["chat", "messages", "responses"])
async def test_direct_dispatch_observes_the_provider_response_once(
    monkeypatch: pytest.MonkeyPatch, dialect: str
) -> None:
    from test_mcp_loop_messages import _message_response
    from test_mcp_loop_responses import _response

    module, sdk_name, payload, kwargs = {
        "chat": (chat, "acompletion", _completion(), {"model": "openai:m", "messages": []}),
        "messages": (
            messages,
            "amessages",
            _message_response(stop_reason="end_turn"),
            {"model": "anthropic:m", "messages": []},
        ),
        "responses": (
            responses,
            "aresponses",
            _response(),
            {"provider": LLMProvider.OPENAI, "model": "m", "input": "fixture"},
        ),
    }[dialect]
    native = capture(collector(), monkeypatch)
    sdk = AsyncMock(return_value=payload)
    monkeypatch.setattr(module, sdk_name, sdk)
    returned = await pipeline.dispatch_non_stream(
        adapter=module._ADAPTER, tool_ctx=_tool_ctx(), call_kwargs=cast(dict[str, Any], kwargs), native_capture=native
    )
    assert returned is payload
    assert native._extractor.responses == [payload]
    assert sdk.await_count == 1
    assert "native_capture" not in sdk.call_args.kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
async def test_openai_chat_without_invocation_evidence_is_a_no_op(
    monkeypatch: pytest.MonkeyPatch, streamed: bool
) -> None:
    trace = collector()
    native = traces.NativeToolCapture.for_provider("openai", trace=trace)
    assert native is not None
    payload = _chunk(_usage()) if streamed else _completion()

    async def events() -> Any:
        yield payload

    sdk = AsyncMock(return_value=events() if streamed else payload)
    monkeypatch.setattr(chat, "acompletion", sdk)
    if streamed:
        stream = await pipeline.open_stream(
            adapter=chat._ADAPTER,
            tool_ctx=_tool_ctx(config=GatewayConfig(streaming_first_chunk_hold_ms=0)),
            call_kwargs={"model": "openai:m", "messages": []},
            native_capture=native,
        )
        returned = [event async for event in stream]
        assert len(returned) == 1 and returned[0] is payload
    else:
        returned_payload = await pipeline.dispatch_non_stream(
            adapter=chat._ADAPTER,
            tool_ctx=_tool_ctx(),
            call_kwargs={"model": "openai:m", "messages": []},
            native_capture=native,
        )
        assert returned_payload is payload
    assert native._pending == [] and trace.dropped == 0
    assert sdk.await_count == 1
    assert "native_capture" not in sdk.call_args.kwargs


@pytest.mark.asyncio
async def test_native_messages_are_normalized_before_later_response_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    from test_mcp_loop_messages import _message_response

    trace = collector()
    native = traces.NativeToolCapture.for_provider("anthropic", trace=trace)
    assert native is not None
    payload = _message_response(
        stop_reason="end_turn",
        web_search_requests=9,
        content=[
            {"type": "server_tool_use", "id": "otari_ws_fixture", "name": "web_search", "input": {}},
            {
                "type": "server_tool_use",
                "id": "provider-fixture",
                "name": "web_search",
                "input": {"query": "private query"},
            },
            {
                "type": "web_search_tool_result",
                "tool_use_id": "provider-fixture",
                "content": [
                    {
                        "type": "web_search_result",
                        "title": "Private title",
                        "url": "https://private.example",
                        "encrypted_content": "opaque-fixture",
                    }
                ],
            },
        ],
    )
    original = payload.model_dump()
    sdk = AsyncMock(return_value=payload)
    monkeypatch.setattr(messages, "amessages", sdk)
    returned = await pipeline.dispatch_non_stream(
        adapter=messages._ADAPTER,
        tool_ctx=_tool_ctx(),
        call_kwargs={"model": "anthropic:m", "messages": []},
        native_capture=native,
    )
    assert returned is payload and payload.model_dump() == original
    payload.content.clear()
    [observation] = native._pending
    assert (observation.identity, observation.outcome) == ("provider-fixture", "ok")
    assert observation.input is None and observation.output is None
    assert "private" not in repr(observation) and "opaque-fixture" not in repr(observation)
    assert sdk.await_count == 1
    assert "native_capture" not in sdk.call_args.kwargs


@pytest.mark.asyncio
async def test_chat_evidence_is_observed_before_choice_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    native = capture(collector(), monkeypatch)
    payload = _completion().model_copy(update={"choices": []})
    monkeypatch.setattr(chat, "acompletion", AsyncMock(return_value=payload))
    with pytest.raises(EmptyCompletionError):
        await pipeline.dispatch_non_stream(
            adapter=chat._ADAPTER,
            tool_ctx=_tool_ctx(),
            call_kwargs={"model": "openai:m", "messages": []},
            native_capture=native,
        )
    assert native._extractor.responses == [payload]


@pytest.mark.asyncio
@pytest.mark.parametrize("hold_ms", [0, 100])
@pytest.mark.parametrize("dialect", ["chat", "messages", "responses"])
async def test_direct_stream_capture_precedes_first_chunk_hold(
    monkeypatch: pytest.MonkeyPatch, dialect: str, hold_ms: int
) -> None:
    module = {"chat": chat, "messages": messages, "responses": responses}[dialect]
    native = capture(collector(), monkeypatch)
    consumed = []

    async def source() -> Any:
        for event in ["first", "second"]:
            consumed.append(event)
            yield event

    sdk = AsyncMock(return_value=source())
    monkeypatch.setattr(module._ADAPTER, "open_provider_stream", sdk)
    stream = await pipeline.open_stream(
        adapter=module._ADAPTER,
        tool_ctx=_tool_ctx(config=GatewayConfig(streaming_first_chunk_hold_ms=hold_ms)),
        call_kwargs={},
        native_capture=native,
    )
    assert [event async for event in stream] == ["first", "second"]
    assert consumed == ["first", "second"]
    assert len(native._extractor.accumulators) == 1
    assert native._extractor.accumulators[0].events == consumed
    assert native._extractor.accumulators[0].finalized == 1
    assert sdk.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("dialect", ["chat", "messages", "responses"])
async def test_every_tool_loop_round_is_captured_before_folding(monkeypatch: pytest.MonkeyPatch, dialect: str) -> None:
    from test_mcp_loop import _completion as chat_result
    from test_mcp_loop import _FakePool
    from test_mcp_loop_messages import _message_response, _tool_use
    from test_mcp_loop_responses import _function_call, _response

    from gateway.services._tool_loop import run_tool_loop
    from gateway.services.mcp_loop import _ChatToolLoopStrategy
    from gateway.services.mcp_loop_messages import _MessagesToolLoopStrategy
    from gateway.services.mcp_loop_responses import _ResponsesToolLoopStrategy

    strategy, first, last = {
        "chat": (
            _ChatToolLoopStrategy(),
            chat_result(finish="tool_calls", tool_calls=[("call", "fixture_tool", "{}")]),
            chat_result(finish="stop"),
        ),
        "messages": (
            _MessagesToolLoopStrategy(),
            _message_response(stop_reason="tool_use", content=[_tool_use("call", "fixture_tool", {})]),
            _message_response(stop_reason="end_turn"),
        ),
        "responses": (
            _ResponsesToolLoopStrategy(),
            _response(output=[_function_call("call", "fixture_tool", "{}")]),
            _response(),
        ),
    }[dialect]
    first = first.model_copy(update={"id": "round-one"})
    last = last.model_copy(update={"id": "round-two"})
    call = AsyncMock(side_effect=[first, last])
    monkeypatch.setattr(strategy, "call", call)
    native = capture(collector(), monkeypatch)
    result = await run_tool_loop(
        strategy=cast(Any, strategy),
        completion_kwargs={"messages": [], "input": []},
        pool=cast(Any, _FakePool(["fixture_tool"])),
        max_iterations=3,
        native_capture=native,
    )
    assert result is last
    assert native._extractor.responses == [first, last]
    assert [observation.ordinal for observation in native._pending] == [0, 1]
    assert [observation.loop_round for observation in native._pending] == [1, 2]
    assert call.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("dialect", ["chat", "messages", "responses"])
async def test_dispatch_threads_capture_into_the_tool_loop(monkeypatch: pytest.MonkeyPatch, dialect: str) -> None:
    from types import SimpleNamespace

    from test_mcp_loop import _FakePool
    from test_mcp_loop_messages import _message_response
    from test_mcp_loop_responses import _response

    from gateway.services import mcp_loop, mcp_loop_messages, mcp_loop_responses

    module, loop_module, sdk_name, payload, kwargs = {
        "chat": (chat, mcp_loop, "acompletion", _completion(), {"model": "openai:m", "messages": []}),
        "messages": (
            messages,
            mcp_loop_messages,
            "amessages",
            _message_response(stop_reason="end_turn"),
            {"model": "anthropic:m", "messages": []},
        ),
        "responses": (
            responses,
            mcp_loop_responses,
            "aresponses",
            _response(),
            {"provider": LLMProvider.OPENAI, "model": "m", "input": "fixture"},
        ),
    }[dialect]
    native = capture(collector(), monkeypatch)
    sdk = AsyncMock(return_value=payload)
    monkeypatch.setattr(loop_module, sdk_name, sdk)
    monkeypatch.setattr(
        pipeline, "_open_tool_backends", AsyncMock(return_value=SimpleNamespace(pool=_FakePool([]), sandbox=None))
    )
    returned = await pipeline.dispatch_non_stream(
        adapter=module._ADAPTER,
        tool_ctx=_tool_ctx(use_sandbox=True),
        call_kwargs=cast(dict[str, Any], kwargs),
        native_capture=native,
    )
    assert returned is payload
    assert native._extractor.responses == [payload]
    assert native._pending[0].loop_round == 1
    assert sdk.await_count == 1
    assert "native_capture" not in sdk.call_args.kwargs


@pytest.mark.asyncio
async def test_hidden_stream_rounds_each_finalize_before_the_next_round(monkeypatch: pytest.MonkeyPatch) -> None:
    from test_mcp_loop import _FakePool, _two_round_acompletion

    from gateway.services.mcp_loop import mcp_tool_loop_stream

    native = capture(collector(), monkeypatch)
    _two_round_acompletion(monkeypatch)
    output = [
        event
        async for event in mcp_tool_loop_stream(
            completion_kwargs={"model": "fake", "messages": []},
            pool=cast(Any, _FakePool(["fetch_url"])),
            max_iterations=5,
            native_capture=native,
        )
    ]
    assert [event.choices[0].delta.content for event in output if event.choices and event.choices[0].delta.content] == [
        "all done"
    ]
    assert len(native._extractor.accumulators) == 2
    assert [len(acc.events) for acc in native._extractor.accumulators] == [2, 1]
    assert [acc.finalized for acc in native._extractor.accumulators] == [1, 1]
    assert [observation.loop_round for observation in native._pending] == [1, 1, 2]
    assert [observation.ordinal for observation in native._pending] == [0, 1, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize("hold_ms", [0, 100])
@pytest.mark.parametrize("dialect", ["chat", "messages", "responses"])
async def test_stream_dispatch_threads_capture_into_each_dialect(
    monkeypatch: pytest.MonkeyPatch, dialect: str, hold_ms: int
) -> None:
    from types import SimpleNamespace

    from test_mcp_loop import _FakePool
    from test_mcp_loop_messages import _msg_delta_event, _msg_start_event, _msg_stop_event
    from test_mcp_loop_responses import _response_completed

    from gateway.services import mcp_loop, mcp_loop_messages, mcp_loop_responses

    module, loop_module, sdk_name, events, kwargs = {
        "chat": (chat, mcp_loop, "acompletion", [_chunk(_usage())], {"model": "openai:m", "messages": []}),
        "messages": (
            messages,
            mcp_loop_messages,
            "amessages",
            [_msg_start_event(), _msg_delta_event(stop_reason="end_turn"), _msg_stop_event()],
            {"model": "anthropic:m", "messages": []},
        ),
        "responses": (
            responses,
            mcp_loop_responses,
            "aresponses",
            [_response_completed()],
            {"provider": LLMProvider.OPENAI, "model": "m", "input": "fixture"},
        ),
    }[dialect]
    native = capture(collector(), monkeypatch)

    async def source() -> Any:
        for event in cast(list[Any], events):
            yield event

    sdk = AsyncMock(return_value=source())
    monkeypatch.setattr(loop_module, sdk_name, sdk)
    monkeypatch.setattr(
        pipeline, "_open_tool_backends", AsyncMock(return_value=SimpleNamespace(pool=_FakePool([]), sandbox=None))
    )
    stream = await pipeline.open_stream(
        adapter=module._ADAPTER,
        tool_ctx=_tool_ctx(use_sandbox=True, config=GatewayConfig(streaming_first_chunk_hold_ms=hold_ms)),
        call_kwargs=cast(dict[str, Any], kwargs),
        native_capture=native,
    )
    assert [event async for event in stream]
    assert len(native._extractor.accumulators) == 1
    assert native._extractor.accumulators[0].events == events
    assert native._extractor.accumulators[0].finalized == 1
    assert sdk.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("hold_ms", [0, 100])
async def test_tool_loop_close_finalizes_capture_before_return(monkeypatch: pytest.MonkeyPatch, hold_ms: int) -> None:
    from types import SimpleNamespace

    from test_mcp_loop import _chunk as text_chunk
    from test_mcp_loop import _FakePool

    from gateway.services import mcp_loop

    native = capture(collector(), monkeypatch)
    closed = []

    async def source() -> Any:
        try:
            yield text_chunk(content="first")
            await asyncio.Event().wait()
        finally:
            closed.append(True)

    monkeypatch.setattr(mcp_loop, "acompletion", AsyncMock(return_value=source()))
    monkeypatch.setattr(
        pipeline, "_open_tool_backends", AsyncMock(return_value=SimpleNamespace(pool=_FakePool([]), sandbox=None))
    )
    stream = cast(
        Any,
        await pipeline.open_stream(
            adapter=chat._ADAPTER,
            tool_ctx=_tool_ctx(use_sandbox=True, config=GatewayConfig(streaming_first_chunk_hold_ms=hold_ms)),
            call_kwargs={"model": "openai:m", "messages": []},
            native_capture=native,
        ),
    )
    await anext(stream)
    await stream.aclose()
    assert closed == [True]
    assert native._extractor.accumulators[0].finalized == 1
    assert native._pending


@pytest.mark.asyncio
async def test_pending_read_cancellation_finalizes_the_accumulator(monkeypatch: pytest.MonkeyPatch) -> None:
    native = capture(collector(), monkeypatch)
    waiting = asyncio.Event()
    closed = []

    async def source() -> Any:
        try:
            yield "first"
            waiting.set()
            await asyncio.Event().wait()
        finally:
            closed.append(True)

    stream = native.stream(source())
    assert await anext(stream) == "first"
    pending = asyncio.create_task(anext(stream))
    await waiting.wait()
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    await stream.aclose()
    assert closed == [True]
    assert native._extractor.accumulators[0].finalized == 1


class SlowClosingStream:
    def __init__(self, *, fails: bool) -> None:
        self.fails = fails
        self.closing = asyncio.Event()
        self.closed = False

    def __aiter__(self) -> "SlowClosingStream":
        return self

    async def __anext__(self) -> str:
        return "first"

    async def aclose(self) -> None:
        self.closing.set()
        await asyncio.sleep(0.01)
        self.closed = True
        if self.fails:
            raise RuntimeError("upstream close failed")


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapper", ["stream", "closing"])
async def test_upstream_close_survives_cancellation_and_failure(monkeypatch: pytest.MonkeyPatch, wrapper: str) -> None:
    trace = collector()
    native = capture(trace, monkeypatch)
    upstream = SlowClosingStream(fails=True)
    stream = getattr(native, wrapper)(upstream)
    assert await anext(stream) == "first"

    async with anyio.create_task_group() as group:
        group.start_soon(stream.aclose)
        await upstream.closing.wait()
        group.cancel_scope.cancel()

    assert upstream.closed
    if wrapper == "stream":
        assert native._extractor.accumulators[0].finalized == 1
    else:
        assert not native._pending


def test_trace_close_counts_a_capture_that_never_reached_its_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    trace = collector()
    replaced = capture(trace, monkeypatch)
    replaced.observe("replaced search")
    unstarted = capture(trace, monkeypatch)
    unstarted.observe("unstarted search")
    unstarted.closing(_drain_never())
    bound = capture(trace, monkeypatch)
    bound.observe("bound search")
    bound.bind("attempt")

    trace.finish(status_code=200, completed=False)

    assert trace.dropped == 3  # two never-bound captures, plus the bound span with no recorded parent call
    assert not replaced._pending
    assert not unstarted._pending


async def _drain_never() -> Any:
    yield "never read"


@pytest.mark.asyncio
async def test_a_settlement_that_raises_leaves_the_capture_for_its_replacement_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace = collector()
    native = capture(trace, monkeypatch)
    native.observe("search")
    writer = AsyncMock()

    async def failing_charges(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(pipeline, "_apply_tool_charges", failing_charges)
    with pytest.raises(RuntimeError):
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

    writer.put.assert_not_awaited()
    assert native._attempt_id is None
    native.bind("replacement-row")
    assert {span.parent_span_id for span in trace._native_pending.values()} == {"replacement-row"}
