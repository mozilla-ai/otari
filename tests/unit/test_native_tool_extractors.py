"""Registry-driven conformance for sanitized provider-native search evidence."""

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from test_native_tool_collector import finish, model, trace

from gateway.services.traces import (
    NativeToolAccumulator,
    NativeToolCapture,
    NativeToolExtractors,
    NativeToolLimits,
    _native_tools,
)

FIXTURES = Path(__file__).parents[1] / "fixtures" / "native_tools"


def test_openai_normalizes_one_identified_response_item() -> None:
    extractor = NativeToolExtractors.for_provider("openai", limits=NativeToolLimits(10, True, True))
    assert extractor is not None, "OpenAI native search extraction must be registered"
    [observation] = extractor.extract(json.loads((FIXTURES / "openai" / "response.json").read_text()))
    assert (
        observation.identity,
        observation.provider,
        observation.tool_name,
        observation.ordinal,
        observation.outcome,
    ) == ("search-fixture", "openai", "web_search", 0, "ok")
    assert observation.input is not None and json.loads(observation.input) == {
        "type": "search",
        "query": "fixture query",
    }
    assert observation.output is not None and json.loads(observation.output) == [
        {"title": "Fixture", "url": "https://example.test"}
    ]
    assert "discard-this-fixture" not in repr(observation)


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        (
            {"type": "search", "queries": ["first query", "second query"]},
            {"type": "search", "queries": ["first query", "second query"]},
        ),
        (
            {"type": "open_page", "url": "https://example.test/page"},
            {"type": "open_page", "url": "https://example.test/page"},
        ),
        ({"type": "search", "query": None}, None),
        ({"type": "search", "query": {"malformed": "private"}}, None),
        ({"type": "open_page", "url": []}, None),
        ({"type": "unknown_action", "query": "private"}, None),
        (None, None),
    ],
)
def test_openai_normalizes_only_complete_recognized_action_fields(action: object, expected: object) -> None:
    extractor = NativeToolExtractors.for_provider("openai", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    [observation] = extractor.extract(
        {"output": [{"type": "web_search_call", "id": "search", "status": "completed", "action": action}]}
    )
    assert observation.outcome == "ok"
    assert (json.loads(observation.input) if observation.input is not None else None) == expected
    assert observation.output is None


@pytest.mark.parametrize(
    ("status", "error", "outcome", "code"),
    [
        ("completed", None, "ok", None),
        ("failed", {"code": "rate_limit_exceeded", "message": "private error prose"}, "error", "rate_limit_exceeded"),
        ("failed", {"code": "private error prose"}, "error", None),
        ("failed", {"code": "a" * 129}, "error", None),
        ("failed", {"code": 7}, "error", None),
        ("failed", "private error prose", "error", None),
        ("failed", None, "error", None),
        ("incomplete", {"code": "do_not_infer"}, "unknown", None),
        ("searching", None, "unknown", None),
        ("future_status", None, "unknown", None),
        ({"malformed": True}, None, "unknown", None),
        (None, None, "unknown", None),
    ],
)
def test_openai_outcomes_use_only_item_status_and_valid_structured_codes(
    status: object, error: object, outcome: str, code: str | None
) -> None:
    extractor = NativeToolExtractors.for_provider("openai", limits=NativeToolLimits(10))
    assert extractor is not None
    [observation] = extractor.extract(
        {"output": [{"type": "web_search_call", "id": "search", "status": status, "error": error}]}
    )
    assert (observation.outcome, observation.error_code) == (outcome, code)
    assert "private" not in repr(observation)


def test_openai_dedicated_native_events_supply_explicit_invocation_evidence() -> None:
    extractor = NativeToolExtractors.for_provider("openai", limits=NativeToolLimits(10))
    assert extractor is not None
    accumulator = extractor.accumulator()
    for kind in ("in_progress", "searching", "completed", "completed"):
        accumulator.feed({"type": f"response.web_search_call.{kind}", "output_index": 0, "item_id": "search"})
    observations = accumulator.finalize()
    assert len(observations) == 1
    [observation] = observations
    assert (observation.identity, observation.outcome, observation.ordinal) == ("search", "ok", 0)


@pytest.mark.parametrize("terminal", ["response.completed", "response.incomplete", "response.failed"])
def test_openai_terminal_envelopes_keep_explicit_items_and_conclusive_outcomes(terminal: str) -> None:
    extractor = NativeToolExtractors.for_provider("openai", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    accumulator = extractor.accumulator()
    accumulator.feed(
        {
            "type": terminal,
            "response": {
                "output": [{"type": "web_search_call", "id": "unfinished", "status": "in_progress"}],
                "error": {"code": "private_model_error"},
            },
        }
    )
    observations = accumulator.finalize()
    assert len(observations) == 1
    [observation] = observations
    assert observation.outcome == "unknown" and observation.error_code is None
    accumulator = extractor.accumulator()
    for event in json.loads((FIXTURES / "openai" / "events.json").read_text()):
        accumulator.feed(event)
    accumulator.feed(
        {
            "type": terminal,
            "response": {
                "output": [
                    {
                        "type": "web_search_call",
                        "id": "search-fixture",
                        "status": "in_progress",
                        "action": {"type": "search"},
                    }
                ]
            },
        }
    )
    [observation] = accumulator.finalize()
    assert observation.outcome == "ok"
    assert observation.input is not None and json.loads(observation.input).get("query") == "fixture query"


def test_openai_missing_terminal_error_code_preserves_the_known_structured_code() -> None:
    extractor = NativeToolExtractors.for_provider("openai", limits=NativeToolLimits(10))
    assert extractor is not None
    accumulator = extractor.accumulator()
    accumulator.feed(
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "web_search_call",
                "id": "search",
                "status": "failed",
                "error": {"code": "unavailable", "message": "private error"},
            },
        }
    )
    accumulator.feed(
        {
            "type": "response.failed",
            "response": {"output": [{"type": "web_search_call", "id": "search", "status": "failed"}]},
        }
    )
    [observation] = accumulator.finalize()
    assert observation.outcome == "error"
    assert observation.error_code == "unavailable"


@pytest.mark.parametrize("capacity", [0, 3])
def test_openai_saturation_counts_interleaved_and_terminal_replays_once(capacity: int) -> None:
    dropped: list[int] = []
    extractor = NativeToolExtractors.for_provider("openai", limits=NativeToolLimits(capacity, on_drop=dropped.append))
    assert extractor is not None
    accumulator = extractor.accumulator()

    def item(index: int) -> dict[str, Any]:
        return {
            "type": "web_search_call",
            "id": f"search-{index}",
            "status": "completed",
            "action": {
                "type": "search",
                "query": "private query",
                "sources": [{"title": "Private title", "url": "https://private.example"}],
            },
        }

    for index in range(1000):
        for seen in (index, max(0, index - 1), max(0, index - 2)):
            accumulator.feed({"type": "response.output_item.added", "output_index": seen, "item": item(seen)})
            accumulator.feed(
                {"type": "response.web_search_call.completed", "output_index": seen, "item_id": f"search-{seen}"}
            )
            accumulator.feed({"type": "response.output_item.done", "output_index": seen, "item": item(seen)})
        state = vars(accumulator)["state"]
        assert len(state.rows) <= capacity
        assert set(vars(state)) == {"provider", "limits", "capacity", "rows"}
        assert "private query" not in repr(state.rows)
        assert "https://private.example" not in repr(state.rows)
    terminal = {"type": "response.completed", "response": {"output": [item(index) for index in range(1000)]}}
    accumulator.feed(terminal)
    accumulator.feed(terminal)
    assert len(accumulator.finalize()) == capacity
    assert sum(dropped) == 1000 - capacity
    assert set(vars(accumulator)) == {"state", "_highest_index"}


@pytest.mark.parametrize(
    "response",
    [
        None,
        [],
        "web_search",
        {"tools": [{"type": "web_search_preview"}]},
        {"input": [{"type": "web_search_call", "id": "replayed", "status": "completed"}]},
        {
            "output": [
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "web_search",
                            "annotations": [{"type": "url_citation", "url": "https://example.test"}],
                        }
                    ],
                }
            ]
        },
        {"output": [{"type": "function_call", "id": "function", "call_id": "call", "name": "web_search"}]},
        {"output": [{"type": "web_search_call", "id": None, "status": "completed"}]},
    ],
)
def test_openai_does_not_infer_calls_from_declarations_history_citations_or_functions(response: object) -> None:
    extractor = NativeToolExtractors.for_provider("openai", limits=NativeToolLimits(10))
    assert extractor is not None
    assert extractor.extract(response) == ()


def test_openai_sources_are_not_separate_invocations_or_a_substitute_outcome() -> None:
    extractor = NativeToolExtractors.for_provider("openai", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    [observation] = extractor.extract(
        {
            "output": [
                {
                    "type": "web_search_call",
                    "id": "search",
                    "status": "in_progress",
                    "action": {
                        "type": "search",
                        "query": "fixture",
                        "sources": [
                            {
                                "title": f"Fixture {index}",
                                "url": f"https://example.test/{index}",
                                "private_payload": "discard-this-fixture",
                            }
                            for index in range(3)
                        ],
                    },
                }
            ]
        }
    )
    assert observation.outcome == "unknown"
    assert observation.output is not None and len(json.loads(observation.output)) == 3
    assert "discard-this-fixture" not in repr(observation)


def test_openai_ignores_partial_argument_deltas_and_malformed_events() -> None:
    extractor = NativeToolExtractors.for_provider("openai", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    accumulator = extractor.accumulator()
    events: list[object] = [
        None,
        [],
        {"type": []},
        {"type": "response.function_call_arguments.delta", "item_id": "search", "delta": "private fragment"},
        {"type": "response.output_item.added", "output_index": -1, "item": {"type": "web_search_call", "id": "search"}},
        {"type": "response.web_search_call.completed", "output_index": False, "item_id": "search"},
        {"type": "response.completed", "response": {"output": "malformed"}},
    ]
    for event in events:
        accumulator.feed(event)
    assert accumulator.finalize() == ()


def test_openai_accepts_the_sdk_native_shapes() -> None:
    from any_llm.types.responses import Response, ResponseStreamEvent
    from pydantic import TypeAdapter
    from test_mcp_loop_responses import _response

    extractor = NativeToolExtractors.for_provider("openai", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    base = _response().model_dump()
    response = {**base, **json.loads((FIXTURES / "openai" / "response.json").read_text())}
    typed = Response.model_validate(response)
    adapter: TypeAdapter[ResponseStreamEvent] = TypeAdapter(ResponseStreamEvent)
    accumulator = extractor.accumulator()
    for event in json.loads((FIXTURES / "openai" / "events.json").read_text()):
        if "response" in event:
            event["response"] = {**base, **event["response"]}
        accumulator.feed(adapter.validate_python(event))
    assert accumulator.finalize() == extractor.extract(typed) == extractor.extract(response)


@pytest.mark.asyncio
async def test_openai_active_and_pending_rounds_share_candidate_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    collector = trace(capacity=2)
    capture = NativeToolCapture.for_provider("openai", trace=collector)
    assert capture is not None
    capture.observe({"output": [{"type": "web_search_call", "id": "earlier-round", "status": "completed"}]})
    original = capture._extractor.accumulator
    accumulators: list[NativeToolAccumulator] = []

    def accumulator() -> NativeToolAccumulator:
        value = original()
        accumulators.append(value)
        return value

    monkeypatch.setattr(capture._extractor, "accumulator", accumulator)

    async def events() -> AsyncIterator[object]:
        for index in range(5):
            yield {
                "type": "response.output_item.added",
                "output_index": index,
                "item": {"type": "web_search_call", "id": f"later-{index}", "status": "in_progress"},
            }

    async for _ in capture.stream(events(), loop_round=2):
        assert len(capture._pending) + len(vars(accumulators[0])["state"].rows) <= 2
    assert len(capture._pending) == 2
    assert collector.dropped == 4


def test_openai_bounds_query_arrays_before_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    original = json.dumps

    def bounded(value: dict[str, Any], **kwargs: Any) -> str:
        for item in value.values():
            if isinstance(item, str):
                assert len(item) <= 4000
            elif isinstance(item, list):
                assert sum(len(part) for part in item) <= 4000
                assert len(item) <= 4000
        assert "private_payload" not in value
        return original(value, **kwargs)

    monkeypatch.setattr("gateway.services.traces._native_tool_state.json.dumps", bounded)
    extractor = NativeToolExtractors.for_provider("openai", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    [observation] = extractor.extract(
        {
            "output": [
                {
                    "type": "web_search_call",
                    "id": "search",
                    "status": "completed",
                    "action": {
                        "type": "search",
                        "queries": ["q" * 100000] * 100000,
                        "private_payload": "discard-this-fixture",
                    },
                }
            ]
        }
    )
    assert observation.input is not None and len(observation.input) <= 4000
    assert json.loads(observation.input)["queries"]
    assert "discard-this-fixture" not in repr(observation)


@pytest.mark.parametrize(
    "action",
    [
        {"type": "search", "queries": ["q" * 300] * 30},
        {"type": "search", "query": '"' * 3000},
        {"type": "search", "query": "q" * 3990, "queries": ["\\" * 100]},
        {"type": "open_page", "url": "https://example.test/" + "\n" * 3000},
        {"type": "search", "query": '"' * 4000},
        {"type": "search", "queries": ['"' * 4000]},
    ],
    ids=["many-queries", "escaped-query", "query-and-queries", "escaped-url", "doubled-query", "doubled-queries"],
)
def test_openai_bounded_input_stays_valid_json(action: dict[str, Any]) -> None:
    extractor = NativeToolExtractors.for_provider("openai", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    [observation] = extractor.extract(
        {"output": [{"type": "web_search_call", "id": "search", "status": "completed", "action": action}]}
    )
    assert observation.input is not None and len(observation.input) <= 4000
    kept = json.loads(observation.input)
    assert kept["type"] == action["type"]
    assert kept.keys() - {"type"}, "a prefix of what was given survives the bound"


def test_openai_invocation_order_is_not_identity_or_action_order() -> None:
    extractor = NativeToolExtractors.for_provider("openai", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    observations = extractor.extract(
        {
            "output": [
                {
                    "type": "web_search_call",
                    "id": "z-search",
                    "status": "completed",
                    "action": {"type": "open_page", "url": "https://example.test"},
                },
                {
                    "type": "web_search_call",
                    "id": "a-search",
                    "status": "completed",
                    "action": {"type": "search", "query": "fixture"},
                },
            ]
        }
    )
    assert [(item.identity, item.ordinal, item.tool_name) for item in observations] == [
        ("z-search", 0, "web_search"),
        ("a-search", 1, "web_search"),
    ]


def test_registry_matches_fixture_directories() -> None:
    assert set(_native_tools._FACTORIES) == {path.name for path in FIXTURES.iterdir() if path.is_dir()}


def test_anthropic_pairs_identified_invocations_with_public_result_fields() -> None:
    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None, "Anthropic native search extraction must be registered"
    response = json.loads((FIXTURES / "anthropic" / "response.json").read_text())
    [observation] = extractor.extract(response)
    assert (
        observation.identity,
        observation.provider,
        observation.tool_name,
        observation.ordinal,
        observation.outcome,
    ) == ("search-fixture", "anthropic", "web_search", 0, "ok")
    assert observation.input is not None
    assert json.loads(observation.input) == {"type": "search", "query": "fixture query"}
    assert observation.output is not None
    assert json.loads(observation.output) == [{"title": "Fixture", "url": "https://example.test", "page_age": "1 day"}]
    assert "discard-this-fixture" not in repr(observation)


@pytest.mark.parametrize(
    ("result", "outcome", "code"),
    [
        ([], "ok", None),
        (None, "unknown", None),
        ({"type": "web_search_tool_result_error", "error_code": "unavailable"}, "error", "unavailable"),
        ({"type": "web_search_tool_result_error", "error_code": "private error prose"}, "error", None),
        ({"type": "web_search_tool_result_error", "error_code": "a" * 129}, "error", None),
        (["malformed result"], "unknown", None),
        ({"type": "unknown_result"}, "unknown", None),
    ],
)
def test_anthropic_outcome_comes_only_from_structured_results(result: object, outcome: str, code: str | None) -> None:
    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10))
    assert extractor is not None
    response = {
        "content": [
            {"type": "server_tool_use", "name": "web_search", "id": "search"},
            {"type": "web_search_tool_result", "tool_use_id": "search", "content": result},
        ]
    }
    [observation] = extractor.extract(response)
    assert observation.outcome == outcome
    assert observation.error_code == code


def test_anthropic_stream_uses_complete_parsed_fields_without_repeating_calls() -> None:
    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    accumulator = extractor.accumulator()
    events = json.loads((FIXTURES / "anthropic" / "events.json").read_text())
    for event in [*events, events[-2], events[-1]]:
        accumulator.feed(event)
        assert "partial_json" not in repr(vars(accumulator))
        assert "discard-this-fixture" not in repr(vars(accumulator))
    expected = extractor.extract(json.loads((FIXTURES / "anthropic" / "response.json").read_text()))
    assert accumulator.finalize() == expected
    assert accumulator.finalize() == ()


def test_anthropic_omissions_are_counted_at_capture_and_admission() -> None:
    collector = trace(capacity=3)
    capture = NativeToolCapture.for_provider("anthropic", trace=collector)
    assert capture is not None
    capture.observe(
        {"content": [{"type": "server_tool_use", "name": "web_search", "id": f"search-{index}"} for index in range(7)]}
    )
    capture.bind("attempt")
    model(collector)
    tools = [span for span in finish(collector) if span.tool_type == "provider"]
    assert len(tools) == 2
    assert collector.dropped == 5


@pytest.mark.asyncio
async def test_active_and_pending_anthropic_observations_share_candidate_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    collector = trace(capacity=2)
    capture = NativeToolCapture.for_provider("anthropic", trace=collector)
    assert capture is not None
    capture.observe({"content": [{"type": "server_tool_use", "name": "web_search", "id": "earlier-round"}]})

    async def events() -> AsyncIterator[object]:
        for index in range(5):
            yield {
                "type": "content_block_start",
                "index": index,
                "content_block": {"type": "server_tool_use", "name": "web_search", "id": f"later-{index}"},
            }

    accumulators: list[NativeToolAccumulator] = []
    original = capture._extractor.accumulator

    def accumulator() -> NativeToolAccumulator:
        value = original()
        accumulators.append(value)
        return value

    monkeypatch.setattr(capture._extractor, "accumulator", accumulator)
    async for _ in capture.stream(events(), loop_round=2):
        assert len(capture._pending) + len(getattr(accumulators[0], "state").rows) <= 2
    assert len(capture._pending) == 2
    assert collector.dropped == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("capacity", [0, 3])
async def test_saturated_anthropic_stream_counts_repeated_start_and_stop_once(capacity: int) -> None:
    collector = trace(capacity=capacity)
    capture = NativeToolCapture.for_provider("anthropic", trace=collector)
    assert capture is not None

    async def events() -> AsyncIterator[object]:
        for index in range(10):
            block = {"type": "server_tool_use", "name": "web_search", "id": f"search-{index}"}
            for _ in range(10):
                yield {"type": "content_block_start", "index": index, "content_block": block}
                yield {"type": "content_block_stop", "index": index, "content_block": block}

    async for _ in capture.stream(events()):
        pass
    assert len(capture._pending) == capacity
    assert collector.dropped == 10 - capacity


@pytest.mark.parametrize("provider", sorted(_native_tools._FACTORIES))
@pytest.mark.parametrize(("keep_input", "keep_output"), [(False, False), (True, False), (True, True)])
def test_registered_extractors_retain_only_permitted_content(
    provider: str, keep_input: bool, keep_output: bool
) -> None:
    extractor = NativeToolExtractors.for_provider(provider, limits=NativeToolLimits(10, keep_input, keep_output))
    assert extractor is not None
    accumulator = extractor.accumulator()
    for event in json.loads((FIXTURES / provider / "events.json").read_text()):
        accumulator.feed(event)
        state = repr(getattr(accumulator, "state").rows)
        assert "discard-this-fixture" not in state
        if not keep_input:
            assert "fixture query" not in state
        if not keep_output:
            assert "https://example.test" not in state and "1 day" not in state
    [observation] = accumulator.finalize()
    assert (observation.input is not None) == keep_input
    assert (observation.output is not None) == keep_output


@pytest.mark.parametrize("provider", sorted(_native_tools._FACTORIES))
@pytest.mark.parametrize("identity", [None, "", "  ", "a" * 513, "otari_ws_fixture", "otari_srvtoolu_fixture"])
def test_registered_unusable_and_gateway_identities_do_not_consume_capacity(provider: str, identity: object) -> None:
    collector = trace(capacity=2)
    capture = NativeToolCapture.for_provider(provider, trace=collector)
    assert capture is not None
    response = (
        {"content": [{"type": "server_tool_use", "name": "web_search", "id": value} for value in (identity, "real")]}
        if provider == "anthropic"
        else {
            "output": [{"type": "web_search_call", "id": value, "status": "completed"} for value in (identity, "real")]
        }
    )
    capture.observe(response)
    [observation] = capture._pending
    assert observation.identity == "real"
    assert observation.ordinal == 0
    capture.bind("attempt")
    model(collector)
    assert len([span for span in finish(collector) if span.tool_type == "provider"]) == 1
    assert collector.dropped == 0


@pytest.mark.parametrize(
    "response",
    [
        None,
        [],
        "web_search",
        {"usage": {"server_tool_use": {"web_search_requests": 10}}},
        {"content": [{"type": "text", "text": "web_search search-id"}]},
        {
            "messages": [
                {"role": "assistant", "content": [{"type": "server_tool_use", "id": "replay", "name": "web_search"}]}
            ]
        },
        {
            "content": [
                {"type": "server_tool_use", "id": "other", "name": "unrecognized_tool"},
                {"type": "tool_use", "id": "function", "name": "web_search"},
                {"type": "tool_use", "id": "client-fetch", "name": "web_fetch"},
            ]
        },
        {"content": [{"type": "server_tool_use", "id": "x", "name": ["web_fetch"]}, {"type": {}, "tool_use_id": "x"}]},
    ],
)
def test_anthropic_never_infers_an_invocation(response: object) -> None:
    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10))
    assert extractor is not None
    assert extractor.extract(response) == ()


def test_anthropic_keeps_unfinished_calls_unknown_without_partial_arguments() -> None:
    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    accumulator = extractor.accumulator()
    accumulator.feed(
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "server_tool_use", "name": "web_search", "id": "unfinished", "input": {}},
        }
    )
    accumulator.feed(
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": '{"query":"private fragment'},
        }
    )
    [observation] = accumulator.finalize()
    assert observation.outcome == "unknown"
    assert observation.input is None
    assert "private fragment" not in repr(observation)


def test_anthropic_serialization_is_bounded_before_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    original = json.dumps

    def bounded(value: dict[str, str], **kwargs: Any) -> str:
        assert all(len(item) <= 4000 for item in value.values())
        assert "encrypted_content" not in value
        return original(value, **kwargs)

    monkeypatch.setattr("gateway.services.traces._native_tool_state.json.dumps", bounded)
    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    response = {
        "content": [
            {"type": "server_tool_use", "name": "web_search", "id": "search", "input": {"query": "q" * 100000}},
            {
                "type": "web_search_tool_result",
                "tool_use_id": "search",
                "content": [
                    {
                        "type": "web_search_result",
                        "title": "t" * 100000,
                        "url": "https://example.test",
                        "encrypted_content": "opaque" * 100000,
                    }
                ],
            },
        ]
    }
    [observation] = extractor.extract(response)
    assert observation.input is not None and len(observation.input) <= 4000
    assert json.loads(observation.input)["type"] == "search"
    # The one hit cannot fit, so no output is stored rather than one that reads as no hits.
    assert observation.output is None


@pytest.mark.parametrize("provider", sorted(_native_tools._FACTORIES))
def test_registered_extractor_stream_and_response_conformance(provider: str) -> None:
    extractor = NativeToolExtractors.for_provider(provider, limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    response = json.loads((FIXTURES / provider / "response.json").read_text())
    events = json.loads((FIXTURES / provider / "events.json").read_text())
    expected = extractor.extract(response)
    assert expected and all(observation.provider == provider for observation in expected)
    assert list(observation.ordinal for observation in expected) == list(range(len(expected)))
    assert extractor.extract(response) == expected
    accumulator = extractor.accumulator()
    assert accumulator is not extractor.accumulator()
    for event in [None, "unknown", *events, events[-1]]:
        accumulator.feed(event)
    assert accumulator.finalize() == expected
    unsupported_shapes: tuple[object, ...] = (None, [], "assistant prose", {"usage": {"searches": 1}})
    for unsupported in unsupported_shapes:
        assert extractor.extract(unsupported) == ()


def test_repeated_known_calls_do_not_use_the_next_rounds_remaining_capacity() -> None:
    collector = trace(capacity=3)
    capture = NativeToolCapture.for_provider("anthropic", trace=collector)
    assert capture is not None
    calls = [
        {"type": "server_tool_use", "name": "web_search", "id": identity} for identity in ("first", "second", "third")
    ]
    capture.observe({"content": calls[:1]})
    capture.observe({"content": calls})
    assert [observation.identity for observation in capture._pending] == ["first", "second", "third"]
    assert collector.dropped == 0


def test_anthropic_pairs_results_without_reordering_invocations() -> None:
    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    response = {
        "content": [
            {"type": "server_tool_use", "id": "second", "name": "web_search"},
            {"type": "server_tool_use", "id": "first", "name": "web_search"},
            {
                "type": "web_search_tool_result",
                "tool_use_id": "first",
                "content": [{"type": "web_search_result", "title": "First", "url": "https://first.example"}],
            },
            {
                "type": "web_search_tool_result",
                "tool_use_id": "second",
                "content": [
                    {
                        "type": "web_search_result",
                        "title": f"Second {index}",
                        "url": f"https://second.example/{index}",
                        "encrypted_content": "opaque-fixture",
                    }
                    for index in range(3)
                ],
            },
            {"type": "web_search_tool_result", "tool_use_id": "unpaired", "content": []},
        ]
    }
    observations = extractor.extract(response)
    assert [(item.identity, item.ordinal, item.outcome) for item in observations] == [
        ("second", 0, "ok"),
        ("first", 1, "ok"),
    ]
    assert observations[0].output is not None and len(json.loads(observations[0].output)) == 3
    assert observations[1].output is not None and json.loads(observations[1].output)[0]["title"] == "First"
    assert "opaque-fixture" not in repr(observations)


def test_anthropic_interleaved_rejected_events_keep_constant_state_and_one_drop() -> None:
    dropped: list[int] = []
    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(3, on_drop=dropped.append))
    assert extractor is not None
    accumulator = extractor.accumulator()
    for index in range(1000):
        for seen in (index, max(0, index - 1), max(0, index - 2)):
            accumulator.feed(
                {
                    "type": "content_block_start",
                    "index": seen,
                    "content_block": {
                        "type": "server_tool_use",
                        "id": f"search-{seen}",
                        "name": "web_search",
                        "input": {"query": "private query"},
                    },
                }
            )
            accumulator.feed(
                {
                    "type": "content_block_stop",
                    "index": seen,
                    "content_block": {"type": "server_tool_use", "id": f"search-{seen}", "name": "web_search"},
                }
            )
        state = vars(accumulator)["state"]
        assert len(state.rows) <= 3
        assert set(vars(state)) == {"provider", "limits", "capacity", "rows"}
        assert set(vars(accumulator)) == {"state", "_highest_index"}
        assert "private query" not in repr(state.rows)
    assert len(accumulator.finalize()) == 3
    assert sum(dropped) == 997


def test_anthropic_accepts_the_sdk_native_shapes() -> None:
    from any_llm.types.messages import MessageResponse, MessageStreamEvent
    from pydantic import TypeAdapter

    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    response = json.loads((FIXTURES / "anthropic" / "response.json").read_text())
    typed = MessageResponse.model_validate(
        {
            "id": "message-fixture",
            "type": "message",
            "role": "assistant",
            "model": "fixture",
            "usage": {"input_tokens": 1, "output_tokens": 1},
            "stop_reason": "end_turn",
            **response,
        }
    )
    adapter = TypeAdapter(MessageStreamEvent)
    accumulator = extractor.accumulator()
    for event in json.loads((FIXTURES / "anthropic" / "events.json").read_text()):
        accumulator.feed(adapter.validate_python(event))
    assert accumulator.finalize() == extractor.extract(typed) == extractor.extract(response)


@pytest.mark.parametrize(
    ("hits", "output"),
    [
        ([], "[]"),
        ([{"type": "web_search_result", "title": 1, "url": None}], None),
        ([{"type": "web_search_result", "title": "x" * 5000, "url": "https://example.test"}], None),
    ],
)
def test_anthropic_output_is_empty_only_for_an_empty_result(hits: list[object], output: str | None) -> None:
    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    response = json.loads((FIXTURES / "anthropic" / "response.json").read_text())
    result = next(block for block in response["content"] if block["type"] == "web_search_tool_result")
    result["content"] = hits
    [observation] = extractor.extract(response)
    assert observation.output == output


def _hit(title: str) -> dict[str, str]:
    return {"type": "web_search_result", "title": title, "url": "https://example.test"}


def _anthropic_output(hits: list[object]) -> str | None:
    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    response = json.loads((FIXTURES / "anthropic" / "response.json").read_text())
    result = next(block for block in response["content"] if block["type"] == "web_search_tool_result")
    result["content"] = hits
    [observation] = extractor.extract(response)
    return observation.output


def test_anthropic_output_skips_a_hit_too_large_for_the_room_left() -> None:
    output = _anthropic_output([_hit("x" * 4000), _hit("fits")])
    assert output is not None
    assert [hit["title"] for hit in json.loads(output)] == ["fits"]


def test_anthropic_output_fills_the_limit_exactly() -> None:
    first = json.dumps({"title": "a", "url": "https://example.test"}, ensure_ascii=False)
    overhead = len(json.dumps({"title": "", "url": "https://example.test"}, ensure_ascii=False))
    # "[" + first + "," + second + "]" is exactly the limit.
    title = "b" * (4000 - 3 - len(first) - overhead)
    output = _anthropic_output([_hit("a"), _hit(title)])
    assert output is not None and len(output) == 4000
    assert [hit["title"] for hit in json.loads(output)] == ["a", title]


def _anthropic_message() -> Any:
    from anthropic.types import Message

    response = json.loads((FIXTURES / "anthropic" / "response.json").read_text())
    return Message.model_validate(
        {
            "id": "message-fixture",
            "type": "message",
            "role": "assistant",
            "model": "fixture",
            "usage": {"input_tokens": 1, "output_tokens": 1},
            "stop_reason": "end_turn",
            "content": [*response["content"], {"type": "text", "text": "hi"}],
        }
    )


def _anthropic_chat_chunks() -> list[Any]:
    """The fixture stream as any-llm converts it for Chat Completions, one block state per stream."""
    from anthropic.types import RawMessageStreamEvent
    from any_llm.providers.anthropic.utils import _create_openai_chunk_from_anthropic_chunk
    from pydantic import TypeAdapter

    adapter: TypeAdapter[Any] = TypeAdapter(RawMessageStreamEvent)
    open_blocks: dict[int, Any] = {}
    return [
        _create_openai_chunk_from_anthropic_chunk(adapter.validate_python(event), "fixture", open_blocks)
        for event in json.loads((FIXTURES / "anthropic" / "events.json").read_text())
    ]


def test_anthropic_reads_server_blocks_any_llm_keeps_on_a_chat_completion() -> None:
    from any_llm.providers.anthropic.utils import _convert_response

    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    completion = _convert_response(_anthropic_message())
    expected = extractor.extract(json.loads((FIXTURES / "anthropic" / "response.json").read_text()))
    assert expected
    assert extractor.extract(completion) == expected
    assert extractor.extract(completion.model_dump()) == expected


def test_anthropic_reads_server_blocks_any_llm_streams_on_chat_chunks() -> None:
    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    chunks = _anthropic_chat_chunks()
    assert all(chunk.choices[0].delta.tool_calls is None for chunk in chunks if chunk.choices)
    accumulator = extractor.accumulator()
    for chunk in chunks:
        accumulator.feed(chunk)
        assert "discard-this-fixture" not in repr(vars(accumulator))
    expected = extractor.extract(json.loads((FIXTURES / "anthropic" / "response.json").read_text()))
    assert accumulator.finalize() == expected


def test_anthropic_chat_client_tool_calls_are_never_native_searches() -> None:
    from anthropic.types import Message
    from any_llm.providers.anthropic.utils import _convert_response

    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10))
    assert extractor is not None
    message = Message.model_validate(
        {
            "id": "message-fixture",
            "type": "message",
            "role": "assistant",
            "model": "fixture",
            "usage": {"input_tokens": 1, "output_tokens": 1},
            "stop_reason": "tool_use",
            "content": [{"type": "tool_use", "id": "client-call", "name": "web_search", "input": {"query": "q"}}],
        }
    )
    assert extractor.extract(_convert_response(message)) == ()


def _anthropic_fetch_response() -> Any:
    return json.loads((FIXTURES / "anthropic" / "web_fetch_response.json").read_text())


def test_anthropic_records_a_fetch_by_its_url_without_the_page_body() -> None:
    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    [observation] = extractor.extract(_anthropic_fetch_response())
    assert (
        observation.identity,
        observation.provider,
        observation.tool_name,
        observation.ordinal,
        observation.outcome,
    ) == ("fetch-fixture", "anthropic", "web_fetch", 0, "ok")
    assert observation.input is not None
    assert json.loads(observation.input) == {"type": "fetch", "url": "https://example.test/page"}
    assert observation.output is not None
    assert json.loads(observation.output) == [
        {"url": "https://example.test/page", "title": "Fixture page", "retrieved_at": "2026-01-01T00:00:00+00:00"}
    ]
    assert "discard-this-fixture" not in repr(observation)


@pytest.mark.parametrize(
    ("result", "outcome", "code"),
    [
        ({"type": "web_fetch_tool_result_error", "error_code": "url_not_accessible"}, "error", "url_not_accessible"),
        ({"type": "web_fetch_tool_result_error", "error_code": "private error prose"}, "error", None),
        (None, "unknown", None),
        ({"type": "unknown_result"}, "unknown", None),
    ],
)
def test_anthropic_fetch_outcome_comes_only_from_structured_results(
    result: object, outcome: str, code: str | None
) -> None:
    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10))
    assert extractor is not None
    response = {
        "content": [
            {"type": "server_tool_use", "name": "web_fetch", "id": "fetch"},
            {"type": "web_fetch_tool_result", "tool_use_id": "fetch", "content": result},
        ]
    }
    [observation] = extractor.extract(response)
    assert observation.outcome == outcome
    assert observation.error_code == code


def test_anthropic_fetch_stream_matches_the_response_without_keeping_partial_input_or_the_page_body() -> None:
    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    accumulator = extractor.accumulator()
    events = json.loads((FIXTURES / "anthropic" / "web_fetch_events.json").read_text())
    for event in [*events, events[-2], events[-1]]:
        accumulator.feed(event)
        assert "partial_json" not in repr(vars(accumulator))
        assert "discard-this-fixture" not in repr(vars(accumulator))
    expected = extractor.extract(_anthropic_fetch_response())
    assert expected
    assert accumulator.finalize() == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("capacity", [0, 3])
async def test_saturated_anthropic_fetch_stream_counts_repeated_start_and_stop_once(capacity: int) -> None:
    collector = trace(capacity=capacity)
    capture = NativeToolCapture.for_provider("anthropic", trace=collector)
    assert capture is not None

    async def events() -> AsyncIterator[object]:
        for index in range(10):
            block = {"type": "server_tool_use", "name": "web_fetch", "id": f"fetch-{index}"}
            for _ in range(10):
                yield {"type": "content_block_start", "index": index, "content_block": block}
                yield {"type": "content_block_stop", "index": index, "content_block": block}

    async for _ in capture.stream(events()):
        pass
    assert len(capture._pending) == capacity
    assert collector.dropped == 10 - capacity


def _anthropic_fetch_message() -> Any:
    from anthropic.types import Message

    return Message.model_validate(
        {
            "id": "message-fixture",
            "type": "message",
            "role": "assistant",
            "model": "fixture",
            "usage": {
                "input_tokens": 1,
                "output_tokens": 1,
                "server_tool_use": {"web_search_requests": 0, "web_fetch_requests": 1},
            },
            "stop_reason": "end_turn",
            "content": [*_anthropic_fetch_response()["content"], {"type": "text", "text": "hi"}],
        }
    )


def test_anthropic_fetch_accepts_the_sdk_native_shapes() -> None:
    from any_llm.types.messages import MessageResponse, MessageStreamEvent
    from pydantic import TypeAdapter

    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    expected = extractor.extract(_anthropic_fetch_response())
    assert expected
    typed = MessageResponse.model_validate(_anthropic_fetch_message().model_dump())
    adapter = TypeAdapter(MessageStreamEvent)
    accumulator = extractor.accumulator()
    for event in json.loads((FIXTURES / "anthropic" / "web_fetch_events.json").read_text()):
        accumulator.feed(adapter.validate_python(event))
    assert accumulator.finalize() == extractor.extract(typed) == expected


def test_anthropic_reads_fetch_blocks_any_llm_keeps_on_chat_completions() -> None:
    from anthropic.types import RawMessageStreamEvent
    from any_llm.providers.anthropic.utils import _convert_response, _create_openai_chunk_from_anthropic_chunk
    from pydantic import TypeAdapter

    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    expected = extractor.extract(_anthropic_fetch_response())
    assert expected
    completion = _convert_response(_anthropic_fetch_message())
    assert extractor.extract(completion) == extractor.extract(completion.model_dump()) == expected
    adapter: TypeAdapter[Any] = TypeAdapter(RawMessageStreamEvent)
    open_blocks: dict[int, Any] = {}
    accumulator = extractor.accumulator()
    for event in json.loads((FIXTURES / "anthropic" / "web_fetch_events.json").read_text()):
        chunk = _create_openai_chunk_from_anthropic_chunk(adapter.validate_python(event), "fixture", open_blocks)
        assert not chunk.choices or chunk.choices[0].delta.tool_calls is None
        accumulator.feed(chunk)
        assert "discard-this-fixture" not in repr(vars(accumulator))
    assert accumulator.finalize() == expected


@pytest.mark.parametrize(("keep_input", "keep_output"), [(False, False), (True, False), (True, True)])
def test_anthropic_fetch_retains_only_permitted_content(keep_input: bool, keep_output: bool) -> None:
    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, keep_input, keep_output))
    assert extractor is not None
    [observation] = extractor.extract(_anthropic_fetch_response())
    assert (observation.input is not None) == keep_input
    assert (observation.output is not None) == keep_output
    if not keep_input and not keep_output:
        assert "example.test" not in repr(observation)


def test_anthropic_fetches_otari_ran_are_not_provider_fetches() -> None:
    collector = trace(capacity=2)
    capture = NativeToolCapture.for_provider("anthropic", trace=collector)
    assert capture is not None
    response = _anthropic_fetch_response()
    gateway = json.loads(json.dumps(response["content"]))
    gateway[0]["id"] = gateway[1]["tool_use_id"] = "otari_srvtoolu_fixture"
    capture.observe({"content": [*gateway, *response["content"]]})
    [observation] = capture._pending
    assert (observation.identity, observation.tool_name, observation.ordinal) == ("fetch-fixture", "web_fetch", 0)
    capture.bind("attempt")
    model(collector)
    assert len([span for span in finish(collector) if span.tool_type == "provider"]) == 1
    assert collector.dropped == 0


def test_anthropic_fetch_error_keeps_its_code_and_url_but_no_output() -> None:
    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    response = json.loads((FIXTURES / "anthropic" / "web_fetch_error_response.json").read_text())
    [observation] = extractor.extract(response)
    assert (observation.tool_name, observation.outcome, observation.error_code) == (
        "web_fetch",
        "error",
        "url_not_accessible",
    )
    assert observation.input is not None
    assert json.loads(observation.input) == {"type": "fetch", "url": "https://example.test/missing"}
    assert observation.output is None


def _anthropic_code_response() -> Any:
    return json.loads((FIXTURES / "anthropic" / "code_execution_response.json").read_text())


def test_anthropic_records_a_bash_execution_with_its_command_and_output() -> None:
    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    [observation] = extractor.extract(_anthropic_code_response())
    assert (
        observation.identity,
        observation.provider,
        observation.tool_name,
        observation.ordinal,
        observation.outcome,
    ) == ("bash-fixture", "anthropic", "bash_code_execution", 0, "ok")
    assert observation.input is not None
    assert json.loads(observation.input) == {
        "type": "bash",
        "command": 'python -c "print(sum(i * i for i in range(100)))"',
    }
    assert observation.output is not None
    assert json.loads(observation.output) == {"return_code": 0, "stderr": "", "stdout": "328350\n"}
    assert "discard-this-fixture" not in repr(observation)


def test_anthropic_bash_output_keeps_the_head_of_a_long_stdout_within_the_limit() -> None:
    from gateway.types.traces import SPAN_CONTENT_MAX_LENGTH

    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    response = _anthropic_code_response()
    response["content"][1]["content"].update(stdout="line\n" * 5000, stderr="warning\n")
    [observation] = extractor.extract(response)
    assert observation.output is not None
    assert len(observation.output) <= SPAN_CONTENT_MAX_LENGTH
    output = json.loads(observation.output)
    assert (output["return_code"], output["stderr"]) == (0, "warning\n")
    assert output["stdout"].startswith("line\nline\n")
    assert len(observation.output) > SPAN_CONTENT_MAX_LENGTH * 3 // 4


def test_anthropic_records_text_editor_executions_by_command() -> None:
    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    response = json.loads((FIXTURES / "anthropic" / "text_editor_code_execution_response.json").read_text())
    observations = extractor.extract(response)
    assert [(o.identity, o.tool_name, o.ordinal, o.outcome) for o in observations] == [
        ("create-fixture", "text_editor_code_execution", 0, "ok"),
        ("replace-fixture", "text_editor_code_execution", 1, "ok"),
        ("view-fixture", "text_editor_code_execution", 2, "ok"),
    ]
    assert [json.loads(o.input or "null") for o in observations] == [
        {"type": "text_editor", "command": "create", "path": "fixture.py", "file_text": "print('fixture')\n"},
        {
            "type": "text_editor",
            "command": "str_replace",
            "path": "fixture.py",
            "old_str": "'fixture'",
            "new_str": "'changed'",
        },
        {"type": "text_editor", "command": "view", "path": "fixture.py"},
    ]
    assert [json.loads(o.output or "null") for o in observations] == [
        {"is_file_update": False},
        {
            "old_start": 1,
            "old_lines": 1,
            "new_start": 1,
            "new_lines": 1,
            "lines": ["-print('fixture')", "+print('changed')"],
        },
        {"file_type": "text", "num_lines": 1, "start_line": 1, "total_lines": 1, "content": "print('changed')\n"},
    ]


def test_anthropic_code_execution_errors_keep_their_codes_and_input_but_no_output_or_message() -> None:
    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    response = json.loads((FIXTURES / "anthropic" / "code_execution_error_response.json").read_text())
    observations = extractor.extract(response)
    assert [(o.tool_name, o.outcome, o.error_code, o.output) for o in observations] == [
        ("bash_code_execution", "error", "unavailable", None),
        ("text_editor_code_execution", "error", "file_not_found", None),
    ]
    assert [json.loads(o.input or "null") for o in observations] == [
        {"type": "bash", "command": "sleep 600"},
        {"type": "text_editor", "command": "view", "path": "missing.py"},
    ]
    assert "discard-this-fixture" not in repr(observations)


def test_anthropic_code_execution_stream_matches_the_response_without_keeping_partial_input_or_file_ids() -> None:
    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    accumulator = extractor.accumulator()
    events = json.loads((FIXTURES / "anthropic" / "code_execution_events.json").read_text())
    for event in [*events, events[-3], events[-2]]:
        accumulator.feed(event)
        assert "partial_json" not in repr(vars(accumulator))
        assert "discard-this-fixture" not in repr(vars(accumulator))
    expected = extractor.extract(_anthropic_code_response())
    assert expected
    assert accumulator.finalize() == expected


def _anthropic_code_message(name: str) -> Any:
    from anthropic.types import Message

    return Message.model_validate(
        {
            "id": "message-fixture",
            "type": "message",
            "role": "assistant",
            "model": "fixture",
            "usage": {"input_tokens": 1, "output_tokens": 1},
            "stop_reason": "end_turn",
            "content": [
                *json.loads((FIXTURES / "anthropic" / name).read_text())["content"],
                {"type": "text", "text": "hi"},
            ],
        }
    )


@pytest.mark.parametrize(
    "name",
    ["code_execution_response.json", "text_editor_code_execution_response.json", "code_execution_error_response.json"],
)
def test_anthropic_code_execution_accepts_the_sdk_and_any_llm_shapes(name: str) -> None:
    from any_llm.providers.anthropic.utils import _convert_response
    from any_llm.types.messages import MessageResponse

    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    expected = extractor.extract(json.loads((FIXTURES / "anthropic" / name).read_text()))
    assert expected
    message = _anthropic_code_message(name)
    assert extractor.extract(message) == expected
    assert extractor.extract(MessageResponse.model_validate(message.model_dump())) == expected
    completion = _convert_response(message)
    assert extractor.extract(completion) == extractor.extract(completion.model_dump()) == expected


def test_anthropic_code_execution_stream_accepts_the_sdk_and_any_llm_shapes() -> None:
    from anthropic.types import RawMessageStreamEvent
    from any_llm.providers.anthropic.utils import _create_openai_chunk_from_anthropic_chunk
    from any_llm.types.messages import MessageStreamEvent
    from pydantic import TypeAdapter

    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    expected = extractor.extract(_anthropic_code_response())
    events = json.loads((FIXTURES / "anthropic" / "code_execution_events.json").read_text())
    typed = extractor.accumulator()
    for event in events:
        typed.feed(TypeAdapter(MessageStreamEvent).validate_python(event))
    assert typed.finalize() == expected
    raw: TypeAdapter[Any] = TypeAdapter(RawMessageStreamEvent)
    open_blocks: dict[int, Any] = {}
    chat = extractor.accumulator()
    for event in events:
        chunk = _create_openai_chunk_from_anthropic_chunk(raw.validate_python(event), "fixture", open_blocks)
        assert not chunk.choices or chunk.choices[0].delta.tool_calls is None
        chat.feed(chunk)
    assert chat.finalize() == expected


def test_anthropic_code_otari_ran_is_not_provider_code_execution() -> None:
    from gateway.services.sandbox_backend import CodeExecution
    from gateway.services.tools._code_execution_messages import _execution_blocks

    collector = trace(capacity=4)
    capture = NativeToolCapture.for_provider("anthropic", trace=collector)
    assert capture is not None
    response = _anthropic_code_response()
    gateway = json.loads(json.dumps(response["content"]))
    gateway[0]["id"] = gateway[1]["tool_use_id"] = "otari_srvtoolu_fixture"
    sandbox = [block.model_dump() for block in _execution_blocks(CodeExecution(code="print(1)", result=None))]
    capture.observe({"content": [*sandbox, *gateway, *response["content"]]})
    [observation] = capture._pending
    assert (observation.identity, observation.tool_name, observation.ordinal) == (
        "bash-fixture",
        "bash_code_execution",
        0,
    )
    capture.bind("attempt")
    model(collector)
    assert len([span for span in finish(collector) if span.tool_type == "provider"]) == 1
    assert collector.dropped == 0


@pytest.mark.parametrize(("keep_input", "keep_output"), [(False, False), (True, False), (True, True)])
def test_anthropic_code_execution_retains_only_permitted_content(keep_input: bool, keep_output: bool) -> None:
    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, keep_input, keep_output))
    assert extractor is not None
    [observation] = extractor.extract(_anthropic_code_response())
    assert (observation.input is not None) == keep_input
    assert (observation.output is not None) == keep_output
    if not keep_input and not keep_output:
        assert "328350" not in repr(observation) and "range(100)" not in repr(observation)


def _openai_code_response() -> Any:
    return json.loads((FIXTURES / "openai" / "code_interpreter_response.json").read_text())


def test_openai_records_a_code_interpreter_call_with_its_code_and_outputs() -> None:
    extractor = NativeToolExtractors.for_provider("openai", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    [observation] = extractor.extract(_openai_code_response())
    assert (
        observation.identity,
        observation.provider,
        observation.tool_name,
        observation.ordinal,
        observation.outcome,
    ) == ("ci-fixture", "openai", "code_interpreter", 0, "ok")
    assert observation.input is not None
    assert json.loads(observation.input) == {"type": "python", "code": "print(sum(i * i for i in range(100)))"}
    assert observation.output is not None
    assert json.loads(observation.output) == {"images": ["https://example.test/fixture.png"], "logs": ["328350\n"]}
    assert "discard-this-fixture" not in repr(observation)


@pytest.mark.parametrize(
    ("status", "outcome"),
    [("completed", "ok"), ("failed", "error"), ("incomplete", "unknown"), ("interpreting", "unknown")],
)
def test_openai_code_interpreter_outcome_comes_from_its_status(status: str, outcome: str) -> None:
    extractor = NativeToolExtractors.for_provider("openai", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    [observation] = extractor.extract(
        {"output": [{"type": "code_interpreter_call", "id": "ci", "status": status, "code": "1", "outputs": None}]}
    )
    assert (observation.outcome, observation.error_code, observation.output) == (outcome, None, None)


def test_openai_code_interpreter_stream_matches_the_response_without_keeping_code_deltas() -> None:
    extractor = NativeToolExtractors.for_provider("openai", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    accumulator = extractor.accumulator()
    events = json.loads((FIXTURES / "openai" / "code_interpreter_events.json").read_text())
    done = next(
        index for index, event in enumerate(events) if event["type"] == "response.code_interpreter_call_code.done"
    )
    for event in events[:done]:
        accumulator.feed(event)
        assert "range(100" not in repr(vars(accumulator)["state"].rows)
    for event in events[done:]:
        accumulator.feed(event)
    expected = extractor.extract(_openai_code_response())
    assert expected
    assert accumulator.finalize() == expected


def test_openai_code_interpreter_events_alone_are_invocation_evidence() -> None:
    extractor = NativeToolExtractors.for_provider("openai", limits=NativeToolLimits(10))
    assert extractor is not None
    accumulator = extractor.accumulator()
    for kind in ("in_progress", "interpreting", "completed", "completed"):
        accumulator.feed({"type": f"response.code_interpreter_call.{kind}", "output_index": 0, "item_id": "ci"})
    [observation] = accumulator.finalize()
    assert (observation.identity, observation.tool_name, observation.outcome) == ("ci", "code_interpreter", "ok")


def test_openai_code_interpreter_accepts_the_sdk_native_shapes() -> None:
    from any_llm.types.responses import Response, ResponseStreamEvent
    from pydantic import TypeAdapter
    from test_mcp_loop_responses import _response

    extractor = NativeToolExtractors.for_provider("openai", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    base = _response().model_dump()
    response = {**base, **_openai_code_response()}
    typed = Response.model_validate(response)
    adapter: TypeAdapter[ResponseStreamEvent] = TypeAdapter(ResponseStreamEvent)
    accumulator = extractor.accumulator()
    for event in json.loads((FIXTURES / "openai" / "code_interpreter_events.json").read_text()):
        if "response" in event:
            event["response"] = {**base, **event["response"]}
        accumulator.feed(adapter.validate_python(event))
    assert accumulator.finalize() == extractor.extract(typed) == extractor.extract(response)
    assert extractor.extract(typed)


def test_openai_code_otari_ran_is_not_provider_code_execution() -> None:
    from gateway.services.sandbox_backend import CodeExecution
    from gateway.services.tools._code_execution_responses import _code_interpreter_call_item

    collector = trace(capacity=4)
    capture = NativeToolCapture.for_provider("openai", trace=collector)
    assert capture is not None
    sandbox = _code_interpreter_call_item(CodeExecution(code="print(1)", result=None), "container").model_dump()
    capture.observe({"output": [sandbox, *_openai_code_response()["output"]]})
    [observation] = capture._pending
    assert (observation.identity, observation.tool_name, observation.ordinal) == ("ci-fixture", "code_interpreter", 0)
    capture.bind("attempt")
    model(collector)
    assert len([span for span in finish(collector) if span.tool_type == "provider"]) == 1
    assert collector.dropped == 0


def _anthropic_python_response() -> Any:
    return json.loads((FIXTURES / "anthropic" / "code_execution_20250522_response.json").read_text())


def test_anthropic_records_a_python_execution_from_the_original_code_execution_tool() -> None:
    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    [observation] = extractor.extract(_anthropic_python_response())
    assert (observation.identity, observation.tool_name, observation.outcome) == (
        "python-fixture",
        "code_execution",
        "ok",
    )
    assert observation.input is not None
    assert json.loads(observation.input) == {"type": "python", "code": "print(sum(i * i for i in range(100)))"}
    assert observation.output is not None
    assert json.loads(observation.output) == {"return_code": 0, "stderr": "", "stdout": "328350\n"}
    assert "discard-this-fixture" not in repr(observation)


@pytest.mark.parametrize(
    ("content", "outcome", "code", "output"),
    [
        (
            {
                "type": "encrypted_code_execution_result",
                "encrypted_stdout": "discard-this-fixture",
                "stderr": "warning\n",
                "return_code": 1,
                "content": [],
            },
            "ok",
            None,
            {"return_code": 1, "stderr": "warning\n"},
        ),
        (
            {"type": "code_execution_tool_result_error", "error_code": "execution_time_exceeded"},
            "error",
            "execution_time_exceeded",
            None,
        ),
    ],
)
def test_anthropic_python_execution_keeps_no_encrypted_stdout_and_maps_errors(
    content: object, outcome: str, code: str | None, output: object
) -> None:
    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    response = _anthropic_python_response()
    response["content"][1]["content"] = content
    [observation] = extractor.extract(response)
    assert (observation.outcome, observation.error_code) == (outcome, code)
    assert (json.loads(observation.output) if observation.output else None) == output
    assert "discard-this-fixture" not in repr(observation)


def test_anthropic_python_execution_accepts_the_sdk_and_any_llm_shapes() -> None:
    from any_llm.providers.anthropic.utils import _convert_response
    from any_llm.types.messages import MessageResponse

    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    expected = extractor.extract(_anthropic_python_response())
    assert expected
    message = _anthropic_code_message("code_execution_20250522_response.json")
    assert extractor.extract(MessageResponse.model_validate(message.model_dump())) == expected
    assert extractor.extract(_convert_response(message)) == expected


@pytest.mark.parametrize(
    ("stop_before", "code"),
    [
        ("response.output_item.done", "print(sum(i * i for i in range(100)))"),
        ("response.code_interpreter_call_code.done", None),
    ],
)
def test_openai_interrupted_code_interpreter_stream_keeps_only_complete_code(
    stop_before: str, code: str | None
) -> None:
    extractor = NativeToolExtractors.for_provider("openai", limits=NativeToolLimits(10, True, True))
    assert extractor is not None
    accumulator = extractor.accumulator()
    events = json.loads((FIXTURES / "openai" / "code_interpreter_events.json").read_text())
    for event in events[: next(index for index, event in enumerate(events) if event["type"] == stop_before)]:
        accumulator.feed(event)
    [observation] = accumulator.finalize()
    assert (json.loads(observation.input)["code"] if observation.input else None) == code
