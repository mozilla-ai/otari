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
    assert observation.input == "fixture query"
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


@pytest.mark.parametrize(("keep_input", "keep_output"), [(False, False), (True, False), (True, True)])
def test_anthropic_retains_only_permitted_content(keep_input: bool, keep_output: bool) -> None:
    extractor = NativeToolExtractors.for_provider("anthropic", limits=NativeToolLimits(10, keep_input, keep_output))
    assert extractor is not None
    accumulator = extractor.accumulator()
    for event in json.loads((FIXTURES / "anthropic" / "events.json").read_text()):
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


@pytest.mark.parametrize("identity", [None, "", "  ", "a" * 513, "otari_ws_fixture", "otari_srvtoolu_fixture"])
def test_anthropic_unusable_and_gateway_identities_do_not_consume_capacity(identity: object) -> None:
    collector = trace(capacity=2)
    capture = NativeToolCapture.for_provider("anthropic", trace=collector)
    assert capture is not None
    capture.observe(
        {
            "content": [
                {"type": "server_tool_use", "name": "web_search", "id": identity},
                {"type": "server_tool_use", "name": "web_search", "id": "real"},
            ]
        }
    )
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
                {"type": "server_tool_use", "id": "fetch", "name": "web_fetch"},
                {"type": "tool_use", "id": "function", "name": "web_search"},
            ]
        },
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
    assert observation.input is not None and len(observation.input) == 4000
    assert observation.output is not None and len(observation.output) <= 4000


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
