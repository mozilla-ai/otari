from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta, timezone

import pytest

from gateway.api.routes import (
    audio,
    batches,
    chat,
    embeddings,
    images,
    messages,
    moderations,
    rerank,
    responses,
    videos,
)
from gateway.api.routes._pipeline import _elapsed_ms
from gateway.core.sql import utc_iso
from gateway.schemas.usage_and_telemetry import RoutingPlanRecord, read_routing_plan
from gateway.services.usage_and_telemetry import error_class_for

PLAN = {
    "declined": "caller sent Otari-Router: off",
    "dropped": [{"selector": "openai:gpt-5", "reason": "not_allowed", "detail": "is not in allowed_models"}],
}


def test_elapsed_ms_none_start_returns_none() -> None:
    assert _elapsed_ms(None) is None


def test_elapsed_ms_returns_non_negative_int() -> None:
    started = time.monotonic()
    result = _elapsed_ms(started)
    assert isinstance(result, int)
    assert result >= 0


def test_elapsed_ms_grows_with_elapsed_time() -> None:
    now = time.monotonic()
    recent = _elapsed_ms(now)
    older = _elapsed_ms(now - 0.05)
    assert recent is not None and older is not None
    assert older >= recent
    assert older >= 50


def test_utc_iso_treats_naive_datetime_as_utc() -> None:
    assert utc_iso(datetime(2026, 7, 23, 12, 0, 0)) == "2026-07-23T12:00:00+00:00"  # noqa: DTZ001


def test_utc_iso_leaves_aware_utc_unchanged() -> None:
    value = datetime(2026, 7, 23, 12, 0, 0, tzinfo=UTC)
    assert utc_iso(value) == value.isoformat() == "2026-07-23T12:00:00+00:00"


def test_utc_iso_preserves_nonutc_offset() -> None:
    value = datetime(2026, 7, 23, 8, 0, 0, tzinfo=timezone(timedelta(hours=-4)))
    assert utc_iso(value) == "2026-07-23T08:00:00-04:00"


def test_usage_endpoint_labels_keep_their_historical_values() -> None:
    assert chat.USAGE_ENDPOINT == "/v1/chat/completions"
    assert messages.USAGE_ENDPOINT == "/v1/messages"
    assert responses.USAGE_ENDPOINT == "/v1/responses"
    assert embeddings.USAGE_ENDPOINT == "/v1/embeddings"
    assert audio.USAGE_ENDPOINT_TRANSCRIPTIONS == "/v1/audio/transcriptions"
    assert audio.USAGE_ENDPOINT_SPEECH == "/v1/audio/speech"
    assert rerank.USAGE_ENDPOINT == "/v1/rerank"
    assert moderations.USAGE_ENDPOINT == "/v1/moderations"
    assert images.USAGE_ENDPOINT == "/v1/images/generations"
    assert images.USAGE_ENDPOINT_EDITS == "/v1/images/edits"
    assert batches.USAGE_ENDPOINT == "/v1/batches"
    assert batches.USAGE_ENDPOINT_RESULTS == "/v1/batches/results"
    assert videos.USAGE_ENDPOINT == "/v1/videos"
    assert videos.USAGE_ENDPOINT_COMPLETED == "/v1/videos/completed"


def test_a_stored_plan_comes_back_as_its_own_shape() -> None:
    plan = read_routing_plan(PLAN)
    assert plan is not None
    assert plan.declined == "caller sent Otari-Router: off"
    assert [(item.selector, item.reason) for item in plan.dropped] == [("openai:gpt-5", "not_allowed")]


def test_no_stored_plan_is_no_plan() -> None:
    assert read_routing_plan(None) is None
    assert read_routing_plan({}) is None


def test_an_unreadable_plan_renders_as_absent() -> None:
    assert read_routing_plan({"dropped": "not a list"}) is None
    assert read_routing_plan({"dropped": [{"reason": "not_allowed"}]}) is None


def test_the_round_trip_the_writer_does_parses() -> None:
    stored = RoutingPlanRecord.model_validate(PLAN).model_dump(exclude_none=True)
    assert read_routing_plan(stored) == read_routing_plan(PLAN)


@pytest.mark.parametrize(
    ("status_code", "expected"),
    [
        (402, "pricing"),
        (429, "rate_limit"),
        (401, "auth"),
        (403, "auth"),
        (407, "auth"),
        (400, "client_error"),
        (404, "client_error"),
        (422, "client_error"),
        (500, "provider_error"),
        (502, "provider_error"),
        (504, "provider_error"),
        (529, "provider_error"),
    ],
)
def test_status_codes_map_to_their_display_class(status_code: int, expected: str) -> None:
    assert error_class_for(status_code) == expected


def test_missing_code_is_unknown() -> None:
    assert error_class_for(None) == "unknown"


@pytest.mark.parametrize("status_code", [0, 200, 302, 600, 999])
def test_out_of_range_codes_are_unknown(status_code: int) -> None:
    assert error_class_for(status_code) == "unknown"
