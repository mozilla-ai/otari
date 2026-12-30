"""Integration tests for the OTLP receiver (POST /v1/logs and /v1/traces).

Coding agents export OpenTelemetry to Otari; the receiver maps their usage onto the
external-usage ingestion path. Claude Code posts ``api_request`` log events, Codex
posts ``codex.sse_event`` / ``codex.api_request`` log events (both with OpenAI-shaped
token counts, verified against a real captured Codex export), and generically
instrumented apps post GenAI-convention spans. The Codex/GenAI attribute names and
token semantics here mirror payloads captured from the real clients.
"""

import base64
import gzip
import json
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, cast

import pytest
from fastapi import FastAPI, HTTPException, status
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session
from starlette.requests import Request

from gateway.api.deps import NoSessionOwners, build_trace_service
from gateway.api.routes import otlp as otlp_routes
from gateway.core.config import API_ROOT
from gateway.core.unit_of_work import create_unit_of_work
from gateway.models.api_keys import APIKey
from gateway.models.tenancy import OrganizationMember, Workspace
from gateway.models.tenancy import User as TenancyUser
from gateway.models.traces import TraceContentBarrier, TraceSpan
from gateway.models.usage import UsageLog
from gateway.models.users import User
from gateway.services.traces import _otlp as trace_otlp

from .conftest import ALL_KEY_SCOPES


def _usd(tokens: int, rate_per_million: str) -> Decimal:
    """One meter's exact charge, the way the cost core computes it."""
    return Decimal(tokens) * Decimal(rate_per_million) / Decimal(1_000_000)


_PATH = "/otlp/v1/logs"


def _attr(key: str, value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"key": key, "value": {"boolValue": value}}
    if isinstance(value, int):
        return {"key": key, "value": {"intValue": str(value)}}  # OTLP/JSON encodes int64 as string
    return {"key": key, "value": {"stringValue": str(value)}}


def _api_request_record(source_event_id: str = "req_011CgBfeQi6uhNCE3aH5jmr3", **over: Any) -> dict[str, Any]:
    attrs = {
        "event.name": "api_request",
        "event.timestamp": "2026-07-22T12:00:00.000Z",
        "model": "claude-opus-4-8",
        "input_tokens": 1200,
        "output_tokens": 450,
        "cache_read_tokens": 8000,
        "cache_creation_tokens": 1024,
        "duration_ms": 1198,
        "request_id": source_event_id,
        "session.id": "2c92f0a0-773f-41f2-8703-1ab0a6a2065b",
        "user.email": "nathan@example.com",  # present but must never be persisted
        **over,
    }
    return {
        "timeUnixNano": "1784000000000000000",
        "body": {"stringValue": "api_request"},
        "attributes": [_attr(k, v) for k, v in attrs.items()],
    }


def _otlp(*records: dict[str, Any]) -> dict[str, Any]:
    return {"resourceLogs": [{"scopeLogs": [{"logRecords": list(records)}]}]}


def _exempt_key(client: TestClient, master_key_header: dict[str, str], user_id: str = "alice") -> dict[str, str]:
    client.post(f"{API_ROOT}/users", json={"user_id": user_id}, headers=master_key_header)
    resp = client.post(
        f"{API_ROOT}/keys",
        json={"scopes": ALL_KEY_SCOPES, "key_name": "cc-otlp", "user_id": user_id, "exclude_from_budget": True},
        headers=master_key_header,
    )
    assert resp.status_code == 200, resp.text
    return {"Otari-Key": f"Bearer {resp.json()['key']}"}


def _seed_pricing(client: TestClient, master_key_header: dict[str, str]) -> None:
    resp = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "anthropic:claude-opus-4-8",
            "input_price_per_million": 15.0,
            "output_price_per_million": 75.0,
            "cache_read_price_per_million": 1.5,
            "cache_write_price_per_million": 18.75,
            "effective_at": "2020-01-01T00:00:00Z",
        },
        headers=master_key_header,
    )
    assert resp.status_code == 200, resp.text


def test_otlp_api_request_is_ingested_and_priced(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    headers = _exempt_key(client, master_key_header)
    _seed_pricing(client, master_key_header)

    resp = client.post(_PATH, json=_otlp(_api_request_record()), headers=headers)
    assert resp.status_code == 200, resp.text

    row = db_session.query(UsageLog).filter(UsageLog.source_event_id == "req_011CgBfeQi6uhNCE3aH5jmr3").one()
    assert row.source == "claude_code"
    assert row.user_id == "alice"
    assert row.api_key_id is not None
    assert row.counts_toward_budget is False
    assert row.model == "claude-opus-4-8"
    assert row.prompt_tokens == 1200 and row.completion_tokens == 450 and row.cache_read_tokens == 8000
    # The api_request event carries no 5m/1h split, so cache creation stays in the base
    # bucket and is priced at the 5m rate rather than the dearer 1h one.
    assert row.cache_write_tokens == 1024 and row.cache_write_1h_tokens == 0
    assert row.billing_meters is not None
    assert row.billing_meters["cache_write_tokens"] == 1024
    assert row.billing_meters["cache_write_1h_tokens"] == 0
    # Otari prices at its own configured rates (Claude Code's cost_usd is ignored):
    # 1200 fresh input + 450 output + 8000 cache read + 1024 cache writes at the 5m rate.
    expected = _usd(1200, "15") + _usd(450, "75") + _usd(8000, "1.5") + _usd(1024, "18.75")
    assert row.cost == expected
    # The email attribute present in the OTLP record must never be persisted.
    assert "example.com" not in (row.source_label or "")

    user = db_session.query(User).filter(User.user_id == "alice").one()
    assert float(user.spend) == 0.0  # imports never touch spend


def test_otlp_ignores_non_api_request_records(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """Prompts, tool results, and metrics carry no billable usage and are skipped."""
    headers = _exempt_key(client, master_key_header)
    prompt_record = {
        "body": {"stringValue": "user_prompt"},
        "attributes": [_attr("event.name", "user_prompt"), _attr("prompt", "secret user text")],
    }
    resp = client.post(_PATH, json=_otlp(prompt_record), headers=headers)
    assert resp.status_code == 200
    assert db_session.query(UsageLog).filter(UsageLog.source == "claude_code").count() == 0


def test_otlp_idempotent(client: TestClient, master_key_header: dict[str, str], db_session: Session) -> None:
    headers = _exempt_key(client, master_key_header)
    _seed_pricing(client, master_key_header)
    client.post(_PATH, json=_otlp(_api_request_record("req_dup")), headers=headers)
    client.post(_PATH, json=_otlp(_api_request_record("req_dup")), headers=headers)
    assert db_session.query(UsageLog).filter(UsageLog.source_event_id == "req_dup").count() == 1


def test_otlp_replay_held_by_an_uncommitted_write_gets_a_retryable_503(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """A replay colliding with a write still in flight gives up on the lock and asks for a retry.

    The uncommitted delete stands in for a concurrent import of the same event: an
    insert of that key has to wait to learn whether it commits. Unbounded, the wait
    held a pooled connection for the whole statement timeout, and the 500 it ended
    in made the exporter drop the batch.
    """
    headers = _exempt_key(client, master_key_header)
    _seed_pricing(client, master_key_header)
    assert client.post(_PATH, json=_otlp(_api_request_record("req_held")), headers=headers).status_code == 200

    db_session.query(UsageLog).filter(UsageLog.source_event_id == "req_held").delete()
    db_session.flush()
    try:
        started = time.monotonic()
        held = client.post(_PATH, json=_otlp(_api_request_record("req_held")), headers=headers)
        waited = time.monotonic() - started
    finally:
        db_session.rollback()

    assert held.status_code == 503, held.text
    assert held.headers["Retry-After"] == "2"
    assert waited < 10
    retried = client.post(_PATH, json=_otlp(_api_request_record("req_held")), headers=headers)
    assert retried.status_code == 200
    assert db_session.query(UsageLog).filter(UsageLog.source_event_id == "req_held").count() == 1


def test_otlp_requires_exempt_key(client: TestClient, master_key_header: dict[str, str]) -> None:
    client.post(f"{API_ROOT}/users", json={"user_id": "bob"}, headers=master_key_header)
    key = client.post(
        f"{API_ROOT}/keys",
        json={"scopes": ALL_KEY_SCOPES, "key_name": "budgeted", "user_id": "bob", "exclude_from_budget": False},
        headers=master_key_header,
    ).json()["key"]
    resp = client.post(_PATH, json=_otlp(_api_request_record()), headers={"Otari-Key": f"Bearer {key}"})
    assert resp.status_code == 403


def test_otlp_rejects_garbage_protobuf(client: TestClient, master_key_header: dict[str, str]) -> None:
    headers = {**_exempt_key(client, master_key_header), "Content-Type": "application/x-protobuf"}
    resp = client.post(_PATH, content=b"\xff\xfe\x01", headers=headers)
    assert resp.status_code == 400


def test_otlp_rejects_unknown_content_type(client: TestClient, master_key_header: dict[str, str]) -> None:
    headers = {**_exempt_key(client, master_key_header), "Content-Type": "text/plain"}
    resp = client.post(_PATH, content=b"hi", headers=headers)
    assert resp.status_code == 415


def _span_record(**over: Any) -> dict[str, Any]:
    """An OTLP/JSON span carrying GenAI semantic-convention attributes."""
    attrs = {
        "gen_ai.provider.name": "openai",
        "gen_ai.request.model": "gpt-4o",
        "gen_ai.usage.input_tokens": 1000,
        "gen_ai.usage.output_tokens": 50,
        "gen_ai.usage.cache_read_tokens": 200,
        "gen_ai.response.id": "resp_gen_ai_1",
        "otari.client_name": "my-app",
        "otari.session_label": "proj-x",
        **over,
    }
    return {"startTimeUnixNano": "1784000000000000000", "attributes": [_attr(k, v) for k, v in attrs.items()]}


def _otlp_traces(*spans: dict[str, Any]) -> dict[str, Any]:
    return {"resourceSpans": [{"scopeSpans": [{"spans": list(spans)}]}]}


def test_otlp_traces_gen_ai_is_ingested(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """A span using the GenAI conventions is ingested from any instrumented app.

    The provider is openai, whose ``gen_ai.usage.input_tokens`` is inclusive of the
    cached slice, so the receiver marks it cache-in-prompt and the price de-includes
    the 200 cached tokens rather than billing them twice.
    """
    headers = _exempt_key(client, master_key_header)
    client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "openai:gpt-4o",
            "input_price_per_million": 2.5,
            "output_price_per_million": 10.0,
            "cache_read_price_per_million": 1.25,
            "effective_at": "2020-01-01T00:00:00Z",
        },
        headers=master_key_header,
    )
    resp = client.post("/otlp/v1/traces", json=_otlp_traces(_span_record()), headers=headers)
    assert resp.status_code == 200, resp.text

    row = db_session.query(UsageLog).filter(UsageLog.source_event_id == "resp_gen_ai_1").one()
    assert row.source == "my-app"  # provenance from otari.client_name
    assert row.provider == "openai" and row.model == "gpt-4o"
    # Stored token counts are the raw reported values (prompt inclusive of cached).
    assert row.prompt_tokens == 1000 and row.completion_tokens == 50 and row.cache_read_tokens == 200
    assert row.source_label == "proj-x"
    # De-included price: (1000 - 200) input + 200 cache-read + 50 output.
    expected = _usd(800, "2.5") + _usd(200, "1.25") + _usd(50, "10")
    assert row.cost == expected
    assert row.counts_toward_budget is False


def test_otlp_traces_free_text_session_label_drops_the_label_not_the_usage(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """A caller names its own session, so a label with a space costs the label, not the row."""
    headers = _exempt_key(client, master_key_header)
    _seed_pricing(client, master_key_header)
    span = _span_record(**{"otari.session_label": "project alpha"})

    resp = client.post("/otlp/v1/traces", json=_otlp_traces(span), headers=headers)

    assert resp.status_code == 200, resp.text
    assert resp.json().get("partialSuccess", {}).get("rejectedSpans", 0) == 0
    row = db_session.query(UsageLog).filter(UsageLog.source_event_id == "resp_gen_ai_1").one()
    assert row.source_label is None
    assert row.prompt_tokens == 1000 and row.completion_tokens == 50


def test_otlp_traces_backwards_span_duration_does_not_drop_the_usage(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """A span whose end precedes its start reads as no elapsed time, and its tokens still book."""
    headers = _exempt_key(client, master_key_header)
    _seed_pricing(client, master_key_header)
    span = {
        **_span_record(),
        # 1.5s of clock skew, the same shape as end_time_unix_nano < start_time_unix_nano.
        "startTimeUnixNano": "1784000001500000000",
        "endTimeUnixNano": "1784000000000000000",
    }

    resp = client.post("/otlp/v1/traces", json=_otlp_traces(span), headers=headers)

    assert resp.status_code == 200, resp.text
    assert resp.json().get("partialSuccess", {}).get("rejectedSpans", 0) == 0
    row = db_session.query(UsageLog).filter(UsageLog.source_event_id == "resp_gen_ai_1").one()
    assert row.latency_ms == 0
    assert row.prompt_tokens == 1000 and row.completion_tokens == 50


def test_otlp_log_with_a_negative_duration_still_books(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """A log whose duration runs backwards books its tokens with no elapsed time."""
    headers = _exempt_key(client, master_key_header)
    _seed_pricing(client, master_key_header)

    resp = client.post(_PATH, json=_otlp(_api_request_record("req_negative", duration_ms=-40)), headers=headers)

    assert resp.status_code == 200, resp.text
    row = db_session.query(UsageLog).filter(UsageLog.source_event_id == "req_negative").one()
    assert row.latency_ms == 0


def test_otlp_log_with_an_unreadable_duration_skips_only_that_event(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """A duration that is not a number costs its own event, not the rest of the export."""
    headers = _exempt_key(client, master_key_header)
    _seed_pricing(client, master_key_header)
    records = _otlp(_api_request_record("req_bad_duration", duration_ms="fast"), _api_request_record("req_good"))

    resp = client.post(_PATH, json=records, headers=headers)

    assert resp.status_code == 200, resp.text
    assert db_session.query(UsageLog).filter(UsageLog.source_event_id == "req_good").one()
    assert db_session.query(UsageLog).filter(UsageLog.source_event_id == "req_bad_duration").first() is None


def _genai_anthropic_export(scope: str, **attrs: Any) -> dict[str, Any]:
    """One Anthropic call an instrumentation library reported, with 300 tokens read from the cache."""
    attrs = {
        "gen_ai.provider.name": "anthropic",
        "gen_ai.request.model": "claude-opus-4-8",
        "gen_ai.response.id": "msg_genai_1",
        "gen_ai.usage.output_tokens": 20,
        "gen_ai.usage.cache_read.input_tokens": 300,
        **attrs,
    }
    span = {"startTimeUnixNano": "1784000000000000000", "attributes": [_attr(k, v) for k, v in attrs.items()]}
    return {"resourceSpans": [{"scopeSpans": [{"scope": {"name": scope}, "spans": [span]}]}]}


@pytest.mark.parametrize(
    ("scope", "input_tokens", "cache_write_key"),
    [
        # OpenLLMetry counts the cache inside the input, as the GenAI conventions say it should.
        ("opentelemetry.instrumentation.anthropic", 510, "gen_ai.usage.cache_creation.input_tokens"),
        # OpenLIT passes Anthropic's own counts through, with the cache outside it.
        ("openlit.instrumentation.anthropic", 50, "gen_ai.usage.cache_creation.input_tokens"),
        # An emitter Otari does not know, on the registry's names, either way.
        ("example.instrumentation", 510, "gen_ai.usage.cache_write.input_tokens"),
        ("example.instrumentation", 50, "gen_ai.usage.cache_write.input_tokens"),
    ],
)
def test_otlp_genai_anthropic_cache_is_priced_once_however_the_emitter_counts_it(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    scope: str,
    input_tokens: int,
    cache_write_key: str,
) -> None:
    headers = _exempt_key(client, master_key_header)
    _seed_pricing(client, master_key_header)
    export = _genai_anthropic_export(scope, **{"gen_ai.usage.input_tokens": input_tokens, cache_write_key: 160})

    resp = client.post("/otlp/v1/traces", json=export, headers=headers)

    assert resp.status_code == 200, resp.text
    row = db_session.query(UsageLog).filter(UsageLog.source_event_id == "msg_genai_1").one()
    assert (row.cache_read_tokens, row.cache_write_tokens) == (300, 160)
    # 50 fresh tokens, 300 read and 160 written, each once.
    assert row.cost == _usd(50, "15") + _usd(300, "1.5") + _usd(160, "18.75") + _usd(20, "75")


def test_otlp_genai_anthropic_cache_write_keeps_its_1h_share(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    headers = _exempt_key(client, master_key_header)
    _seed_pricing(client, master_key_header)
    export = _genai_anthropic_export(
        "example.instrumentation",
        **{
            "gen_ai.usage.input_tokens": 510,
            "gen_ai.usage.cache_write.input_tokens": 160,
            "anthropic.usage.cache_creation.ephemeral_1h_input_tokens": 80,
        },
    )

    resp = client.post("/otlp/v1/traces", json=export, headers=headers)

    assert resp.status_code == 200, resp.text
    row = db_session.query(UsageLog).filter(UsageLog.source_event_id == "msg_genai_1").one()
    assert (row.cache_write_tokens, row.cache_write_1h_tokens) == (160, 80)
    # The 1h writes bill at twice the input rate.
    expected = _usd(50, "15") + _usd(300, "1.5") + _usd(80, "18.75") + _usd(80, "30") + _usd(20, "75")
    assert row.cost == expected


# --- Codex ----------------------------------------------------------------------
# Attribute names and token semantics below mirror a real Codex OTLP export driven
# live (gpt-4o-mini via the Responses/websocket path). Codex rides the logs signal
# with bare `model`/`provider_name` and OpenAI-shaped counts (cached is a subset of
# input), so it is a special case distinct from Claude Code and the GenAI path.


def _codex_sse_record(conv: str = "conv-abc", ts: str = "2026-07-23T20:04:22.609Z", **over: Any) -> dict[str, Any]:
    """A Codex `codex.sse_event` (response.completed) log record."""
    attrs = {
        "event.name": "codex.sse_event",
        "event.kind": "response.completed",
        "event.timestamp": ts,
        "model": "gpt-4o-mini",
        "conversation.id": conv,
        "input_token_count": 1000,  # OpenAI prompt tokens, inclusive of cached
        "output_token_count": 100,
        "cached_token_count": 200,
        "reasoning_token_count": 0,
        "auth_mode": "ApiKey",
        "originator": "codex_exec",
        **over,
    }
    return {"timeUnixNano": "1784000000000000000", "attributes": [_attr(k, v) for k, v in attrs.items()]}


def _seed_codex_pricing(client: TestClient, master_key_header: dict[str, str]) -> None:
    client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "openai:gpt-4o-mini",
            "input_price_per_million": 0.15,
            "output_price_per_million": 0.6,
            "cache_read_price_per_million": 0.075,
            "effective_at": "2020-01-01T00:00:00Z",
        },
        headers=master_key_header,
    )


def test_otlp_codex_sse_event_is_ingested_and_priced(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    headers = _exempt_key(client, master_key_header)
    _seed_codex_pricing(client, master_key_header)

    resp = client.post(_PATH, json=_otlp(_codex_sse_record(reasoning_token_count=40)), headers=headers)
    assert resp.status_code == 200, resp.text

    rows = db_session.query(UsageLog).filter(UsageLog.source == "codex").all()
    assert len(rows) == 1
    row = rows[0]
    assert row.provider == "openai" and row.model == "gpt-4o-mini"
    assert row.user_id == "alice" and row.api_key_id is not None
    assert row.counts_toward_budget is False
    assert row.source_label == "conv-abc"  # conversation.id
    # Raw counts stored as reported; input stays inclusive of the cached slice.
    assert row.prompt_tokens == 1000 and row.completion_tokens == 100 and row.cache_read_tokens == 200
    assert row.reasoning_tokens == 40
    # Reasoning sits inside the 100 output tokens, so it adds nothing to the price.
    # De-included price: cached 200 billed once at the cache-read rate, not twice.
    expected = _usd(800, "0.15") + _usd(200, "0.075") + _usd(100, "0.6")
    assert row.cost == expected


def test_otlp_codex_non_completed_sse_event_skipped(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """Only the response.completed sse_event carries final usage; deltas are skipped."""
    headers = _exempt_key(client, master_key_header)
    record = _codex_sse_record(**{"event.kind": "response.output_text.delta"})
    resp = client.post(_PATH, json=_otlp(record), headers=headers)
    assert resp.status_code == 200
    assert db_session.query(UsageLog).filter(UsageLog.source == "codex").count() == 0


def test_otlp_codex_sse_event_idempotent(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """The synthesized (conversation + timestamp + tokens) key dedups replays."""
    headers = _exempt_key(client, master_key_header)
    _seed_codex_pricing(client, master_key_header)
    client.post(_PATH, json=_otlp(_codex_sse_record()), headers=headers)
    client.post(_PATH, json=_otlp(_codex_sse_record()), headers=headers)
    assert db_session.query(UsageLog).filter(UsageLog.source == "codex").count() == 1
    # A distinct turn (different timestamp) is a distinct row.
    client.post(_PATH, json=_otlp(_codex_sse_record(ts="2026-07-23T20:05:00.000Z")), headers=headers)
    assert db_session.query(UsageLog).filter(UsageLog.source == "codex").count() == 2


def test_otlp_codex_api_request_path(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """The HTTP /models path emits codex.api_request with gen_ai.usage.* names."""
    headers = _exempt_key(client, master_key_header)
    _seed_codex_pricing(client, master_key_header)
    record = {
        "attributes": [
            _attr(k, v)
            for k, v in {
                "event.name": "codex.api_request",
                "event.timestamp": "2026-07-23T20:04:22.609Z",
                "model": "gpt-4o-mini",
                "provider_name": "openai",
                "conversation.id": "conv-http",
                "gen_ai.response.id": "resp_codex_http_1",
                "gen_ai.usage.input_tokens": 1000,
                "gen_ai.usage.output_tokens": 100,
                "gen_ai.usage.cache_read.input_tokens": 200,
            }.items()
        ]
    }
    resp = client.post(_PATH, json=_otlp(record), headers=headers)
    assert resp.status_code == 200, resp.text
    row = db_session.query(UsageLog).filter(UsageLog.source_event_id == "resp_codex_http_1").one()
    assert row.source == "codex" and row.provider == "openai" and row.model == "gpt-4o-mini"
    assert row.cache_read_tokens == 200
    expected = _usd(800, "0.15") + _usd(200, "0.075") + _usd(100, "0.6")
    assert row.cost == expected


def test_otlp_codex_protobuf_roundtrip(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """A binary protobuf Codex logs export (the real wire format) is accepted."""
    from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
    from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue

    headers = {**_exempt_key(client, master_key_header), "Content-Type": "application/x-protobuf"}
    _seed_codex_pricing(client, master_key_header)
    req = ExportLogsServiceRequest()
    record = req.resource_logs.add().scope_logs.add().log_records.add()

    def kv(key: str, *, s: str | None = None, i: int | None = None) -> KeyValue:
        value = AnyValue(string_value=s) if s is not None else AnyValue(int_value=i or 0)
        return KeyValue(key=key, value=value)

    record.attributes.extend(
        [
            kv("event.name", s="codex.sse_event"),
            kv("event.kind", s="response.completed"),
            kv("event.timestamp", s="2026-07-23T20:04:22.609Z"),
            kv("model", s="gpt-4o-mini"),
            kv("conversation.id", s="conv-pb"),
            kv("input_token_count", i=1000),
            kv("output_token_count", i=100),
            kv("cached_token_count", i=200),
        ]
    )
    resp = client.post(_PATH, content=req.SerializeToString(), headers=headers)
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("application/x-protobuf")
    row = db_session.query(UsageLog).filter(UsageLog.source == "codex", UsageLog.source_label == "conv-pb").one()
    assert row.prompt_tokens == 1000 and row.cache_read_tokens == 200


def test_otlp_traces_protobuf_roundtrip(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """A binary protobuf traces export is accepted, not just JSON."""
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
    from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue

    headers = {**_exempt_key(client, master_key_header), "Content-Type": "application/x-protobuf"}
    req = ExportTraceServiceRequest()
    span = req.resource_spans.add().scope_spans.add().spans.add()
    span.start_time_unix_nano = 1784000000000000000

    def kv(key: str, *, s: str | None = None, i: int | None = None) -> KeyValue:
        value = AnyValue(string_value=s) if s is not None else AnyValue(int_value=i or 0)
        return KeyValue(key=key, value=value)

    span.attributes.extend(
        [
            kv("gen_ai.provider.name", s="anthropic"),
            kv("gen_ai.request.model", s="claude-sonnet-4-6"),
            kv("gen_ai.response.id", s="resp_pb_1"),
            kv("gen_ai.usage.input_tokens", i=10),
            kv("gen_ai.usage.output_tokens", i=20),
        ]
    )
    resp = client.post("/otlp/v1/traces", content=req.SerializeToString(), headers=headers)
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("application/x-protobuf")
    assert db_session.query(UsageLog).filter(UsageLog.source_event_id == "resp_pb_1").count() == 1


def test_otlp_master_key_is_refused(client: TestClient, master_key_header: dict[str, str]) -> None:
    """OTLP events carry no user attribution, so the master key has no one to bill."""
    resp = client.post(_PATH, json=_otlp(_api_request_record()), headers=master_key_header)
    assert resp.status_code == 403
    assert "budget-exempt API key" in resp.json()["detail"]


def test_otlp_gzip_payload_is_accepted(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    headers = _exempt_key(client, master_key_header)
    body = gzip.compress(json.dumps(_otlp(_api_request_record("req_gzip_1"))).encode())
    resp = client.post(
        _PATH,
        content=body,
        headers={**headers, "Content-Type": "application/json", "Content-Encoding": "gzip"},
    )
    assert resp.status_code == 200, resp.text
    assert db_session.query(UsageLog).filter(UsageLog.source_event_id == "req_gzip_1").count() == 1


def test_otlp_corrupt_gzip_is_a_client_error(client: TestClient, master_key_header: dict[str, str]) -> None:
    """A broken body must be a 4xx: OTLP exporters retry 5xx responses forever."""
    headers = _exempt_key(client, master_key_header)
    resp = client.post(
        _PATH,
        content=b"\x1f\x8b\x08\x00 definitely not gzip",
        headers={**headers, "Content-Type": "application/json", "Content-Encoding": "gzip"},
    )
    assert resp.status_code == 400


def test_otlp_oversized_body_is_rejected(client: TestClient, master_key_header: dict[str, str]) -> None:
    headers = _exempt_key(client, master_key_header)
    resp = client.post(
        _PATH,
        content=b"0" * (8 * 1024 * 1024 + 1),
        headers={**headers, "Content-Type": "application/json"},
    )
    assert resp.status_code == 413


_TRACES_PATH = "/otlp/v1/traces"
_METRICS_PATH = "/otlp/v1/metrics"


def _chunks_past_the_ceiling() -> Iterator[bytes]:
    for _ in range(9):
        yield b"0" * (1024 * 1024)


@pytest.mark.parametrize("declares_length", [True, False])
@pytest.mark.parametrize("path", [_PATH, _TRACES_PATH, _METRICS_PATH])
def test_an_otlp_upload_past_the_ceiling_is_refused_before_it_is_held_whole(
    client: TestClient,
    master_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    declares_length: bool,
) -> None:
    headers = _exempt_key(client, master_key_header)
    decoded: list[int] = []
    decode = otlp_routes._decode_body

    def record(body: bytes, content_encoding: str | None) -> bytes:
        decoded.append(len(body))
        return decode(body, content_encoding)

    monkeypatch.setattr(otlp_routes, "_decode_body", record)
    content = b"".join(_chunks_past_the_ceiling()) if declares_length else _chunks_past_the_ceiling()

    resp = client.post(path, content=content, headers={**headers, "Content-Type": "application/json"})

    assert resp.status_code == 413
    assert decoded == []


def test_otlp_rejected_events_reported_via_partial_success(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """Events that cannot be attributed are reported in the OTLP partialSuccess."""
    headers = _exempt_key(client, master_key_header, user_id="doomed")
    # Soft-delete the user directly, leaving the key active: simulates the race
    # where a user is removed while an exporter still holds a live key.
    db_session.query(User).filter(User.user_id == "doomed").update({"deleted_at": datetime.now(UTC)})
    db_session.commit()

    resp = client.post(_PATH, json=_otlp(_api_request_record("req_rejected_1")), headers=headers)
    assert resp.status_code == 200, resp.text
    partial = resp.json().get("partialSuccess")
    assert partial is not None
    assert int(partial["rejectedLogRecords"]) == 1
    assert db_session.query(UsageLog).filter(UsageLog.source_event_id == "req_rejected_1").count() == 0


def test_otlp_gateway_client_name_falls_back_to_otel_source(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """A client calling itself "gateway" must not masquerade as native traffic."""
    headers = _exempt_key(client, master_key_header)
    span = _span_record(**{"otari.client_name": "gateway", "gen_ai.response.id": "resp_reserved_1"})
    resp = client.post("/otlp/v1/traces", json=_otlp_traces(span), headers=headers)
    assert resp.status_code == 200, resp.text
    row = db_session.query(UsageLog).filter(UsageLog.source_event_id == "resp_reserved_1").one()
    assert row.source == "otel"


def test_otlp_a_judge_gates_model_calls_are_booked_to_the_agents_session(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """``otari hook`` reports a judge's tokens on its gate span; they are the session's usage, not an app's."""
    headers = _exempt_key(client, master_key_header)
    span_id = "abc19b7ec3c1b174"
    gate = {
        "traceId": base64.b64encode(bytes.fromhex("6b8efff798038103d269b633813fc60c")).decode(),
        "spanId": base64.b64encode(bytes.fromhex(span_id)).decode(),
        "name": "otari.gate",
        "startTimeUnixNano": "1784000000000000000",
        "endTimeUnixNano": "1784000040000000000",
        "attributes": [
            _attr(key, value)
            for key, value in {
                "session.id": "77192d4d-b969-44eb-bb05-e7ca84f6dfab",
                "otari.harness": "claude-code",
                "otari.gate.id": "writing-style",
                "otari.gate.type": "judge",
                "otari.gate.outcome": "pass",
                "otari.gate.moment": "stop",
                "gen_ai.provider.name": "anthropic",
                "gen_ai.request.model": "claude-haiku-4-5-20251001",
                "gen_ai.usage.input_tokens": 9,
                "gen_ai.usage.output_tokens": 111,
                "gen_ai.usage.cache_write_tokens": 6684,
            }.items()
        ],
    }
    # A call the judge made on a second model comes on a usage span under the gate, at its own rate.
    side_id = "abc19b7ec3c1b175"
    side = {
        **gate,
        "spanId": base64.b64encode(bytes.fromhex(side_id)).decode(),
        "parentSpanId": gate["spanId"],
        "name": "otari.gate.usage",
        "attributes": [
            _attr(key, value)
            for key, value in {
                "session.id": "77192d4d-b969-44eb-bb05-e7ca84f6dfab",
                "otari.gate.id": "writing-style",
                "gen_ai.provider.name": "anthropic",
                "gen_ai.request.model": "claude-sonnet-4-5",
                "gen_ai.usage.input_tokens": 300,
                "gen_ai.usage.output_tokens": 20,
            }.items()
        ],
    }
    body = {"resourceSpans": [{"scopeSpans": [{"scope": {"name": "otari.hook"}, "spans": [gate, side]}]}]}

    resp = client.post("/otlp/v1/traces", json=body, headers=headers)

    assert resp.status_code == 200, resp.text
    row = db_session.query(UsageLog).filter(UsageLog.source_event_id == span_id).one()
    assert (row.source, row.source_label, row.model, row.prompt_tokens, row.cache_write_tokens) == (
        "otari-hook",
        "77192d4d-b969-44eb-bb05-e7ca84f6dfab",
        "claude-haiku-4-5-20251001",
        9,
        6684,
    )
    other = db_session.query(UsageLog).filter(UsageLog.source_event_id == f"{span_id}:{side_id}").one()
    assert (other.source, other.source_label, other.model, other.prompt_tokens) == (
        "otari-hook",
        "77192d4d-b969-44eb-bb05-e7ca84f6dfab",
        "claude-sonnet-4-5",
        300,
    )


def test_otlp_traces_store_every_span_on_the_exporting_keys_trace(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Any
) -> None:
    """An agent's own spans (not only the ones with usage) are kept, attributed to the exporting key."""
    headers = _exempt_key(client, master_key_header)
    trace_id = base64.b64encode(bytes.fromhex("5b8efff798038103d269b633813fc60c")).decode()
    agent_id = base64.b64encode(bytes.fromhex("eee19b7ec3c1b174")).decode()
    tool_id = base64.b64encode(bytes.fromhex("aaa19b7ec3c1b174")).decode()
    spans = [
        {
            "traceId": trace_id,
            "spanId": agent_id,
            "name": "invoke_agent",
            "startTimeUnixNano": "1784000000000000000",
            "endTimeUnixNano": "1784000002000000000",
            "attributes": [_attr("gen_ai.operation.name", "invoke_agent")],
        },
        {
            "traceId": trace_id,
            "spanId": tool_id,
            "parentSpanId": agent_id,
            "name": "execute_tool searchDocs",
            "startTimeUnixNano": "1784000000500000000",
            "endTimeUnixNano": "1784000001000000000",
            "attributes": [_attr("gen_ai.operation.name", "execute_tool"), _attr("gen_ai.tool.name", "searchDocs")],
        },
    ]

    resp = client.post("/otlp/v1/traces", json=_otlp_traces(*spans), headers=headers)
    assert resp.status_code == 200, resp.text

    deadline = time.monotonic() + 10
    while True:
        with db_session_factory() as session:
            stored = list(session.scalars(select(TraceSpan)))
        if len(stored) >= 2 or time.monotonic() > deadline:
            break
        time.sleep(0.1)
    by_kind = {span.kind: span for span in stored}
    assert by_kind["tool"].tool_name == "searchDocs"
    assert by_kind["tool"].parent_span_id == by_kind["agent"].span_id
    assert by_kind["agent"].otel_trace_id == "5b8efff798038103d269b633813fc60c"


class _RecordingWriter:
    """Stands in for the trace writer, keeping what the receiver hands it."""

    def __init__(self) -> None:
        self.writes: list[Any] = []

    def submit(self, trace: Any, *, truncated: int = 0) -> None:
        self.writes.append(trace)


def _install_writer(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> _RecordingWriter:
    writer = _RecordingWriter()
    monkeypatch.setattr(cast(FastAPI, client.app).state, "trace_writer", writer)
    return writer


def _agent_span(trace_id: str, span_id: str, **over: Any) -> dict[str, Any]:
    return {
        "traceId": trace_id,
        "spanId": span_id,
        "name": "invoke_agent",
        "startTimeUnixNano": str(time.time_ns()),
        "endTimeUnixNano": str(time.time_ns() + 1_000_000),
        "attributes": [_attr("gen_ai.operation.name", "invoke_agent")],
        **over,
    }


def test_otlp_spans_over_the_cap_are_not_traced_but_the_export_is_taken(
    client: TestClient, master_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    headers = _exempt_key(client, master_key_header)
    writer = _install_writer(client, monkeypatch)
    monkeypatch.setattr(trace_otlp, "MAX_SPANS_PER_EXPORT", 2)
    spans = [_agent_span("1" * 32, f"{index:016x}") for index in range(3)]

    resp = client.post("/otlp/v1/traces", json=_otlp_traces(*spans), headers=headers)

    assert resp.status_code == 200
    assert sum(len(write.spans) for write in writer.writes) == 2


def test_otlp_spans_are_recorded_only_once_the_exports_usage_is_taken(
    client: TestClient, master_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    headers = _exempt_key(client, master_key_header)
    writer = _install_writer(client, monkeypatch)

    async def refuse(*args: Any, **kwargs: Any) -> int:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "Too many usage events in one OTLP export")

    monkeypatch.setattr(otlp_routes, "_ingest", refuse)
    span = {**_span_record(), "traceId": "1" * 32, "spanId": "2" * 16}

    resp = client.post("/otlp/v1/traces", json=_otlp_traces(span), headers=headers)

    assert resp.status_code == 413
    assert writer.writes == []


def test_otlp_keeps_content_only_for_a_member_where_the_deployment_and_the_workspace_allow_it(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_writer(client, monkeypatch)
    kept: list[bool] = []
    monkeypatch.setattr(
        otlp_routes, "record_otlp_export", lambda *args, **kwargs: kept.append(kwargs["content_enabled"])
    )
    config = cast(FastAPI, client.app).state.config
    # A billing user no person stands behind, as /api/v1/keys mints one.
    billing = _exempt_key(client, master_key_header)
    with db_session_factory() as session:
        key = session.scalars(select(APIKey).where(APIKey.key_name == "cc-otlp")).one()
        workspace = session.get(Workspace, key.workspace_id)
        person = TenancyUser(
            email="dev@example.test", full_name="Dev", active_organization_id=workspace.organization_id
        )
        session.add(person)
        session.flush()
        session.add(
            OrganizationMember(
                organization_id=workspace.organization_id, user_id=person.id, role="admin", status="active"
            )
        )
        session.commit()
        person_id = str(person.id)
    member = _exempt_key(client, master_key_header, user_id=person_id)

    def export(headers: dict[str, str]) -> bool:
        resp = client.post("/otlp/v1/traces", json=_otlp_traces(_agent_span("1" * 32, "2" * 16)), headers=headers)
        assert resp.status_code == 200, resp.text
        return kept[-1]

    def workspace_keeps(value: bool) -> None:
        with db_session_factory() as session:
            key = session.scalars(select(APIKey).where(APIKey.key_name == "cc-otlp")).first()
            session.get(Workspace, key.workspace_id).trace_content_enabled = value
            session.commit()

    assert export(member) is False
    monkeypatch.setattr(config, "trace_content_enabled", True)
    assert export(member) is False
    workspace_keeps(True)
    assert export(member) is True
    # Content nobody could read is not kept: a key for no person keeps none.
    assert export(billing) is False
    monkeypatch.setattr(config, "trace_content_enabled", False)
    assert export(member) is False
    monkeypatch.setattr(config, "trace_content_enabled", True)
    workspace_keeps(False)
    assert export(member) is False


def test_otlp_export_carries_the_content_generation_it_was_let_in_with(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Content deleted, or turned off and on, while an export uploads ends the generation that export carries."""
    headers = _exempt_key(client, master_key_header)
    _install_writer(client, monkeypatch)
    carried: list[int | None] = []
    monkeypatch.setattr(
        otlp_routes, "record_otlp_export", lambda *args, **kwargs: carried.append(kwargs["content_generation"])
    )
    monkeypatch.setattr(cast(FastAPI, client.app).state.config, "trace_content_enabled", True)
    with db_session_factory() as session:
        workspace_id = session.scalars(select(APIKey).where(APIKey.key_name == "cc-otlp")).one().workspace_id
    uploaded = Request.body

    async def deleted_during_upload(request: Request) -> bytes:
        body = await uploaded(request)
        async with create_unit_of_work() as uow:
            await build_trace_service(uow, request.app.state.trace_content, NoSessionOwners()).forget_content(
                workspace_id
            )
        return body

    monkeypatch.setattr(Request, "body", deleted_during_upload)

    resp = client.post("/otlp/v1/traces", json=_otlp_traces(_agent_span("1" * 32, "2" * 16)), headers=headers)

    assert resp.status_code == 200, resp.text
    with db_session_factory() as session:
        now = session.scalars(
            select(TraceContentBarrier.generation).where(TraceContentBarrier.workspace_id == workspace_id)
        ).one()
    assert carried == [0] and now > 0


def test_otlp_json_hex_ids_are_read_as_the_spec_encodes_them(
    client: TestClient, master_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    headers = _exempt_key(client, master_key_header)
    writer = _install_writer(client, monkeypatch)
    span = _agent_span("5b8efff798038103d269b633813fc60c", "eee19b7ec3c1b174", parentSpanId="aaa19b7ec3c1b174")

    resp = client.post("/otlp/v1/traces", json=_otlp_traces(span), headers=headers)

    assert resp.status_code == 200, resp.text
    [write] = writer.writes
    [stored] = write.spans
    assert (stored.otel_trace_id, stored.otel_span_id) == ("5b8efff798038103d269b633813fc60c", "eee19b7ec3c1b174")


def test_otlp_finish_reasons_sent_as_an_array_reach_the_trace(
    client: TestClient, master_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    headers = _exempt_key(client, master_key_header)
    writer = _install_writer(client, monkeypatch)
    reasons = {"arrayValue": {"values": [{"stringValue": "stop"}, {"stringValue": "length"}]}}
    span = _agent_span(
        "1" * 32,
        "2" * 16,
        name="chat",
        attributes=[
            _attr("gen_ai.operation.name", "chat"),
            {"key": "gen_ai.response.finish_reasons", "value": reasons},
        ],
    )

    resp = client.post("/otlp/v1/traces", json=_otlp_traces(span), headers=headers)

    assert resp.status_code == 200, resp.text
    [write] = writer.writes
    [stored] = write.spans
    assert stored.attributes == {"gen_ai.response.finish_reasons": "stop,length"}


def test_otlp_malformed_span_numbers_never_fail_the_export(
    client: TestClient, master_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    headers = _exempt_key(client, master_key_header)
    writer = _install_writer(client, monkeypatch)
    span = _agent_span(
        "1" * 32,
        "2" * 16,
        startTimeUnixNano="1",
        endTimeUnixNano="18446744073709551615",
        attributes=[
            _attr("gen_ai.operation.name", "chat"),
            {"key": "gen_ai.usage.input_tokens", "value": {"stringValue": "²"}},
            {"key": "gen_ai.usage.output_tokens", "value": {"intValue": "9223372036854775807"}},
        ],
    )

    resp = client.post("/otlp/v1/traces", json=_otlp_traces(span), headers=headers)

    assert resp.status_code == 200, resp.text
    [write] = writer.writes
    [stored] = write.spans
    assert stored.input_tokens is None
    assert stored.output_tokens == 2_147_483_647
    assert stored.start_time is not None and stored.end_time is not None
    assert stored.start_time <= stored.end_time


def test_otlp_json_that_is_not_an_object_is_a_client_error(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    headers = _exempt_key(client, master_key_header)

    resp = client.post("/otlp/v1/traces", content=b"3", headers={**headers, "Content-Type": "application/json"})

    assert resp.status_code == 400


def test_otlp_agent_spans_from_a_budgeted_key_are_not_traced(
    client: TestClient, master_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An export of agent spans alone never reaches the usage check, so recording applies the key rule itself."""
    client.post(f"{API_ROOT}/users", json={"user_id": "bob"}, headers=master_key_header)
    key = client.post(
        f"{API_ROOT}/keys",
        json={"scopes": ALL_KEY_SCOPES, "key_name": "budgeted", "user_id": "bob", "exclude_from_budget": False},
        headers=master_key_header,
    ).json()["key"]
    writer = _install_writer(client, monkeypatch)

    resp = client.post(
        "/otlp/v1/traces",
        json=_otlp_traces(_agent_span("1" * 32, "2" * 16)),
        headers={"Otari-Key": f"Bearer {key}"},
    )

    assert resp.status_code == 200
    assert writer.writes == []


def test_otlp_claude_code_spans_record_the_tool_a_hook_refused(
    client: TestClient, master_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Code's own spans are read by their scope: a hook's refusal lands on the tool call it refused."""
    headers = _exempt_key(client, master_key_header)
    writer = _install_writer(client, monkeypatch)
    trace_id = base64.b64encode(bytes.fromhex("6c8efff798038103d269b633813fc60c")).decode()
    ids = [base64.b64encode(bytes.fromhex(f"{index:016x}")).decode() for index in range(1, 4)]
    session = _attr("session.id", "77192d4d-b969-44eb-bb05-e7ca84f6dfab")

    def span(index: int, span_type: str, parent: int | None, *attrs: dict[str, Any]) -> dict[str, Any]:
        return _agent_span(
            trace_id,
            ids[index],
            name=f"claude_code.{span_type}",
            attributes=[session, _attr("span.type", span_type), *attrs],
            **({"parentSpanId": ids[parent]} if parent is not None else {}),
        )

    spans = [
        span(0, "interaction", None),
        span(1, "tool", 0, _attr("tool_name", "Edit"), _attr("tool_use_id", "toolu_01Y5eZnM7cScX5y8GyV7fT7q")),
        span(2, "tool.blocked_on_user", 1, _attr("decision", "reject"), _attr("source", "hook")),
    ]
    body = {
        "resourceSpans": [{"scopeSpans": [{"scope": {"name": "com.anthropic.claude_code.tracing"}, "spans": spans}]}]
    }

    resp = client.post("/otlp/v1/traces", json=body, headers=headers)

    assert resp.status_code == 200, resp.text
    [write] = writer.writes
    tool = next(record for record in write.spans if record.kind == "tool")
    assert (write.harness, tool.tool_name) == ("claude-code", "Edit")
    assert tool.tool_call_id is not None and tool.tool_call_id.startswith("tc-")
    assert (tool.outcome, tool.error_class) == ("blocked", None)
    assert tool.attributes["otari.tool.decision_source"] == "hook"


def test_otlp_claude_code_request_cost_reaches_its_session_once(
    client: TestClient, master_key_header: dict[str, str], db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ledger prices a Claude Code request from its log event and hands the cost to the request's session."""
    headers = _exempt_key(client, master_key_header)
    _seed_pricing(client, master_key_header)
    writer = _install_writer(client, monkeypatch)
    session_id = "2c92f0a0-773f-41f2-8703-1ab0a6a2065b"
    llm_request = _agent_span(
        base64.b64encode(bytes.fromhex("7d8efff798038103d269b633813fc60c")).decode(),
        base64.b64encode(bytes.fromhex("00000000000000a1")).decode(),
        name="claude_code.llm_request",
        attributes=[
            _attr("session.id", session_id),
            _attr("span.type", "llm_request"),
            _attr("model", "claude-opus-4-8"),
            _attr("request_id", "req_011CgBfeQi6uhNCE3aH5jmr3"),
        ],
    )
    body = {
        "resourceSpans": [
            {"scopeSpans": [{"scope": {"name": "com.anthropic.claude_code.tracing"}, "spans": [llm_request]}]}
        ]
    }

    assert client.post("/otlp/v1/traces", json=body, headers=headers).status_code == 200
    for _ in range(2):  # a retried export
        assert client.post(_PATH, json=_otlp(_api_request_record()), headers=headers).status_code == 200

    spans_write, *cost_writes = writer.writes
    row = db_session.query(UsageLog).filter(UsageLog.source_event_id == "req_011CgBfeQi6uhNCE3aH5jmr3").one()
    [request] = [span for span in spans_write.spans if span.kind == "llm"]
    usage = [span for write in cost_writes for span in write.spans]
    assert {write.trace_id for write in cost_writes} == {spans_write.trace_id}
    assert request.request_id == "req_011CgBfeQi6uhNCE3aH5jmr3"
    assert [(span.request_id, span.cost_snapshot, span.operation) for span in usage] == [
        ("req_011CgBfeQi6uhNCE3aH5jmr3", row.cost, "usage")
    ] * 2
    # One span id however often the event is sent, so the writer counts it once.
    assert usage[0].span_id == usage[1].span_id
    # The rates it was priced at, which a tool call's estimate is read with.
    assert dict(usage[0].attributes) == {
        "otari.llm.rate.input": "15",
        "otari.llm.rate.output": "75",
        "otari.llm.rate.cache_read": "1.5",
        "otari.llm.rate.cache_write": "18.75",
    }


def test_otlp_genai_calls_cost_reaches_the_session_its_otel_trace_names(
    client: TestClient, master_key_header: dict[str, str], db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An emitter names its conversation on the root span alone; the call under it is in that session, priced."""
    headers = _exempt_key(client, master_key_header)
    _seed_pricing(client, master_key_header)
    writer = _install_writer(client, monkeypatch)
    root = _agent_span("1" * 32, "a" * 16, attributes=[_attr("gen_ai.conversation.id", "conv-1")])
    [call] = _genai_anthropic_export(
        "opentelemetry.instrumentation.anthropic",
        **{"gen_ai.operation.name": "chat", "gen_ai.usage.input_tokens": 300},
    )["resourceSpans"][0]["scopeSpans"][0]["spans"]
    call = {**call, "traceId": "1" * 32, "spanId": "b" * 16, "parentSpanId": "a" * 16, "name": "anthropic.chat"}
    export = {
        "resourceSpans": [
            {"scopeSpans": [{"scope": {"name": "opentelemetry.instrumentation.anthropic"}, "spans": [root, call]}]}
        ]
    }

    assert client.post("/otlp/v1/traces", json=export, headers=headers).status_code == 200

    spans_write, cost_write = writer.writes
    row = db_session.query(UsageLog).filter(UsageLog.source_event_id == "msg_genai_1").one()
    assert len(spans_write.spans) == 2
    assert cost_write.trace_id == spans_write.trace_id
    [llm] = [span for span in spans_write.spans if span.kind == "llm"]
    [usage] = cost_write.spans
    assert (llm.request_id, usage.request_id, usage.cost_snapshot) == ("msg_genai_1", "msg_genai_1", row.cost)
    assert row.cost is not None and row.cost > 0


def test_otlp_a_call_the_claude_sdk_and_an_instrumentation_both_exported_is_one_row(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    headers = _exempt_key(client, master_key_header)
    _seed_pricing(client, master_key_header)
    [openllmetry] = _genai_anthropic_export(
        "opentelemetry.instrumentation.anthropic",
        **{"gen_ai.response.id": "msg_claude_1", "gen_ai.usage.input_tokens": 1300},
    )["resourceSpans"]
    export = _claude_export(_messages_create(), scope="com.anthropic.sdk.python")
    export["resourceSpans"].append(openllmetry)

    assert client.post("/otlp/v1/traces", json=export, headers=headers).status_code == 200

    rows = db_session.query(UsageLog).filter(UsageLog.source_event_id == "msg_claude_1").all()
    assert [row.source for row in rows] == ["claude_platform"]
    [row] = rows
    assert (row.prompt_tokens, row.cache_read_tokens, row.cache_write_tokens) == (1000, 200, 100)
    assert row.cache_write_1h_tokens == 40
    assert row.cost == _usd(700, "15") + _usd(200, "1.5") + _usd(60, "18.75") + _usd(40, "30") + _usd(50, "75")


def test_otlp_a_call_two_instrumentations_book_under_different_sources_is_one_row(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    headers = _exempt_key(client, master_key_header)
    _seed_pricing(client, master_key_header)
    [first] = _genai_anthropic_export(
        "opentelemetry.instrumentation.anthropic",
        **{"gen_ai.usage.input_tokens": 510, "otari.client_name": "agent-a"},
    )["resourceSpans"]
    [second] = _genai_anthropic_export(
        "openlit.instrumentation.anthropic",
        **{"gen_ai.usage.input_tokens": 50, "otari.client_name": "agent-b"},
    )["resourceSpans"]

    resp = client.post("/otlp/v1/traces", json={"resourceSpans": [first, second]}, headers=headers)

    assert resp.status_code == 200, resp.text
    rows = db_session.query(UsageLog).filter(UsageLog.source_event_id == "msg_genai_1").all()
    assert [row.source for row in rows] == ["agent-a"]


def test_otlp_a_judge_gates_cost_reaches_its_gate_on_the_session(
    client: TestClient, master_key_header: dict[str, str], db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A judge's tokens on its gate span are priced by the ledger, and the cost lands on the gate by its span id."""
    headers = _exempt_key(client, master_key_header)
    _seed_pricing(client, master_key_header)
    writer = _install_writer(client, monkeypatch)
    span_id = "00000000000000b2"
    gate = {
        "traceId": base64.b64encode(bytes.fromhex("8d8efff798038103d269b633813fc60c")).decode(),
        "spanId": base64.b64encode(bytes.fromhex(span_id)).decode(),
        "name": "otari.gate",
        "startTimeUnixNano": "1784000000000000000",
        "endTimeUnixNano": "1784000040000000000",
        "attributes": [
            _attr(key, value)
            for key, value in {
                "session.id": "2c92f0a0-773f-41f2-8703-1ab0a6a2065b",
                "otari.harness": "claude-code",
                "otari.gate.id": "writing-style",
                "otari.gate.type": "judge",
                "otari.gate.outcome": "pass",
                "otari.gate.moment": "stop",
                "gen_ai.provider.name": "anthropic",
                "gen_ai.request.model": "claude-opus-4-8",
                "gen_ai.usage.input_tokens": 1000,
                "gen_ai.usage.output_tokens": 100,
            }.items()
        ],
    }
    body = {"resourceSpans": [{"scopeSpans": [{"scope": {"name": "otari.hook"}, "spans": [gate]}]}]}

    assert client.post("/otlp/v1/traces", json=body, headers=headers).status_code == 200

    row = db_session.query(UsageLog).filter(UsageLog.source_event_id == span_id).one()
    spans_write, cost_write = writer.writes
    [judge] = spans_write.spans
    [usage] = cost_write.spans
    assert cost_write.trace_id == spans_write.trace_id
    assert (judge.kind, judge.request_id) == ("guardrail", span_id)
    assert (usage.request_id, usage.cost_snapshot) == (span_id, row.cost)
    assert row.cost is not None and row.cost > 0


# --- Claude Platform -------------------------------------------------------------
# Span names, attributes and token semantics follow the Claude API's OpenTelemetry span
# reference: ``gen_ai.usage.input_tokens`` counts cache reads and writes, and a
# request's usage repeats on its request, model request and compaction spans.

_CLAUDE_TRACE = "a" * 32
_CLAUDE_USAGE = {
    "gen_ai.provider.name": "anthropic",
    "gen_ai.usage.input_tokens": 1000,
    "gen_ai.usage.output_tokens": 50,
    "gen_ai.usage.cache_read.input_tokens": 200,
    "gen_ai.usage.cache_write.input_tokens": 100,
}


def _claude_span(name: str, span_id: str, attrs: dict[str, Any], *, kind: int = 1, parent: str = "") -> dict[str, Any]:
    return {
        "traceId": _CLAUDE_TRACE,
        "spanId": span_id,
        "parentSpanId": parent,
        "name": name,
        "kind": kind,
        "startTimeUnixNano": "1784000000000000000",
        "endTimeUnixNano": "1784000001500000000",
        "attributes": [_attr(k, v) for k, v in attrs.items()],
    }


def _claude_export(*spans: dict[str, Any], scope: str = "com.anthropic.claude-platform") -> dict[str, Any]:
    return {
        "resourceSpans": [
            {
                "resource": {"attributes": [_attr("service.name", "claude-platform")]},
                "scopeSpans": [{"scope": {"name": scope}, "spans": list(spans)}],
            }
        ]
    }


def _messages_create(
    span_id: str = "1" * 16,
    *,
    kind: int = 2,
    extra: dict[str, Any] | None = None,
    stream: bool = False,
) -> dict[str, Any]:
    attrs = {
        **({"gen_ai.request.stream": True} if stream else {}),
        **_CLAUDE_USAGE,
        "gen_ai.operation.name": "chat",
        "gen_ai.request.model": "claude-opus-latest",
        "gen_ai.response.model": "claude-opus-4-8",
        "gen_ai.response.id": "msg_claude_1",
        "anthropic.usage.cache_creation.ephemeral_5m_input_tokens": 60,
        "anthropic.usage.cache_creation.ephemeral_1h_input_tokens": 40,
        **(extra or {}),
    }
    return _claude_span("anthropic.messages.create", span_id, attrs, kind=kind)


def _claude_rows(db_session: Session) -> dict[str, UsageLog]:
    rows = db_session.query(UsageLog).filter(UsageLog.source == "claude_platform").all()
    return {str(row.source_event_id): row for row in rows}


def test_otlp_claude_platform_request_is_booked_once(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """The request span is booked at the served model; its model request and compaction spans are not."""
    headers = _exempt_key(client, master_key_header)
    _seed_pricing(client, master_key_header)
    export = _claude_export(
        _messages_create(
            extra={"anthropic.usage.compaction.input_tokens": 300, "anthropic.usage.compaction.output_tokens": 20}
        ),
        _claude_span(
            "anthropic.model_request",
            "2" * 16,
            {**_CLAUDE_USAGE, "gen_ai.request.model": "claude-opus-4-8"},
            parent="1" * 16,
        ),
        _claude_span(
            "anthropic.compaction",
            "3" * 16,
            {"gen_ai.provider.name": "anthropic", "gen_ai.usage.input_tokens": 300, "gen_ai.usage.output_tokens": 20},
            parent="1" * 16,
        ),
    )

    resp = client.post("/otlp/v1/traces", json=export, headers=headers)

    assert resp.status_code == 200, resp.text
    rows = _claude_rows(db_session)
    assert set(rows) == {"msg_claude_1", "msg_claude_1:compaction"}
    request = rows["msg_claude_1"]
    assert (request.provider, request.model) == ("anthropic", "claude-opus-4-8")
    assert (request.prompt_tokens, request.cache_read_tokens, request.cache_write_tokens) == (1000, 200, 100)
    assert request.cache_write_1h_tokens == 40
    # Input counts the cache, so 700 fresh tokens; the 40 1h writes bill at twice the input rate.
    expected = _usd(700, "15") + _usd(200, "1.5") + _usd(60, "18.75") + _usd(40, "30") + _usd(50, "75")
    assert request.cost == expected
    assert rows["msg_claude_1:compaction"].cost == _usd(300, "15") + _usd(20, "75")


def test_otlp_claude_sdk_and_api_spans_of_one_request_are_one_row(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    headers = _exempt_key(client, master_key_header)
    sdk = _claude_export(_messages_create("4" * 16, kind=3), scope="com.anthropic.sdk.python")

    client.post("/otlp/v1/traces", json=sdk, headers=headers)
    client.post("/otlp/v1/traces", json=_claude_export(_messages_create()), headers=headers)

    assert list(_claude_rows(db_session)) == ["msg_claude_1"]


def test_otlp_claude_backwards_span_duration_does_not_drop_the_usage(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """A Claude span whose end precedes its start reads as no elapsed time, and its tokens still book."""
    headers = _exempt_key(client, master_key_header)
    _seed_pricing(client, master_key_header)
    span = {
        **_messages_create("4" * 16, kind=3),
        # 1.5s of clock skew, the same shape as end_time_unix_nano < start_time_unix_nano.
        "startTimeUnixNano": "1784000001500000000",
        "endTimeUnixNano": "1784000000000000000",
    }

    resp = client.post("/otlp/v1/traces", json=_claude_export(span, scope="com.anthropic.sdk.python"), headers=headers)

    assert resp.status_code == 200, resp.text
    [row] = _claude_rows(db_session).values()
    assert row.latency_ms == 0
    assert row.prompt_tokens == 1000 and row.completion_tokens == 50


def test_otlp_claude_free_text_conversation_id_drops_the_label_not_the_usage(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    headers = _exempt_key(client, master_key_header)
    sdk = _claude_export(
        _messages_create("4" * 16, kind=3, extra={"gen_ai.conversation.id": "project alpha"}),
        scope="com.anthropic.sdk.python",
    )

    resp = client.post("/otlp/v1/traces", json=sdk, headers=headers)

    assert resp.status_code == 200, resp.text
    [row] = _claude_rows(db_session).values()
    assert row.source_label is None


def test_otlp_claude_streamed_sdk_span_leaves_the_1h_split_unknown(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """A streamed SDK span splits only the writes before the first token, so its 1h count is not kept."""
    headers = _exempt_key(client, master_key_header)
    sdk = _claude_export(_messages_create("4" * 16, kind=3, stream=True), scope="com.anthropic.sdk.python")

    resp = client.post("/otlp/v1/traces", json=sdk, headers=headers)

    assert resp.status_code == 200, resp.text
    [row] = _claude_rows(db_session).values()
    assert (row.cache_write_tokens, row.cache_write_1h_tokens) == (100, 0)


def test_otlp_claude_managed_agents_session_is_booked_per_model_request(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    headers = _exempt_key(client, master_key_header)
    session = {"anthropic.session.id": "sesn_1", "gen_ai.conversation.id": "sthr_1"}
    export = _claude_export(
        _claude_span(
            "anthropic.session.turn",
            "5" * 16,
            {**session, "gen_ai.operation.name": "invoke_agent", "gen_ai.request.model": "claude-opus-4-8"},
            kind=1,
        ),
        _claude_span(
            "anthropic.model_request",
            "6" * 16,
            {**_CLAUDE_USAGE, **session, "gen_ai.operation.name": "chat", "gen_ai.request.model": "claude-opus-4-8"},
            parent="5" * 16,
        ),
        _claude_span(
            "anthropic.session.outcome_evaluation",
            "7" * 16,
            {**session, "gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 5},
            parent="5" * 16,
        ),
    )

    resp = client.post("/otlp/v1/traces", json=export, headers=headers)

    assert resp.status_code == 200, resp.text
    [row] = _claude_rows(db_session).values()
    assert row.source_event_id == f"{_CLAUDE_TRACE}:{'6' * 16}"
    assert row.source_label == "sesn_1"
    assert row.prompt_tokens == 1000 and row.model == "claude-opus-4-8"
