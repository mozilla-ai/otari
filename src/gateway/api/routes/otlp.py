import base64
import hashlib
import json
import re
import uuid
import zlib
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from google.protobuf.json_format import MessageToJson, ParseDict, ParseError
from google.protobuf.message import DecodeError, Message
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
    ExportLogsServiceRequest,
    ExportLogsServiceResponse,
)
from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
    ExportMetricsServiceRequest,
    ExportMetricsServiceResponse,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from opentelemetry.proto.metrics.v1.metrics_pb2 import AggregationTemporality
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import (
    TelemetryStoragePortDep,
    TraceServiceDep,
    get_config,
    get_db,
    verify_api_key_or_master_key,
    workspace_keeps_trace_content,
)
from gateway.api.key_scopes import key_scope
from gateway.api.routes._helpers import bounded_body, retryable_on_database_outage
from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS, release_session
from gateway.log_config import logger
from gateway.models.api_keys import APIKey
from gateway.ports.telemetry_storage_port import TelemetryRecord
from gateway.services.agent_telemetry_service import (
    CUMULATIVE,
    DELTA,
    map_behavioral_event,
    map_metric_point,
)
from gateway.services.agent_telemetry_service import ingest as ingest_telemetry
from gateway.services.external_usage_service import (
    _IDENT_PATTERN,
    CLAUDE_SCOPE_PREFIX,
    CLAUDE_SOURCE,
    MAX_EVENTS_PER_BATCH,
    ExternalEventsRequest,
    ExternalUsageEvent,
    PricedEvent,
    ReadUsage,
    claude_usage_events,
    ingest_external_events,
    is_reserved_source,
    one_booking_per_response,
    token_count,
)
from gateway.services.traces import (
    CACHE_WRITE_ATTRIBUTES,
    CLAUDE_CODE_USAGE_SOURCE,
    HOOK_SCOPE,
    HOOK_USAGE_SOURCE,
    OtlpSpan,
    TraceService,
    TraceWriter,
    cache_in_input,
    gate_usage_event_id,
    priced_requests,
    record_otlp_export,
    record_priced_requests,
)
from gateway.types.key_scope import KeyScope

router = APIRouter(tags=["otel"])

_JSON = "application/json"
_PROTOBUF = ("application/x-protobuf", "application/octet-stream")
_DEFAULT_SOURCE = "otel"

# A 413 is terminal for OTLP clients (4xx is not retried), and the cap bounds gzip bombs that
# decompress fully before parsing.
_MAX_BODY_BYTES = 8 * 1024 * 1024
_TOO_LARGE = "OTLP payload too large"
_MAX_EVENTS_PER_EXPORT = 10 * MAX_EVENTS_PER_BATCH
# Independent of the event cap: one metric fans out into a data point per attribute combination, so
# body size alone does not bound rows.
_MAX_METRIC_DATA_POINTS = 10 * MAX_EVENTS_PER_BATCH

# Codex rides the logs signal like Claude Code but with its own attribute names.
_CODEX_USAGE_EVENTS = ("codex.api_request", "codex.sse_event")

_CACHE_WRITE_1H = "anthropic.usage.cache_creation.ephemeral_1h_input_tokens"

_STATUS_CODE_ERROR = 2

# OTLP/JSON encodes ids as hex, while protobuf's JSON mapping reads every bytes field as base64.
_JSON_ID_BYTES = {"traceId": 16, "spanId": 8, "parentSpanId": 8}
_HEX = re.compile(r"[0-9A-Fa-f]+")


def _content_type(request: Request) -> str:
    return request.headers.get("content-type", "").split(";")[0].strip().lower()


def _decode_body(body: bytes, content_encoding: str | None) -> bytes:
    if len(body) > _MAX_BODY_BYTES:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "OTLP payload too large")
    if content_encoding and "gzip" in content_encoding.lower():
        # Streamed with an output cap so a gzip bomb cannot expand in memory; a corrupt body must be
        # a 4xx, not a 500 the exporter retries forever.
        decompressor = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS)
        try:
            decoded = decompressor.decompress(body, _MAX_BODY_BYTES)
        except zlib.error as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Invalid gzip-encoded OTLP body") from exc
        if decompressor.unconsumed_tail:
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "OTLP payload too large")
        if not decompressor.eof:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Truncated gzip-encoded OTLP body")
        return decoded
    return body


def _parse(body: bytes, content_type: str, message: Message) -> Message:
    if content_type in _PROTOBUF:
        try:
            message.ParseFromString(body)
        except DecodeError as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Invalid OTLP protobuf payload") from exc
        return message
    if content_type == _JSON:
        try:
            document = json.loads(body.decode("utf-8"))
            _hex_ids_to_base64(document)
            ParseDict(document, message, ignore_unknown_fields=True)
        except (ParseError, UnicodeDecodeError, ValueError, TypeError, RecursionError) as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Invalid OTLP/JSON payload") from exc
        return message
    raise HTTPException(
        status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        "Unsupported content-type; send OTLP as application/json or application/x-protobuf.",
    )


def _json_items(parent: Any, key: str) -> list[Any]:
    value = parent.get(key) if isinstance(parent, dict) else None
    return value if isinstance(value, list) else []


def _hex_id_to_base64(item: Any) -> None:
    if not isinstance(item, dict):
        return
    for field, size in _JSON_ID_BYTES.items():
        value = item.get(field)
        # Hex of the right length is never valid base64 of that size, so an exporter sending base64
        # is still read as before.
        if isinstance(value, str) and len(value) == 2 * size and _HEX.fullmatch(value):
            item[field] = base64.b64encode(bytes.fromhex(value)).decode()


def _hex_ids_to_base64(document: Any) -> None:
    for resource in _json_items(document, "resourceSpans"):
        for scope in _json_items(resource, "scopeSpans"):
            for span in _json_items(scope, "spans"):
                _hex_id_to_base64(span)
                for link in _json_items(span, "links"):
                    _hex_id_to_base64(link)
    for resource in _json_items(document, "resourceLogs"):
        for scope in _json_items(resource, "scopeLogs"):
            for record in _json_items(scope, "logRecords"):
                _hex_id_to_base64(record)


def _any_value(value: Any, *, arrays: bool = False) -> Any:
    kind = value.WhichOneof("value")
    if kind == "string_value":
        return value.string_value
    if kind == "int_value":
        return value.int_value
    if kind == "double_value":
        return value.double_value
    if kind == "bool_value":
        return value.bool_value
    if kind == "array_value" and arrays:
        return tuple(_any_value(item) for item in value.array_value.values)
    return None


def _attributes(kv_list: Any, *, arrays: bool = False) -> dict[str, Any]:
    # Only a trace asks for arrays: usage and telemetry readers stringify or hash attributes, so an
    # array would change what they store.
    return {kv.key: _any_value(kv.value, arrays=arrays) for kv in kv_list}


def _nanos_to_dt(nanos: int) -> datetime | None:
    if not nanos:
        return None
    try:
        return datetime.fromtimestamp(int(nanos) / 1_000_000_000, tz=UTC)
    except (TypeError, ValueError, OSError):
        return None


def _resolve_timestamp(attrs: dict[str, Any], default: datetime | None) -> datetime | None:
    ts = attrs.get("event.timestamp")
    if isinstance(ts, str):
        try:
            return datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except ValueError:
            pass
    return default


def _sanitize_source(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._:-]+", "-", name).strip("-")[:64]
    # "gateway" is reserved for usage Otari served itself; a client claiming it would masquerade as
    # those rows and fail the ingest schema.
    if not slug or is_reserved_source(slug):
        return _DEFAULT_SOURCE
    return slug


def _codex_event_id(attrs: dict[str, Any], explicit: Any) -> str:
    """Codex's websocket event has no per-request id, so the key hashes conversation, timestamp and
    token counts: replays match, distinct turns differ.
    """
    if explicit:
        return str(explicit)
    seed = "|".join(
        str(attrs.get(k, ""))
        for k in (
            "conversation.id",
            "event.timestamp",
            "input_token_count",
            "output_token_count",
            "gen_ai.usage.input_tokens",
            "gen_ai.usage.output_tokens",
        )
    )
    return "codex-" + hashlib.sha256(seed.encode()).hexdigest()[:32]


def _build_event(
    attrs: dict[str, Any],
    *,
    fallback_event_id: str | None,
    default_timestamp: datetime | None,
    duration_ms: float | None,
    scope: str = "",
) -> tuple[str, ExternalUsageEvent] | None:
    provider: Any
    duration: Any
    # Claude Code events carry no 5m/1h split, so writes book at the cache-write rate, below a 1h
    # write's cost, and estimates never exceed true cost.
    cache_write_1h = 0
    reasoning = 0
    event_name = attrs.get("event.name")
    if event_name == "api_request":
        # Claude Code reports cache reads and writes additively (outside input_tokens).
        source = CLAUDE_CODE_USAGE_SOURCE
        provider = "anthropic"
        model = attrs.get("model")
        event_id = attrs.get("request_id") or fallback_event_id
        input_tokens = token_count(attrs.get("input_tokens"))
        output_tokens = token_count(attrs.get("output_tokens"))
        cache_read = token_count(attrs.get("cache_read_tokens"))
        cache_write = token_count(attrs.get("cache_creation_tokens"))
        session = attrs.get("session.id")
        duration = attrs.get("duration_ms", duration_ms)
        cache_tokens_in_prompt = False
    elif event_name in _CODEX_USAGE_EVENTS:
        # Codex reports OpenAI-shaped counts (cached is a subset of input); only the Responses
        # response.completed event carries final usage.
        if event_name == "codex.sse_event" and attrs.get("event.kind") != "response.completed":
            return None
        source = "codex"
        provider = attrs.get("provider_name") or "openai"
        model = attrs.get("model")
        if event_name == "codex.sse_event":
            input_tokens = token_count(attrs.get("input_token_count"))
            output_tokens = token_count(attrs.get("output_token_count"))
            cache_read = token_count(attrs.get("cached_token_count"))
            reasoning = token_count(attrs.get("reasoning_token_count"))
            event_id = _codex_event_id(attrs, None)
            duration = duration_ms
        else:
            input_tokens = token_count(attrs.get("gen_ai.usage.input_tokens"))
            output_tokens = token_count(attrs.get("gen_ai.usage.output_tokens"))
            cache_read = token_count(attrs.get("gen_ai.usage.cache_read.input_tokens"))
            event_id = _codex_event_id(attrs, attrs.get("gen_ai.response.id"))
            duration = attrs.get("duration_ms", duration_ms)
        cache_write = 0
        session = attrs.get("conversation.id")
        cache_tokens_in_prompt = True
    else:
        provider = attrs.get("gen_ai.provider.name") or attrs.get("gen_ai.system")
        model = attrs.get("gen_ai.request.model") or attrs.get("gen_ai.response.model")
        event_id = attrs.get("gen_ai.response.id") or fallback_event_id
        input_tokens = token_count(attrs.get("gen_ai.usage.input_tokens"))
        output_tokens = token_count(attrs.get("gen_ai.usage.output_tokens"))
        cache_read = token_count(
            attrs.get("gen_ai.usage.cache_read_tokens")
            or attrs.get("gen_ai.usage.cache_read.input_tokens")
            or attrs.get("gen_ai.usage.cached_tokens")
        )
        cache_write = max(token_count(attrs.get(key)) for key in CACHE_WRITE_ATTRIBUTES)
        cache_write_1h = min(token_count(attrs.get(_CACHE_WRITE_1H)), cache_write)
        client = attrs.get("otari.client_name")
        source = _sanitize_source(str(client)) if client else _DEFAULT_SOURCE
        session = attrs.get("otari.user_session_label") or attrs.get("otari.session_label")
        duration = duration_ms
        cache_tokens_in_prompt = cache_in_input(scope, input_tokens, cache_read + cache_write)

    timestamp = _resolve_timestamp(attrs, default_timestamp)
    if not (event_id and model and provider and timestamp):
        return None
    if not (input_tokens or output_tokens or cache_read or cache_write):
        return None
    # A caller names its own session label, so a non-identifier-shaped one loses the label rather
    # than the usage.
    label = str(session) if session else None
    if label and (len(label) > 256 or not re.fullmatch(_IDENT_PATTERN, label)):
        label = None
    try:
        event = ExternalUsageEvent(
            source_event_id=str(event_id),
            timestamp=timestamp,
            provider=str(provider),
            model=str(model),
            status="success",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            cache_write_1h_tokens=cache_write_1h,
            reasoning_tokens=reasoning,
            cache_tokens_in_prompt=cache_tokens_in_prompt,
            # A log can report a negative duration; it books as none rather than being skipped.
            duration_ms=max(0, int(duration)) if duration is not None else None,
            session_label=label,
        )
    except Exception:  # noqa: BLE001 - a value that fails the event schema is skipped, not fatal
        return None
    return source, event


def _span_duration_ms(span: Any) -> float | None:
    """Floored at zero so clock skew books no negative duration."""
    if not (span.start_time_unix_nano and span.end_time_unix_nano):
        return None
    return float(max(0, (span.end_time_unix_nano - span.start_time_unix_nano) / 1_000_000))


def _otlp_span(span: Any, scope: str) -> OtlpSpan:
    return OtlpSpan(
        trace_id=span.trace_id.hex(),
        span_id=span.span_id.hex(),
        parent_span_id=span.parent_span_id.hex() or None,
        name=span.name,
        start_time=_nanos_to_dt(span.start_time_unix_nano),
        end_time=_nanos_to_dt(span.end_time_unix_nano),
        failed=span.status.code == _STATUS_CODE_ERROR,
        attributes=_attributes(span.attributes, arrays=True),
        scope=scope,
    )


def _require_import_key(api_key: APIKey | None) -> APIKey:
    """The master key has no user to bind usage to: accepting it would 200 while every event is
    rejected and the exporter silently drops data.
    """
    if api_key is None:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "OTLP export cannot authenticate with the master key: OTLP events carry no user to "
            "attribute usage to. Use a budget-exempt API key for the importing user, or "
            "POST /api/v1/usage/external-events with an explicit user_id.",
        )
    return api_key


def _capture_telemetry(api_key: APIKey, config: GatewayConfig) -> bool:
    if api_key.capture_agent_telemetry is not None:
        return api_key.capture_agent_telemetry
    return config.capture_agent_telemetry


def _point_value(point: Any) -> Any:
    """None when neither arm is set: proto3 reports an unset as_int as 0, which a cumulative series
    would read as a reset.
    """
    arm = point.WhichOneof("value")
    if arm is None:
        return None
    return point.as_double if arm == "as_double" else point.as_int


async def _release_after_auth(db: AsyncSession) -> None:
    """Ends the key lookup's transaction so slow exporters uploading a body cannot hold connections
    and starve the pool sign-in needs.
    """
    await release_session(db)


async def _content_generation(traces: TraceService, config: GatewayConfig, workspace_id: uuid.UUID) -> int | None:
    if not config.trace_content_enabled:
        return None
    try:
        return await traces.content_generation(workspace_id)
    except DATABASE_ERRORS:
        return None


def _record_priced(
    request: Request,
    priced: list[PricedEvent],
    *,
    api_key: APIKey,
    config: GatewayConfig,
    spans: list[OtlpSpan] | None = None,
    event_spans: dict[tuple[str, str], tuple[str, str]] | None = None,
) -> None:
    writer: TraceWriter | None = getattr(request.app.state, "trace_writer", None)
    if writer is None or not priced:
        return
    record_priced_requests(
        writer,
        priced_requests(priced, spans or [], event_spans or {}),
        budget_exempt=api_key.exclude_from_budget,
        workspace_id=api_key.workspace_id,
        user_id=api_key.user_id,
        api_key_id=api_key.id,
        retention=timedelta(days=config.trace_retention_days),
    )


async def _ingest(
    pairs: list[tuple[str, ExternalUsageEvent]],
    *,
    api_key: APIKey,
    db: AsyncSession,
    config: GatewayConfig,
    priced: list[PricedEvent] | None = None,
) -> int:
    if len(pairs) > _MAX_EVENTS_PER_EXPORT:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "Too many usage events in one OTLP export")
    rejected = 0
    by_source: dict[str, list[ExternalUsageEvent]] = defaultdict(list)
    for source, event in pairs:
        by_source[source].append(event)
    for source, events in by_source.items():
        for start in range(0, len(events), MAX_EVENTS_PER_BATCH):
            result = await ingest_external_events(
                db,
                ExternalEventsRequest(source=source, events=events[start : start + MAX_EVENTS_PER_BATCH]),
                api_key=api_key,
                is_master_key=False,
                reject_user_mismatch=config.reject_user_mismatch,
                priced=priced,
            )
            rejected += result.rejected
            logger.info(
                "otlp ingest: source=%s accepted=%d duplicate=%d rejected=%d",
                source,
                result.accepted,
                result.duplicate,
                result.rejected,
            )
    return rejected


def _otlp_response(content_type: str, response: Message) -> Response:
    if content_type == _JSON:
        return Response(content=MessageToJson(response), media_type=_JSON)
    return Response(content=response.SerializeToString(), media_type="application/x-protobuf")


@router.post("/v1/traces", openapi_extra=key_scope(KeyScope.TELEMETRY_WRITE))
async def receive_traces(
    request: Request,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    traces: TraceServiceDep,
) -> Response:
    """Ingest LLM usage from OTLP spans (GenAI semantic conventions)."""
    api_key = _require_import_key(auth_result[0])
    # Taken as the export is let in, before its body uploads, so an upload outlasting an erasure or
    # content turn-off stores nothing.
    admitted_at = datetime.now(UTC)
    writer: TraceWriter | None = getattr(request.app.state, "trace_writer", None)
    generation = await _content_generation(traces, config, api_key.workspace_id) if writer is not None else None
    await _release_after_auth(db)
    content_type = _content_type(request)
    body = _decode_body(
        await bounded_body(request, _MAX_BODY_BYTES, _TOO_LARGE).body(), request.headers.get("content-encoding")
    )
    parsed = _parse(body, content_type, ExportTraceServiceRequest())
    assert isinstance(parsed, ExportTraceServiceRequest)

    read: list[ReadUsage] = []
    received: list[tuple[str, Any]] = []
    for resource_spans in parsed.resource_spans:
        for scope_spans in resource_spans.scope_spans:
            scope = scope_spans.scope.name
            claude = scope.startswith(CLAUDE_SCOPE_PREFIX)
            for span in scope_spans.spans:
                received.append((scope, span))
                span_key = (span.trace_id.hex(), span.span_id.hex())
                duration = _span_duration_ms(span)
                if claude:
                    attrs = _attributes(span.attributes)
                    events = claude_usage_events(
                        span.name,
                        attrs,
                        scope=scope,
                        span_key=f"{span.trace_id.hex()}:{span.span_id.hex()}",
                        timestamp=_resolve_timestamp(attrs, _nanos_to_dt(span.start_time_unix_nano)),
                        duration_ms=duration,
                        failed=span.status.code == _STATUS_CODE_ERROR,
                    )
                    read.extend(ReadUsage(CLAUDE_SOURCE, event, span_key) for event in events)
                    continue
                attrs = _attributes(span.attributes)
                if scope == HOOK_SCOPE:
                    attrs = {
                        **attrs,
                        "otari.client_name": HOOK_USAGE_SOURCE,
                        "otari.session_label": attrs.get("session.id"),
                    }
                mapped = _build_event(
                    attrs,
                    fallback_event_id=gate_usage_event_id(
                        scope, span.name, span.span_id.hex(), span.parent_span_id.hex()
                    )
                    or span.span_id.hex()
                    or None,
                    default_timestamp=_nanos_to_dt(span.start_time_unix_nano),
                    duration_ms=duration,
                    scope=scope,
                )
                if mapped is not None:
                    read.append(ReadUsage(*mapped, span_key, names_response=bool(attrs.get("gen_ai.response.id"))))
    pairs, event_spans = one_booking_per_response(read)

    response = ExportTraceServiceResponse()
    priced: list[PricedEvent] = []
    if pairs:
        with retryable_on_database_outage("otlp traces ingest"):
            rejected = await _ingest(pairs, api_key=api_key, db=db, config=config, priced=priced)
        if rejected:
            response.partial_success.rejected_spans = rejected
            response.partial_success.error_message = f"{rejected} usage event(s) rejected (see gateway logs)"

    spans = [_otlp_span(span, scope) for scope, span in received] if writer is not None else []
    if writer is not None and received:
        # Read after the generation so content captured while the switch is off carries the
        # generation that turning off ends.
        keeps_content = generation is not None and await workspace_keeps_trace_content(
            db, config, api_key.workspace_id, api_key.user_id
        )
        record_otlp_export(
            writer,
            spans,
            total=len(received),
            budget_exempt=api_key.exclude_from_budget,
            workspace_id=api_key.workspace_id,
            user_id=api_key.user_id,
            api_key_id=api_key.id,
            retention=timedelta(days=config.trace_retention_days),
            content_enabled=keeps_content,
            content_generation=generation,
            admitted_at=admitted_at,
        )
    _record_priced(request, priced, api_key=api_key, config=config, spans=spans, event_spans=event_spans)
    return _otlp_response(content_type, response)


@router.post("/v1/logs", openapi_extra=key_scope(KeyScope.TELEMETRY_WRITE))
async def receive_logs(
    request: Request,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    storage: TelemetryStoragePortDep,
) -> Response:
    """Ingest LLM usage from OTLP log events (Claude Code, Codex, or GenAI logs)."""
    api_key = _require_import_key(auth_result[0])
    # Taken before the body uploads, so an upload that outlasts its user's erasure stores no
    # telemetry.
    admitted_at = datetime.now(UTC)
    await _release_after_auth(db)
    content_type = _content_type(request)
    body = _decode_body(
        await bounded_body(request, _MAX_BODY_BYTES, _TOO_LARGE).body(), request.headers.get("content-encoding")
    )
    parsed = _parse(body, content_type, ExportLogsServiceRequest())
    assert isinstance(parsed, ExportLogsServiceRequest)

    capture_telemetry = _capture_telemetry(api_key, config)
    pairs: list[tuple[str, ExternalUsageEvent]] = []
    telemetry: list[TelemetryRecord] = []
    for resource_logs in parsed.resource_logs:
        for scope_logs in resource_logs.scope_logs:
            for record in scope_logs.log_records:
                attrs = _attributes(record.attributes)
                timestamp = _nanos_to_dt(record.time_unix_nano)
                mapped = _build_event(
                    attrs,
                    fallback_event_id=None,
                    default_timestamp=timestamp,
                    duration_ms=None,
                    scope=scope_logs.scope.name,
                )
                if mapped is not None:
                    pairs.append(mapped)
                if timestamp is not None and capture_telemetry:
                    behavioral = map_behavioral_event(
                        str(attrs.get("event.name", "")),
                        attrs,
                        timestamp=timestamp,
                        source="claude_code",
                        user_id=api_key.user_id,
                    )
                    if behavioral is not None:
                        telemetry.append(behavioral)

    # Usage and behavioral events insert a row each, so the bound is on their total; per-list checks
    # would let one export persist twice the cap.
    if len(pairs) + len(telemetry) > _MAX_EVENTS_PER_EXPORT:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "Too many events in one OTLP export")

    response = ExportLogsServiceResponse()
    priced: list[PricedEvent] = []
    with retryable_on_database_outage("otlp logs ingest"):
        rejected = await _ingest(pairs, api_key=api_key, db=db, config=config, priced=priced) if pairs else 0
        if telemetry:
            rejected += (
                await ingest_telemetry(db, telemetry, api_key=api_key, storage=storage, admitted_at=admitted_at)
            ).rejected
    _record_priced(request, priced, api_key=api_key, config=config)
    if rejected:
        response.partial_success.rejected_log_records = rejected
        response.partial_success.error_message = f"{rejected} log record(s) rejected (see gateway logs)"
    return _otlp_response(content_type, response)


@router.post("/v1/metrics", openapi_extra=key_scope(KeyScope.TELEMETRY_WRITE))
async def receive_metrics(
    request: Request,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    storage: TelemetryStoragePortDep,
) -> Response:
    """Ingest content-free coding-agent outcome metrics from OTLP metric points.

    Records the outcome counters a coding agent reports on the metrics signal and
    that Otari has no other source for: lines of code changed, commits, pull
    requests, and active time. Points are stored exactly as reported, with their
    OTLP series identity, so a cumulative counter is turned into an increment at
    read time rather than re-counted on every export. Metrics that duplicate an
    already-recorded signal (token/cost usage, already billed; edit decisions,
    already captured as behavioral events) are skipped, as is any metric name this
    gateway does not know, so a newer agent version never breaks reception.

    Outcome metrics are never billable: they touch no budget and no spend. Capture
    answers to the same ``capture_agent_telemetry`` toggle as behavioral events;
    with it off, the export still succeeds and simply stores nothing.
    """
    api_key = _require_import_key(auth_result[0])
    # Taken before the body uploads, so an upload outlasting its user's erasure stores nothing.
    admitted_at = datetime.now(UTC)
    await _release_after_auth(db)
    content_type = _content_type(request)
    body = _decode_body(
        await bounded_body(request, _MAX_BODY_BYTES, _TOO_LARGE).body(), request.headers.get("content-encoding")
    )
    parsed = _parse(body, content_type, ExportMetricsServiceRequest())
    assert isinstance(parsed, ExportMetricsServiceRequest)

    capture_telemetry = _capture_telemetry(api_key, config)
    telemetry: list[TelemetryRecord] = []
    seen_points = 0
    for resource_metrics in parsed.resource_metrics:
        for scope_metrics in resource_metrics.scope_metrics:
            for metric in scope_metrics.metrics:
                data = metric.WhichOneof("data")
                if data == "sum":
                    points = metric.sum.data_points
                    # A gauge is a level, so its points are increments; an unspecified temporality
                    # is read the same way, since cumulative would invent growth.
                    temporality = (
                        CUMULATIVE
                        if metric.sum.aggregation_temporality
                        == AggregationTemporality.AGGREGATION_TEMPORALITY_CUMULATIVE
                        else DELTA
                    )
                elif data == "gauge":
                    points = metric.gauge.data_points
                    temporality = DELTA
                else:
                    continue
                seen_points += len(points)
                if seen_points > _MAX_METRIC_DATA_POINTS:
                    raise HTTPException(
                        status.HTTP_413_CONTENT_TOO_LARGE, "Too many metric data points in one OTLP export"
                    )
                if not capture_telemetry:
                    continue
                for point in points:
                    timestamp = _nanos_to_dt(point.time_unix_nano)
                    if timestamp is None:
                        continue
                    mapped = map_metric_point(
                        metric.name,
                        _point_value(point),
                        temporality,
                        _nanos_to_dt(point.start_time_unix_nano),
                        _attributes(point.attributes),
                        timestamp=timestamp,
                        source="claude_code",
                        user_id=api_key.user_id,
                    )
                    if mapped is not None:
                        telemetry.append(mapped)

    response = ExportMetricsServiceResponse()
    if telemetry:
        with retryable_on_database_outage("otlp metrics ingest"):
            result = await ingest_telemetry(db, telemetry, api_key=api_key, storage=storage, admitted_at=admitted_at)
        logger.info(
            "otlp metrics ingest: accepted=%d duplicate=%d rejected=%d",
            result.accepted,
            result.duplicate,
            result.rejected,
        )
        if result.rejected:
            response.partial_success.rejected_data_points = result.rejected
            response.partial_success.error_message = (
                f"{result.rejected} metric data point(s) rejected (see gateway logs)"
            )
    return _otlp_response(content_type, response)
