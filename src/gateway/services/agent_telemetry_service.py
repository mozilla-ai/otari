import hashlib
from datetime import UTC, datetime
from math import isfinite
from typing import Any, Iterable

from sqlalchemy.ext.asyncio import AsyncSession

from gateway.models.api_keys import APIKey
from gateway.ports.telemetry_storage_port import IngestResult, TelemetryRecord, TelemetryStoragePort
from gateway.repositories.users_repository import get_active_user

_MAX_NUMBER = 1_000_000_000
_EVENTS = {"tool_result", "tool_decision", "user_prompt", "api_error"}
METRIC_LINES_OF_CODE = "claude_code.lines_of_code.count"
METRIC_COMMITS = "claude_code.commit.count"
METRIC_PULL_REQUESTS = "claude_code.pull_request.count"
METRIC_ACTIVE_TIME = "claude_code.active_time.total"
_METRICS = frozenset({METRIC_LINES_OF_CODE, METRIC_COMMITS, METRIC_PULL_REQUESTS, METRIC_ACTIVE_TIME})

# Token and cost usage is already billed from the api_request event, so recording it here would
# double count spend.
_SKIPPED_METRICS = frozenset(
    {"claude_code.token.usage", "claude_code.cost.usage", "claude_code.code_edit_tool.decision"}
)

CUMULATIVE = "cumulative"
DELTA = "delta"


def _hash(*parts: object) -> str:
    return hashlib.sha256("|".join(str(part) for part in parts).encode()).hexdigest()


def _timestamp(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def _bounded_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not isfinite(number) or abs(number) > _MAX_NUMBER:
        return None
    return number


def _bounded_int(value: Any) -> int | None:
    number = _bounded_number(value)
    if number is None or number < 0 or not number.is_integer():
        return None
    return int(number)


def _bounded_bool(value: Any) -> bool | None:
    """Claude Code emits ``success`` on ``tool_result`` as the string "true" or "false", not an OTLP
    boolValue.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    return None


def _identifier(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    identifier = str(value).strip()
    if not identifier or len(identifier) > 128 or any(char.isspace() for char in identifier):
        return None
    return identifier


def _session(attrs: dict[str, Any]) -> str | None:
    return _identifier(attrs.get("session.id"))


def event_dedup_key(record: TelemetryRecord, user_id: str | None = None) -> str:
    return _hash(
        record.name,
        user_id or "",
        record.session_label or "",
        record.timestamp.isoformat(),
        record.tool_name or "",
        record.decision or "",
        record.success if record.success is not None else "",
        record.duration_ms if record.duration_ms is not None else "",
        record.status_code if record.status_code is not None else "",
        record.prompt_length if record.prompt_length is not None else "",
        record.tool_use_id or "",
        record.event_sequence if record.event_sequence is not None else "",
    )


def map_behavioral_event(
    name: str,
    attrs: dict[str, Any],
    *,
    timestamp: datetime,
    source: str,
    user_id: str | None,
) -> TelemetryRecord | None:
    if name not in _EVENTS:
        return None
    tool_name = _identifier(attrs.get("tool_name") or attrs.get("tool.name"))
    decision = _identifier(attrs.get("decision"))
    timestamp = _timestamp(timestamp)
    tool_use_id = _identifier(attrs.get("tool_use_id")) if name in {"tool_result", "tool_decision"} else None
    event_sequence = _bounded_int(attrs.get("event.sequence"))
    fields: dict[str, Any] = {}
    if name == "tool_decision":
        fields = {"tool_name": tool_name, "decision": decision if decision in {"accept", "reject"} else None}
    elif name == "tool_result":
        fields = {
            "tool_name": tool_name,
            "success": _bounded_bool(attrs.get("success")),
            "duration_ms": _bounded_int(attrs.get("duration_ms")),
        }
    elif name == "api_error":
        fields = {"status_code": _bounded_int(attrs.get("status_code") or attrs.get("http.status_code"))}
    else:
        fields = {"prompt_length": _bounded_int(attrs.get("prompt_length"))}
    provisional = TelemetryRecord(
        name=name,
        timestamp=timestamp,
        source=source,
        dedup_key="",
        session_label=_session(attrs),
        tool_use_id=tool_use_id,
        event_sequence=event_sequence,
        **fields,
    )
    return TelemetryRecord(**{**provisional.__dict__, "dedup_key": event_dedup_key(provisional, user_id)})


def metric_series_key(name: str, attrs: dict[str, Any]) -> str:
    """The key carries no ``user_id``: it is pure OTLP identity, and a dimensioned metric
    (``type=added``/``removed``) is two series.
    """
    return _hash(name, sorted((str(key), str(value)) for key, value in attrs.items()))


def metric_dedup_key(record: TelemetryRecord, user_id: str | None = None) -> str:
    """``user_id`` is folded in because uniqueness is ``(source, dedup_key)`` table-wide, so two
    users' identical series would otherwise collide.
    """
    return _hash(
        record.series_key or "",
        user_id or "",
        record.series_start.isoformat() if record.series_start else "",
        record.timestamp.isoformat(),
    )


def map_metric_point(
    name: str,
    value: Any,
    temporality: str,
    start_timestamp: datetime | None,
    attrs: dict[str, Any],
    *,
    timestamp: datetime,
    source: str,
    user_id: str | None,
) -> TelemetryRecord | None:
    """Unknown metric names are skipped so a newer agent version never breaks reception; points are
    kept as reported, with no delta conversion.
    """
    if name in _SKIPPED_METRICS or name not in _METRICS:
        return None
    number = _bounded_number(value)
    if number is None:
        return None
    provisional = TelemetryRecord(
        name=name,
        timestamp=_timestamp(timestamp),
        source=source,
        dedup_key="",
        session_label=_session(attrs),
        kind="metric",
        value=number,
        temporality=CUMULATIVE if temporality == CUMULATIVE else DELTA,
        series_start=_timestamp(start_timestamp) if start_timestamp is not None else None,
        series_key=metric_series_key(name, attrs),
    )
    return TelemetryRecord(**{**provisional.__dict__, "dedup_key": metric_dedup_key(provisional, user_id)})


def series_point_increments(
    points: list[tuple[datetime, float]], temporality: str, *, series_start: datetime | None = None
) -> list[tuple[datetime, float]]:
    """A cumulative counter is zero at its series start, so pass ``series_start`` when the
    generation began in the window, or the first reading is lost.
    """
    if not points:
        return []
    ordered = sorted(points, key=lambda point: point[0])
    if temporality != CUMULATIVE:
        return ordered
    if series_start is not None and series_start <= ordered[0][0]:
        ordered = [(series_start, 0.0), *ordered]
    return [
        (later_time, max(later - earlier, 0.0))
        for (_earlier_time, earlier), (later_time, later) in zip(ordered, ordered[1:])
    ]


def compute_series_increment(
    points: list[tuple[datetime, float]], temporality: str, *, series_start: datetime | None = None
) -> float:
    return float(
        sum(increment for _, increment in series_point_increments(points, temporality, series_start=series_start))
    )


async def ingest(
    db: AsyncSession,
    records: Iterable[TelemetryRecord],
    *,
    api_key: APIKey,
    storage: TelemetryStoragePort,
    admitted_at: datetime,
) -> IngestResult:
    """The active-user check stays here: a soft-deleted user's exporter can still hold a live key,
    and the usage path applies the same gate.
    """
    records = list(records)
    if not records:
        return IngestResult()
    user_id = api_key.user_id
    if not user_id or await get_active_user(db, user_id) is None:
        return IngestResult(rejected=len(records))
    return await storage.record(api_key_id=api_key.id, user_id=user_id, records=tuple(records), admitted_at=admitted_at)
