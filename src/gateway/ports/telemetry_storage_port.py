"""Owns ``agent_telemetry`` rows only (``usage_logs`` is the money path); :meth:`record` and purges
settle before returning.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol

# Repeated rather than imported: a port may not depend on the API layer, and the two are the same
# type to the type checker.
TelemetryBucket = Literal["hour", "day"]

# Both are stored on every row, so an adapter groups without a join.
TelemetryGroupBy = Literal["user_id", "api_key_id"]


class TelemetryScanTooLargeError(Exception):
    """Only :meth:`TelemetryStoragePort.metric_points` raises it: the aggregates collapse in the
    store and are bounded by the window alone.
    """

    def __init__(self, limit: int, message: str | None = None) -> None:
        super().__init__(message or f"read would return more than {limit} metric data points")
        self.limit = limit


@dataclass(frozen=True)
class TelemetryRecord:
    """``(source, dedup_key)`` makes a re-exported row a duplicate rather than a second row."""

    name: str
    timestamp: datetime
    source: str
    dedup_key: str
    tool_name: str | None = None
    decision: str | None = None
    success: bool | None = None
    duration_ms: int | None = None
    status_code: int | None = None
    prompt_length: int | None = None
    session_label: str | None = None
    tool_use_id: str | None = None
    event_sequence: int | None = None
    # Metric-point fields; all None on a behavioral event.
    kind: str | None = None
    value: float | None = None
    temporality: str | None = None
    series_start: datetime | None = None
    series_key: str | None = None


@dataclass(frozen=True)
class IngestResult:
    """``duplicate`` is a success: an exporter that resends a batch must not be told anything went
    wrong.
    """

    accepted: int = 0
    duplicate: int = 0
    rejected: int = 0


@dataclass(frozen=True)
class TelemetryFilter:
    """``start`` is inclusive and ``end`` exclusive; a naive bound means UTC."""

    start: datetime | None = None
    end: datetime | None = None
    user_ids: tuple[str, ...] = ()
    api_key_ids: tuple[str, ...] = ()
    name: str | None = None
    session_label: str | None = None


@dataclass(frozen=True)
class MetricPoint:
    """A counter reset arrives as a new ``series_start``, and diffing across one would subtract the
    pre-reset total.
    """

    name: str
    series_key: str | None
    series_start: datetime | None
    temporality: str | None
    timestamp: datetime
    value: float


@dataclass(frozen=True)
class BehaviorGroup:
    name: str
    tool_name: str | None
    decision: str | None
    count: int


@dataclass(frozen=True)
class BehaviorCounts:
    """``sessions`` counts distinct non-null session labels, which cannot be derived by summing the
    groups.
    """

    groups: tuple[BehaviorGroup, ...] = ()
    sessions: int = 0


@dataclass(frozen=True)
class BucketedEventCount:
    """``bucket_start`` is the canonical UTC bucket key (``2026-08-25T00:00:00Z`` for a day,
    ``...T13:00:00Z`` for an hour).
    """

    bucket_start: str
    name: str
    count: int


@dataclass(frozen=True)
class GroupTotal:
    """``key`` is ``None`` for a group whose column is NULL, such as a since-deleted user."""

    key: str | None
    rows: int


@dataclass(frozen=True)
class GroupedBucketCount:
    """``is_other`` marks the fold of every group past the top N; ``key`` being ``None`` does not
    identify it because a real group can have a NULL key.
    """

    bucket_start: str
    key: str | None
    is_other: bool
    rows: int


@dataclass(frozen=True)
class GroupedRowCounts:
    """The caller reconciles the fold from ``total`` minus the ranked groups, so an adapter must
    report the two consistently.
    """

    groups: tuple[GroupTotal, ...] = ()
    total: int = 0
    points: tuple[GroupedBucketCount, ...] = ()


class TelemetryStoragePort(Protocol):
    async def record(
        self,
        *,
        api_key_id: str,
        user_id: str,
        records: tuple[TelemetryRecord, ...],
        admitted_at: datetime,
    ) -> IngestResult:
        """Records of a user erased by :meth:`purge_user` at or after ``admitted_at`` are refused;
        idempotent on ``(source, dedup_key)``.
        """
        ...

    async def metric_points(
        self,
        *,
        filters: TelemetryFilter,
        limit: int,
    ) -> tuple[MetricPoint, ...]:
        """Readings are returned as stored; fails closed rather than truncating, since a short
        answer would read as less work done.
        """
        ...

    async def behavior_counts(self, *, filters: TelemetryFilter) -> BehaviorCounts:
        """Metric points are excluded: folding them in would inflate every behavioral total."""
        ...

    async def behavior_counts_by_bucket(
        self,
        *,
        filters: TelemetryFilter,
        bucket: TelemetryBucket,
    ) -> tuple[BucketedEventCount, ...]:
        """Only populated buckets are returned; the caller densifies the grid."""
        ...

    async def count(self, *, filters: TelemetryFilter) -> int:
        """Sizes exactly what :meth:`purge` with the same filters would remove."""
        ...

    async def grouped_row_counts(
        self,
        *,
        filters: TelemetryFilter,
        group_by: TelemetryGroupBy,
        bucket: TelemetryBucket,
        top_n: int,
    ) -> GroupedRowCounts:
        """Groups past ``top_n`` collapse into the ``is_other`` fold inside the store, bounding the
        grid by buckets times ``top_n``.
        """
        ...

    async def purge(self, *, ids: tuple[str, ...], filters: TelemetryFilter) -> int:
        """A non-empty ``ids`` targets those rows and ignores ``filters``; an empty ``ids`` targets
        everything ``filters`` matches. Settles before returning, like :meth:`record`.
        """
        ...

    async def purge_user(self, *, user_id: str) -> int:
        """Takes no filter and acts as a barrier: :meth:`record` refuses the user's records from any
        export admitted before it.
        """
        ...
