from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from typing import TypeVar, cast

from gateway.exceptions.usage_and_telemetry_exceptions import UsageTagFilterError
from gateway.schemas.usage_and_telemetry import Bucket, ErrorClass, UsageSeriesPoint

# A wider explicit window is clamped to the hard cap so one request cannot become an unbounded full-
# table scan.
_DEFAULT_SUMMARY_LOOKBACK = timedelta(days=30)
_MAX_SUMMARY_SPAN = timedelta(days=366)

# Beyond this many points a summary returns the sparse populated buckets instead of zero-filling.
MAX_SERIES_POINTS = 1000

# Eight is the most a stacked chart keeps legible and the size of the dashboard's fixed categorical
# palette.
SERIES_TOP_N = 8

_PointT = TypeVar("_PointT")


def resolve_window(start_date: datetime | None, end_date: datetime | None) -> tuple[datetime, datetime]:
    """An offset-less ISO datetime parses naive, so naive bounds are assumed UTC; subtracting them
    from an aware ``now(UTC)`` would raise.
    """
    if start_date is not None and start_date.tzinfo is None:
        start_date = start_date.replace(tzinfo=UTC)
    if end_date is not None and end_date.tzinfo is None:
        end_date = end_date.replace(tzinfo=UTC)
    end = end_date or datetime.now(UTC)
    start = start_date if start_date is not None else end - _DEFAULT_SUMMARY_LOOKBACK
    if start > end:
        start = end
    if end - start > _MAX_SUMMARY_SPAN:
        start = end - _MAX_SUMMARY_SPAN
    return start, end


def _empty_usage_point(bucket_start: str) -> UsageSeriesPoint:
    return UsageSeriesPoint(bucket_start=bucket_start, cost=0.0, tokens=0, requests=0)


def dense_series(
    start: datetime,
    end: datetime,
    bucket: Bucket,
    populated: Mapping[str, _PointT],
    empty: Callable[[str], _PointT] | None = None,
) -> list[_PointT]:
    """``GROUP BY`` omits empty buckets, so the fill keeps the chart linear in time; both bounds are
    read in UTC, the grid ``bucket_expr`` uses.
    """
    if not populated:
        return []
    make_empty = cast("Callable[[str], _PointT]", empty or _empty_usage_point)
    step = timedelta(hours=1) if bucket == "hour" else timedelta(days=1)
    utc_start = start.astimezone(UTC)
    if bucket == "hour":
        cursor = utc_start.replace(minute=0, second=0, microsecond=0)
        fmt = "%Y-%m-%dT%H:00:00Z"
    else:
        cursor = utc_start.replace(hour=0, minute=0, second=0, microsecond=0)
        fmt = "%Y-%m-%dT00:00:00Z"
    points: list[_PointT] = []
    while cursor < end.astimezone(UTC):
        if len(points) >= MAX_SERIES_POINTS:
            return [populated[key] for key in sorted(populated)]
        key = cursor.strftime(fmt)
        points.append(populated.get(key) or make_empty(key))
        cursor += step
    return points


def parse_tag_filters(tag: list[str] | None) -> dict[str, list[str]]:
    by_key: dict[str, list[str]] = {}
    for item in tag or []:
        key, sep, value = item.partition(":")
        if not sep or not key:
            raise UsageTagFilterError
        by_key.setdefault(key, []).append(value)
    return by_key


def error_class_for(status_code: int | None) -> ErrorClass:
    """A budget denial files as ``auth``: ``reserve_budget`` refuses with 403 and the status code is
    all this function sees.
    """
    if status_code is None:
        return "unknown"
    if status_code == 402:
        return "pricing"
    if status_code == 429:
        return "rate_limit"
    if status_code in (401, 403, 407):
        return "auth"
    if 500 <= status_code <= 599:
        return "provider_error"
    if 400 <= status_code <= 499:
        return "client_error"
    return "unknown"
