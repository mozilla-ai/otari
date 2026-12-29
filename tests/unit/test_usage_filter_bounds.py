"""A naive datetime reaches asyncpg, which encodes ``timestamptz`` with ``astimezone`` and reads it
as the process's local time, so the same bound would select different rows per deployment.
The count an operator confirms and the delete that re-derives its target set must mean the same
instant.
"""

from datetime import UTC, datetime, timedelta, timezone
from typing import Any

from gateway.repositories.usage_and_telemetry.usage_log_repository import UsageFilters, UsageScope, usage_conditions
from gateway.services.usage_admin_service import UsageSelection, _selection_conditions
from gateway.services.usage_and_telemetry import resolve_window

_NAIVE_START = datetime(2026, 8, 12, 8, 0)
_NAIVE_END = datetime(2026, 8, 13, 8, 0)


def _bound_values(conditions: list[Any]) -> list[datetime]:
    bounds = []
    for condition in conditions:
        value = getattr(getattr(condition, "right", None), "value", None)
        if isinstance(value, datetime):
            bounds.append(value)
    return bounds


def test_list_and_count_filters_pin_a_naive_bound_to_utc() -> None:
    conditions = usage_conditions(
        UsageFilters(start_date=_NAIVE_START, end_date=_NAIVE_END), UsageScope(workspaces=None), "postgresql"
    )
    assert _bound_values(conditions) == [
        _NAIVE_START.replace(tzinfo=UTC),
        _NAIVE_END.replace(tzinfo=UTC),
    ]


def test_list_and_count_filters_read_an_offset_bound_in_utc() -> None:
    offset = timezone(timedelta(hours=-4))
    aware_start = _NAIVE_START.replace(tzinfo=offset)
    conditions = usage_conditions(UsageFilters(start_date=aware_start), UsageScope(workspaces=None), "postgresql")
    [bound] = _bound_values(conditions)
    assert (bound, bound.utcoffset()) == (aware_start, timedelta(0))


def test_a_window_with_offsets_is_resolved_in_utc() -> None:
    """The agent telemetry summary compares these bounds with a column directly."""
    offset = timezone(timedelta(hours=5))
    start, end = resolve_window(_NAIVE_START.replace(tzinfo=offset), _NAIVE_END.replace(tzinfo=offset))
    assert (start, end) == (_NAIVE_START.replace(tzinfo=offset), _NAIVE_END.replace(tzinfo=offset))
    assert (start.utcoffset(), end.utcoffset()) == (timedelta(0), timedelta(0))


def test_bulk_selection_pins_the_same_bound_as_the_count() -> None:
    selection = UsageSelection(by_filter=True, start_date=_NAIVE_START, end_date=_NAIVE_END)
    assert _bound_values(_selection_conditions(selection, workspace_ids=())) == [
        _NAIVE_START.replace(tzinfo=UTC),
        _NAIVE_END.replace(tzinfo=UTC),
    ]
