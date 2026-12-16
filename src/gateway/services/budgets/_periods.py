import math
from datetime import UTC, datetime, timedelta

from gateway.models.budgets import ALIGN_DAY, ALIGN_MONTH, ALIGN_WEEK

# Upper bound on a period in seconds (about ten years): without it now + timedelta(seconds=...)
# raises OverflowError, a 500 instead of the 422.
MAX_BUDGET_DURATION_SEC = 10 * 365 * 24 * 3600


def aligned_window(alignment: str, now: datetime) -> tuple[datetime, datetime]:
    """Derived from the boundary rather than from ``now``: a budget rolled late still lands on the
    window it belongs to.
    """
    day = now.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    if alignment == ALIGN_DAY:
        return day, day + timedelta(days=1)
    if alignment == ALIGN_WEEK:
        # ISO weeks, so a week runs Monday 00:00 to the next Monday 00:00.
        start = day - timedelta(days=day.weekday())
        return start, start + timedelta(days=7)
    if alignment == ALIGN_MONTH:
        start = day.replace(day=1)
        end = start.replace(year=start.year + 1, month=1) if start.month == 12 else start.replace(month=start.month + 1)
        return start, end
    raise ValueError(f"Unknown reset alignment: {alignment!r}")


def period_window(
    now: datetime,
    *,
    duration: int | None,
    alignment: str | None,
) -> tuple[datetime, datetime] | None:
    if alignment is not None:
        return aligned_window(alignment, now)
    if duration:
        return now, now + timedelta(seconds=duration)
    return None


def budget_window(now: datetime, budget: object) -> tuple[datetime, datetime] | None:
    """A thin read of :func:`period_window` off the two columns, so a caller cannot consult one and
    not the other: ``budget_duration_sec`` alone ignores a calendar cadence, and the row then
    never resets.
    """
    return period_window(
        now,
        duration=getattr(budget, "budget_duration_sec", None),
        alignment=getattr(budget, "reset_alignment", None),
    )


def seconds_until(end: datetime, now: datetime) -> int:
    """Whole seconds from ``now`` until ``end``, rounded up and never less than one.

    Rounded up so a client that waits this long lands in the next window rather
    than a fraction of a second before it.
    """
    return max(math.ceil((end - now).total_seconds()), 1)


__all__ = [
    "MAX_BUDGET_DURATION_SEC",
    "aligned_window",
    "budget_window",
    "period_window",
    "seconds_until",
]
