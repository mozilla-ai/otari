"""Installs restart together after a release, so each checks at a time of day fixed by its unsent
schedule seed, not at startup.
"""

import random
import re
import uuid
from datetime import UTC, datetime, timedelta

DAY = timedelta(days=1)
FIRST_RETRY = timedelta(minutes=5)
LONGEST_RETRY = timedelta(hours=6)

_RELEASE = re.compile(r"v?(\d{1,6})\.(\d{1,6})\.(\d{1,6})")


def release_version(raw: str) -> tuple[int, int, int] | None:
    match = _RELEASE.fullmatch(raw.strip())
    if match is None:
        return None
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def format_version(version: tuple[int, int, int]) -> str:
    return ".".join(str(part) for part in version)


def daily_slot(seed: uuid.UUID) -> timedelta:
    return timedelta(seconds=seed.int % int(DAY.total_seconds()))


def next_daily_check(seed: uuid.UUID, now: datetime) -> datetime:
    midnight = now.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    slot = midnight + daily_slot(seed)
    return slot if slot > now else slot + DAY


def next_retry(
    seed: uuid.UUID,
    now: datetime,
    failures: int,
    *,
    retry_after: timedelta | None = None,
    rng: random.Random | None = None,
) -> datetime:
    """A server's ``Retry-After`` is a floor, and the retry is never later than the install's next
    daily check.
    """
    # Cap before doubling so a long outage cannot overflow the timedelta.
    base = min(FIRST_RETRY * (1 << min(max(failures - 1, 0), 10)), LONGEST_RETRY)
    wait = base * (rng.uniform(0.5, 1.5) if rng else random.uniform(0.5, 1.5))
    if retry_after is not None:
        wait = max(wait, retry_after)
    return min(now + wait, next_daily_check(seed, now))
