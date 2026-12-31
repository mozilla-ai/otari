import uuid
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from gateway.models.health_checks import HealthCheckResult, HealthCheckRun
from gateway.schemas.health_checks import ProviderHealthSummary, ProviderHistoryPoint


def without_model(result: HealthCheckResult) -> str:
    detail = result.error or ""
    _instance, _, model_id = result.selector.partition(":")
    # Longest first, because the selector contains the model id.
    for spelling in sorted({result.selector, model_id} - {""}, key=len, reverse=True):
        detail = detail.replace(spelling, "<model>")
    return detail


def _status(answered: int, total: int) -> Literal["ok", "degraded", "down"]:
    if answered == total:
        return "ok"
    return "down" if answered == 0 else "degraded"


def summarize(
    latest: Sequence[HealthCheckResult],
    history_runs: Sequence[HealthCheckRun],
    tallies: Mapping[tuple[str, uuid.UUID], tuple[int, int]],
) -> list[ProviderHealthSummary]:
    """A skipped offering was not asked, so it counts toward neither side of ``tallies``."""
    by_provider: dict[str, list[HealthCheckResult]] = defaultdict(list)
    for result in latest:
        if result.status != "skip":
            by_provider[result.provider].append(result)

    summaries: list[ProviderHealthSummary] = []
    for provider, results in by_provider.items():
        failed = [result for result in results if result.status == "fail"]
        answered = len(results) - len(failed)
        common = Counter(without_model(r) for r in failed).most_common(1)
        top_error, top_count = common[0] if common else (None, 0)
        history = [
            ProviderHistoryPoint(
                started_at=run.started_at,
                answered=tallies[(provider, run.id)][0],
                total=tallies[(provider, run.id)][1],
            )
            for run in history_runs
            if (provider, run.id) in tallies
        ]
        summaries.append(
            ProviderHealthSummary(
                provider=provider,
                status=_status(answered, len(results)),
                answered=answered,
                total=len(results),
                top_error=top_error,
                top_error_count=top_count,
                history=history,
            )
        )
    return sorted(summaries, key=lambda s: (s.answered / s.total if s.total else 1.0, s.provider))


@dataclass(frozen=True)
class FailureStreak:
    since: datetime
    runs: int
    last: HealthCheckResult | None = field(default=None, compare=False)


def failure_streaks(runs: Sequence[HealthCheckRun], results: Sequence[HealthCheckResult]) -> dict[str, FailureStreak]:
    """A run that did not check a model, or skipped it, neither ends its streak nor adds to it."""
    by_run: dict[uuid.UUID, list[HealthCheckResult]] = defaultdict(list)
    for result in results:
        by_run[result.run_id].append(result)
    streaks: dict[str, FailureStreak] = {}
    ended: set[str] = set()
    for run in reversed(runs):
        for result in by_run.get(run.id, []):
            if result.selector in ended or result.status == "skip":
                continue
            if result.status == "pass":
                ended.add(result.selector)
                continue
            previous = streaks.get(result.selector)
            streaks[result.selector] = FailureStreak(
                run.started_at, (previous.runs if previous else 0) + 1, previous.last if previous else result
            )
    return streaks
