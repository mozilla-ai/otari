"""A run emails only what differs from the last email, so a provider down through a night of hourly
runs sends one email down and one back.
"""

from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from urllib.parse import urlsplit

from gateway.services.health_checks._probe import ProbeOutcome
from gateway.services.health_checks._summary import FailureStreak
from gateway.services.mail import MailMessage, render_email

MODELS_LISTED_PER_PROVIDER = 10
PROVIDERS_NAMED = 3


@dataclass(frozen=True)
class AlertChange:
    failing: tuple[ProbeOutcome, ...]
    recovered: tuple[ProbeOutcome, ...]
    alerted: tuple[str, ...]

    def __bool__(self) -> bool:
        return bool(self.failing or self.recovered)


def diff_alerts(alerted: Sequence[str], outcomes: Sequence[ProbeOutcome], offered: Collection[str]) -> AlertChange:
    """A model this run did not probe keeps its state; one the deployment no longer offers is
    dropped without an email.
    """
    told = [selector for selector in alerted if selector in offered]
    known = set(told)
    failing = tuple(o for o in outcomes if o.status == "fail" and o.target.selector not in known)
    recovered = tuple(o for o in outcomes if o.status == "pass" and o.target.selector in known)
    answering = {o.target.selector for o in recovered}
    now = {selector for selector in told if selector not in answering} | {o.target.selector for o in failing}
    return AlertChange(failing, recovered, tuple(sorted(now)))


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def _names(providers: Sequence[str]) -> str:
    shown = list(providers[:PROVIDERS_NAMED])
    if len(providers) > PROVIDERS_NAMED:
        shown.append(_plural(len(providers) - PROVIDERS_NAMED, "more provider"))
    return shown[0] if len(shown) == 1 else ", ".join(shown[:-1]) + " and " + shown[-1]


@dataclass(frozen=True)
class _ProviderRun:
    answered: int
    total: int


def _by_provider(outcomes: Sequence[ProbeOutcome]) -> dict[str, _ProviderRun]:
    answered: dict[str, int] = defaultdict(int)
    total: dict[str, int] = defaultdict(int)
    for outcome in outcomes:
        if outcome.status == "skip":
            continue
        total[outcome.target.provider] += 1
        answered[outcome.target.provider] += outcome.status == "pass"
    return {provider: _ProviderRun(answered[provider], total[provider]) for provider in total}


def _headline(change: AlertChange, runs: dict[str, _ProviderRun]) -> str:
    failing = sorted({o.target.provider for o in change.failing})
    down = [provider for provider in failing if runs[provider].answered == 0]
    partial = [provider for provider in failing if provider not in down]
    recovered = sorted({o.target.provider for o in change.recovered})
    parts: list[str] = []
    if down:
        parts.append(f"{_names(down)} {'is' if len(down) == 1 else 'are'} down")
    if len(partial) == 1:
        count = sum(o.target.provider == partial[0] for o in change.failing)
        parts.append(f"{_plural(count, 'model')} on {partial[0]} stopped answering")
    elif partial:
        parts.append(f"models stopped answering on {_names(partial)}")
    if len(recovered) == 1 and runs[recovered[0]].answered == runs[recovered[0]].total:
        parts.append(f"{recovered[0]} is answering again")
    elif recovered:
        parts.append(f"{_plural(len(change.recovered), 'model')} answering again on {_names(recovered)}")
    # Not capitalized: an instance name is an identifier, spelled as configured.
    return "; ".join(parts)


def _duration(delta: timedelta) -> str:
    minutes = max(1, round(delta.total_seconds() / 60))
    if minutes < 60:
        return _plural(minutes, "minute")
    hours = round(minutes / 60)
    return _plural(hours, "hour") if hours < 48 else _plural(round(hours / 24), "day")


def _model_line(outcome: ProbeOutcome, streak: FailureStreak | None, checked_at: datetime) -> str:
    if outcome.status == "pass":
        reason = (
            f"failed for {_duration(checked_at - streak.since)}, {_plural(streak.runs, 'run')} in a row"
            if streak
            else ""
        )
    else:
        reason = " · ".join(
            part
            for part in (f"HTTP {outcome.status_code}" if outcome.status_code else None, outcome.error)
            if part is not None
        )
    return f"  {outcome.target.selector}" + (f"  {reason}" if reason else "")


def _section(
    title: str,
    outcomes: Sequence[ProbeOutcome],
    runs: dict[str, _ProviderRun],
    down_for: Mapping[str, FailureStreak],
    checked_at: datetime,
) -> list[str]:
    lines = [title]
    grouped: dict[str, list[ProbeOutcome]] = defaultdict(list)
    for outcome in outcomes:
        grouped[outcome.target.provider].append(outcome)
    for provider in sorted(grouped):
        run = runs[provider]
        lines.append(f"{provider}: {run.answered} of {_plural(run.total, 'model')} answer")
        models = sorted(grouped[provider], key=lambda o: o.target.selector)
        lines.extend(
            _model_line(o, down_for.get(o.target.selector), checked_at) for o in models[:MODELS_LISTED_PER_PROVIDER]
        )
        if len(models) > MODELS_LISTED_PER_PROVIDER:
            lines.append(f"  and {len(models) - MODELS_LISTED_PER_PROVIDER} more")
    return lines


def deployment_name(ui_base_url: str) -> str:
    return urlsplit(ui_base_url).hostname or "this deployment"


def render_health_alert(
    change: AlertChange,
    outcomes: Sequence[ProbeOutcome],
    *,
    down_for: Mapping[str, FailureStreak],
    checked_at: datetime,
    deployment: str,
    health_link: str,
    asset_root: str | None,
) -> MailMessage:
    runs = _by_provider(outcomes)
    headline = _headline(change, runs)
    sections: list[str] = []
    if change.failing:
        sections.extend(_section("Stopped answering", change.failing, runs, down_for, checked_at))
    if change.recovered:
        if sections:
            sections.append("")
        sections.extend(_section("Answering again", change.recovered, runs, down_for, checked_at))
    found: list[str] = []
    if change.failing:
        found.append(f"{_plural(len(change.failing), 'model')} that stopped answering")
    if change.recovered:
        verb = "answers" if len(change.recovered) == 1 else "answer"
        found.append(f"{_plural(len(change.recovered), 'model')} that {verb} again")
    return render_email(
        "health_alert",
        subject="Otari health on {{DEPLOYMENT}}: {{HEADLINE}}",
        preheader="{{INTRO}}",
        asset_root=asset_root,
        values={
            "DEPLOYMENT": deployment,
            "HEADLINE": headline,
            "INTRO": f"The health check at {checked_at:%H:%M} UTC on {deployment} found {' and '.join(found)}.",
            "CHANGES": "\n".join(sections),
            "HEALTH_LINK": health_link,
        },
    )


def render_unavailable_alert(
    selector: str, refusal: str, *, deployment: str, providers_link: str, health_link: str, asset_root: str | None
) -> MailMessage:
    return render_email(
        "model_unavailable",
        subject="Otari on {{DEPLOYMENT}}: {{HEADLINE}}",
        preheader="{{INTRO}}",
        asset_root=asset_root,
        values={
            "DEPLOYMENT": deployment,
            "HEADLINE": f"{selector} switched off",
            "INTRO": (
                f"Its provider refused to serve it on {deployment}, so it is no longer listed or served. "
                "Review it, and switch it back on if the refusal was wrong."
            ),
            "REFUSAL": refusal,
            "PROVIDERS_LINK": providers_link,
            "HEALTH_LINK": health_link,
        },
    )
