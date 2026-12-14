"""`otari import`: bring in usage that Otari did not proxy."""

from pathlib import Path

import click

from otari_agent.claude_code_import import (
    ScanResult,
    UsageEvent,
    exclude_events,
    label_host,
    parse_since,
    project_label,
    scan_transcripts,
)
from otari_agent.claude_code_paths import claude_transcripts_dir

# Mirrors gateway.core.config.API_ROOT. A literal rather than an import: this
# command talks to a gateway over HTTP that may be a different build.
# tests/unit/test_claude_code_import.py pins the two equal.
API_ROOT = "/api/v1"

# The per-request cap of POST /api/v1/usage/external-events. It lives in the
# distribution both sides depend on, and the gateway's external_usage_service
# imports it from here, so the CLI's --batch-size check and the endpoint's own
# validation cannot drift apart.
MAX_EVENTS_PER_BATCH = 1000


def _events_by_label(events: list[UsageEvent], host: str) -> dict[str, int]:
    """Event counts per project name, for the projects a dry run lists."""
    prefix = f"{host}:"
    counts: dict[str, int] = {}
    for event in events:
        name = event.session_label.removeprefix(prefix)
        counts[name] = counts.get(name, 0) + 1
    return counts


def _report_unreadable_excluded(result: ScanResult) -> None:
    """Say why a run stops, naming every excluded transcript or directory it could not read.

    Written out rather than counted, because the fix is per path: the reader has to
    know which transcript to make readable. The response ids such a file carried are
    unknown, so a kept project's copy of one cannot be told from new usage. A directory
    that could not be listed hides every transcript under it, which is the same hole.
    """
    paths = "\n".join(f"  {path}" for path in result.unreadable_excluded)
    click.echo(
        "Error: --exclude-project cannot be guaranteed, because a transcript or directory in an excluded "
        f"project could not be read:\n{paths}\n"
        "Any response id it carried is unknown, so a copy of one in a kept project would be imported as new "
        "usage. Nothing was sent: an import refuses to run until it can be read, or until it is "
        "moved out of the excluded project."
    )


@click.group(name="import")
def import_group() -> None:
    """Import usage that Otari did not proxy."""


@import_group.command(name="claude-code")
@click.option("--url", envvar="OTARI_URL", default="http://localhost:8000", help="Base URL of the Otari gateway.")
@click.option(
    "--api-key",
    envvar=["OTARI_API_KEY", "OTARI_MASTER_KEY"],
    default=None,
    help=(
        "Credential for the import endpoint: a budget-exempt API key "
        "(exclude_from_budget: true) or the master key. Imported usage is never "
        "budget-enforceable. Not needed with --dry-run."
    ),
)
@click.option(
    "--projects-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=claude_transcripts_dir,
    show_default=True,
    help="Where Claude Code keeps its transcripts.",
)
@click.option(
    "--since",
    default=None,
    help="Only read transcripts modified since this ISO date or duration (7d, 24h, 2w).",
)
@click.option(
    "--before",
    default=None,
    help=(
        "Only import calls made before this ISO date or duration (30d, 2w), by each call's own "
        "timestamp. A bare date is midnight UTC; add a time and offset "
        "(2026-07-15T08:00:00+09:00) for an exact cutoff. Pass the date you started routing "
        "Claude Code through Otari or exporting it over OTLP: usage after it is already recorded."
    ),
)
@click.option(
    "--exclude-project",
    "exclude_projects",
    multiple=True,
    help=(
        "Skip a project whose sessions were routed through Otari. A directory path, or a project "
        "name as --dry-run lists it. Repeatable. A name that matches no project is ignored, so "
        "copy it exactly as --dry-run prints it."
    ),
)
@click.option(
    "--user-id",
    default=None,
    help=(
        "Default user for the batch. Required when authenticating with the master key, and the user "
        "must already exist. Ignored with an API key, which binds usage to its own user."
    ),
)
@click.option(
    "--label-prefix",
    default=None,
    help="First half of session_label. Defaults to this machine's short hostname.",
)
@click.option(
    "--batch-size",
    type=click.IntRange(1),
    default=None,
    help="Events per request. Defaults to the endpoint's own maximum.",
)
@click.option("--dry-run", is_flag=True, help="Parse and summarize without sending anything.")
def import_claude_code(
    url: str,
    api_key: str | None,
    projects_dir: Path,
    since: str | None,
    before: str | None,
    exclude_projects: tuple[str, ...],
    user_id: str | None,
    label_prefix: str | None,
    batch_size: int | None,
    dry_run: bool,
) -> None:
    """Backfill historical Claude Code usage from this machine's transcripts.

    The OTLP exporter documented in docs/claude-code.md only carries
    sessions that run after it is configured. This reads the transcripts Claude
    Code has already written and posts them to /api/v1/usage/external-events, which
    is idempotent on (source, source_event_id): re-running imports only what is
    new and reports the rest as duplicates.

    Sessions routed through Otari, or exported to it over OTLP, are already
    recorded, and an imported copy cannot be matched to them, so the cost would
    appear twice. Leave them out with --before (the date routing or exporting
    started, read as midnight UTC when no time is given) or --exclude-project
    (projects that are routed, named exactly as --dry-run prints them). --since
    does not help here: it filters by file modification time.
    """
    import socket

    import httpx

    try:
        cutoff = parse_since(since) if since is not None else None
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--since") from exc
    try:
        upper = parse_since(before) if before is not None else None
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--before") from exc

    if batch_size is None:
        batch_size = MAX_EVENTS_PER_BATCH
    elif batch_size > MAX_EVENTS_PER_BATCH:
        raise click.BadParameter(
            f"the endpoint accepts at most {MAX_EVENTS_PER_BATCH} events per request.",
            param_hint="--batch-size",
        )

    prefix = label_prefix or socket.gethostname().split(".")[0]
    excluded_by_option = {project: project_label(project, prefix) for project in exclude_projects}
    excluded_labels = frozenset(excluded_by_option.values())
    # Resolved before the scan so an excluded project's transcripts are read for their
    # response ids even when --since would skip them: a reply the excluded project
    # carried is already recorded, so the kept project's copy must not be sent.
    result = scan_transcripts(projects_dir, label_prefix=prefix, since=cutoff, provenance_labels=excluded_labels)
    refusal_pending = bool(result.unreadable_excluded)
    if refusal_pending:
        _report_unreadable_excluded(result)
        if not dry_run:
            raise SystemExit(1)
    if result.unparsable_lines:
        # Reported before the empty check: a truncated transcript is exactly the
        # case that finds nothing to import, and silence there reads as "no usage".
        click.echo(
            f"Warning: {result.unparsable_lines} line(s) could not be decoded and were skipped. "
            "Any usage they carried was not imported."
        )
    if result.empty_usage_skipped:
        click.echo(
            f"Warning: {result.empty_usage_skipped} line(s) carried no token counts this command could read "
            "and were skipped."
        )
    seen_labels = result.project_labels
    for project, label in excluded_by_option.items():
        # An unreadable transcript in the project is the reason its label can be
        # missing, and that refusal is the message to act on rather than this one.
        if label not in seen_labels and not refusal_pending:
            click.echo(
                f"Warning: --exclude-project {project!r} matched no project. Use a name exactly as --dry-run prints it."
            )
    result.events, too_late, unreadable, excluded = exclude_events(
        result.events,
        labels_by_source_event_id=result.labels_by_source_event_id,
        before=upper,
        excluded_labels=excluded_labels,
    )
    left_out = too_late + unreadable + excluded
    if left_out:
        reasons = [
            f"{count} {reason}"
            for count, reason in (
                (too_late, "from on or after --before"),
                (unreadable, "with no readable timestamp"),
                (excluded, "from --exclude-project"),
            )
            if count
        ]
        click.echo(f"Left out {left_out} event(s): {', '.join(reasons)}.")
    if not result.events:
        if left_out:
            click.echo(f"Nothing to import: every event in {projects_dir} was left out.")
        else:
            click.echo(f"No usage found in {projects_dir}. Nothing to import.")
        if refusal_pending:
            raise SystemExit(1)
        return

    click.echo(
        f"Scanned {result.files_scanned} transcript(s): {len(result.events)} event(s), "
        f"{result.duplicates_skipped} repeated response id(s) collapsed, "
        f"{result.synthetic_skipped} local (non-API) message(s) skipped."
    )
    for model, tokens in sorted(result.tokens_by_model.items(), key=lambda item: -item[1]):
        click.echo(f"  {model}: {tokens:,} tokens")
    if dry_run:
        click.echo("By project (pass one to --exclude-project to skip it):")
        for name, count in sorted(_events_by_label(result.events, label_host(prefix)).items()):
            click.echo(f"  {name}: {count} event(s)")
        click.echo("Dry run: nothing was sent.")
        if refusal_pending:
            raise SystemExit(1)
        return

    if not api_key:
        raise click.UsageError(
            "A credential is required to send events: a budget-exempt API key with the usage:write scope, "
            "or the master key. "
            "Pass --api-key, or set OTARI_API_KEY or OTARI_MASTER_KEY. "
            "Re-run with --dry-run to preview a scan without one."
        )

    endpoint = f"{url.rstrip('/')}{API_ROOT}/usage/external-events"
    headers = {"Authorization": f"Bearer {api_key}"}
    # The first event is posted alone, so a mistake that will reject every event
    # (an unknown --user-id, a key that is not budget-exempt) costs one request and
    # one error line instead of the whole history and a truncated list of identical
    # rejections. The rest follow in full batches.
    batches = [result.events[:1]]
    batches += [result.events[start : start + batch_size] for start in range(1, len(result.events), batch_size)]

    accepted = duplicate = rejected = 0
    with httpx.Client(timeout=120.0) as client:
        for position, batch in enumerate(batches):
            body: dict[str, object] = {
                "source": "claude_code",
                "events": [event.as_payload() for event in batch],
            }
            if user_id is not None:
                body["user_id"] = user_id
            try:
                response = client.post(endpoint, json=body, headers=headers)
            except httpx.HTTPError as exc:
                click.echo(
                    f"Import stopped after {accepted} event(s): {exc}. "
                    "Re-running is safe: what already landed comes back as duplicates."
                )
                rejected += len(batch)
                break
            if response.status_code >= 400:
                # The whole batch failed validation or auth. Show what the server
                # said rather than a count, because the reason is the fix.
                click.echo(
                    f"Batch {position + 1} of {len(batches)} was refused "
                    f"({response.status_code}): {response.text[:500]}"
                )
                rejected += len(batch)
                if position == 0:
                    click.echo("Nothing else was sent. Fix the above and re-run.")
                    break
                continue
            try:
                outcome = response.json()
            except ValueError:
                click.echo(
                    f"Batch {position + 1} of {len(batches)} returned an unreadable "
                    f"response ({response.status_code}): {response.text[:500]}"
                )
                rejected += len(batch)
                if position == 0:
                    click.echo("Nothing else was sent. Fix the above and re-run.")
                    break
                continue
            accepted += int(outcome.get("accepted", 0))
            duplicate += int(outcome.get("duplicate", 0))
            batch_rejected = int(outcome.get("rejected", 0))
            rejected += batch_rejected
            for error in outcome.get("errors", [])[:5]:
                click.echo(f"  rejected: {error.get('detail')}")
            if position == 0 and batch_rejected:
                click.echo(
                    f"The first event was rejected, so the remaining {len(result.events) - len(batch)} "
                    "were not sent. Fix the above and re-run."
                )
                break

    click.echo(f"Imported {accepted} event(s); {duplicate} already present; {rejected} rejected.")
    if rejected:
        raise SystemExit(1)
