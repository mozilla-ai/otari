"""Read Claude Code's local transcripts into importable usage events.

Claude Code speaks the Anthropic Messages API, but a subscription-backed session
never routes through Otari, so its spend is invisible here. `Importing external
usage <../../docs/external-usage.md>`_ closes that gap going forward: point the
OTLP exporter at a gateway and new sessions arrive. What the exporter cannot
reach is the history already on disk from before it was configured, which for a
daily Claude Code user is most of the usage there has ever been. This module
reads that history so it can be posted to ``POST /v1/usage/external-events``.

Claude Code writes one JSONL transcript per session under
``~/.claude/projects/<mangled-cwd>/<session-id>.jsonl``. An assistant line carries
the API response id, the model, and a usage block, Anthropic's or, from some
backends, OpenAI's. The same response id repeats once per content block of a
single reply, so the walk is deduplicated by response id: counting every line
would multiply a session's tokens by the number of blocks its replies happened to
contain. Lines whose model is ``<synthetic>`` are dropped: those are messages
Claude Code wrote itself, such as an API error notice, and no request was ever
sent for them.

Pure and offline. No network, no database, and no prompt or completion text is
read out of a transcript: a line is decoded, its usage numbers and identifiers
are taken, and the rest is dropped. The caller posts what this returns.
"""

import json
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# The endpoint's identifier grammar (``_IDENT_PATTERN`` in
# ``external_usage_service``). Anything outside it is a 422 for the whole batch,
# so model names and labels are folded into it here rather than discovered to be
# unpostable a thousand events later.
_IDENT_ALLOWED = re.compile(r"[^A-Za-z0-9._:/\-]")
# Claude Code appends a context-window tag to the model it reports, e.g.
# ``claude-sonnet-4-5[1m]`` for the 1M-context variant. The brackets are outside
# the grammar above, and the tag names a context window rather than a distinct
# priced model, so it is stripped: keeping it would leave every such event
# unpriced under a model id no price list has.
_CONTEXT_TAG = re.compile(r"\[[^\]]*\]")
# A project directory is the session's working directory with separators, dots
# and underscores replaced by dashes ("-Users-alice-Projects-otari").
# Reconstructing the original path is impossible, because a dash in a real
# directory name is indistinguishable from a separator.
_LEADING_DASH = re.compile(r"^-+")
# Claude Code writes an assistant line with this model for text it produced
# locally rather than fetched, most often an API error notice shown in the
# transcript. It carries a usage block like any other line, but no request was
# ever made, so importing one invents a call that never happened and puts a
# model nobody can price into the breakdown.
_SYNTHETIC_MODEL = "<synthetic>"
# The endpoint's bound on a session label, and the two values a shell passes for the
# working directory itself rather than for a named one.
_LABEL_MAX = 256
_DOT_DIRECTORIES = frozenset({".", ".."})
_DURATION = re.compile(r"^(\d+)([hdw])$")
_DURATION_UNITS = {"h": "hours", "d": "days", "w": "weeks"}

# Claude Code is an Anthropic client, but ``ANTHROPIC_BASE_URL`` points it at
# anything that speaks the Messages API, and the transcript records whatever
# model that backend named. Mapping only families we can identify, and admitting
# "unknown" otherwise, keeps a mispriced guess out of the usage log: an unpriced
# row is visibly unpriced, while one priced as Anthropic is silently wrong.
_PROVIDER_BY_PREFIX: tuple[tuple[str, str], ...] = (
    ("claude", "anthropic"),
    ("gpt", "openai"),
    ("o1", "openai"),
    ("o3", "openai"),
    ("gemini", "google"),
    ("kimi", "moonshot"),
)
UNKNOWN_PROVIDER = "unknown"


@dataclass(frozen=True)
class UsageEvent:
    """One API call, shaped for ``POST /v1/usage/external-events``."""

    source_event_id: str
    timestamp: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    cache_write_1h_tokens: int
    session_label: str

    @property
    def total_tokens(self) -> int:
        """Every token the event bills, the sum the run's summary reports."""
        return self.input_tokens + self.output_tokens + self.cache_read_tokens + self.cache_write_tokens

    def as_payload(self) -> dict[str, Any]:
        """The event as the endpoint's JSON body wants it."""
        return {
            "source_event_id": self.source_event_id,
            "timestamp": self.timestamp,
            "provider": self.provider,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "cache_write_1h_tokens": self.cache_write_1h_tokens,
            # Claude Code reports the Anthropic shape, where the cache buckets are
            # additive rather than a subset of the input count.
            "cache_tokens_in_prompt": False,
            "session_label": self.session_label,
        }


@dataclass
class ScanResult:
    """Everything a scan found, plus the counts a caller reports."""

    events: list[UsageEvent] = field(default_factory=list)
    files_scanned: int = 0
    duplicates_skipped: int = 0
    unparsable_lines: int = 0
    synthetic_skipped: int = 0
    empty_usage_skipped: int = 0
    # Every project label a response id was read under, including the copies the
    # deduplication dropped and the excluded projects --since skipped. --exclude-project
    # needs the whole list: the copy a scan keeps is a matter of directory order, and
    # an excluded project's copy has to suppress the response wherever else it also appears.
    labels_by_source_event_id: dict[str, set[str]] = field(default_factory=dict)
    # Transcripts in an excluded project that could not be stat'd or read, and
    # directories there that could not be listed or whose entries could not be
    # classified. The response ids they carried are unknown, so an importer cannot
    # promise that none of them is sent under a kept project's label; anywhere else a
    # failure is best-effort, except at the projects directory itself, which names no
    # project but can hide an entry belonging to any of them.
    unreadable_excluded: list[Path] = field(default_factory=list)

    @property
    def project_labels(self) -> set[str]:
        """Every project label the scan read a usage event from, deduplicated copies included."""
        return {label for labels in self.labels_by_source_event_id.values() for label in labels}

    @property
    def tokens_by_model(self) -> dict[str, int]:
        """Total tokens per model, for the summary a run prints."""
        totals: dict[str, int] = {}
        for event in self.events:
            totals[event.model] = totals.get(event.model, 0) + event.total_tokens
        return totals


def parse_since(value: str) -> datetime:
    """Read ``--since`` or ``--before`` as an ISO-8601 timestamp or a duration like ``7d``.

    Returns an aware UTC datetime. A bare date is taken as midnight UTC.
    """
    match = _DURATION.match(value.strip().lower())
    if match is not None:
        amount, unit = int(match.group(1)), _DURATION_UNITS[match.group(2)]
        return datetime.now(timezone.utc) - timedelta(**{unit: amount})
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(
            f"{value!r} is neither an ISO-8601 date/time nor a duration like '7d', '24h', or '2w'."
        ) from exc
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def normalize_model(raw: str | None) -> str:
    """Fold a reported model id into the endpoint's identifier grammar."""
    stripped = _CONTEXT_TAG.sub("", raw or "")
    cleaned = _IDENT_ALLOWED.sub("-", stripped).strip("-")
    return cleaned or "unknown"


def provider_for_model(model: str) -> str:
    """The provider a model id belongs to, or ``unknown`` when it is not ours to guess."""
    lowered = model.lower()
    for prefix, provider in _PROVIDER_BY_PREFIX:
        if lowered.startswith(prefix):
            return provider
    return UNKNOWN_PROVIDER


def mangle_path(path: Path) -> str:
    """Encode a path the way Claude Code names its project directories.

    Not a path operation, which is why pathlib cannot do it: the encoding flattens
    a path into one directory name, replacing dots and underscores as well as
    separators, so ``~/.claude/worktrees`` arrives as
    ``-Users-alice--claude-worktrees`` and ``~/my_project`` as
    ``-Users-alice-my-project``. Only the separators are pathlib's business, and
    ``as_posix`` is what makes them one character to replace on Windows too.
    """
    return path.as_posix().replace("/", "-").replace(".", "-").replace("_", "-")


def label_host(prefix: str) -> str:
    """The host half of a session label, sanitized the way ``session_label`` writes it."""
    return _IDENT_ALLOWED.sub("-", prefix).strip("-") or "local"


def session_label(project_dir: str, prefix: str, *, home: Path | None = None) -> str:
    """Build ``<prefix>:<project>`` from a transcript's project directory name.

    The home directory's own prefix is dropped, which keeps a username out of the
    label; what remains is kept whole rather than reduced to its last segment,
    because the last segment collides badly in practice. Sessions run from
    worktrees under ``.claude/worktrees`` would all label as a bare branch name,
    identical across every repository on the machine.
    """
    trimmed = _LEADING_DASH.sub("", project_dir)
    home_prefix = _LEADING_DASH.sub("", mangle_path(home if home is not None else Path.home()))
    if home_prefix and trimmed.startswith(f"{home_prefix}-"):
        trimmed = trimmed[len(home_prefix) + 1 :]
    return _label(prefix, trimmed)


def _label(prefix: str, name: str) -> str:
    """``<prefix>:<name>``, each half folded into the endpoint's grammar and length bound.

    The bound is applied to the finished label and a separator it cuts in half is
    dropped, so the result is already in the form a second pass would produce:
    ``--dry-run`` prints a name this same function accepts back.
    """
    label = f"{label_host(prefix)}:{_IDENT_ALLOWED.sub('-', name).strip('-') or 'unknown'}"
    return label if len(label) <= _LABEL_MAX else label[:_LABEL_MAX].rstrip("-")


@dataclass(frozen=True)
class UnlistableDirectory:
    """A directory the walk could not list, so no transcript under it was seen."""

    path: Path


def _list_transcripts(projects_dir: Path) -> tuple[list[Path], list[Path]]:
    """Every ``*.jsonl`` under ``projects_dir``, sorted, and each directory it could not read.

    ``Path.rglob`` cannot report the second: pathlib swallows the ``OSError`` from a
    directory it cannot scan, so the transcripts under it go missing without a trace.
    That is a hole in what exclusion promises when the directory belongs to an excluded
    project, so the failure has to be surfaced rather than skipped. A directory whose
    entries cannot be classified is reported the same way, because on a filesystem that
    reports ``DT_UNKNOWN`` reading an entry's type is an ``lstat`` that fails on its own.
    """
    transcripts: list[Path] = []
    unlistable: list[Path] = []
    recorded: set[Path] = set()
    pending = [projects_dir]
    while pending:
        directory = pending.pop()
        try:
            with os.scandir(directory) as entries:
                listed = list(entries)
        except OSError:
            unlistable.append(directory)
            recorded.add(directory)
            continue
        for entry in listed:
            # The same selection ``rglob("*.jsonl")`` made: a subdirectory is descended
            # into, a symlinked one is not followed, and a name ending in ``.jsonl`` is a
            # transcript whether or not it can be opened.
            try:
                is_directory = entry.is_dir(follow_symlinks=False)
            except OSError:
                # The directory is what the reader has to fix, so several entries failing
                # in one hold it once. An entry that may be a directory hides whatever is
                # under it, exactly as an unlistable directory does.
                if directory not in recorded:
                    recorded.add(directory)
                    unlistable.append(directory)
                continue
            if is_directory:
                pending.append(directory / entry.name)
            elif entry.name.endswith(".jsonl"):
                transcripts.append(directory / entry.name)
    transcripts.sort()
    unlistable.sort()
    return transcripts, unlistable


def iter_transcripts(
    projects_dir: Path, since: datetime | None = None
) -> Iterator[tuple[Path, bool | None] | UnlistableDirectory]:
    """Yield every transcript under ``projects_dir``, each with whether ``since`` skips it.

    ``since`` is compared against file modification time rather than the timestamps
    inside, so a run can skip whole files without opening them. A session appended
    to after the cutoff is therefore read in full and its older events are
    re-submitted, which the endpoint absorbs as duplicates. The flag is reported
    rather than acted on, because a skipped transcript in an excluded project still
    says which response ids that project carried, and exclusion needs those. The
    flag is None when the file cannot be stat'd: skipped is not known, so the caller
    decides whether losing the file is tolerable.

    A directory that cannot be listed is yielded as ``UnlistableDirectory`` rather than
    dropped, because every transcript under it went unseen and the caller decides
    whether that is tolerable where it stands.
    """
    if not projects_dir.is_dir():
        return
    cutoff = since.timestamp() if since is not None else None
    paths, unlistable = _list_transcripts(projects_dir)
    for directory in unlistable:
        yield UnlistableDirectory(directory)
    for path in paths:
        skipped: bool | None = False
        if cutoff is not None:
            try:
                skipped = path.stat().st_mtime < cutoff
            except OSError:
                skipped = None
        yield path, skipped


def _usage_event(record: dict[str, Any], label: str) -> UsageEvent | None:
    """Turn one decoded transcript line into an event, or None when it carries no usage.

    The usage block is read in Anthropic's shape, or in OpenAI's when the Anthropic
    keys carry no counts.
    """
    message = record.get("message")
    if not isinstance(message, dict):
        return None
    usage = message.get("usage")
    response_id = _response_id(record)
    timestamp = record.get("timestamp")
    if not isinstance(usage, dict) or response_id is None or not isinstance(timestamp, str):
        return None
    # ``cache_creation_input_tokens`` is the write total across both TTLs, and the
    # endpoint reads ``cache_write_1h_tokens`` as the share of it written for 1h.
    cache_creation = usage.get("cache_creation")
    write_1h = 0
    if isinstance(cache_creation, dict):
        write_1h = _int(cache_creation.get("ephemeral_1h_input_tokens"))
    write_total = _int(usage.get("cache_creation_input_tokens"))
    input_tokens = _int(usage.get("input_tokens"))
    output_tokens = _int(usage.get("output_tokens"))
    cache_read = _int(usage.get("cache_read_input_tokens"))
    # A backend behind ANTHROPIC_BASE_URL can write OpenAI's usage shape instead.
    if not (input_tokens or output_tokens or cache_read or write_total):
        input_tokens, output_tokens, cache_read = _openai_counts(usage)
    model = normalize_model(message.get("model"))
    return UsageEvent(
        source_event_id=response_id,
        timestamp=timestamp,
        provider=provider_for_model(model),
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=write_total,
        cache_write_1h_tokens=min(write_1h, write_total),
        session_label=label,
    )


def _response_id(record: dict[str, Any]) -> str | None:
    """The API response id a decoded line names, or None when it names none."""
    message = record.get("message")
    response_id = message.get("id") if isinstance(message, dict) else None
    return response_id if isinstance(response_id, str) else None


def _is_synthetic(record: dict[str, Any]) -> bool:
    """Whether a line is Claude Code's own text rather than a provider response."""
    message = record.get("message")
    return isinstance(message, dict) and message.get("model") == _SYNTHETIC_MODEL


def _int(value: Any) -> int:
    """Read a token count, treating a missing or non-numeric one as zero."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _openai_counts(usage: dict[str, Any]) -> tuple[int, int, int]:
    """Input, output and cache-read counts from an OpenAI-shaped usage block.

    ``cached_tokens`` is a subset of ``prompt_tokens`` there, so it is taken out of
    the input count: the event reports the Anthropic shape, where they are additive.
    """
    prompt = _int(usage.get("prompt_tokens"))
    details = usage.get("prompt_tokens_details")
    cached = min(_int(details.get("cached_tokens")), prompt) if isinstance(details, dict) else 0
    return prompt - cached, _int(usage.get("completion_tokens")), cached


def scan_transcripts(
    projects_dir: Path,
    *,
    label_prefix: str,
    since: datetime | None = None,
    provenance_labels: frozenset[str] = frozenset(),
) -> ScanResult:
    """Walk every transcript under ``projects_dir`` and collect its usage events.

    Deduplicated by response id across the whole scan, not per file: a resumed
    session can repeat a reply in a second transcript, and the endpoint would
    reject neither, it would simply record the first and call the second a
    duplicate. Doing it here keeps the batch honest and the summary accurate. The
    project labels each id was seen under are recorded alongside, because the
    copy this keeps is the first directory in sorted order rather than a choice.

    ``provenance_labels`` names projects whose transcripts ``since`` skips that are
    read anyway for their response ids and labels, with no events built from them.
    The importer passes the labels ``--exclude-project`` names: a skipped copy of an
    excluded project's reply is what decides that reply is left out, so reading it
    is what keeps exclusion from depending on which files ``--since`` kept.
    """
    result = ScanResult()
    seen: set[str] = set()
    for found in iter_transcripts(projects_dir, since):
        if isinstance(found, UnlistableDirectory):
            # Every transcript under it went unseen, so under an excluded project it
            # hides the response ids exclusion relies on. A kept project loses what was
            # in it, which is the best-effort the rest of the scan already gives. The
            # projects directory itself names no project, so an entry hidden directly
            # under it cannot be attributed; with any exclusion active it still refuses,
            # because that entry could belong to an excluded project.
            parts = found.path.relative_to(projects_dir).parts
            if not parts:
                if provenance_labels:
                    result.unreadable_excluded.append(found.path)
            elif session_label(parts[0], label_prefix) in provenance_labels:
                result.unreadable_excluded.append(found.path)
            continue
        path, skipped = found
        label = session_label(path.relative_to(projects_dir).parts[0], label_prefix)
        excluded = label in provenance_labels
        if skipped is None:
            # The modification time is unreadable, which usually means the whole file
            # is, so its response ids are lost. That is a hole in what exclusion
            # promises when the project is excluded, and one file the scan does
            # without when it is not.
            if excluded:
                result.unreadable_excluded.append(path)
            continue
        if skipped and not excluded:
            continue
        provenance_only = skipped
        result.files_scanned += 1
        try:
            with path.open(encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    if '"usage"' not in line:
                        continue
                    try:
                        record = json.loads(line)
                    except ValueError:
                        result.unparsable_lines += 1
                        continue
                    if not isinstance(record, dict):
                        continue
                    if _is_synthetic(record):
                        result.synthetic_skipped += 1
                        continue
                    if provenance_only:
                        response_id = _response_id(record)
                        if response_id is not None:
                            result.labels_by_source_event_id.setdefault(response_id, set()).add(label)
                        continue
                    event = _usage_event(record, label)
                    if event is None:
                        continue
                    # Recorded before the zero-token guard: an empty copy still names a project that
                    # carried the reply, and it may be the excluded one. Deduplication stays after the
                    # guard, so an empty record cannot hide a later billable one.
                    result.labels_by_source_event_id.setdefault(event.source_event_id, set()).add(label)
                    if event.total_tokens == 0:
                        # Nothing to bill, and a later line of the same reply may carry the counts.
                        result.empty_usage_skipped += 1
                        continue
                    if event.source_event_id in seen:
                        result.duplicates_skipped += 1
                        continue
                    seen.add(event.source_event_id)
                    result.events.append(event)
        except OSError:
            # A transcript being rewritten, or one this user cannot read, is not a
            # reason to abandon the other several thousand. In an excluded project it
            # is recorded instead, because the ids it held are what the caller is
            # relying on to leave that project's usage out.
            if excluded:
                result.unreadable_excluded.append(path)
            continue
    result.events.sort(key=lambda event: event.timestamp)
    return result


def project_label(project: str, prefix: str, *, home: Path | None = None) -> str:
    """The session label ``--exclude-project`` names, from a path or a project name.

    A value containing a path separator, naming the current or parent directory, or
    starting with ``~`` is the directory a session was started in, encoded the way
    Claude Code names its project directories; one starting with a dash is that
    encoded name. Either carries the home directory's prefix, which is dropped.
    Anything else is the project half of a label ``--dry-run`` printed, which has
    been stripped of it already: doing that again would shorten a project whose own
    path repeats the home directory.
    """
    if project in _DOT_DIRECTORIES or "/" in project or "\\" in project or project.startswith("~"):
        # resolve() rather than absolute(): Claude Code names the project from the
        # real working directory, so a symlinked path has to follow its links.
        return session_label(mangle_path(Path(project).expanduser().resolve()), prefix, home=home)
    if project.startswith("-"):
        return session_label(project, prefix, home=home)
    return _label(prefix, project)


def exclude_events(
    events: list[UsageEvent],
    *,
    labels_by_source_event_id: Mapping[str, set[str]],
    before: datetime | None = None,
    excluded_labels: frozenset[str] = frozenset(),
) -> tuple[list[UsageEvent], int, int, int]:
    """Drop events at or after ``before`` and events from excluded projects.

    ``labels_by_source_event_id`` is the scan's record of every project label a
    response id appeared under, and it decides exclusion rather than each event's
    own label: a response the excluded project also carried is already recorded by
    the gateway, so importing the kept project's copy would count that usage
    twice. The rule therefore holds whichever directory the scan reached first.

    Returns the kept events and one count per reason an event was dropped: on or
    after ``before``, a timestamp that cannot be read, and an excluded project. An
    unreadable timestamp is dropped rather than kept when ``before`` is set, and
    counted on its own, because counting it as too late would claim a time nothing
    in the event says: counting it twice is the failure this filter exists to
    prevent. Each dropped response id is counted once, since the scan keeps one
    copy of it.
    """
    kept: list[UsageEvent] = []
    too_late = unreadable = excluded = 0
    for event in events:
        if _seen_in_an_excluded_project(event, excluded_labels, labels_by_source_event_id):
            excluded += 1
            continue
        if before is not None:
            stamp = _event_time(event.timestamp)
            if stamp is None:
                unreadable += 1
                continue
            if stamp >= before:
                too_late += 1
                continue
        kept.append(event)
    return kept, too_late, unreadable, excluded


def _seen_in_an_excluded_project(
    event: UsageEvent, excluded_labels: frozenset[str], labels_by_source_event_id: Mapping[str, set[str]]
) -> bool:
    """Whether an excluded project carried this response id, not just this copy of it."""
    labels = labels_by_source_event_id.get(event.source_event_id)
    if labels is None:
        return event.session_label in excluded_labels
    return not labels.isdisjoint(excluded_labels)


def _event_time(value: str) -> datetime | None:
    """A transcript timestamp as an aware UTC datetime, or None when unreadable."""
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
