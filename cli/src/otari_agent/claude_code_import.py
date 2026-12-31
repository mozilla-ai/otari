"""Claude Code subscription sessions never route through Otari; this reads the transcripts on disk,
deduplicated by response id, into usage events.
"""

import json
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# The endpoint's identifier grammar (`_IDENT_PATTERN` in `external_usage_service`); anything outside
# it is a 422 for the whole batch.
_IDENT_ALLOWED = re.compile(r"[^A-Za-z0-9._:/\-]")
# Claude Code appends a context-window tag like `[1m]` to the model id; it is stripped because no
# price list has that id.
_CONTEXT_TAG = re.compile(r"\[[^\]]*\]")
# A project directory is the working directory with separators, dots and underscores turned into
# dashes, so the path cannot be rebuilt.
_NOT_ALPHANUMERIC = re.compile(r"[^A-Za-z0-9]")
_LEADING_DASH = re.compile(r"^-+")
# Claude Code writes `<synthetic>` lines for text it produced locally, such as API error notices; no
# request was made, so they are not imported.
_SYNTHETIC_MODEL = "<synthetic>"
_LABEL_MAX = 256
_DOT_DIRECTORIES = frozenset({".", ".."})
_DURATION = re.compile(r"^(\d+)([hdw])$")
_DURATION_UNITS = {"h": "hours", "d": "days", "w": "weeks"}

UNKNOWN_PROVIDER = "unknown"

# Only identifiable families map to a provider, else "unknown": an unpriced row is visibly unpriced,
# one priced as Anthropic is silently wrong.
_PROVIDER_BY_PREFIX: tuple[tuple[str, str], ...] = (
    ("claude", "anthropic"),
    # Open-weight and hosted by many providers, so no single provider owns the name.
    ("gpt-oss", UNKNOWN_PROVIDER),
    ("gpt", "openai"),
    ("o1", "openai"),
    ("o3", "openai"),
    ("gemini", "google"),
    ("kimi", "moonshot"),
    ("deepseek", "deepseek"),
    ("glm", "zai"),
    ("grok", "xai"),
    ("qwen", "alibaba"),
    ("mistral", "mistral"),
)


@dataclass(frozen=True)
class UsageEvent:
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
        return self.input_tokens + self.output_tokens + self.cache_read_tokens + self.cache_write_tokens

    def as_payload(self) -> dict[str, Any]:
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
            # Claude Code reports the Anthropic shape, where cache buckets are additive rather than
            # a subset of the input count.
            "cache_tokens_in_prompt": False,
            "session_label": self.session_label,
        }


@dataclass
class ScanResult:
    events: list[UsageEvent] = field(default_factory=list)
    files_scanned: int = 0
    duplicates_skipped: int = 0
    unparsable_lines: int = 0
    synthetic_skipped: int = 0
    empty_usage_skipped: int = 0
    # Every label a response id was read under, including dropped copies, since --exclude-project
    # needs the whole list.
    labels_by_source_event_id: dict[str, set[str]] = field(default_factory=dict)
    # Failures in an excluded project leave its response ids unknown, so the importer cannot promise
    # none is sent under a kept project's label.
    unreadable_excluded: list[Path] = field(default_factory=list)

    @property
    def project_labels(self) -> set[str]:
        return {label for labels in self.labels_by_source_event_id.values() for label in labels}

    @property
    def tokens_by_model(self) -> dict[str, int]:
        totals: dict[str, int] = {}
        for event in self.events:
            totals[event.model] = totals.get(event.model, 0) + event.total_tokens
        return totals


def parse_since(value: str) -> datetime:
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
    stripped = _CONTEXT_TAG.sub("", raw or "")
    cleaned = _IDENT_ALLOWED.sub("-", stripped).strip("-")
    return cleaned or "unknown"


def provider_for_model(model: str) -> str:
    lowered = model.lower()
    for prefix, provider in _PROVIDER_BY_PREFIX:
        if lowered.startswith(prefix):
            return provider
    return UNKNOWN_PROVIDER


def mangle_path(path: Path) -> str:
    """Claude Code flattens a path into one directory name by turning everything but ASCII letters
    and digits into a dash: `~/my_project` becomes `-Users-alice-my-project`.
    """
    return _NOT_ALPHANUMERIC.sub("-", path.as_posix())


def label_host(prefix: str) -> str:
    return _IDENT_ALLOWED.sub("-", prefix).strip("-") or "local"


def session_label(project_dir: str, prefix: str, *, home: Path | None = None) -> str:
    """Sessions from worktrees under `.claude/worktrees` would all label as a bare branch name, so
    the whole remaining path is kept.
    """
    trimmed = _LEADING_DASH.sub("", project_dir)
    home_prefix = _LEADING_DASH.sub("", mangle_path(home if home is not None else Path.home()))
    if home_prefix and trimmed.startswith(f"{home_prefix}-"):
        trimmed = trimmed[len(home_prefix) + 1 :]
    return _label(prefix, trimmed)


def _label(prefix: str, name: str) -> str:
    """The bound applies to the finished label and a cut separator is dropped, so `--dry-run` prints
    a name this function accepts back.
    """
    label = f"{label_host(prefix)}:{_IDENT_ALLOWED.sub('-', name).strip('-') or 'unknown'}"
    return label if len(label) <= _LABEL_MAX else label[:_LABEL_MAX].rstrip("-")


@dataclass(frozen=True)
class UnlistableDirectory:
    path: Path


def _list_transcripts(projects_dir: Path) -> tuple[list[Path], list[Path]]:
    """`Path.rglob` swallows the OSError of an unscannable directory, so its transcripts go missing
    silently; the failure is surfaced instead.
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
            # Same selection as `rglob("*.jsonl")`: subdirectories descended, symlinked ones not
            # followed, a `.jsonl` name counts even if unreadable.
            try:
                is_directory = entry.is_dir(follow_symlinks=False)
            except OSError:
                # An entry that may be a directory hides what is under it, so several failing
                # entries in one directory are held once.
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
    """`since` compares file mtime, so an appended session is re-read and its older events
    resubmitted, which the endpoint absorbs as duplicates.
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
    message = record.get("message")
    if not isinstance(message, dict):
        return None
    usage = message.get("usage")
    response_id = _response_id(record)
    timestamp = record.get("timestamp")
    if not isinstance(usage, dict) or response_id is None or not isinstance(timestamp, str):
        return None
    # `cache_creation_input_tokens` is the write total across both TTLs; the endpoint reads
    # `cache_write_1h_tokens` as the 1h share of it.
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
    message = record.get("message")
    response_id = message.get("id") if isinstance(message, dict) else None
    return response_id if isinstance(response_id, str) else None


def _is_synthetic(record: dict[str, Any]) -> bool:
    message = record.get("message")
    return isinstance(message, dict) and message.get("model") == _SYNTHETIC_MODEL


def _int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _openai_counts(usage: dict[str, Any]) -> tuple[int, int, int]:
    """`cached_tokens` is a subset of `prompt_tokens` in OpenAI's shape, so it is taken out of the
    input count.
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
    """Deduplicated by response id across the whole scan, since a resumed session can repeat a reply
    in a second transcript.
    """
    result = ScanResult()
    seen: set[str] = set()
    for found in iter_transcripts(projects_dir, since):
        if isinstance(found, UnlistableDirectory):
            # Unseen transcripts under an excluded project hide the response ids exclusion relies
            # on, so with any exclusion active an unattributable entry refuses.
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
            # An unreadable mtime usually means the whole file is unreadable, so in an excluded
            # project its response ids are lost.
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
                    # Recorded before the zero-token guard: an empty copy may come from the excluded
                    # project; deduplication stays after the guard.
                    result.labels_by_source_event_id.setdefault(event.source_event_id, set()).add(label)
                    if event.total_tokens == 0:
                        # A later line of the same reply may carry the counts.
                        result.empty_usage_skipped += 1
                        continue
                    if event.source_event_id in seen:
                        result.duplicates_skipped += 1
                        continue
                    seen.add(event.source_event_id)
                    result.events.append(event)
        except OSError:
            # A transcript being rewritten or unreadable must not abort the scan; in an excluded
            # project it is recorded because its ids must be left out.
            if excluded:
                result.unreadable_excluded.append(path)
            continue
    result.events.sort(key=lambda event: event.timestamp)
    return result


def project_label(project: str, prefix: str, *, home: Path | None = None) -> str:
    """A value with a path separator, `.`/`..` or a leading `~` is a directory; a leading dash is an
    encoded name; else a printed label.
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
    """Exclusion goes by every label a response id appeared under, not the event's own, since the
    excluded project's copy is already recorded.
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
    labels = labels_by_source_event_id.get(event.source_event_id)
    if labels is None:
        return event.session_label in excluded_labels
    return not labels.isdisjoint(excluded_labels)


def _event_time(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
