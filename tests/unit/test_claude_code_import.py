"""Unit tests for reading Claude Code transcripts into importable usage events."""

import errno
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from otari_agent import usage_import
from otari_agent.claude_code_import import (
    exclude_events,
    normalize_model,
    parse_since,
    project_label,
    provider_for_model,
    scan_transcripts,
    session_label,
)
from otari_agent.cli import cli


def _assistant_line(
    response_id: str,
    *,
    model: str = "claude-sonnet-4-5",
    timestamp: str = "2026-07-22T12:34:56.000Z",
    usage: dict[str, Any] | None = None,
) -> str:
    """One assistant line as Claude Code writes it, with only the fields read back."""
    return json.dumps(
        {
            "type": "assistant",
            "timestamp": timestamp,
            "message": {
                "id": response_id,
                "model": model,
                "usage": usage
                if usage is not None
                else {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 0},
            },
        }
    )


_HOME = Path("/Users/alice")


@pytest.fixture(autouse=True)
def pinned_home(monkeypatch: pytest.MonkeyPatch) -> None:
    """A label drops the home directory's prefix, so these tests fix a home to compare against."""
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: _HOME))


def _write_transcript(projects_dir: Path, project: str, session: str, lines: list[str]) -> Path:
    path = projects_dir / project / f"{session}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _fail_opening(monkeypatch: pytest.MonkeyPatch, *blocked: Path) -> None:
    """Make these transcripts unreadable, the way a permission bit or a vanished file does."""
    real_open = Path.open

    def exploding_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self in blocked:
            raise OSError(errno.EACCES, "permission denied")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", exploding_open)


def _fail_statting(monkeypatch: pytest.MonkeyPatch, *blocked: Path) -> None:
    """Make these transcripts' modification times unreadable, which is what --since reads first."""
    real_stat = Path.stat

    def exploding_stat(self: Path, **kwargs: Any) -> os.stat_result:
        if self in blocked:
            raise OSError(errno.ENOENT, "gone")
        return real_stat(self, **kwargs)

    monkeypatch.setattr(Path, "stat", exploding_stat)


def _fail_listing(monkeypatch: pytest.MonkeyPatch, *blocked: Path) -> None:
    """Make these directories unlistable, the way a permission bit on a directory does.

    A directory the process cannot read is what pathlib drops without a word, so this
    has to raise where the scan asks for the listing rather than at the open, which
    only ever reaches a file the scan has already found.
    """
    real_scandir = os.scandir

    def exploding_scandir(path: Any = ".") -> Any:
        if Path(path) in blocked:
            raise PermissionError(errno.EACCES, "permission denied", str(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", exploding_scandir)


class _UnclassifiableEntry:
    """A ``DirEntry`` whose type cannot be read, as on a filesystem that reports ``DT_UNKNOWN``."""

    def __init__(self, entry: os.DirEntry[str]) -> None:
        self._entry = entry

    def __getattr__(self, name: str) -> Any:
        return getattr(self._entry, name)

    def is_dir(self, *, follow_symlinks: bool = True) -> bool:
        raise PermissionError(errno.EACCES, "permission denied", self._entry.path)


def _fail_classifying(monkeypatch: pytest.MonkeyPatch, *blocked: Path) -> None:
    """Make these entries unclassifiable, the way the ``lstat`` behind ``is_dir`` fails.

    A directory can list fine and still hold an entry whose type is a syscall of its
    own, so the failure is raised where the entry is classified rather than where the
    directory is listed.
    """
    real_scandir = os.scandir

    class _Listing:
        def __init__(self, path: Any = ".") -> None:
            self._iterator = real_scandir(path)

        def __enter__(self) -> list[Any]:
            return [
                _UnclassifiableEntry(entry) if Path(entry.path) in blocked else entry
                for entry in self._iterator.__enter__()
            ]

        def __exit__(self, *exc: Any) -> Any:
            return self._iterator.__exit__(*exc)

    monkeypatch.setattr(os, "scandir", _Listing)


def test_repeated_response_ids_are_counted_once(tmp_path: Path) -> None:
    """A reply spans several transcript lines under one response id; that is one API call."""
    _write_transcript(
        tmp_path,
        "-Users-alice-Projects-otari",
        "session-a",
        [_assistant_line("msg_01"), _assistant_line("msg_01"), _assistant_line("msg_02")],
    )

    result = scan_transcripts(tmp_path, label_prefix="host")

    assert [event.source_event_id for event in result.events] == ["msg_01", "msg_02"]
    assert result.duplicates_skipped == 1


def test_a_response_id_repeated_across_sessions_is_still_one_event(tmp_path: Path) -> None:
    """A resumed session re-records earlier replies; the scan is deduplicated globally."""
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-a", [_assistant_line("msg_01")])
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-b", [_assistant_line("msg_01")])

    result = scan_transcripts(tmp_path, label_prefix="host")

    assert len(result.events) == 1
    assert result.files_scanned == 2


def test_a_repeated_response_id_records_every_project_it_was_seen_in(tmp_path: Path) -> None:
    """The kept copy is the first directory in sorted order, so exclusion needs all of them."""
    _write_transcript(tmp_path, "-Users-alice-work-acme", "session-a", [_assistant_line("msg_01")])
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-b", [_assistant_line("msg_01")])

    result = scan_transcripts(tmp_path, label_prefix="box")

    assert [event.session_label for event in result.events] == ["box:Projects-otari"]
    assert result.labels_by_source_event_id == {"msg_01": {"box:work-acme", "box:Projects-otari"}}
    assert result.project_labels == {"box:work-acme", "box:Projects-otari"}


def test_cache_writes_report_the_total_with_the_1h_share_inside_it(tmp_path: Path) -> None:
    """The endpoint reads the 1h count as a subset of the write total, not as writes on top of it."""
    _write_transcript(
        tmp_path,
        "-Users-alice-Projects-otari",
        "session-a",
        [
            _assistant_line(
                "msg_01",
                usage={
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "cache_read_input_tokens": 4000,
                    "cache_creation_input_tokens": 1200,
                    "cache_creation": {"ephemeral_1h_input_tokens": 900, "ephemeral_5m_input_tokens": 300},
                },
            )
        ],
    )

    result = scan_transcripts(tmp_path, label_prefix="host")
    event = result.events[0]

    assert (event.cache_write_tokens, event.cache_write_1h_tokens) == (1200, 900)
    assert (event.input_tokens, event.output_tokens, event.cache_read_tokens) == (100, 20, 4000)
    assert event.as_payload()["cache_tokens_in_prompt"] is False
    assert result.tokens_by_model == {event.model: 100 + 20 + 4000 + 1200}


def test_a_1h_share_above_its_cache_total_is_clamped_to_the_total(tmp_path: Path) -> None:
    """An inconsistent transcript never reports more 1h writes than writes."""
    _write_transcript(
        tmp_path,
        "-Users-alice-Projects-otari",
        "session-a",
        [
            _assistant_line(
                "msg_01",
                usage={
                    "cache_creation_input_tokens": 100,
                    "cache_creation": {"ephemeral_1h_input_tokens": 400},
                },
            )
        ],
    )

    event = scan_transcripts(tmp_path, label_prefix="host").events[0]

    assert (event.cache_write_tokens, event.cache_write_1h_tokens) == (100, 100)


def test_openai_shaped_usage_is_read_when_the_anthropic_keys_are_absent(tmp_path: Path) -> None:
    """A backend behind ANTHROPIC_BASE_URL can report OpenAI's usage keys instead."""
    _write_transcript(
        tmp_path,
        "-Users-alice-Projects-otari",
        "session-a",
        [
            _assistant_line(
                "msg_b",
                model="z-ai/glm-5.3",
                usage={"prompt_tokens": 1200, "completion_tokens": 300, "total_tokens": 1500},
            )
        ],
    )

    result = scan_transcripts(tmp_path, label_prefix="host")
    event = result.events[0]

    assert (event.input_tokens, event.output_tokens, event.cache_read_tokens) == (1200, 300, 0)
    assert result.tokens_by_model == {"z-ai/glm-5.3": 1500}


def test_openai_cached_tokens_are_taken_out_of_the_input_count(tmp_path: Path) -> None:
    """Cached tokens are a subset of the prompt there, while the event declares them additive."""
    _write_transcript(
        tmp_path,
        "-Users-alice-Projects-otari",
        "session-a",
        [
            _assistant_line(
                "msg_01",
                usage={
                    "prompt_tokens": 1000,
                    "completion_tokens": 50,
                    "prompt_tokens_details": {"cached_tokens": 800},
                },
            )
        ],
    )

    event = scan_transcripts(tmp_path, label_prefix="host").events[0]

    assert (event.input_tokens, event.output_tokens, event.cache_read_tokens) == (200, 50, 800)
    assert event.as_payload()["cache_tokens_in_prompt"] is False


def test_openai_cached_tokens_above_the_prompt_are_clamped(tmp_path: Path) -> None:
    """An inconsistent line never reports more cached tokens than the prompt it came in."""
    _write_transcript(
        tmp_path,
        "-Users-alice-Projects-otari",
        "session-a",
        [
            _assistant_line(
                "msg_01",
                usage={"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 400}},
            )
        ],
    )

    event = scan_transcripts(tmp_path, label_prefix="host").events[0]

    assert (event.input_tokens, event.cache_read_tokens) == (0, 100)


def test_anthropic_counts_win_over_openai_keys_on_the_same_line(tmp_path: Path) -> None:
    """The OpenAI shape is a fallback, so a line carrying both keeps Anthropic's counts."""
    _write_transcript(
        tmp_path,
        "-Users-alice-Projects-otari",
        "session-a",
        [
            _assistant_line(
                "msg_01",
                usage={"input_tokens": 10, "output_tokens": 5, "prompt_tokens": 999, "completion_tokens": 999},
            )
        ],
    )

    event = scan_transcripts(tmp_path, label_prefix="host").events[0]

    assert (event.input_tokens, event.output_tokens) == (10, 5)


@pytest.mark.parametrize(
    "usage",
    [
        {"input_tokens": 0, "output_tokens": 0},
        {"total_tokens": 1500},
        {},
        {"prompt_tokens": "1200"},
    ],
)
def test_lines_without_readable_token_counts_are_skipped_and_counted(tmp_path: Path, usage: dict[str, Any]) -> None:
    """An empty row is not worth posting, and a silent drop reads as no usage."""
    _write_transcript(
        tmp_path,
        "-Users-alice-Projects-otari",
        "session-a",
        [_assistant_line("msg_empty", usage=usage), _assistant_line("msg_ok")],
    )

    result = scan_transcripts(tmp_path, label_prefix="host")

    assert [event.source_event_id for event in result.events] == ["msg_ok"]
    assert result.empty_usage_skipped == 1


def test_an_empty_line_does_not_shadow_a_later_line_of_the_same_reply(tmp_path: Path) -> None:
    """The skip runs before deduplication, so the line that does carry counts still imports."""
    _write_transcript(
        tmp_path,
        "-Users-alice-Projects-otari",
        "session-a",
        [
            _assistant_line("msg_01", usage={"input_tokens": 0, "output_tokens": 0}),
            _assistant_line("msg_01", usage={"input_tokens": 7, "output_tokens": 3}),
        ],
    )

    result = scan_transcripts(tmp_path, label_prefix="host")
    event = result.events[0]

    assert [event.source_event_id for event in result.events] == ["msg_01"]
    assert (event.input_tokens, event.output_tokens) == (7, 3)
    assert result.empty_usage_skipped == 1
    assert result.duplicates_skipped == 0


def test_the_reported_glm_transcript_imports_every_token_it_carries(tmp_path: Path) -> None:
    """The transcript from issue 3491: two of its four lines carry counts in OpenAI's shape or not at all."""
    _write_transcript(
        tmp_path,
        "-Users-alice-Projects-otari",
        "session-a",
        [
            _assistant_line("msg_a", model="z-ai/glm-5.3", usage={"input_tokens": 0, "output_tokens": 0}),
            _assistant_line("msg_b", model="z-ai/glm-5.3", usage={"prompt_tokens": 1200, "completion_tokens": 300}),
            _assistant_line("msg_c", model="z-ai/glm-5.3", usage={"input_tokens": 1200, "output_tokens": 300}),
            _assistant_line("msg_d", model="deepseek-v4", usage={"input_tokens": 500, "output_tokens": 100}),
        ],
    )

    result = scan_transcripts(tmp_path, label_prefix="host")

    assert [event.source_event_id for event in result.events] == ["msg_b", "msg_c", "msg_d"]
    assert result.tokens_by_model == {"z-ai/glm-5.3": 3000, "deepseek-v4": 600}
    assert result.empty_usage_skipped == 1


def test_locally_generated_messages_are_not_imported(tmp_path: Path) -> None:
    """Claude Code writes an API error notice itself, with a usage block and no request behind it."""
    _write_transcript(
        tmp_path,
        "-Users-alice-Projects-otari",
        "session-a",
        [
            _assistant_line("msg_01"),
            _assistant_line("msg_syn", model="<synthetic>", usage={"input_tokens": 0, "output_tokens": 0}),
        ],
    )

    result = scan_transcripts(tmp_path, label_prefix="host")

    assert [event.source_event_id for event in result.events] == ["msg_01"]
    assert result.synthetic_skipped == 1
    assert all(event.model != "synthetic" for event in result.events)


@pytest.mark.parametrize(
    "line",
    [
        json.dumps(
            {"message": "a string, not an object", "usage": {"input_tokens": 1}, "timestamp": "2026-07-22T12:34:56Z"}
        ),
        json.dumps({"message": {"id": "msg_01", "usage": "not-a-dict"}, "timestamp": "2026-07-22T12:34:56Z"}),
        json.dumps({"message": {"usage": {"input_tokens": 1}}, "timestamp": "2026-07-22T12:34:56Z"}),
        json.dumps({"message": {"id": 17, "usage": {"input_tokens": 1}}, "timestamp": "2026-07-22T12:34:56Z"}),
        json.dumps({"message": {"id": "msg_01", "usage": {"input_tokens": 1}}}),
        json.dumps(["usage", "in a list rather than an object"]),
    ],
)
def test_malformed_usage_lines_are_skipped_without_failing_the_scan(tmp_path: Path, line: str) -> None:
    """A transcript is a log, not a schema. One odd line must not cost the other thousands."""
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-a", [line, _assistant_line("msg_ok")])

    result = scan_transcripts(tmp_path, label_prefix="host")

    assert [event.source_event_id for event in result.events] == ["msg_ok"]


def test_an_unreadable_transcript_does_not_abort_the_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One file being rewritten or unreadable must not lose the rest of the corpus."""
    (tmp_path / "-Users-alice-Projects-otari").mkdir(parents=True)
    # A directory named like a transcript is not one, and a file this user cannot open
    # is one transcript lost rather than the corpus.
    (tmp_path / "-Users-alice-Projects-otari" / "unreadable.jsonl").mkdir()
    blocked = _write_transcript(
        tmp_path, "-Users-alice-Projects-otari", "session-blocked", [_assistant_line("msg_lost")]
    )
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-a", [_assistant_line("msg_01")])
    _fail_opening(monkeypatch, blocked)

    result = scan_transcripts(tmp_path, label_prefix="host")

    assert [event.source_event_id for event in result.events] == ["msg_01"]
    assert result.files_scanned == 2
    assert result.unreadable_excluded == []


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("claude-sonnet-4-5[1m]", "claude-sonnet-4-5"),
        ("claude-opus-4-6", "claude-opus-4-6"),
        ("openai/gpt-5-mini", "openai/gpt-5-mini"),
        ("weird model!name", "weird-model-name"),
        ("[1m]", "unknown"),
        (None, "unknown"),
    ],
)
def test_model_ids_are_folded_into_the_endpoint_grammar(raw: str | None, expected: str) -> None:
    """A bracketed context tag names a window, not a priced model, and the grammar rejects it anyway."""
    assert normalize_model(raw) == expected


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-opus-4-6", "anthropic"),
        ("gpt-5-mini", "openai"),
        ("gemini-2-5-pro", "google"),
        ("kimi-k2", "moonshot"),
        ("deepseek-v4-flash", "deepseek"),
        ("glm-4.7", "zai"),
        ("grok-4.6", "xai"),
        ("qwen3-next-80b-a3b-thinking", "alibaba"),
        ("mistral-large-latest", "mistral"),
        ("gpt-oss-120b", "unknown"),
        ("llama-3.1-70b", "unknown"),
        ("something-local", "unknown"),
    ],
)
def test_provider_is_admitted_unknown_rather_than_guessed(model: str, expected: str) -> None:
    """An unpriced row is visibly unpriced; one priced as the wrong provider is silently wrong."""
    assert provider_for_model(model) == expected


@pytest.mark.parametrize(
    ("project_dir", "expected"),
    [
        ("-Users-alice-Projects-otari", "box:Projects-otari"),
        # The last segment alone would label this "box:files", naming a project it
        # is not, and every worktree under .claude/worktrees after its branch.
        ("-Users-alice-otari-files", "box:otari-files"),
        ("-Users-alice-otari--claude-worktrees-issue-42", "box:otari--claude-worktrees-issue-42"),
        # Outside the home directory there is no prefix to drop.
        ("-opt-src-app", "box:opt-src-app"),
        ("plain", "box:plain"),
        ("", "box:unknown"),
    ],
)
def test_session_label_drops_the_home_prefix_and_keeps_the_rest(project_dir: str, expected: str) -> None:
    """The directory name is a mangled path: the home prefix is noise, the rest identifies the project."""
    assert session_label(project_dir, "box", home=_HOME) == expected


def test_session_label_stays_within_the_endpoints_length_bound() -> None:
    """A deeply nested working directory must not push the label past max_length=256."""
    label = session_label("-opt" + "-segment" * 100, "box")
    # The bound is a maximum: truncation drops the separator it cut in half.
    assert 250 < len(label) <= 256
    assert not label.endswith("-")


def test_since_skips_transcripts_by_modification_time(tmp_path: Path) -> None:
    """A run can skip whole files without opening them."""
    old = _write_transcript(tmp_path, "-Users-alice-Projects-old", "session-old", [_assistant_line("msg_old")])
    _write_transcript(tmp_path, "-Users-alice-Projects-new", "session-new", [_assistant_line("msg_new")])
    stale = time.time() - timedelta(days=30).total_seconds()
    os.utime(old, (stale, stale))

    result = scan_transcripts(tmp_path, label_prefix="host", since=datetime.now(timezone.utc) - timedelta(days=1))

    assert [event.source_event_id for event in result.events] == ["msg_new"]
    assert result.files_scanned == 1


def test_a_skipped_excluded_transcript_is_still_read_for_its_response_ids(tmp_path: Path) -> None:
    """Exclusion is decided by every copy of a reply, so a file --since skips cannot be one it never saw."""
    stale = _write_transcript(tmp_path, "-Users-alice-work-acme", "session-a", [_assistant_line("msg_shared")])
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-b", [_assistant_line("msg_shared")])
    old = time.time() - timedelta(days=30).total_seconds()
    os.utime(stale, (old, old))
    since = datetime.now(timezone.utc) - timedelta(days=1)

    with_provenance = scan_transcripts(
        tmp_path, label_prefix="box", since=since, provenance_labels=frozenset({"box:work-acme"})
    )
    without = scan_transcripts(tmp_path, label_prefix="box", since=since)

    assert [event.source_event_id for event in with_provenance.events] == ["msg_shared"]
    assert with_provenance.labels_by_source_event_id == {"msg_shared": {"box:work-acme", "box:Projects-otari"}}
    assert with_provenance.project_labels == {"box:work-acme", "box:Projects-otari"}
    # Without a label to read for, the mtime skip costs nothing: the file is not opened.
    assert without.labels_by_source_event_id == {"msg_shared": {"box:Projects-otari"}}
    assert without.files_scanned == 1


def test_lines_without_usage_are_ignored_and_bad_json_is_counted(tmp_path: Path) -> None:
    """A transcript carries user turns and tool results too, and can be truncated mid-write."""
    _write_transcript(
        tmp_path,
        "-Users-alice-Projects-otari",
        "session-a",
        [
            json.dumps({"type": "user", "message": {"role": "user"}}),
            '{"message": {"usage": {"input_tokens": 1}',
            _assistant_line("msg_01"),
        ],
    )

    result = scan_transcripts(tmp_path, label_prefix="host")

    assert len(result.events) == 1
    assert result.unparsable_lines == 1


def test_a_missing_projects_directory_is_empty_not_an_error(tmp_path: Path) -> None:
    assert scan_transcripts(tmp_path / "absent", label_prefix="host").events == []


@pytest.mark.parametrize(
    ("value", "expected_delta"),
    [("24h", timedelta(hours=24)), ("7d", timedelta(days=7)), ("2w", timedelta(weeks=2))],
)
def test_since_accepts_durations(value: str, expected_delta: timedelta) -> None:
    parsed = parse_since(value)
    assert abs((datetime.now(timezone.utc) - parsed) - expected_delta) < timedelta(seconds=5)


def test_since_accepts_a_bare_date_as_utc_midnight() -> None:
    assert parse_since("2026-07-22") == datetime(2026, 7, 22, tzinfo=timezone.utc)


def test_since_rejects_nonsense() -> None:
    with pytest.raises(ValueError, match="neither an ISO-8601"):
        parse_since("last tuesday")


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeClient:
    """Stands in for httpx.Client, recording what a run would have sent."""

    posted: list[dict[str, Any]] = []
    response = _FakeResponse(200, {"accepted": 1, "duplicate": 0, "rejected": 0, "errors": []})
    # Consumed one per post when set, for a run whose batches must answer differently.
    responses: list[Any] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __enter__(self) -> "_FakeClient":
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def post(self, url: str, *, json: dict[str, Any], headers: dict[str, str]) -> _FakeResponse:
        type(self).posted.append({"url": url, "body": json, "headers": headers})
        queued = type(self).responses
        outcome = queued.pop(0) if queued else type(self).response
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture
def fake_httpx(monkeypatch: pytest.MonkeyPatch) -> type[_FakeClient]:
    import httpx

    _FakeClient.posted = []
    _FakeClient.responses = []
    _FakeClient.response = _FakeResponse(200, {"accepted": 1, "duplicate": 0, "rejected": 0, "errors": []})
    monkeypatch.setattr(httpx, "Client", _FakeClient)
    return _FakeClient


def test_the_default_transcripts_directory_follows_claude_config_dir(
    tmp_path: Path, fake_httpx: type[_FakeClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLAUDE_CONFIG_DIR moves where Claude Code keeps its session history, transcripts included."""
    config_dir = tmp_path / "elsewhere"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config_dir))
    _write_transcript(config_dir / "projects", "-Users-alice-Projects-otari", "session-a", [_assistant_line("msg_01")])

    result = CliRunner().invoke(cli, ["import", "claude-code", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert "1 event(s)" in result.output


def test_the_default_transcripts_directory_is_read_when_the_command_runs(
    tmp_path: Path, fake_httpx: type[_FakeClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default is resolved per invocation, so a home or variable set after import still counts."""
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "first"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "second"))
    _write_transcript(tmp_path / "second" / "projects", "-Users-alice-p", "session-a", [_assistant_line("msg_01")])

    result = CliRunner().invoke(cli, ["import", "claude-code", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert "1 event(s)" in result.output


def test_dry_run_reports_totals_and_sends_nothing(tmp_path: Path, fake_httpx: type[_FakeClient]) -> None:
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-a", [_assistant_line("msg_01")])

    result = CliRunner().invoke(
        cli,
        ["import", "claude-code", "--projects-dir", str(tmp_path), "--api-key", "gw-test", "--dry-run"],
    )

    assert result.exit_code == 0, result.output
    assert "1 event(s)" in result.output
    assert "Dry run: nothing was sent." in result.output
    assert fake_httpx.posted == []


def test_a_run_posts_the_batch_to_the_external_events_endpoint(tmp_path: Path, fake_httpx: type[_FakeClient]) -> None:
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-a", [_assistant_line("msg_01")])

    result = CliRunner().invoke(
        cli,
        [
            "import",
            "claude-code",
            "--projects-dir",
            str(tmp_path),
            "--url",
            "http://gateway.test/",
            "--api-key",
            "gw-test",
            "--user-id",
            "alice",
            "--label-prefix",
            "box",
        ],
    )

    assert result.exit_code == 0, result.output
    assert len(fake_httpx.posted) == 1
    sent = fake_httpx.posted[0]
    assert sent["url"] == "http://gateway.test/api/v1/usage/external-events"
    assert sent["headers"]["Authorization"] == "Bearer gw-test"
    assert sent["body"]["source"] == "claude_code"
    assert sent["body"]["user_id"] == "alice"
    assert sent["body"]["events"][0]["session_label"] == "box:Projects-otari"
    assert "prompt" not in sent["body"]["events"][0]


def test_an_empty_scan_sends_nothing(tmp_path: Path, fake_httpx: type[_FakeClient]) -> None:
    result = CliRunner().invoke(cli, ["import", "claude-code", "--projects-dir", str(tmp_path), "--api-key", "gw-test"])

    assert result.exit_code == 0
    assert "Nothing to import." in result.output
    assert fake_httpx.posted == []


def test_a_refused_batch_exits_non_zero(tmp_path: Path, fake_httpx: type[_FakeClient]) -> None:
    """A silent success on a refused import would leave a gap nobody goes looking for."""
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-a", [_assistant_line("msg_01")])
    fake_httpx.response = _FakeResponse(403, {"detail": "key is not budget-exempt"})

    result = CliRunner().invoke(cli, ["import", "claude-code", "--projects-dir", str(tmp_path), "--api-key", "gw-test"])

    assert result.exit_code == 1
    assert "403" in result.output
    assert "key is not budget-exempt" in result.output


def test_events_rejected_individually_also_exit_non_zero(tmp_path: Path, fake_httpx: type[_FakeClient]) -> None:
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-a", [_assistant_line("msg_01")])
    fake_httpx.response = _FakeResponse(
        200,
        {"accepted": 0, "duplicate": 0, "rejected": 1, "errors": [{"index": 0, "detail": "no price"}]},
    )

    result = CliRunner().invoke(cli, ["import", "claude-code", "--projects-dir", str(tmp_path), "--api-key", "gw-test"])

    assert result.exit_code == 1
    assert "no price" in result.output


def test_a_bad_since_is_a_usage_error(tmp_path: Path, fake_httpx: type[_FakeClient]) -> None:
    result = CliRunner().invoke(
        cli,
        ["import", "claude-code", "--projects-dir", str(tmp_path), "--api-key", "gw-test", "--since", "yesterday"],
    )

    assert result.exit_code == 2
    assert "--since" in result.output


def test_a_credential_is_only_required_to_send(tmp_path: Path, fake_httpx: type[_FakeClient]) -> None:
    """A dry run reaches nothing, so it must not demand a key to preview a scan."""
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-a", [_assistant_line("msg_01")])

    preview = CliRunner().invoke(cli, ["import", "claude-code", "--projects-dir", str(tmp_path), "--dry-run"])
    send = CliRunner().invoke(cli, ["import", "claude-code", "--projects-dir", str(tmp_path)])

    assert preview.exit_code == 0, preview.output
    assert fake_httpx.posted == []
    assert send.exit_code == 2
    assert "OTARI_MASTER_KEY" in send.output


def test_the_master_key_env_var_also_supplies_the_credential(tmp_path: Path, fake_httpx: type[_FakeClient]) -> None:
    """Either credential the endpoint accepts should be readable from its own env var."""
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-a", [_assistant_line("msg_01")])

    result = CliRunner(env={"OTARI_MASTER_KEY": "master-secret"}).invoke(
        cli, ["import", "claude-code", "--projects-dir", str(tmp_path), "--user-id", "alice"]
    )

    assert result.exit_code == 0, result.output
    assert fake_httpx.posted[0]["headers"]["Authorization"] == "Bearer master-secret"


def test_the_first_event_is_posted_alone_before_the_rest(tmp_path: Path, fake_httpx: type[_FakeClient]) -> None:
    """A mistake that rejects every event should cost one request to discover, not all of them."""
    _write_transcript(
        tmp_path,
        "-Users-alice-Projects-otari",
        "session-a",
        [_assistant_line(f"msg_{index:02d}") for index in range(5)],
    )
    fake_httpx.responses = [
        _FakeResponse(200, {"accepted": 1, "duplicate": 0, "rejected": 0, "errors": []}),
        _FakeResponse(200, {"accepted": 4, "duplicate": 0, "rejected": 0, "errors": []}),
    ]

    result = CliRunner().invoke(cli, ["import", "claude-code", "--projects-dir", str(tmp_path), "--api-key", "gw-test"])

    assert result.exit_code == 0, result.output
    assert [len(post["body"]["events"]) for post in fake_httpx.posted] == [1, 4]
    assert "Imported 5 event(s)" in result.output


def test_a_rejected_first_event_stops_the_import(tmp_path: Path, fake_httpx: type[_FakeClient]) -> None:
    """An unknown user_id rejects every event, so the rest must not be sent to learn that twice."""
    _write_transcript(
        tmp_path,
        "-Users-alice-Projects-otari",
        "session-a",
        [_assistant_line(f"msg_{index:02d}") for index in range(5)],
    )
    fake_httpx.response = _FakeResponse(
        200,
        {
            "accepted": 0,
            "duplicate": 0,
            "rejected": 1,
            "errors": [{"index": 0, "detail": "user_id 'ghost' not found."}],
        },
    )

    result = CliRunner().invoke(
        cli,
        ["import", "claude-code", "--projects-dir", str(tmp_path), "--api-key", "gw-test", "--user-id", "ghost"],
    )

    assert result.exit_code == 1
    assert len(fake_httpx.posted) == 1
    assert "not found" in result.output
    assert "remaining 4" in result.output


def test_a_refused_first_batch_stops_the_import(tmp_path: Path, fake_httpx: type[_FakeClient]) -> None:
    """A 403 on the preflight is the whole run's answer; sending the rest only repeats it."""
    _write_transcript(
        tmp_path,
        "-Users-alice-Projects-otari",
        "session-a",
        [_assistant_line(f"msg_{index:02d}") for index in range(5)],
    )
    fake_httpx.response = _FakeResponse(403, {"detail": "key is not budget-exempt"})

    result = CliRunner().invoke(cli, ["import", "claude-code", "--projects-dir", str(tmp_path), "--api-key", "gw-test"])

    assert result.exit_code == 1
    assert len(fake_httpx.posted) == 1
    assert "Batch 1 of 2 was refused" in result.output
    assert "Nothing else was sent" in result.output


def test_a_transport_failure_stops_with_a_message_rather_than_a_traceback(
    tmp_path: Path, fake_httpx: type[_FakeClient]
) -> None:
    """A long backfill can lose its connection; re-running it is safe and should say so."""
    import httpx

    _write_transcript(
        tmp_path,
        "-Users-alice-Projects-otari",
        "session-a",
        [_assistant_line(f"msg_{index:02d}") for index in range(3)],
    )
    fake_httpx.responses = [
        _FakeResponse(200, {"accepted": 1, "duplicate": 0, "rejected": 0, "errors": []}),
        httpx.ConnectError("connection reset"),
    ]

    result = CliRunner().invoke(cli, ["import", "claude-code", "--projects-dir", str(tmp_path), "--api-key", "gw-test"])

    assert result.exit_code == 1
    assert "Import stopped after 1 event(s)" in result.output
    assert "duplicates" in result.output


def test_a_batch_size_above_the_endpoints_cap_is_a_usage_error(tmp_path: Path, fake_httpx: type[_FakeClient]) -> None:
    """The cap belongs to the endpoint, so the CLI reads it rather than restating a number."""
    from otari_agent.usage_import import MAX_EVENTS_PER_BATCH

    result = CliRunner().invoke(
        cli,
        [
            "import",
            "claude-code",
            "--projects-dir",
            str(tmp_path),
            "--api-key",
            "gw-test",
            "--batch-size",
            str(MAX_EVENTS_PER_BATCH + 1),
        ],
    )

    assert result.exit_code == 2
    assert str(MAX_EVENTS_PER_BATCH) in result.output


def test_undecodable_lines_are_reported_rather_than_silently_dropped(
    tmp_path: Path, fake_httpx: type[_FakeClient]
) -> None:
    """A truncated transcript finds nothing to import, and silence there reads as no usage."""
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-a", ['{"message": {"usage": {"input'])

    result = CliRunner().invoke(cli, ["import", "claude-code", "--projects-dir", str(tmp_path), "--dry-run"])

    assert result.exit_code == 0, result.output
    assert "1 line(s) could not be decoded" in result.output
    assert "Nothing to import." in result.output


def test_lines_without_token_counts_are_reported_rather_than_silently_dropped(
    tmp_path: Path, fake_httpx: type[_FakeClient]
) -> None:
    """A line whose usage this command cannot read is skipped, and the run says so."""
    _write_transcript(
        tmp_path, "-Users-alice-Projects-otari", "session-a", [_assistant_line("msg_01", usage={"total_tokens": 10})]
    )

    result = CliRunner().invoke(cli, ["import", "claude-code", "--projects-dir", str(tmp_path), "--dry-run"])

    assert result.exit_code == 0, result.output
    assert "1 line(s) carried no token counts" in result.output
    assert "Nothing to import." in result.output
    assert fake_httpx.posted == []


def test_a_transcript_that_vanishes_mid_scan_does_not_abort_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--since stats every file, and one that cannot be stat'd is not a reason to stop."""
    _write_transcript(tmp_path, "-Users-alice-Projects-a", "session-a", [_assistant_line("msg_01")])
    kept = _write_transcript(tmp_path, "-Users-alice-Projects-b", "session-b", [_assistant_line("msg_02")])
    real_stat = Path.stat

    def exploding_stat(self: Path, **kwargs: Any) -> os.stat_result:
        if self.suffix == ".jsonl" and self != kept:
            raise OSError(errno.ENOENT, "gone")
        return real_stat(self, **kwargs)

    monkeypatch.setattr(Path, "stat", exploding_stat)

    result = scan_transcripts(tmp_path, label_prefix="host", since=datetime.now(timezone.utc) - timedelta(days=1))

    assert [event.source_event_id for event in result.events] == ["msg_02"]


def test_api_root_matches_the_gateway() -> None:
    """The import endpoint's prefix is spelled twice, once per side; they must agree."""
    from gateway.core.config import API_ROOT

    assert usage_import.API_ROOT == API_ROOT


def test_before_keeps_only_events_earlier_than_the_cutoff(tmp_path: Path) -> None:
    """A call at the cutoff is left out: routing or exporting from that moment already recorded it."""
    _write_transcript(
        tmp_path,
        "-Users-alice-Projects-otari",
        "session-a",
        [
            _assistant_line("msg_early", timestamp="2026-07-01T12:00:00.000Z"),
            _assistant_line("msg_at_cutoff", timestamp="2026-07-10T00:00:00.000Z"),
            _assistant_line("msg_late", timestamp="2026-07-20T12:00:00.000Z"),
        ],
    )
    result = scan_transcripts(tmp_path, label_prefix="host")

    kept, too_late, unreadable, excluded = exclude_events(
        result.events,
        labels_by_source_event_id=result.labels_by_source_event_id,
        before=datetime(2026, 7, 10, tzinfo=timezone.utc),
    )

    assert [event.source_event_id for event in kept] == ["msg_early"]
    assert (too_late, unreadable, excluded) == (2, 0, 0)


def test_an_unreadable_timestamp_is_left_out_when_before_is_set(tmp_path: Path) -> None:
    """An event that cannot be placed before the cutoff may be a duplicate, so counting it is the risk."""
    _write_transcript(
        tmp_path, "-Users-alice-Projects-otari", "session-a", [_assistant_line("msg_01", timestamp="not a time")]
    )
    result = scan_transcripts(tmp_path, label_prefix="host")

    kept, too_late, unreadable, _ = exclude_events(
        result.events,
        labels_by_source_event_id=result.labels_by_source_event_id,
        before=datetime(2026, 7, 10, tzinfo=timezone.utc),
    )
    unfiltered, _, _, _ = exclude_events(result.events, labels_by_source_event_id=result.labels_by_source_event_id)

    assert kept == []
    assert (too_late, unreadable) == (0, 1)
    assert [event.source_event_id for event in unfiltered] == ["msg_01"]


def test_excluded_projects_are_left_out_by_label(tmp_path: Path) -> None:
    _write_transcript(tmp_path, "-Users-alice-work-acme", "session-a", [_assistant_line("msg_acme")])
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-b", [_assistant_line("msg_otari")])
    result = scan_transcripts(tmp_path, label_prefix="box")

    kept, too_late, unreadable, excluded = exclude_events(
        result.events,
        labels_by_source_event_id=result.labels_by_source_event_id,
        excluded_labels=frozenset({"box:work-acme"}),
    )

    assert [event.source_event_id for event in kept] == ["msg_otari"]
    assert (too_late, unreadable, excluded) == (0, 0, 1)


def test_an_event_that_is_both_late_and_excluded_is_counted_once(tmp_path: Path) -> None:
    """The counts say why an event was left out, so an event belongs to one filter only."""
    _write_transcript(
        tmp_path,
        "-Users-alice-work-acme",
        "session-a",
        [_assistant_line("msg_late", timestamp="2026-07-20T12:00:00.000Z")],
    )
    result = scan_transcripts(tmp_path, label_prefix="box")

    kept, too_late, unreadable, excluded = exclude_events(
        result.events,
        labels_by_source_event_id=result.labels_by_source_event_id,
        before=datetime(2026, 7, 10, tzinfo=timezone.utc),
        excluded_labels=frozenset({"box:work-acme"}),
    )

    assert kept == []
    assert (too_late, unreadable, excluded) == (0, 0, 1)


@pytest.mark.parametrize(
    "project",
    [
        "/Users/alice/work/acme",
        "-Users-alice-work-acme",
        "work-acme",
        pytest.param(
            "~/work/acme",
            marks=pytest.mark.skipif(os.name == "nt", reason="expanduser reads USERPROFILE on Windows"),
        ),
    ],
)
def test_project_label_accepts_a_path_a_directory_name_or_a_listed_name(
    project: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dry run prints the project half of the label, so every accepted spelling reduces to it."""
    monkeypatch.setenv("HOME", str(_HOME))

    assert project_label(project, "box") == "box:work-acme"


@pytest.mark.skipif(os.name == "nt", reason="creating a symlink needs extra privileges on Windows")
def test_project_label_follows_a_symlinked_directory(tmp_path: Path) -> None:
    """Claude Code names a project from the real working directory, so a symlinked path has to resolve."""
    real = tmp_path / "real" / "acme"
    real.mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(real.parent, target_is_directory=True)

    label = project_label(str(link / "acme"), "box")

    assert label == project_label(str(real), "box")


def test_a_path_with_an_underscore_names_the_project_claude_code_names() -> None:
    """Claude Code writes an underscore as a dash, so both spellings have to reach one label."""
    scanned = session_label("-Users-alice-my-project-app", "box", home=_HOME)

    assert project_label("/Users/alice/my_project/app", "box") == scanned == "box:my-project-app"


def test_a_home_with_an_at_sign_is_still_left_out_of_the_label() -> None:
    assert session_label("-home-j-corp-app", "box", home=Path("/home/j@corp")) == "box:app"


def test_a_listed_project_name_is_not_stripped_of_the_home_prefix_twice() -> None:
    """A listed name has the prefix gone already, so passing it back must not shorten it again."""
    path = str(_HOME / "Users" / "alice" / "work" / "acme")
    listed = project_label(path, "box").removeprefix("box:")

    assert listed == "Users-alice-work-acme"
    assert project_label(path, "box") == project_label(listed, "box") == f"box:{listed}"


def test_a_label_is_in_its_final_form_after_truncation() -> None:
    """A truncated label has to survive being passed back, so truncation cannot leave a separator behind."""
    project_dir = "-opt-" + "a" * 239 + "-x"

    label = session_label(project_dir, "workstation")

    assert len(label) <= 256
    assert not label.endswith("-")
    assert project_label(label.removeprefix("workstation:"), "workstation") == label


def test_a_truncated_project_name_round_trips_through_a_dry_run(tmp_path: Path, fake_httpx: type[_FakeClient]) -> None:
    """A name the dry run lists has to exclude its project when copied back, however long the path is."""
    _write_transcript(tmp_path, "-opt-" + "a" * 239 + "-x", "session-a", [_assistant_line("msg_long")])

    listed = CliRunner().invoke(
        cli,
        ["import", "claude-code", "--projects-dir", str(tmp_path), "--dry-run", "--label-prefix", "workstation"],
    )

    assert listed.exit_code == 0, listed.output
    listing = listed.output.split("By project", 1)[1].split("Dry run:", 1)[0]
    names = [line.strip().removesuffix(": 1 event(s)") for line in listing.splitlines() if "1 event(s)" in line]
    assert len(names) == 1

    result = CliRunner().invoke(
        cli,
        [
            "import",
            "claude-code",
            "--projects-dir",
            str(tmp_path),
            "--exclude-project",
            names[0],
            "--label-prefix",
            "workstation",
            "--api-key",
            "gw-test",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "matched no project" not in result.output
    assert "1 from --exclude-project" in result.output
    assert fake_httpx.posted == []


@pytest.mark.parametrize(("project", "target"), [(".", "work/acme"), ("..", "work")])
def test_a_dot_path_is_resolved_against_the_working_directory(
    project: str, target: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session started in the current directory is named by that directory, not by a literal dot."""
    acme = tmp_path / "work" / "acme"
    acme.mkdir(parents=True)
    monkeypatch.chdir(acme)

    assert project_label(project, "box") == project_label(str(tmp_path / target), "box")


def test_before_filters_what_a_run_sends(tmp_path: Path, fake_httpx: type[_FakeClient]) -> None:
    _write_transcript(
        tmp_path,
        "-Users-alice-Projects-otari",
        "session-a",
        [
            _assistant_line("msg_early", timestamp="2026-07-01T12:00:00.000Z"),
            _assistant_line("msg_late", timestamp="2026-07-20T12:00:00.000Z"),
        ],
    )

    result = CliRunner().invoke(
        cli,
        ["import", "claude-code", "--projects-dir", str(tmp_path), "--before", "2026-07-15", "--api-key", "gw-test"],
    )

    assert result.exit_code == 0, result.output
    assert [event["source_event_id"] for post in fake_httpx.posted for event in post["body"]["events"]] == ["msg_early"]
    assert "Left out 1 event(s)" in result.output


def test_a_timestamp_that_cannot_be_read_is_not_called_late(tmp_path: Path, fake_httpx: type[_FakeClient]) -> None:
    """The event is left out either way, but its time is unknown, so the cutoff cannot be the reason."""
    _write_transcript(
        tmp_path,
        "-Users-alice-Projects-otari",
        "session-a",
        [
            _assistant_line("msg_unreadable", timestamp="not a time"),
            _assistant_line("msg_late", timestamp="2026-07-20T12:00:00.000Z"),
        ],
    )

    result = CliRunner().invoke(
        cli,
        ["import", "claude-code", "--projects-dir", str(tmp_path), "--before", "2026-07-15", "--api-key", "gw-test"],
    )

    assert result.exit_code == 0, result.output
    assert "Left out 2 event(s): 1 from on or after --before, 1 with no readable timestamp." in result.output
    assert fake_httpx.posted == []


def test_exclude_project_filters_what_a_run_sends(tmp_path: Path, fake_httpx: type[_FakeClient]) -> None:
    _write_transcript(tmp_path, "-Users-alice-work-acme", "session-a", [_assistant_line("msg_acme")])
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-b", [_assistant_line("msg_otari")])

    result = CliRunner().invoke(
        cli,
        [
            "import",
            "claude-code",
            "--projects-dir",
            str(tmp_path),
            "--exclude-project",
            "work-acme",
            "--label-prefix",
            "box",
            "--api-key",
            "gw-test",
        ],
    )

    assert result.exit_code == 0, result.output
    labels = {event["session_label"] for post in fake_httpx.posted for event in post["body"]["events"]}
    assert labels == {"box:Projects-otari"}
    assert "1 from --exclude-project" in result.output


@pytest.mark.parametrize(
    ("kept_project", "excluded_project"),
    [
        # Projects-acme sorts first, so the scan keeps the excluded project's copy.
        ("-Users-alice-Projects-otari", "-Users-alice-Projects-acme"),
        # The kept project sorts first, so the scan keeps the copy that is not excluded.
        ("-Users-alice-Projects-acme", "-Users-alice-Projects-otari"),
    ],
)
def test_an_excluded_project_suppresses_a_shared_response_in_either_order(
    kept_project: str, excluded_project: str, tmp_path: Path, fake_httpx: type[_FakeClient]
) -> None:
    """A reply the excluded project carried is already recorded, so no copy of it is sent, whichever sorts first."""
    _write_transcript(tmp_path, excluded_project, "session-a", [_assistant_line("msg_shared")])
    _write_transcript(tmp_path, kept_project, "session-b", [_assistant_line("msg_shared"), _assistant_line("msg_kept")])

    result = CliRunner().invoke(
        cli,
        [
            "import",
            "claude-code",
            "--projects-dir",
            str(tmp_path),
            "--exclude-project",
            excluded_project.removeprefix("-Users-alice-"),
            "--label-prefix",
            "box",
            "--api-key",
            "gw-test",
        ],
    )

    assert result.exit_code == 0, result.output
    posted = [event["source_event_id"] for post in fake_httpx.posted for event in post["body"]["events"]]
    assert posted == ["msg_kept"]
    assert "1 repeated response id(s) collapsed" in result.output
    assert "Left out 1 event(s): 1 from --exclude-project." in result.output


@pytest.mark.parametrize(
    ("kept_project", "excluded_project"),
    [
        # The excluded project sorts first, so its empty copy is the one read first.
        ("-Users-alice-Projects-otari", "-Users-alice-Projects-acme"),
        # The kept project sorts first, so the billable copy is the one read first.
        ("-Users-alice-Projects-acme", "-Users-alice-Projects-otari"),
    ],
)
def test_an_empty_copy_in_an_excluded_project_still_suppresses_the_billable_copy(
    kept_project: str, excluded_project: str, tmp_path: Path, fake_httpx: type[_FakeClient]
) -> None:
    """A copy with no counts still names the excluded project that carried the reply, so none is sent."""
    empty = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0}
    _write_transcript(tmp_path, excluded_project, "session-a", [_assistant_line("msg_shared", usage=empty)])
    _write_transcript(tmp_path, kept_project, "session-b", [_assistant_line("msg_shared")])

    result = CliRunner().invoke(
        cli,
        [
            "import",
            "claude-code",
            "--projects-dir",
            str(tmp_path),
            "--exclude-project",
            excluded_project.removeprefix("-Users-alice-"),
            "--label-prefix",
            "box",
            "--api-key",
            "gw-test",
        ],
    )

    assert result.exit_code == 0, result.output
    assert fake_httpx.posted == []
    assert "Left out 1 event(s): 1 from --exclude-project." in result.output


def test_since_does_not_let_a_shared_response_from_an_excluded_project_through(
    tmp_path: Path, fake_httpx: type[_FakeClient]
) -> None:
    """A skipped transcript in an excluded project still says the reply is already recorded."""
    stale = _write_transcript(tmp_path, "-Users-alice-work-acme", "session-a", [_assistant_line("msg_shared")])
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-b", [_assistant_line("msg_shared")])
    old = time.time() - timedelta(days=30).total_seconds()
    os.utime(stale, (old, old))

    result = CliRunner().invoke(
        cli,
        [
            "import",
            "claude-code",
            "--projects-dir",
            str(tmp_path),
            "--since",
            "7d",
            "--exclude-project",
            "work-acme",
            "--label-prefix",
            "box",
            "--api-key",
            "gw-test",
        ],
    )

    assert result.exit_code == 0, result.output
    assert fake_httpx.posted == []
    # Its response ids are read even though --since skipped the file, so the name did match a project.
    assert "matched no project" not in result.output
    assert "Left out 1 event(s): 1 from --exclude-project." in result.output


def test_a_scan_records_only_the_excluded_transcripts_it_could_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unreadable file is tolerable anywhere else, but it is the ids exclusion needs where it is."""
    excluded = _write_transcript(tmp_path, "-Users-alice-work-acme", "session-a", [_assistant_line("msg_acme")])
    kept = _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-b", [_assistant_line("msg_otari")])
    _fail_opening(monkeypatch, excluded, kept)

    with_provenance = scan_transcripts(tmp_path, label_prefix="box", provenance_labels=frozenset({"box:work-acme"}))
    without = scan_transcripts(tmp_path, label_prefix="box")

    assert with_provenance.unreadable_excluded == [excluded]
    assert with_provenance.events == []
    assert without.unreadable_excluded == []


@pytest.mark.parametrize(
    ("blocked_relative", "expected_ids"),
    [
        # The project directory itself, then one of its subdirectories: both hide the
        # transcripts under them, and both belong to the project the label names.
        ("", {"msg_otari"}),
        ("nested", {"msg_acme", "msg_otari"}),
    ],
)
def test_a_scan_records_an_excluded_directory_it_could_not_list(
    blocked_relative: str, expected_ids: set[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A directory the scan cannot list hides every transcript under it, not just one."""
    _write_transcript(tmp_path, "-Users-alice-work-acme", "session-a", [_assistant_line("msg_acme")])
    _write_transcript(tmp_path, "-Users-alice-work-acme/nested", "session-b", [_assistant_line("msg_nested")])
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-c", [_assistant_line("msg_otari")])
    project = tmp_path / "-Users-alice-work-acme"
    blocked = project / blocked_relative if blocked_relative else project
    _fail_listing(monkeypatch, blocked)

    with_provenance = scan_transcripts(tmp_path, label_prefix="box", provenance_labels=frozenset({"box:work-acme"}))
    without = scan_transcripts(tmp_path, label_prefix="box")

    assert with_provenance.unreadable_excluded == [blocked]
    assert {event.source_event_id for event in with_provenance.events} == expected_ids
    assert without.unreadable_excluded == []


@pytest.mark.parametrize("failure", ["open", "stat"])
def test_an_unreadable_transcript_in_an_excluded_project_stops_the_run(
    failure: str, tmp_path: Path, fake_httpx: type[_FakeClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file the scan could not read hides response ids, so a kept copy of one would be sent as new usage."""
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-b", [_assistant_line("msg_shared")])
    blocked = _write_transcript(tmp_path, "-Users-alice-work-acme", "session-a", [_assistant_line("msg_shared")])
    (_fail_opening if failure == "open" else _fail_statting)(monkeypatch, blocked)

    result = CliRunner().invoke(
        cli,
        [
            "import",
            "claude-code",
            "--projects-dir",
            str(tmp_path),
            "--since",
            "7d",
            "--exclude-project",
            "work-acme",
            "--label-prefix",
            "box",
            "--api-key",
            "gw-test",
        ],
    )

    assert result.exit_code == 1, result.output
    assert str(blocked) in result.output
    assert "--exclude-project cannot be guaranteed" in result.output
    assert fake_httpx.posted == []


def test_a_directory_in_an_excluded_project_that_cannot_be_listed_stops_the_run(
    tmp_path: Path, fake_httpx: type[_FakeClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A directory scan failure is silent in pathlib, so a kept copy of a shared reply looked new."""
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-b", [_assistant_line("msg_shared")])
    excluded = _write_transcript(tmp_path, "-Users-alice-work-acme", "session-a", [_assistant_line("msg_shared")])
    blocked = excluded.parent
    _fail_listing(monkeypatch, blocked)

    result = CliRunner().invoke(
        cli,
        [
            "import",
            "claude-code",
            "--projects-dir",
            str(tmp_path),
            "--exclude-project",
            "work-acme",
            "--label-prefix",
            "box",
            "--api-key",
            "gw-test",
        ],
    )

    assert result.exit_code == 1, result.output
    assert str(blocked) in result.output
    assert "--exclude-project cannot be guaranteed" in result.output
    assert fake_httpx.posted == []


def test_a_directory_in_a_kept_project_that_cannot_be_listed_stays_best_effort(
    tmp_path: Path, fake_httpx: type[_FakeClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A directory this user cannot list costs what was in it, which is one directory lost."""
    lost = _write_transcript(tmp_path, "-Users-alice-Projects-acme", "session-b", [_assistant_line("msg_lost")])
    _write_transcript(tmp_path, "-Users-alice-work-acme", "session-a", [_assistant_line("msg_routed")])
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-c", [_assistant_line("msg_kept")])
    _fail_listing(monkeypatch, lost.parent)

    result = CliRunner().invoke(
        cli,
        [
            "import",
            "claude-code",
            "--projects-dir",
            str(tmp_path),
            "--exclude-project",
            "work-acme",
            "--label-prefix",
            "box",
            "--api-key",
            "gw-test",
        ],
    )

    assert result.exit_code == 0, result.output
    posted = [event["source_event_id"] for post in fake_httpx.posted for event in post["body"]["events"]]
    assert posted == ["msg_kept"]
    assert "cannot be guaranteed" not in result.output
    assert str(lost.parent) not in result.output


def test_a_scan_records_a_directory_once_however_many_entries_it_cannot_classify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two entries that cannot be read are one directory to fix, not two lines to read."""
    project = tmp_path / "-Users-alice-work-acme"
    for name in ("first", "second"):
        _write_transcript(tmp_path, f"-Users-alice-work-acme/{name}", f"session-{name}", [_assistant_line("m")])
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-c", [_assistant_line("msg_otari")])
    _fail_classifying(monkeypatch, project / "first", project / "second")

    result = scan_transcripts(tmp_path, label_prefix="box", provenance_labels=frozenset({"box:work-acme"}))

    assert result.unreadable_excluded == [project]
    assert [event.source_event_id for event in result.events] == ["msg_otari"]


def test_an_entry_a_kept_project_cannot_classify_stays_best_effort(
    tmp_path: Path, fake_httpx: type[_FakeClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An entry whose type cannot be read costs what was under it, and the rest of the scan still runs."""
    _write_transcript(tmp_path, "-Users-alice-Projects-acme/nested", "session-a", [_assistant_line("msg_lost")])
    _write_transcript(tmp_path, "-Users-alice-work-acme", "session-b", [_assistant_line("msg_routed")])
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-c", [_assistant_line("msg_kept")])
    _fail_classifying(monkeypatch, tmp_path / "-Users-alice-Projects-acme" / "nested")

    result = CliRunner().invoke(
        cli,
        [
            "import",
            "claude-code",
            "--projects-dir",
            str(tmp_path),
            "--exclude-project",
            "work-acme",
            "--label-prefix",
            "box",
            "--api-key",
            "gw-test",
        ],
    )

    assert result.exit_code == 0, result.output
    assert result.exception is None
    posted = [event["source_event_id"] for post in fake_httpx.posted for event in post["body"]["events"]]
    assert posted == ["msg_kept"]
    assert "cannot be guaranteed" not in result.output
    assert str(tmp_path / "-Users-alice-Projects-acme") not in result.output


def test_an_entry_an_excluded_project_cannot_classify_stops_the_run(
    tmp_path: Path, fake_httpx: type[_FakeClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """What hid under the entry may be a response id a kept project would import as new usage."""
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-b", [_assistant_line("msg_shared")])
    _write_transcript(tmp_path, "-Users-alice-work-acme/nested", "session-a", [_assistant_line("msg_shared")])
    project = tmp_path / "-Users-alice-work-acme"
    _fail_classifying(monkeypatch, project / "nested")

    result = CliRunner().invoke(
        cli,
        [
            "import",
            "claude-code",
            "--projects-dir",
            str(tmp_path),
            "--exclude-project",
            "work-acme",
            "--label-prefix",
            "box",
            "--api-key",
            "gw-test",
        ],
    )

    assert result.exit_code == 1, result.output
    assert str(project) in result.output
    assert "--exclude-project cannot be guaranteed" in result.output
    assert fake_httpx.posted == []


def test_an_entry_under_the_projects_root_stops_an_excluding_run(
    tmp_path: Path, fake_httpx: type[_FakeClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The projects root names no project but can hide one, so an active exclusion has to refuse."""
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-b", [_assistant_line("msg_otari")])
    _write_transcript(tmp_path, "-Users-alice-work-acme", "session-a", [_assistant_line("msg_routed")])
    _fail_classifying(monkeypatch, tmp_path / "-Users-alice-work-acme")

    result = CliRunner().invoke(
        cli,
        [
            "import",
            "claude-code",
            "--projects-dir",
            str(tmp_path),
            "--exclude-project",
            "work-acme",
            "--label-prefix",
            "box",
            "--api-key",
            "gw-test",
        ],
    )

    assert result.exit_code == 1, result.output
    assert str(tmp_path) in result.output
    assert "--exclude-project cannot be guaranteed" in result.output
    assert fake_httpx.posted == []


def test_an_entry_under_the_projects_root_stays_best_effort_without_an_exclusion(
    tmp_path: Path, fake_httpx: type[_FakeClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With nothing excluded, nothing is hidden from a guarantee, so the readable projects import."""
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-b", [_assistant_line("msg_otari")])
    _write_transcript(tmp_path, "-Users-alice-work-acme", "session-a", [_assistant_line("msg_routed")])
    _fail_classifying(monkeypatch, tmp_path / "-Users-alice-work-acme")

    result = CliRunner().invoke(
        cli,
        [
            "import",
            "claude-code",
            "--projects-dir",
            str(tmp_path),
            "--label-prefix",
            "box",
            "--api-key",
            "gw-test",
        ],
    )

    assert result.exit_code == 0, result.output
    assert result.exception is None
    posted = [event["source_event_id"] for post in fake_httpx.posted for event in post["body"]["events"]]
    assert posted == ["msg_otari"]
    assert "cannot be guaranteed" not in result.output
    assert str(tmp_path) not in result.output


def test_a_dry_run_lists_counts_and_says_the_unreadable_file_refuses_a_real_run(
    tmp_path: Path, fake_httpx: type[_FakeClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A preview is still worth reading, but it says the run behind it would not send anything."""
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-b", [_assistant_line("msg_shared")])
    blocked = _write_transcript(tmp_path, "-Users-alice-work-acme", "session-a", [_assistant_line("msg_shared")])
    _fail_opening(monkeypatch, blocked)

    result = CliRunner().invoke(
        cli,
        [
            "import",
            "claude-code",
            "--projects-dir",
            str(tmp_path),
            "--exclude-project",
            "work-acme",
            "--label-prefix",
            "box",
            "--dry-run",
        ],
    )

    assert result.exit_code == 1, result.output
    assert "1 event(s)" in result.output
    assert "Dry run: nothing was sent." in result.output
    assert str(blocked) in result.output
    assert "--exclude-project cannot be guaranteed" in result.output
    assert fake_httpx.posted == []


def test_a_read_failure_in_a_kept_project_stays_best_effort(
    tmp_path: Path, fake_httpx: type[_FakeClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a file whose ids exclusion depends on stops a run; anywhere else it is one file lost."""
    _write_transcript(tmp_path, "-Users-alice-work-acme", "session-a", [_assistant_line("msg_routed")])
    blocked = _write_transcript(tmp_path, "-Users-alice-Projects-acme", "session-b", [_assistant_line("msg_lost")])
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-c", [_assistant_line("msg_kept")])
    _fail_opening(monkeypatch, blocked)

    result = CliRunner().invoke(
        cli,
        [
            "import",
            "claude-code",
            "--projects-dir",
            str(tmp_path),
            "--exclude-project",
            "work-acme",
            "--label-prefix",
            "box",
            "--api-key",
            "gw-test",
        ],
    )

    assert result.exit_code == 0, result.output
    posted = [event["source_event_id"] for post in fake_httpx.posted for event in post["body"]["events"]]
    assert posted == ["msg_kept"]
    assert "cannot be guaranteed" not in result.output
    assert str(blocked) not in result.output


def test_dry_run_lists_projects_to_exclude(tmp_path: Path, fake_httpx: type[_FakeClient]) -> None:
    """The list has to print the name --exclude-project accepts, or it cannot be copied across."""
    _write_transcript(tmp_path, "-Users-alice-work-acme", "session-a", [_assistant_line("msg_acme")])
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-b", [_assistant_line("msg_otari")])

    result = CliRunner().invoke(
        cli, ["import", "claude-code", "--projects-dir", str(tmp_path), "--dry-run", "--label-prefix", "box"]
    )

    assert result.exit_code == 0, result.output
    assert "By project" in result.output
    assert "work-acme: 1 event(s)" in result.output
    assert fake_httpx.posted == []


def test_dry_run_lists_a_bare_project_name_for_a_prefix_with_a_colon(
    tmp_path: Path, fake_httpx: type[_FakeClient]
) -> None:
    """--label-prefix is user supplied, so the project half cannot be found at the first colon."""
    _write_transcript(tmp_path, "-Users-alice-work-acme", "session-a", [_assistant_line("msg_acme")])

    result = CliRunner().invoke(
        cli,
        ["import", "claude-code", "--projects-dir", str(tmp_path), "--dry-run", "--label-prefix", "a:b"],
    )

    assert result.exit_code == 0, result.output
    assert "\n  work-acme: 1 event(s)\n" in result.output


def test_an_exclude_project_that_matches_nothing_is_reported(tmp_path: Path, fake_httpx: type[_FakeClient]) -> None:
    """A name that matches nothing used to say nothing, which is how a routed session gets counted twice."""
    _write_transcript(tmp_path, "-Users-alice-work-acme", "session-a", [_assistant_line("msg_acme")])

    result = CliRunner().invoke(
        cli,
        [
            "import",
            "claude-code",
            "--projects-dir",
            str(tmp_path),
            "--dry-run",
            "--label-prefix",
            "box",
            "--exclude-project",
            "acme",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Warning: --exclude-project 'acme' matched no project." in result.output
    assert "work-acme: 1 event(s)" in result.output


def test_everything_filtered_out_sends_nothing(tmp_path: Path, fake_httpx: type[_FakeClient]) -> None:
    """An import that leaves everything out is a successful no-op, not a failure."""
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-a", [_assistant_line("msg_late")])

    result = CliRunner().invoke(
        cli,
        [
            "import",
            "claude-code",
            "--projects-dir",
            str(tmp_path),
            "--before",
            "2026-07-01",
            "--api-key",
            "gw-test",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Left out 1 event(s)" in result.output
    assert "Nothing to import: every event in" in result.output
    assert "No usage found" not in result.output
    assert fake_httpx.posted == []


def test_a_bad_before_is_a_usage_error(tmp_path: Path, fake_httpx: type[_FakeClient]) -> None:
    result = CliRunner().invoke(
        cli,
        ["import", "claude-code", "--projects-dir", str(tmp_path), "--api-key", "gw-test", "--before", "last tuesday"],
    )

    assert result.exit_code == 2
    assert "--before" in result.output


def test_help_points_routed_sessions_at_the_filters() -> None:
    """The help already warned that a routed session counts twice; it has to say what to do about it."""
    result = CliRunner().invoke(cli, ["import", "claude-code", "--help"])

    assert result.exit_code == 0, result.output
    assert "--before" in result.output
    assert "--exclude-project" in result.output
    assert "twice" in result.output


def test_malformed_2xx_response_reports_clean_cli_error(tmp_path: Path, fake_httpx: type[_FakeClient]) -> None:
    _write_transcript(tmp_path, "-Users-alice-Projects-otari", "session-a", [_assistant_line("msg_01")])

    class _BadJsonResponse:
        status_code = 200
        text = "<html>not json</html>"

        def json(self) -> Any:
            raise json.JSONDecodeError("Expecting value", self.text, 0)

    fake_httpx.response = _BadJsonResponse()  # type: ignore[assignment]

    result = CliRunner().invoke(
        cli,
        ["import", "claude-code", "--projects-dir", str(tmp_path), "--api-key", "gw-test"],
    )

    assert result.exit_code == 1
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "unreadable response (200)" in result.output
    assert "1 rejected" in result.output
